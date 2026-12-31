// zero-to-hero: a minimal Ministral-3 (GGUF arch "mistral3") inference engine
// in a single HIP file. Reads the same GGUF files as llama.cpp.
//
//   engine MODEL [--level N] gen IDS_FILE N_GEN LOGITS_OUT
//   engine MODEL [--level N] bench [-p 512] [-n 128] [-r 3] [-d 0] [-w 1]
//
// --level N switches on the first N optimizations (0 = naive); see
// `Config::from_level`. The levels follow the blog post.
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <cuda/std/mdspan>
#include "gguf.h"

#define CHECK(x)                                                                         \
  do {                                                                                   \
    hipError_t e_ = (x);                                                                 \
    if (e_ != hipSuccess) {                                                              \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_));          \
      exit(1);                                                                           \
    }                                                                                    \
  } while (0)

static hipStream_t g_stream;

// ---------------------------------------------------------------------------
// Optimizations, in the order the post introduces them
// ---------------------------------------------------------------------------
struct Config {
  int level = 0;
  bool kvcache = false;  // 1: KV cache: keep earlier tokens' K and V instead of recomputing them
  bool gemv = false;     // 2: decode matmuls: one wave per row, coalesced 16 B loads
  bool norm = false;     // 3: rmsnorm: one block per row
  bool kvdec = false;    // 4: split-K ("flash-decoding") decode attention
  bool wmma = false;     // 5: prefill matmuls: WMMA (matrix core) GEMM
  bool fa_wmma = false;  // 6: fp16 KV cache + prefill flash attention on WMMA
  bool fuse = false;     // 7: merged QKV + gate/up, fused epilogues, device argmax
  static Config from_level(int l) {
    Config c;
    c.level = l;
    c.kvcache = l >= 1;
    c.gemv = l >= 2;
    c.norm = l >= 3;
    c.kvdec = l >= 4;
    c.wmma = l >= 5;
    c.fa_wmma = l >= 6;
    c.fuse = l >= 7;
    return c;
  }
};

// ---------------------------------------------------------------------------
// Model description
// ---------------------------------------------------------------------------
struct HParams {
  int n_layer, d_model, n_ff, n_head, n_kv_head, head_dim, n_vocab;
  float rms_eps;
  float rope_base, freq_scale, ext_factor, attn_factor, corr_lo, corr_hi;  // YaRN, ggml conventions
  float temp_scale;  // llama-4 attention temperature: q *= 1 + temp_scale * log(floor(pos / temp_floor) + 1)
  int temp_floor;
};

// y[N] = W[N][K] · x[K]. Rows of W are contiguous (GGUF ne = {K, N}).
struct Weight {
  const void *d;
  uint32_t type;
  int K, N;
};

// What a matmul does with its result: store it, add it to the output (the
// residual), or treat W as [gate; up] and store silu(gate) * up.
enum Epi { STORE = 0, ACCUM = 1, SWIGLU = 2 };

struct Layer {
  Weight wq, wk, wv, wo, wg, wu, wd;
  Weight wqkv, wgu;  // views: q|k|v and gate|up are uploaded back-to-back, so merging is free
  const float *attn_norm, *ffn_norm;
};

struct Model {
  HParams hp;
  Weight tok_embd, output;
  const float *out_norm;
  std::vector<Layer> layers;
  size_t weight_bytes = 0;
};

// ---------------------------------------------------------------------------
// Tensor views: x[t, i] instead of x[t * D + i]. A view is a pointer plus a
// row-major shape; `dyn` marks an extent known only at run time. Built with
// -std=c++23 for the multi-index operator[].
// view32 computes offsets in 32 bits, view64 in 64 bits. Every offset here fits in
// 32 bits, but the GEMV, GEMM and split-K decode kernels compile to fewer
// registers / instructions with 64-bit offsets (like the size_t index math they
// replace), and the rest with 32-bit ones.
// ---------------------------------------------------------------------------
constexpr size_t dyn = cuda::std::dynamic_extent;
template <class T, size_t... E>
using view32 = cuda::std::mdspan<T, cuda::std::extents<int, E...>>;
template <class T, size_t... E>
using view64 = cuda::std::mdspan<T, cuda::std::extents<size_t, E...>>;

// GGML Q8_0: blocks of 32 weights, an fp16 scale followed by 32 int8 quants.
struct block_q8_0 {
  _Float16 d;
  int8_t qs[32];
};
static_assert(sizeof(block_q8_0) == 34);

// ---------------------------------------------------------------------------
// Element loaders
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {  // round to nearest even
  uint32_t u = __float_as_uint(f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

// An [N, K] weight matrix as a view of its storage type (Q8_0: [N, K / 32] blocks).
template <uint32_t T>
__device__ __forceinline__ auto weight_view(const void *W, int N, int K) {
  if constexpr (T == GGML_F32) return view32<const float, dyn, dyn>((const float *)W, N, K);
  if constexpr (T == GGML_F16) return view32<const _Float16, dyn, dyn>((const _Float16 *)W, N, K);
  if constexpr (T == GGML_BF16) return view32<const uint16_t, dyn, dyn>((const uint16_t *)W, N, K);
  if constexpr (T == GGML_Q8_0) return view32<const block_q8_0, dyn, dyn>((const block_q8_0 *)W, N, K / 32);
}

// W[n, k] as a float, from a weight_view.
template <uint32_t T, class V>
__device__ __forceinline__ float load_w(V W, int n, int k) {
  if constexpr (T == GGML_F32) return W[n, k];
  if constexpr (T == GGML_F16) return (float)W[n, k];
  if constexpr (T == GGML_BF16) return bf16_to_f32(W[n, k]);
  if constexpr (T == GGML_Q8_0) {
    const block_q8_0 &blk = W[n, k / 32];
    return (float)blk.d * (float)blk.qs[k % 32];
  }
  return 0.f;
}

// ---------------------------------------------------------------------------
// Level 0: naive kernels. One thread per output element, everything fp32.
// `pos` (device) holds the position of the first token of this batch.
// Without a KV cache (level 0) every step reruns the whole sequence, so pos
// is always 0 and kc/vc only hold the keys and values of the current pass.
// ---------------------------------------------------------------------------
// E: [n_vocab, D] -> x: [T, D]
template <uint32_t WT>
__global__ void embed_naive(const void *E_, const int *tok, float *x_, int T, int D, int n_vocab) {
  auto E = weight_view<WT>(E_, n_vocab, D);
  view32<float, dyn, dyn> x(x_, T, D);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * D) return;
  int t = i / D, c = i % D;
  x[t, c] = load_w<WT>(E, tok[t], c);
}

// One thread per row: sum of squares, then scale.
__global__ void rmsnorm_naive(const float *x_, const float *w, float *y_, int T, int D, float eps) {
  view32<const float, dyn, dyn> x(x_, T, D);
  view32<float, dyn, dyn> y(y_, T, D);
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  float ss = 0;
  for (int i = 0; i < D; i++) ss += x[t, i] * x[t, i];
  float inv = rsqrtf(ss / D + eps);
  for (int i = 0; i < D; i++) y[t, i] = x[t, i] * inv * w[i];
}

// Y[T, N] = X[T, K] · W[N, K]^T, one thread per output.
template <uint32_t WT>
__global__ void matmul_naive(const void *W_, const float *X_, float *Y_, int T, int K, int N) {
  auto W = weight_view<WT>(W_, N, K);
  view32<const float, dyn, dyn> X(X_, T, K);
  view32<float, dyn, dyn> Y(Y_, T, N);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * N) return;
  int t = i / N, n = i % N;
  float acc = 0;
  for (int k = 0; k < K; k++) acc += load_w<WT>(W, n, k) * X[t, k];
  Y[t, n] = acc;
}

// YaRN rotary embedding, ggml "NORM" layout (rotate adjacent pairs).
struct Rope {
  float theta_scale, freq_scale, ext_factor, mscale, corr_lo, corr_hi, temp_scale;
  int temp_floor;
};

__device__ __forceinline__ void rope_cos_sin(const Rope &r, int pos, int i, float &c, float &s) {
  float theta_extrap = pos * powf(r.theta_scale, (float)i);
  float theta_interp = r.freq_scale * theta_extrap;
  float theta = theta_interp, mscale = r.mscale;
  if (r.ext_factor != 0.f) {
    float y = (i - r.corr_lo) / fmaxf(0.001f, r.corr_hi - r.corr_lo);
    float ramp = (1.f - fminf(1.f, fmaxf(0.f, y))) * r.ext_factor;
    theta = theta_interp * (1 - ramp) + theta_extrap * ramp;
    mscale *= 1.f + 0.1f * logf(1.f / r.freq_scale);
  }
  c = cosf(theta) * mscale;
  s = sinf(theta) * mscale;
}

__device__ __forceinline__ float attn_temp(const Rope &r, int pos) {
  return r.temp_scale == 0.f ? 1.f : 1.f + r.temp_scale * logf(floorf((float)pos / r.temp_floor) + 1.f);
}

// x: [T, n_heads, hd], in place, as [T * n_heads, hd / 2, 2]: (token, head) rows of
// pairs. If `is_q`, also applies the attention temperature.
__global__ void rope_naive(float *x_, int T, int n_heads, int hd, const int *posp, Rope r, bool is_q) {
  int half = hd / 2;
  view32<float, dyn, dyn, 2> x(x_, T * n_heads, half);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * n_heads * half) return;
  int i = idx % half, row = idx / half, t = idx / (half * n_heads);
  int pos = *posp + t;
  float c, s;
  rope_cos_sin(r, pos, i, c, s);
  float x0 = x[row, i, 0], x1 = x[row, i, 1];
  float scale = is_q ? attn_temp(r, pos) : 1.f;
  x[row, i, 0] = (x0 * c - x1 * s) * scale;
  x[row, i, 1] = (x0 * s + x1 * c) * scale;
}

// Copy this batch's K/V rows ([T, dkv], flat) into the cache ([ctx, dkv] per layer).
template <typename KV>
__global__ void kv_store_naive(const float *k_, const float *v_, KV *kc_, KV *vc_, int T, int dkv, const int *posp,
                               int ctx) {
  view32<KV, dyn, dyn> kc(kc_, ctx, dkv), vc(vc_, ctx, dkv);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * dkv) return;
  // rows pos..pos+T-1 of the cache are contiguous, like the T rows of k and v
  KV *kdst = &kc[*posp, 0], *vdst = &vc[*posp, 0];
  kdst[i] = (KV)k_[i];
  vdst[i] = (KV)v_[i];
}

// One thread per (token, head): scores -> softmax -> weighted sum of V.
// q, out: [T, n_head, hd]; kc, vc: [ctx, n_kv, hd]; S: [T, n_head, ctx] scratch.
template <typename KV>
__global__ void attention_naive(const float *q_, const KV *kc_, const KV *vc_, float *out_, float *S_,
                                int T, int n_head, int n_kv, int hd, const int *posp, int ctx, float scale) {
  view32<const float, dyn, dyn, dyn> q(q_, T, n_head, hd);
  view64<const KV, dyn, dyn, dyn> kc(kc_, ctx, n_kv, hd), vc(vc_, ctx, n_kv, hd);
  view32<float, dyn, dyn, dyn> out(out_, T, n_head, hd), S(S_, T, n_head, ctx);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * n_head) return;
  int t = idx / n_head, h = idx % n_head, kvh = h / (n_head / n_kv);
  int n_keys = *posp + t + 1;  // causal: attend to positions 0..pos+t
  const float *qh = &q[t, h, 0];
  float *s = &S[t, h, 0];
  float mx = -INFINITY;
  for (int j = 0; j < n_keys; j++) {
    const KV *kj = &kc[j, kvh, 0];
    float acc = 0;
    for (int d = 0; d < hd; d++) acc += qh[d] * (float)kj[d];
    s[j] = acc * scale;
    mx = fmaxf(mx, s[j]);
  }
  float sum = 0;
  for (int j = 0; j < n_keys; j++) {
    s[j] = expf(s[j] - mx);
    sum += s[j];
  }
  for (int d = 0; d < hd; d++) {
    float acc = 0;
    for (int j = 0; j < n_keys; j++) acc += s[j] * (float)vc[j, kvh, d];
    out[t, h, d] = acc / sum;
  }
}

__global__ void add_naive(float *y, const float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}

__global__ void advance_pos(int *pos, int T) { *pos += T; }
__global__ void reset_pos(int *pos) { *pos = 0; }

__device__ __forceinline__ float silu(float g) { return g / (1.f + expf(-g)); }

__global__ void silu_mul_naive(float *g, const float *u, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) g[i] = silu(g[i]) * u[i];
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------
__device__ __forceinline__ float wave_sum(float v) {
  for (int o = warpSize / 2; o > 0; o /= 2) v += __shfl_xor(v, o);
  return v;
}
__device__ __forceinline__ float wave_max(float v) {
  for (int o = warpSize / 2; o > 0; o /= 2) v = fmaxf(v, __shfl_xor(v, o));
  return v;
}
// Block-wide reduction; every thread gets the result. `red` is >= 32 floats of LDS.
template <bool MAX>
__device__ float block_reduce(float v, float *red) {
  int lane = threadIdx.x % warpSize, wave = threadIdx.x / warpSize, nw = blockDim.x / warpSize;
  v = MAX ? wave_max(v) : wave_sum(v);
  __syncthreads();
  if (lane == 0) red[wave] = v;
  __syncthreads();
  v = lane < nw ? red[lane] : (MAX ? -INFINITY : 0.f);
  return MAX ? wave_max(v) : wave_sum(v);
}

// ---------------------------------------------------------------------------
// Level 2: GEMV for decode. One wave (32 lanes) per output row; each lane
// streams 16 B of weights per step, so a wave reads 512 contiguous bytes.
// ---------------------------------------------------------------------------
// W: [n_rows, K], x: [K]. Returns W[row, :] · x, summed across the wave.
template <uint32_t WT>
__device__ __forceinline__ float row_dot(const void *W_, int n_rows, int row, const float *x_, int K, int lane) {
  float acc = 0;
  if constexpr (WT == GGML_BF16) {
    // 8 bf16 weights (16 B) per load, against two float4s of x
    view64<const uint4, dyn, dyn> W((const uint4 *)W_, n_rows, K / 8);
    view64<const float4, dyn, 2> x((const float4 *)x_, K / 8);
    const uint4 *w = &W[row, 0];
#pragma unroll 4
    for (int c = lane; c < K / 8; c += 32) {
      uint4 p = w[c];
      float4 a = x[c, 0], b = x[c, 1];
      acc += bf16_lo(p.x) * a.x + bf16_hi(p.x) * a.y + bf16_lo(p.y) * a.z + bf16_hi(p.y) * a.w +
             bf16_lo(p.z) * b.x + bf16_hi(p.z) * b.y + bf16_lo(p.w) * b.z + bf16_hi(p.w) * b.w;
    }
  } else if constexpr (WT == GGML_Q8_0) {
    // one lane per 32-element block; blocks are only 2 B aligned
    // int offsets plus this hint: all three Q8_0 gemv epilogues at 16 waves/SIMD
    view32<const block_q8_0, dyn, dyn> W((const block_q8_0 *)W_, n_rows, K / 32);
    view32<const float4, dyn, 8> x((const float4 *)x_, K / 32);
    __builtin_assume(row >= 0 && K >= 0);
#pragma unroll 2
    for (int b = lane; b < K / 32; b += 32) {
      const block_q8_0 &blk = W[row, b];
      float d = (float)blk.d;
      view64<const uint16_t, 8, 2> qs((const uint16_t *)blk.qs);  // the 32 quants as 8 x 2 pairs
      float s = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint16_t lo = qs[i, 0], hi = qs[i, 1];
        float4 xv = x[b, i];
        s += (float)(int8_t)(lo & 0xff) * xv.x + (float)(int8_t)(lo >> 8) * xv.y +
             (float)(int8_t)(hi & 0xff) * xv.z + (float)(int8_t)(hi >> 8) * xv.w;
      }
      acc += d * s;
    }
  } else {
    auto W = weight_view<WT>(W_, n_rows, K);
    for (int k = lane; k < K; k += 32) acc += load_w<WT>(W, row, k) * x_[k];
  }
  return wave_sum(acc);
}

// For SWIGLU, W holds gate rows [0, N) followed by up rows [N, 2N).
template <uint32_t WT, int EPI>
__global__ void __launch_bounds__(256) gemv(const void *W, const float *x, float *y, int K, int N) {
  const int n_rows = EPI == SWIGLU ? 2 * N : N;
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= N) return;
  float r = row_dot<WT>(W, n_rows, row, x, K, lane);
  if constexpr (EPI == SWIGLU) r = silu(r) * row_dot<WT>(W, n_rows, row + N, x, K, lane);
  if (lane == 0) y[row] = EPI == ACCUM ? y[row] + r : r;
}

// ---------------------------------------------------------------------------
// Level 3: block-parallel rmsnorm
// ---------------------------------------------------------------------------
// One block per row of x, y: [T, D], read as float4s.
__global__ void __launch_bounds__(256) rmsnorm_par(const float *x_, const float *w_, float *y_, int D, float eps) {
  __shared__ float red[32];
  const int T = gridDim.x, t = blockIdx.x;
  view64<const float4, dyn, dyn> x((const float4 *)x_, T, D / 4);
  view64<float4, dyn, dyn> y((float4 *)y_, T, D / 4);
  const float4 *w = (const float4 *)w_;
  float ss = 0;
  for (int i = threadIdx.x; i < D / 4; i += blockDim.x) {
    float4 v = x[t, i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  float inv = rsqrtf(block_reduce<false>(ss, red) / D + eps);
  for (int i = threadIdx.x; i < D / 4; i += blockDim.x) {
    float4 v = x[t, i], g = w[i];
    y[t, i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
  }
}

// ---------------------------------------------------------------------------
// Level 7: fused kernels
// ---------------------------------------------------------------------------
// qkv: [T, n_head + 2 n_kv, HD] straight out of the merged QKV matmul (q heads,
// then k heads, then v heads). Ropes q into `q` ([T, n_head, HD]), ropes k and
// copies v straight into the KV cache ([ctx, n_kv, HD], element type KV).
// All of them are seen as [..., HD / 2, 2]: one thread per pair.
template <typename KV>
__global__ void rope_kv_fused(const float *qkv_, float *q_, KV *kc_, KV *vc_, int T, int n_head, int n_kv,
                              const int *posp, Rope r, int ctx) {
  constexpr int HD = 128, HALF = HD / 2;
  view32<const float, dyn, dyn, HALF, 2> qkv(qkv_, T, n_head + 2 * n_kv);
  view32<float, dyn, dyn, HALF, 2> q(q_, T, n_head);
  view32<KV, dyn, dyn, HALF, 2> kc(kc_, ctx, n_kv), vc(vc_, ctx, n_kv);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = (n_head + 2 * n_kv) * HALF;  // q pairs, k pairs, v pairs per token
  if (idx >= T * pairs) return;
  int t = idx / pairs, p = idx % pairs, head = p / HALF, i = p % HALF;
  int pos = *posp + t;
  float x0 = qkv[t, head, i, 0], x1 = qkv[t, head, i, 1];
  if (head >= n_head + n_kv) {  // v: plain copy
    int vh = head - n_head - n_kv;
    vc[pos, vh, i, 0] = (KV)x0; vc[pos, vh, i, 1] = (KV)x1;
    return;
  }
  float c, s;
  rope_cos_sin(r, pos, i, c, s);
  float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
  if (head < n_head) {
    float sc = attn_temp(r, pos);
    q[t, head, i, 0] = y0 * sc; q[t, head, i, 1] = y1 * sc;
  } else {
    int kh = head - n_head;
    kc[pos, kh, i, 0] = (KV)y0; kc[pos, kh, i, 1] = (KV)y1;
  }
}

// gu: [T, 2, N] (gate | up) -> g: [T, N]
__global__ void swiglu_split(const float *gu_, float *g_, int T, int N) {
  view32<const float, dyn, 2, dyn> gu(gu_, T, N);
  view32<float, dyn, dyn> g(g_, T, N);
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * N) return;
  int t = i / N, n = i % N;
  g[t, n] = silu(gu[t, 0, n]) * gu[t, 1, n];
}

// Single block: argmax over logits; writes the token into tok[0] (the next
// step's input) and tok_out (what the host reads back).
__global__ void __launch_bounds__(1024) argmax_dev(const float *logits, int n, int *tok, int *tok_out) {
  __shared__ float sv[32];
  __shared__ int si[32];
  float best = -INFINITY;
  int bi = 0;
  for (int i = threadIdx.x; i < n; i += blockDim.x)
    if (logits[i] > best) { best = logits[i]; bi = i; }
  for (int o = 16; o > 0; o /= 2) {
    float ov = __shfl_xor(best, o);
    int oi = __shfl_xor(bi, o);
    if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
  }
  int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  if (lane == 0) { sv[wave] = best; si[wave] = bi; }
  __syncthreads();
  if (wave == 0) {
    best = sv[lane]; bi = si[lane];
    for (int o = 16; o > 0; o /= 2) {
      float ov = __shfl_xor(best, o);
      int oi = __shfl_xor(bi, o);
      if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0) { tok[0] = bi; *tok_out = bi; }
  }
}

// ---------------------------------------------------------------------------
// Level 5: WMMA GEMM (RDNA3 matrix cores, bf16 in, fp32 accumulate).
// A standard LDS-tiled WMMA GEMM with bf16 inputs: activations are
// converted fp32 -> bf16 while staging into LDS, weights are copied as is
// (or dequantized from Q8_0). 128x128 block tile, 8 waves in a 2x4 grid.
// The next K-tiles global loads are issued before the current tiles WMMAs
// (prefetched into registers, raw), so memory latency overlaps the math.
// ---------------------------------------------------------------------------
typedef short short8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

// W[row, k:k+8] of an [N, K] weight matrix as 8 bf16s (k is a multiple of 8).
template <uint32_t WT>
__device__ __forceinline__ short8 load_w8_bf16(const void *W_, int N, int K, int row, int k) {
  if constexpr (WT == GGML_BF16) return view64<const short8, dyn, dyn>((const short8 *)W_, N, K / 8)[row, k / 8];
  short8 r;
  if constexpr (WT == GGML_Q8_0) {
    const block_q8_0 &blk = view64<const block_q8_0, dyn, dyn>((const block_q8_0 *)W_, N, K / 32)[row, k / 32];
    float d = (float)blk.d;
    const uint16_t *qs = (const uint16_t *)(blk.qs + k % 32);
    for (int i = 0; i < 4; i++) {
      uint16_t v = qs[i];
      r[2 * i] = f32_to_bf16(d * (int8_t)(v & 0xff));
      r[2 * i + 1] = f32_to_bf16(d * (int8_t)(v >> 8));
    }
  } else {
    const auto *w = &weight_view<WT>(W_, N, K)[row, k];  // 8 consecutive F32/F16 weights
    for (int i = 0; i < 8; i++) r[i] = f32_to_bf16((float)w[i]);
  }
  return r;
}

// Y[T, N] (+)= X[T, K] · W[N, K]^T
template <uint32_t WT, bool ACC>
__global__ void __launch_bounds__(256) gemm_wmma(const void *W, const float *X_, float *Y_, int T, int K, int N) {
  constexpr int BM = 128, BN = 128, BK = 64, CH = BK / 8;  // 8 x 16 B chunks per LDS row
  constexpr int NL = BM * CH / 256;                        // 16 B chunks each thread loads per tile
  __shared__ short8 As_[BM * CH], Bs_[BN * CH];
  view64<short8, BM, CH> As(As_);
  view64<short8, BN, CH> Bs(Bs_);
  auto swz = [](int r, int c) { return c ^ (r % CH); };  // XOR swizzle: tile[r, c] lives at [r, swz(r, c)]
  view64<const float4, dyn, dyn, 2> X((const float4 *)X_, T, K / 8);  // 8 floats = 2 float4s per chunk
  view64<float, dyn, dyn> Y(Y_, T, N);
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave >> 2, wn = wave & 3;  // each wave owns a 64 x 32 piece of the tile
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float8 acc[4][2] = {};
  float4 alo[NL], ahi[NL];  // the next tile, as loaded from global memory
  short8 bw[NL];
  auto load = [&](int k0) {
    for (int i = 0; i < NL; i++) {
      int q = tid + i * 256, r = q / CH, c = q % CH;
      alo[i] = ahi[i] = make_float4(0, 0, 0, 0);
      if (bm + r < T) {
        alo[i] = X[bm + r, k0 / 8 + c, 0];
        ahi[i] = X[bm + r, k0 / 8 + c, 1];
      }
      bw[i] = load_w8_bf16<WT>(W, N, K, bn + r, k0 + c * 8);
    }
  };
  load(0);
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = 0; i < NL; i++) {
      int q = tid + i * 256, r = q / CH, c = q % CH;
      float4 lo = alo[i], hi = ahi[i];
      As[r, swz(r, c)] = short8{(short)f32_to_bf16(lo.x), (short)f32_to_bf16(lo.y), (short)f32_to_bf16(lo.z),
                              (short)f32_to_bf16(lo.w), (short)f32_to_bf16(hi.x), (short)f32_to_bf16(hi.y),
                              (short)f32_to_bf16(hi.z), (short)f32_to_bf16(hi.w)};
      Bs[r, swz(r, c)] = bw[i];
    }
    __syncthreads();
    if (k0 + BK < K) load(k0 + BK);  // in flight during the WMMAs below
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      short16 a[4], b[2];
      for (int f = 0; f < 4; f++) {
        int r = wm * 64 + f * 16 + (lane & 15);
        a[f] = __builtin_shufflevector(As[r, swz(r, 2 * kk)], As[r, swz(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7,
                                       8, 9, 10, 11, 12, 13, 14, 15);
      }
      for (int f = 0; f < 2; f++) {
        int r = wn * 32 + f * 16 + (lane & 15);
        b[f] = __builtin_shufflevector(Bs[r, swz(r, 2 * kk)], Bs[r, swz(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7,
                                       8, 9, 10, 11, 12, 13, 14, 15);
      }
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  // accumulator element e of lane l is row 2e + l/16, column l%16
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 2; j++)
      for (int e = 0; e < 8; e++) {
        int m = bm + wm * 64 + i * 16 + 2 * e + (lane >> 4);
        int n = bn + wn * 32 + j * 16 + (lane & 15);
        if (m >= T) continue;
        Y[m, n] = ACC ? Y[m, n] + acc[i][j][e] : acc[i][j][e];
      }
}

// ---------------------------------------------------------------------------
// Level 4: split-K decode attention ("flash-decoding"). KV is the cache's element
// type: float until level 6 switches the cache to fp16.
// Block (kv head g, chunk c) handles keys [c*CHUNK, (c+1)*CHUNK) for the
// N_REP query heads sharing g, and writes an unnormalized partial output plus
// its (max, sum); attn_decode_merge combines the chunks. The grid covers the
// whole context capacity so that it never changes between steps; chunks past
// the current position exit immediately.
// ---------------------------------------------------------------------------
constexpr int DEC_CHUNK = 256;

// q: [n_head, HD]; kc, vc: [ctx, n_kv, HD]; partial: [n_head, n_chunks, HD];
// max_sum: [n_head, n_chunks].
template <int N_REP, typename KV>
__global__ void __launch_bounds__(DEC_CHUNK) attn_decode_split(const float *q_, const KV *kc_, const KV *vc_,
                                                              float *partial_, float2 *max_sum_, int n_kv,
                                                              const int *posp, int n_chunks, float scale, int ctx) {
  constexpr int HD = 128, PER = 16 / sizeof(KV);  // elements per 16-byte load: 4 floats or 8 halves
  // P·V: VW dims per thread (one 16-byte load of fp32 V, a 4-byte pair of fp16),
  // so NT threads cover a V row and NKS groups of NT threads take every NKS-th key
  constexpr int VW = sizeof(KV) == 4 ? 4 : 2, NT = HD / VW, NKS = DEC_CHUNK / NT;
  typedef KV kvv __attribute__((ext_vector_type(VW)));
  typedef float fv __attribute__((ext_vector_type(VW)));
  __shared__ float qs[N_REP][HD];
  __shared__ float ps[N_REP][DEC_CHUNK];
  __shared__ fv part[NKS][N_REP][NT];
  __shared__ float red[32];
  const int n_head = n_kv * N_REP;
  view64<const float, dyn, HD> q(q_, n_head);
  view64<const uint4, dyn, dyn, HD / PER> kc((const uint4 *)kc_, ctx, n_kv);  // PER elements per load
  view64<const kvv, dyn, dyn, NT> vc((const kvv *)vc_, ctx, n_kv);            // VW dims per load
  view64<fv, dyn, dyn, NT> partial((fv *)partial_, n_head, n_chunks);
  view64<float2, dyn, dyn> max_sum(max_sum_, n_head, n_chunks);
  const int g = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, h0 = g * N_REP;
  const int n_keys = *posp + 1, j0 = c * DEC_CHUNK, n = min(DEC_CHUNK, n_keys - j0);
  if (n <= 0) {
    if (tid < N_REP) max_sum[h0 + tid, c] = make_float2(-INFINITY, 0.f);
    return;
  }
  for (int i = tid; i < N_REP * HD; i += DEC_CHUNK) qs[i / HD][i % HD] = q[h0 + i / HD, i % HD] * scale;
  __syncthreads();
  // scores: one key per thread, all N_REP heads at once (K is read once)
  float sc[N_REP];
  for (int h = 0; h < N_REP; h++) sc[h] = -INFINITY;
  if (tid < n) {
    for (int h = 0; h < N_REP; h++) sc[h] = 0;
#pragma unroll 4
    for (int ld = 0; ld < HD / PER; ld++) {  // 16-byte loads
      uint4 raw = kc[j0 + tid, g, ld];
      const KV *kh = (const KV *)&raw;
      for (int i = 0; i < PER; i++)
        for (int h = 0; h < N_REP; h++) sc[h] += (float)kh[i] * qs[h][ld * PER + i];
    }
  }
  float mx[N_REP], sum[N_REP];
  for (int h = 0; h < N_REP; h++) {
    mx[h] = block_reduce<true>(sc[h], red);
    float p = tid < n ? expf(sc[h] - mx[h]) : 0.f;
    ps[h][tid] = p;
    sum[h] = block_reduce<false>(p, red);
  }
  const int dp = tid % NT, ks = tid / NT;
  fv acc[N_REP] = {};
  for (int j = ks; j < n; j += NKS) {
    fv v = __builtin_convertvector(vc[j0 + j, g, dp], fv);
    for (int h = 0; h < N_REP; h++) acc[h] += ps[h][j] * v;
  }
  for (int h = 0; h < N_REP; h++) part[ks][h][dp] = acc[h];
  __syncthreads();
  if (ks == 0) {
    for (int h = 0; h < N_REP; h++) {
      fv o = part[0][h][dp];
      for (int i = 1; i < NKS; i++) o += part[i][h][dp];
      partial[h0 + h, c, dp] = o;
    }
    if (dp < N_REP) max_sum[h0 + dp, c] = make_float2(mx[dp], sum[dp]);
  }
}

// One block (128 threads = head dims) per query head. out: [n_head, HD]
__global__ void __launch_bounds__(128) attn_decode_merge(const float *partial_, const float2 *max_sum_, float *out_,
                                                        int n_chunks) {
  constexpr int HD = 128;
  const int n_head = gridDim.x, h = blockIdx.x, d = threadIdx.x;
  view32<const float, dyn, dyn, HD> partial(partial_, n_head, n_chunks);
  view32<const float2, dyn, dyn> max_sum(max_sum_, n_head, n_chunks);
  view32<float, dyn, HD> out(out_, n_head);
  float M = -INFINITY;
  for (int c = 0; c < n_chunks; c++) M = fmaxf(M, max_sum[h, c].x);
  float num = 0, den = 0;
  for (int c = 0; c < n_chunks; c++) {
    float2 v = max_sum[h, c];
    if (v.x == -INFINITY) continue;
    float w = expf(v.x - M);
    num += w * partial[h, c, d];
    den += w * v.y;
  }
  out[h, d] = num / den;
}

// ---------------------------------------------------------------------------
// Level 6: flash attention for prefill on WMMA (fp16 in, fp32 accumulate).
// Block = one KV head x 16 tokens, 4 waves: wave w is query head g*4 + w, so
// the 4 GQA heads share every K/V tile in LDS. Computed transposed,
// S^T = K Q^T and O^T = V^T P^T, so that in the accumulator layout each lane
// owns one query: the online softmax needs one cross-lane shuffle, the
// rescale is one scalar per lane, and P^T goes from the S^T accumulators
// straight into the B operand of the second WMMA with a half-wave exchange
// (no LDS). V^T is staged in LDS with each 16-key group ordered [even keys,
// odd keys], the order in which P^T arrives; each thread gathers 8 keys and
// transposes them in registers. Both LDS tiles use the XOR swizzle from the GEMM.
// From this level on the KV cache is stored in fp16, the WMMA operand type, so
// tiles go into LDS without conversion (and the cache is half the size).
// ---------------------------------------------------------------------------
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));

// q, out: [T, n_head, HD]; kc, vc: [ctx, n_kv, HD]
__global__ void __launch_bounds__(128) flash_attn_wmma(const float *q_, const _Float16 *kc_, const _Float16 *vc_,
                                                       float *out_, int T, int n_head, int n_kv, const int *posp,
                                                       float scale, int ctx) {
  constexpr int N_REP = 4, HD = 128, TQ = 16, KT = 64;
  constexpr int KCH = HD / 8, VCH = KT / 8;
  __shared__ half8 Ks_[KT * KCH];
  __shared__ half8 Vt_[HD * VCH];
  view32<half8, KT, KCH> Ks(Ks_);  // [key, dim chunk]
  view32<half8, HD, VCH> Vt(Vt_);  // [dim, key chunk], keys permuted within each 16: even keys then odd keys
  // XOR swizzles: tile[r, c] lives at [r, kswz(r, c)] / [r, vswz(r, c)]
  auto kswz = [](int r, int c) { return c ^ (r % KCH); };
  auto vswz = [](int r, int c) { return c ^ (r % VCH); };
  view32<const float4, dyn, dyn, HD / 16, 4> q((const float4 *)q_, T, n_head);  // 16 dims = 4 float4s per k-step
  view32<const half8, dyn, dyn, KCH> kc((const half8 *)kc_, ctx, n_kv), vc((const half8 *)vc_, ctx, n_kv);
  view32<float, dyn, dyn, HD> out(out_, T, n_head);
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, col = lane & 15, half_ = lane >> 4;
  const int g = blockIdx.y, h = g * N_REP + w, t0 = blockIdx.x * TQ;
  const int pos0 = *posp;
  const int n_keys = pos0 + min(t0 + TQ, T);
  const int last = pos0 + t0 + col;  // causal limit of the query this lane owns

  half16 qb[HD / 16];  // Q^T as B operands: lane holds query `col`, 16 dims per k-step
  {
    const int tq = min(t0 + col, T - 1);
#pragma unroll
    for (int kk = 0; kk < HD / 16; kk++)
#pragma unroll
      for (int i = 0; i < 4; i++) {
        float4 v = q[tq, h, kk, i];
        qb[kk][4 * i] = (_Float16)(v.x * scale); qb[kk][4 * i + 1] = (_Float16)(v.y * scale);
        qb[kk][4 * i + 2] = (_Float16)(v.z * scale); qb[kk][4 * i + 3] = (_Float16)(v.w * scale);
      }
  }
  float8 o[HD / 16] = {};  // O^T: element e of block nt is dim nt*16 + 2e + half_, query col
  float m = -INFINITY, l = 0.f;

  for (int j0 = 0; j0 < n_keys; j0 += KT) {
    for (int i = tid; i < KT * KCH; i += 128) {
      int r = i / KCH, c = i % KCH;
      half8 kv = {};
      if (j0 + r < n_keys) kv = kc[j0 + r, g, c];
      Ks[r, kswz(r, c)] = kv;
    }
    {  // V^T: thread (key chunk pc, dim chunk c) gathers the 8 keys of permuted chunk pc
       // (16-key group pc/2, parity pc%2), transposes them in registers, writes 8 x 16 B.
      const int pc = tid / KCH, c = tid % KCH, k0 = (pc / 2) * 16 + pc % 2;
      half8 v[8];
#pragma unroll
      for (int i = 0; i < 8; i++) {
        int j = j0 + k0 + 2 * i;
        v[i] = j < n_keys ? vc[j, g, c] : half8{};
      }
#pragma unroll
      for (int e = 0; e < 8; e++)
        Vt[c * 8 + e, vswz(c * 8 + e, pc)] = half8{v[0][e], v[1][e], v[2][e], v[3][e], v[4][e], v[5][e], v[6][e], v[7][e]};
    }
    __syncthreads();

    float8 s[KT / 16] = {};  // S^T: element e of block nt is key nt*16 + 2e + half_, query col
#pragma unroll 1
    for (int kk = 0; kk < HD / 16; kk++)
#pragma unroll
      for (int nt = 0; nt < KT / 16; nt++) {
        int r = nt * 16 + col;
        half16 a = __builtin_shufflevector(Ks[r, kswz(r, 2 * kk)], Ks[r, kswz(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7,
                                           8, 9, 10, 11, 12, 13, 14, 15);
        s[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, qb[kk], s[nt]);
      }

    float mx = -INFINITY;
#pragma unroll
    for (int nt = 0; nt < KT / 16; nt++)
#pragma unroll
      for (int e = 0; e < 8; e++) {
        if (j0 + nt * 16 + 2 * e + half_ > last) s[nt][e] = -INFINITY;
        mx = fmaxf(mx, s[nt][e]);
      }
    mx = fmaxf(mx, __shfl_xor(mx, 16));  // the other half-wave holds the other parity of keys
    const float mnew = fmaxf(m, mx), alpha = expf(m - mnew);
    m = mnew;
    l *= alpha;
#pragma unroll
    for (int nt = 0; nt < HD / 16; nt++) o[nt] *= alpha;

    typedef int int4v __attribute__((ext_vector_type(4)));
    half16 pb[KT / 16];  // P^T as B operands, keys ordered [even, odd]
#pragma unroll
    for (int nt = 0; nt < KT / 16; nt++) {
      half8 mine;
#pragma unroll
      for (int e = 0; e < 8; e++) {
        float p = expf(s[nt][e] - mnew);
        l += p;
        mine[e] = (_Float16)p;
      }
      int4v mi = __builtin_bit_cast(int4v, mine), pa;
#pragma unroll
      for (int i = 0; i < 4; i++) pa[i] = __shfl_xor(mi[i], 16);
      half8 other = __builtin_bit_cast(half8, pa);
      half8 ev = half_ ? other : mine, od = half_ ? mine : other;
      pb[nt] = __builtin_shufflevector(ev, od, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }

#pragma unroll 1
    for (int kk = 0; kk < KT / 16; kk++)
#pragma unroll
      for (int nt = 0; nt < HD / 16; nt++) {
        int r = nt * 16 + col;
        half16 a = __builtin_shufflevector(Vt[r, vswz(r, 2 * kk)], Vt[r, vswz(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7,
                                           8, 9, 10, 11, 12, 13, 14, 15);
        o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pb[kk], o[nt]);
      }
    __syncthreads();
  }
  l += __shfl_xor(l, 16);
  const int t = t0 + col;
  if (t >= T) return;
  const float inv = 1.f / l;
#pragma unroll
  for (int nt = 0; nt < HD / 16; nt++)
#pragma unroll
    for (int e = 0; e < 8; e++) out[t, h, nt * 16 + 2 * e + half_] = o[nt][e] * inv;
}

// ---------------------------------------------------------------------------
// Host side
// ---------------------------------------------------------------------------
static int cdiv(long a, long b) { return (int)((a + b - 1) / b); }

static const float *upload_f32(const GgufTensor &t) {
  if (t.type != GGML_F32) throw std::runtime_error("expected f32 norm weight: " + t.name);
  void *d;
  CHECK(hipMalloc(&d, t.nbytes));
  CHECK(hipMemcpy(d, t.data, t.nbytes, hipMemcpyHostToDevice));
  return (const float *)d;
}

// Uploads several weights (same K and type) back-to-back into one buffer, so
// that together they form one bigger matrix with the rows concatenated.
static std::vector<Weight> upload_concat(const Gguf &g, const std::vector<std::string> &names, size_t &total) {
  size_t bytes = 0;
  for (auto &n : names) bytes += g.tensor(n).nbytes;
  uint8_t *d;
  CHECK(hipMalloc(&d, bytes));
  std::vector<Weight> ws;
  size_t off = 0;
  for (auto &n : names) {
    const GgufTensor &t = g.tensor(n);
    CHECK(hipMemcpy(d + off, t.data, t.nbytes, hipMemcpyHostToDevice));
    ws.push_back(Weight{d + off, t.type, (int)t.ne[0], (int)t.ne[1]});
    if (t.type != ws[0].type || t.ne[0] != ws[0].K) throw std::runtime_error("cannot concat " + n);
    off += t.nbytes;
  }
  total += bytes;
  return ws;
}

static Model load_model(const char *path) {
  Gguf g(path);
  Model m;
  HParams &hp = m.hp;
  const std::string a = "mistral3.";
  hp.n_layer = g.num(a + "block_count");
  hp.d_model = g.num(a + "embedding_length");
  hp.n_ff = g.num(a + "feed_forward_length");
  hp.n_head = g.num(a + "attention.head_count");
  hp.n_kv_head = g.num(a + "attention.head_count_kv");
  hp.head_dim = g.num(a + "attention.key_length", hp.d_model / hp.n_head);
  hp.rms_eps = g.num(a + "attention.layer_norm_rms_epsilon");
  hp.rope_base = g.num(a + "rope.freq_base");
  if (hp.head_dim != 128) throw std::runtime_error("kernels assume head_dim == 128");

  // YaRN, mirroring llama.cpp (llama_context ctor + get_yarn_attn_factor).
  float factor = g.num(a + "rope.scaling.factor", 1.0);
  int n_ctx_orig = g.num(a + "rope.scaling.original_context_length", 0);
  float beta_fast = g.num(a + "rope.scaling.yarn_beta_fast", 32.0);
  float beta_slow = g.num(a + "rope.scaling.yarn_beta_slow", 1.0);
  float log_mul = g.num(a + "rope.scaling.yarn_log_multiplier", 0.0);
  bool yarn = factor > 1.f;
  hp.freq_scale = 1.f / factor;
  hp.ext_factor = yarn ? 1.f : 0.f;
  auto get_mscale = [](float s, float ms) { return s <= 1.f ? 1.f : 0.1f * ms * logf(s) + 1.f; };
  hp.attn_factor = 1.f;
  if (yarn) {
    hp.attn_factor = log_mul != 0.f ? get_mscale(factor, 1.f) / get_mscale(factor, log_mul) : get_mscale(factor, 1.f);
    hp.attn_factor *= 1.f / (1.f + 0.1f * logf(factor));  // ggml re-applies this factor
  }
  auto corr_dim = [&](float n_rot) {
    return hp.head_dim * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(hp.rope_base));
  };
  hp.corr_lo = std::max(0.f, floorf(corr_dim(beta_fast)));
  hp.corr_hi = std::min((float)hp.head_dim - 1, ceilf(corr_dim(beta_slow)));
  hp.temp_scale = g.num(a + "attention.temperature_scale", 0.0);
  hp.temp_floor = n_ctx_orig;

  m.tok_embd = upload_concat(g, {"token_embd.weight"}, m.weight_bytes)[0];
  hp.n_vocab = m.tok_embd.N;
  m.output = g.tensors.count("output.weight") ? upload_concat(g, {"output.weight"}, m.weight_bytes)[0] : m.tok_embd;
  m.out_norm = upload_f32(g.tensor("output_norm.weight"));
  for (int l = 0; l < hp.n_layer; l++) {
    auto n = [&](const char *s) { return "blk." + std::to_string(l) + "." + s + ".weight"; };
    Layer L;
    auto qkv = upload_concat(g, {n("attn_q"), n("attn_k"), n("attn_v")}, m.weight_bytes);
    L.wq = qkv[0]; L.wk = qkv[1]; L.wv = qkv[2];
    L.wqkv = Weight{L.wq.d, L.wq.type, L.wq.K, L.wq.N + L.wk.N + L.wv.N};
    L.wo = upload_concat(g, {n("attn_output")}, m.weight_bytes)[0];
    auto gu = upload_concat(g, {n("ffn_gate"), n("ffn_up")}, m.weight_bytes);
    L.wg = gu[0]; L.wu = gu[1];
    L.wgu = Weight{L.wg.d, L.wg.type, L.wg.K, 2 * L.wg.N};
    L.wd = upload_concat(g, {n("ffn_down")}, m.weight_bytes)[0];
    L.attn_norm = upload_f32(g.tensor(n("attn_norm")));
    L.ffn_norm = upload_f32(g.tensor(n("ffn_norm")));
    m.layers.push_back(L);
  }
  fprintf(stderr,
          "loaded %s: %d layers, d=%d, ff=%d, heads=%d/%d, hd=%d, vocab=%d, weights %.2f GB (type %u)\n",
          path, hp.n_layer, hp.d_model, hp.n_ff, hp.n_head, hp.n_kv_head, hp.head_dim, hp.n_vocab,
          m.weight_bytes / 1e9, m.layers[0].wq.type);
  return m;
}

struct State {
  int max_T, ctx;
  int *tok, *pos;
  int len = 0;  // tokens in tok before the new ones; rerun every step without a KV cache
  bool cache = false;
  int *tok_out, *tok_out_host;
  float *x, *xn, *q, *k, *v, *att, *g, *u, *logits;
  float *S;  // attention scores scratch for the naive / block attention
  std::vector<float *> kc, vc;  // K and V for every position, [ctx][n_kv*hd] per layer
  std::vector<_Float16 *> kc16, vc16;  // fp16 KV cache (replaces kc, vc)
  int n_chunks;                        // split-K decode attention partials:
  float *partial;                      //   [n_head][n_chunks][hd]
  float2 *max_sum;                     //   [n_head][n_chunks] (max, sum)
};

static State make_state(const Config &cfg, const Model &m, int max_T, int ctx) {
  const HParams &hp = m.hp;
  State s;
  s.max_T = max_T;
  s.ctx = ctx;
  int dq = hp.n_head * hp.head_dim, dkv = hp.n_kv_head * hp.head_dim;
  auto alloc = [](size_t n) { float *p; CHECK(hipMalloc(&p, n * sizeof(float))); return p; };
  CHECK(hipMalloc(&s.tok, max_T * sizeof(int)));
  CHECK(hipMemset(s.tok, 0, max_T * sizeof(int)));  // bench depth: earlier token ids don't matter
  s.cache = cfg.kvcache;
  CHECK(hipMalloc(&s.pos, sizeof(int)));
  CHECK(hipMalloc(&s.tok_out, sizeof(int)));
  CHECK(hipHostMalloc(&s.tok_out_host, sizeof(int)));
  s.x = alloc((size_t)max_T * hp.d_model);
  s.xn = alloc((size_t)max_T * hp.d_model);
  s.q = alloc((size_t)max_T * dq);
  s.k = alloc((size_t)max_T * (dq + 2 * dkv));  // also holds the merged qkv output
  s.v = alloc((size_t)max_T * dkv);
  s.att = alloc((size_t)max_T * dq);
  s.g = alloc((size_t)max_T * hp.n_ff);
  s.u = alloc((size_t)max_T * 2 * hp.n_ff);  // also holds the merged gate|up output
  s.logits = alloc(hp.n_vocab);
  s.S = alloc((size_t)max_T * hp.n_head * ctx);
  if (cfg.kvdec) {
    s.n_chunks = cdiv(ctx, DEC_CHUNK);
    s.partial = alloc((size_t)hp.n_head * s.n_chunks * hp.head_dim);
    CHECK(hipMalloc(&s.max_sum, (size_t)hp.n_head * s.n_chunks * sizeof(float2)));
  }
  if (cfg.fa_wmma) {
    for (int l = 0; l < hp.n_layer; l++) {
      _Float16 *k, *v;
      CHECK(hipMalloc(&k, (size_t)ctx * dkv * 2));
      CHECK(hipMalloc(&v, (size_t)ctx * dkv * 2));
      s.kc16.push_back(k);
      s.vc16.push_back(v);
    }
    return s;
  }
  for (int l = 0; l < hp.n_layer; l++) {
    s.kc.push_back(alloc((size_t)ctx * dkv));
    s.vc.push_back(alloc((size_t)ctx * dkv));
  }
  return s;
}

#define DISPATCH_WTYPE(type, F)                                      \
  switch (type) {                                                    \
    case GGML_F32: F(GGML_F32); break;                               \
    case GGML_F16: F(GGML_F16); break;                               \
    case GGML_BF16: F(GGML_BF16); break;                             \
    case GGML_Q8_0: F(GGML_Q8_0); break;                             \
    default: fprintf(stderr, "bad weight type %u\n", type); exit(1); \
  }

constexpr int NT = 256;  // threads per block for elementwise kernels

// Y (+)= X · W^T for T tokens; picks the best kernel the config allows.
static void matmul(const Config &cfg, const Weight &W, const float *X, float *Y, int T, int epi = STORE) {
  if (T == 1 && cfg.gemv) {
    int N = epi == SWIGLU ? W.N / 2 : W.N;
#define L(WT)                                                                                          \
  if (epi == STORE) gemv<WT, STORE><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, X, Y, W.K, N);             \
  else if (epi == ACCUM) gemv<WT, ACCUM><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, X, Y, W.K, N);        \
  else gemv<WT, SWIGLU><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, X, Y, W.K, N);
    DISPATCH_WTYPE(W.type, L);
#undef L
    return;
  }
  if (T > 1 && cfg.wmma) {
    dim3 grid(W.N / 128, cdiv(T, 128));
#define L(WT)                                                                               \
  if (epi == ACCUM) gemm_wmma<WT, true><<<grid, 256, 0, g_stream>>>(W.d, X, Y, T, W.K, W.N); \
  else gemm_wmma<WT, false><<<grid, 256, 0, g_stream>>>(W.d, X, Y, T, W.K, W.N);
    DISPATCH_WTYPE(W.type, L);
#undef L
    return;
  }
  if (epi != STORE) throw std::runtime_error("naive matmul has no epilogues");
#define L(WT) matmul_naive<WT><<<cdiv((long)T * W.N, NT), NT, 0, g_stream>>>(W.d, X, Y, T, W.K, W.N)
  DISPATCH_WTYPE(W.type, L);
#undef L
}

// Can the matmul used for T tokens fuse the residual add / SwiGLU into its epilogue?
static bool has_epilogue(const Config &cfg, int T) {
  bool prefill_gemm = false;  // the naive prefill matmul has no epilogue
  prefill_gemm |= cfg.wmma;
  return cfg.fuse && (T == 1 ? cfg.gemv : prefill_gemm);
}

static void rmsnorm(const Config &cfg, const float *x, const float *w, float *y, int T, int D, float eps) {
  if (cfg.norm) {
    rmsnorm_par<<<T, 256, 0, g_stream>>>(x, w, y, D, eps);
    return;
  }
  rmsnorm_naive<<<cdiv(T, NT), NT, 0, g_stream>>>(x, w, y, T, D, eps);
}

// q/k/v projections + rope; leaves roped q in s.q and appends k, v to the cache.
static void qkv_rope(const Config &cfg, const Model &m, State &s, int l, int T, const Rope &rope) {
  const HParams &hp = m.hp;
  const Layer &L = m.layers[l];
  const int hd = hp.head_dim, dkv = hp.n_kv_head * hd;
  if (cfg.fuse) {
    float *qkv = s.k;
    matmul(cfg, L.wqkv, s.xn, qkv, T);
    const int grid = cdiv((long)T * (hp.n_head + 2 * hp.n_kv_head) * hd / 2, NT);
    if (cfg.fa_wmma) {
      rope_kv_fused<<<grid, NT, 0, g_stream>>>(qkv, s.q, s.kc16[l], s.vc16[l], T, hp.n_head, hp.n_kv_head, s.pos, rope,
                                                s.ctx);
      return;
    }
    rope_kv_fused<<<grid, NT, 0, g_stream>>>(qkv, s.q, s.kc[l], s.vc[l], T, hp.n_head, hp.n_kv_head, s.pos, rope, s.ctx);
    return;
  }
  matmul(cfg, L.wq, s.xn, s.q, T);
  matmul(cfg, L.wk, s.xn, s.k, T);
  matmul(cfg, L.wv, s.xn, s.v, T);
  rope_naive<<<cdiv((long)T * hp.n_head * hd / 2, NT), NT, 0, g_stream>>>(s.q, T, hp.n_head, hd, s.pos, rope, true);
  rope_naive<<<cdiv((long)T * hp.n_kv_head * hd / 2, NT), NT, 0, g_stream>>>(s.k, T, hp.n_kv_head, hd, s.pos, rope, false);
  if (cfg.fa_wmma) {
    kv_store_naive<<<cdiv((long)T * dkv, NT), NT, 0, g_stream>>>(s.k, s.v, s.kc16[l], s.vc16[l], T, dkv, s.pos, s.ctx);
    return;
  }
  kv_store_naive<<<cdiv((long)T * dkv, NT), NT, 0, g_stream>>>(s.k, s.v, s.kc[l], s.vc[l], T, dkv, s.pos, s.ctx);
}

static void attention(const Config &cfg, const Model &m, State &s, int l, int T, float scale) {
  const HParams &hp = m.hp;
  const int grid = cdiv((long)T * hp.n_head, 64);
  if (cfg.fa_wmma) {  // the cache is fp16 from here on
    if (T > 1) {
      flash_attn_wmma<<<dim3(cdiv(T, 16), hp.n_kv_head), 128, 0, g_stream>>>(s.q, s.kc16[l], s.vc16[l], s.att, T,
                                                                             hp.n_head, hp.n_kv_head, s.pos, scale,
                                                                             s.ctx);
      return;
    }
    if (cfg.kvdec) {
      attn_decode_split<4><<<dim3(hp.n_kv_head, s.n_chunks), DEC_CHUNK, 0, g_stream>>>(
          s.q, s.kc16[l], s.vc16[l], s.partial, s.max_sum, hp.n_kv_head, s.pos, s.n_chunks, scale, s.ctx);
      attn_decode_merge<<<hp.n_head, 128, 0, g_stream>>>(s.partial, s.max_sum, s.att, s.n_chunks);
      return;
    }
    attention_naive<<<grid, 64, 0, g_stream>>>(s.q, s.kc16[l], s.vc16[l], s.att, s.S, T, hp.n_head, hp.n_kv_head,
                                               hp.head_dim, s.pos, s.ctx, scale);
    return;
  }
  if (cfg.kvdec && T == 1) {
    attn_decode_split<4><<<dim3(hp.n_kv_head, s.n_chunks), DEC_CHUNK, 0, g_stream>>>(
        s.q, s.kc[l], s.vc[l], s.partial, s.max_sum, hp.n_kv_head, s.pos, s.n_chunks, scale, s.ctx);
    attn_decode_merge<<<hp.n_head, 128, 0, g_stream>>>(s.partial, s.max_sum, s.att, s.n_chunks);
    return;
  }
  attention_naive<<<grid, 64, 0, g_stream>>>(s.q, s.kc[l], s.vc[l], s.att, s.S, T, hp.n_head, hp.n_kv_head,
                                             hp.head_dim, s.pos, s.ctx, scale);
}

// s.x += X · W^T (the residual connection)
static void residual_matmul(const Config &cfg, const Weight &W, const float *X, State &s, int T) {
  if (has_epilogue(cfg, T)) {
    matmul(cfg, W, X, s.x, T, ACCUM);
    return;
  }
  matmul(cfg, W, X, s.xn, T);
  add_naive<<<cdiv((long)T * W.N, NT), NT, 0, g_stream>>>(s.x, s.xn, T * W.N);
}

// s.g = silu(xn · Wg^T) * (xn · Wu^T)
static void gate_up(const Config &cfg, const Layer &L, State &s, int T) {
  const int F = L.wg.N;
  if (has_epilogue(cfg, T) && T == 1) {
    matmul(cfg, L.wgu, s.xn, s.g, T, SWIGLU);
    return;
  }
  if (cfg.fuse) {
    matmul(cfg, L.wgu, s.xn, s.u, T);
    swiglu_split<<<cdiv((long)T * F, NT), NT, 0, g_stream>>>(s.u, s.g, T, F);
    return;
  }
  matmul(cfg, L.wg, s.xn, s.g, T);
  matmul(cfg, L.wu, s.xn, s.u, T);
  silu_mul_naive<<<cdiv((long)T * F, NT), NT, 0, g_stream>>>(s.g, s.u, T * F);
}

// Runs the T tokens in s.tok at positions *s.pos.. through the model, leaves
// the last token's logits in s.logits. Launches only (no host sync).
static void forward(const Config &cfg, const Model &m, State &s, int T) {
  const HParams &hp = m.hp;
  const int D = hp.d_model, hd = hp.head_dim;
#define L(WT) \
  embed_naive<WT><<<cdiv((long)T * D, NT), NT, 0, g_stream>>>(m.tok_embd.d, s.tok, s.x, T, D, hp.n_vocab)
  DISPATCH_WTYPE(m.tok_embd.type, L);
#undef L
  Rope rope{powf(hp.rope_base, -2.f / hd), hp.freq_scale, hp.ext_factor, hp.attn_factor,
            hp.corr_lo, hp.corr_hi, hp.temp_scale, hp.temp_floor};
  const float kq_scale = 1.f / sqrtf((float)hd);
  for (int l = 0; l < hp.n_layer; l++) {
    const Layer &L = m.layers[l];
    rmsnorm(cfg, s.x, L.attn_norm, s.xn, T, D, hp.rms_eps);
    qkv_rope(cfg, m, s, l, T, rope);
    attention(cfg, m, s, l, T, kq_scale);
    residual_matmul(cfg, L.wo, s.att, s, T);
    rmsnorm(cfg, s.x, L.ffn_norm, s.xn, T, D, hp.rms_eps);
    gate_up(cfg, L, s, T);
    residual_matmul(cfg, L.wd, s.g, s, T);
  }
  // Only the last token's logits are needed.
  const float *xlast = &view32<float, dyn, dyn>(s.x, T, D)[T - 1, 0];
  rmsnorm(cfg, xlast, m.out_norm, s.xn, 1, D, hp.rms_eps);
  matmul(cfg, m.output, s.xn, s.logits, 1);
}

// Runs the T new tokens at s.tok + s.len. Without a KV cache the model keeps
// nothing from earlier steps, so it reruns all s.len + T tokens from position 0.
static void run_tokens(const Config &cfg, const Model &m, State &s, int T) {
  if (s.cache) {  // earlier tokens' K and V are already in the cache: run only the new ones
    forward(cfg, m, s, T);
    advance_pos<<<1, 1, 0, g_stream>>>(s.pos, T);
    return;
  }
  reset_pos<<<1, 1, 0, g_stream>>>(s.pos);
  s.len += T;
  forward(cfg, m, s, s.len);
}

// One generation step: run the T new tokens, pick the argmax, write it to
// s.tok[s.len] as the next step's input. Returns the token.
static int step(const Config &cfg, const Model &m, State &s, int T, std::vector<float> &logits_host) {
  run_tokens(cfg, m, s, T);
  CHECK(hipGetLastError());
  if (cfg.fuse) {  // argmax on the GPU: 4 bytes come back instead of 512 KB of logits
    argmax_dev<<<1, 1024, 0, g_stream>>>(s.logits, m.hp.n_vocab, s.tok + s.len, s.tok_out);
    CHECK(hipMemcpyAsync(s.tok_out_host, s.tok_out, sizeof(int), hipMemcpyDeviceToHost, g_stream));
    CHECK(hipStreamSynchronize(g_stream));
    return *s.tok_out_host;
  }
  // copy all the logits back and argmax on the host
  logits_host.resize(m.hp.n_vocab);
  CHECK(hipMemcpyAsync(logits_host.data(), s.logits, m.hp.n_vocab * 4, hipMemcpyDeviceToHost, g_stream));
  CHECK(hipStreamSynchronize(g_stream));
  int best = std::max_element(logits_host.begin(), logits_host.end()) - logits_host.begin();
  CHECK(hipMemcpy(s.tok + s.len, &best, sizeof(int), hipMemcpyHostToDevice));
  return best;
}

// New tokens at position pos. Without a cache the pos earlier tokens are rerun
// too, so they stay in s.tok in front of the new ones.
static void set_input(State &s, const int *tokens, int T, int pos) {
  s.len = pos;
  if (s.cache) s.len = 0;
  CHECK(hipMemcpy(s.tok + s.len, tokens, T * sizeof(int), hipMemcpyHostToDevice));
  CHECK(hipMemcpy(s.pos, &pos, sizeof(int), hipMemcpyHostToDevice));
}

static std::vector<int> read_ids(const char *path) {
  std::ifstream f(path);
  std::vector<int> ids;
  for (std::string w; f >> w;) {
    for (auto &c : w) if (c == ',' || c == '[' || c == ']') c = ' ';
    for (char *p = w.data(); *p;) {
      char *end;
      long v = strtol(p, &end, 10);
      if (end == p) { p++; continue; }
      ids.push_back((int)v);
      p = end;
    }
  }
  return ids;
}

static double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: engine MODEL [--level N] gen|bench ...\n"); return 1; }
  int level = 0;
  std::string off;  // --off a,b,...: switch individual optimizations back off (ablations)
  std::vector<std::string> args(argv + 2, argv + argc);
  for (size_t i = 0; i < args.size();) {
    if (args[i] == "--level") { level = std::stoi(args[i + 1]); args.erase(args.begin() + i, args.begin() + i + 2); }
    else if (args[i] == "--off") { off = args[i + 1]; args.erase(args.begin() + i, args.begin() + i + 2); }
    else i++;
  }
  Config cfg = Config::from_level(level);
  for (size_t a = 0, b; a < off.size(); a = b + 1) {
    b = off.find(',', a);
    if (b == std::string::npos) b = off.size();
    std::string o = off.substr(a, b - a);
    if (o == "kvcache") cfg.kvcache = false;
    if (o == "gemv") cfg.gemv = false;
    if (o == "norm") cfg.norm = false;
    if (o == "kvdec") cfg.kvdec = false;
    if (o == "wmma") cfg.wmma = false;
    if (o == "fa_wmma") cfg.fa_wmma = false;
    if (o == "fuse") cfg.fuse = false;
  }
  CHECK(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
  Model m = load_model(argv[1]);
  const int n_vocab = m.hp.n_vocab;
  std::vector<float> logits;

  if (args[0] == "gen") {
    std::vector<int> ids = read_ids(args[1].c_str());
    int n_gen = std::stoi(args[2]);
    int max_T = 4096;  // without a KV cache a step runs the whole sequence
    if (cfg.kvcache) max_T = ids.size();
    State s = make_state(cfg, m, max_T, 4096);
    set_input(s, ids.data(), ids.size(), 0);
    int next = step(cfg, m, s, ids.size(), logits);
    logits.resize(n_vocab);
    CHECK(hipMemcpy(logits.data(), s.logits, n_vocab * 4, hipMemcpyDeviceToHost));
    FILE *f = fopen(args[3].c_str(), "wb");
    fwrite(logits.data(), 4, n_vocab, f);
    fclose(f);
    for (int i = 0; i < n_gen; i++) {
      printf("%d ", next);
      fflush(stdout);
      next = step(cfg, m, s, 1, logits);
    }
    printf("\n");
    return 0;
  }
  if (args[0] == "bench") {
    int n_p = 512, n_g = 128, reps = 3, depth = 0, warmup = 1;
    for (size_t i = 1; i + 1 < args.size(); i += 2) {
      if (args[i] == "-p") n_p = std::stoi(args[i + 1]);
      if (args[i] == "-n") n_g = std::stoi(args[i + 1]);
      if (args[i] == "-r") reps = std::stoi(args[i + 1]);
      if (args[i] == "-d") depth = std::stoi(args[i + 1]);
      if (args[i] == "-w") warmup = std::stoi(args[i + 1]);
    }
    const int ctx = depth + std::max(n_p, n_g) + 16;
    int max_T = ctx;  // without a KV cache a step runs the whole sequence
    if (cfg.kvcache) max_T = std::max(n_p, 1);
    State s = make_state(cfg, m, max_T, ctx);
    std::vector<int> toks(std::max(n_p, 1));
    for (size_t i = 0; i < toks.size(); i++) toks[i] = (int)((i * 2654435761u) % n_vocab);
    // Depth: the KV cache is assumed to already hold `depth` tokens. Their
    // contents don't matter for timing, so we skip actually prefilling them.
    // Without a cache every step reruns those `depth` tokens as well.
    auto run = [&](const char *name, int n, auto body) {
      for (int w = 0; w < warmup; w++) body();
      std::vector<double> ts;
      for (int r = 0; r < reps; r++) {
        double t0 = now();
        body();
        ts.push_back(n / (now() - t0));
      }
      double mean = 0, sd = 0;
      for (double t : ts) mean += t / ts.size();
      for (double t : ts) sd += (t - mean) * (t - mean) / std::max<size_t>(ts.size() - 1, 1);
      printf("level %d%s%s  %s%d @ d%d: %8.2f ± %.2f tok/s\n", cfg.level, off.empty() ? "" : " off=", off.c_str(), name, n, depth, mean, sqrt(sd));
      fflush(stdout);
    };
    if (n_p > 0)
      run("pp", n_p, [&] {
        set_input(s, toks.data(), n_p, depth);
        step(cfg, m, s, n_p, logits);
      });
    if (n_g > 0)
      run("tg", n_g, [&] {
        set_input(s, toks.data(), 1, depth);
        for (int i = 0; i < n_g; i++) step(cfg, m, s, 1, logits);
      });
    return 0;
  }
  return 1;
}
