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
  bool gemv = false;     // 1: decode matmuls: one wave per row, coalesced 16 B loads
  bool norm = false;     // 2: rmsnorm: one block per row
  bool kvdec = false;    // 3: fp16 KV cache + split-K ("flash-decoding") decode attention
  bool wmma = false;     // 4: prefill matmuls: WMMA (matrix core) GEMM
  bool fa_wmma = false;  // 5: prefill attention: flash attention on WMMA
  bool fuse = false;     // 6: merged QKV + gate/up, fused epilogues, device argmax
  static Config from_level(int l) {
    Config c;
    c.level = l;
    c.gemv = l >= 1;
    c.norm = l >= 2;
    c.kvdec = l >= 3;
    c.wmma = l >= 4;
    c.fa_wmma = l >= 5;
    c.fuse = l >= 6;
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
// Element loaders
// ---------------------------------------------------------------------------
__device__ __forceinline__ float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bf16_to_f32(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ uint16_t f32_to_bf16(float f) {  // round to nearest even
  uint32_t u = __float_as_uint(f);
  return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}

template <uint32_t T>
__device__ __forceinline__ float load_w(const void *W, size_t i) {
  if constexpr (T == GGML_F32) return ((const float *)W)[i];
  if constexpr (T == GGML_F16) return (float)((const _Float16 *)W)[i];
  if constexpr (T == GGML_BF16) return bf16_to_f32(((const uint16_t *)W)[i]);
  if constexpr (T == GGML_Q8_0) {
    // block of 32: fp16 scale followed by 32 int8 quants (34 bytes)
    const uint8_t *blk = (const uint8_t *)W + (i / 32) * 34;
    return (float)*(const _Float16 *)blk * (float)((const int8_t *)(blk + 2))[i % 32];
  }
  return 0.f;
}

// ---------------------------------------------------------------------------
// Level 0: naive kernels. One thread per output element, everything fp32.
// `pos` (device) holds the position of the first token of this batch.
// ---------------------------------------------------------------------------
template <uint32_t WT>
__global__ void embed_naive(const void *E, const int *tok, float *x, int T, int D) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * D) return;
  int t = i / D, c = i % D;
  x[i] = load_w<WT>(E, (size_t)tok[t] * D + c);
}

// One thread per row: sum of squares, then scale.
__global__ void rmsnorm_naive(const float *x, const float *w, float *y, int T, int D, float eps) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) return;
  float ss = 0;
  for (int i = 0; i < D; i++) ss += x[t * D + i] * x[t * D + i];
  float inv = rsqrtf(ss / D + eps);
  for (int i = 0; i < D; i++) y[t * D + i] = x[t * D + i] * inv * w[i];
}

// Y[T][N] = X[T][K] · W[N][K]^T, one thread per output.
template <uint32_t WT>
__global__ void matmul_naive(const void *W, const float *X, float *Y, int T, int K, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * N) return;
  int t = i / N, n = i % N;
  float acc = 0;
  for (int k = 0; k < K; k++) acc += load_w<WT>(W, (size_t)n * K + k) * X[(size_t)t * K + k];
  Y[i] = acc;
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

// x: [T][n_heads][hd], in place. If `is_q`, also applies the attention temperature.
__global__ void rope_naive(float *x, int T, int n_heads, int hd, const int *posp, Rope r, bool is_q) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int half = hd / 2;
  if (idx >= T * n_heads * half) return;
  int i = idx % half, t = idx / (half * n_heads);
  int pos = *posp + t;
  float c, s;
  rope_cos_sin(r, pos, i, c, s);
  float *p = x + (size_t)(idx / half) * hd + 2 * i;
  float x0 = p[0], x1 = p[1];
  float scale = is_q ? attn_temp(r, pos) : 1.f;
  p[0] = (x0 * c - x1 * s) * scale;
  p[1] = (x0 * s + x1 * c) * scale;
}

// Copy this batch's K/V rows into the cache (layout [ctx][n_kv*hd] per layer).
template <typename KV>
__global__ void kv_store_naive(const float *k, const float *v, KV *kc, KV *vc, int T, int dkv, const int *posp) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * dkv) return;
  size_t dst = (size_t)*posp * dkv + i;
  kc[dst] = (KV)k[i];
  vc[dst] = (KV)v[i];
}

// One thread per (token, head): scores -> softmax -> weighted sum of V.
// S is scratch space of size T * n_head * ctx.
template <typename KV>
__global__ void attention_naive(const float *q, const KV *kc, const KV *vc, float *out, float *S,
                                int T, int n_head, int n_kv, int hd, const int *posp, int ctx, float scale) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * n_head) return;
  int t = idx / n_head, h = idx % n_head, kvh = h / (n_head / n_kv);
  int n_keys = *posp + t + 1;  // causal: attend to positions 0..pos+t
  const float *qh = q + (size_t)idx * hd;
  float *s = S + (size_t)idx * ctx;
  float mx = -INFINITY;
  for (int j = 0; j < n_keys; j++) {
    const KV *kj = kc + ((size_t)j * n_kv + kvh) * hd;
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
    for (int j = 0; j < n_keys; j++) acc += s[j] * (float)vc[((size_t)j * n_kv + kvh) * hd + d];
    out[(size_t)idx * hd + d] = acc / sum;
  }
}

__global__ void add_naive(float *y, const float *x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}

__global__ void advance_pos(int *pos, int T) { *pos += T; }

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
// Level 1: GEMV for decode. One wave (32 lanes) per output row; each lane
// streams 16 B of weights per step, so a wave reads 512 contiguous bytes.
// ---------------------------------------------------------------------------
template <uint32_t WT>
__device__ __forceinline__ float row_dot(const void *W, size_t row, const float *x, int K, int lane) {
  float acc = 0;
  if constexpr (WT == GGML_BF16) {
    const uint4 *w = (const uint4 *)W + row * (K / 8);
    const float4 *x4 = (const float4 *)x;
#pragma unroll 4
    for (int c = lane; c < K / 8; c += 32) {
      uint4 p = w[c];
      float4 a = x4[2 * c], b = x4[2 * c + 1];
      acc += bf16_lo(p.x) * a.x + bf16_hi(p.x) * a.y + bf16_lo(p.y) * a.z + bf16_hi(p.y) * a.w +
             bf16_lo(p.z) * b.x + bf16_hi(p.z) * b.y + bf16_lo(p.w) * b.z + bf16_hi(p.w) * b.w;
    }
  } else if constexpr (WT == GGML_Q8_0) {
    // one lane per 32-element block; blocks are only 2 B aligned
    const uint8_t *w = (const uint8_t *)W + row * (K / 32) * 34;
#pragma unroll 2
    for (int b = lane; b < K / 32; b += 32) {
      const uint8_t *blk = w + b * 34;
      float d = (float)*(const _Float16 *)blk;
      const uint16_t *qs = (const uint16_t *)(blk + 2);
      const float4 *x4 = (const float4 *)(x + b * 32);
      float s = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        uint16_t lo = qs[2 * i], hi = qs[2 * i + 1];
        float4 xv = x4[i];
        s += (float)(int8_t)(lo & 0xff) * xv.x + (float)(int8_t)(lo >> 8) * xv.y +
             (float)(int8_t)(hi & 0xff) * xv.z + (float)(int8_t)(hi >> 8) * xv.w;
      }
      acc += d * s;
    }
  } else {
    for (int k = lane; k < K; k += 32) acc += load_w<WT>(W, row * K + k) * x[k];
  }
  return wave_sum(acc);
}

// For SWIGLU, W holds gate rows [0, N) followed by up rows [N, 2N).
template <uint32_t WT, int EPI>
__global__ void __launch_bounds__(256) gemv(const void *W, const float *x, float *y, int K, int N) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= N) return;
  float r = row_dot<WT>(W, row, x, K, lane);
  if constexpr (EPI == SWIGLU) r = silu(r) * row_dot<WT>(W, (size_t)row + N, x, K, lane);
  if (lane == 0) y[row] = EPI == ACCUM ? y[row] + r : r;
}

// ---------------------------------------------------------------------------
// Level 2: block-parallel rmsnorm
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) rmsnorm_par(const float *x, const float *w, float *y, int D, float eps) {
  __shared__ float red[32];
  const float4 *x4 = (const float4 *)(x + (size_t)blockIdx.x * D);
  float ss = 0;
  for (int i = threadIdx.x; i < D / 4; i += blockDim.x) {
    float4 v = x4[i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  float inv = rsqrtf(block_reduce<false>(ss, red) / D + eps);
  float4 *y4 = (float4 *)(y + (size_t)blockIdx.x * D);
  const float4 *w4 = (const float4 *)w;
  for (int i = threadIdx.x; i < D / 4; i += blockDim.x) {
    float4 v = x4[i], g = w4[i];
    y4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
  }
}

// ---------------------------------------------------------------------------
// Level 6: fused kernels
// ---------------------------------------------------------------------------
// qkv: [T][dq + 2 dkv] straight out of the merged QKV matmul. Ropes q into
// `q`, ropes k and copies v straight into the KV cache (of element type KV).
template <typename KV>
__global__ void rope_kv_fused(const float *qkv, float *q, KV *kc, KV *vc, int T, int n_head, int n_kv,
                              const int *posp, Rope r) {
  constexpr int HD = 128, HALF = HD / 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = (n_head + 2 * n_kv) * HALF;  // q pairs, k pairs, v pairs per token
  if (idx >= T * pairs) return;
  int t = idx / pairs, p = idx % pairs, head = p / HALF, i = p % HALF;
  int pos = *posp + t, dq = n_head * HD, dkv = n_kv * HD;
  const float *src = qkv + (size_t)t * (dq + 2 * dkv) + head * HD + 2 * i;
  float x0 = src[0], x1 = src[1];
  if (head >= n_head + n_kv) {  // v: plain copy
    KV *dst = vc + (size_t)pos * dkv + (head - n_head - n_kv) * HD + 2 * i;
    dst[0] = (KV)x0; dst[1] = (KV)x1;
    return;
  }
  float c, s;
  rope_cos_sin(r, pos, i, c, s);
  float y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
  if (head < n_head) {
    float sc = attn_temp(r, pos);
    float *dst = q + (size_t)t * dq + head * HD + 2 * i;
    dst[0] = y0 * sc; dst[1] = y1 * sc;
  } else {
    KV *dst = kc + (size_t)pos * dkv + (head - n_head) * HD + 2 * i;
    dst[0] = (KV)y0; dst[1] = (KV)y1;
  }
}

// gu: [T][2N] (gate | up) -> g: [T][N]
__global__ void swiglu_split(const float *gu, float *g, int T, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * N) return;
  int t = i / N, n = i % N;
  g[i] = silu(gu[(size_t)t * 2 * N + n]) * gu[(size_t)t * 2 * N + N + n];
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
// Level 4: WMMA GEMM (RDNA3 matrix cores, bf16 in, fp32 accumulate).
// A standard LDS-tiled WMMA GEMM with bf16 inputs: activations are
// converted fp32 -> bf16 while staging into LDS, weights are copied as is
// (or dequantized from Q8_0). 128x128 block tile, 8 waves in a 2x4 grid.
// ---------------------------------------------------------------------------
typedef short short8 __attribute__((ext_vector_type(8)));
typedef short short16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

template <uint32_t WT>
__device__ __forceinline__ short8 load_w8_bf16(const void *W, size_t row, int K, int k) {
  if constexpr (WT == GGML_BF16) return *(const short8 *)((const uint16_t *)W + row * K + k);
  short8 r;
  if constexpr (WT == GGML_Q8_0) {
    const uint8_t *blk = (const uint8_t *)W + (row * (K / 32) + k / 32) * 34;
    float d = (float)*(const _Float16 *)blk;
    const uint16_t *qs = (const uint16_t *)(blk + 2 + k % 32);
    for (int i = 0; i < 4; i++) {
      uint16_t v = qs[i];
      r[2 * i] = f32_to_bf16(d * (int8_t)(v & 0xff));
      r[2 * i + 1] = f32_to_bf16(d * (int8_t)(v >> 8));
    }
  } else {
    for (int i = 0; i < 8; i++) r[i] = f32_to_bf16(load_w<WT>(W, row * K + k + i));
  }
  return r;
}

template <uint32_t WT, bool ACC>
__global__ void __launch_bounds__(256) gemm_wmma(const void *W, const float *X, float *Y, int T, int K, int N) {
  constexpr int BM = 128, BN = 128, BK = 64, CH = BK / 8;  // 8 x 16 B chunks per LDS row
  __shared__ short8 As[BM * CH], Bs[BN * CH];
  auto slot = [](int r, int c) { return r * CH + (c ^ (r % CH)); };  // XOR swizzle
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave >> 2, wn = wave & 3;  // each wave owns a 64 x 32 piece of the tile
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float8 acc[4][2] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    for (int i = 0; i < BM * CH / 256; i++) {
      int q = tid + i * 256, r = q / CH, c = q % CH;
      short8 a = {};
      if (bm + r < T) {
        const float4 *x4 = (const float4 *)(X + (size_t)(bm + r) * K + k0 + c * 8);
        float4 lo = x4[0], hi = x4[1];
        a = short8{(short)f32_to_bf16(lo.x), (short)f32_to_bf16(lo.y), (short)f32_to_bf16(lo.z),
                   (short)f32_to_bf16(lo.w), (short)f32_to_bf16(hi.x), (short)f32_to_bf16(hi.y),
                   (short)f32_to_bf16(hi.z), (short)f32_to_bf16(hi.w)};
      }
      As[slot(r, c)] = a;
      Bs[slot(r, c)] = load_w8_bf16<WT>(W, bn + r, K, k0 + c * 8);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      short16 a[4], b[2];
      for (int f = 0; f < 4; f++) {
        int r = wm * 64 + f * 16 + (lane & 15);
        a[f] = __builtin_shufflevector(As[slot(r, 2 * kk)], As[slot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7, 8,
                                       9, 10, 11, 12, 13, 14, 15);
      }
      for (int f = 0; f < 2; f++) {
        int r = wn * 32 + f * 16 + (lane & 15);
        b[f] = __builtin_shufflevector(Bs[slot(r, 2 * kk)], Bs[slot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7, 8,
                                       9, 10, 11, 12, 13, 14, 15);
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
        size_t o = (size_t)m * N + n;
        Y[o] = ACC ? Y[o] + acc[i][j][e] : acc[i][j][e];
      }
}

// ---------------------------------------------------------------------------
// Level 3: split-K decode attention ("flash-decoding") over an fp16 KV cache.
// Block (kv head g, split sp) handles keys [sp*CHUNK, (sp+1)*CHUNK) for the
// N_REP query heads sharing g, and writes an unnormalized partial output plus
// its (max, sum); attn_decode_merge combines the splits. The grid covers the
// whole context capacity so that it never changes between steps; splits past
// the current position exit immediately.
// ---------------------------------------------------------------------------
constexpr int DEC_CHUNK = 256;

template <int N_REP>
__global__ void __launch_bounds__(DEC_CHUNK) attn_decode_split(const float *q, const _Float16 *kc, const _Float16 *vc,
                                                              float *opart, float2 *ml, int n_kv, const int *posp,
                                                              int n_splits, float scale) {
  constexpr int HD = 128;
  __shared__ float qs[N_REP][HD];
  __shared__ float ps[N_REP][DEC_CHUNK];
  __shared__ float2 part[4][N_REP][HD / 2];
  __shared__ float red[32];
  const int g = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, h0 = g * N_REP, dkv = n_kv * HD;
  const int n_keys = *posp + 1, j0 = sp * DEC_CHUNK, n = min(DEC_CHUNK, n_keys - j0);
  if (n <= 0) {
    if (tid < N_REP) ml[(h0 + tid) * n_splits + sp] = make_float2(-INFINITY, 0.f);
    return;
  }
  for (int i = tid; i < N_REP * HD; i += DEC_CHUNK) qs[i / HD][i % HD] = q[(size_t)h0 * HD + i] * scale;
  __syncthreads();
  // scores: one key per thread, all N_REP heads at once (K is read once)
  float sc[N_REP];
  for (int h = 0; h < N_REP; h++) sc[h] = -INFINITY;
  if (tid < n) {
    const uint4 *k = (const uint4 *)(kc + (size_t)(j0 + tid) * dkv + g * HD);
    for (int h = 0; h < N_REP; h++) sc[h] = 0;
#pragma unroll 4
    for (int c = 0; c < HD / 8; c++) {
      uint4 raw = k[c];
      const _Float16 *kh = (const _Float16 *)&raw;
      for (int i = 0; i < 8; i++)
        for (int h = 0; h < N_REP; h++) sc[h] += (float)kh[i] * qs[h][c * 8 + i];
    }
  }
  float mx[N_REP], sum[N_REP];
  for (int h = 0; h < N_REP; h++) {
    mx[h] = block_reduce<true>(sc[h], red);
    float p = tid < n ? expf(sc[h] - mx[h]) : 0.f;
    ps[h][tid] = p;
    sum[h] = block_reduce<false>(p, red);
  }
  // P·V: thread owns a pair of dims for every head, keys interleaved 4 ways
  const int dp = tid % (HD / 2), ks = tid / (HD / 2);
  float2 acc[N_REP] = {};
  for (int j = ks; j < n; j += 4) {
    typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
    half2_t v = *(const half2_t *)(vc + (size_t)(j0 + j) * dkv + g * HD + 2 * dp);
    for (int h = 0; h < N_REP; h++) {
      acc[h].x += ps[h][j] * (float)v[0];
      acc[h].y += ps[h][j] * (float)v[1];
    }
  }
  for (int h = 0; h < N_REP; h++) part[ks][h][dp] = acc[h];
  __syncthreads();
  if (ks == 0) {
    for (int h = 0; h < N_REP; h++) {
      float2 o = part[0][h][dp];
      for (int i = 1; i < 4; i++) { o.x += part[i][h][dp].x; o.y += part[i][h][dp].y; }
      ((float2 *)(opart + ((size_t)(h0 + h) * n_splits + sp) * HD))[dp] = o;
    }
    if (dp < N_REP) ml[(h0 + dp) * n_splits + sp] = make_float2(mx[dp], sum[dp]);
  }
}

// One block (128 threads = head dims) per query head.
__global__ void __launch_bounds__(128) attn_decode_merge(const float *opart, const float2 *ml, float *out, int n_splits) {
  constexpr int HD = 128;
  const int h = blockIdx.x, d = threadIdx.x;
  float M = -INFINITY;
  for (int sp = 0; sp < n_splits; sp++) M = fmaxf(M, ml[h * n_splits + sp].x);
  float num = 0, den = 0;
  for (int sp = 0; sp < n_splits; sp++) {
    float2 v = ml[h * n_splits + sp];
    if (v.x == -INFINITY) continue;
    float w = expf(v.x - M);
    num += w * opart[((size_t)h * n_splits + sp) * HD + d];
    den += w * v.y;
  }
  out[(size_t)h * HD + d] = num / den;
}

// ---------------------------------------------------------------------------
// Level 5: flash attention for prefill on WMMA (fp16 in, fp32 accumulate).
// Block = one KV head x 16 tokens, 4 waves: wave w is query head g*4 + w, so
// the 4 GQA heads share every K/V tile in LDS. Per 64-key tile, each wave
// does S = Q K^T (4 x 8 WMMAs), the online softmax on the accumulators,
// stages P through LDS (accumulator layout != A-operand layout), then
// O += P V (4 x 8 WMMAs) with V stored transposed in LDS. All three LDS
// tiles use the XOR swizzle from the GEMM.
// ---------------------------------------------------------------------------
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));

__global__ void __launch_bounds__(128) flash_attn_wmma(const float *q, const _Float16 *kc, const _Float16 *vc,
                                                      float *out, int T, int n_head, int n_kv, const int *posp,
                                                      float scale) {
  constexpr int N_REP = 4, HD = 128, TQ = 16, KT = 64;
  constexpr int KCH = HD / 8, VCH = KT / 8;  // 16 B chunks per row of Ks / of Vt and Ps
  __shared__ half8 Ks[KT * KCH];             // [key][dim]
  __shared__ half8 Vt[HD * VCH];             // [dim][key]
  __shared__ half8 Ps[N_REP][TQ * VCH];      // per wave: [query row][key]
  auto kslot = [](int r, int c) { return r * KCH + (c ^ (r % KCH)); };
  auto vslot = [](int r, int c) { return r * VCH + (c ^ (r % VCH)); };
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, col = lane & 15, half_ = lane >> 4;
  const int g = blockIdx.y, h = g * N_REP + w, t0 = blockIdx.x * TQ;
  const int pos0 = *posp, dkv = n_kv * HD;
  const int n_keys = pos0 + min(t0 + TQ, T);

  // Q as A operands: lane holds query row `col`, 16 dims per k-step.
  half16 qa[HD / 16];
  {
    const float4 *qr = (const float4 *)(q + ((size_t)min(t0 + col, T - 1) * n_head + h) * HD);
    for (int kk = 0; kk < HD / 16; kk++)
      for (int i = 0; i < 4; i++) {
        float4 v = qr[kk * 4 + i];
        qa[kk][4 * i] = (_Float16)(v.x * scale); qa[kk][4 * i + 1] = (_Float16)(v.y * scale);
        qa[kk][4 * i + 2] = (_Float16)(v.z * scale); qa[kk][4 * i + 3] = (_Float16)(v.w * scale);
      }
  }
  // Accumulator element e of a lane is row 2e + half_, column col.
  float8 o[HD / 16] = {};
  float m[8], l[8];
  for (int e = 0; e < 8; e++) { m[e] = -INFINITY; l[e] = 0.f; }

  for (int j0 = 0; j0 < n_keys; j0 += KT) {
    for (int i = tid; i < KT * KCH; i += 128) {
      int r = i / KCH, c = i % KCH;
      half8 kv = {}, vv = {};
      if (j0 + r < n_keys) {
        kv = *(const half8 *)(kc + (size_t)(j0 + r) * dkv + g * HD + c * 8);
        vv = *(const half8 *)(vc + (size_t)(j0 + r) * dkv + g * HD + c * 8);
      }
      Ks[kslot(r, c)] = kv;
      _Float16 *vt = (_Float16 *)Vt;
      for (int e = 0; e < 8; e++) vt[vslot(c * 8 + e, r / 8) * 8 + r % 8] = vv[e];
    }
    __syncthreads();

    float8 s[KT / 16] = {};
    for (int nt = 0; nt < KT / 16; nt++)
      for (int kk = 0; kk < HD / 16; kk++) {
        int r = nt * 16 + col;
        half16 b = __builtin_shufflevector(Ks[kslot(r, 2 * kk)], Ks[kslot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                           10, 11, 12, 13, 14, 15);
        s[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[kk], b, s[nt]);
      }

    _Float16 *ps = (_Float16 *)Ps[w];
    for (int e = 0; e < 8; e++) {
      const int row = 2 * e + half_, last = pos0 + t0 + row;  // causal limit of this row
      float mx = -INFINITY;
      for (int nt = 0; nt < KT / 16; nt++) {
        if (j0 + nt * 16 + col > last) s[nt][e] = -INFINITY;
        mx = fmaxf(mx, s[nt][e]);
      }
      for (int off = 1; off < 16; off *= 2) mx = fmaxf(mx, __shfl_xor(mx, off));  // across the 16 columns
      float mnew = fmaxf(m[e], mx), alpha = expf(m[e] - mnew);
      m[e] = mnew;
      l[e] *= alpha;  // l stays a per-lane partial sum; reduced once at the end
      for (int nt = 0; nt < HD / 16; nt++) o[nt][e] *= alpha;
      for (int nt = 0; nt < KT / 16; nt++) {
        float p = expf(s[nt][e] - mnew);
        l[e] += p;
        int key = nt * 16 + col;
        ps[vslot(row, key / 8) * 8 + key % 8] = (_Float16)p;
      }
    }
    __syncthreads();

    for (int kk = 0; kk < KT / 16; kk++) {
      half16 a = __builtin_shufflevector(Ps[w][vslot(col, 2 * kk)], Ps[w][vslot(col, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6,
                                         7, 8, 9, 10, 11, 12, 13, 14, 15);
      for (int nt = 0; nt < HD / 16; nt++) {
        int r = nt * 16 + col;
        half16 b = __builtin_shufflevector(Vt[vslot(r, 2 * kk)], Vt[vslot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
                                           10, 11, 12, 13, 14, 15);
        o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o[nt]);
      }
    }
    __syncthreads();
  }
  for (int e = 0; e < 8; e++) {
    float lt = l[e];
    for (int off = 1; off < 16; off *= 2) lt += __shfl_xor(lt, off);
    int t = t0 + 2 * e + half_;
    if (t >= T) continue;
    float *orow = out + ((size_t)t * n_head + h) * HD;
    for (int nt = 0; nt < HD / 16; nt++) orow[nt * 16 + col] = o[nt][e] / lt;
  }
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
  int *tok_out, *tok_out_host;
  float *x, *xn, *q, *k, *v, *att, *g, *u, *logits;
  float *S;  // attention scores scratch for the naive / block attention
  std::vector<float *> kc, vc;
  std::vector<_Float16 *> kc16, vc16;  // fp16 KV cache (replaces kc, vc)
  int n_splits;                        // split-K decode attention partials:
  float *opart;                        //   [n_head][n_splits][hd]
  float2 *ml;                          //   [n_head][n_splits] (max, sum)
};

static State make_state(const Config &cfg, const Model &m, int max_T, int ctx) {
  const HParams &hp = m.hp;
  State s;
  s.max_T = max_T;
  s.ctx = ctx;
  int dq = hp.n_head * hp.head_dim, dkv = hp.n_kv_head * hp.head_dim;
  auto alloc = [](size_t n) { float *p; CHECK(hipMalloc(&p, n * sizeof(float))); return p; };
  CHECK(hipMalloc(&s.tok, max_T * sizeof(int)));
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
    for (int l = 0; l < hp.n_layer; l++) {
      _Float16 *k, *v;
      CHECK(hipMalloc(&k, (size_t)ctx * dkv * 2));
      CHECK(hipMalloc(&v, (size_t)ctx * dkv * 2));
      s.kc16.push_back(k);
      s.vc16.push_back(v);
    }
    s.n_splits = cdiv(ctx, DEC_CHUNK);
    s.opart = alloc((size_t)hp.n_head * s.n_splits * hp.head_dim);
    CHECK(hipMalloc(&s.ml, (size_t)hp.n_head * s.n_splits * sizeof(float2)));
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
    if (cfg.kvdec) {
      rope_kv_fused<<<grid, NT, 0, g_stream>>>(qkv, s.q, s.kc16[l], s.vc16[l], T, hp.n_head, hp.n_kv_head, s.pos, rope);
      return;
    }
    rope_kv_fused<<<grid, NT, 0, g_stream>>>(qkv, s.q, s.kc[l], s.vc[l], T, hp.n_head, hp.n_kv_head, s.pos, rope);
    return;
  }
  matmul(cfg, L.wq, s.xn, s.q, T);
  matmul(cfg, L.wk, s.xn, s.k, T);
  matmul(cfg, L.wv, s.xn, s.v, T);
  rope_naive<<<cdiv((long)T * hp.n_head * hd / 2, NT), NT, 0, g_stream>>>(s.q, T, hp.n_head, hd, s.pos, rope, true);
  rope_naive<<<cdiv((long)T * hp.n_kv_head * hd / 2, NT), NT, 0, g_stream>>>(s.k, T, hp.n_kv_head, hd, s.pos, rope, false);
  if (cfg.kvdec) {
    kv_store_naive<<<cdiv((long)T * dkv, NT), NT, 0, g_stream>>>(s.k, s.v, s.kc16[l], s.vc16[l], T, dkv, s.pos);
    return;
  }
  kv_store_naive<<<cdiv((long)T * dkv, NT), NT, 0, g_stream>>>(s.k, s.v, s.kc[l], s.vc[l], T, dkv, s.pos);
}

static void attention(const Config &cfg, const Model &m, State &s, int l, int T, float scale) {
  const HParams &hp = m.hp;
  const int grid = cdiv((long)T * hp.n_head, 64);
  if (cfg.kvdec) {  // the cache is fp16 from here on
    if (T == 1) {
      attn_decode_split<4><<<dim3(hp.n_kv_head, s.n_splits), DEC_CHUNK, 0, g_stream>>>(
          s.q, s.kc16[l], s.vc16[l], s.opart, s.ml, hp.n_kv_head, s.pos, s.n_splits, scale);
      attn_decode_merge<<<hp.n_head, 128, 0, g_stream>>>(s.opart, s.ml, s.att, s.n_splits);
      return;
    }
    if (cfg.fa_wmma) {
      flash_attn_wmma<<<dim3(cdiv(T, 16), hp.n_kv_head), 128, 0, g_stream>>>(s.q, s.kc16[l], s.vc16[l], s.att, T,
                                                                             hp.n_head, hp.n_kv_head, s.pos, scale);
      return;
    }
    attention_naive<<<grid, 64, 0, g_stream>>>(s.q, s.kc16[l], s.vc16[l], s.att, s.S, T, hp.n_head, hp.n_kv_head,
                                               hp.head_dim, s.pos, s.ctx, scale);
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
#define L(WT) embed_naive<WT><<<cdiv((long)T * D, NT), NT, 0, g_stream>>>(m.tok_embd.d, s.tok, s.x, T, D)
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
  const float *xlast = s.x + (size_t)(T - 1) * D;
  rmsnorm(cfg, xlast, m.out_norm, s.xn, 1, D, hp.rms_eps);
  matmul(cfg, m.output, s.xn, s.logits, 1);
}

// One generation step: forward over the T tokens in s.tok, pick the argmax,
// write it to s.tok[0], advance *s.pos by T. Returns the token.
static int step(const Config &cfg, const Model &m, State &s, int T, std::vector<float> &logits_host) {
  forward(cfg, m, s, T);
  advance_pos<<<1, 1, 0, g_stream>>>(s.pos, T);
  CHECK(hipGetLastError());
  if (cfg.fuse) {  // argmax on the GPU: 4 bytes come back instead of 512 KB of logits
    argmax_dev<<<1, 1024, 0, g_stream>>>(s.logits, m.hp.n_vocab, s.tok, s.tok_out);
    CHECK(hipMemcpyAsync(s.tok_out_host, s.tok_out, sizeof(int), hipMemcpyDeviceToHost, g_stream));
    CHECK(hipStreamSynchronize(g_stream));
    return *s.tok_out_host;
  }
  // copy all the logits back and argmax on the host
  logits_host.resize(m.hp.n_vocab);
  CHECK(hipMemcpyAsync(logits_host.data(), s.logits, m.hp.n_vocab * 4, hipMemcpyDeviceToHost, g_stream));
  CHECK(hipStreamSynchronize(g_stream));
  int best = std::max_element(logits_host.begin(), logits_host.end()) - logits_host.begin();
  CHECK(hipMemcpy(s.tok, &best, sizeof(int), hipMemcpyHostToDevice));
  return best;
}

static void set_input(State &s, const int *tokens, int T, int pos) {
  CHECK(hipMemcpy(s.tok, tokens, T * sizeof(int), hipMemcpyHostToDevice));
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
    if (o == "gemv") cfg.gemv = false;
    if (o == "norm") cfg.norm = false;
    if (o == "kvdec") cfg.kvdec = false;
    if (o == "wmma") cfg.wmma = false;
    if (o == "fa_wmma") cfg.fa_wmma = false;
    if (o == "fuse") cfg.fuse = false;
  }
  if (cfg.fa_wmma && !cfg.kvdec) { fprintf(stderr, "fa_wmma needs the fp16 KV cache (kvdec)\n"); return 1; }
  CHECK(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
  Model m = load_model(argv[1]);
  const int n_vocab = m.hp.n_vocab;
  std::vector<float> logits;

  if (args[0] == "gen") {
    std::vector<int> ids = read_ids(args[1].c_str());
    int n_gen = std::stoi(args[2]);
    State s = make_state(cfg, m, ids.size(), 4096);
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
    State s = make_state(cfg, m, std::max(n_p, 1), depth + std::max(n_p, n_g) + 16);
    std::vector<int> toks(std::max(n_p, 1));
    for (size_t i = 0; i < toks.size(); i++) toks[i] = (int)((i * 2654435761u) % n_vocab);
    // Depth: the KV cache is assumed to already hold `depth` tokens. Their
    // contents don't matter for timing, so we skip actually prefilling them.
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
