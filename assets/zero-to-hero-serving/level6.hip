// zero-to-hero, part 3: serving. Part 2's batched engine behind a minimal HTTP
// server that speaks a small subset of llama-server's /completion API
// (token-id prompts, n_predict, stream), plus a request scheduler.
//
//   engine MODEL [--level N] serve [--port 8080] [--slots 32] [--ctx 3072]
//   engine MODEL bbench|bgen ...   (part 2's modes, unchanged)
//
// --level N switches on the first N serving optimizations (0 = static
// batching over fixed KV slots).
#include <hip/hip_runtime.h>
#include <type_traits>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <unordered_map>
#include <mutex>
#include <thread>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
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
// Configuration. Part 2's batching optimizations are always on; the serving
// optimizations are switched on level by level, in the order the post
// introduces them.
// ---------------------------------------------------------------------------
struct Config {
  int level = 0;
  // part 2 (always on)
  bool batch = true, wgemv = true, gemv_nb = true, q8raw = true, ashare = true;
  // part 3
  bool cont = false;  // 1: continuous batching
  bool paged = false;  // 2: paged KV cache
  bool chunked = false;  // 3: chunked prefill, mixed into the decode steps
  bool prefix = false;  // 4: prefix caching: share KV blocks of common prompt prefixes
  bool kv8 = false;     // 5: 8-bit KV cache (int8, an fp16 scale per 32 values)
  bool spec = false;    // 6: speculative decoding, drafts by prompt lookup
  int spec_k = 7;       // longest draft
  static Config from_level(int l) {
    Config c;
    c.level = l;
    c.cont = l >= 1;
    c.paged = l >= 2;
    c.chunked = l >= 3;
    c.prefix = l >= 4;
    c.kv8 = l >= 5;
    c.spec = l >= 6;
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
// Building blocks from part 1 (unchanged)
// ---------------------------------------------------------------------------
template <uint32_t WT>
__global__ void embed(const void *E, const int *tok, float *x, int T, int D) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * D) return;
  int t = i / D, c = i % D;
  x[i] = load_w<WT>(E, (size_t)tok[t] * D + c);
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
// GEMV from part 1. One wave (32 lanes) per output row; each lane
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
  }
  else {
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
// Block-parallel rmsnorm from part 1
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
// Where token `pos` of sequence `seq` lives in the KV cache. With fixed slots
// (levels 0-1) every sequence owns `ctx` consecutive cache rows. With paging
// (level 2) the cache is a pool of KV_BLOCK-token blocks and each sequence has
// a block table: row max_blocks * seq + i holds the pool block of its i-th
// KV_BLOCK positions.
// ---------------------------------------------------------------------------
constexpr int KV_BLOCK = 16;
struct KVLayout {
  int ctx;                                   // slots per sequence (fixed layout)
  const int *btab = nullptr;
  int max_blocks = 0;
  __device__ __forceinline__ size_t slot(int seq, int pos) const {
    if (btab) return (size_t)btab[seq * max_blocks + pos / KV_BLOCK] * KV_BLOCK + pos % KV_BLOCK;
    return (size_t)seq * ctx + pos;
  }
};

// Reading the KV cache: 8 (or 2) consecutive values of a cache row as floats.
// sc is unused for fp16; for the 8-bit cache it holds one scale per 32 values.
__device__ __forceinline__ void kv_load8(const _Float16 *c, const _Float16 *, size_t off, float (&f)[8]) {
  uint4 raw = *(const uint4 *)(c + off);
  const _Float16 *h = (const _Float16 *)&raw;
  for (int i = 0; i < 8; i++) f[i] = (float)h[i];
}
__device__ __forceinline__ float2 kv_load2(const _Float16 *c, const _Float16 *, size_t off) {
  return make_float2((float)c[off], (float)c[off + 1]);
}
__device__ __forceinline__ void kv_load8(const int8_t *c, const _Float16 *sc, size_t off, float (&f)[8]) {
  int2 raw = *(const int2 *)(c + off);
  const int8_t *q = (const int8_t *)&raw;
  const float d = (float)sc[off / 32];
  for (int i = 0; i < 8; i++) f[i] = d * q[i];
}
__device__ __forceinline__ float2 kv_load2(const int8_t *c, const _Float16 *sc, size_t off) {
  const float d = (float)sc[off / 32];
  return make_float2(d * c[off], d * c[off + 1]);
}

// ---------------------------------------------------------------------------
// Fused kernels from part 1 (now per-token positions / sequences)
// ---------------------------------------------------------------------------
// qkv: [T][dq + 2 dkv] straight out of the merged QKV matmul. Ropes q into
// `q`, ropes k and copies v into the KV cache. Token t is at position tpos[t]
// of sequence tseq[t]; each sequence owns `ctx` slots of the cache.
template <typename KV>
__global__ void rope_kv_fused(const float *qkv, float *q, KV *kc, KV *vc, int T, int n_head, int n_kv,
                              const int *tpos, const int *tseq, KVLayout kv, Rope r) {
  constexpr int HD = 128, HALF = HD / 2;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int pairs = (n_head + 2 * n_kv) * HALF;  // q pairs, k pairs, v pairs per token
  if (idx >= T * pairs) return;
  int t = idx / pairs, p = idx % pairs, head = p / HALF, i = p % HALF;
  int pos = tpos[t], dq = n_head * HD, dkv = n_kv * HD;
  size_t slot = kv.slot(tseq[t], pos);
  const float *src = qkv + (size_t)t * (dq + 2 * dkv) + head * HD + 2 * i;
  float x0 = src[0], x1 = src[1];
  if (head >= n_head + n_kv) {  // v: plain copy
    KV *dst = vc + slot * dkv + (head - n_head - n_kv) * HD + 2 * i;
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
    KV *dst = kc + slot * dkv + (head - n_head) * HD + 2 * i;
    dst[0] = (KV)y0; dst[1] = (KV)y1;
  }
}

// Level 5: rope_kv_fused for the 8-bit cache. A wave handles one head of one
// token, 4 values per lane, so the 8 lanes of each 32-value block find its
// largest magnitude with 3 shuffles; that sets the block's scale.
__global__ void rope_kv_q8(const float *qkv, float *q, int8_t *kq, int8_t *vq, _Float16 *ksc, _Float16 *vsc, int T,
                           int n_head, int n_kv, const int *tpos, const int *tseq, KVLayout kv, Rope r) {
  constexpr int HD = 128;
  const int heads = n_head + 2 * n_kv, lane = threadIdx.x % 32;
  const int idx = (blockIdx.x * blockDim.x + threadIdx.x) / 32;  // (token, head)
  if (idx >= T * heads) return;
  const int t = idx / heads, head = idx % heads, pos = tpos[t], dq = n_head * HD, dkv = n_kv * HD;
  const float4 x = *(const float4 *)(qkv + (size_t)t * (dq + 2 * dkv) + head * HD + 4 * lane);
  float y[4] = {x.x, x.y, x.z, x.w};
  if (head < n_head + n_kv) {  // q and k get rope: pairs (2 lane, 2 lane + 1)
    for (int p = 0; p < 2; p++) {
      float c, sn;
      rope_cos_sin(r, pos, 2 * lane + p, c, sn);
      const float a = y[2 * p], b = y[2 * p + 1];
      y[2 * p] = a * c - b * sn;
      y[2 * p + 1] = a * sn + b * c;
    }
  }
  if (head < n_head) {  // q stays fp32
    const float sc = attn_temp(r, pos);
    *(float4 *)(q + (size_t)t * dq + head * HD + 4 * lane) = make_float4(y[0] * sc, y[1] * sc, y[2] * sc, y[3] * sc);
    return;
  }
  float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
  for (int o = 1; o < 8; o *= 2) amax = fmaxf(amax, __shfl_xor(amax, o));  // within the 32-value block
  const float d = amax / 127.f, inv = d > 0 ? 1.f / d : 0.f;
  const bool is_k = head < n_head + n_kv;
  const size_t off = kv.slot(tseq[t], pos) * dkv + (head - n_head - (is_k ? 0 : n_kv)) * HD + 4 * lane;
  char4 qv = make_char4((int8_t)rintf(y[0] * inv), (int8_t)rintf(y[1] * inv), (int8_t)rintf(y[2] * inv),
                        (int8_t)rintf(y[3] * inv));
  *(char4 *)((is_k ? kq : vq) + off) = qv;
  if (lane % 8 == 0) (is_k ? ksc : vsc)[off / 32] = (_Float16)d;
}

// y[i] = x[rows[i]] for the rows that need logits.
__global__ void gather_rows(const float *x, const int *rows, float *y, int D) {
  const float *src = x + (size_t)rows[blockIdx.x] * D;
  for (int i = threadIdx.x; i < D; i += blockDim.x) y[(size_t)blockIdx.x * D + i] = src[i];
}

// gu: [T][2N] (gate | up) -> g: [T][N]
__global__ void swiglu_split(const float *gu, float *g, int T, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * N) return;
  int t = i / N, n = i % N;
  g[i] = silu(gu[(size_t)t * 2 * N + n]) * gu[(size_t)t * 2 * N + N + n];
}

// One block per row of logits: argmax, written into tok[row] (the next step's
// input) and tok_out[row] (what the host reads back).
__global__ void __launch_bounds__(1024) argmax_dev(const float *logits, int n, int *tok, int *tok_out) {
  logits += (size_t)blockIdx.x * n;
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
    if (lane == 0) { tok[blockIdx.x] = bi; tok_out[blockIdx.x] = bi; }
  }
}

// ---------------------------------------------------------------------------
// WMMA GEMM from part 1 (RDNA3 matrix cores, bf16 in, fp32 accumulate).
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
  }
  else {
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
// Split-K decode attention from part 1, batched: grid z = token of the batch.
// Block (kv head g, split sp) handles keys [sp*CHUNK, (sp+1)*CHUNK) for the
// N_REP query heads sharing g, and writes an unnormalized partial output plus
// its (max, sum); attn_decode_merge combines the splits. The grid covers the
// whole context capacity so that it never changes between steps; splits past
// the current position exit immediately.
// ---------------------------------------------------------------------------
constexpr int DEC_CHUNK = 256;

// Token b of the batch belongs to sequence tseq[b] and sits at position
// tpos[b], so it attends to that sequence's first tpos[b] + 1 cache slots.
template <int N_REP, typename KVT>
__global__ void __launch_bounds__(DEC_CHUNK) attn_decode_split(const float *q, const KVT *kc, const KVT *vc,
                                                              const _Float16 *ksc, const _Float16 *vsc,
                                                              float *opart, float2 *ml, int n_kv, const int *tpos,
                                                              const int *tseq, KVLayout kv, int n_splits, float scale) {
  constexpr int HD = 128;
  __shared__ float qs[N_REP][HD];
  __shared__ float ps[N_REP][DEC_CHUNK];
  __shared__ float2 part[4][N_REP][HD / 2];
  __shared__ float red[32];
  const int g = blockIdx.x, sp = blockIdx.y, b = blockIdx.z, tid = threadIdx.x, dkv = n_kv * HD;
  const int h0 = b * n_kv * N_REP + g * N_REP;  // first of this block's query heads, counting over the batch
  const int n_keys = tpos[b] + 1, j0 = sp * DEC_CHUNK, n = min(DEC_CHUNK, n_keys - j0);
  const int seq = tseq[b];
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
    const size_t krow = kv.slot(seq, j0 + tid) * dkv + g * HD;
    for (int h = 0; h < N_REP; h++) sc[h] = 0;
#pragma unroll 4
    for (int c = 0; c < HD / 8; c++) {
      float kf[8];
      kv_load8(kc, ksc, krow + c * 8, kf);
      for (int i = 0; i < 8; i++)
        for (int h = 0; h < N_REP; h++) sc[h] += kf[i] * qs[h][c * 8 + i];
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
    const float2 v = kv_load2(vc, vsc, kv.slot(seq, j0 + j) * dkv + g * HD + 2 * dp);
    for (int h = 0; h < N_REP; h++) {
      acc[h].x += ps[h][j] * v.x;
      acc[h].y += ps[h][j] * v.y;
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

// One block (128 threads = head dims) per query head of each token.
__global__ void __launch_bounds__(128) attn_decode_merge(const float *opart, const float2 *ml, float *out, int n_splits) {
  constexpr int HD = 128;
  const int h = blockIdx.y * gridDim.x + blockIdx.x, d = threadIdx.x;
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
// Prefill flash attention from part 1 (one sequence per call) (fp16 in, fp32 accumulate).
// Block = one KV head x 16 tokens, 4 waves: wave w is query head g*4 + w, so
// the 4 GQA heads share every K/V tile in LDS. Per 64-key tile, each wave
// does S = Q K^T (4 x 8 WMMAs), the online softmax on the accumulators,
// stages P through LDS (accumulator layout != A-operand layout), then
// O += P V (4 x 8 WMMAs) with V stored transposed in LDS. All three LDS
// tiles use the XOR swizzle from the GEMM.
// ---------------------------------------------------------------------------
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));

template <typename KVT>
__global__ void __launch_bounds__(128) flash_attn_wmma(const float *q, const KVT *kc, const KVT *vc,
                                                      const _Float16 *ksc, const _Float16 *vsc,
                                                      float *out, int T, int n_head, int n_kv, const int *posp,
                                                      int seq, KVLayout kv, float scale) {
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
      half8 kvv = {}, vv = {};
      if (j0 + r < n_keys) {
        const size_t row = kv.slot(seq, j0 + r) * dkv + g * HD + c * 8;
        float kf[8], vf[8];
        kv_load8(kc, ksc, row, kf);
        kv_load8(vc, vsc, row, vf);
        for (int e = 0; e < 8; e++) { kvv[e] = (_Float16)kf[e]; vv[e] = (_Float16)vf[e]; }
      }
      Ks[kslot(r, c)] = kvv;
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
// Level 2: the "WMMA GEMV". For a skinny GEMM (T <= 64 rows) the work is
// streaming the weights, and no two waves share a weight column. Each wave
// owns 16 output columns, streams its 16 weight rows with the next 64-k tile
// always in flight, and does the multiply with WMMA against MF 16-row
// fragments of the (bf16) activations. Split-K over grid z gives enough waves.
// The weight tile is loaded coalesced (a wave instruction reads 4 rows x 128
// contiguous bytes) and re-laid-out through a wave-private LDS tile, exactly
// the coalescing lesson of part 1's GEMV.
// ---------------------------------------------------------------------------
// X (fp32, [T][K]) -> Xb (bf16, [T_pad][K]), zero-padding rows T..T_pad.
__global__ void to_bf16_pad(const float *X, uint16_t *Xb, int T, int T_pad, int K) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T_pad * K) return;
  Xb[i] = i < (size_t)T * K ? f32_to_bf16(X[i]) : 0;
}

// The prefetch buffer: 8 weights as loaded, converted to bf16 when they're
// written to LDS.
template <uint32_t WT> struct Raw8 {
  short8 v;
  __device__ void load(const void *W, size_t row, int K, int k) { v = load_w8_bf16<WT>(W, row, K, k); }
  __device__ short8 bf16() const { return v; }
};
// Level 4: for Q8_0 the load helper above dequantizes to bf16 as it loads, so
// the prefetch of the next tile has to wait for the data right away. Keep the
// Q8_0 chunk raw (4 x 2 B quants + the block's scale) until it goes into LDS.
template <> struct Raw8<GGML_Q8_0> {
  ushort4 q;
  _Float16 d;
  __device__ void load(const void *W, size_t row, int K, int k) {
    const uint8_t *blk = (const uint8_t *)W + (row * (K / 32) + k / 32) * 34;
    d = *(const _Float16 *)blk;
    const uint16_t *qs = (const uint16_t *)(blk + 2 + k % 32);
    q = make_ushort4(qs[0], qs[1], qs[2], qs[3]);
  }
  __device__ short8 bf16() const {
    const uint16_t u[4] = {q.x, q.y, q.z, q.w};
    short8 r;
    for (int i = 0; i < 4; i++) {
      r[2 * i] = f32_to_bf16((float)d * (int8_t)(u[i] & 0xff));
      r[2 * i + 1] = f32_to_bf16((float)d * (int8_t)(u[i] >> 8));
    }
    return r;
  }
};

template <uint32_t WT, bool ACC, int MF, int KT>
__global__ void __launch_bounds__(256) gemm_skinny(const void *W, const uint16_t *Xb, float *Y, int T, int K, int N,
                                                   int kslice) {
  constexpr int CH = KT / 8, LOADS = 16 * CH / 32;  // 16 rows x KT k per wave and tile
  __shared__ short8 Ws[8][16 * CH];      // one 16-row x KT-k weight tile per wave
  auto slot = [](int r, int c) { return r * CH + (c ^ (r % CH)); };
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * 8 + wave) * 16;
  const bool live = n0 < N;
  const int kbeg = blockIdx.z * kslice, kend = min(K, kbeg + kslice);
  const int r = lane & 15;               // the operand row this lane reads back
  constexpr int RPL = 32 / CH;           // rows covered by one coalesced load instruction
  const int lr = lane / CH, lc = lane % CH;
  float8 acc[MF] = {};
  Raw8<WT> w[LOADS];
  auto load = [&](int k0) {
    if (live)
      for (int i = 0; i < LOADS; i++) w[i].load(W, n0 + RPL * i + lr, K, k0 + lc * 8);
  };
  load(kbeg);
  for (int k0 = kbeg; k0 < kend; k0 += KT) {
    __syncthreads();
    for (int i = 0; i < LOADS; i++) Ws[wave][slot(RPL * i + lr, lc)] = live ? w[i].bf16() : short8{};
    __syncthreads();
    if (k0 + KT < kend) load(k0 + KT);   // next tile in flight during the WMMAs
#pragma unroll
    for (int kk = 0; kk < KT / 16; kk++) {
      short16 b = __builtin_shufflevector(Ws[wave][slot(r, 2 * kk)], Ws[wave][slot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5,
                                          6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
      for (int f = 0; f < MF; f++) {
        const short16 a = *(const short16 *)(Xb + (size_t)(f * 16 + r) * K + k0 + kk * 16);
        acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc[f]);
      }
    }
  }
  if (!live) return;
  // accumulator element e of a lane is row 2e + lane/16 (a token), column lane%16 (an output)
  for (int f = 0; f < MF; f++)
    for (int e = 0; e < 8; e++) {
      int m = f * 16 + 2 * e + (lane >> 4);
      if (m >= T) continue;
      size_t o = (size_t)m * N + n0 + r;
      if (gridDim.z > 1) unsafeAtomicAdd(&Y[o], acc[f][e]);
      else Y[o] = ACC ? Y[o] + acc[f][e] : acc[f][e];
    }
}

// ---------------------------------------------------------------------------
// Level 5: the WMMA GEMV with the activations shared through LDS. In level 2
// every wave loads the batch's activation fragments itself, straight from
// cache, with the same 16-rows-per-instruction pattern the weights had before
// coalescing; at MF = 4 that's 4x more activation bytes than weight bytes per
// wave. Here the block loads each MF*16-row x KT-k activation tile once,
// coalesced, and all 8 waves read their fragments from LDS.
// ---------------------------------------------------------------------------
template <uint32_t WT, bool ACC, int MF, int KT>
__global__ void __launch_bounds__(256) gemm_skinny_as(const void *W, const uint16_t *Xb, float *Y, int T, int K, int N,
                                                      int kslice) {
  constexpr int CH = KT / 8, LOADS = 16 * CH / 32;
  constexpr int ACHUNKS = MF * 16 * CH, ALOADS = (ACHUNKS + 255) / 256;  // activation tile, in 16 B chunks
  __shared__ short8 Ws[8][16 * CH];
  __shared__ short8 As[ACHUNKS];
  auto slot = [](int r, int c) { return r * CH + (c ^ (r % CH)); };
  const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
  const int n0 = (blockIdx.x * 8 + wave) * 16;
  const bool live = n0 < N;
  const int kbeg = blockIdx.z * kslice, kend = min(K, kbeg + kslice);
  const int r = lane & 15;
  constexpr int RPL = 32 / CH;
  const int lr = lane / CH, lc = lane % CH;
  float8 acc[MF] = {};
  Raw8<WT> w[LOADS];
  short8 a[ALOADS];
  auto load = [&](int k0) {
    if (live)
      for (int i = 0; i < LOADS; i++) w[i].load(W, n0 + RPL * i + lr, K, k0 + lc * 8);
    for (int i = 0; i < ALOADS; i++) {  // consecutive threads read consecutive 16 B of a row
      const int q = threadIdx.x + 256 * i;
      if (q < ACHUNKS) a[i] = *(const short8 *)(Xb + (size_t)(q / CH) * K + k0 + (q % CH) * 8);
    }
  };
  load(kbeg);
  for (int k0 = kbeg; k0 < kend; k0 += KT) {
    __syncthreads();
    for (int i = 0; i < LOADS; i++) Ws[wave][slot(RPL * i + lr, lc)] = live ? w[i].bf16() : short8{};
    for (int i = 0; i < ALOADS; i++) {
      const int q = threadIdx.x + 256 * i;
      if (q < ACHUNKS) As[slot(q / CH, q % CH)] = a[i];
    }
    __syncthreads();
    if (k0 + KT < kend) load(k0 + KT);
#pragma unroll
    for (int kk = 0; kk < KT / 16; kk++) {
      short16 b = __builtin_shufflevector(Ws[wave][slot(r, 2 * kk)], Ws[wave][slot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5,
                                          6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
#pragma unroll
      for (int f = 0; f < MF; f++) {
        const int ar = f * 16 + r;
        short16 av = __builtin_shufflevector(As[slot(ar, 2 * kk)], As[slot(ar, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7,
                                             8, 9, 10, 11, 12, 13, 14, 15);
        acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(av, b, acc[f]);
      }
    }
  }
  if (!live) return;
  for (int f = 0; f < MF; f++)
    for (int e = 0; e < 8; e++) {
      int m = f * 16 + 2 * e + (lane >> 4);
      if (m >= T) continue;
      size_t o = (size_t)m * N + n0 + r;
      if (gridDim.z > 1) unsafeAtomicAdd(&Y[o], acc[f][e]);
      else Y[o] = ACC ? Y[o] + acc[f][e] : acc[f][e];
    }
}

// ---------------------------------------------------------------------------
// Level 3: multi-token GEMV for B <= 4. Part 1's GEMV, but each 16 B chunk of
// a weight row is loaded once and dotted with up to NB tokens' activations.
// The activations are bf16, so per token a lane reads as many bytes of them
// as of weights; with fp32 activations the activation traffic out of cache
// grows to 4-8x the weight traffic and the kernel stops scaling.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void unpack_bf16x8(uint4 q, float (&f)[8]) {
  f[0] = bf16_lo(q.x); f[1] = bf16_hi(q.x); f[2] = bf16_lo(q.y); f[3] = bf16_hi(q.y);
  f[4] = bf16_lo(q.z); f[5] = bf16_hi(q.z); f[6] = bf16_lo(q.w); f[7] = bf16_hi(q.w);
}

template <uint32_t WT, int NB>
__device__ __forceinline__ void row_dot_nb(const void *W, size_t row, const uint16_t *Xb, int K, int T, int lane,
                                           float (&acc)[NB]) {
  for (int j = 0; j < NB; j++) acc[j] = 0.f;
  if constexpr (WT == GGML_BF16) {
    const uint4 *w = (const uint4 *)W + row * (K / 8);
#pragma unroll 2
    for (int c = lane; c < K / 8; c += 32) {
      float wf[8], xf[8];
      unpack_bf16x8(w[c], wf);
#pragma unroll
      for (int j = 0; j < NB; j++)
        if (j < T) {
          unpack_bf16x8(((const uint4 *)(Xb + (size_t)j * K))[c], xf);
          for (int e = 0; e < 8; e++) acc[j] += wf[e] * xf[e];
        }
    }
  }
  else {  // Q8_0: one lane per 32-weight block
    static_assert(WT == GGML_Q8_0, "multi-token GEMV: BF16 or Q8_0 weights");
    const uint8_t *w = (const uint8_t *)W + row * (K / 32) * 34;
    for (int bl = lane; bl < K / 32; bl += 32) {
      const uint8_t *blk = w + bl * 34;
      const float d = (float)*(const _Float16 *)blk;
      const uint16_t *qs = (const uint16_t *)(blk + 2);
      float wf[32];
#pragma unroll
      for (int i = 0; i < 16; i++) {
        uint16_t v = qs[i];
        wf[2 * i] = (float)(int8_t)(v & 0xff);
        wf[2 * i + 1] = (float)(int8_t)(v >> 8);
      }
#pragma unroll
      for (int j = 0; j < NB; j++)
        if (j < T) {
          const uint4 *x4 = (const uint4 *)(Xb + (size_t)j * K + bl * 32);
          float s = 0, xf[8];
#pragma unroll
          for (int q = 0; q < 4; q++) {
            unpack_bf16x8(x4[q], xf);
            for (int e = 0; e < 8; e++) s += wf[8 * q + e] * xf[e];
          }
          acc[j] += d * s;
        }
    }
  }
  for (int j = 0; j < NB; j++) acc[j] = wave_sum(acc[j]);
}

// Y[T][N] (EPI) Xb[T][K] · W^T for T <= NB. For SWIGLU, W is [gate; up] and N
// is the number of gate rows.
template <uint32_t WT, int EPI, int NB>
__global__ void __launch_bounds__(256) gemv_nb(const void *W, const uint16_t *Xb, float *Y, int K, int N, int T) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= N) return;
  float r[NB];
  row_dot_nb<WT, NB>(W, row, Xb, K, T, lane, r);
  if constexpr (EPI == SWIGLU) {
    float u[NB];
    row_dot_nb<WT, NB>(W, (size_t)row + N, Xb, K, T, lane, u);
    for (int j = 0; j < NB; j++) r[j] = silu(r[j]) * u[j];
  }
  if (lane != 0) return;
  for (int j = 0; j < NB && j < T; j++) {
    float *y = Y + (size_t)j * N + row;
    *y = EPI == ACCUM ? *y + r[j] : r[j];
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
  int max_T, max_seqs, ctx;  // ctx = the longest a sequence may get
  KVLayout kvl;              // how a (sequence, position) maps to a cache row
  int *tok, *tok_out, *tok_out_host;
  int *tpos, *tseq, *tpos_host, *tseq_host;  // position / sequence of each token in the current batch
  int *lrows, *lrows_host;                    // the batch rows that need logits
  float *xg;                                  // those rows of x, gathered
  std::vector<int> seq_pos;                  // next position of each sequence
  float *x, *xn, *q, *qkv, *att, *g, *gu, *logits;
  uint16_t *xb;  // bf16 copy of a matmul's activations, padded to 64 rows
  std::vector<_Float16 *> kc, vc;  // fp16 KV cache, [cache row][n_kv * hd] per layer
  std::vector<int8_t *> kq, vq;      // 8-bit KV cache (replaces kc, vc), same layout
  std::vector<_Float16 *> ksc, vsc;  // its scales, one per 32 values
  int *btab = nullptr;             // block tables on the GPU, [max_seqs][max_blocks]
  std::vector<int> btab_host;      // the same on the host
  std::vector<int> free_blocks;    // pool blocks nobody owns
  int n_splits;                    // split-K decode attention partials:
  float *opart;                    //   [token][n_head][n_splits][hd]
  float2 *ml;                      //   [token][n_head][n_splits] (max, sum)
};

static State make_state(const Model &m, int max_T, int max_seqs, int ctx, int pool = 0, bool paged = false,
                        bool kv8 = false, int extra_logit_rows = 0) {
  const HParams &hp = m.hp;
  State s;
  s.max_T = max_T = std::max(max_T, max_seqs);
  s.max_seqs = max_seqs;
  s.ctx = ctx;
  s.kvl.ctx = ctx;
  if (!pool) pool = max_seqs * ctx;  // fixed layout: every sequence its full ctx
  s.seq_pos.assign(max_seqs, 0);
  int dq = hp.n_head * hp.head_dim, dkv = hp.n_kv_head * hp.head_dim;
  auto alloc = [](size_t n) { float *p; CHECK(hipMalloc(&p, n * sizeof(float))); return p; };
  CHECK(hipMalloc(&s.tok, max_T * sizeof(int)));
  CHECK(hipMalloc(&s.tok_out, max_T * sizeof(int)));
  CHECK(hipMalloc(&s.tpos, max_T * sizeof(int)));
  CHECK(hipMalloc(&s.tseq, max_T * sizeof(int)));
  CHECK(hipHostMalloc(&s.tok_out_host, max_T * sizeof(int)));
  CHECK(hipHostMalloc(&s.tpos_host, max_T * sizeof(int)));
  CHECK(hipHostMalloc(&s.tseq_host, max_T * sizeof(int)));
  CHECK(hipMalloc(&s.lrows, max_T * sizeof(int)));
  CHECK(hipHostMalloc(&s.lrows_host, max_T * sizeof(int)));
  s.x = alloc((size_t)max_T * hp.d_model);
  s.xn = alloc((size_t)max_T * hp.d_model);
  s.q = alloc((size_t)max_T * dq);
  s.qkv = alloc((size_t)max_T * (dq + 2 * dkv));
  s.att = alloc((size_t)max_T * dq);
  s.g = alloc((size_t)max_T * hp.n_ff);
  s.gu = alloc((size_t)max_T * 2 * hp.n_ff);
  // a decode row per sequence + a prefill chunk's last row (+ draft rows when speculating)
  s.logits = alloc((size_t)(2 * max_seqs + extra_logit_rows) * hp.n_vocab);
  s.xg = alloc((size_t)(2 * max_seqs + extra_logit_rows) * hp.d_model);
  CHECK(hipMalloc(&s.xb, (size_t)64 * 2 * hp.n_ff * sizeof(uint16_t)));
  for (int l = 0; l < hp.n_layer; l++) {
    if (kv8) {
      int8_t *k, *v;
      _Float16 *ks, *vs;
      CHECK(hipMalloc(&k, (size_t)pool * dkv));
      CHECK(hipMalloc(&v, (size_t)pool * dkv));
      CHECK(hipMalloc(&ks, (size_t)pool * dkv / 32 * 2));
      CHECK(hipMalloc(&vs, (size_t)pool * dkv / 32 * 2));
      s.kq.push_back(k); s.vq.push_back(v); s.ksc.push_back(ks); s.vsc.push_back(vs);
      continue;
    }
    _Float16 *k, *v;
    CHECK(hipMalloc(&k, (size_t)pool * dkv * 2));
    CHECK(hipMalloc(&v, (size_t)pool * dkv * 2));
    s.kc.push_back(k);
    s.vc.push_back(v);
  }
  if (paged) {
    s.kvl.max_blocks = cdiv(ctx, KV_BLOCK);
    s.btab_host.assign((size_t)max_seqs * s.kvl.max_blocks, 0);
    CHECK(hipMalloc(&s.btab, s.btab_host.size() * sizeof(int)));
    CHECK(hipMemset(s.btab, 0, s.btab_host.size() * sizeof(int)));
    s.kvl.btab = s.btab;
    for (int b = pool / KV_BLOCK - 1; b >= 0; b--) s.free_blocks.push_back(b);
  }
  s.n_splits = cdiv(ctx, DEC_CHUNK);
  s.opart = alloc((size_t)max_seqs * hp.n_head * s.n_splits * hp.head_dim);
  CHECK(hipMalloc(&s.ml, (size_t)max_seqs * hp.n_head * s.n_splits * sizeof(float2)));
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
static uint16_t *g_xb;  // scratch for the bf16 activations

template <uint32_t WT, bool ACC, int MF, int KT>
static void launch_wgemv_t(const Config &cfg, const Weight &W, float *Y, int T, int kslice, dim3 grid) {
  if (cfg.ashare) {
    gemm_skinny_as<WT, ACC, MF, KT><<<grid, 256, 0, g_stream>>>(W.d, g_xb, Y, T, W.K, W.N, kslice);
    return;
  }
  gemm_skinny<WT, ACC, MF, KT><<<grid, 256, 0, g_stream>>>(W.d, g_xb, Y, T, W.K, W.N, kslice);
}

template <uint32_t WT, bool ACC>
static void launch_wgemv_a(const Config &cfg, const Weight &W, float *Y, int T, int kslice, dim3 grid, int mf, int kt) {
  auto go = [&](auto mf_c, auto kt_c) {
    launch_wgemv_t<WT, ACC, decltype(mf_c)::value, decltype(kt_c)::value>(cfg, W, Y, T, kslice, grid);
  };
  using K64 = std::integral_constant<int, 64>;
  using K128 = std::integral_constant<int, 128>;
  if (mf == 1) kt == 128 ? go(std::integral_constant<int, 1>{}, K128{}) : go(std::integral_constant<int, 1>{}, K64{});
  else if (mf == 2) kt == 128 ? go(std::integral_constant<int, 2>{}, K128{}) : go(std::integral_constant<int, 2>{}, K64{});
  else kt == 128 ? go(std::integral_constant<int, 4>{}, K128{}) : go(std::integral_constant<int, 4>{}, K64{});
}

// The WMMA GEMV for T <= 64 tokens: MF 16-row fragments, KT-deep tiles.
template <uint32_t WT>
static void launch_wgemv(const Config &cfg, const Weight &W, float *Y, int T, int kslice, dim3 grid, int mf, int kt,
                         bool accum) {
  if (accum) launch_wgemv_a<WT, true>(cfg, W, Y, T, kslice, grid, mf, kt);
  else launch_wgemv_a<WT, false>(cfg, W, Y, T, kslice, grid, mf, kt);
}

// Which kernel a matmul over T tokens uses.
enum Kernel { K_GEMV, K_GEMV_NB, K_WGEMV, K_GEMM };
static Kernel pick(const Config &cfg, const Weight &W, int T) {
  if (T == 1) return K_GEMV;                        // part 1's GEMV
  if (cfg.gemv_nb && T <= 4) return K_GEMV_NB;
  if (cfg.wgemv && T <= 64) return K_WGEMV;
  return K_GEMM;                                    // part 1's 128 x 128 WMMA GEMM
}

// Y (+)= X · W^T for T tokens.
static void matmul(const Config &cfg, const Weight &W, const float *X, float *Y, int T, int epi = STORE) {
  const Kernel k = pick(cfg, W, T);
  if (k == K_GEMV) {
    int N = epi == SWIGLU ? W.N / 2 : W.N;
#define L(WT)                                                                                          \
  if (epi == STORE) gemv<WT, STORE><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, X, Y, W.K, N);             \
  else if (epi == ACCUM) gemv<WT, ACCUM><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, X, Y, W.K, N);        \
  else gemv<WT, SWIGLU><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, X, Y, W.K, N);
    DISPATCH_WTYPE(W.type, L);
#undef L
    return;
  }
  if (k == K_GEMV_NB) {
    int N = epi == SWIGLU ? W.N / 2 : W.N;
    to_bf16_pad<<<cdiv((long)T * W.K, NT), NT, 0, g_stream>>>(X, g_xb, T, T, W.K);
#define G(WT, E) gemv_nb<WT, E, 4><<<cdiv(N, 8), 256, 0, g_stream>>>(W.d, g_xb, Y, W.K, N, T)
#define L(WT) if (epi == STORE) G(WT, STORE); else if (epi == ACCUM) G(WT, ACCUM); else G(WT, SWIGLU);
    if (W.type == GGML_BF16) { L(GGML_BF16) } else if (W.type == GGML_Q8_0) { L(GGML_Q8_0) }
    else throw std::runtime_error("multi-token GEMV: BF16 or Q8_0 weights");
#undef L
#undef G
    return;
  }
  if (epi == SWIGLU) throw std::runtime_error("this matmul has no SwiGLU epilogue");
  if (k == K_WGEMV) {
    const int mf = T <= 16 ? 1 : T <= 32 ? 2 : 4, waves = W.N / 16;
    int kt = mf == 1 ? 128 : 64;  // deeper tiles (more loads in flight) only pay when registers allow
    if (cfg.q8raw && W.type == GGML_Q8_0) kt = 64;  // 8 raw Q8_0 chunks per lane are too many registers
    if (cfg.ashare && W.type != GGML_Q8_0) kt = 128;  // activations in LDS leave room for the deeper tile
    // ~16 waves per CU on 96 CUs, in slices of at least 256 k
    const int splits = std::max(1, std::min(W.K / 256, cdiv(96 * 16, waves)));
    const int kslice = cdiv(cdiv(W.K, splits), kt) * kt, nz = cdiv(W.K, kslice);
    to_bf16_pad<<<cdiv((long)16 * mf * W.K, NT), NT, 0, g_stream>>>(X, g_xb, T, 16 * mf, W.K);
    if (nz > 1 && epi == STORE) CHECK(hipMemsetAsync(Y, 0, (size_t)T * W.N * sizeof(float), g_stream));
    dim3 grid(cdiv(waves, 8), 1, nz);
#define L(WT) launch_wgemv<WT>(cfg, W, Y, T, kslice, grid, mf, kt, epi == ACCUM);
    DISPATCH_WTYPE(W.type, L);
#undef L
    return;
  }
  dim3 grid(W.N / 128, cdiv(T, 128));
#define L(WT)                                                                               \
  if (epi == ACCUM) gemm_wmma<WT, true><<<grid, 256, 0, g_stream>>>(W.d, X, Y, T, W.K, W.N); \
  else gemm_wmma<WT, false><<<grid, 256, 0, g_stream>>>(W.d, X, Y, T, W.K, W.N);
  DISPATCH_WTYPE(W.type, L);
#undef L
}

// Does the matmul for gate/up over T tokens compute silu(gate) * up itself?
static bool fuses_swiglu(const Config &cfg, const Weight &W, int T) {
  const Kernel k = pick(cfg, W, T);
  return k == K_GEMV || k == K_GEMV_NB;
}

// What a batch of T tokens is. Rows [0, n_decode) are decode tokens, one per
// sequence; then come prefill segments, each a run of consecutive positions
// of one sequence; logit_rows are the rows that get logits (and an argmax).
struct Segment { int row, len, seq; };
struct Plan {
  int n_decode = 0;
  std::vector<Segment> segs;
  std::vector<int> logit_rows;
};

// Runs the T tokens of the current batch (s.tok, s.tpos, s.tseq) through the
// model; leaves one row of logits per plan.logit_rows entry.
static void forward(const Config &cfg, const Model &m, State &s, int T, const Plan &plan) {
  const HParams &hp = m.hp;
  const int D = hp.d_model, hd = hp.head_dim, F = hp.n_ff, dq = hp.n_head * hd;
#define L(WT) embed<WT><<<cdiv((long)T * D, NT), NT, 0, g_stream>>>(m.tok_embd.d, s.tok, s.x, T, D)
  DISPATCH_WTYPE(m.tok_embd.type, L);
#undef L
  Rope rope{powf(hp.rope_base, -2.f / hd), hp.freq_scale, hp.ext_factor, hp.attn_factor,
            hp.corr_lo, hp.corr_hi, hp.temp_scale, hp.temp_floor};
  const float scale = 1.f / sqrtf((float)hd);
  for (int l = 0; l < hp.n_layer; l++) {
    const Layer &L = m.layers[l];
    rmsnorm_par<<<T, 256, 0, g_stream>>>(s.x, L.attn_norm, s.xn, D, hp.rms_eps);
    matmul(cfg, L.wqkv, s.xn, s.qkv, T);
    auto attend = [&](auto *kc, auto *vc, const _Float16 *ksc, const _Float16 *vsc) {
      if (plan.n_decode) {  // split-K decode attention for rows [0, n_decode)
        attn_decode_split<4><<<dim3(hp.n_kv_head, s.n_splits, plan.n_decode), DEC_CHUNK, 0, g_stream>>>(
            s.q, kc, vc, ksc, vsc, s.opart, s.ml, hp.n_kv_head, s.tpos, s.tseq, s.kvl, s.n_splits, scale);
        attn_decode_merge<<<dim3(hp.n_head, plan.n_decode), 128, 0, g_stream>>>(s.opart, s.ml, s.att, s.n_splits);
      }
      for (const Segment &g : plan.segs)  // flash attention for each prefill segment
        flash_attn_wmma<<<dim3(cdiv(g.len, 16), hp.n_kv_head), 128, 0, g_stream>>>(
            s.q + (size_t)g.row * dq, kc, vc, ksc, vsc, s.att + (size_t)g.row * dq, g.len, hp.n_head, hp.n_kv_head,
            s.tpos + g.row, g.seq, s.kvl, scale);
    };
    if (cfg.kv8) {
      rope_kv_q8<<<cdiv((long)T * (hp.n_head + 2 * hp.n_kv_head) * 32, NT), NT, 0, g_stream>>>(
          s.qkv, s.q, s.kq[l], s.vq[l], s.ksc[l], s.vsc[l], T, hp.n_head, hp.n_kv_head, s.tpos, s.tseq, s.kvl, rope);
      attend(s.kq[l], s.vq[l], s.ksc[l], s.vsc[l]);
    } else
    {
      rope_kv_fused<<<cdiv((long)T * (hp.n_head + 2 * hp.n_kv_head) * hd / 2, NT), NT, 0, g_stream>>>(
          s.qkv, s.q, s.kc[l], s.vc[l], T, hp.n_head, hp.n_kv_head, s.tpos, s.tseq, s.kvl, rope);
      attend(s.kc[l], s.vc[l], (const _Float16 *)nullptr, (const _Float16 *)nullptr);
    }
    matmul(cfg, L.wo, s.att, s.x, T, ACCUM);
    rmsnorm_par<<<T, 256, 0, g_stream>>>(s.x, L.ffn_norm, s.xn, D, hp.rms_eps);
    if (fuses_swiglu(cfg, L.wgu, T)) {
      matmul(cfg, L.wgu, s.xn, s.g, T, SWIGLU);
    } else {
      matmul(cfg, L.wgu, s.xn, s.gu, T);
      swiglu_split<<<cdiv((long)T * F, NT), NT, 0, g_stream>>>(s.gu, s.g, T, F);
    }
    matmul(cfg, L.wd, s.g, s.x, T, ACCUM);
  }
  const int R = plan.logit_rows.size();
  gather_rows<<<R, 256, 0, g_stream>>>(s.x, s.lrows, s.xg, D);
  rmsnorm_par<<<R, 256, 0, g_stream>>>(s.xg, m.out_norm, s.xn, D, hp.rms_eps);
  matmul(cfg, m.output, s.xn, s.logits, R);
}

// Upload the batch description and run it. Returns the argmax token of each
// logits row in s.tok_out_host.
static void run_batch(const Config &cfg, const Model &m, State &s, int T, const Plan &plan) {
  const int R = plan.logit_rows.size();
  std::copy(plan.logit_rows.begin(), plan.logit_rows.end(), s.lrows_host);
  CHECK(hipMemcpyAsync(s.tpos, s.tpos_host, T * sizeof(int), hipMemcpyHostToDevice, g_stream));
  CHECK(hipMemcpyAsync(s.tseq, s.tseq_host, T * sizeof(int), hipMemcpyHostToDevice, g_stream));
  CHECK(hipMemcpyAsync(s.lrows, s.lrows_host, R * sizeof(int), hipMemcpyHostToDevice, g_stream));
  forward(cfg, m, s, T, plan);
  argmax_dev<<<R, 1024, 0, g_stream>>>(s.logits, m.hp.n_vocab, s.tok, s.tok_out);
  CHECK(hipMemcpyAsync(s.tok_out_host, s.tok_out, R * sizeof(int), hipMemcpyDeviceToHost, g_stream));
  CHECK(hipStreamSynchronize(g_stream));
  CHECK(hipGetLastError());
}

static Plan prefill_plan(int T, int seq) {
  Plan p;
  p.segs.push_back({0, T, seq});
  p.logit_rows.push_back(T - 1);
  return p;
}
static Plan decode_plan(int B) {
  Plan p;
  p.n_decode = B;
  for (int b = 0; b < B; b++) p.logit_rows.push_back(b);
  return p;
}

// Prefill sequence `seq` with tokens[0..T); returns its first generated token.
static int prefill(const Config &cfg, const Model &m, State &s, int seq, const int *tokens, int T) {
  CHECK(hipMemcpyAsync(s.tok, tokens, T * sizeof(int), hipMemcpyHostToDevice, g_stream));
  for (int t = 0; t < T; t++) { s.tpos_host[t] = s.seq_pos[seq] + t; s.tseq_host[t] = seq; }
  run_batch(cfg, m, s, T, prefill_plan(T, seq));
  s.seq_pos[seq] += T;
  return s.tok_out_host[0];
}

// One decode step for sequences 0..B), each fed next[b]; overwrites next[]
// with the tokens they generate.
static void decode_step(const Config &cfg, const Model &m, State &s, int B, int *next) {
  if (cfg.batch) {  // all B tokens in one forward pass
    CHECK(hipMemcpyAsync(s.tok, next, B * sizeof(int), hipMemcpyHostToDevice, g_stream));
    for (int b = 0; b < B; b++) { s.tpos_host[b] = s.seq_pos[b]++; s.tseq_host[b] = b; }
    run_batch(cfg, m, s, B, decode_plan(B));
    for (int b = 0; b < B; b++) next[b] = s.tok_out_host[b];
    return;
  }
  for (int b = 0; b < B; b++) {  // one sequence after another
    CHECK(hipMemcpyAsync(s.tok, &next[b], sizeof(int), hipMemcpyHostToDevice, g_stream));
    s.tpos_host[0] = s.seq_pos[b]++;
    s.tseq_host[0] = b;
    run_batch(cfg, m, s, 1, decode_plan(1));
    next[b] = s.tok_out_host[0];
  }
}

// One decode step for an arbitrary set of KV slots: slot[b] is fed next[b],
// and next[b] is overwritten with the token it generates.
static void decode_slots(const Config &cfg, const Model &m, State &s, const std::vector<int> &slot, int *next) {
  const int B = slot.size();
  CHECK(hipMemcpyAsync(s.tok, next, B * sizeof(int), hipMemcpyHostToDevice, g_stream));
  for (int b = 0; b < B; b++) { s.tpos_host[b] = s.seq_pos[slot[b]]++; s.tseq_host[b] = slot[b]; }
  run_batch(cfg, m, s, B, decode_plan(B));
  for (int b = 0; b < B; b++) next[b] = s.tok_out_host[b];
}

// ---------------------------------------------------------------------------
// A minimal HTTP/1.1 server: POST /completion with a JSON body
//   {"prompt": [ids...], "n_predict": N, "stream": true|false, ...}
// (other fields ignored; greedy, ignore_eos), answered as server-sent events
//   data: {"content":"","tokens":[id],"stop":false}
// one per generated token, then a final event with "stop":true. GET /health
// answers {"status":"ok"}. Network threads parse requests and queue them; the
// engine thread writes the events.
// ---------------------------------------------------------------------------
struct Request {
  int fd = -1;
  std::vector<int> prompt;
  int n_predict = 16;
  bool stream = true;
  int slot = -1, n_out = 0, next = -1;
  int n_blocks = 0;     // KV blocks reserved (paged)
  int n_prefilled = 0;  // prompt tokens already in the cache
  std::vector<uint64_t> hashes;  // chained hash of each full prompt block
  int n_published = 0;           // of those, how many are in the block cache
  std::vector<int> out;
};

static std::mutex g_mu;
static std::condition_variable g_cv;
static std::deque<Request *> g_queue;

static void send_all(int fd, const std::string &d) {
  for (size_t off = 0; off < d.size();) {
    ssize_t n = send(fd, d.data() + off, d.size() - off, MSG_NOSIGNAL);
    if (n <= 0) return;  // client went away; the request still runs to completion
    off += n;
  }
}

static bool read_http(int fd, std::string &head, std::string &body) {
  std::string buf;
  char tmp[65536];
  size_t hdr_end;
  while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
    ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    buf.append(tmp, n);
  }
  head = buf.substr(0, hdr_end);
  size_t len = 0;
  std::string lower = head;
  for (auto &c : lower) c = tolower(c);
  size_t cl = lower.find("content-length:");
  if (cl != std::string::npos) len = strtoul(head.c_str() + cl + 15, nullptr, 10);
  body = buf.substr(hdr_end + 4);
  while (body.size() < len) {
    ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
    if (n <= 0) return false;
    body.append(tmp, n);
  }
  return true;
}

// Just enough JSON for the fields above.
static bool parse_completion(const std::string &b, Request &r) {
  size_t p = b.find("\"prompt\"");
  if (p == std::string::npos) return false;
  size_t lb = b.find('[', p), rb = b.find(']', p);
  if (lb == std::string::npos || rb == std::string::npos || rb < lb) return false;
  for (const char *c = b.c_str() + lb + 1, *e = b.c_str() + rb; c < e;) {
    char *end;
    long v = strtol(c, &end, 10);
    if (end == c) { c++; continue; }
    r.prompt.push_back((int)v);
    c = end;
  }
  if ((p = b.find("\"n_predict\"")) != std::string::npos) r.n_predict = atoi(b.c_str() + b.find(':', p) + 1);
  if ((p = b.find("\"stream\"")) != std::string::npos) {
    size_t q = b.find_first_not_of(" :", p + 8);
    r.stream = q != std::string::npos && b.compare(q, 4, "true") == 0;
  }
  return !r.prompt.empty() && r.n_predict > 0;
}

static void handle_connection(int fd, int max_ctx) {
  std::string head, body;
  if (!read_http(fd, head, body)) { close(fd); return; }
  if (head.rfind("GET /health", 0) == 0) {
    send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}");
    close(fd);
    return;
  }
  auto *r = new Request;
  r->fd = fd;
  if (head.rfind("POST /completion", 0) != 0 || !parse_completion(body, *r) ||
      (int)r->prompt.size() + r->n_predict > max_ctx) {
    send_all(fd, "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
    close(fd);
    delete r;
    return;
  }
  if (r->stream) send_all(fd, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
  std::lock_guard<std::mutex> lk(g_mu);
  g_queue.push_back(r);
  g_cv.notify_one();
}

static void listen_loop(int port, int max_ctx) {
  int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(srv, (sockaddr *)&addr, sizeof(addr)) || listen(srv, 1024)) { perror("bind/listen"); exit(1); }
  fprintf(stderr, "server is listening on http://127.0.0.1:%d\n", port);
  for (;;) {
    int fd = accept(srv, nullptr, nullptr);
    if (fd < 0) continue;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::thread(handle_connection, fd, max_ctx).detach();
  }
}

// Stream one generated token; returns true once the request is complete.
static bool emit(Request *r, int tok) {
  r->out.push_back(tok);
  r->n_out++;
  const bool done = r->n_out >= r->n_predict;
  if (r->stream) {
    send_all(r->fd, "data: {\"content\":\"\",\"tokens\":[" + std::to_string(tok) + "],\"stop\":false}\n\n");
    if (done) send_all(r->fd, "data: {\"content\":\"\",\"tokens\":[],\"stop\":true}\n\n");
  } else if (done) {
    std::string j = "{\"content\":\"\",\"tokens\":[";
    for (size_t i = 0; i < r->out.size(); i++) j += (i ? "," : "") + std::to_string(r->out[i]);
    j += "],\"stop\":true}";
    send_all(r->fd, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(j.size()) +
                        "\r\nConnection: close\r\n\r\n" + j);
  }
  if (done) close(r->fd);
  return done;
}

// ---------------------------------------------------------------------------
// The scheduler. Level 0: static batching. Take everything that's waiting (up
// to the number of KV slots), prefill it, and decode the batch until every
// request in it is done; nothing new starts until then.
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// Level 1: continuous batching. Every iteration: admit waiting requests into
// free slots (prefilling each one's whole prompt), decode one token for every
// active request, and free the slots of the ones that finished, so a waiting
// request starts as soon as any slot frees up instead of when the whole batch
// is done.
// ---------------------------------------------------------------------------
static void serve_continuous(const Config &cfg, const Model &m, State &s) {
  std::vector<int> free_slots;
  for (int i = s.max_seqs - 1; i >= 0; i--) free_slots.push_back(i);
  std::vector<Request *> active, still;
  std::vector<int> slots, next;
  // Level 4: prefix caching. Full prompt blocks are identified by a chained
  // hash (of the previous block's hash and their 16 tokens), so equal hashes
  // mean equal prefixes. `cached` maps a hash to the pool block that holds
  // it; refc counts the requests using a block; cached blocks nobody uses sit
  // on an LRU list, still valid, until a fresh block is needed.
  const int n_pool = s.free_blocks.size();
  std::unordered_map<uint64_t, int> cached;
  std::vector<uint64_t> blk_hash(n_pool, 0);
  std::vector<int> refc(n_pool, 0);
  std::list<int> lru;
  std::vector<std::list<int>::iterator> lru_pos(n_pool);
  auto in_lru = [&](int b) { return refc[b] == 0 && blk_hash[b] != 0; };
  long n_admitted = 0, prompt_tokens = 0, reused_tokens = 0;  // for the log
  auto match_prefix = [&](Request *r) {  // hashes r's full prompt blocks; returns how many leading ones are cached
    uint64_t h = 0x9e3779b97f4a7c15ull;
    r->hashes.clear();
    for (size_t i = 0; i + KV_BLOCK <= r->prompt.size(); i += KV_BLOCK) {
      for (int j = 0; j < KV_BLOCK; j++) h = (h ^ (uint64_t)r->prompt[i + j]) * 0x100000001b3ull;  // FNV-1a
      h ^= h >> 29;
      r->hashes.push_back(h ? h : 1);
    }
    // at least the last prompt token has to be computed (its logits are the first output token)
    const int max_hit = (r->prompt.size() - 1) / KV_BLOCK;
    int hit = 0;
    while (hit < max_hit && cached.count(r->hashes[hit])) hit++;
    return hit;
  };
  auto publish = [&](Request *r) {  // full prompt blocks now in the cache become shareable
    const int *row = &s.btab_host[(size_t)r->slot * s.kvl.max_blocks];
    const int full = std::min<int>(r->n_prefilled / KV_BLOCK, r->hashes.size());
    for (; r->n_published < full; r->n_published++) {
      const uint64_t h = r->hashes[r->n_published];
      if (!cached.count(h)) { cached[h] = row[r->n_published]; blk_hash[row[r->n_published]] = h; }
    }
  };
  auto take_block = [&]() {  // a free block, or (level 4) the least recently used cached one
    if (s.free_blocks.empty()) {
      const int b = lru.front();
      lru.pop_front();
      cached.erase(blk_hash[b]);
      blk_hash[b] = 0;
      return b;
    }
    const int b = s.free_blocks.back();
    s.free_blocks.pop_back();
    return b;
  };
  auto release = [&](Request *r) {  // a finished request gives back its slot (and its blocks)
    free_slots.push_back(r->slot);
    if (cfg.paged) {
      const int *row = &s.btab_host[(size_t)r->slot * s.kvl.max_blocks];
      for (int i = 0; i < r->n_blocks; i++) {
        if (cfg.prefix) {  // shared blocks: only the last user frees it; a cached one stays, evictable
          const int b = row[i];
          if (--refc[b] > 0) continue;
          if (blk_hash[b]) { lru_pos[b] = lru.insert(lru.end(), b); continue; }
        }
        s.free_blocks.push_back(row[i]);
      }
    }
    delete r;
  };
  std::deque<Request *> prefilling;  // admitted, prompt not fully in the cache yet
  // Level 3: one step = a decode token for every decoding request, then prompt
  // chunks from the requests still prefilling (oldest first) until the step
  // holds CHUNK_BUDGET tokens. A request whose last chunk is in this step gets
  // logits for that chunk's last row: its first generated token.
  constexpr int CHUNK_BUDGET = 512, MIN_PREFILL = 64;
  std::vector<int> toks;
  std::vector<Request *> finishing;
  std::vector<Request *> chunked;  // requests that got a prompt chunk this step
  std::vector<Request *> plain;    // requests decoding one token this step
  // Level 6: prompt-lookup drafts. Find the most recent earlier occurrence of
  // the last n tokens (n = 4, then 3, then 2) in prompt + output, and propose
  // the tokens that followed it.
  std::vector<Request *> drafting;
  std::vector<std::vector<int>> drafts;
  std::vector<int> hist;
  long n_drafted = 0, n_accepted = 0, n_spec_steps = 0;
  auto lookup = [&](Request *r) {
    std::vector<int> d;
    const int k = std::min(cfg.spec_k, r->n_predict - r->n_out - 1);  // never draft past the end
    if (k <= 0) return d;
    hist.assign(r->prompt.begin(), r->prompt.end());
    hist.insert(hist.end(), r->out.begin(), r->out.end());  // ends with r->next
    const int L = hist.size();
    for (int n = 4; n >= 2 && d.empty(); n--) {
      if (L <= n) continue;
      for (int i = L - n - 1; i >= 0; i--) {  // occurrence hist[i, i+n) == the last n tokens, followed by something
        if (!std::equal(hist.begin() + i, hist.begin() + i + n, hist.end() - n)) continue;
        for (int j = i + n; j < L && (int)d.size() < k; j++) d.push_back(hist[j]);
        break;
      }
    }
    return d;
  };
  auto mixed_step = [&]() {
    Plan plan;
    toks.clear();
    finishing.clear();
    chunked.clear();
    int T = 0;
    plain.assign(active.begin(), active.end());
    drafting.clear();
    drafts.clear();
    if (cfg.spec) {  // requests with a draft verify it as a short segment; the rest decode as usual
      plain.clear();
      for (Request *r : active) {
        std::vector<int> d = lookup(r);
        if (d.empty()) { plain.push_back(r); continue; }
        drafting.push_back(r);
        drafts.push_back(std::move(d));
      }
    }
    for (Request *r : plain) {
      toks.push_back(r->next);
      s.tpos_host[T] = s.seq_pos[r->slot]++;
      s.tseq_host[T] = r->slot;
      plan.logit_rows.push_back(T++);
    }
    plan.n_decode = T;
    for (size_t i = 0; i < drafting.size(); i++) {  // [next, d_1 .. d_k] at consecutive positions, logits on every row
      Request *r = drafting[i];
      const int len = 1 + drafts[i].size(), p = s.seq_pos[r->slot];
      plan.segs.push_back({T, len, r->slot});
      for (int j = 0; j < len; j++) {
        toks.push_back(j == 0 ? r->next : drafts[i][j - 1]);
        s.tpos_host[T + j] = p + j;
        s.tseq_host[T + j] = r->slot;
        plan.logit_rows.push_back(T + j);
      }
      T += len;
    }
    int budget = std::max(CHUNK_BUDGET - T, MIN_PREFILL);
    for (Request *r : prefilling) {
      if (budget <= 0) break;
      chunked.push_back(r);
      const int c = std::min<int>(r->prompt.size() - r->n_prefilled, budget);
      plan.segs.push_back({T, c, r->slot});
      for (int i = 0; i < c; i++) {
        toks.push_back(r->prompt[r->n_prefilled + i]);
        s.tpos_host[T + i] = s.seq_pos[r->slot] + i;
        s.tseq_host[T + i] = r->slot;
      }
      s.seq_pos[r->slot] += c;
      r->n_prefilled += c;
      T += c;
      budget -= c;
      if (r->n_prefilled == (int)r->prompt.size()) {
        plan.logit_rows.push_back(T - 1);
        finishing.push_back(r);
      }
    }
    if (T == 0) return;
    CHECK(hipMemcpyAsync(s.tok, toks.data(), T * sizeof(int), hipMemcpyHostToDevice, g_stream));
    run_batch(cfg, m, s, T, plan);
    if (cfg.prefix)
      for (Request *r : chunked) publish(r);
    still.clear();
    size_t out = 0;  // walks s.tok_out_host in logit-row order
    for (Request *r : plain) {
      r->next = s.tok_out_host[out++];
      if (emit(r, r->next)) release(r); else still.push_back(r);
    }
    for (size_t i = 0; i < drafting.size(); i++) {
      // a[j] is the model's token after row j; draft token d[j] (fed at row j + 1) is right iff a[j] == d[j].
      // Emit a[0 .. m] where m drafts were right: m accepted tokens plus the model's own next one.
      Request *r = drafting[i];
      const std::vector<int> &d = drafts[i];
      const int *a = &s.tok_out_host[out];
      out += d.size() + 1;
      int acc = 0;
      while (acc < (int)d.size() && a[acc] == d[acc]) acc++;
      n_drafted += d.size();
      n_accepted += acc;
      s.seq_pos[r->slot] += acc + 1;  // rows past the accepted ones are simply overwritten later
      bool done = false;
      for (int j = 0; j <= acc && !done; j++) done = emit(r, a[j]);
      r->next = a[acc];
      if (done) release(r); else still.push_back(r);
    }
    if (cfg.spec && n_drafted && (++n_spec_steps % 500 == 0))
      fprintf(stderr, "speculative decoding: %ld of %ld drafted tokens accepted (%.0f%%)\n", n_accepted, n_drafted,
              100.0 * n_accepted / n_drafted);
    for (size_t i = 0; i < finishing.size(); i++) {  // first tokens of the requests whose prompt just finished
      Request *r = finishing[i];
      prefilling.pop_front();  // they're the oldest, in order
      r->next = s.tok_out_host[out++];
      if (emit(r, r->next)) release(r); else still.push_back(r);
    }
    active.swap(still);
  };
  for (;;) {
    std::vector<Request *> admit;
    {
      std::unique_lock<std::mutex> lk(g_mu);
      bool idle = active.empty();
      idle = idle && prefilling.empty();
      if (idle) g_cv.wait(lk, [] { return !g_queue.empty(); });  // nothing to do: sleep until work arrives
      while (!g_queue.empty() && !free_slots.empty()) {
        Request *r = g_queue.front();
        if (cfg.paged) {  // reserve its blocks for prompt + n_predict now, so no request ever runs out
          const int need = cdiv(r->prompt.size() + r->n_predict, KV_BLOCK);
          int hit = 0, avail = s.free_blocks.size();
          if (cfg.prefix) {  // leading blocks it shares with the cache cost nothing new
            hit = match_prefix(r);
            avail += lru.size();
            for (int b = 0; b < hit; b++) avail -= in_lru(cached[r->hashes[b]]);  // reusing them takes them off the LRU
          }
          if (need - hit > avail) break;  // first come, first served: nobody skips ahead
          r->slot = free_slots.back();
          free_slots.pop_back();
          int *row = &s.btab_host[(size_t)r->slot * s.kvl.max_blocks];
          for (int b = 0; b < need; b++) {
            if (cfg.prefix && b < hit) {
              row[b] = cached[r->hashes[b]];
              if (in_lru(row[b])) lru.erase(lru_pos[row[b]]);
              refc[row[b]]++;
              continue;
            }
            row[b] = take_block();
            refc[row[b]] = 1;
          }
          r->n_blocks = need;
          r->n_prefilled = hit * KV_BLOCK;
          r->n_published = hit;
          prompt_tokens += r->prompt.size();
          reused_tokens += hit * KV_BLOCK;
          if (cfg.prefix && ++n_admitted % 20 == 0)
            fprintf(stderr, "prefix cache: %ld of %ld prompt tokens reused (%.0f%%) over %ld requests\n", reused_tokens,
                    prompt_tokens, 100.0 * reused_tokens / prompt_tokens, n_admitted);
          CHECK(hipMemcpyAsync(s.btab + (size_t)r->slot * s.kvl.max_blocks, row, need * sizeof(int),
                               hipMemcpyHostToDevice, g_stream));
        } else
        {
          r->slot = free_slots.back();
          free_slots.pop_back();
        }
        admit.push_back(r);
        g_queue.pop_front();
      }
    }
    for (Request *r : admit) {
      s.seq_pos[r->slot] = 0;
      s.seq_pos[r->slot] = r->n_prefilled;
      if (cfg.chunked) {  // its prompt goes in chunk by chunk, alongside the decode steps
        prefilling.push_back(r);
        continue;
      }
      r->next = prefill(cfg, m, s, r->slot, r->prompt.data(), r->prompt.size());
      if (emit(r, r->next)) { release(r); }
      else active.push_back(r);
    }
    if (cfg.chunked) {
      mixed_step();
      continue;
    }
    if (active.empty()) continue;
    slots.clear(); next.clear();
    for (Request *r : active) { slots.push_back(r->slot); next.push_back(r->next); }
    decode_slots(cfg, m, s, slots, next.data());
    still.clear();
    for (size_t b = 0; b < active.size(); b++) {
      Request *r = active[b];
      r->next = next[b];
      if (emit(r, r->next)) { release(r); }
      else still.push_back(r);
    }
    active.swap(still);
  }
}

static void serve(const Config &cfg, const Model &m, State &s) {
  if (cfg.cont) {
    serve_continuous(cfg, m, s);
    return;
  }
  const int n_slots = s.max_seqs;
  for (;;) {
    std::vector<Request *> batch;
    {
      std::unique_lock<std::mutex> lk(g_mu);
      g_cv.wait(lk, [] { return !g_queue.empty(); });
      while (!g_queue.empty() && (int)batch.size() < n_slots) { batch.push_back(g_queue.front()); g_queue.pop_front(); }
    }
    std::vector<Request *> active;
    for (size_t i = 0; i < batch.size(); i++) {
      Request *r = batch[i];
      r->slot = i;
      s.seq_pos[i] = 0;
      r->next = prefill(cfg, m, s, i, r->prompt.data(), r->prompt.size());
      if (!emit(r, r->next)) active.push_back(r); else delete r;
    }
    std::vector<int> slots, next;
    while (!active.empty()) {
      slots.clear(); next.clear();
      for (Request *r : active) { slots.push_back(r->slot); next.push_back(r->next); }
      decode_slots(cfg, m, s, slots, next.data());
      std::vector<Request *> still;
      for (size_t b = 0; b < active.size(); b++) {
        active[b]->next = next[b];
        if (emit(active[b], next[b])) delete active[b]; else still.push_back(active[b]);
      }
      active.swap(still);
    }
  }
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

static std::vector<int> parse_list(const std::string &a) {
  std::vector<int> v;
  for (size_t i = 0, j; i < a.size(); i = j + 1) {
    j = a.find(',', i);
    if (j == std::string::npos) j = a.size();
    v.push_back(std::stoi(a.substr(i, j - i)));
  }
  return v;
}

int main(int argc, char **argv) {
  if (argc < 3) { fprintf(stderr, "usage: engine MODEL [--level N] bbench|bgen ...\n"); return 1; }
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
    const std::string o = off.substr(a, b - a);
    if (o == "cont") cfg.cont = false;
    if (o == "paged") cfg.paged = false;
    if (o == "chunked") cfg.chunked = false;
    if (o == "prefix") cfg.prefix = false;
    if (o == "kv8") cfg.kv8 = false;
    if (o == "spec") cfg.spec = false;
  }
  CHECK(hipStreamCreateWithFlags(&g_stream, hipStreamNonBlocking));
  Model m = load_model(argv[1]);

  if (args[0] == "serve") {
    int port = 8080, slots = 32, ctx = 3072, pool = 0;
    for (size_t i = 1; i + 1 < args.size(); i += 2) {
      if (args[i] == "--port") port = std::stoi(args[i + 1]);
      if (args[i] == "--slots") slots = std::stoi(args[i + 1]);  // most sequences at once
      if (args[i] == "--ctx") ctx = std::stoi(args[i + 1]);      // longest sequence
      if (args[i] == "--pool") pool = std::stoi(args[i + 1]);    // KV-cache rows (default slots * ctx)
      if (args[i] == "--spec-k") cfg.spec_k = std::stoi(args[i + 1]);
    }
    bool paged = false;
    paged = cfg.paged;
    bool kv8 = false;
    kv8 = cfg.kv8;
    int extra = 0;
    extra = cfg.spec ? slots * cfg.spec_k : 0;
    State s = make_state(m, ctx, slots, ctx, pool, paged, kv8, extra);
    g_xb = s.xb;
    std::thread(listen_loop, port, ctx).detach();
    serve(cfg, m, s);
    return 0;
  }
  if (args[0] == "bgen") {  // bgen N_GEN IDS_FILE...: prompt i is sequence i
    int n_gen = std::stoi(args[1]);
    std::vector<std::vector<int>> prompts;
    size_t longest = 0;
    for (size_t i = 2; i < args.size(); i++) {
      prompts.push_back(read_ids(args[i].c_str()));
      longest = std::max(longest, prompts.back().size());
    }
    const int B = prompts.size();
    State s = make_state(m, longest, B, longest + n_gen + 16);
    g_xb = s.xb;
    std::vector<int> next(B);
    std::vector<std::vector<int>> out(B);
    for (int b = 0; b < B; b++) next[b] = prefill(cfg, m, s, b, prompts[b].data(), prompts[b].size());
    for (int i = 0; i < n_gen; i++) {
      for (int b = 0; b < B; b++) out[b].push_back(next[b]);
      if (i + 1 < n_gen) decode_step(cfg, m, s, B, next.data());
    }
    for (int b = 0; b < B; b++) {
      for (int t : out[b]) printf("%d ", t);
      printf("\n");
    }
    return 0;
  }
  if (args[0] == "bbench") {
    int npp = 512, ntg = 128;
    std::vector<int> npl = {1, 2, 4, 8, 16, 32, 64};
    for (size_t i = 1; i + 1 < args.size(); i += 2) {
      if (args[i] == "-npp") npp = std::stoi(args[i + 1]);
      if (args[i] == "-ntg") ntg = std::stoi(args[i + 1]);
      if (args[i] == "-npl") npl = parse_list(args[i + 1]);
    }
    const int max_pl = *std::max_element(npl.begin(), npl.end());
    State s = make_state(m, npp, max_pl, npp + ntg + 16);
    g_xb = s.xb;
    std::vector<int> prompt(npp);
    for (int i = 0; i < npp; i++) prompt[i] = (int)((i * 2654435761u) % m.hp.n_vocab);
    auto run = [&](int pl, double &t_pp, double &t_tg) {
      std::fill(s.seq_pos.begin(), s.seq_pos.end(), 0);
      std::vector<int> next(pl);
      double t0 = now();
      for (int b = 0; b < pl; b++) next[b] = prefill(cfg, m, s, b, prompt.data(), npp);
      double t1 = now();
      for (int i = 0; i < ntg; i++) decode_step(cfg, m, s, pl, next.data());
      t_pp = t1 - t0;
      t_tg = now() - t1;
    };
    double a, b;
    run(1, a, b);  // warmup
    printf("level %d: |    PP |     TG |    B |   T_PP s | S_PP t/s |   T_TG s | S_TG t/s |\n", cfg.level);
    for (int pl : npl) {
      double t_pp, t_tg;
      run(pl, t_pp, t_tg);
      printf("level %d: | %5d | %6d | %4d | %8.3f | %8.2f | %8.3f | %8.2f |\n", cfg.level, npp, ntg, pl, t_pp,
             pl * npp / t_pp, t_tg, pl * ntg / t_tg);
      fflush(stdout);
    }
    return 0;
  }
  return 1;
}
