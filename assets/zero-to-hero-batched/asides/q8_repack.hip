// Superseded optimization from part 2's batched ladder, kept for the post's
// asides: repacking Q8_0 weights at load time so each row is K int8 quants
// (16 B aligned) followed by its K/32 fp16 scales, instead of 34 B blocks that
// are only 2 B aligned. Measured on Q8_0 (decode tok/s): B = 1: 42.7 -> 43.9
// (+3%: alignment alone explains little of part 1's 73% vs 82% bandwidth gap);
// B = 4: 150 -> 139 (the scales now sit on separate cache lines). With the raw
// prefetch it reached 245 / 469 tok/s at B = 8 / 16, but the raw prefetch on the
// original block format with 64-k tiles does better (255 / 477), so it's gone.
// These are the level-4 pieces of the engine at the time, not compiled alone.

// Level 4: Q8_0 repacked at load time. A Q8_0 row is K/32 blocks of
// (fp16 scale, 32 int8), so the quants sit at 2 B alignment and every load is
// a 2 B load. The repacked row has the same size, but stores all K int8 quants
// first (16 B aligned) and the K/32 scales after them. The WMMA GEMV also
// prefetches the repacked quants raw (see Raw8) instead of converting them as
// they're loaded.
constexpr uint32_t GGML_Q8_0R = 1008;
__device__ __forceinline__ const int8_t *q8r_quants(const void *W, size_t row, int K) {
  return (const int8_t *)W + row * (K / 32 * 34);
}
__device__ __forceinline__ const _Float16 *q8r_scales(const void *W, size_t row, int K) {
  return (const _Float16 *)(q8r_quants(W, row, K) + K);
}

// ----
  else if constexpr (WT == GGML_Q8_0R) {  // a lane takes one 32-weight block: two 16 B loads
    const int8_t *q = q8r_quants(W, row, K);
    const _Float16 *sc = q8r_scales(W, row, K);
#pragma unroll 2
    for (int b = lane; b < K / 32; b += 32) {
      int4 raw[2] = {((const int4 *)(q + b * 32))[0], ((const int4 *)(q + b * 32))[1]};
      const int8_t *qb = (const int8_t *)raw;
      const float4 *x4 = (const float4 *)(x + b * 32);
      float s = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        float4 xv = x4[i];
        s += qb[4 * i] * xv.x + qb[4 * i + 1] * xv.y + qb[4 * i + 2] * xv.z + qb[4 * i + 3] * xv.w;
      }
      acc += (float)sc[b] * s;
    }
  }
  
// ----
  else if constexpr (WT == GGML_Q8_0R) {  // one 8 B load for 8 quants
    int2 raw = *(const int2 *)(q8r_quants(W, row, K) + k);
    const int8_t *qb = (const int8_t *)&raw;
    const float d = (float)q8r_scales(W, row, K)[k / 32];
    for (int i = 0; i < 8; i++) r[i] = f32_to_bf16(d * qb[i]);
  }
  
// ----
template <> struct Raw8<GGML_Q8_0R> {
  int2 q;
  _Float16 d;
  __device__ void load(const void *W, size_t row, int K, int k) {
    q = *(const int2 *)(q8r_quants(W, row, K) + k);
    d = q8r_scales(W, row, K)[k / 32];
  }
  __device__ short8 bf16() const {
    const int8_t *qb = (const int8_t *)&q;
    short8 r;
    for (int i = 0; i < 8; i++) r[i] = f32_to_bf16((float)d * qb[i]);
    return r;
  }
};

// ----
  else if constexpr (WT == GGML_Q8_0R) {  // a lane takes one 32-weight block: two 16 B loads
    const int8_t *q = q8r_quants(W, row, K);
    const _Float16 *sc = q8r_scales(W, row, K);
    for (int b = lane; b < K / 32; b += 32) {
      int4 raw[2] = {((const int4 *)(q + b * 32))[0], ((const int4 *)(q + b * 32))[1]};
      const int8_t *qb = (const int8_t *)raw;
      const float d = (float)sc[b];
#pragma unroll
      for (int j = 0; j < NB; j++)
        if (j < T) {
          const uint4 *x4 = (const uint4 *)(Xb + (size_t)j * K + b * 32);
          float s = 0, xf[8];
#pragma unroll
          for (int h = 0; h < 4; h++) {
            unpack_bf16x8(x4[h], xf);
            for (int e = 0; e < 8; e++) s += qb[8 * h + e] * xf[e];
          }
          acc[j] += d * s;
        }
    }
  }
  
// ----
// Q8_0 row (blocks of fp16 scale + 32 int8) -> repacked row (K int8, then K/32 scales).
static std::vector<uint8_t> repack_q8_0(const GgufTensor &t) {
  const int K = t.ne[0];
  const size_t rb = K / 32 * 34, rows = t.ne[1];
  std::vector<uint8_t> out(t.nbytes);
  for (size_t r = 0; r < rows; r++) {
    const uint8_t *src = t.data + r * rb;
    uint8_t *q = out.data() + r * rb, *sc = q + K;
    for (int b = 0; b < K / 32; b++) {
      memcpy(sc + 2 * b, src + b * 34, 2);
      memcpy(q + 32 * b, src + b * 34 + 2, 32);
    }
  }
  return out;
}

// ----
    if (g_repack && matmul && t.type == GGML_Q8_0) {
      std::vector<uint8_t> r = repack_q8_0(t);
      CHECK(hipMemcpy(d + off, r.data(), r.size(), hipMemcpyHostToDevice));
      type = GGML_Q8_0R;
    } else
    