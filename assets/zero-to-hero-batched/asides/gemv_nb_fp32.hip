// Superseded kernel from part 2's batched ladder, kept for the post's asides:
// the first multi-token GEMV, reading fp32 activations. Measured BF16 decode
// (B = 2 / 4 / 8): 42.8 / 49.2 / 71.0 tok/s; it re-reads 4-8x more activation
// bytes than weight bytes from cache, so it stops scaling past B = 2.
// Not compiled on its own; it relies on helpers from batched/engine.hip.

// ---------------------------------------------------------------------------
// Level 2: multi-token GEMV. The part-1 GEMV (one wave per weight row) loads
// each 16 B chunk of the row once and dots it with NB activation rows instead
// of one, so a batch of NB tokens reads the weights once.
// ---------------------------------------------------------------------------
template <uint32_t WT, int NB>
__device__ __forceinline__ void row_dot_nb(const void *W, size_t row, const float *X, int K, int T, int lane,
                                           float (&acc)[NB]) {
  for (int j = 0; j < NB; j++) acc[j] = 0.f;
  if constexpr (WT == GGML_BF16) {
    const uint4 *w = (const uint4 *)W + row * (K / 8);
#pragma unroll 2
    for (int c = lane; c < K / 8; c += 32) {
      uint4 p = w[c];
      float wf[8] = {bf16_lo(p.x), bf16_hi(p.x), bf16_lo(p.y), bf16_hi(p.y),
                     bf16_lo(p.z), bf16_hi(p.z), bf16_lo(p.w), bf16_hi(p.w)};
#pragma unroll
      for (int j = 0; j < NB; j++) {
        if (j < T) {
          const float4 *x4 = (const float4 *)(X + (size_t)j * K) + 2 * c;
          float4 a = x4[0], b = x4[1];
          acc[j] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w +
                    wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
        }
      }
    }
  } else if constexpr (WT == GGML_Q8_0) {
    const uint8_t *w = (const uint8_t *)W + row * (K / 32) * 34;
    for (int bl = lane; bl < K / 32; bl += 32) {
      const uint8_t *blk = w + bl * 34;
      float d = (float)*(const _Float16 *)blk;
      const uint16_t *qs = (const uint16_t *)(blk + 2);
      float wf[32];
#pragma unroll
      for (int i = 0; i < 16; i++) {
        uint16_t v = qs[i];
        wf[2 * i] = d * (float)(int8_t)(v & 0xff);
        wf[2 * i + 1] = d * (float)(int8_t)(v >> 8);
      }
#pragma unroll
      for (int j = 0; j < NB; j++) {
        if (j < T) {
          const float4 *x4 = (const float4 *)(X + (size_t)j * K + bl * 32);
          float s = 0;
#pragma unroll
          for (int i = 0; i < 8; i++) {
            float4 xv = x4[i];
            s += wf[4 * i] * xv.x + wf[4 * i + 1] * xv.y + wf[4 * i + 2] * xv.z + wf[4 * i + 3] * xv.w;
          }
          acc[j] += s;
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      float wv = load_w<WT>(W, row * K + k);
      for (int j = 0; j < NB && j < T; j++) acc[j] += wv * X[(size_t)j * K + k];
    }
  }
  for (int j = 0; j < NB; j++) acc[j] = wave_sum(acc[j]);
}

// Y[T][N] (EPI) X[T][K] · W^T for T <= NB. For SWIGLU, W is [gate; up] and N
// is the number of gate rows.
template <uint32_t WT, int EPI, int NB>
__global__ void __launch_bounds__(256) gemv_nb(const void *W, const float *X, float *Y, int K, int N, int T) {
  int lane = threadIdx.x % 32, row = blockIdx.x * 8 + threadIdx.x / 32;
  if (row >= N) return;
  float r[NB];
  row_dot_nb<WT, NB>(W, row, X, K, T, lane, r);
  if constexpr (EPI == SWIGLU) {
    float u[NB];
    row_dot_nb<WT, NB>(W, (size_t)row + N, X, K, T, lane, u);
    for (int j = 0; j < NB; j++) r[j] = silu(r[j]) * u[j];
  }
  if (lane != 0) return;
  for (int j = 0; j < NB && j < T; j++) {
    float *y = Y + (size_t)j * N + row;
    *y = EPI == ACCUM ? *y + r[j] : r[j];
  }
}

