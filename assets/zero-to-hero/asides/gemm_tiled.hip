// Superseded kernel, kept for the post's asides. It was a rung of an earlier
// version of the ladder and was replaced by a better solution to the same
// bottleneck (see asides/README.md). Not compiled; it relies on helpers from
// engine/engine.hip (view32, weight_view, load_w, ...).

// ---------------------------------------------------------------------------
// (old ladder) Level 5: LDS-tiled SIMT GEMM for prefill. Y[T, N] (+)= X[T, K] · W[N, K]^T.
// 64x64 output tile per block, 256 threads, 4x4 outputs per thread.
// ---------------------------------------------------------------------------
template <uint32_t WT, bool ACC>
__global__ void __launch_bounds__(256) gemm_tiled(const void *W_, const float *X_, float *Y_, int T, int K, int N) {
  constexpr int BM = 64, BN = 64, BK = 16;
  auto W = weight_view<WT>(W_, N, K);
  view32<const float, dyn, dyn> X(X_, T, K);
  view32<float, dyn, dyn> Y(Y_, T, N);
  __shared__ float Xs[BK][BM + 4], Ws[BK][BN + 4];  // k-major so the inner loop reads rows
  int tid = threadIdx.x, tm = tid / 16, tn = tid % 16;
  int m0 = blockIdx.y * BM, n0 = blockIdx.x * BN;
  float acc[4][4] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // each thread loads 4 elements of each tile: (row = tid/4 , k = 4*(tid%4)..+3)
    int r = tid / 4, kk = (tid % 4) * 4;
    for (int e = 0; e < 4; e++) {
      int m = m0 + r;
      Xs[kk + e][r] = m < T ? X[m, k0 + kk + e] : 0.f;
      Ws[kk + e][r] = load_w<WT>(W, n0 + r, k0 + kk + e);
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < BK; k++) {
      float a[4], b[4];
      for (int i = 0; i < 4; i++) a[i] = Xs[k][tm * 4 + i];
      for (int j = 0; j < 4; j++) b[j] = Ws[k][tn * 4 + j];
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) acc[i][j] += a[i] * b[j];
    }
    __syncthreads();
  }
  for (int i = 0; i < 4; i++) {
    int m = m0 + tm * 4 + i;
    if (m >= T) continue;
    for (int j = 0; j < 4; j++) {
      int n = n0 + tn * 4 + j;
      Y[m, n] = ACC ? Y[m, n] + acc[i][j] : acc[i][j];
    }
  }
}
