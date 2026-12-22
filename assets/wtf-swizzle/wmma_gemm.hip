// fp16 GEMM on RDNA3 WMMA ("tensor core") instructions, staged through LDS.
// Three variants that differ *only* in how a 128 x 64-half tile is laid out
// in LDS: naive row-major, row-major + 16 B padding, and XOR-swizzled.
//
//   C[M][N] (fp32) = A[M][K] (fp16) * B[N][K]^T (fp16)
//
//   hipcc -O3 --offload-arch=gfx1100 wmma_gemm.hip -o wmma_gemm && ./wmma_gemm

#include "common.h"
#include <cmath>
#include <cstring>
#include <vector>

typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));

constexpr int BM = 128, BN = 128, BK = 64;  // block tile; BK halves = 128 B per row
constexpr int CHUNKS = BK / 8;              // 16 B chunks per row = 8
constexpr int THREADS = 256;                // 8 waves, arranged 2 (m) x 4 (n)

enum Layout { NAIVE = 0, PADDED = 1, SWIZZLED = 2 };

// Which 16 B slot of the LDS tile holds chunk `c` of row `r`.
template <int L> __device__ __forceinline__ int slot(int r, int c) {
  if constexpr (L == NAIVE) return r * CHUNKS + c;
  if constexpr (L == PADDED) return r * (CHUNKS + 1) + c;  // one spare chunk per row
  if constexpr (L == SWIZZLED) return r * CHUNKS + (c ^ (r % CHUNKS));
}

template <int L>
__global__ void __launch_bounds__(THREADS)
gemm(const _Float16 *__restrict__ A, const _Float16 *__restrict__ B, float *__restrict__ C,
     int M, int N, int K) {
  constexpr int ROW = L == PADDED ? CHUNKS + 1 : CHUNKS;  // LDS row length in chunks
  __shared__ half8 As[BM * ROW], Bs[BN * ROW];
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int wm = wave >> 2, wn = wave & 3;  // this wave owns a 64 x 32 piece of the tile
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

  float8 acc[4][2] = {};
  for (int k0 = 0; k0 < K; k0 += BK) {
    // Global -> LDS. Eight consecutive threads copy one 128 B row: coalesced.
    for (int i = 0; i < BM * CHUNKS / THREADS; i++) {
      int q = tid + i * THREADS, r = q / CHUNKS, c = q % CHUNKS;
      As[slot<L>(r, c)] = *(const half8 *)&A[(size_t)(bm + r) * K + k0 + c * 8];
      Bs[slot<L>(r, c)] = *(const half8 *)&B[(size_t)(bn + r) * K + k0 + c * 8];
    }
    __syncthreads();

    // LDS -> registers -> WMMA. For a 16x16x16 WMMA, lane l (and lane l + 16,
    // which must hold a copy) needs all 16 k-values of row l of the A tile and
    // of the B^T tile: two 16 B chunks, i.e. two ds_read_b128 per fragment.
    for (int kk = 0; kk < BK / 16; kk++) {
      half16 a[4], b[2];
      for (int f = 0; f < 4; f++) {
        int r = wm * 64 + f * 16 + (lane & 15);
        a[f] = __builtin_shufflevector(As[slot<L>(r, 2 * kk)], As[slot<L>(r, 2 * kk + 1)],
                                       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
      for (int f = 0; f < 2; f++) {
        int r = wn * 32 + f * 16 + (lane & 15);
        b[f] = __builtin_shufflevector(Bs[slot<L>(r, 2 * kk)], Bs[slot<L>(r, 2 * kk + 1)],
                                       0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
      }
      for (int i = 0; i < 4; i++)
        for (int j = 0; j < 2; j++)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }

  // Accumulator layout: element e of lane l is row 2e + l/16, column l%16.
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 2; j++)
      for (int e = 0; e < 8; e++) {
        int m = bm + wm * 64 + i * 16 + 2 * e + (lane >> 4);
        int n = bn + wn * 32 + j * 16 + (lane & 15);
        C[(size_t)m * N + n] = acc[i][j][e];
      }
}

int main(int argc, char **argv) {
  const int M = argc > 1 ? atoi(argv[1]) : 4096, N = M, K = M;
  // Small integers: fp16 inputs are exact and every exact partial sum is an
  // integer far below 2^24, so a layout bug shows up as an error >= 1.
  std::vector<_Float16> hA(size_t(M) * K), hB(size_t(N) * K);
  for (size_t i = 0; i < hA.size(); i++) hA[i] = _Float16(int(i * 7 % 5) - 2);
  for (size_t i = 0; i < hB.size(); i++) hB[i] = _Float16(int(i * 3 % 7) - 3);
  std::vector<float> hC(size_t(M) * N), hC0;

  _Float16 *A, *B;
  float *C;
  CHECK(hipMalloc(&A, hA.size() * 2));
  CHECK(hipMalloc(&B, hB.size() * 2));
  CHECK(hipMalloc(&C, hC.size() * 4));
  CHECK(hipMemcpy(A, hA.data(), hA.size() * 2, hipMemcpyHostToDevice));
  CHECK(hipMemcpy(B, hB.data(), hB.size() * 2, hipMemcpyHostToDevice));
  dim3 grid(N / BN, M / BM);

  const char *names[] = {"naive", "padded", "swizzled"};
  printf("variant,ms,TFLOPs,correct\n");
  for (int v = 0; v < 3; v++) {
    auto launch = [&] {
      if (v == NAIVE) gemm<NAIVE><<<grid, THREADS>>>(A, B, C, M, N, K);
      if (v == PADDED) gemm<PADDED><<<grid, THREADS>>>(A, B, C, M, N, K);
      if (v == SWIZZLED) gemm<SWIZZLED><<<grid, THREADS>>>(A, B, C, M, N, K);
    };
    CHECK(hipMemset(C, 0, hC.size() * 4));
    float ms = time_ms(launch);
    CHECK(hipMemcpy(hC.data(), C, hC.size() * 4, hipMemcpyDeviceToHost));
    bool ok = true;
    for (int s = 0; s < 4096 && ok; s++) {
      int m = (s * 977) % M, n = (s * 1931) % N;
      float ref = 0;
      for (int k = 0; k < K; k++) ref += float(hA[size_t(m) * K + k]) * float(hB[size_t(n) * K + k]);
      // Inputs are small integers, so any layout bug is off by >= 1. WMMA itself
      // isn't exact here: when the products at k = 2j and 2j+1 cancel to a
      // positive value it lands an ulp or two low, so allow a small tolerance.
      ok = fabsf(ref - hC[size_t(m) * N + n]) < 1e-3f;
    }
    // All three layouts must produce bit-identical results.
    if (v == 0) hC0 = hC;
    else ok = ok && !memcmp(hC.data(), hC0.data(), hC.size() * 4);
    printf("%s,%.3f,%.1f,%s\n", names[v], ms, 2.0 * M * N * K / ms / 1e9, ok ? "yes" : "NO");
  }
}
