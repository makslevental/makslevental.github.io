// Memory coalescing: every variant reads every element of `in` exactly once
// and writes every element of `out` exactly once. The only thing that changes
// is *which* element each lane of a wave reads.
//
//   hipcc -O3 --offload-arch=gfx1100 coalesce.hip -o coalesce && ./coalesce

#include "common.h"

// Thread gid reads in[idx] where idx is a permutation of gid: view `in` as an
// (n/stride) x stride matrix and read it column-major. Adjacent lanes then read
// addresses `stride` floats apart. stride = 1 is a plain copy.
__global__ void gather_strided(const float *__restrict__ in, float *__restrict__ out,
                               size_t n, size_t stride) {
  size_t gid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t rows = n / stride;
  size_t idx = (gid % rows) * stride + gid / rows;
  out[gid] = in[idx];
}

// Lanes of a wave read a scrambled permutation of the *same* 32 consecutive
// floats (one 128 B line): lane l reads element (l * 13 + 7) % 32.
__global__ void gather_shuffled(const float *__restrict__ in, float *__restrict__ out) {
  size_t gid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t lane = gid & 31;
  size_t idx = (gid & ~(size_t)31) | ((lane * 13 + 7) & 31);
  out[gid] = in[idx];
}

int main() {
  const size_t n = size_t(1) << 28;  // 256 Mi floats = 1 GiB per buffer
  float *in, *out;
  CHECK(hipMalloc(&in, n * sizeof(float)));
  CHECK(hipMalloc(&out, n * sizeof(float)));
  CHECK(hipMemset(in, 0, n * sizeof(float)));
  const int block = 256;
  const size_t grid = n / block;
  const double bytes = 2.0 * n * sizeof(float);  // one read + one write per element

  printf("pattern,stride,ms,GBps\n");
  float ms = time_ms([&] { gather_shuffled<<<grid, block>>>(in, out); });
  printf("shuffled,1,%.3f,%.1f\n", ms, bytes / ms / 1e6);
  for (size_t s : {1, 2, 4, 8, 16, 32, 64, 128}) {
    ms = time_ms([&] { gather_strided<<<grid, block>>>(in, out, n, s); });
    printf("strided,%zu,%.3f,%.1f\n", s, ms, bytes / ms / 1e6);
  }
  CHECK(hipFree(in));
  CHECK(hipFree(out));
}
