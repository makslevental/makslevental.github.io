// LDS bank conflicts: each lane of a wave reads one 4-byte word from LDS at
// word address lane * stride (mod the buffer size). Every wave does the same
// number of reads; only the stride changes.
//
//   hipcc -O3 --offload-arch=gfx1100 lds_stride.hip -o lds_stride && ./lds_stride

#include "common.h"

constexpr int WORDS = 32 * 128;  // 16 KiB of LDS, enough for stride 128 * 32 lanes
constexpr int ITERS = 4096;

__global__ void lds_read(float *out, int stride) {
  __shared__ float lds[WORDS];
  for (int i = threadIdx.x; i < WORDS; i += blockDim.x) lds[i] = 0.0f;
  __syncthreads();

  int lane = threadIdx.x & 31;
  int base = (lane * stride) & (WORDS - 1);
  float acc = 0.0f;
  // Each read's address depends on the previous result (always 0 at runtime,
  // but the compiler can't know), so the reads can't be hoisted or merged.
  for (int i = 0; i < ITERS; i++) {
    int idx = (base + (int)acc) & (WORDS - 1);
    acc += lds[idx];
  }
  if (acc != 0.0f) out[threadIdx.x] = acc;  // never true; keeps the loop alive
}

int main(int argc, char **argv) {
  float *out;
  CHECK(hipMalloc(&out, 1024 * sizeof(float)));
  hipDeviceProp_t prop;
  CHECK(hipGetDeviceProperties(&prop, 0));
  const int block = 1024;                      // 32 waves per workgroup
  const int grid = prop.multiProcessorCount * 4;

  // A single stride may be given (for the profiler); otherwise sweep.
  int strides[] = {1, 2, 4, 8, 16, 32, 33, 64};
  int nstrides = sizeof(strides) / sizeof(int);
  if (argc > 1) { strides[0] = atoi(argv[1]); nstrides = 1; }

  const double reads = double(grid) * block * ITERS;
  printf("stride,ms,Greads_per_s\n");
  for (int k = 0; k < nstrides; k++) {
    int s = strides[k];
    float ms = time_ms([&] { lds_read<<<grid, block>>>(out, s); }, 10);
    printf("%d,%.3f,%.1f\n", s, ms, reads / ms / 1e6);
  }
  CHECK(hipFree(out));
}
