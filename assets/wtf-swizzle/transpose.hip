// Matrix transpose through LDS, three ways. Global reads and global writes
// are both coalesced in all three; they differ only in how the 32x32 tile is
// laid out in LDS.
//
//   hipcc -O3 --offload-arch=gfx1100 transpose.hip -o transpose && ./transpose

#include "common.h"

constexpr int TILE = 32, ROWS = 8;  // 32x8 threads per block, each does 4 rows

// Where element (r, c) of the tile lives in LDS.
template <int V> __device__ __forceinline__ int slot(int r, int c);
template <> __device__ __forceinline__ int slot<0>(int r, int c) { return r * TILE + c; }        // naive
template <> __device__ __forceinline__ int slot<1>(int r, int c) { return r * (TILE + 1) + c; }  // padded
template <> __device__ __forceinline__ int slot<2>(int r, int c) { return r * TILE + (c ^ r); }  // swizzled

template <int V>
__global__ void transpose(const float *__restrict__ in, float *__restrict__ out, int n) {
  __shared__ float tile[TILE * (TILE + 1)];
  int bx = blockIdx.x * TILE, by = blockIdx.y * TILE;
  int tx = threadIdx.x, ty = threadIdx.y;

  // Read a 32x32 tile, row by row: lanes walk along a row (coalesced), and
  // write it into LDS along a row too.
  for (int r = ty; r < TILE; r += ROWS)
    tile[slot<V>(r, tx)] = in[(size_t)(by + r) * n + bx + tx];
  __syncthreads();

  // Write the transposed tile, again lanes walk along a row of `out`
  // (coalesced) -- which means they walk down a *column* of the LDS tile.
  for (int r = ty; r < TILE; r += ROWS)
    out[(size_t)(bx + r) * n + by + tx] = tile[slot<V>(tx, r)];
}

int main(int argc, char **argv) {
  const int n = argc > 1 ? atoi(argv[1]) : 8192;
  const size_t bytes = size_t(n) * n * sizeof(float);
  float *h = (float *)malloc(bytes), *g = (float *)malloc(bytes);
  for (size_t i = 0; i < size_t(n) * n; i++) h[i] = float(i % 9973);
  float *in, *out;
  CHECK(hipMalloc(&in, bytes));
  CHECK(hipMalloc(&out, bytes));
  CHECK(hipMemcpy(in, h, bytes, hipMemcpyHostToDevice));
  dim3 grid(n / TILE, n / TILE), block(TILE, ROWS);

  const char *names[] = {"naive", "padded", "swizzled"};
  printf("n,variant,ms,GBps,correct\n");
  for (int v = 0; v < 3; v++) {
    auto launch = [&] {
      if (v == 0) transpose<0><<<grid, block>>>(in, out, n);
      if (v == 1) transpose<1><<<grid, block>>>(in, out, n);
      if (v == 2) transpose<2><<<grid, block>>>(in, out, n);
    };
    CHECK(hipMemset(out, 0, bytes));
    float ms = time_ms(launch);
    CHECK(hipMemcpy(g, out, bytes, hipMemcpyDeviceToHost));
    bool ok = true;
    for (size_t i = 0; i < size_t(n) && ok; i += 7)
      for (size_t j = 0; j < size_t(n) && ok; j += 13)
        ok = g[j * n + i] == h[i * n + j];
    printf("%d,%s,%.3f,%.1f,%s\n", n, names[v], ms, 2.0 * bytes / ms / 1e6, ok ? "yes" : "NO");
  }
}
