// Superseded kernel from part 2's batched ladder, kept for the post's asides:
// the LDS-staged WMMA GEMM with 16/32/64-row tiles, plus split-K. Measured
// BF16 decode (B = 16 / 32 / 64): 130 / 253 / 402 tok/s without split-K (too few
// blocks: N / 256), 183 / 336 / 569 with it. The barriers around each LDS tile
// leave little in flight; the WMMA GEMV replaces it.
// Not compiled on its own; it relies on helpers from batched/engine.hip.

// ---------------------------------------------------------------------------
// Level 3: WMMA GEMM with the block tile sized to the batch. Same staging,
// swizzle and fragments as the part-1 kernel, but BM = 16 * MF rows (MF = 1,
// 2, 4) instead of 128, and the 8 waves are laid out along N (BN = 256), each
// owning MF x 2 fragments. A batch of 20 tokens no longer pays for 128 rows.
// ---------------------------------------------------------------------------
//
// With split-K (grid z > 1), block z only covers k in [z * kslice, (z+1) * kslice)
// and adds its partial sums into Y with float atomics (Y is zeroed first for a
// plain store). That multiplies the number of blocks by grid z, which is what
// a skinny GEMM needs: its work is reading the weights, and N / 256 blocks alone
// are far too few to keep 96 CUs streaming.
template <uint32_t WT, bool ACC, int MF>
__global__ void __launch_bounds__(256) gemm_wmma_m(const void *W, const float *X, float *Y, int T, int K, int N,
                                                   int kslice) {
  constexpr int BM = 16 * MF, BN = 256, BK = 64, CH = BK / 8;
  __shared__ short8 As[BM * CH], Bs[BN * CH];
  auto slot = [](int r, int c) { return r * CH + (c ^ (r % CH)); };
  const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float8 acc[MF][2] = {};
  const int kbeg = blockIdx.z * kslice, kend = min(K, kbeg + kslice);
  for (int k0 = kbeg; k0 < kend; k0 += BK) {
    for (int q = tid; q < BM * CH; q += 256) {
      int r = q / CH, c = q % CH;
      short8 a = {};
      if (bm + r < T) {
        const float4 *x4 = (const float4 *)(X + (size_t)(bm + r) * K + k0 + c * 8);
        float4 lo = x4[0], hi = x4[1];
        a = short8{(short)f32_to_bf16(lo.x), (short)f32_to_bf16(lo.y), (short)f32_to_bf16(lo.z),
                   (short)f32_to_bf16(lo.w), (short)f32_to_bf16(hi.x), (short)f32_to_bf16(hi.y),
                   (short)f32_to_bf16(hi.z), (short)f32_to_bf16(hi.w)};
      }
      As[slot(r, c)] = a;
    }
    for (int q = tid; q < BN * CH; q += 256) {
      int r = q / CH, c = q % CH;
      Bs[slot(r, c)] = load_w8_bf16<WT>(W, bn + r, K, k0 + c * 8);
    }
    __syncthreads();
#pragma unroll
    for (int kk = 0; kk < BK / 16; kk++) {
      short16 a[MF], b[2];
      for (int f = 0; f < MF; f++) {
        int r = f * 16 + (lane & 15);
        a[f] = __builtin_shufflevector(As[slot(r, 2 * kk)], As[slot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7, 8,
                                       9, 10, 11, 12, 13, 14, 15);
      }
      for (int f = 0; f < 2; f++) {
        int r = wave * 32 + f * 16 + (lane & 15);
        b[f] = __builtin_shufflevector(Bs[slot(r, 2 * kk)], Bs[slot(r, 2 * kk + 1)], 0, 1, 2, 3, 4, 5, 6, 7, 8,
                                       9, 10, 11, 12, 13, 14, 15);
      }
      for (int i = 0; i < MF; i++)
        for (int j = 0; j < 2; j++) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
    }
    __syncthreads();
  }
  for (int i = 0; i < MF; i++)
    for (int j = 0; j < 2; j++)
      for (int e = 0; e < 8; e++) {
        int m = bm + i * 16 + 2 * e + (lane >> 4);
        int n = bn + wave * 32 + j * 16 + (lane & 15);
        if (m >= T) continue;
        size_t o = (size_t)m * N + n;
        if (gridDim.z > 1) unsafeAtomicAdd(&Y[o], acc[i][j][e]);  // split-K: partial sums
        else Y[o] = ACC ? Y[o] + acc[i][j][e] : acc[i][j][e];
      }
}

