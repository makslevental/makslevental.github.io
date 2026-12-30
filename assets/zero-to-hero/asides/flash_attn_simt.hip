// Superseded kernel, kept for the post's asides. It was a rung of an earlier
// version of the ladder and was replaced by a better solution to the same
// bottleneck (see asides/README.md). Not compiled; it relies on helpers from
// engine/engine.hip (load_w, block_reduce, ...).

// ---------------------------------------------------------------------------
// (old ladder) Level 7: flash attention for prefill (SIMT, fp32, online softmax).
// A block handles one KV head and 16 consecutive tokens; since 4 query heads
// share each KV head (GQA) that is 64 query rows sharing every K/V tile.
// 4 lanes per row, each owning 8 interleaved float4s (32 dims) of q and o.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 ld4(const float *p) { return *(const float4 *)p; }
__device__ __forceinline__ float4 ld4(const _Float16 *p) {
  typedef _Float16 half4 __attribute__((ext_vector_type(4)));
  half4 h = *(const half4 *)p;
  return make_float4(h[0], h[1], h[2], h[3]);
}

// q, out: [T, n_head, HD]; kc, vc: [ctx, n_kv, HD]
template <int N_REP, typename KV>
__global__ void __launch_bounds__(256) flash_attn(const float *q_, const KV *kc_, const KV *vc_, float *out_,
                                                  int T, int n_head, int n_kv, const int *posp, float scale, int ctx) {
  constexpr int HD = 128, TQ = 64 / N_REP, KT = 32, C4 = HD / 4 / 4;  // C4 float4s per lane
  __shared__ float4 Ks[KT][HD / 4], Vs[KT][HD / 4];
  view32<const float4, dyn, dyn, HD / 4> q((const float4 *)q_, T, n_head);
  view32<const KV, dyn, dyn, HD / 4, 4> kc(kc_, ctx, n_kv), vc(vc_, ctx, n_kv);  // groups of 4 dims
  view32<float4, dyn, dyn, HD / 4> out((float4 *)out_, T, n_head);
  const int tid = threadIdx.x, row = tid / 4, part = tid % 4;
  const int g = blockIdx.y, t = (int)blockIdx.x * TQ + row / N_REP, h = g * N_REP + row % N_REP;
  const int pos0 = *posp;
  const int my_last = pos0 + t;  // last key this row may attend to
  const int n_keys = pos0 + min((int)blockIdx.x * TQ + TQ, T);
  float4 qv[C4], o[C4];
  const int tq = min(t, T - 1);
  for (int c = 0; c < C4; c++) {
    float4 v = q[tq, h, part + 4 * c];
    qv[c] = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    o[c] = make_float4(0, 0, 0, 0);
  }
  float m = -INFINITY, l = 0;
  for (int j0 = 0; j0 < n_keys; j0 += KT) {
    for (int i = tid; i < KT * HD / 4; i += 256) {
      int j = i / (HD / 4), c = i % (HD / 4);
      bool ok = j0 + j < n_keys;
      Ks[j][c] = ok ? ld4(&kc[j0 + j, g, c, 0]) : make_float4(0, 0, 0, 0);
      Vs[j][c] = ok ? ld4(&vc[j0 + j, g, c, 0]) : make_float4(0, 0, 0, 0);
    }
    __syncthreads();
    float s[KT], tmax = -INFINITY;
#pragma unroll
    for (int j = 0; j < KT; j++) {
      float acc = 0;
      for (int c = 0; c < C4; c++) {
        float4 k = Ks[j][part + 4 * c];
        acc += k.x * qv[c].x + k.y * qv[c].y + k.z * qv[c].z + k.w * qv[c].w;
      }
      acc += __shfl_xor(acc, 1);
      acc += __shfl_xor(acc, 2);
      s[j] = j0 + j <= my_last ? acc : -INFINITY;
      tmax = fmaxf(tmax, s[j]);
    }
    float mnew = fmaxf(m, tmax);
    float alpha = expf(m - mnew);  // m = -inf on the first tile -> alpha = 0
    l *= alpha;
    for (int c = 0; c < C4; c++) o[c] = make_float4(o[c].x * alpha, o[c].y * alpha, o[c].z * alpha, o[c].w * alpha);
#pragma unroll
    for (int j = 0; j < KT; j++) {
      float p = expf(s[j] - mnew);
      l += p;
      for (int c = 0; c < C4; c++) {
        float4 v = Vs[j][part + 4 * c];
        o[c].x += p * v.x; o[c].y += p * v.y; o[c].z += p * v.z; o[c].w += p * v.w;
      }
    }
    m = mnew;
    __syncthreads();
  }
  if (t >= T) return;
  float inv = 1.f / l;
  for (int c = 0; c < C4; c++) out[t, h, part + 4 * c] = make_float4(o[c].x * inv, o[c].y * inv, o[c].z * inv, o[c].w * inv);
}
