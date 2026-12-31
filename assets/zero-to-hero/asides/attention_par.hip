// Superseded kernel, kept for the post's asides. It was a rung of an earlier
// version of the ladder and was replaced by a better solution to the same
// bottleneck (see asides/README.md). Not compiled; it relies on helpers from
// engine/engine.hip (view32, block_reduce, ...).

// One block (hd = 128 threads) per (token, head). Scores go to scratch S.
// q, out: [T, n_head, HD]; kc, vc: [ctx, n_kv, HD]; S: [T, n_head, ctx].
__global__ void __launch_bounds__(128) attention_par(const float *q_, const float *kc_, const float *vc_, float *out_,
                                                     float *S_, int n_head, int n_kv, const int *posp, int ctx,
                                                     float scale) {
  constexpr int HD = 128;
  __shared__ float4 qs[HD / 4];
  __shared__ float red[32];
  const int T = gridDim.x / n_head;
  view32<const float4, dyn, dyn, HD / 4> q((const float4 *)q_, T, n_head);
  view32<const float4, dyn, dyn, HD / 4> kc((const float4 *)kc_, ctx, n_kv);
  view32<const float, dyn, dyn, HD> vc(vc_, ctx, n_kv);
  view32<float, dyn, dyn, HD> out(out_, T, n_head);
  view32<float, dyn, dyn, dyn> S(S_, T, n_head, ctx);
  int idx = blockIdx.x, t = idx / n_head, h = idx % n_head, kvh = h / (n_head / n_kv), tid = threadIdx.x;
  int n_keys = *posp + t + 1;
  if (tid < HD / 4) qs[tid] = q[t, h, tid];
  __syncthreads();
  float *s = &S[t, h, 0];
  float mx = -INFINITY;
  for (int j = tid; j < n_keys; j += blockDim.x) {
    float acc = 0;
#pragma unroll 8
    for (int d = 0; d < HD / 4; d++) {
      float4 a = kc[j, kvh, d], b = qs[d];
      acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    s[j] = acc * scale;
    mx = fmaxf(mx, s[j]);
  }
  mx = block_reduce<true>(mx, red);
  float sum = 0;
  for (int j = tid; j < n_keys; j += blockDim.x) {
    float e = expf(s[j] - mx);
    s[j] = e;
    sum += e;
  }
  sum = block_reduce<false>(sum, red);  // (contains a __syncthreads: s[] is visible block-wide)
  float acc = 0;
  for (int j = 0; j < n_keys; j++) acc += s[j] * vc[j, kvh, tid];
  out[t, h, tid] = acc / sum;
}
