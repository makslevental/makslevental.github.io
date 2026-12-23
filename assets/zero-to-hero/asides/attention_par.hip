// Superseded kernel, kept for the post's asides. It was a rung of an earlier
// version of the ladder and was replaced by a better solution to the same
// bottleneck (see asides/README.md). Not compiled; it relies on helpers from
// engine/engine.hip (load_w, block_reduce, ...).

// One block (hd = 128 threads) per (token, head). Scores go to scratch S.
__global__ void __launch_bounds__(128) attention_par(const float *q, const float *kc, const float *vc, float *out,
                                                     float *S, int n_head, int n_kv, const int *posp, int ctx,
                                                     float scale) {
  constexpr int HD = 128;
  __shared__ float4 qs[HD / 4];
  __shared__ float red[32];
  int idx = blockIdx.x, t = idx / n_head, h = idx % n_head, kvh = h / (n_head / n_kv), tid = threadIdx.x;
  int n_keys = *posp + t + 1;
  if (tid < HD / 4) qs[tid] = ((const float4 *)(q + (size_t)idx * HD))[tid];
  __syncthreads();
  float *s = S + (size_t)idx * ctx;
  float mx = -INFINITY;
  for (int j = tid; j < n_keys; j += blockDim.x) {
    const float4 *k4 = (const float4 *)(kc + ((size_t)j * n_kv + kvh) * HD);
    float acc = 0;
#pragma unroll 8
    for (int d = 0; d < HD / 4; d++) {
      float4 a = k4[d], b = qs[d];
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
  for (int j = 0; j < n_keys; j++) acc += s[j] * vc[((size_t)j * n_kv + kvh) * HD + tid];
  out[(size_t)idx * HD + tid] = acc / sum;
}
