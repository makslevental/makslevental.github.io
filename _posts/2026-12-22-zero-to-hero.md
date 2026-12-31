---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: "Zero to hero: a from-scratch LLM inference engine vs llama.cpp"
tags: [gpu, amd, performance, llm]
measure: 920px
---

What does it take to be competitive with a popular, performant, LLM inference engine? Surprisingly not that much (at least on a small subset of supported workloads).
In this post I'll bring up a simple inference engine with a greatly reduced feature set which meets or beats llama.cpp.

<!--more-->

# Introduction

There are a lot of buzzwords floating around related to LLM inference: 
KV caching, FlashAttention, flash-decoding, PagedAttention, continuous batching, chunked prefill, prefix caching, speculative decoding, kernel fusion, CUDA graphs, quantization (int8, FP8, AWQ, GPTQ, K-quants), tensor parallelism, disaggregated prefill/decode.
Most of these are optimization techniques intended to improve inference performance _under certain conditions_.
This post will describe some of them and demonstrate the value on a specific model.
The goal is to illustrate that you don't need a "kitchen sink" approach to building a performant LLM inference engine _if you have a narrow use case_[^llamacpp].

The post will walk through an implementation of an inference engine purpose built for [Ministral 3 14B Instruct](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512), in BF16, on AMD Radeon PRO W7900 (Linux). 
The model was chosen specifically to fit the GPU (including KV cache).
Starting from a braindead naive implementation, we will implement seven optimizations/tricks to finally reach parity with llama.cpp on this model/GPU.

# Caveat

Everything here is about `batch size = 1`. Larger batch sizes will be treated in follow-up posts.

# The model

The model is [Ministral 3 14B Instruct](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512), in BF16:

| | |
|---|---|
| layers | 40 |
| hidden size[^hiddensize] $D$ | 5120 |
| attention | GQA, 4 query heads per KV head (32 query heads, 8 KV heads), head dim 128 |
| FFN[^ffn] | SwiGLU, 16384 |
| vocab | 131072 |
| positions | RoPE with YaRN scaling (factor 16, base $10^9$) |
| parameters | 13.5 B, i.e. 27.0 GB in BF16 |
{: .center}

Each layer is the standard pre-norm[^prenorm] Llama-style block:

$$
\begin{aligned}
h &= x + W_o \cdot \text{Attention}\big( \text{RoPE}(\hat{Q}),\ \text{RoPE}(\hat{K}),\ \hat{V} \big) \\
x' &= h + W_d \cdot \big( \text{silu}(W_g \cdot \hat{h}) \odot W_u \cdot \hat{h} \big)
\end{aligned}
$$

where $\hat{x} = \text{rmsnorm}(x)$, $\hat{h} = \text{rmsnorm}(h)$, and $\hat{Q} = W_q \cdot \hat{x}$, $\hat{K} = W_k \cdot \hat{x}$, $\hat{V} = W_v \cdot \hat{x}$.

## Definitions

**GQA (grouped-query attention)**: query heads are split into groups and each group shares one key head and one value head. In this case four query heads per KV head. The point of this is to shrink the KV cache from 640 KB per token to 160 KB per token[^shrinkkv].

**SwiGLU**: the feed-forward (FFN) block this model uses in every layer, after attention is

$$
\text{FFN}(x) = W_d \big( \text{silu}(W_g x) \odot W_u x \big), \qquad \text{silu}(z) = z \, \sigma(z) = \frac{z}{1 + e^{-z}}
$$

where $\odot$ is elementwise multiplication, $W_g$ and $W_u$ ("gate" and "up") are $16384 \times 5120$, and $W_d$ ("down") is $5120 \times 16384$.
Compared with the classic FFN, $W_2 \, \text{relu}(W_1 x)$, SwiGLU uses three matrices instead of two.
The gated version is made narrower to compensate (about $\tfrac{2}{3}$ the width, so the same number of parameters and FLOPs), and at equal cost it consistently gives better quality, so nearly every modern LLM uses it (Llama, Mistral, Qwen, etc.). 
[Shazeer's 2020 paper "GLU Variants Improve Transformer"](https://arxiv.org/abs/2002.05202) introduced it.

**RoPE (rotary position embedding)**: an attention score is a dot product $q_p \cdot k_m$ between one token's query and another token's key.
Notice that nothing in $q_p \cdot k_m$ captures/represents where those two tokens are in the sequence; without extra information, attention can't tell "dog bites man" from "man bites dog".
RoPE adds that information by rotating components of $q_p$ and $k_m$, by amounts that depend on their token's position, before the dot product.
The rotation works on pairs of elements in $q_p, k_m$: RoPE groups each vector into adjacent pairs $(x_{2i}, x_{2i+1})$ (64 here since each head's $q, k$ have dimension 128).
It treats each pair as a point in a plane and rotates it about the origin: for the token at position $p$, pair $i$ turns by the angle $p \times \theta_i$, where $\theta_i = \text{base}^{-2i/d}$ (radians) and $d = 128$ the head dimension.

Why does this transformation encode position (specifically relative position)? 
Take a query from the token at position $p$ and a key from the token at position $m$.
Pair $i$ of the query turns by $p \times \theta_i$ and pair $i$ of the key by $m \times \theta_i$, so the angle between them changes by $(p - m) \times \theta_i$.
A dot product depends only on the two lengths and the angle between the vectors, and rotation doesn't change lengths, so position enters this pair's contribution to the score only through the angle, which depends on their relative position, $p - m$, not where they sit in the overall sequence.
Note, pairs turn at very different speeds (as a function of token position):
- the rotation angle of pair 0 changes completely from one token to the next. Whatever the model stores there, the contribution of pair 0 (the first two elements of $q_p$ and $k_m$) to the score depends strongly on exact distance. But it can't tell apart distances that differ by about 6.3 positions ($2\pi/\theta_0$ where $\theta_0 = \text{base}^{-2\times 0/128} = 1$) because it wraps around.
- the rotation angle of pair 63 induces the same contribution at every distance ($\theta_{63} = \text{base}^{-2 \times 63/128} \approx 0$). Whatever the model stores there gets matched the same way whether the key is 1 or 4096 tokens back. Position has no effect on it.
- pairs with rotation angles in between are sensitive to distance over intermediate ranges.

Ministral uses a very large base, $10^9$, which makes its slowest pair turn by only about $10^{-9}$ radians per position (before YaRN scaling).

**YaRN ("Yet another RoPE extensioN")**: a recipe for running a model at longer context than it was trained on. 
Naively, positions past the training length produce rotation angles the model has never seen. 
YaRN rescales the frequencies unevenly: fast-rotating pairs are left alone, slow ones are stretched by the scale factor (16 here, so about 16× the original context), and the pairs in between are blended. 
It also multiplies the attention logits by a small temperature factor to keep softmax sharpness constant at long range.

# Setup

The full system:

| | |
|---|---|
| GPU | AMD Radeon PRO W7900: `gfx1100`, 96 CUs, 48 GB GDDR6 (384-bit, 864 GB/s), PCIe 4.0 x16 |
| CPU | AMD Ryzen Threadripper PRO 7975WX: 32 cores / 64 threads, up to 5.35 GHz, 128 MB L3 |
| RAM | 512 GB DDR5-4800 ECC (8 × 64 GB RDIMM, 8 channels) |
| motherboard | ASUS Pro WS WRX90E-SAGE SE |
| storage | 4 TB NVMe |
| OS | Ubuntu 22.04.5 LTS, kernel 6.8.0 |
| GPU software | ROCm 10.2 (HIP 7.17) |
{: .center}

Note, AMD calls a warp a **wave** (32 lanes here), shared memory **LDS**, and tensor-core instructions **WMMA**.

## llama.cpp

The baseline is llama.cpp at commit [`5c9cd37`](https://github.com/ggml-org/llama.cpp/commit/5c9cd370bbf6c9fa4aaf4a73fd28c89df47d6098), built for `gfx1100` with HIP, reading the same GGUF file my engine reads.

The benchmarks are llama-bench's two standard tests:

* **pp512** ("prompt processing"): push a 512-token prompt through the model in one batch, in tokens/s (this is the prefill benchmark).
* **tg128** ("text generation"): generate 128 tokens one at a time, in tokens/s (this is the decode benchmark).


Each is run at depth **d0** (empty KV cache) and **d4096** (4096 tokens of context already in the cache), so that attention over a long context is measured.
I use flash attention in llama.cpp (`-fa 1`) which is about 1% faster at d0 and 16–35% faster at d4096, so it's the stronger baseline.
For the d4096 runs my engine times against a KV cache of that size without actually prefilling it first; attention does the same work whatever the cached values are, so the timing is the same[^depth].

Every optimization/feature/addition (called "level" in the post) is checked against llama.cpp on the same prompt.
For validation/correctness I compared the logits of the last prompt token and a 32-token greedy continuation[^greedy].

# The features ("levels")

Starting from the completely naive implementation, reaching parity with llama.cpp took roughly seven distinct improvements/features. 

| level | adds | bottleneck it removes |
|---:|---|---|
| 0 | naive engine | – |
| 1 | KV cache | recomputing earlier tokens' K and V |
| 2 | coalesced GEMV | decode matmuls |
| 3 | block[^block]-parallel RMSNorm | a serial reduction |
| 4 | split-K decode attention | decode attention |
| 5 | WMMA GEMM | prefill matmuls |
| 6 | fp16 KV cache + WMMA flash attention | prefill attention |
| 7 | fusion | kernel count, memory round trips |
{: .center}

Then the cumulative improvements to tok/s for prefill and decode:

{% include zero-to-hero/ladder.svg %}
{: .center}

The goal was for each feature to address a specific bottleneck and to gradually improve either prefill or decode.
It didn't work out exactly like that (the KV cache, split-K decode attention, the WMMA GEMM, and flash attention made the biggest differences) but I'll still describe all the changes.

# Prerequisites

I hate index/offset arithmetic so instead of writing out the offset arithmetic longhand (`x[t * D + i]`), the kernels in this post index through `cuda::std::mdspan` views from libhipcxx, ROCm's port of NVIDIA's libcudacxx.
Almost all of the snippets below use some form of the following templates:

```c++
#include <cuda/std/mdspan>
// an extent given at runtime instead of compile time
constexpr size_t dyn = cuda::std::dynamic_extent;
// a pointer plus its shape: view32<float, dyn, 128> x(p, T) is a [T, 128] array
// view32 computes offsets in 32 bits, view64 in 64 bits
template <class T, size_t... E> using view32 = cuda::std::mdspan<T, cuda::std::extents<int, E...>>;
template <class T, size_t... E> using view64 = cuda::std::mdspan<T, cuda::std::extents<size_t, E...>>;
```

In the end, the views compile away and, e.g., `x[t, i]` becomes the same multiply-add as `x[t * D + i]`.

Note, multi-index `operator[]` needs C++23, and libhipcxx only turns it on with `-D_LIBCUDACXX_HAS_MULTIARG_OPERATOR_BRACKETS`.

# Level 0: the naive engine

The naive engine is ~620 lines. 
It's a GGUF parser that mmaps the weights and copies each tensor to the GPU, a dozen kernels, and a loop over layers.
Activations are fp32, weights stay in BF16, and every kernel is completely naive (one thread per output element).

The forward pass over $T$ tokens looks basically like this:

```c++
// cdiv(n, b) = (n + b - 1) / b: the number of b-thread blocks that covers n threads
// D = 5120 (hidden size), F = 16384 (FFN size), n_vocab = 131072
// one thread per (token, channel): look up each token's embedding row
embed_naive<<<cdiv(T * D, 256), 256>>>(tok_embd, s.tok, s.x, T, D);
for (int l = 0; l < 40; l++) {
  const Layer &L = m.layers[l];
  // one thread per token
  rmsnorm_naive<<<cdiv(T, 256), 256>>>(s.x, L.attn_norm, s.xn, T, D, eps);
  // q, k, v projections: one thread per output element
  matmul_naive<<<cdiv(T * n_q_head * head_dim, 256), 256>>>(L.wq, s.xn, s.q, T, D, n_q_head * head_dim);
  matmul_naive<<<cdiv(T * n_kv_head * head_dim, 256), 256>>>(L.wk, s.xn, s.k, T, D, n_kv_head * head_dim);
  matmul_naive<<<cdiv(T * n_kv_head * head_dim, 256), 256>>>(L.wv, s.xn, s.v, T, D, n_kv_head * head_dim);
  // one thread per (token, head, pair)
  rope_naive<<<cdiv(T * n_q_head * head_dim / 2, 256), 256>>>(s.q, T, n_q_head, head_dim, rope, true);
  rope_naive<<<cdiv(T * n_kv_head * head_dim / 2, 256), 256>>>(s.k, T, n_kv_head, head_dim, rope, false);
  // one thread per (token, query head), 64-thread blocks
  attention_naive<<<cdiv(T * n_q_head, 64), 64>>>(s.q, s.k, s.v, s.att, s.S, T, max_ctx);
  // output projection, then the residual: x += att · Wo^T
  matmul_naive<<<cdiv(T * D, 256), 256>>>(L.wo, s.att, s.xn, T, n_q_head * head_dim, D);
  add_naive<<<cdiv(T * D, 256), 256>>>(s.x, s.xn, T * D);
  rmsnorm_naive<<<cdiv(T, 256), 256>>>(s.x, L.ffn_norm, s.xn, T, D, eps);
  // FFN: g = silu(xn · Wg^T) * (xn · Wu^T), then x += g · Wd^T
  matmul_naive<<<cdiv(T * F, 256), 256>>>(L.wg, s.xn, s.g, T, D, F);
  matmul_naive<<<cdiv(T * F, 256), 256>>>(L.wu, s.xn, s.u, T, D, F);
  silu_mul_naive<<<cdiv(T * F, 256), 256>>>(s.g, s.u, T * F);
  matmul_naive<<<cdiv(T * D, 256), 256>>>(L.wd, s.g, s.xn, T, F, D);
  add_naive<<<cdiv(T * D, 256), 256>>>(s.x, s.xn, T * D);
}
// only the last token's logits are needed: its row of x, normed, times the output matrix
rmsnorm_naive<<<1, 256>>>(&view32<float, dyn, dyn>(s.x, T, D)[T - 1, 0], out_norm, s.xn, 1, D, eps);
matmul_naive<<<cdiv(n_vocab, 256), 256>>>(output, s.xn, s.logits, 1, D, n_vocab);
```

256-thread block size was picked as a reasonable default (no further tuning was done).

Since there's no KV cache, nothing is kept from one step to the next, so to generate each token the engine runs the whole sequence so far through the model again, from position 0:

```c++
// s.tok holds the whole sequence; s.len counts the tokens before the T new ones.
// Returns the next token, which is also appended to s.tok for the next step.
static int step(const Model &m, State &s, int T, std::vector<float> &logits) {
  // always start from position 0
  reset_pos<<<1, 1>>>(s.pos);
  s.len += T;
  // the whole sequence, every time
  forward(m, s, s.len);
  // copy all 131072 logits back and argmax on the host
  logits.resize(m.hp.n_vocab);
  hipMemcpy(logits.data(), s.logits, m.hp.n_vocab * sizeof(float), hipMemcpyDeviceToHost);
  int best = std::max_element(logits.begin(), logits.end()) - logits.begin();
  hipMemcpy(s.tok + s.len, &best, sizeof(int), hipMemcpyHostToDevice);
  return best;
}
```

It produces the right tokens at 2.64 tok/s of prefill (a 512-token prompt takes over three minutes, 750× slower than llama.cpp), and its decode slows down with every token (the first 16 tokens come at 0.21 tok/s, and 128 would average about 0.03 tok/s[^est], over an hour, roughly 800× slower than llama.cpp).
At d4096 every generated token is a 4097-token pass of about 24 minutes. But everyone has to start somewhere!

## RMSNorm 

RMSNorm normalizes each token's hidden vector by its root-mean-square, then rescales each channel:

$$
y_i = \frac{x_i}{\text{rms}(x)} \, w_i, \qquad \text{rms}(x) = \sqrt{\frac{1}{D} \sum_{j=1}^{D} x_j^2 + \varepsilon}
$$

where $w$ is a learned per-channel scale and $\varepsilon$ keeps the division finite.
The naive kernel gives each row (token) to a single thread, which sums the squares of all 5120 entries:

```c++
// One row per SIMT thread
__global__ void rmsnorm_naive(
    const float *x_, const float *w, float *y_, int T, int D, float eps
) {
  view32<const float, dyn, dyn> x(x_, T, D);
  view32<float, dyn, dyn> y(y_, T, D);
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= T) 
      return;
  float ss = 0;
  for (int i = 0; i < D; i++) 
      ss += x[t, i] * x[t, i];
  float inv = rsqrtf(ss / D + eps);
  for (int i = 0; i < D; i++) 
      y[t, i] = x[t, i] * inv * w[i];
}
```

## GEMM

The matmul, $Y = X W^\top$ for $T$ tokens, looks like this ([`level0.hip`]({{ "/assets/zero-to-hero/level0.hip" | absolute_url }})):

```c++
// One row * col dot product per SIMT thread
// W is bf16, stored as raw 16-bit patterns
__global__ void matmul_naive(
    const uint16_t *W_, const float *X_, float *Y_, int T, int K, int N
) {
  view32<const uint16_t, dyn, dyn> W(W_, N, K);
  view32<const float, dyn, dyn> X(X_, T, K);
  view32<float, dyn, dyn> Y(Y_, T, N);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * N) 
      return;
  // idx is the flat index into Y[T, N]
  int t = idx / N, n = idx % N;
  float acc = 0;
  for (int k = 0; k < K; k++) {
      // bf16 -> fp32: the top 16 bits of an fp32
      float wf = __uint_as_float((uint32_t)W[n, k] << 16);
      acc += wf * X[t, k];
  }
  Y[t, n] = acc;
}
```

## RoPE

RoPE is one thread per (token, head, pair), rotating its pair $(x_{2i}, x_{2i+1})$ in place by the angle $p\times\theta_i$:

```c++
// cos and sin of pair i's angle at position pos, with YaRN
__device__ void rope_cos_sin(const Rope &r, int pos, int i, float &c, float &s) {
  // p * theta_i, theta_i = base^(-2i/d)
  float theta_extrap = pos * powf(r.theta_scale, (float)i);
  // slowed down by the YaRN factor (16)
  float theta_interp = r.freq_scale * theta_extrap;
  // YaRN: fast pairs keep their original angle, slow pairs get the slowed one,
  // and the pairs in between blend linearly
  float y = (i - r.corr_lo) / fmaxf(0.001f, r.corr_hi - r.corr_lo);
  float ramp = 1.f - fminf(1.f, fmaxf(0.f, y));
  float theta = theta_interp * (1 - ramp) + theta_extrap * ramp;
  float mscale = r.mscale * (1.f + 0.1f * logf(1.f / r.freq_scale));
  c = cosf(theta) * mscale;
  s = sinf(theta) * mscale;
}

// One (token, head, pair) per SIMT thread; x is [T, n_heads, head_dim], rotated in place
__global__ void rope_naive(
    float *x_, int T, int n_heads, int head_dim, Rope r, bool is_q
) {
  // 64 pairs per head
  int half = head_dim / 2;
  // x as [T * n_heads, half, 2]: row t * n_heads + head, pair i, element 0 or 1
  view32<float, dyn, dyn, 2> x(x_, T * n_heads, half);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * n_heads * half) 
      return;
  // idx = (t * n_heads + head) * half + i, i.e. the flat index into [T, n_heads, half]
  int i = idx % half, row = idx / half, t = idx / (half * n_heads);
  // the whole sequence from position 0
  int pos = t;
  float c, s;
  rope_cos_sin(r, pos, i, c, s);
  // x[t, head, 2*i], x[t, head, 2*i+1]
  float x0 = x[row, i, 0], x1 = x[row, i, 1];
  // q only: attention temperature
  float scale = is_q ? attn_temp(r, pos) : 1.f;
  x[row, i, 0] = (x0 * c - x1 * s) * scale;
  x[row, i, 1] = (x0 * s + x1 * c) * scale;
}
```

## Attention

Attention is one thread per (token, query head), looping over every key it can see, then over every value once per output dimension ([interactive explainer]({{ "/assets/zero-to-hero/attention.html" | absolute_url }}) of how the work is split across blocks, waves and lanes)[^view64]:

```c++
// Ministral 3 14B's attention shape
constexpr int n_q_head = 32, n_kv_head = 8, head_dim = 128;
constexpr int group_size = n_q_head / n_kv_head;  // query heads per KV head (4)
// 1 / sqrt(head_dim); std::sqrt isn't constexpr, so it's written out
constexpr float scale = 0.08838834764831844f;

// One (token, query head) per SIMT thread. 
// k, v: this pass's keys and values for every position
// S is scratch for the scores
__global__ void attention_naive(
    const float *q_, const float *k_, const float *v_, float *out_, float *S_,
    int T, int max_ctx
) {
  view32<const float, dyn, n_q_head, head_dim> q(q_, T);
  // k and v use 64-bit offsets: the loop over keys compiles to a pointer increment
  view64<const float, dyn, n_kv_head, head_dim> k(k_, max_ctx), v(v_, max_ctx);
  view32<float, dyn, n_q_head, head_dim> out(out_, T);
  view32<float, dyn, n_q_head, dyn> S(S_, T, max_ctx);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * n_q_head) 
      return;
  // idx is the flat index into [T, n_q_head]
  int tok_idx = idx / n_q_head, qh_idx = idx % n_q_head;
  // GQA: each group of 4 consecutive query heads shares a KV head
  int kvh_idx = qh_idx / group_size;
  // causal: positions 0..tok_idx (inclusive)
  int n_keys = tok_idx + 1;
  // q[tok_idx, qh_idx, :]
  const float *q_ptr = &q[tok_idx, qh_idx, 0];
  // S[tok_idx, qh_idx, :]
  float *s_ptr = &S[tok_idx, qh_idx, 0];
  // scores = q · k_j / sqrt(head_dim), and their max
  float mx = -INFINITY;
  for (int j = 0; j < n_keys; j++) {
      // k[j, kvh_idx, :]
      const float *k_ptr = &k[j, kvh_idx, 0];
      float acc = 0;
      for (int d = 0; d < head_dim; d++) 
          acc += q_ptr[d] * k_ptr[d];
      s_ptr[j] = acc * scale;
      mx = fmaxf(mx, s_ptr[j]);
  }
  // softmax
  float sum = 0;
  for (int j = 0; j < n_keys; j++) {
      s_ptr[j] = expf(s_ptr[j] - mx);
      sum += s_ptr[j];
  }
  // out = sum_j p_j v_j
  for (int d = 0; d < head_dim; d++) {
      float acc = 0;
      for (int j = 0; j < n_keys; j++) 
          acc += s_ptr[j] * v[j, kvh_idx, d];
      out[tok_idx, qh_idx, d] = acc / sum;
  }
}
```

Note, `k` and `v` are position-major, `[max_ctx, n_kv_head, head_dim]`, rather than head-major, `[n_kv_head, max_ctx, head_dim]`.
This is because that's how the QKV projection produces them: each token's row holds all 8 KV heads' keys side by side, so storing a token is one contiguous 8 × 128-float write (and later a KV cache appends one such row per token).
It also suits this kernel's reads: at each key `j` the wave's 8 lane groups read the 8 KV heads at the same token position, which are adjacent, so the wave touches one contiguous 4 KB block per key.
On the other hand, the cost is that one head's keys aren't contiguous (walking `j` for a fixed head jumps 8 × 128 floats each step).

## SiLU

The FFN's one elementwise step, $\text{silu}(W_g \hat{h}) \odot W_u \hat{h}$, is one thread per element of the $T \times 16384$ gate and up outputs, written in place over the gate:

```c++
// silu(z) = z * sigmoid(z) = z / (1 + e^-z)
__device__ float silu(float z) { return z / (1.f + expf(-z)); }

// One element per SIMT thread: g = silu(g) * u, with n = T * F
__global__ void silu_mul_naive(float *g, const float *u, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
      return;
  g[i] = silu(g[i]) * u[i];
}
```

# Level 1: KV cache

For causal attention, a token only attends to itself and earlier token positions, so its keys and values never change once they're computed.
The KV cache just caches the results of earlier forward passes. 
Each layer gets a buffer with a K row and a V row for every token position, prefill fills it, and each decode step computes a new K row and V row for just the one new token, appends them to the buffer, and then applies attention over the cache.
The benefit is a decode step becomes a 1-token pass instead of a pass over the whole sequence, so its cost stops growing with the sequence length, apart from attention itself.

Implementing the cache is just one more kernel, which copies the new tokens' K row and V row into the next free rows, and a position counter on the GPU that says where those rows start:

```c++
// One element of the T new tokens' K and V per SIMT thread.
// k, v: [T, n_kv_head, head_dim], this pass's keys and values (after RoPE)
// k_cache, v_cache: [max_ctx, n_kv_head, head_dim], one row per position
__global__ void kv_store_naive(
    const float *k, const float *v, float *k_cache_, float *v_cache_,
    int T, int max_ctx, const int *pos
) {
  view32<float, dyn, n_kv_head, head_dim> k_cache(k_cache_, max_ctx), v_cache(v_cache_, max_ctx);
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= T * n_kv_head * head_dim)
      return;
  // rows pos..pos+T-1 (inclusive) of the cache are contiguous, like the T rows of k and v
  float *k_dst = &k_cache[*pos, 0, 0], *v_dst = &v_cache[*pos, 0, 0];
  k_dst[idx] = k[idx];
  v_dst[idx] = v[idx];
}

__global__ void advance_pos(int *pos, int T) { *pos += T; }

static int step(const Model &m, State &s, int T, std::vector<float> &logits) {
  // only the T new tokens: every earlier token's K and V are already in the cache
  forward(m, s, T);
  // the next step's tokens go in the rows after these
  advance_pos<<<1, 1>>>(s.pos, T);
  ...
}
```

Note, because the cache is position-major, the T new tokens' rows (each with all 8 KV heads) form one contiguous chunk, laid out exactly like `k` and `v`. So the kernel can copy using a flat index: `k_dst = &k_cache[*pos, 0, 0]` is the start of row `pos` (head 0, dim 0), and element `idx` of `k` goes to element `idx` of `k_dst`.

Each layer stores its new K and V right after RoPE, and the other kernels just count from `*pos` instead of from 0 so the forward pass only needs a slight change:

```diff
 // rope_naive (pos_ is the counter): token t is at position pos + t, not t
-  int pos = t;
+  int pos = *pos_ + t;
 // attention_naive: attend over the cache, positions 0..pos+tok_idx (inclusive)
-  int n_keys = tok_idx + 1;
+  int n_keys = *pos + tok_idx + 1;
 // l: layer, s: state
 // forward, per layer
+  kv_store_naive<<<cdiv(T * n_kv_head * head_dim, 256), 256>>>(
        s.k, s.v, s.k_cache[l], s.v_cache[l], T, s.max_ctx, s.pos);
-  attention_naive<<<cdiv(T * n_q_head, 64), 64>>>(s.q, s.k, s.v, s.att, s.S, T, s.max_ctx);
+  attention_naive<<<cdiv(T * n_q_head, 64), 64>>>(
        s.q, s.k_cache[l], s.v_cache[l], s.att, s.S, T, s.max_ctx, s.pos);
```

Result: decode goes from about 0.03 to 3.00 tok/s at d0 (~95×) and from about 0.0007 to 0.21 tok/s at d4096 (~300×); the longer the context, the bigger the improvement.
Prefill is a single pass either way, so it stays at 2.64 tok/s.
In fp32 the cache costs 40 layers × (1024 K + 1024 V) × 4 bytes = 320 KB per token.
At full depth (4096) that's about 1.34 GB.

# Level 2: coalesced GEMV (decode matmuls)

In decode, $T = 1$ (only one token is generated), so every matmul is a matrix-*vector* product (GEMV), and the task is to stream 27 GB of weights through the GPU as fast as the memory allows.
The naive kernel is terrible at this because thread `n` reads the entire row `n` of $W$, so the 32 lanes of a wave read 32 *different rows*, 10 KB apart.
This is bad because a wave's load instruction is serviced by cache line, so each load touches 32 different lines and uses 2 bytes of each.

The fix is to flip the mapping: one wave per row, with the lanes reading *consecutive* 16-byte (8 bf16) chunks of that row, so each load instruction covers 512 (32 × 16) contiguous bytes; then a 5-step `shfl_xor` reduction sums the 32 partial dot products ([`level2.hip`]({{ "/assets/zero-to-hero/level2.hip" | absolute_url }})):

Note, `shfl_xor(x, j)` is a cross-lane operation (within a wave): on lane `i` it returns the value of `x` on lane `i ^ j`.
So, e.g., for `j = 16 = 10000`, for lanes 0-15, bit 4 (of `i`) is 0, so `i ^ 16 = i + 16`. Conversely, for lanes 16–31, bit 4 is 1, so `i ^ 16 = i - 16`.

```c++
constexpr int wave_size = 32;  // threads per wave on RDNA3 (wave32)

// bf16 -> fp32 for the low and high bf16 of a 32-bit word: the top 16 bits of an fp32
__device__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

// One wave per output row, 8 rows per 256-thread block: 
//     gemv<<<cdiv(N, 256 / wave_size), 256>>>(W, x, y, K, N)
__global__ void gemv(
    const uint16_t *W_, const float *x_, float *y, int K, int N
) {
  int lane = threadIdx.x % wave_size;
  // 256 / wave_size = 8 waves per block, one row each
  int row = blockIdx.x * (256 / wave_size) + threadIdx.x / wave_size;
  if (row >= N)
      return;
  // W as [N, K / 8] 16-byte chunks (8 bf16 each)
  // x as [K / 8, 2] float4s (the 8 floats each chunk meets)
  view64<const uint4, dyn, dyn> W((const uint4 *)W_, N, K / 8);
  view64<const float4, dyn, 2> x((const float4 *)x_, K / 8);
  // this wave's row
  const uint4 *w = &W[row, 0];
  float acc = 0;
  for (int c = lane; c < K / 8; c += wave_size) {
    // vector loads <-> global_load_b128
    uint4 p = w[c];
    float4 a = x[c, 0], b = x[c, 1];
    acc += bf16_lo(p.x) * a.x + bf16_hi(p.x) * a.y + bf16_lo(p.y) * a.z + bf16_hi(p.y) * a.w +
           bf16_lo(p.z) * b.x + bf16_hi(p.z) * b.y + bf16_lo(p.w) * b.z + bf16_hi(p.w) * b.w;
  }
  // sum the 32 lanes' partial sums: each step adds the value from the lane whose
  // index differs in one bit, so after 5 steps every lane holds the total
  for (int j = wave_size / 2; j > 0; j /= 2)
      acc += __shfl_xor(acc, j);
  // every lane has the dot product; one of them writes it
  if (lane == 0)
      y[row] = acc;
}
```

Result: decode moves 3.00 → 8.36 tok/s, 333 ms per token down to 120 ms.
Prefill doesn't use this kernel ($T > 1$ still goes to the naive matmul), so it doesn't move.

# Level 3: block-parallel RMSNorm

120 ms for decode (tg128) is still 3× the 39 ms llama.cpp achieves, so something else is now the bottleneck.
One culprit is RMSNorm.
The naive version has one thread summing the squares of 5120 floats, serially, then rescaling them.
It runs 81 times per token, and nothing else on the GPU runs concurrently.
Instead, doing one block per row, with a block-wide reduction, is much more efficient:

```c++
constexpr int wave_size = 32;  // threads per wave on RDNA3 (wave32)

// One row (token) per 256-thread block: rmsnorm_par<<<T, 256>>>(x, w, y, D, eps)
__global__ void rmsnorm_par(const float *x_, const float *w_, float *y_, int D, float eps) {
  // one partial sum per wave (256 / 32 = 8 waves)
  constexpr int n_waves = 256 / wave_size;
  __shared__ float sums[n_waves];
  int T = gridDim.x, t = blockIdx.x;
  int lane = threadIdx.x % wave_size, wave = threadIdx.x / wave_size;
  // x, y as [T, D / 4] float4s
  view64<const float4, dyn, dyn> x((const float4 *)x_, T, D / 4);
  view64<float4, dyn, dyn> y((float4 *)y_, T, D / 4);
  // each thread sums the squares of every 256th float4 of the row (5 of the 1280),
  // so neighbouring threads read neighbouring float4s
  float ss = 0;
  for (int i = threadIdx.x; i < D / 4; i += 256) {
    float4 v = x[t, i];
    ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }
  // block-wide sum: each wave sums its 32 lanes, wave totals go through LDS,
  // then every wave sums the 8 totals
  for (int j = wave_size / 2; j > 0; j /= 2)
      ss += __shfl_xor(ss, j);
  if (lane == 0) 
      sums[wave] = ss;
  __syncthreads();
  ss = lane < n_waves ? sums[lane] : 0.f;
  for (int j = wave_size / 2; j > 0; j /= 2)
      ss += __shfl_xor(ss, j);
  float inv = rsqrtf(ss / D + eps);
  // rescale, the same every-256th split
  const float4 *w = (const float4 *)w_;
  for (int i = threadIdx.x; i < D / 4; i += 256) {
    float4 v = x[t, i], g = w[i];
    y[t, i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
  }
}
```

Result: 8.36 → 12.99 tok/s.
The difference is 43 ms per token, i.e. each single-threaded RMSNorm was taking ~0.53 ms, longer than the GEMV for a whole 5120 × 5120 weight matrix.

# Level 4: split-K decode attention

At 12.99 tok/s a token takes 77 ms, and the GEMVs account for about 39 of them.
The other ~38 ms is the naive attention kernel.
It gives each (token, head) to a single thread; for decode that is a measly 32 threads in total.
Each of them computes up to 128 dot products of length 128 against the cached keys and then, for each of the 128 output dimensions, walks every cached value, serially.
That's ~1 ms per layer, even though the KV cache at this depth is only about a megabyte per layer.

The fix is split-K ("flash-decoding"): split each KV head's cached positions into 256-position chunks, give each chunk (its keys and values) to its own 256-thread block, have each block write an unnormalized partial output together with its softmax max and sum, and merge the chunks in a second small kernel ([interactive explainer]({{ "/assets/zero-to-hero/split-k.html" | absolute_url }})).
The 4 query heads that share a KV head are handled by the same thread block, so each KV row is read once.
The grid is sized for the full context capacity and chunks past the current position exit immediately, so the launch configuration never changes from step to step.

```c++
constexpr int n_q_head = 32, n_kv_head = 8, head_dim = 128;
constexpr int group_size = n_q_head / n_kv_head;  // query heads per KV head (4)
constexpr int wave_size = 32;  // threads per wave on RDNA3 (wave32)
constexpr int vec = 4;         // floats per float4, i.e. per 16-byte load
// P·V: head_dim / vec threads cover a V row, so the 256 threads split a chunk's keys n_slices (8) ways
constexpr int n_slices = 256 / (head_dim / vec);
static_assert(group_size == 4, "one float4 component per query head of the group");
// a float4 you can index (v[h]) and do elementwise math on
typedef float f4 __attribute__((ext_vector_type(4)));

// 4 FMAs: RDNA3 has no fp32 dot-product instruction
__device__ float dot(float4 a, float4 b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// reduction as a function: combine one value from every thread of
// the block, and give every thread the result. Each component is reduced
// separately, so one call handles all group_size heads. MAX picks max or sum;
// red is LDS scratch, one f4 per wave.
template <bool MAX>
__device__ f4 block_reduce(f4 v, f4 *red) {
  auto op = [](f4 a, f4 b) {
    return MAX ? f4{fmaxf(a[0], b[0]), fmaxf(a[1], b[1]), fmaxf(a[2], b[2]), fmaxf(a[3], b[3])} : a + b;
  };
  // __shfl_xor moves 32 bits, so shuffle the 4 components one at a time
  auto shfl = [](f4 x, int j) {
    return f4{__shfl_xor(x[0], j), __shfl_xor(x[1], j), __shfl_xor(x[2], j), __shfl_xor(x[3], j)};
  };
  int lane = threadIdx.x % wave_size, wave = threadIdx.x / wave_size;
  int n_waves = blockDim.x / wave_size;
  // 1. within each wave
  for (int j = wave_size / 2; j > 0; j /= 2)
    v = op(v, shfl(v, j));
  // 2. each wave's lane 0 writes its result to LDS; the first barrier makes sure
  //    every wave has finished reading red from the previous call
  __syncthreads();
  if (lane == 0)
    red[wave] = v;
  __syncthreads();
  // 3. every wave combines the n_waves results
  v = lane < n_waves ? red[lane] : (f4)(MAX ? -INFINITY : 0.f);
  for (int j = wave_size / 2; j > 0; j /= 2)
    v = op(v, shfl(v, j));
  return v;
}

// Block (kv head g, chunk c) handles keys [256 * c, 256 * (c + 1)) for the group_size query heads that share g:
//     attn_decode_split<<<dim3(n_kv_head, n_chunks), 256>>>(
//         q, k, v, partial, max_sum, pos, n_chunks, scale, max_ctx)
//     attn_decode_merge<<<n_q_head, head_dim>>>(partial, max_sum, att, n_chunks)
// q: [n_q_head, head_dim]; k, v: [max_ctx, n_kv_head, head_dim], this layer's (fp32) cache
// partial: [n_q_head, n_chunks, head_dim], unnormalized partial outputs
// max_sum: [n_q_head, n_chunks], (max, sum) per chunk
__global__ void attn_decode_split(const float *q_, const float *k_, const float *v_, float *partial_,
                                  float2 *max_sum_, const int *pos, int n_chunks, float scale, int max_ctx) {
  __shared__ float4 qs[group_size][head_dim / vec];              // the block's query heads, pre-scaled
  __shared__ f4 ps[256];                                         // exp(score - max) per key, one component per head
  __shared__ float4 part[n_slices][group_size][head_dim / vec];  // the key slices' P·V partial sums
  __shared__ f4 red[256 / wave_size];                            // block_reduce scratch, one slot per wave
    
  view64<const float4, n_q_head, head_dim / vec> q((const float4 *)q_);
  view64<const float4, dyn, n_kv_head, head_dim / vec> k((const float4 *)k_, max_ctx);
  view64<const float4, dyn, n_kv_head, head_dim / vec> v((const float4 *)v_, max_ctx);
  view64<float4, n_q_head, dyn, head_dim / vec> partial((float4 *)partial_, n_chunks);
  view64<float2, n_q_head, dyn> max_sum(max_sum_, n_chunks);
 
  int g = blockIdx.x, c = blockIdx.y, tid = threadIdx.x, q_head_0 = g * group_size;
  int j0 = c * 256, n = min(256, *pos + 1 - j0);  // keys in this chunk
  if (n <= 0) {  // the chunk is past the current position
    if (tid < group_size)
      max_sum[q_head_0 + tid, c] = make_float2(-INFINITY, 0.f);
    return;
  }
    
  // the block's query heads, pre-scaled
  for (int i = tid; i < group_size * head_dim / vec; i += 256) {
    int h = i / (head_dim / vec), d4 = i % (head_dim / vec);
    float4 qq = q[q_head_0 + h, d4];
    qs[h][d4] = make_float4(qq.x * scale, qq.y * scale, qq.z * scale, qq.w * scale);
  }
  __syncthreads();
    
  // scores: one key per thread, for all group_size heads at once, so each key is read once
  f4 s = tid < n ? 0.f : -INFINITY;
  if (tid < n) {
    for (int d4 = 0; d4 < head_dim / vec; d4++) {
      float4 kk = k[j0 + tid, g, d4];
      for (int h = 0; h < group_size; h++)
        s[h] += dot(kk, qs[h][d4]);
    }
  }

  // softmax over the chunk, left unnormalized: the merge divides by the total
  f4 mx = block_reduce<true>(s, red);  // max over the block's 256 keys, for each head
  f4 p = 0.f;
  if (tid < n)
    for (int h = 0; h < group_size; h++)
      p[h] = expf(s[h] - mx[h]);
  ps[tid] = p;
  f4 sum = block_reduce<false>(p, red);

  // P·V: each thread owns dims vec * d4 .. vec * d4 + vec - 1 of key slice ks,
  // where slice ks is keys ks, ks + n_slices, ks + 2 * n_slices, ... of the chunk
  int d4 = tid % (head_dim / vec), ks = tid / (head_dim / vec);
  float4 acc[group_size] = {};
  // Accumulate order: loop over j, and for each key add pⱼ · vⱼ (the whole scaled row) 
  // to the output vector: acc += pⱼ · vⱼ.
  for (int j = ks; j < n; j += n_slices) {
    float4 vj = v[j0 + j, g, d4];
    f4 pj = ps[j];  // key j's unnormalized softmax weight for all group_size heads, one 16-byte read
    for (int h = 0; h < group_size; h++) {
      acc[h].x += pj[h] * vj.x;
      acc[h].y += pj[h] * vj.y;
      acc[h].z += pj[h] * vj.z;
      acc[h].w += pj[h] * vj.w;
    }
  }

  // add up the key slices and write this chunk's partial output and (max, sum)
  for (int h = 0; h < group_size; h++)
    part[ks][h][d4] = acc[h];
  __syncthreads();
  // The final combine step. 
  // After the P·V loop, each of the 8 slices holds its own partial sums in part[ks][h][d4], 
  // and each output element, (head h, float4 d4), needs the sum of its 8 slices. 
  // Each output must be computed and written exactly once, so only one group of threads does the adding
  if (ks == 0) {
    for (int h = 0; h < group_size; h++) {
      float4 o = part[0][h][d4];
      for (int i = 1; i < n_slices; i++) {
        o.x += part[i][h][d4].x;
        o.y += part[i][h][d4].y;
        o.z += part[i][h][d4].z;
        o.w += part[i][h][d4].w;
      }
      partial[q_head_0 + h, c, d4] = o;
    }
    if (d4 < group_size)
      max_sum[q_head_0 + d4, c] = make_float2(mx[d4], sum[d4]);
  }
}

// One block per query head, one thread per dim: rescale every chunk to the
// overall max, add them up, and normalize.
__global__ void attn_decode_merge(const float *partial_, const float2 *max_sum_, float *out_, int n_chunks) {
  view32<const float, n_q_head, dyn, head_dim> partial(partial_, n_chunks);
  view32<const float2, n_q_head, dyn> max_sum(max_sum_, n_chunks);
  view32<float, n_q_head, head_dim> out(out_);
  int h = blockIdx.x, d = threadIdx.x;
  float M = -INFINITY;
  for (int c = 0; c < n_chunks; c++)
    M = fmaxf(M, max_sum[h, c].x);
  float num = 0, den = 0;
  for (int c = 0; c < n_chunks; c++) {
    float2 m = max_sum[h, c];
    if (m.x == -INFINITY)  // empty chunk
      continue;
    float w = expf(m.x - M);
    num += w * partial[h, c, d];
    den += w * m.y;
  }
  out[h, d] = num / den;
}
```

Result: 12.99 → 25.55 tok/s at d0, a factor of 2.
25.55 tok/s × 27.0 GB is 690 GB/s, 80% of the card's peak bandwidth, and already at parity with llama.cpp's 25.3.
At d4096 the naive kernel is hopeless (each of the 32 threads walks all 4096 keys, then all 4096 values once per output dimension).
Split-K, on the other hand, with 17 chunks per KV head (136 blocks sharing the work), takes decode from 0.22 to 23.88 tok/s[^tg16], 1% behind llama.cpp's 24.1.
The cache is still fp32, so at this depth every token reads 1.34 GB of K and V on top of the 27 GB of weights.

After level 4, decode is essentially done. 
The only later changes to it are level 6's fp16 KV cache and fusion.

# Level 5: WMMA GEMM (prefill matmuls)

At this point prefill is still running the naive matmul at 2.64 tok/s, over three minutes for a 512-token prompt.
For $T = 512$, the matmuls are real matrix-matrix products, so the right approach is to use the matrix cores on the GPU.
The improved kernel is a standard LDS-tiled WMMA GEMM: each 256-thread block computes a 128 × 128 output tile, stages 128 × 64 tiles of activations and weights through LDS (converting the fp32 activations to bf16 on the way in), and each wave issues `v_wmma_f32_16x16x16_bf16` on 16 × 16 fragments ([`level5.hip`]({{ "/assets/zero-to-hero/level5.hip" | absolute_url }}); [interactive explainer]({{ "/assets/zero-to-hero/gemm.html" | absolute_url }})).
The LDS tiles are XOR-swizzled (`slot = r * 8 + (c ^ (r % 8))`) so that neither the coalesced stores into LDS nor the per-lane fragment reads hit bank conflicts.
One further trick is worth 10%: [software pipelining](https://en.wikipedia.org/wiki/Software_pipelining). 
The global loads for the *next* K-tile are issued before the WMMAs on the current one, and held in registers (unconverted) until the next iteration writes them into LDS, so the memory latency hides behind the math.
Without that prefetch, the finished engine prefills at about 1800 tok/s instead of 2000; with it, the GEMMs run at 61 TFLOP/s, the same as the hipBLASLt kernels llama.cpp calls for these shapes.

```c++
typedef short bf16x8 __attribute__((ext_vector_type(8)));    // 8 bf16s (as raw bits): one 16-byte chunk
typedef short bf16x16 __attribute__((ext_vector_type(16)));  // a WMMA A or B fragment: 16 bf16s per lane
typedef float float8 __attribute__((ext_vector_type(8)));    // a WMMA accumulator: 8 floats per lane

// fp32 -> bf16 bits, rounded to nearest even
__device__ short f32_to_bf16(float f) {
  uint32_t u = __float_as_uint(f);
  return (short)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
// two 16-byte chunks side by side: one lane's 16 bf16s of a fragment
__device__ bf16x16 concat(bf16x8 a, bf16x8 b) {
  // The builtin treats a and b as one combined vector of 2N lanes.
  // Note, the index's position in the argument list says which output lane it fills.
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

constexpr int wave_size = 32;                        // threads per wave on RDNA3 (wave32)
constexpr int TILE_SIZE = 16;                        // one WMMA: a 16 × 16 tile times a 16 × 16 tile
constexpr int BM = 128, BN = 128, BK = 64;           // block tile: 128 tokens × 128 outputs, K in steps of 64
constexpr int GM = 2, GN = 4;                        // wave grid: 8 waves in a 2 × 4 grid over the block tile
constexpr int WM = BM / GM, WN = BN / GN;            // each wave's piece of the tile: 64 × 32
constexpr int CHUNK_SIZE = 16 / sizeof(short);       // bf16s per 16-byte chunk (8)
constexpr int CHUNKS = BK / CHUNK_SIZE;              // 16-byte chunks per tile row (8)
constexpr int LOADS_PER_THREAD = BM * CHUNKS / 256;  // chunks each thread loads per tile (4)
constexpr int FM = WM / TILE_SIZE, FN = WN / TILE_SIZE;     // each wave's piece in 16 × 16 fragments: 4 × 2
constexpr int ACC_LEN = TILE_SIZE * TILE_SIZE / wave_size;  // accumulator elements per lane (8)
constexpr int LANE_ROWS = wave_size / TILE_SIZE;            // lanes 0-15 and 16-31 hold alternate rows (2)

// Y[T, N] = X[T, K] · W[N, K]^T, one 128 × 128 tile of Y per 256-thread block:
//     gemm_wmma<<<dim3(N / BN, cdiv(T, BM)), 256>>>(W, X, Y, T, K, N)
__global__ void gemm_wmma(const uint16_t *W_, const float *X_, float *Y_, int T, int K, int N) {
  // XOR swizzle: chunk c of tile row r is stored at column c ^ (r % 8), so neither the
  // row-wise stores nor the fragment reads (16 rows, same chunk) pile onto one LDS bank
  auto swz = [](int r, int c) { return c ^ (r % CHUNKS); };
  // this K-step's tiles of X (converted to bf16) and W, in LDS, as 16-byte chunks
  __shared__ bf16x8 As_[BM * CHUNKS], Bs_[BN * CHUNKS];
  view64<bf16x8, BM, CHUNKS> As(As_);
  view64<bf16x8, BN, CHUNKS> Bs(Bs_);
  // the same LDS tiles seen as fragments: [wave row/col][fragment][row in fragment][chunk]
  view64<bf16x8, GM, FM, TILE_SIZE, CHUNKS> Af(As_);
  view64<bf16x8, GN, FN, TILE_SIZE, CHUNKS> Bf(Bs_);
  view64<const float4, dyn, dyn, 2> X((const float4 *)X_, T, K / CHUNK_SIZE);  // a chunk's 8 floats = 2 float4s
  view64<const bf16x8, dyn, dyn> W((const bf16x8 *)W_, N, K / CHUNK_SIZE);
 
  int tid = threadIdx.x, lane = tid % wave_size, wave = tid / wave_size;
  int wm = wave / GN, wn = wave % GN;  // 8 waves in a 2 × 4 grid; each owns a 64 × 32 piece of the tile
  int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  float8 acc[FM][FN] = {};           // the wave's piece as 4 × 2 accumulators of 16 × 16

  // the next K-step's chunks, held in registers as loaded (X still fp32)
  float4 xlo[LOADS_PER_THREAD], xhi[LOADS_PER_THREAD];
  bf16x8 w[LOADS_PER_THREAD];
  auto load = [&](int k0) {
    for (int i = 0; i < LOADS_PER_THREAD; i++) {
      int q = tid + i * 256, r = q / CHUNKS, c = q % CHUNKS;  // tile row r, chunk c
      xlo[i] = xhi[i] = make_float4(0, 0, 0, 0);
      if (bm + r < T) {
        xlo[i] = X[bm + r, k0 / CHUNK_SIZE + c, 0];
        xhi[i] = X[bm + r, k0 / CHUNK_SIZE + c, 1];
      }
      w[i] = W[bn + r, k0 / CHUNK_SIZE + c];
    }
  };

  load(0);
  for (int k0 = 0; k0 < K; k0 += BK) {
    // registers -> LDS, converting X to bf16 on the way
    for (int i = 0; i < LOADS_PER_THREAD; i++) {
      int q = tid + i * 256, r = q / CHUNKS, c = q % CHUNKS;
      float4 lo = xlo[i], hi = xhi[i];
      As[r, swz(r, c)] = bf16x8{f32_to_bf16(lo.x), f32_to_bf16(lo.y), f32_to_bf16(lo.z), f32_to_bf16(lo.w),
                                f32_to_bf16(hi.x), f32_to_bf16(hi.y), f32_to_bf16(hi.z), f32_to_bf16(hi.w)};
      Bs[r, swz(r, c)] = w[i];
    }
    __syncthreads();

    // prefetch: issue the next K-step's loads now, so they're in flight during the WMMAs
    if (k0 + BK < K)
      load(k0 + BK);

    // matmul
    int row = lane % TILE_SIZE;  // lane l holds row l % 16 of each fragment
    for (int kk = 0; kk < BK / TILE_SIZE; kk++) {
      // lane l holds row l % 16 of a 16 × 16 fragment: 16 bf16s, i.e. chunks 2 kk and 2 kk + 1
      bf16x16 a[FM], b[FN];
      for (int i = 0; i < FM; i++)
        a[i] = concat(Af[wm, i, row, swz(row, 2 * kk)], Af[wm, i, row, swz(row, 2 * kk + 1)]);
      for (int j = 0; j < FN; j++)
        b[j] = concat(Bf[wn, j, row, swz(row, 2 * kk)], Bf[wn, j, row, swz(row, 2 * kk + 1)]);
      // 8 matrix-core multiply-adds: acc[i][j] += a[i] · b[j]^T, each 16 × 16 × 16
      for (int i = 0; i < FM; i++)
        for (int j = 0; j < FN; j++)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[i], b[j], acc[i][j]);
    }
    __syncthreads();  // everyone is done with this K-step's tiles before they're overwritten
  }

  // accumulator element e of lane l is row LANE_ROWS · e + l / 16, column l % 16 of its 16 × 16 piece,
  // so view Y as rows [block][wave row][fragment i][e][l / 16] × cols [block][wave col][fragment j][l % 16]
  // (the last block row can run past T, hence the row guard)
  view64<float, dyn, GM, FM, ACC_LEN, LANE_ROWS, dyn, GN, FN, TILE_SIZE>
      Yf(Y_, gridDim.y, gridDim.x);
  int half = lane / TILE_SIZE, col = lane % TILE_SIZE;
  for (int i = 0; i < FM; i++)
    for (int j = 0; j < FN; j++)
      for (int e = 0; e < ACC_LEN; e++)
        if (bm + wm * WM + i * TILE_SIZE + LANE_ROWS * e + half < T)
          Yf[blockIdx.y, wm, i, e, half, blockIdx.x, wn, j, col] = acc[i][j][e];
}
```

Result: 2.64 → 553 tok/s, a factor of 210, the biggest single step in the ladder.
That's still only 28% of llama.cpp, but now the GEMM isn't the reason.


# Level 6: fp16 KV cache + WMMA flash attention (prefill attention)

The last naive kernel is prefill attention: about 660 of the 925 ms a 512-token prompt takes at level 5, ~16 ms per layer.
The fix is flash attention on the matrix cores ([`level6.hip`]({{ "/assets/zero-to-hero/level6.hip" | absolute_url }}); [interactive explainer]({{ "/assets/zero-to-hero/flash-attention.html" | absolute_url }})).
A thread block handles one KV head and 16 tokens, with one wave per query head, so the 4 GQA heads share every KV tile staged in LDS.
For each 64-key tile, each wave computes the scores with 32 WMMAs, does the online softmax directly on the accumulator registers, and then accumulates the output with 32 more.
What makes it fast is computing everything transposed ($S^\top = K Q^\top$ and $O^\top = V^\top P^\top$).
A WMMA accumulator gives lane `l` column `l % 16` (rows `2e + l/16`, for `e` = 0…7), so in the transposed form each lane owns one *query*:

* The softmax max over a tile is a reduction within the lane plus one shuffle with the lane 16 away, which holds the other half of the keys, and rescaling the running output is one scalar per lane.
* $P^\top$, as the accumulator holds it, is almost the B operand of the second WMMA already: each lane has 8 of the 16 keys it needs and swaps for the other 8 with the lane 16 away. No trip through LDS.
* The two operands only need their keys in the *same* order, not in sorted order. So V is written into LDS transposed, with each group of 16 keys ordered [even keys, odd keys], which is the order in which $P^\top$ arrives. Each thread gathers 8 such keys and transposes them in registers, so the tile goes into LDS as 16-byte stores.

This level also switches the KV cache to fp16, the operand type of the WMMA instructions, so K and V tiles go into LDS as they are, with no conversion on the way, and the cache shrinks from 320 KB per token to 160 KB (llama.cpp's default is fp16 too).

```c++
typedef _Float16 half8 __attribute__((ext_vector_type(8)));    // 8 fp16s: one 16-byte chunk
typedef _Float16 half16 __attribute__((ext_vector_type(16)));  // a WMMA A or B fragment: 16 fp16s per lane
typedef float float8 __attribute__((ext_vector_type(8)));      // a WMMA accumulator: 8 floats per lane
typedef int int4v __attribute__((ext_vector_type(4)));         // a half8's 16 bytes as 4 ints, for shuffles

__device__ half16 concat(half8 a, half8 b) {  // as in level 5, for fp16
  return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}

constexpr int n_q_head = 32, n_kv_head = 8, head_dim = 128;
constexpr int group_size = n_q_head / n_kv_head;             // query heads per KV head (4): one wave each
constexpr int wave_size = 32, TILE_SIZE = 16;                // as in level 5
constexpr int ACC_LEN = TILE_SIZE * TILE_SIZE / wave_size;   // accumulator elements per lane (8)
constexpr int LANE_ROWS = wave_size / TILE_SIZE;             // lanes 0-15 and 16-31 hold alternate rows (2)
constexpr int CHUNK_SIZE = 16 / sizeof(_Float16);            // fp16s per 16-byte chunk (8)
constexpr int CHUNK_WORDS = 16 / sizeof(int);                // 32-bit words per chunk (4): __shfl_xor moves one
constexpr int BQ = TILE_SIZE;                                // queries (tokens) per block: one per column (16)
constexpr int BKV = 64;                                      // keys per K / V tile
constexpr int K_CHUNKS = head_dim / CHUNK_SIZE;              // 16-byte chunks per K row (16)
constexpr int V_CHUNKS = BKV / CHUNK_SIZE;                   // 16-byte chunks per V^T row (8)
constexpr int D_FRAGS = head_dim / TILE_SIZE;                // 16-wide fragments over the head dims (8)
constexpr int KEY_FRAGS = BKV / TILE_SIZE;                   // 16-wide fragments over a tile's keys (4)
constexpr int THREADS = group_size * wave_size;              // 128
static_assert(THREADS == V_CHUNKS * K_CHUNKS, "one thread per (key chunk, dim chunk) of the V tile");

// q, out: [T, n_q_head, head_dim] fp32; kc, vc: [ctx, n_kv_head, head_dim] fp16 cache.
// One block per (16 tokens, KV head); wave w handles query head kvh * group_size + w:
//     flash_attn_wmma<<<dim3(cdiv(T, BQ), n_kv_head), THREADS>>>(q, kc, vc, out, T, pos, scale, ctx)
// __launch_bounds__: without it the compiler budgets registers for up to 1024 threads and spills
__global__ void __launch_bounds__(THREADS)
flash_attn_wmma(const float *q_, const _Float16 *kc_, const _Float16 *vc_, float *out_, int T, const int *posp,
                float scale, int ctx) {
  // this tile's K and V^T in LDS as 16-byte chunks; V^T orders each 16 keys [even keys, odd keys]
  __shared__ half8 Ks_[BKV * K_CHUNKS], Vt_[head_dim * V_CHUNKS];
  view32<half8, BKV, K_CHUNKS> Ks(Ks_);            // [key, dim chunk]
  view32<half8, head_dim, V_CHUNKS> Vt(Vt_);       // [dim, key chunk]
  view32<half8, KEY_FRAGS, TILE_SIZE, K_CHUNKS> Kf(Ks_);  // the same tiles as fragments:
  view32<half8, D_FRAGS, TILE_SIZE, V_CHUNKS> Vf(Vt_);    //   [fragment][row in fragment][chunk]
  // the GEMM's XOR swizzle: chunk c of row r is stored at column c ^ (r % chunks per row)
  auto kswz = [](int r, int c) { return c ^ (r % K_CHUNKS); };
  auto vswz = [](int r, int c) { return c ^ (r % V_CHUNKS); };
  view32<const float, dyn, n_q_head, D_FRAGS, TILE_SIZE> q(q_, T);  // [token][head][fragment][dim in fragment]
  view32<const half8, dyn, n_kv_head, K_CHUNKS> kc((const half8 *)kc_, ctx), vc((const half8 *)vc_, ctx);
  view32<float, dyn, n_q_head, D_FRAGS, ACC_LEN, LANE_ROWS> out(out_, T);  // dim = 16 fragment + 2 e + half

  int tid = threadIdx.x, lane = tid % wave_size, wave = tid / wave_size;
  int col = lane % TILE_SIZE, half = lane / TILE_SIZE;
  int kvh = blockIdx.y, qh = kvh * group_size + wave, t0 = blockIdx.x * BQ;
  int pos0 = *posp;                     // tokens already in the cache before this prompt
  int n_keys = pos0 + min(t0 + BQ, T);  // keys any of the block's 16 queries can see
  int last = pos0 + t0 + col;           // causal limit: the last key this lane's query can see

  // Q^T as B operands, pre-scaled: lane l holds query l % 16, 16 dims per fragment
  half16 qb[D_FRAGS];
  int tq = min(t0 + col, T - 1);
  for (int kk = 0; kk < D_FRAGS; kk++)
    for (int d = 0; d < TILE_SIZE; d++)
      qb[kk][d] = q[tq, qh, kk, d] * scale;
  float8 o[D_FRAGS] = {};  // O^T: element e of fragment nt is dim 16 nt + 2 e + half, query col
  float m = -INFINITY, l = 0;  // this lane's query: running max and running sum of the softmax weights

  for (int j0 = 0; j0 < n_keys; j0 += BKV) {
    // K tile -> LDS, as is
    for (int i = tid; i < BKV * K_CHUNKS; i += THREADS) {
      int r = i / K_CHUNKS, c = i % K_CHUNKS;
      Ks[r, kswz(r, c)] = j0 + r < n_keys ? kc[j0 + r, kvh, c] : half8{};
    }
    // V tile -> LDS, transposed: thread (pc, c) gathers dim chunk c of the 8 keys in permuted key
    // chunk pc (16-key group pc / 2, its even or odd keys by pc % 2) and transposes them in registers
    int pc = tid / K_CHUNKS, c = tid % K_CHUNKS, k0 = pc / 2 * TILE_SIZE + pc % 2;
    half8 v[CHUNK_SIZE];
    for (int i = 0; i < CHUNK_SIZE; i++) {
      int j = j0 + k0 + 2 * i;
      v[i] = j < n_keys ? vc[j, kvh, c] : half8{};
    }
    for (int e = 0; e < CHUNK_SIZE; e++) {
      int d = c * CHUNK_SIZE + e;
      Vt[d, vswz(d, pc)] = half8{v[0][e], v[1][e], v[2][e], v[3][e], v[4][e], v[5][e], v[6][e], v[7][e]};
    }
    __syncthreads();

    // S^T = K Q^T: element e of fragment nt is key 16 nt + 2 e + half, query col
    float8 s[KEY_FRAGS] = {};
#pragma unroll 1  // rolled kk loops save registers (fully unrolled: ~15% slower at d4096)
    for (int kk = 0; kk < D_FRAGS; kk++)
      for (int nt = 0; nt < KEY_FRAGS; nt++) {
        half16 a = concat(Kf[nt, col, kswz(col, 2 * kk)], Kf[nt, col, kswz(col, 2 * kk + 1)]);
        s[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, qb[kk], s[nt]);
      }

    // online softmax: mask keys past the causal limit, then the tile's max; the lane 16 away
    // holds the same query's other keys (the other parity)
    float mx = -INFINITY;
    for (int nt = 0; nt < KEY_FRAGS; nt++)
      for (int e = 0; e < ACC_LEN; e++) {
        if (j0 + nt * TILE_SIZE + LANE_ROWS * e + half > last)
          s[nt][e] = -INFINITY;
        mx = fmaxf(mx, s[nt][e]);
      }
    mx = fmaxf(mx, __shfl_xor(mx, TILE_SIZE));
    float m_new = fmaxf(m, mx), alpha = expf(m - m_new);  // alpha rescales what's accumulated so far
    m = m_new;
    l *= alpha;
    for (int nt = 0; nt < D_FRAGS; nt++)
      o[nt] *= alpha;

    // P^T as B operands: each lane has 8 of a fragment's 16 keys (one parity), gets the other 8
    // from the lane 16 away, and puts them in V^T's order: [even keys, odd keys]
    half16 pb[KEY_FRAGS];
    for (int nt = 0; nt < KEY_FRAGS; nt++) {
      half8 mine;
      for (int e = 0; e < ACC_LEN; e++) {
        float p = expf(s[nt][e] - m_new);  // unnormalized softmax weight
        l += p;
        mine[e] = p;
      }
      int4v mi = __builtin_bit_cast(int4v, mine), oi;
      for (int i = 0; i < CHUNK_WORDS; i++)
        oi[i] = __shfl_xor(mi[i], TILE_SIZE);
      half8 other = __builtin_bit_cast(half8, oi);
      pb[nt] = half ? concat(other, mine) : concat(mine, other);
    }

    // O^T += V^T P^T
#pragma unroll 1
    for (int kk = 0; kk < KEY_FRAGS; kk++)
      for (int nt = 0; nt < D_FRAGS; nt++) {
        half16 a = concat(Vf[nt, col, vswz(col, 2 * kk)], Vf[nt, col, vswz(col, 2 * kk + 1)]);
        o[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, pb[kk], o[nt]);
      }
    __syncthreads();  // everyone is done with this tile before it's overwritten
  }

  l += __shfl_xor(l, TILE_SIZE);  // the two half-waves summed different keys
  int t = t0 + col;
  if (t < T)
    for (int nt = 0; nt < D_FRAGS; nt++)
      for (int e = 0; e < ACC_LEN; e++)
        out[t, qh, nt, e, half] = o[nt][e] / l;
}
```

Result: 553 → 1922 tok/s at d0, a factor of 3.5.
At d4096, where every prompt token attends over 4096 cached keys plus its own prefix, the naive kernel holds level 5 to 44 tok/s, and flash attention takes it to 1675 tok/s, a factor of 38.
Decode reads the same cache through level 4's split-K kernel, so it gets faster as well: at d4096, 23.86 → 24.65 tok/s (+3%), which takes it from 1% behind llama.cpp to 2% ahead.

# Level 7: fusion

The engine still launches 17 kernels per layer in decode, and most of the small ones write a buffer that the next kernel immediately reads back.
Four fusions take it to 9 per layer for decode ([`level7.hip`]({{ "/assets/zero-to-hero/level7.hip" | absolute_url }})):

* **Merged QKV and gate/up.** GGUF stores rows contiguously, so uploading `Wq`, `Wk`, `Wv` back to back *is* a single `[6144 × 5120]` matrix. Therefore, fuse into one matmul instead of three.
* **Epilogues.** The output projection and the down projection add their result straight into the residual stream (`y += r` instead of `y = r` plus an add kernel), and in decode the gate/up GEMV computes `silu(gate) * up` in its last step, so the 16384-wide intermediate is written once.
* **RoPE + KV-cache store.** One kernel reads the merged QKV output, rotates `q` and `k`, and writes `k` and `v` straight into the cache.
* **Argmax on the GPU**, so that 4 bytes come back to the host per token instead of 512 KB of logits.

Result: 1922 → 2002 tok/s of prefill (+4%) and 25.43 → 26.46 tok/s of decode (+4%).
A 512-token prompt now takes 256 ms for 12.5 TFLOP of matmuls, so the GEMMs average at least 49 TFLOP/s.

# Conclusion

Here's where level 7 ends up:

| BF16 | pp512 d0 | tg128 d0 | pp512 d4096 | tg128 d4096 |
|---|---:|---:|---:|---:|
| llama.cpp | 1990 | 25.3 | 1753 | 24.1 |
| this engine (level 7) | 2002 | 26.46 | 1751 | 25.59 |
| ratio | 1.01× | 1.05× | 1.00× | 1.06× |
{: .center}

Prefill is at parity with llama.cpp at both depths, and decode is 5–6% ahead.
From level 0, decode got about 840× faster and prefill about 760×, but most of that came from a handful of optimizations:

* **The KV cache** (level 1) is the only optimization which removes work instead of reorganizing it, and the biggest single factor for decode at d0: 0.03 → 3.0 tok/s, about 95×, because each step no longer recomputes the whole sequence.
* **The coalesced GEMV** (level 2) and **split-K decode attention** (level 4) make decode one pass over the weights and the KV cache per token: 3.0 → 8.4 → 13.0 → 25.6 tok/s, and at d4096 split-K alone is 0.22 → 23.9.
* **The WMMA GEMM** (level 5) is the biggest single factor for prefill, 2.66 → 553 tok/s (210×), because prefill's matmuls are compute-bound and the matrix cores are the most efficient way to perform that compute.
* **Flash attention** (level 6) removes the last naive kernel: 553 → 1922 tok/s at d0 and 44 → 1675 at d4096 (38×).

The block-parallel RMSNorm (1.55× on decode) and fusion (+4% on both) matter less on their own, but each fixed whatever was the largest remaining cost at that point, and leaving any of them out would just leave perf on the table.

Most of the original buzzword list (paging, batching, speculative decoding, quantization, ...) never came up, which is the point: for one model, one GPU and one sequence at a time, a small engine is enough.
It's also close to the ceiling: decode at batch size 1 reads all 27 GB of weights per token, so the card's 864 GB/s caps it at 32 tok/s, and level 7 is at 26.5.

[^llamacpp]: Obviously a tool like llama.cpp aims to be a universal/generic solution, which explains why it is indeed much more complex and does include much more of the "kitchen sink".
[^hiddensize]: Also known as the embedding dimension.
[^shrinkkv]: 2 (K and V) × 8 KV heads × head dim 128 = 2048 numbers per layer; at fp16 that's 2048 × 2 B = 4 KB, times 40 layers gives 160 KB per token. Four times that would be 640 KB.
[^ffn]: Feed-forward network.
[^prenorm]: RMS norm is applied _pre_ each layer instead of after.
[^depth]: llama-bench does prefill the 4096 tokens before timing. The two are equivalent for timing purposes.
[^greedy]: Pick the highest scoring token in the vocabulary instead of sampling from the logit distribution.
[^tg16]: At d4096, levels 1–3 decode at about 0.2 tokens per second, so their d4096 decode numbers are 16-token runs (tg16) instead of 128.
[^est]: Without a KV cache every step reruns the whole sequence, so these runs would take 68 minutes (tg128 from an empty context), 27 minutes (pp512 at d4096), and 24 minutes per generated token at d4096. So these are estimated.
[^view64]: With 32-bit offsets the compiler keeps a 32-bit index in the loop over keys, and on every iteration it sign-extends the index and does a 64-bit add before it can load `v[j, kvh_idx, d]`. With 64-bit offsets that becomes one pointer increment per key, which is what the hand-written `v + ((size_t)j * n_kv_head + kvh_idx) * head_dim + d` would compile to. On the W7900 the 32-bit version made the levels that still use this kernel up to 9% slower. Elsewhere `view32` is the default and `view64` is chosen per kernel by measuring.
[^block]: A "block" is a thread block (AMD calls it a workgroup).