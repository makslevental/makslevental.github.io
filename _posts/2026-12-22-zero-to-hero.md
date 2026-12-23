---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: "Zero to hero: a from-scratch LLM inference engine vs llama.cpp on AMD"
tags: [gpu, amd, performance, llm]
measure: 920px
---

**TL;DR**: A naive single-file HIP inference engine for a 14B-parameter LLM runs prefill **TBD×** and decode **TBD×** slower than llama.cpp on an AMD W7900. Seven optimizations, each removing a different bottleneck, bring it to within a few percent of llama.cpp, and past it at long context. Most of the decode win comes from one kernel (the matrix-vector product), most of the prefill win from another (the matrix-matrix product on the matrix cores), and attention only starts to matter once both of those are fixed.
<!--more-->

llama.cpp is fast.
It's also a very large codebase supporting dozens of architectures, quantization formats, and backends, so it's hard to look at it and say *which* of the things it does actually make it fast.
So I went the other way: I wrote the most obvious inference engine I could for one model on one GPU, measured it against llama.cpp, and then added optimizations one at a time, measuring each, until the gap closed.
This post is that ladder.
The point isn't to beat llama.cpp (though it ends up slightly ahead at long context); it's to find the handful of tricks that give the most bang for the buck.

# Setup

**The GPU** is an AMD Radeon PRO W7900: RDNA3 (`gfx1100`), 96 compute units, 48 GB of GDDR6 at a peak of 864 GB/s, and WMMA ("matrix core") instructions for fp16/bf16 matrix multiplies.
I use ROCm 6.5.
AMD calls a warp a **wave** (32 lanes here), shared memory **LDS**, and tensor-core instructions **WMMA**; I'll use the AMD names.

**The model** is [Ministral 3 14B Instruct](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512), in BF16.
I originally wanted Devstral Small 2 (24B), which has the same architecture, but its BF16 weights are ~48 GB and the card has ~46 GB usable, so it doesn't fit without quantizing, and I wanted quantization to be an optional extra at the end rather than a requirement at the start.
Ministral 3 14B is the same architecture with a narrower FFN:

| | |
|---|---|
| layers | 40 |
| hidden size $D$ | 5120 |
| attention | 32 query heads, 8 KV heads (GQA, 4 query heads per KV head), head dim 128 |
| FFN | SwiGLU, 16384 |
| vocab | 131072 (untied output projection) |
| positions | RoPE with YaRN scaling (factor 16, base $10^9$) |
| parameters | 13.5 B, i.e. 27.0 GB in BF16 |

Each layer is the standard pre-norm Llama-style block:

```
h = x + Wo · Attention(RoPE(Wq · rmsnorm(x)), RoPE(Wk · rmsnorm(x)), Wv · rmsnorm(x))
x' = h + Wd · (silu(Wg · rmsnorm(h)) * (Wu · rmsnorm(h)))
```

**The baseline** is llama.cpp at commit `5c9cd37`, built for `gfx1100` with HIP[^hipblas], reading the same GGUF file my engine reads.

**The benchmarks** are llama-bench's two standard tests:

* **pp512** ("prompt processing"): push a 512-token prompt through the model in one batch, in tokens/s. This is **prefill**.
* **tg128** ("text generation"): generate 128 tokens one at a time, in tokens/s. This is **decode**.

Each is run at depth **d0** (empty KV cache) and **d4096** (4096 tokens of context already in the cache), so that attention over a long context shows up.
I use flash attention in llama.cpp (`-fa 1`), which is slightly faster here.
For the d4096 runs my engine times against a KV cache of that size without actually prefilling it first; attention does the same work whatever the cached values are, so the timing is the same[^depth].

**Correctness.** Every level is checked against llama.cpp on the same prompt: I compare the logits of the last prompt token and a 32-token greedy continuation.
Across all levels the logits agree to within 0.03–0.07 (out of a range of about ±20) and the KL divergence of the next-token distributions is below $10^{-4}$.
Greedy continuations agree token for token, except on one prompt where, at token 19, llama.cpp's own top two candidates differ by 0.005 and my engine, depending on the level, sometimes picks the other one[^tie].

**What "fast" means here.** Two back-of-the-envelope bounds frame everything that follows:

* **Decode** produces one token per step, and every step has to read every weight once. That's 27.0 GB per token, which at 864 GB/s is 31 ms, i.e. at most **~32 tok/s** regardless of how clever the kernels are.
* **Prefill** of 512 tokens does $2 \times 13.5\text{B} \approx 27$ GFLOP per token (plus attention), all as large matrix-matrix products, which can run on the matrix cores. That puts it in the thousands of tokens per second.

So decode is a memory-bandwidth problem and prefill is a compute problem.

Here is where llama.cpp lands:

| BF16 | pp512 d0 | tg128 d0 | pp512 d4096 | tg128 d4096 |
|---|---:|---:|---:|---:|
| llama.cpp | 1859 | 25.3 | 1436 | 24.7 |

25.3 tok/s for decode is 79% of the bandwidth bound; 1859 tok/s for prefill is about 50 TFLOP/s.

# The ladder

| level | adds | bottleneck it removes | pp512 d0 | tg128 d0 |
|---:|---|---|---:|---:|
| 0 | naive engine | – | TBD | TBD |
| 1 | coalesced GEMV | decode matmuls | TBD | TBD |
| 2 | block-parallel RMSNorm | a serial reduction | TBD | TBD |
| 3 | fusion | kernel count, memory round trips | 2.58 | 12.5 |
| 4 | HIP graphs | kernel launch overhead | 2.56 | 12.5 |
| 5 | WMMA GEMM | prefill matmuls | 553 | 12.3 |
| 6 | fp16 KV cache + split-K decode attention | decode attention | 590 | 26.5 |
| 7 | WMMA flash attention | prefill attention | 1820 | 26.5 |
| | **llama.cpp** | | **1859** | **25.3** |

Every level is a standalone file in [`assets/zero-to-hero`](https://github.com/makslevental/makslevental.github.io/tree/master/assets/zero-to-hero) (`level0.hip` … `level7.hip`, plus a [GGUF reader]({{ "/assets/zero-to-hero/gguf.h" | absolute_url }})), and each builds with `hipcc -O3 --offload-arch=gfx1100 levelN.hip`.
Level N also contains every earlier level behind a runtime flag, so `./engine model.gguf --level 3 bench` reproduces row 3.

## Level 0: the naive engine

The naive engine is ~550 lines: a GGUF parser that mmaps the file and copies each tensor to the GPU, a dozen kernels, and a loop over layers.
Activations are fp32, weights stay in whatever format the file has (here BF16), and every kernel is the first thing you'd write: **one thread per output element**.

The matmul, $Y = X W^\top$ for $T$ tokens, looks like this ([`level0.hip`]({{ "/assets/zero-to-hero/level0.hip" | absolute_url }})):

```c++
template <uint32_t WT>
__global__ void matmul_naive(const void *W, const float *X, float *Y, int T, int K, int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= T * N) return;
  int t = i / N, n = i % N;
  float acc = 0;
  for (int k = 0; k < K; k++) acc += load_w<WT>(W, (size_t)n * K + k) * X[(size_t)t * K + k];
  Y[i] = acc;
}
```

RMSNorm is one thread per row, attention is one thread per (token, head) looping over every key, and after the last layer the logits are copied back to the host and argmaxed there.

It produces the right tokens, at **TBD** tok/s of prefill and **TBD** tok/s of decode.

## Level 1: coalesced GEMV (decode matmuls)

In decode, $T = 1$, so every matmul is a matrix-*vector* product (GEMV), and the job is to stream 27 GB of weights through the GPU as fast as the memory allows.
The naive kernel is terrible at this, for a reason that's invisible in the source: thread `n` reads row `n` of $W$, so the 32 lanes of a wave read 32 *different rows*, 10 KB apart.
A wave's load instruction is serviced by cache line; 32 lanes hitting 32 different lines means each load moves 32 lines to deliver 32 useful bf16 values, and the loop walks each line again on the next iteration.

The fix is to flip the mapping: **one wave per row**, with the lanes reading *consecutive* 16-byte chunks of that row, so each load instruction covers 512 contiguous bytes; then a 5-step `shfl_xor` reduction sums the 32 partial dot products ([`level1.hip`]({{ "/assets/zero-to-hero/level1.hip" | absolute_url }})):

```c++
// one wave per output row, 8 rows per 256-thread block
const uint4 *w = (const uint4 *)W + row * (K / 8);   // 8 bf16 per 16 B
for (int c = lane; c < K / 8; c += 32) {
  uint4 p = w[c];
  float4 a = x4[2 * c], b = x4[2 * c + 1];
  acc += bf16_lo(p.x) * a.x + bf16_hi(p.x) * a.y + ... + bf16_hi(p.w) * b.w;
}
acc = wave_sum(acc);
```

Prefill doesn't use this kernel (with $T > 1$ the naive matmul is still used), so only decode moves: **TBD → TBD tok/s**.
TBD: what fraction of bandwidth this reaches.

## Level 2: block-parallel RMSNorm

With the matmuls fixed, the next suspect is RMSNorm (TBD: confirm with the level 1 → 2 numbers).
The naive version has one thread sum the squares of 5120 floats, serially, then rescale them; it runs 81 times per token.
A single thread doing 10k dependent loads and FMAs is slow in absolute terms, and nothing else on the GPU runs while it does.
One block per row, with a block-wide reduction, fixes it: **TBD → TBD tok/s**.

## Level 3: fusion

Next is the number of kernels: the naive layer launches 16 kernels per layer, 644 per token, and most of the small ones write a buffer that the next kernel immediately reads back.
Four fusions take it to 8 per layer:

* **Merged QKV and gate/up.** GGUF stores rows contiguously, so uploading `Wq`, `Wk`, `Wv` back to back *is* a single `[6144 × 5120]` matrix. One GEMV instead of three.
* **Epilogues.** The output projection and the down projection add their result straight into the residual stream (`y += r` instead of `y = r` plus an add kernel), and the gate/up GEMV computes `silu(gate) * up` in its last step, so the 16384-wide intermediate is never written twice.
* **RoPE + KV-cache store.** One kernel reads the merged QKV output, rotates q and k, and writes k and v straight into the cache.
* **Argmax on the GPU**, so instead of copying 512 KB of logits to the host per token, 4 bytes come back.

**TBD → TBD tok/s.**

## Level 4: HIP graphs

The decode step is now ~325 tiny kernels per token, and each launch costs a few microseconds of CPU and driver time.
A HIP graph records the whole step once and replays it with a single launch.
The only catch is that a recorded graph can't take new kernel arguments per step, so the current position and token live in device memory: the argmax kernel writes the next token where the embedding kernel reads it, and a one-thread kernel increments the position.

Result: **12.54 → 12.53 tok/s.** Nothing.

That's not because launch overhead doesn't exist; it's because something much bigger is hiding it.
12.5 tok/s is 80 ms per token, and the weights only account for ~38 ms of that (we'll see decode hit 26.5 tok/s two levels from now with exactly the same GEMVs).
The other ~42 ms is the naive attention kernel, which we haven't touched yet.
With that in the way, shaving a few microseconds off each of 325 launches doesn't register.
(TBD: ablation, level 7 with graphs switched off, to put a number on what the graph is worth once attention is fixed.)

This is the one place where the ladder's order matters: every level removes a different bottleneck, but a level can only show its gain once the bottlenecks above it are gone.

## Level 5: WMMA GEMM (prefill matmuls)

Prefill is still running the naive matmul: **2.56 tok/s**, i.e. 200 seconds for a 512-token prompt.
For $T = 512$, the matmuls are real matrix-matrix products, and the right tool is the matrix cores.
The kernel is a standard LDS-tiled WMMA GEMM: each 256-thread block computes a 128 × 128 output tile, stages 128 × 64 tiles of activations and weights through LDS (converting the fp32 activations to bf16 on the way in), and each wave issues `v_wmma_f32_16x16x16_bf16` on 16 × 16 fragments ([`level5.hip`]({{ "/assets/zero-to-hero/level5.hip" | absolute_url }})).
The LDS tiles are XOR-swizzled (`slot = r * 8 + (c ^ (r % 8))`) so that neither the coalesced stores into LDS nor the per-lane fragment reads hit bank conflicts.

Result: **2.56 → 553 tok/s**, a factor of 216, the biggest single step in the ladder.
Decode doesn't use this kernel and doesn't move (12.53 → 12.28 tok/s; the decode code path is identical, so I'd put the difference down to run-to-run variation).

553 tok/s is still only 30% of llama.cpp, and the GEMM isn't the reason: at level 7 the same GEMM, unchanged, supports 1820 tok/s.
What's left at level 5 is, again, the naive attention, this time the prefill version: one thread per (token, head), each walking up to 512 keys serially.

> **Aside: tiling without matrix cores.** Before WMMA I tried the classic SIMT version: 64 × 64 LDS tiles, each thread accumulating a 4 × 4 block in fp32 registers ([`asides/gemm_tiled.hip`]({{ "/assets/zero-to-hero/asides/gemm_tiled.hip" | absolute_url }})). In an otherwise identical engine it got 406 tok/s against 1610 for WMMA, so it's a stepping stone rather than a rung: the WMMA kernel *is* a tiled GEMM, plus matrix cores.

## Level 6: fp16 KV cache + split-K decode attention

Here is the kernel that has been capping decode since level 1.
The naive attention gives each (token, head) to a single thread; for decode that is 32 threads in total, on a GPU that wants tens of thousands.
Each of them computes up to 128 dot products of length 128 against the cached keys and then, for each of the 128 output dimensions, walks every cached value, serially.
That is ~1 ms per layer, ~43 ms per token, even though the KV cache at this depth is only about a megabyte per layer.

Two changes fix it:

* **Split-K ("flash-decoding").** Split each head's keys into 256-key chunks, give each chunk to its own 256-thread block, have each block write an unnormalized partial output together with its softmax max and sum, and merge the chunks in a second small kernel. The 4 query heads that share a KV head (GQA) are handled by the same block, so each K/V row is read once. The grid is sized for the full context capacity and chunks past the current position exit immediately, so the HIP graph from level 4 still replays unchanged.
* **An fp16 KV cache**, which halves the bytes attention reads (llama.cpp's default too).

Result: **12.28 → 26.47 tok/s** at d0, a factor of 2.2.
26.47 tok/s × 27.0 GB is 715 GB/s, 83% of the card's peak bandwidth, and 5% faster than llama.cpp's 25.3.
At d4096 there are 17 chunks per KV head, so 136 blocks share the work, and decode goes **TBD → TBD tok/s** (llama.cpp: 24.7).

Prefill moves a little too, **553 → 590 tok/s**: it still uses the naive attention kernel, but that kernel now reads an fp16 cache.

## Level 7: WMMA flash attention (prefill attention)

The last naive kernel is prefill attention.
At 590 tok/s a 512-token prompt takes 868 ms, and ~590 ms of that is this kernel, ~15 ms per layer.
The fix is flash attention on the matrix cores ([`level7.hip`]({{ "/assets/zero-to-hero/level7.hip" | absolute_url }})).
A block handles one KV head and 16 tokens, with one wave per query head, so the 4 GQA heads share every K/V tile staged in LDS.
For each 64-key tile, each wave computes $S = QK^\top$ with 32 WMMAs, does the online softmax directly on the accumulator registers, and then $O \mathrel{+}= PV$ with 32 more.
Two layout details make this work:

* The softmax output $P$ comes out of the first WMMA in the *accumulator* layout (lane `l` holds rows `2e + l/16`, column `l % 16`), but the second WMMA needs it in the *A-operand* layout (lane `l` holds row `l % 16`). So $P$ goes through a small per-wave LDS buffer.
* The B operand of $PV$ wants $V^\top$, so V is written into LDS transposed.

Result: **590 → 1820 tok/s** at d0, 98% of llama.cpp's 1859.
A 512-token prompt now takes 281 ms; that's 13.8 TFLOP of matmuls, so the GEMMs are running at no less than 49 TFLOP/s.
At d4096 prefill goes **TBD → TBD tok/s** (llama.cpp: 1436).

> **Aside: SIMT flash attention.** A first version did the same tiling with plain fp32 FMAs, 4 lanes per query row ([`asides/flash_attn_simt.hip`]({{ "/assets/zero-to-hero/asides/flash_attn_simt.hip" | absolute_url }})). In the earlier version of the ladder it reached ~1005 tok/s at d4096, against 1483 for WMMA.

# Where it ends up

| BF16 | pp512 d0 | tg128 d0 | pp512 d4096 | tg128 d4096 |
|---|---:|---:|---:|---:|
| llama.cpp | 1859 | 25.3 | 1436 | 24.7 |
| this engine (level 7) | TBD | TBD | TBD | TBD |

TBD: summary of the remaining gap (prefill GEMM at d0) and the lead at d4096.

# Bonus: quantization (Q8_0)

Decode reads every weight once per token, so the obvious lever left is to make the weights smaller.
llama.cpp's Q8_0 format stores blocks of 32 weights as one fp16 scale plus 32 int8 values, 8.5 bits per weight, so the model shrinks from 27.0 GB to 14.4 GB.
Every level of the engine reads Q8_0 too: the GEMV dequantizes blocks on the fly, and the WMMA GEMM dequantizes to bf16 while staging into LDS.

| Q8_0 | pp512 d0 | tg128 d0 | pp512 d4096 | tg128 d4096 |
|---|---:|---:|---:|---:|
| llama.cpp | 1960 | 42.6 | TBD | TBD |
| this engine (level 7) | TBD | TBD | TBD | TBD |

**What it costs.** On wikitext-2 (512-token windows, first 100 windows), with llama.cpp's perplexity tool comparing Q8_0 against BF16: perplexity TBD vs TBD, mean KL divergence TBD, and the top token agrees TBD% of the time.

TBD: discussion.

# What I didn't do

TBD: batching / continuous batching, other quantization formats, sampling, the int8-dot path llama.cpp uses for quantized weights, CPU offload, etc.

[^hipblas]: On ROCm 6.5, llama.cpp's HIP build needs `-DCMAKE_HIP_FLAGS=-DHIPBLAS_V2`, otherwise `hipblasGemmEx` fails to compile against the hipBLAS 2.x compute-type API.
[^tie]: Small differences in summation order (fp32 accumulation in a different order, bf16 vs fp32 intermediates) move logits by a few hundredths, and that's enough to flip a 0.005 tie. On an 833-token prompt, levels 1, 2, and 5–7 match llama.cpp's greedy continuation exactly (levels 0, 3, and 4 prefill at a few tokens per second, so I didn't run them on it).
[^depth]: llama-bench does prefill the 4096 tokens before timing. The two are equivalent for timing purposes, but it's a difference worth stating.
