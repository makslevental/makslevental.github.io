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

**TL;DR**: A naive single-file HIP inference engine for a 14B-parameter LLM runs prefill 700× and decode 8× slower than llama.cpp on an AMD W7900. Six optimizations, each removing a different bottleneck, bring it to 97% of llama.cpp's prefill throughput and 5% past its decode, and 3–4% past both at 4096 tokens of context. Decode needs three of them (a coalesced matrix-vector product, a parallel RMSNorm, and split-K attention); prefill needs two (matrix-core GEMM and matrix-core flash attention); kernel fusion adds the last few percent. HIP graphs, the textbook fix for launch overhead, measured as exactly nothing.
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
| 0 | naive engine | – | 2.65 | 3.06 |
| 1 | coalesced GEMV | decode matmuls | 2.65 | 8.89 |
| 2 | block-parallel RMSNorm | a serial reduction | 2.65 | 12.75 |
| 3 | fp16 KV cache + split-K decode attention | decode attention | 2.65 | 25.80 |
| 4 | WMMA GEMM | prefill matmuls | 572 | 25.78 |
| 5 | WMMA flash attention | prefill attention | 1664 | 25.77 |
| 6 | fusion | kernel count, memory round trips | 1811 | 26.49 |
| | **llama.cpp** | | **1859** | **25.3** |

{% include zero-to-hero/ladder.svg %}

Each level removes a different bottleneck, and they're in the order that lets each one's gain show: a fix can only show up once whatever is bigger than it has been removed.
Every level is a standalone file in [`assets/zero-to-hero`](https://github.com/makslevental/makslevental.github.io/tree/master/assets/zero-to-hero) (`level0.hip` … `level6.hip`, plus a [GGUF reader]({{ "/assets/zero-to-hero/gguf.h" | absolute_url }})), and each builds with `hipcc -O3 --offload-arch=gfx1100 levelN.hip`.
Level N also contains every earlier level behind a runtime flag, so `./engine model.gguf --level 3 bench` reproduces row 3, and `--off name` switches a single optimization back off.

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

It produces the right tokens at **2.65 tok/s** of prefill (a 512-token prompt takes over three minutes) and **3.06 tok/s** of decode: 700× and 8× slower than llama.cpp.

## Level 1: coalesced GEMV (decode matmuls)

In decode, $T = 1$, so every matmul is a matrix-*vector* product (GEMV), and the job is to stream 27 GB of weights through the GPU as fast as the memory allows.
The naive kernel is terrible at this, for a reason that's invisible in the source: thread `n` reads row `n` of $W$, so the 32 lanes of a wave read 32 *different rows*, 10 KB apart.
A wave's load instruction is serviced by cache line, so each load touches 32 different lines and uses 2 bytes of each.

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

Result: **3.06 → 8.89 tok/s**, 327 ms per token down to 112 ms.
Prefill doesn't use this kernel ($T > 1$ still goes to the naive matmul), so it doesn't move.
112 ms is still 3× the 39 ms this same kernel needs once nothing else is in the way (level 3), so something else is now the bottleneck.

## Level 2: block-parallel RMSNorm

That something is, first, RMSNorm.
The naive version has one thread sum the squares of 5120 floats, serially, then rescale them; it runs 81 times per token, and nothing else on the GPU runs while it does.
One block per row, with a block-wide reduction, fixes it.

Result: **8.89 → 12.75 tok/s**.
The difference is 34 ms per token, i.e. each single-threaded RMSNorm was taking ~0.4 ms, longer than the GEMV for a whole 5120 × 5120 weight matrix.

## Level 3: fp16 KV cache + split-K decode attention

At 12.75 tok/s a token takes 78 ms, and the GEMVs account for about 39 of them.
The other ~39 ms is the naive attention kernel.
It gives each (token, head) to a single thread; for decode that is 32 threads in total, on a GPU that wants tens of thousands.
Each of them computes up to 128 dot products of length 128 against the cached keys and then, for each of the 128 output dimensions, walks every cached value, serially.
That's ~1 ms per layer, even though the KV cache at this depth is only about a megabyte per layer.

Two changes fix it:

* **Split-K ("flash-decoding").** Split each head's keys into 256-key chunks, give each chunk to its own 256-thread block, have each block write an unnormalized partial output together with its softmax max and sum, and merge the chunks in a second small kernel. The 4 query heads that share a KV head (GQA) are handled by the same block, so each K/V row is read once. The grid is sized for the full context capacity and chunks past the current position exit immediately, so the launch configuration never changes from step to step.
* **An fp16 KV cache**, which halves the bytes attention reads (llama.cpp's default too).

Result: **12.75 → 25.80 tok/s** at d0, a factor of 2.
25.80 tok/s × 27.0 GB is 697 GB/s, 81% of the card's peak bandwidth, and already 2% faster than llama.cpp's 25.3.
At d4096 the naive kernel is hopeless (each of the 32 threads walks all 4096 keys, then all 4096 values once per output dimension), and split-K, with 17 chunks per KV head and so 136 blocks sharing the work, takes decode from **0.22 to 24.98 tok/s**[^tg16], 1% ahead of llama.cpp's 24.7.

> **Aside: a block per head.** An earlier version replaced the naive kernel with one 128-thread block per head ([`asides/attention_par.hip`]({{ "/assets/zero-to-hero/asides/attention_par.hip" | absolute_url }})). It's enough at short context, but at d4096 it gets 12.4 tok/s against 25.6 for split-K (both with the rest of the engine finished): 32 blocks can't pull full bandwidth out of a 96-CU GPU.

After level 3, decode is essentially done: the only later change to it is fusion's 3%.

## Level 4: WMMA GEMM (prefill matmuls)

Prefill is still running the naive matmul at **2.65 tok/s**, over three minutes for a 512-token prompt.
For $T = 512$, the matmuls are real matrix-matrix products, and the right tool is the matrix cores.
The kernel is a standard LDS-tiled WMMA GEMM: each 256-thread block computes a 128 × 128 output tile, stages 128 × 64 tiles of activations and weights through LDS (converting the fp32 activations to bf16 on the way in), and each wave issues `v_wmma_f32_16x16x16_bf16` on 16 × 16 fragments ([`level4.hip`]({{ "/assets/zero-to-hero/level4.hip" | absolute_url }})).
The LDS tiles are XOR-swizzled (`slot = r * 8 + (c ^ (r % 8))`) so that neither the coalesced stores into LDS nor the per-lane fragment reads hit bank conflicts.

Result: **2.65 → 572 tok/s**, a factor of 216, the biggest single step in the ladder.
That's still only 31% of llama.cpp, and the GEMM isn't the reason: two levels from now the same GEMM, unchanged, supports 1811 tok/s.
What's left is, again, the naive attention, this time the prefill version: one thread per (token, head), each walking up to 512 keys serially.

> **Aside: tiling without matrix cores.** Before WMMA I tried the classic SIMT version: 64 × 64 LDS tiles, each thread accumulating a 4 × 4 block in fp32 registers ([`asides/gemm_tiled.hip`]({{ "/assets/zero-to-hero/asides/gemm_tiled.hip" | absolute_url }})). In an otherwise identical engine it got 406 tok/s against 1610 for WMMA, so it's a stepping stone rather than a rung: the WMMA kernel *is* a tiled GEMM, plus matrix cores.

## Level 5: WMMA flash attention (prefill attention)

The last naive kernel is prefill attention: about 590 of the 895 ms a 512-token prompt takes at level 4, ~15 ms per layer.
The fix is flash attention on the matrix cores ([`level5.hip`]({{ "/assets/zero-to-hero/level5.hip" | absolute_url }})).
A block handles one KV head and 16 tokens, with one wave per query head, so the 4 GQA heads share every K/V tile staged in LDS.
For each 64-key tile, each wave computes $S = QK^\top$ with 32 WMMAs, does the online softmax directly on the accumulator registers, and then $O \mathrel{+}= PV$ with 32 more.
Two layout details make this work:

* The softmax output $P$ comes out of the first WMMA in the *accumulator* layout (lane `l` holds rows `2e + l/16`, column `l % 16`), but the second WMMA needs it in the *A-operand* layout (lane `l` holds row `l % 16`). So $P$ goes through a small per-wave LDS buffer.
* The B operand of $PV$ wants $V^\top$, so V is written into LDS transposed.

Result: **572 → 1664 tok/s** at d0, a factor of 2.9.
At d4096, where every prompt token attends over 4096 cached keys plus its own prefix, the naive kernel holds level 4 to **47 tok/s**, and flash attention takes it to **1392 tok/s**, a factor of 29 (llama.cpp: 1436).

> **Aside: SIMT flash attention.** A first version did the same tiling with plain fp32 FMAs, 4 lanes per query row ([`asides/flash_attn_simt.hip`]({{ "/assets/zero-to-hero/asides/flash_attn_simt.hip" | absolute_url }})). In an earlier version of the ladder it reached ~1005 tok/s at d4096, against 1483 for WMMA.

## Level 6: fusion

With every big kernel fixed, the small stuff is finally visible.
The engine still launches 17 kernels per layer in decode, and most of the small ones write a buffer that the next kernel immediately reads back.
Four fusions take it to 9 per layer for decode ([`level6.hip`]({{ "/assets/zero-to-hero/level6.hip" | absolute_url }})):

* **Merged QKV and gate/up.** GGUF stores rows contiguously, so uploading `Wq`, `Wk`, `Wv` back to back *is* a single `[6144 × 5120]` matrix. One matmul instead of three.
* **Epilogues.** The output projection and the down projection add their result straight into the residual stream (`y += r` instead of `y = r` plus an add kernel), and in decode the gate/up GEMV computes `silu(gate) * up` in its last step, so the 16384-wide intermediate is written once.
* **RoPE + KV-cache store.** One kernel reads the merged QKV output, rotates q and k, and writes k and v straight into the cache.
* **Argmax on the GPU**, so 4 bytes come back to the host per token instead of 512 KB of logits.

Result: **1664 → 1811 tok/s** of prefill (+9%) and **25.77 → 26.49 tok/s** of decode (+3%).
A 512-token prompt now takes 283 ms for 13.8 TFLOP of matmuls, so the GEMMs run at no less than 49 TFLOP/s.
Placed any earlier in the ladder this step measures as nothing (I tried: right after level 2 it moved decode from 12.75 to 12.54 tok/s), because the naive attention kernels dwarf everything it saves.

> **Aside: HIP graphs.** The textbook next step is to record the decode step as a HIP graph and replay it with one launch, to save the per-kernel launch cost ([`asides/hip_graph.cpp`]({{ "/assets/zero-to-hero/asides/hip_graph.cpp" | absolute_url }})). On the finished engine it makes no difference at all: 26.47 tok/s with it, 26.47 without. The decode kernels run long enough that the CPU enqueues launches faster than the GPU drains them, so launch overhead never reaches the critical path. It would matter for a smaller model, where each kernel is shorter.

# Where it ends up

| BF16 | pp512 d0 | tg128 d0 | pp512 d4096 | tg128 d4096 |
|---|---:|---:|---:|---:|
| llama.cpp | 1859 | 25.3 | 1436 | 24.7 |
| this engine (level 6) | 1811 | 26.49 | 1474 | 25.61 |
| ratio | 0.97× | 1.05× | 1.03× | 1.04× |

At short context the engine is 3% behind llama.cpp on prefill and 5% ahead on decode; at 4096 tokens of context it's ahead on both.
Decode runs at 82% of the card's peak bandwidth at d0, and loses only 3% going to d4096.
Prefill is the one place left where llama.cpp wins, by 3% at short context; the matmuls are now most of prefill time, so that gap is most likely in the GEMM, though I haven't profiled it.

# Bonus: quantization (Q8_0)

Decode reads every weight once per token, so the obvious lever left is to make the weights smaller.
llama.cpp's Q8_0 format stores blocks of 32 weights as one fp16 scale plus 32 int8 values, 8.5 bits per weight, so the model shrinks from 27.0 GB to 14.4 GB.
Every level of the engine reads Q8_0 too: the GEMV dequantizes blocks on the fly, and the WMMA GEMM dequantizes to bf16 while staging into LDS.

| Q8_0 | pp512 d0 | tg128 d0 | pp512 d4096 | tg128 d4096 |
|---|---:|---:|---:|---:|
| llama.cpp | 1960 | 42.6 | 1417 | 41.0 |
| this engine (level 6) | 1871 | 44.1 | 1557 | 41.8 |
| ratio | 0.95× | 1.04× | 1.10× | 1.02× |
| *engine speedup over BF16* | *1.03×* | *1.67×* | *1.06×* | *1.63×* |

The ladder has the same shape on Q8_0 (decode: 3.6 → 10.3 → 15.8 → 41.8 → 41.7 → 41.7 → 44.1 tok/s; prefill: 3.3–3.4 through level 3, then 591 → 1823 → 1871), so nothing about the optimizations is specific to BF16.

**Decode** is where quantization pays: 1.67× faster, because there are 1.88× fewer bytes to read.
It doesn't get the full 1.88× because the Q8_0 GEMV reaches 73% of peak bandwidth instead of the BF16 GEMV's 82%. The likely culprits (I haven't profiled it) are that the 34-byte blocks are only 2-byte aligned, so the kernel reads them with 2-byte loads instead of 16-byte ones, and that it converts each int8 to float before multiplying.
It's still 4% ahead of llama.cpp, whose decode path multiplies int8 by int8 (see below) and lands at 71%.

**Prefill** barely moves, 3%, as it should: it's compute-bound, and this engine dequantizes Q8_0 to bf16 on the way into LDS, so the matrix cores do exactly the same work as with BF16 weights.
llama.cpp gains a bit more here (5%), presumably because its prefill multiplies int8 by int8 on the int8 matrix instructions instead, and keeps a 5% lead at short context.

**What it costs.** On wikitext-2 (the first 100 windows of 512 tokens), comparing Q8_0 against BF16 with llama.cpp's perplexity tool. These measure the format through llama.cpp's Q8_0 path, which also rounds the activations to 8 bits; the engine's Q8_0 logits differ from llama.cpp's by up to ~0.2 for that reason, so treat them as the cost of Q8_0, not of either engine exactly:

| | |
|---|---|
| perplexity, BF16 | 6.7127 |
| perplexity, Q8_0 | 6.7133 (+0.008%, ±0.025%) |
| mean KL divergence from BF16 | 0.00056 |
| 99.9th-percentile KL divergence | 0.013 |
| same top token as BF16 | 98.2% |
| RMS change in the probability of the correct token | 0.70 percentage points |

The perplexity difference is smaller than its own error bar.
For a 1.67× faster decode and half the memory, Q8_0 is about as close to free as quantization gets.

# What I didn't do

Matching llama.cpp on one benchmark is not the same as being llama.cpp.
The engine is ~1100 lines because it skips nearly everything that makes an inference engine *usable*, and it's worth being explicit about what, since some of these would change the numbers:

* **One sequence at a time.** Everything above is batch size 1. A server decoding many sequences at once turns each decode GEMV into a skinny GEMM that reuses every weight it loads across the batch, which is where most of the real-world throughput comes from. llama.cpp's server does this (parallel slots, continuous batching); this engine doesn't. At batch 1 decode is capped by bandwidth at ~32 tok/s no matter what, so batching is the next big lever, not a further kernel trick.
* **No tokenizer, no sampling.** The engine takes token ids and emits token ids; I borrowed llama.cpp's tokenizer to produce them. Sampling is greedy argmax only: no temperature, top-k/top-p, repetition penalties, grammars, or chat templates.
* **One model, one GPU.** The kernels hard-code head dim 128, four query heads per KV head, wave32, and RDNA3's WMMA instructions. No other architecture, no multi-GPU, no CPU offload. And Ministral 3 is multimodal: I ignored the vision encoder entirely.
* **The simple memory model.** The KV cache is one preallocated buffer per layer with a fixed capacity (paging is a TODO, below). No context shifting when it fills up, no prompt caching across requests, and the whole prompt goes through in one batch rather than in llama.cpp's 512-token micro-batches.
* **Long context, beyond the benchmark.** I measured up to 4096 tokens of context. The YaRN RoPE and the attention-temperature scaling (which only kicks in past 16k positions) follow llama.cpp's code, but I didn't check either against it at those lengths.
* **Other quantization formats, and integer math.** Only Q8_0, and only by dequantizing to floats inside the kernels. llama.cpp supports dozens of formats (the K-quants, the I-quants, ...), and for quantized weights it never goes back to floats: it first quantizes the *activations* to 8-bit blocks too (`quantize_row_q8_1`), then multiplies int8 by int8. On RDNA3, decode does that with `v_dot4` instructions (four byte products summed into an int32, via `__builtin_amdgcn_sudot4` in `vecdotq.cuh`), and prefill with the int8 WMMA instruction (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, in `mma.cuh`).
* **Tuning.** The WMMA GEMM uses one tile shape for every matrix, picked once and never tuned, and I didn't compare it against hipBLASLt (or profile where the last 3% of prefill goes).

# TODOs

What I'd do next, split by regime: speculative decoding makes a *single* sequence decode faster; the other three are what it takes to serve *many* sequences at once, and they only pay off together.

**Speculative decoding (batch 1).**
Decode at batch 1 is bandwidth-bound: every step reads all 27 GB of weights to produce one token, and the arithmetic units mostly wait.
Speculative decoding spends that idle compute: something cheap proposes the next $k$ tokens, and the 14B checks all of them in one pass, which reads the weights once, like a tiny prefill.
With greedy decoding the output is identical to decoding normally; you just get several tokens per pass over the weights.
If each proposed token is accepted with probability $\alpha$, a pass yields $(1 - \alpha^{k+1}) / (1 - \alpha)$ tokens on average.
Two back-of-the-envelope cases, assuming a 5-token check costs about the same as a 1-token step (it should, while the step is bandwidth-bound):

* **Prompt lookup** as the "draft": propose tokens by copying the text that followed the last occurrence of the current n-gram in the context. It's free, and when a coding model is editing code it's repeating most of what it reads, so acceptance is high. At $k = 4$, $\alpha = 0.8$ that's 3.4 tokens per pass, so up to ~3× decode.
* **A small draft model** with the same tokenizer. Its own weight reads eat into the gain: a ~7 GB draft at $k = 4$, $\alpha = 0.7$ gives 2.8 tokens per pass but costs ~2× the reads per pass, so ~1.4×.

Either would take decode past the ~32 tok/s that one-token-per-pass can never exceed.
The engine needs two pieces for it: a GEMV that handles 2–8 tokens at once (5 tokens currently go to the WMMA GEMM, whose tiles are 128 tokens tall; llama.cpp's quantized matrix-vector kernel handles up to 8), and rolling the KV cache back over rejected tokens, which here is just resetting the position.
The gain shrinks as batch size grows: once many sequences share each weight read, the compute that speculation borrows is no longer idle.

**A paged KV cache (batch > 1).**
The cache costs 40 layers × (1024 K + 1024 V) × 2 bytes = 160 KB per token.
After the 27 GB of weights there's ~19 GB left, room for ~120k tokens in total.
Reserving a fixed maximum context for every sequence wastes most of that on space that's never filled; paging instead allocates the cache in small blocks as each sequence grows, and the attention kernels follow a per-sequence block table.
That's what lets ~29 sequences of 4k tokens share the card, and so what batched decode needs: with many sequences per step, each 27 GB pass over the weights serves many tokens instead of one.
For a single sequence it buys nothing, which is why it's here rather than in the ladder.

**Ragged / paged attention (batch > 1).**
Both attention kernels assume one sequence whose keys sit contiguously in one buffer.
In a batch, every sequence has its own length, and with paging its keys are scattered across blocks.
So the kernels need two extra inputs, per-sequence lengths and per-sequence block tables, and every K/V tile load becomes "look up which block holds keys $j_0 \ldots j_0 + 63$ of sequence $b$" instead of pointer arithmetic.
Split-K decode attention extends naturally, since it already treats a sequence as a list of 256-key chunks: make each chunk a page, and the grid becomes (sequence, KV head, page).
Prefill attention has the same problem one level up, when several prompts of different lengths are packed into one batch.

**Continuous batching (batch > 1).**
Given paging and ragged attention, the scheduler decides *which* sequences run in each step.
A static batch (start $B$ requests together, finish when the longest is done) leaves most of the batch idle as short requests finish, and makes new requests wait for the whole batch.
Continuous batching re-forms the batch every step: finished sequences leave and free their pages, waiting ones join as soon as there's room.
That's what keeps the batch full under real traffic, and so what turns the weight reuse of batching into actual throughput.
It also needs a GEMM for the in-between batch sizes: a batch of 8 or 32 decode tokens is too many for the GEMV and wastes most of the WMMA GEMM's 128-token tiles.

[^hipblas]: On ROCm 6.5, llama.cpp's HIP build needs `-DCMAKE_HIP_FLAGS=-DHIPBLAS_V2`, otherwise `hipblasGemmEx` fails to compile against the hipBLAS 2.x compute-type API.
[^tie]: Small differences in summation order (fp32 accumulation in a different order, bf16 vs fp32 intermediates) move logits by a few hundredths, and that's enough to flip a 0.005 tie. On an 833-token prompt, levels 1, 2, and 4–6 match llama.cpp's greedy continuation exactly (levels 0 and 3 prefill at under 3 tokens per second, so I didn't run them on it).
[^tg16]: At ~4.5 s per token, level 2 at d4096 is measured over 16 tokens rather than 128.
[^depth]: llama-bench does prefill the 4096 tokens before timing. The two are equivalent for timing purposes, but it's a difference worth stating.
