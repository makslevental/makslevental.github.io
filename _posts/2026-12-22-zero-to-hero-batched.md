---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: "Zero to hero, part 2: batched decoding"
tags: [gpu, amd, performance, llm]
measure: 920px
---

**TL;DR**: TBD
<!--more-->

In part 1 I built a single-file HIP inference engine for Ministral 3 14B, starting from the most naive kernels I could write, and optimized it rung by rung until it matched llama.cpp on an AMD W7900.
Everything there was batch size 1: one sequence, one token per decode step.
That's the right benchmark for one person chatting with one model, but it leaves most of the GPU idle, and it's not how anything that serves more than one stream of tokens runs.

This post is the same exercise for **batched decoding**: decode $B$ sequences at once, measure against llama.cpp, and add only the optimizations that make a difference.

# Why batching helps

Decode at batch 1 is bandwidth-bound: every step reads all 27 GB of weights to produce a single token, and the arithmetic units mostly wait.
Part 1's engine gets 26.5 tok/s, i.e. ~38 ms per step, at 82% of the card's peak bandwidth.

If $B$ sequences decode together, each step still reads the weights once, but now does $B$ tokens' worth of arithmetic with them.
As long as the step stays bandwidth-bound, it costs about the same, so throughput grows linearly with $B$.
It stops being bandwidth-bound when the arithmetic catches up: a step does $2 \times 13.5\text{B} \times B$ FLOP, which at the ~50 TFLOP/s the matrix cores sustain in part 1 takes as long as reading the weights at around $B \approx 50$–$70$.
On top of that, every sequence reads its own KV cache, which grows with $B$ (at $B = 64$ and ~600 tokens each, that's ~6 GB per step).

Where does batch > 1 come from? Mostly serving several users, but not only: parallel sampling (best-of-$n$), agents running several subtasks at once, and offline bulk jobs all decode many sequences with one user.

# Setup

Same GPU (Radeon PRO W7900, `gfx1100`, ROCm 6.5), same model (Ministral 3 14B Instruct, BF16), same llama.cpp commit (`5c9cd37`) as part 1.

**The benchmark** is llama.cpp's `llama-batched-bench`: for each $B$, prefill $B$ prompts of 512 tokens, then decode 128 tokens for all of them at once, and report aggregate throughput for both phases.
My engine has a mode that does the same thing (`bbench`).
I sweep $B = 1, 2, 4, \ldots, 64$.

**Correctness.** `bgen` decodes several prompts in one batch, alternating a 10-token and an 833-token prompt so that the sequences in a batch have different lengths, and every sequence's greedy continuation is compared with llama.cpp's for that prompt. All levels match at $B$ up to 70, for BF16 and Q8_0[^atomics].

Here is llama.cpp:

| BF16, llama.cpp | B = 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode, tok/s (all sequences) | 25.1 | 47.6 | 75.6 | 123.9 | 199.5 | 351.2 | 621.7 |
| decode, ms per step | 39.9 | 42.1 | 52.9 | 64.6 | 80.2 | 91.1 | 102.9 |
| prefill, tok/s | 1903 | 1880 | 1868 | 1862 | 1853 | 1851 | 1847 |

Prefill barely changes with $B$: 512 tokens of one prompt is already a big matrix-matrix product, so there's nothing for batching to add, and I won't touch prefill in this post.

Throughput grows with $B$, but each step also gets slower: from 40 ms at $B = 1$ to 103 ms at $B = 64$.
By the estimate above, a $B = 64$ step should cost not much more than reading the weights once.

# The ladder

| level | adds | bottleneck it removes | B = 2 | 4 | 8 | 16 | 32 | 64 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | one sequence after another | – | 26.0 | 26.0 | 26.0 | | | |
| 1 | one forward pass for the batch | reading the weights once per *token* | 20.5 | 40.4 | 78.3 | 152.3 | 277.4 | 466.8 |
| 2 | the "WMMA GEMV" | skinny matmuls on 128-row tiles | 36.1 | 71.2 | 139.1 | 265.6 | 429.2 | 640.5 |
| 3 | a multi-token GEMV for $B \le 4$ | 16-row fragments for 2 tokens | 46.3 | 82.0 | 139.4 | 266.0 | 429.4 | 640.9 |
| | **llama.cpp** | | **47.6** | **75.6** | **123.9** | **199.5** | **351.2** | **621.7** |

Decode throughput in tok/s summed over all $B$ sequences, BF16; $B = 1$ is 26.0 tok/s at every level (it's part 1's engine), and level 0 is flat by construction, so I only ran it to $B = 8$.
(Level 4 only changes Q8_0 weights; it's in the Q8_0 section below.)
Every level is a standalone file in [`assets/zero-to-hero-batched`](https://github.com/makslevental/makslevental.github.io/tree/master/assets/zero-to-hero-batched) (`level0.hip` … `level4.hip`), building with `hipcc -O3 --offload-arch=gfx1100 levelN.hip`.

TBD: chart (decode tok/s vs B, one line per level + llama.cpp).

## Level 0: one sequence after another

The starting point is part 1's finished engine with one structural change: every token now carries its own position and sequence id, and each sequence owns a slice of the KV cache.
For a single sequence nothing else changes (token $t$ of a prompt is still at position 0 plus $t$), so all of part 1's kernels work as they are.
Level 0 then decodes $B$ sequences by running part 1's decode step on each of them in turn.
That's correct, and exactly as fast as batch 1: **26.0 tok/s, whatever $B$ is**, because every token still reads all 27 GB of weights.

## Level 1: one forward pass for the whole batch

The obvious fix is to put all $B$ tokens through the model in a single forward pass, so every matmul reads its weights once for the whole batch.
That needs three things that a single sequence never did:

* **Per-token positions and sequence ids** in the kernel that applies RoPE and writes K and V into the cache, so that token $b$ lands in sequence $b$'s slots.
* **Split-K decode attention over a ragged batch.** Part 1's split-K kernel gets one more grid dimension, the token, and each token attends over its own sequence's length. The sequences in a batch don't have to be the same length, and in `bgen` they aren't.
* **Logits and argmax for every row**, not just the last.

The matmuls themselves are unchanged: with more than one token they go to part 1's prefill GEMM, the 128 × 128-tile WMMA kernel.

Result: **slower than level 0 at $B = 2$** (20.5 vs 26.0 tok/s), then faster from $B = 4$, reaching 467 tok/s at $B = 64$, 75% of llama.cpp.
The step time explains both: it's ~98 ms at $B = 2$, ~102 ms at $B = 8$, ~137 ms at $B = 64$, almost independent of $B$.
The prefill GEMM always computes a full 128-row tile, so a batch of 2 pays for 128 rows of matrix-core work, ~3.5 TFLOP per step, and that, not reading the weights, is what takes 98 ms.

## Level 2: the "WMMA GEMV"

What a batched decode step needs is a matmul for a *skinny* activation matrix, 2 to 64 rows: something that streams the weights at GEMV speed, like part 1's batch-1 kernel, while multiplying them by a few rows at once.
Getting there took four tries, and each failed attempt points at the next fix.

**Smaller tiles.** The first version shrinks the GEMM's tile to the batch: 16, 32, or 64 rows by 256 columns ([`asides/gemm_wmma_small_tile.hip`]({{ "/assets/zero-to-hero-batched/asides/gemm_wmma_small_tile.hip" | absolute_url }})). It's *slower* than the 128-row tile: 130, 253 and 402 tok/s at $B = 16$, 32 and 64.
The problem is parallelism: a skinny GEMM's grid is just $N / 256$ blocks, so the QKV projection runs 24 blocks on a 96-CU GPU.

**Split-K.** So split the reduction dimension too: block $z$ covers a slice of $K$ and adds its partial sums into the output with float atomics, with the number of slices picked to give ~4 blocks per CU. That's the same move as split-K decode attention in part 1, and close to what llama.cpp's matmul kernels call "stream-K". It helps (183, 336, 569 tok/s), but profiling a $B = 8$ step shows the matmuls running at 43–55% of peak bandwidth, against 82% for part 1's GEMV.
Each block loads a 32 KB weight tile into LDS, waits at a barrier, multiplies, waits again; very little is in flight at any moment, and the LDS staging buys nothing anyway, because at small batch no two waves share a weight column.

**Straight to registers.** So drop the LDS: each wave owns 16 output columns, and loads its 16 weight rows directly into the WMMA B-operand registers. This is *slower again*: ~101 ms per step at $B = 2$.
In the operand layout, lane $l$ holds 16 consecutive $k$ of row $l \bmod 16$, so one load instruction across the wave touches 16 different rows: exactly the uncoalesced pattern that part 1's level 1 was about.

**Coalesced, with the next tile in flight.** The fix is the same as in part 1: make each load instruction read contiguous memory, here 4 rows × 128 contiguous bytes, and use a small wave-private LDS tile only to re-lay the data out into operand order.
The next tile's loads are issued before the current tile's WMMAs, and the activations are converted to bf16 once per matmul so the A operand is a plain 32-byte load.
With 128-$k$ tiles for the 16-row case (more bytes in flight per wave) and 64-$k$ tiles for 32 and 64 rows (where the deeper tile costs too many registers), that's the kernel in [`level2.hip`]({{ "/assets/zero-to-hero-batched/level2.hip" | absolute_url }}):

```c++
// one wave = 16 output columns; split-K over grid z
load(kbeg);                                   // first 16-row x KT tile, coalesced
for (int k0 = kbeg; k0 < kend; k0 += KT) {
  __syncthreads();
  for (int i = 0; i < LOADS; i++) Ws[wave][slot(RPL * i + lr, lc)] = w[i].bf16();
  __syncthreads();
  if (k0 + KT < kend) load(k0 + KT);          // next tile in flight during the WMMAs
  for (int kk = 0; kk < KT / 16; kk++) {
    short16 b = /* row (lane % 16) of the tile, 16 k */;
    for (int f = 0; f < MF; f++)              // MF 16-row fragments of the batch
      acc[f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a(f, k0 + 16 * kk), b, acc[f]);
  }
}
```

Result: the step time drops to ~55–60 ms from $B = 2$ to $B = 16$ and ~100 ms at $B = 64$, so throughput is **139, 266, 429 and 641 tok/s at $B = 8$, 16, 32 and 64**: 12%, 33%, 22% and 3% faster than llama.cpp.
At small $B$ the WMMA wastes most of its 16 rows (a batch of 2 uses 2 of them), but the matrix cores are so fast that the wasted work, ~9 ms per step at $B = 2$, hides under the weight reads.

## Level 3: a multi-token GEMV for $B \le 4$

Below $B = 8$ level 2 is still behind llama.cpp (36.1 vs 47.6 tok/s at $B = 2$): 55 ms per step for what should cost about as much as $B = 1$, ~39 ms.
For 2–4 tokens the natural kernel is part 1's GEMV itself, one wave per weight row with coalesced 16-byte loads, extended to dot each loaded chunk with up to 4 tokens' activations.

My first version of that read the activations as fp32 ([`asides/gemv_nb_fp32.hip`]({{ "/assets/zero-to-hero-batched/asides/gemv_nb_fp32.hip" | absolute_url }})), and stopped scaling almost immediately: 42.8, 49.2 and 71.0 tok/s at $B = 2$, 4 and 8.
For every 2 bytes of weights, each token's activations cost 4 bytes out of the cache, so at $B = 4$ the kernel reads 8× more activation bytes than weight bytes, and the cache, not DRAM, becomes the limit.
With the activations in bf16 (they're already converted for level 2), a token costs as many bytes as the weights, which at $B = 2$ is the same ratio as part 1's GEMV at $B = 1$.

Result: **46.3 tok/s at $B = 2$** (43 ms per step, 0.97× llama.cpp) and **82.0 at $B = 4$** (1.09×).

# Where it ends up

TBD: final BF16 table (from the full run) + summary.

# Q8_0

TBD: Q8_0 tables; level 4 (the prefetch that didn't prefetch; repack aside).

# What's next

Part 1 ended with a list of what serving many sequences needs: a paged KV cache, ragged/paged attention, continuous batching, and a GEMM for the in-between batch sizes.
This post did two of those: split-K decode attention now handles a batch of different lengths (the ragged half of ragged/paged attention), and levels 2 and 3 are the in-between GEMM.
It deliberately didn't do the other two, because `llama-batched-bench` can't see them:

* **Continuous batching** decides which sequences run in each step, so that the batch stays full when requests have different lengths and arrive at different times. In this benchmark all $B$ sequences start together, decode exactly 128 tokens, and finish together, so there's nothing to schedule.
* **A paged KV cache** lets the cache grow in small blocks per sequence instead of reserving each sequence's maximum up front, which is what decides how many sequences fit at once. Here every sequence has the same 640 tokens, so 64 fixed slots take ~6.7 GB and fit easily.

Two more serving optimizations are in the same boat:

* **Chunked prefill**: split a newly arrived long prompt into chunks that run in the same steps as everyone else's decode tokens, so that a 4k-token prompt doesn't stall every running sequence for the 2–3 seconds its prefill takes.
* **Prefix caching**: keep the KV cache of prefixes that many requests share (a system prompt, a conversation's history) instead of prefilling them again for every request. On top of a paged cache that's mostly bookkeeping: several sequences' block tables point at the same blocks.

And once the cache, not the batch kernels, decides how many sequences run, an **8-bit KV cache** roughly doubles that number, and at long context it also halves what attention reads, which at $B = 32$ × 4k tokens is ~21 GB per step, comparable to the weights.

All of these matter as soon as the traffic looks like real traffic, so they're part 3: a serving workload (hundreds of requests with random prompt and output lengths, arriving over time, some sharing prefixes), measured as throughput, time to first token, and time between tokens, against `llama-server`. Part 3 also picks up the one batch-1 trick left over from part 1, speculative decoding.

[^atomics]: The split-K matmuls (level 2) add partial sums with float atomics, so the order of the additions, and therefore the last bits of the result, can differ from run to run. On the 10-token prompt, which has a 0.005 near-tie at token 19 (see part 1), that occasionally flips the tie; the 833-token prompt matches llama.cpp exactly every time.
