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

**TL;DR**: Four additions to part 1's single-sequence engine make it decode many sequences at once: one forward pass for the whole batch, a "WMMA GEMV" for the skinny matmuls a batch produces (split-K, coalesced weight streaming, the next tile always in flight), a multi-token GEMV for batches of 2–4, and, for Q8_0 weights, a prefetch that actually prefetches. In BF16 the engine beats llama.cpp at every batch size from 4 to 64, by up to 31%, and decodes 64 sequences at 653 tok/s; in Q8_0 it's ahead up to $B = 16$ and 4–9% behind at 32 and 64. Most of the work was one kernel, and most of the lessons were part 1's again: coalesce your loads, and keep enough bytes in flight.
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
My engine has a mode that does the same thing (`bbench`), except that it prefills the $B$ prompts one after another rather than packing them into one batch, which doesn't matter for prefill throughput (see below).
I sweep $B = 1, 2, 4, \ldots, 64$.

**Correctness.** `bgen` decodes several prompts in one batch, alternating a 10-token and an 833-token prompt so that the sequences in a batch have different lengths, and every sequence's greedy continuation is compared with llama.cpp's for that prompt. Every level matches at $B = 4$, and the final levels at every batch size up to 70, for BF16 and Q8_0[^atomics].

Here is llama.cpp:

| BF16, llama.cpp | B = 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| decode, tok/s (all sequences) | 25.1 | 47.6 | 75.7 | 123.9 | 199.7 | 351.7 | 623.5 |
| decode, ms per step | 39.9 | 42.0 | 52.9 | 64.6 | 80.1 | 91.0 | 102.6 |
| prefill, tok/s | 1894 | 1882 | 1870 | 1870 | 1865 | 1854 | 1851 |

Prefill barely changes with $B$: 512 tokens of one prompt is already a big matrix-matrix product, so there's nothing for batching to add, and I won't touch prefill in this post.

Throughput grows with $B$, but each step also gets slower: from 40 ms at $B = 1$ to 103 ms at $B = 64$.
By the estimate above, a $B = 64$ step should cost around 50 ms: ~38 ms of weight reads, the matrix-core work overlapping them, and ~8 ms for the KV cache.

# The ladder

| level | adds | bottleneck it removes | B = 2 | 4 | 8 | 16 | 32 | 64 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 0 | one sequence after another | – | 26.0 | 26.0 | 26.0 | | | |
| 1 | one forward pass for the batch | reading the weights once per *token* | 20.6 | 40.7 | 79.1 | 157.0 | 289.6 | 478.5 |
| 2 | the "WMMA GEMV" | skinny matmuls on 128-row tiles | 35.3 | 69.6 | 136.3 | 261.4 | 417.6 | 650.6 |
| 3 | a multi-token GEMV for $B \le 4$ | 16-row fragments for 2 tokens | 46.3 | 82.2 | 136.1 | 260.7 | 417.0 | 653.4 |
| | **llama.cpp** | | **47.6** | **75.7** | **123.9** | **199.7** | **351.7** | **623.5** |

Decode throughput in tok/s summed over all $B$ sequences, BF16; $B = 1$ is 26.0 tok/s at every level (it's part 1's engine), and level 0 is flat by construction, so I only ran it to $B = 8$.
(Level 4 only changes Q8_0 weights; it's in the Q8_0 section below.)
Every level is a standalone file in [`assets/zero-to-hero-batched`](https://github.com/makslevental/makslevental.github.io/tree/master/assets/zero-to-hero-batched) (`level0.hip` … `level4.hip`), building with `hipcc -O3 --offload-arch=gfx1100 levelN.hip`.

{% include zero-to-hero-batched/decode.svg %}

The right panel is the one to read: a flat line means the step costs the same no matter how many sequences share it, i.e. it's still paying mostly for reading the weights, and every level lowers that line.
Levels 2 and 3 coincide from $B = 8$ up, because level 3 only changes batches of 2–4.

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

Result: **slower than level 0 at $B = 2$** (20.6 vs 26.0 tok/s), then faster from $B = 4$, reaching 478 tok/s at $B = 64$, 77% of llama.cpp.
The step time explains both: it's ~97 ms at $B = 2$, ~101 ms at $B = 8$, ~134 ms at $B = 64$, almost independent of $B$.
The prefill GEMM always computes a full 128-row tile, so a batch of 2 pays for 128 rows of matrix-core work, ~3.5 TFLOP per step, which at part 1's ~50 TFLOP/s is ~70 ms on its own: the step is paying for arithmetic on padding, not for reading the weights.

## Level 2: the "WMMA GEMV"

What a batched decode step needs is a matmul for a *skinny* activation matrix, 2 to 64 rows: something that streams the weights at GEMV speed, like part 1's batch-1 kernel, while multiplying them by a few rows at once.
Getting there took four tries, and each failed attempt points at the next fix.

**Smaller tiles.** The first version shrinks the GEMM's tile to the batch: 16, 32, or 64 rows by 256 columns ([`asides/gemm_wmma_small_tile.hip`]({{ "/assets/zero-to-hero-batched/asides/gemm_wmma_small_tile.hip" | absolute_url }})). It's *slower* than the 128-row tile: 130, 253 and 402 tok/s at $B = 16$, 32 and 64.
The problem is parallelism: a skinny GEMM's grid is just $N / 256$ blocks, so the QKV projection runs 24 blocks on a 96-CU GPU.

**Split-K.** So split the reduction dimension too: block $z$ covers a slice of $K$ and adds its partial sums into the output with float atomics, with the number of slices picked to give ~4 blocks per CU. That's the same move as split-K decode attention in part 1, and close to what llama.cpp's matmul kernels call "stream-K". It helps (183, 336, 569 tok/s), but profiling a $B = 8$ step shows the matmuls running at 43–55% of peak bandwidth, against 82% for part 1's GEMV.
Each block loads a 32 KB weight tile into LDS, waits at a barrier, multiplies, waits again; very little is in flight at any moment, and the LDS staging buys nothing anyway, because at small batch no two waves share a weight column.

**Straight to registers.** So drop the LDS: each wave owns 16 output columns, and loads its 16 weight rows directly into the WMMA B-operand registers. This is *slower again*: ~101 ms per step at $B = 2$.
In the operand layout, lane $l$ holds 16 consecutive $k$ of row $l \bmod 16$, so one load instruction across the wave touches 16 different rows: exactly the uncoalesced pattern that part 1's level 1 was about.

**Coalesced, with the next tile in flight.** The fix is the same as in part 1: make each load instruction read contiguous memory (4 rows × 128 contiguous bytes, or 2 × 256 with the deeper tile below), and use a small wave-private LDS tile only to re-lay the data out into operand order.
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

Result: the step time drops to 57–61 ms from $B = 2$ to $B = 16$ and 98 ms at $B = 64$, so throughput is **136, 261, 418 and 651 tok/s at $B = 8$, 16, 32 and 64**: 10%, 31%, 19% and 4% faster than llama.cpp[^runs].
At small $B$ the WMMA wastes most of its 16 rows (a batch of 2 uses 2 of them), but the matrix cores are so fast that the wasted work, ~9 ms per step at $B = 2$, hides under the weight reads.

## Level 3: a multi-token GEMV for $B \le 4$

Below $B = 8$ level 2 is still behind llama.cpp (35.3 vs 47.6 tok/s at $B = 2$): 57 ms per step for what should cost about as much as $B = 1$, ~39 ms.
For 2–4 tokens the natural kernel is part 1's GEMV itself, one wave per weight row with coalesced 16-byte loads, extended to dot each loaded chunk with up to 4 tokens' activations.

My first version of that read the activations as fp32 ([`asides/gemv_nb_fp32.hip`]({{ "/assets/zero-to-hero-batched/asides/gemv_nb_fp32.hip" | absolute_url }})), and stopped scaling almost immediately: 42.8, 49.2 and 71.0 tok/s at $B = 2$, 4 and 8.
For every 2 bytes of weights, each token's activations cost 4 bytes out of the cache, so at $B = 4$ the kernel reads 8× more activation bytes than weight bytes, and the cache, not DRAM, becomes the limit.
With the activations in bf16 (they're already converted for level 2), a token costs as many bytes as the weights, which at $B = 2$ is the same ratio as part 1's GEMV at $B = 1$.

Result: **46.3 tok/s at $B = 2$** (43 ms per step, 0.97× llama.cpp) and **82.2 at $B = 4$** (49 ms, 1.09×).

# Where it ends up

| BF16, decode tok/s | B = 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | 25.1 | 47.6 | 75.7 | 123.9 | 199.7 | 351.7 | 623.5 |
| this engine (level 3) | 26.0 | 46.3 | 82.2 | 136.1 | 260.7 | 417.0 | 653.4 |
| ratio | 1.04× | 0.97× | 1.09× | 1.10× | 1.31× | 1.19× | 1.05× |

From $B = 4$ to $B = 64$ the engine is ahead, most at $B = 16$, where its step (61 ms) is still close to the single-sequence cost and llama.cpp's (80 ms) has already doubled.
At $B = 64$ the two are close again, and both are far from the ~50 ms estimate at the top: 98 ms per step here, 103 ms for llama.cpp. Where the other ~50 ms goes, whether the matmuls stop overlapping their arithmetic with the weight reads, or the KV-cache reads and attention cost more than estimated, is the next thing to profile.
Prefill, which this post doesn't touch, stays about 5% behind llama.cpp (~1760 against ~1850–1890 tok/s).

# Q8_0, and level 4

Run the same ladder on the Q8_0 weights from part 1 (8.5 bits per weight, 14.4 GB) and it falls apart above $B = 4$:

| Q8_0, decode tok/s | B = 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp | 42.1 | 78.3 | 148.9 | 232.5 | 454.7 | 743.1 | 986.7 |
| level 3 | 42.7 | 82.1 | 148.6 | 119.2 | 234.0 | 410.6 | 658.1 |
| **level 4** | **42.8** | **82.2** | **149.0** | **251.9** | **475.9** | **716.0** | **893.4** |
| level 4 / llama.cpp | 1.02× | 1.05× | 1.00× | 1.08× | 1.05× | 0.96× | 0.91× |

At $B = 8$, level 3's Q8_0 step takes 67 ms, *longer* than its BF16 step (59 ms), even though there are half as many bytes to read.
A profile says the same thing per kernel (taken on the repacked layout from the aside below, which has the same problem): the WMMA GEMV's plain-store call averages 464 µs on Q8_0 against 435 µs on BF16, the accumulating one 294 against 216.
Doubling the number of waves, in case half the bytes per tile simply meant half the bytes in flight, changed nothing either.

The actual problem is in the prefetch.
For BF16 the "load the next tile" step is just 16-byte loads into registers, and nothing touches those registers until after the current tile's WMMAs, so the loads overlap the math.
For Q8_0 the same helper also dequantizes, int8 × scale → bf16, as it loads, and the dequantization needs the data immediately: the "prefetch" waits for memory right where it's issued, and nothing overlaps.
The fix ([`level4.hip`]({{ "/assets/zero-to-hero-batched/level4.hip" | absolute_url }})) is to keep the prefetched Q8_0 chunk raw (four 2-byte quant loads and the block's scale) and dequantize it only when it's written to the LDS tile, after the WMMAs:

```c++
template <> struct Raw8<GGML_Q8_0> {
  ushort4 q;    // 8 quants, as loaded
  _Float16 d;   // their block's scale
  __device__ void load(const void *W, size_t row, int K, int k);  // loads only
  __device__ short8 bf16() const;  // dequantize, at LDS-store time
};
```

That needs one more adjustment: with 128-$k$ tiles a lane now holds 8 of these raw chunks, which is too many registers, so Q8_0 uses 64-$k$ tiles for the 16-row case too (with 128-$k$ tiles the raw prefetch only reaches 123 and 239 tok/s at $B = 8$ and 16).
Result: **119 → 252 tok/s at $B = 8$, 234 → 476 at $B = 16$, 658 → 893 at $B = 64$**, ahead of llama.cpp up to $B = 16$ and 4–9% behind at 32 and 64.
At $B \le 4$ nothing changes, because those batches never reach this kernel.

> **Aside: aligning the quants.** Part 1 guessed that Q8_0's 34-byte blocks, which leave the int8 quants 2-byte aligned, were why Q8_0 decode only reached 73% of peak bandwidth at $B = 1$. So before finding the prefetch problem I tried repacking every Q8_0 row at load time into $K$ int8 quants (16-byte aligned) followed by its $K/32$ scales, the same size ([`asides/q8_repack.hip`]({{ "/assets/zero-to-hero-batched/asides/q8_repack.hip" | absolute_url }})). At $B = 1$ it gained 3% (42.7 → 43.9 tok/s): alignment is a small part of that gap. At $B = 4$ it lost 7%, presumably because the scales now sit on separate cache lines. Combined with the raw prefetch it reached 245 and 469 tok/s at $B = 8$ and 16, less than the raw prefetch on the original layout, so it's gone.

The remaining gap at $B \ge 32$ is where llama.cpp's design differs most: as part 1 found in its source, it never goes back to floats for quantized weights, but quantizes the activations to int8 too and multiplies int8 by int8 on the int8 WMMA instruction. My kernel dequantizes every weight to bf16 first. Whether that per-weight work, or the int8 instruction itself, is what wins at large batch I haven't measured.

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

[^runs]: The numbers in this post come from one final run of the whole sweep ([`results.log`]({{ "/assets/zero-to-hero-batched/results.log" | absolute_url }})); the intermediate numbers in the level 2 story come from the experiments as I ran them, and the same configuration varies by a few percent between runs.
[^atomics]: The split-K matmuls (level 2) add partial sums with float atomics, so the order of the additions, and therefore the last bits of the result, can differ from run to run. On the 10-token prompt, which has a 0.005 near-tie at token 19 (see part 1), that occasionally flips the tie; the 833-token prompt matches llama.cpp exactly every time.
