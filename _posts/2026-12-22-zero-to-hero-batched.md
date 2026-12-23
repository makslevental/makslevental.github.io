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

TBD: llama.cpp table (S_TG and step time vs B, S_PP).

Throughput grows with $B$, but each step also gets slower: from 40 ms at $B = 1$ to 103 ms at $B = 64$.
By the estimate above, a $B = 64$ step should cost not much more than reading the weights once.

# The ladder

TBD: ladder table + chart.

## Level 0: one sequence after another

The starting point is part 1's finished engine with one structural change: every token now carries its own position and sequence id, and each sequence owns a slice of the KV cache.
For a single sequence nothing else changes (position $t$ is still position 0 plus $t$), so all of part 1's kernels work as they are.
Level 0 then decodes $B$ sequences by running part 1's decode step on each of them in turn.
That's correct, and exactly as fast as batch 1: TBD tok/s, whatever $B$ is.

## Level 1: one forward pass for the whole batch

TBD

## Level 2: the "WMMA GEMV"

TBD

## Level 3: a multi-token GEMV for $B \le 4$

TBD

# Where it ends up

TBD

# Q8_0

TBD

# What's next

TBD

[^atomics]: The split-K matmuls (level 2) add partial sums with float atomics, so the order of the additions, and therefore the last bits of the result, can differ from run to run. On the 10-token prompt, which has a 0.005 near-tie at token 19 (see part 1), that occasionally flips the tie; the 833-token prompt matches llama.cpp exactly every time.
