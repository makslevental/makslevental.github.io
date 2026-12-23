---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: "Zero to hero, part 3: stretch goals"
tags: [gpu, amd, performance, llm]
measure: 920px
---

**TL;DR**: Behind a small HTTP server and a request scheduler, part 2's engine serves a chat-like stream of requests with 1.2–2.6× the throughput of llama-server on the same GPU, a first token 2–50× sooner, and a 99th-percentile gap between tokens about 3× smaller (each against llama-server's better configuration at that load). Each serving feature fixes a different number: continuous batching the wait for the first token, a paged KV cache the queueing for KV slots, chunked prefill the stalls between tokens, prefix caching both throughput and the first token, and an 8-bit KV cache the tail of the first-token wait under load, for a perplexity cost of 0.04%. For a single long answer that mostly repeats its input, speculative decoding by prompt lookup decodes 5.4× faster, 1.85× faster than llama-server's own n-gram speculation.
<!--more-->

Parts 1 and 2 measured kernels: how fast one decode step is, for one sequence and then for a batch.
That's not what anyone using a model experiences.
They send a request at some moment, wait for the first token, and then watch tokens arrive, while other people's requests come and go on the same GPU.
This post puts part 2's engine behind an HTTP server, replays a stream of requests at it, and adds what it takes to serve that traffic well: continuous batching, a paged KV cache, chunked prefill, prefix caching, and an 8-bit KV cache.
And, for the case where it's just one person waiting on one long answer, the last single-sequence trick: speculative decoding.

# Setup

Same GPU (Radeon PRO W7900, `gfx1100`, ROCm 6.5), same model (Ministral 3 14B Instruct, BF16) and same llama.cpp commit (`5c9cd37`) as parts 1 and 2.

**Both sides are HTTP servers, driven by the same client.**
The baseline is `llama-server`.
My engine gets a small server mode that speaks the subset of `llama-server`'s `/completion` API the client uses: a prompt as token ids, `n_predict`, and `stream`, answered as server-sent events, one per token.
Network threads parse requests and queue them; a single engine thread owns the GPU, runs the scheduler, and writes each token to its connection as soon as it exists.
Generation is greedy and ignores end-of-sequence tokens on both sides, so every request generates exactly the tokens it asked for.

**The workload** ([`serve_client.py`]({{ "/assets/zero-to-hero-serving/serve_client.py" | absolute_url }})) is a synthetic chat-like trace:

* each prompt is one of 4 shared 512-token "system prompts" followed by 64–1536 tokens of its own;
* each request generates 64–1024 tokens;
* requests arrive as a Poisson process at a fixed rate, or all at once (a "burst").

The token ids are pseudo-random: the content doesn't matter for timing, only the lengths and which prefixes are shared.

**The metrics** are output throughput (generated tokens per second, over all requests), time to first token (TTFT: from sending the request to receiving its first token), and time between tokens (TBT: the gap between consecutive tokens of one request), at the median and the 99th percentile.
TTFT is what makes a server feel responsive; TBT is what makes streaming text look smooth; throughput is what you pay for.

**Correctness.** Every level is checked through the server: concurrent requests that mix the 10-token and the 833-token prompts from part 1, streaming and not, compared token for token with llama.cpp's greedy output.
The 833-token prompt matches at every level; the 10-token one has the 0.005 near-tie at token 19 from part 1, which goes either way[^tie].

## What llama-server already does

`llama-server` is a strong baseline, because it already has every feature this post adds. From its source:

* **Continuous batching** over `-np` slots, on by default.
* **Chunked prefill**, implicitly: each scheduling pass first adds every generating slot's next token to the batch, then fills the rest of a 2048-token batch (`-b`) with waiting prompt tokens.
* **Prefix reuse**, three ways: a new request goes to the slot whose cached prompt is most similar; prompt states are saved to and restored from a host-RAM cache (`--cache-ram`); and a request can copy the shared start of its prompt from a busy "donor" slot (`copy_prefix_to`, via `seq_cp`).
* **An 8-bit KV cache**: `-ctk q8_0 -ctv q8_0`.
* **Speculative decoding**, with a draft model or with n-gram lookups (`--spec-type`).

**Tuning it.** Its configuration matters a lot. On a short test trace (40 requests at 1 request/s):

| llama-server | output tok/s | TTFT p50 / p99 | TBT p50 / p99 |
|---|---:|---:|---:|
| 64 slots, one shared (unified) KV cache, `-kvu` | 80.9 | 13.8 / 54.5 s | 193 / 4617 ms |
| 32 slots, 3072 tokens each | 70.1 | 1.9 / 28.0 s | 204 / 1238 ms |
| 16 slots, 3072 tokens each | 95.6 | 21.3 / 74.5 s | 88 / 964 ms |

With the unified cache, each slot decoded at about 1 token/s; with separate per-slot caches, the step time is ~204 ms with 32 slots and ~88 ms with 16, almost regardless of how long the sequences actually are.
None of the other knobs I tried changed anything: the prompt micro-batch size (`-ub` 512, 1024, 2048), `top_k: 1` per request (in case CPU sampling over the 131k vocabulary was the bottleneck), or sampling on the GPU (`-bs`).
Neither of the separate-cache configurations is better on every metric, so the results below show both[^llamaslow].

# The ladder

Four loads from the same trace: 100 requests arriving at 0.25, 0.5 and 1 per second (from comfortable to well past what any server here can keep up with), and a burst of 200 at once, where the number of requests that fit in the KV cache at the same time is what matters.
The table shows the two that separate the levels most (the full results are at the end, and the raw run is in [`results.log`]({{ "/assets/zero-to-hero-serving/results.log" | absolute_url }})):

| level | adds | 1 req/s: output tok/s | TTFT p50 / p99 | TBT p99 | burst: output tok/s | TTFT p50 |
|---:|---|---:|---:|---:|---:|---:|
| 0 | static batching | 153.6 | 88.1 / 200.3 s | 74 ms | 179.3 | 282 s |
| 1 | continuous batching | 224.7 | 30.1 / 80.6 s | 1037 ms | 250.7 | 174 s |
| 2 | paged KV cache | 245.0 | 3.42 / 60.0 s | 1458 ms | 282.0 | 141 s |
| 3 | chunked prefill | 249.9 | 5.16 / 54.2 s | 333 ms | 286.4 | 139 s |
| 4 | prefix caching | 300.5 | 1.30 / 17.4 s | 335 ms | 351.0 | 110 s |
| 5 | 8-bit KV cache | 299.7 | 0.95 / 3.52 s | 333 ms | 361.0 | 78 s |
| | llama-server, 32 slots | 121.8 | 48.7 / 123.9 s | 1156 ms | 139.9 | 219 s |
| | llama-server, 16 slots | 116.0 | 103.3 / 231.6 s | 963 ms | 128.3 | 347 s |

{% include zero-to-hero-serving/serving.svg %}

Every level is a standalone file in [`assets/zero-to-hero-serving`](https://github.com/makslevental/makslevental.github.io/tree/master/assets/zero-to-hero-serving) (`level0.hip` … `level6.hip`), building with `hipcc -O3 --offload-arch=gfx1100 -pthread levelN.hip`.

## Level 0: static batching

The simplest scheduler that uses part 2's batched decode: take everything that's waiting (up to 32 requests, one per fixed 3072-token KV slot, the same layout as the llama-server baseline), prefill each, and decode the batch until every request in it is done.
Nothing new starts until then.

Its time between tokens is perfectly smooth, because nobody's prompt ever interrupts a running batch.
Its time to first token is terrible, because a request that arrives just after a batch starts waits for the whole batch to finish, up to 1024 tokens for the longest request in it.

Even at the lightest load, 0.25 requests/s, the median request waits **36.7 s** for its first token; but its 99th-percentile time between tokens, **68 ms**, is the best of every system in this post.

## Level 1: continuous batching

Every iteration of the scheduler admits waiting requests into free slots and prefills them, decodes one token for every active request, and frees the slots of the ones that finished.
A waiting request now starts as soon as any slot frees up.

At 0.25 requests/s the median time to first token drops from 36.7 s to **0.83 s**, and at 1 request/s throughput rises from 154 to **225 tok/s**, because slots no longer sit idle waiting for the slowest request in a batch.
The cost shows up in the 99th-percentile time between tokens, now **0.75–1.04 s**: every newly admitted prompt is prefilled in one piece before the next decode step, so every running request stalls for it, up to a second for a 2048-token prompt.

## Level 2: a paged KV cache

With fixed slots, a request occupies a full 3072-token slot whatever it actually needs, so 32 slots fill up long before the cache memory does.
Level 2 cuts the same 98,304 tokens of KV memory into 16-token blocks.
Each sequence gets a block table that maps its positions to blocks, and every kernel that touches the cache (the RoPE + KV-store kernel, split-K decode attention, prefill flash attention) goes through one address function:

```c++
__device__ size_t slot(int seq, int pos) const {
  if (btab) return (size_t)btab[seq * max_blocks + pos / KV_BLOCK] * KV_BLOCK + pos % KV_BLOCK;  // paged
  return (size_t)seq * ctx + pos;                                                                 // fixed slots
}
```

A request is admitted, first come first served, when there's a free sequence slot (up to 64 now) and enough free blocks for its prompt plus `n_predict`.
Reserving the whole request up front means nothing can run out of cache halfway through, so there's no need for preemption; it works because `n_predict` caps every request's length.
An average request in this trace needs ~1,850 tokens instead of 3,072, so the same memory holds ~1.65× as many sequences.

At light load nothing changes (32 slots are plenty). From 0.5 requests/s on, requests stop queueing for a slot: at 0.5 the 99th-percentile time to first token drops from 18.5 to **3.0 s**, at 1 request/s the median from 30.1 to **3.4 s** and throughput rises from 225 to **245 tok/s**, and the burst goes from 251 to **282 tok/s**.
The price is more of level 1's stalls, since more requests get admitted: the 99th-percentile time between tokens at 1 request/s goes up from 1.04 to 1.46 s.

## Level 3: chunked prefill

Level 1's stall comes from prefilling a whole prompt in one step.
Level 3 splits prompts into chunks that ride along with the decode tokens: each step holds one decode token for every generating request, then prompt chunks from the requests still prefilling (oldest first) until the step holds 512 tokens[^budget].
All of a step's rows go through the matmuls together, so the weights are still read once per step; attention is split by row, split-K for the decode rows and flash attention for each chunk, which handles a chunk that starts partway through a prompt by attending to the cached part before it.
Only the rows that produce a token get logits: every decode row, and the last row of a chunk that finishes a prompt.

To make that possible, the forward pass now takes a small description of the batch (which rows decode, which are prompt chunks of which sequence, which need logits) instead of a "prefill or decode" flag; the earlier levels just build the two simple cases.

The 99th-percentile time between tokens drops to **310–333 ms** at every load, from 0.75–1.46 s: no step carries more than 512 prompt tokens, so the worst stall is a ~0.3 s chunk instead of a ~1 s prompt.
It costs a little time to first token, because a prompt now takes several steps to get in (median 0.83 → 0.96 s at 0.25 requests/s).

## Level 4: prefix caching

In this trace every prompt starts with one of four shared 512-token system prompts, which every level so far prefills again for every request.
Level 4 lets requests share their KV blocks:

* Every full 16-token prompt block gets a chained hash of the previous block's hash and its own 16 tokens, so two requests with the same hash at block $i$ have identical prompts up to the end of that block.
* At admission, the scheduler walks a request's blocks through a hash → block map, reuses every leading block that's already there (bumping its reference count), and starts the request's prefill right after them. It always computes at least the last prompt token, because that token's logits are the first output token.
* After each step, the full prompt blocks that step wrote are published to the map, so requests that arrive while the first copy of a system prompt is still prefilling can share it too.
* When a request finishes, its blocks' reference counts drop; a cached block that nobody uses any more isn't freed but put on an LRU list, and evicted only when fresh blocks run out.

With four system prompts and 100 requests, the cache reuses **38%** of all prompt tokens (49,152 of 130,970: the system prompts of every request except the first one to use each).
That's prefill the GPU doesn't do, so it improves everything at once: at 1 request/s throughput goes from 250 to **300 tok/s** (+20%) and the median time to first token from 5.2 to **1.3 s**; the burst goes from 286 to **351 tok/s**.

## Level 5: an 8-bit KV cache

Level 5 stores the KV cache as int8 with one fp16 scale per 32 values, the same scheme as llama.cpp's `q8_0` KV cache.
A token's K (or V) row for one layer drops from 2,048 bytes to 1,024 + 64, so the same 16 GB holds ~184k tokens instead of ~98k, and up to 128 sequences.
The RoPE + KV-store kernel gets an 8-bit version in which a wave handles one head of one token, 4 values per lane, and the 8 lanes of each 32-value block find its largest magnitude with three shuffles to set its scale; the attention kernels become templates over the cache's element type, loading through helpers that apply the block's scale.

At moderate load memory isn't the limit, so nothing changes. Under heavier load the extra room shows up as less waiting: at 1 request/s the 99th-percentile time to first token drops from 17.4 to **3.5 s**, and in the burst the median from 110 to **78 s**, with throughput a little higher (351 → **361 tok/s**).
It's not free: in the burst the engine can now run up to twice as many sequences per step (128 instead of 64), and the median time between tokens goes from 98 to 181 ms. And because more of the burst gets admitted before the first copies of the system prompts are published, prefix reuse drops from 31% to 24%.

**What it costs in accuracy.** Measured the same way as part 1's Q8_0 weights, with llama.cpp's perplexity tool on wikitext-2 and llama.cpp's `q8_0` KV cache, which is the same scheme, against its fp16 one:

| | |
|---|---|
| perplexity, fp16 KV | 6.7127 |
| perplexity, 8-bit KV | 6.7153 (+0.04% ± 0.02%) |
| mean KL divergence | 0.00029 |
| same top token | 99.2% |

Through my engine, the 8-bit cache still matches llama.cpp's fp16 greedy output on the 833-token prompt, but on one other prompt it flips a 0.0033 tie at the third token, where llama.cpp's `q8_0` cache happens not to: a reminder that "99.2% the same top token" means the other 0.8% does happen[^tie].

## Level 6: speculative decoding

Everything so far is about many sequences.
For one person waiting on one long answer, the step is still bandwidth-bound, reading all 27 GB of weights per token, and the last lever left is to get more than one token per pass over them.

Level 6 uses **prompt lookup** for its drafts: for every generating request, find the most recent earlier occurrence of its last 4 tokens (then 3, then 2) in its prompt and output so far, and propose the up to $K$ tokens that followed it.
The current token plus the draft then go through the model as one short run of consecutive positions, with logits on every row: exactly the shape of a prompt chunk, so level 3's machinery verifies it as one.
With greedy decoding, the drafts are accepted for as long as the model's own argmax agrees, plus one more token from the model at the first disagreement, so the output is the same as without speculation.
Rejected positions are rolled back by just resetting the sequence's position: their KV entries get overwritten later, and they never leave the blocks the request already reserved.
Requests that have no draft simply decode as usual.

Measured one request at a time, 512 generated tokens, on two prompts with the model's chat format: rewriting a ~1,200-token C++ file with `int` replaced by `int32_t` (the output mostly copies the input), and writing a short story (it mostly doesn't):

| decode tok/s | rewrite a C++ file | write a story |
|---|---:|---:|
| this engine, no speculation (level 5) | 25.5 | 25.9 |
| this engine, prompt lookup, $K = 3$ | 60.1 | 25.8 |
| this engine, prompt lookup, $K = 7$ | 93.7 | 25.3 |
| this engine, prompt lookup, $K = 15$ | **138.7** | 25.5 |
| llama-server, no speculation | 24.8 | 25.0 |
| llama-server, `ngram-simple` (its defaults: 12-token lookup, 48-token drafts) | **75.0** | 25.0 |
| llama-server, `ngram-simple`, 3-token lookup, 8-token drafts | 72.8 | 25.0 |

On the rewrite, every configuration on both sides produces the same 512 tokens, and prompt lookup with 15-token drafts decodes 5.4× faster than without, 1.85× faster than llama-server's n-gram speculation.
Longer drafts keep paying because verifying 16 rows costs only about 1.5× as much as decoding 1 (part 2 measured ~59 against ~38 ms per step): it's the skinny-matmul regime part 2 made fast.
On the story, drafts are rarely right (2–12% of drafted tokens accepted), and speculation costs at most about 2%.

# Where it ends up

| | output tok/s | TTFT p50 | TTFT p99 | TBT p50 | TBT p99 |
|---|---:|---:|---:|---:|---:|
| **0.25 requests/s** | | | | | |
| llama-server, 32 slots | 85.7 | 1.18 s | 10.8 s | 185 ms | 1169 ms |
| llama-server, 16 slots | 96.6 | 13.6 s | 31.0 s | 88 ms | 940 ms |
| this engine (level 5) | 116.9 | 0.63 s | 1.46 s | 60 ms | 306 ms |
| **0.5 requests/s** | | | | | |
| llama-server, 32 slots | 120.4 | 20.0 s | 52.9 s | 106 ms | 1119 ms |
| llama-server, 16 slots | 111.8 | 59.0 s | 147.7 s | 88 ms | 941 ms |
| this engine (level 5) | 208.9 | 0.72 s | 2.03 s | 72 ms | 320 ms |
| **1 request/s** | | | | | |
| llama-server, 32 slots | 121.8 | 48.7 s | 123.9 s | 106 ms | 1156 ms |
| llama-server, 16 slots | 116.0 | 103.3 s | 231.6 s | 88 ms | 963 ms |
| this engine (level 5) | 299.7 | 0.95 s | 3.52 s | 94 ms | 333 ms |
| **all at once (200)** | | | | | |
| llama-server, 32 slots | 139.9 | 219 s | 465 s | 109 ms | 1181 ms |
| llama-server, 16 slots | 128.3 | 347 s | 703 s | 89 ms | 915 ms |
| this engine (level 5) | 361.0 | 78 s | 201 s | 181 ms | 354 ms |

At the lightest load, where every server keeps up, throughput is just the offered load (the engine finishes the trace in 444 s, llama-server in 538–606 s, because it falls behind), but the engine's first token comes about twice as soon as llama-server's best and its 99th-percentile time between tokens is about a third.
From 0.5 requests/s on, llama-server can't keep up: its throughput stays at ~110–140 tok/s while requests queue, so the first token takes tens to hundreds of seconds; the engine keeps its median under a second up to 1 request/s and moves 1.7–2.6× as many tokens.
Its median time between tokens is better than llama-server's up to 0.5 requests/s; at 1 request/s the 16-slot llama-server's is slightly better (88 against 94 ms), and in the burst clearly so, because the engine is running far more sequences at once.

Two caveats.
In both burst runs, llama-server returned 2 of the 200 requests short (the same two, 608 of 695 and 290 of 868 tokens; no slot in its log reports a truncation, and I didn't find out why); throughput counts the tokens actually received, so that's 0.6% of llama-server's output.
And as the tuning section shows, llama-server's per-step cost in this setup is much higher than in part 2's `llama-batched-bench`, for reasons I don't know; a configuration I didn't try might do better.

# What I didn't do

The engine serves exactly the workload in this post, and nothing about it is general:

* **No preemption.** Every request reserves its blocks for prompt plus `n_predict` at admission, which can't run out but wastes the part of the reservation a request never reaches. A server that doesn't know output lengths in advance admits optimistically and, when the cache fills up, has to evict a running request (and recompute or swap its KV).
* **No tokenizer, no sampling, no stop tokens.** Prompts arrive as token ids, generation is greedy, and every request runs to `n_predict`. Real requests end at an end-of-sequence token or a stop string, which makes output lengths unpredictable and preemption necessary.
* **The scheduler waits for the GPU.** Each step is built on the host, run, and synchronized before the next one is built; overlapping the host's work for step $n + 1$ with the GPU running step $n$ would remove the few milliseconds of idle time between steps.
* **Prompt lookup only.** No draft model, so no speculation on text that doesn't repeat its context.
* **One fixed trace.** Four system prompts, uniform lengths, Poisson arrivals; real traffic has more structure (long multi-turn conversations, very long documents), and every number above depends on it.

[^tie]: Small numeric differences, from summation order, from the 8-bit cache, or from verifying a speculated token through different kernels than a plain decode step, move logits by a few hundredths, which is enough to flip a tie that close.
[^llamaslow]: Why `llama-server` is so much slower per step here than in part 2's `llama-batched-bench`, where 32 sequences took ~91 ms per step, I don't know; the near-constant step time suggests that the cost of a step follows the slots' capacity rather than their contents, but I haven't confirmed that in its code.
[^budget]: 512 is the same as llama-server's default micro-batch size. A smaller budget makes the remaining stalls shorter but takes longer to get a prompt in.
