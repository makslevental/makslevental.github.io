---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: Training vs inference in LLMs (from the accelerator's point of view)
tags: [llm, hardware, performance]
measure: 920px
---

**TL;DR**: Training and inference run the same matmuls on the same weights, but they want different hardware. Training is a throughput problem: every token costs about $$6N$$ FLOPs, every parameter needs about 16 bytes of state, and thousands of chips have to stay in lockstep for months. So it wants dense FLOPs, HBM capacity, a lot of chip-to-chip bandwidth, and hardware that rarely fails. Inference is a latency-and-cost problem: every generated token costs about $$2N$$ FLOPs but has to stream every weight and the whole KV cache out of memory. So it wants memory bandwidth per FLOP, memory capacity for the KV cache, low-precision number formats, and good perf per watt and per dollar.

<!--more-->

* TOC
{:toc}

## Two workloads, one model

Take a dense decoder-only transformer with $$N$$ parameters. Here's what each workload does with it.

**Training** runs a forward pass over a huge batch of known sequences, computes a loss, runs a backward pass for the gradients, and has the optimizer update every parameter. Then it does that again, a few hundred thousand times. Everything in the batch is known ahead of time, so every position in every sequence is processed in parallel.

**Inference** has two phases:

1. **Prefill**: one forward pass over the prompt. All prompt tokens are known, so it's parallel across the sequence, just like the training forward pass.
2. **Decode**: generate tokens one at a time. Each new token depends on the previous one, so every step is a forward pass with *one* new token per sequence. The keys and values of all earlier tokens are kept around in the **KV cache** so they don't get recomputed.

No backward pass, no optimizer, no gradients. But there is a user waiting on the other end.

Most of the hardware differences come out of a handful of numbers. I'll use Llama 3 70B as the running example because its architecture is public: 80 layers, model dimension 8192, 64 query heads, 8 KV heads (grouped-query attention), head dimension 128. For hardware I'll use an H100 SXM: about 989 TFLOP/s of dense BF16, 3.35 TB/s of HBM3 bandwidth, 80 GB of HBM.

## FLOPs: $$6N$$ vs $$2N$$

A matmul with an $$m \times k$$ weight matrix costs $$2mk$$ FLOPs per token (one multiply and one add per weight). Add that up over the model and the forward pass costs about $$2N$$ FLOPs per token, ignoring attention's $$O(\text{context})$$ term, which is small next to the weights until contexts get long.

The backward pass costs about twice the forward pass. Each linear layer $$Y = XW$$ needs two matmuls on the way back:

$$
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} W^\top, \qquad
\frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}
$$

That puts training at about **$$6N$$ FLOPs per token**, against **$$2N$$** for inference. If you recompute activations instead of storing them (more on that below), the forward pass runs twice and training is closer to $$8N$$.

For Llama 3 70B trained on ~15T tokens:

$$
6 \times 70 \times 10^9 \times 15 \times 10^{12} \approx 6.3 \times 10^{24} \text{ FLOPs}
$$

At an optimistic 40% model FLOPs utilization (MFU) on H100s, that's about $$6.3\times10^{24} / (0.4 \times 989\times10^{12}) \approx 1.6\times10^{10}$$ GPU-seconds, or roughly **4.4 million H100-hours**. That's one training run, and it's why training clusters are sized in tens of thousands of chips.

One inference token for the same model is $$2 \times 70\times10^9 = 1.4\times10^{11}$$ FLOPs. An H100 can do that in about 0.14 ms. As we'll see, it takes a lot longer than that in practice, and FLOPs aren't the reason.

## Memory capacity: what has to fit

### Training: ~16 bytes per parameter, plus activations

Standard mixed-precision training with Adam keeps, for every parameter:

| State | Format | Bytes / param |
|---|---|---|
| Weights (used in fwd/bwd) | BF16 | 2 |
| Gradients | BF16 | 2 |
| Master copy of weights | FP32 | 4 |
| Adam first moment $$m$$ | FP32 | 4 |
| Adam second moment $$v$$ | FP32 | 4 |
| **Total** | | **16** |

For 70B parameters that's **1.12 TB** before a single activation is stored, or 14 H100s' worth of HBM just for model state. You can't put this on one chip. You can't put it on one 8-GPU node either (640 GB). So the state gets sharded across chips (ZeRO / FSDP), and the chips have to keep shipping shards to each other. That's where the interconnect requirement comes from (below).

Then there are activations. The backward pass for $$\partial L / \partial W$$ needs $$X$$, the input to every layer from the forward pass, so the forward pass has to keep its intermediates around until the backward pass gets to them. Activation memory scales with $$\text{batch} \times \text{sequence} \times \text{hidden} \times \text{layers}$$, and at long sequence lengths it can be bigger than the model state. The standard fixes all trade something for memory:

- **Activation recomputation**: store only some activations and recompute the rest during the backward pass. You pay for it in FLOPs, up to one extra forward pass.
- **Sequence/context parallelism**: shard activations along the sequence dimension across chips. You pay for it in communication.
- **Smaller microbatches + gradient accumulation**: you pay for it in lower arithmetic intensity per matmul.

So for training, HBM capacity buys you fewer chips per model replica, less recomputation, and less communication.

### Inference: weights once, plus the KV cache

Inference keeps the weights in whatever format you serve them in, and nothing else per parameter: no gradients, no optimizer state, no master copy.

| Weight format | Bytes / param | Llama 3 70B weights |
|---|---|---|
| BF16 | 2 | 140 GB |
| FP8 / INT8 | 1 | 70 GB |
| 4-bit (INT4, MXFP4, NVFP4) | ~0.5 | ~35–40 GB |

That's 8× to 30× less than the training state. Instead of activations, inference has the **KV cache**: for every token in every live sequence, every layer stores one key vector and one value vector per KV head. For Llama 3 70B in BF16:

$$
\underbrace{2}_{K,V} \times \underbrace{80}_{\text{layers}} \times \underbrace{8}_{\text{KV heads}} \times \underbrace{128}_{\text{head dim}} \times \underbrace{2}_{\text{bytes}} = 327{,}680 \text{ bytes} \approx 320 \text{ KiB per token}
$$

| Context length | KV cache per sequence |
|---|---|
| 8K | 2.5 GiB |
| 32K | 10 GiB |
| 128K | 40 GiB |

A single 128K-token conversation needs about as much memory as half the FP8 weights. Unlike the weights, the KV cache grows with the number of users. On an 8×H100 node (640 GB) serving BF16 weights (140 GB), you have roughly 500 GB left over for KV cache. At 8K context that's about 190 concurrent sequences, and at 128K it's about 12.

Grouped-query attention is itself a hardware-motivated change: Llama 3 70B's 64 query heads share 8 KV heads, which shrinks the KV cache 8× compared to full multi-head attention. Multi-head latent attention (DeepSeek-V2/V3) goes further and caches a compressed latent instead of per-head K and V.

So capacity matters for both, but for different reasons. Training needs capacity for *state that scales with model size*. Inference needs capacity for *state that scales with users × context length*, and as the next section shows, that capacity decides how efficiently you can use the chip at all.

## Arithmetic intensity: why decode is starved

Arithmetic intensity is FLOPs per byte moved from memory. A chip has a **ridge point**, its peak FLOP/s divided by its peak bytes/s. Anything below the ridge is memory-bound, anything above it is compute-bound. For an H100 SXM:

$$
\frac{989 \times 10^{12} \text{ FLOP/s}}{3.35 \times 10^{12} \text{ B/s}} \approx 295 \text{ FLOP/B}
$$

To use the FLOPs you paid for, every byte you bring in from HBM has to be used about 300 times.

**Training matmuls clear this easily.** Take a $$d \times d$$ projection with $$d = 8192$$ applied to a microbatch of $$T = 4096$$ tokens in BF16. It does $$2Td^2$$ FLOPs and moves (roughly) the weight matrix plus the input and output activations, $$2(d^2 + 2Td)$$ bytes:

$$
\frac{2 \cdot 4096 \cdot 8192^2}{2 \cdot (8192^2 + 2 \cdot 4096 \cdot 8192)} = \frac{4096 \cdot 8192^2}{2 \cdot 8192^2} = 2048 \text{ FLOP/B}
$$

That's about 7× past the ridge. Prefill looks the same: thousands of prompt tokens per weight read. Both are **compute-bound**, so the hardware that matters is the matrix units.

**Decode is way below it.** With batch size $$B$$, each step reads every weight once and uses it for $$B$$ tokens. In BF16, that's $$2NB$$ FLOPs over $$2N$$ bytes:

$$
\text{intensity}_\text{weights} \approx B \text{ FLOP/B}
$$

At $$B = 1$$ that's 1 FLOP/B, about 0.3% of the ridge. One H100 holding half of a tensor-parallel 70B model has to stream 70 GB per token: $$70 / 3350 \approx 21$$ ms, so at most ~48 tokens/s, while the matrix units sit idle more than 99% of the time. Batching more users together raises intensity linearly, and you'd need $$B \approx 300$$ to reach the ridge.

But the KV cache doesn't get that benefit. Every sequence attends over *its own* history, so attention reads each sequence's KV cache for that sequence alone. With GQA, each key and value element (2 bytes) is used by the 8 query heads that share it, at 2 FLOPs each:

$$
\text{intensity}_\text{attention} \approx \frac{8 \times 2}{2} = 8 \text{ FLOP/B}
$$

**regardless of batch size.** The ratio of query heads to KV heads sets this number, and batching doesn't change it. As contexts grow, attention becomes a larger share of the bytes moved per step, and decode drifts further into memory-bound territory.

And from the previous section, the KV cache's *capacity* is what limits $$B$$ in the first place. At 8K context on that 8×H100 node, you run out of memory at ~190 sequences, before you get to the ~300 you'd need to saturate the matrix units. So for decode, memory capacity and memory bandwidth decide the throughput, and FLOPs mostly don't.

Here's all of that on one roofline. The sloped part is the bandwidth limit (attainable FLOP/s = 3.35 TB/s × intensity) and the flat part is the matrix units' peak. The training matmul is on the flat part. Every decode point is on the slope, and the biggest batch that fits in memory still doesn't reach the ridge:

<img style="display:block; margin:auto;" src="{{ "/images/training-vs-inference/roofline.svg" | absolute_url }}">

That's why the inference tricks are mostly ways to reuse bytes:

- **Quantization** (FP8, 4-bit weights; FP8 KV cache): fewer bytes per weight, so higher intensity at the same $$B$$.
- **Speculative decoding**: a cheap draft model proposes $$k$$ tokens and the big model verifies all of them in one pass, so each weight read covers several tokens.
- **Continuous batching and paged KV cache**: keep $$B$$ as high as memory allows, and don't waste capacity on fragmentation.
- **Prefix caching**: share the KV of common prompt prefixes across requests.

## Numerics: what precision each side can get away with

**Training** has to represent gradients, whose values span a wide range and shift during the run. It also accumulates tiny updates into the weights for hundreds of thousands of steps, so small biases add up. The usual setup:

- Matmul inputs in BF16 (same exponent range as FP32, fewer mantissa bits), **accumulation in FP32**.
- Master weights and optimizer state in FP32, because an update like $$w \leftarrow w - \eta \cdot \Delta$$ with $$\eta \cdot \Delta \ll w$$ just disappears in BF16.
- Increasingly, FP8 matmuls: E4M3 (more precision) for weights and activations, E5M2 (more range) for gradients in some recipes, with scaling factors to keep values in range. DeepSeek-V3 went further and used E4M3 for *every* tensor, which works because of fine-grained scaling (one scale per 1×128 tile of activations and per 128×128 block of weights) and because partial sums are promoted to FP32 every 128 elements of the reduction (the H800's FP8 tensor-core accumulation keeps only about 14 bits).

So a training accelerator needs fast BF16 and FP8 matrix math with high-precision accumulators, hardware support for the scaling factors, and enough FP32 vector throughput for the optimizer and normalization layers.

**Inference** only ever does the forward pass with fixed weights, and the errors that matter are the ones that change the output. Weights can be quantized after training to 8 or 4 bits with small quality losses, usually with per-channel or per-block scales. The OCP Microscaling (MX) formats standardize this: blocks of 32 values share one 8-bit power-of-two scale, so MXFP4 costs about 4.25 bits per value. OpenAI's gpt-oss models were released with MXFP4 MoE weights, and NVIDIA's Blackwell has native FP4 tensor cores.

Fewer bits per weight helps inference twice: fewer bytes to stream per token (the bandwidth bottleneck) and fewer bytes to store (more room for KV cache, so a larger $$B$$). For an inference chip, low-precision formats are one of the main ways to get more out of its memory system.

## Interconnect: lockstep vs mostly independent

A training run is one big synchronous computation over thousands of chips, and it splits the work in several ways at once:

- **Data parallelism**: each replica processes a different slice of the batch, and gradients get averaged with an all-reduce every step. A ring all-reduce moves about $$2\times$$ the gradient size per chip, so for 70B BF16 gradients that's about 280 GB per chip per step. Sharded variants (FSDP/ZeRO) turn this into all-gathers of weights and reduce-scatters of gradients, which costs about the same bandwidth but much less memory.
- **Tensor parallelism**: individual matmuls are split across chips, with all-reduces *inside every layer, in both forward and backward*. It's latency-sensitive and bandwidth-hungry, so it only works over the fastest links, inside a "scale-up" domain (NVLink inside a node or an NVL72 rack).
- **Pipeline parallelism**: layers are split into stages on different chips, with point-to-point activation transfers between stages. It's cheap in bandwidth but leaves chips idle ("bubbles") unless you split the batch into many microbatches.
- **Expert parallelism** (for MoE): all-to-all exchanges of tokens between the chips that hold different experts.

The whole job runs as fast as its slowest collective. Training accelerators therefore get very wide scale-up links (hundreds of GB/s to ~1.8 TB/s per GPU for NVLink 5), dedicated collective hardware, and a scale-out network (InfiniBand or RoCE, 400–800 Gb/s per chip) designed together with the chip. Overlapping communication with compute is half the job of a training framework.

Inference is much more forgiving. A model replica only has to be big enough to hold the weights plus a reasonable amount of KV cache. Usually that's one node or less, with tensor parallelism over the local fast links to cut per-token latency. Replicas don't talk to each other; a load balancer just spreads requests across them. The exceptions are getting more common:

- **Large MoE models** (DeepSeek-V3 class) are served with wide expert parallelism across many chips, so decode becomes latency-bound all-to-all traffic.
- **Disaggregated serving** (Splitwise, DistServe, and their production descendants) runs prefill and decode on separate pools of chips, because one is compute-bound and the other memory-bound. Every request's KV cache then has to be moved from the prefill pool to the decode pool.

Even then, inference interconnect is about *latency* for small messages, while training interconnect is about *bandwidth* for huge collectives.

## Reliability: one failure stops everything vs one failure drops one request

The Llama 3 paper is unusually open about this. During a 54-day stretch of pretraining the 405B model on 16,384 H100s, they saw 466 job interruptions, 419 of them unexpected, and about 78% of the unexpected ones were attributed to confirmed or suspected hardware problems (GPUs and HBM leading the list). That's roughly one interruption every three hours.

In synchronous training, one bad chip stops all 16,384. So training hardware and systems need:

- Strong RAS: ECC everywhere, error reporting, and fast detection of chips that are slow or silently wrong.
- Fast checkpointing to save and restore terabytes of state, which means storage bandwidth and host bandwidth.
- Hot spares and fast job restart.
- Detection of *silent data corruption*, a chip that keeps running but computes wrong answers. In training those wrong answers end up in the weights.

In inference, a failed chip takes its replica down, the requests in flight on it get retried elsewhere, and everything else keeps serving. Reliability still matters, but it's a fleet-availability problem, not a whole-job-stops problem.

## Metrics: what "fast" means

| | Training | Inference |
|---|---|---|
| Main metric | Time-to-train, tokens/s across the cluster, MFU | Time to first token (TTFT), time per output token (TPOT) |
| Cost metric | $ per training run | $ per million tokens, tokens/s per watt |
| Batch size | Chosen for convergence and throughput, millions of tokens per step | Whatever fits under the latency SLO and memory |
| Latency of one step | Doesn't matter much | Matters a lot: a user is waiting |
| Utilization | 35–50% MFU is good | Single-digit % of peak FLOPs is normal for decode |

Inference has an unavoidable tradeoff that training doesn't: **throughput per chip vs speed per user**. A bigger batch means more tokens/s per chip (cheaper) but more time per step (slower for each user). Every serving deployment picks a point on that curve, and an inference chip has to push the whole curve outward, mostly through more memory bandwidth and lower-precision formats.

Inference also runs on a different time scale. A training run happens once. A deployed model serves requests every second for its whole lifetime, across a fleet that grows with the number of users. That's why perf/W and perf/$ dominate inference hardware decisions in a way they don't for a training cluster.

## What this means for chip design

Putting it together:

| Requirement | Training | Inference (decode-heavy) |
|---|---|---|
| Dense matmul FLOPs | **Critical** | Matters for prefill; mostly idle in decode |
| Memory bandwidth | Important | **Critical** |
| Memory capacity | **Critical** (16 B/param + activations) | **Critical** (weights + KV cache, sets max batch) |
| Precision | BF16/FP8 with FP32 accumulate | FP8, INT8, 4-bit, microscaled formats |
| Scale-up interconnect | **Critical**, bandwidth-bound | Moderate, latency-bound |
| Scale-out network | **Critical** | Small, except for disaggregation and wide EP |
| RAS / SDC detection | **Critical** | Important |
| Perf/W, perf/$ | Important | **Critical** |

You can see the split in public product lines. Google has had training- and inference-oriented TPUs (v5p vs v5e, and Ironwood, the seventh generation, launched as "the first Google TPU for the age of inference"). AWS has Trainium and Inferentia. Meta's MTIA started on inference workloads. Some inference-focused startups have dropped HBM entirely: Groq's LPU keeps weights in on-chip SRAM spread over many chips, and Cerebras keeps them in the tens of GB of SRAM on a wafer-scale die. Both trade capacity per chip for orders of magnitude more bandwidth per byte stored, which is exactly the tradeoff decode wants.

## Why the line is blurring

But the most successful hardware for both is still the same GPU, and the line keeps getting blurrier:

- **Prefill is training's forward pass.** A serving system that handles long prompts (RAG, agents, codebases) spends a lot of its time compute-bound.
- **RL post-training is mostly inference.** Methods like GRPO and RLHF generate a lot of rollouts with the current policy and then train on them. The generation step is decode, and it often takes most of the wall-clock time. A modern "training" cluster spends a big fraction of its time decoding.
- **Test-time compute** (reasoning models that generate thousands of thinking tokens) moves FLOPs from training to inference, and makes decode efficiency and KV capacity at long context even more important.
- **Fungibility has value.** A cluster that can train this quarter and serve next quarter is easier to justify than two specialized ones, especially when no one knows next year's split.

So the practical answer for an accelerator designer isn't "build a training chip" or "build an inference chip". It's to understand that training is limited by FLOPs and interconnect, decode is limited by memory bandwidth and capacity, and to decide how much silicon, HBM stacks, and I/O to spend on each, given what you expect the workload mix to be.
