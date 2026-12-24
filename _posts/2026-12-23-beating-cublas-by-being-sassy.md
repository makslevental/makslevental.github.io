---
layout: post
published: true
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: Beating cuBLAS by being SASSy
tags: [gpu, nvidia, sass, performance]
measure: 920px
---

**TL;DR**: A bf16 GEMM written directly in SASS (NVIDIA's actual machine code), on a rented Blackwell GPU, that gets within 2% of cuBLAS at 8192³ and beats it at 4096³: by 5% in cycles, by 1% in wall time at the power cap.
<!--more-->

<img style="display:block; margin:auto;" src="{{ "/images/beating-cublas/cycles.svg" | absolute_url }}">

That's SM cycles per GEMM, which takes the clock out of it: stream-K at 4096³ needs 5% fewer cycles than cuBLAS.
In wall-clock throughput, at the clock the card's 600 W power limit allows each kernel, it gives most of that back, because it draws more power per cycle and so runs at a lower clock (see [measuring is hard](#measuring-is-hard)):

<img style="display:block; margin:auto;" src="{{ "/images/beating-cublas/headline.svg" | absolute_url }}">

Everyone "knows" you can't beat cuBLAS.
NVIDIA has had armies of engineers tuning it for close to 20 years and they have access to hardware documentation you and I will never see.
And yet: above is a kernel that I (well, we, see the disclaimer) wrote in **SASS**, i.e., the instructions the GPU actually executes, not CUDA, not PTX, not Triton, which is within 2% of cuBLAS at 8192³ and beats it at 4096³.

Before you get too excited: the "beats" part comes with a big asterisk, and finding out how big that asterisk is turned out to be one of the more interesting parts of the whole exercise (see [measuring is hard](#measuring-is-hard)).
But the kernel is real, and it's bit-identical to cuBLAS (the non-split modes are, anyway).

# Disclaimer

1. The kernels, the harness, the charts and the first draft of these words came out of a long session with Claude; I steered, reviewed and ran every measurement.
2. All numbers are from one GPU model: an RTX PRO 6000 (Blackwell, `sm_120`, 188 SMs, 600 W). They probably don't transfer to datacenter Blackwell (`sm_100`), which has a completely different tensor core story (`tcgen05`, TMEM, etc.).

# Prologue: why SASS and how do you even write it

When you compile CUDA, `nvcc` lowers it to [PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html), a virtual ISA with unlimited registers and no scheduling, and then `ptxas` (closed source) lowers PTX to SASS, the real ISA.
That last step is not a straight translation: `ptxas` allocates registers, reorders instructions and decides how every dependency gets tracked, and you can only nudge it from PTX.
Writing SASS directly takes those decisions back.
You choose which physical register holds what (all 128 fp32 accumulators per thread, with no spills), exactly where each load issues relative to the math that consumes it, and what fills the issue slots between tensor-core instructions.
Most of the wins in this post are exactly those placement decisions, and the generated code is the code that runs, so when something is slow you can read the reason off the instruction stream instead of guessing what the compiler did.
NVIDIA documents PTX in full but SASS barely at all: the [CUDA Binary Utilities](https://docs.nvidia.com/cuda/cuda-binary-utilities/index.html#instruction-set-reference) docs list the opcodes per architecture, one line each, and that's it. There's no official SASS assembler either, and most of what's publicly known about the encoding comes from reverse engineering (e.g. [Jia et al., *Dissecting the NVIDIA Volta GPU Architecture via Microbenchmarking*](https://arxiv.org/abs/1804.06826)).

A line of SASS, as it comes out of a disassembler, looks like this:

```
[B------:R1:W-:-:S15] @!P1 LDGSTS.E.BYPASS.LTC128B.128 [R11+4096], desc[UR4][R22.64+192] ;
```

Piece by piece:

- `LDGSTS.E.BYPASS.LTC128B.128` is the opcode (here: an asynchronous copy from global to shared memory) followed by dot-separated modifiers for width, caching and so on.
- Operands come destination first, then sources, terminated by `;`. `R0`–`R254` are the per-thread registers (`RZ` reads as zero), `UR*` are "uniform" registers shared by the whole warp, and `P0`–`P6` are predicate registers (`PT` is always true).
- Memory operands go in brackets: `[R11+4096]` is register plus immediate offset; `[R22.64+192]` uses the register pair `R22:R23` as a 64-bit address, and `desc[UR4]` names the memory descriptor that global accesses go through. `c[0x0][896]` reads constant bank 0, which is where kernel parameters live.
- `@!P1` predicates the instruction: it only executes in threads where `P1` is false.
- The bracketed prefix is the instruction's **control word**: scheduling information (stall counts, scoreboards) that the hardware relies on instead of checking hazards itself. `ptxas` normally writes it for you. Two of its fields matter in this post, and I'll explain them where they come up.

The instructions that matter for a GEMM, roughly in the order data flows through them:

| Instruction | What it does |
|---|---|
| `LDG` / `STS` | load from global memory into registers / store registers to shared memory |
| `LDGSTS` | copy global → shared directly, asynchronously, without going through registers (PTX's `cp.async`) |
| `LDGDEPBAR` / `DEPBAR` | commit the outstanding `LDGSTS`s as a group / wait until at most *n* groups are still in flight |
| `BAR.SYNC` | block-wide barrier (`__syncthreads()`) |
| `LDSM` | load matrix fragments from shared memory into registers in the layout the tensor cores want (PTX's `ldmatrix`) |
| `HMMA` | tensor-core matrix multiply-accumulate; `HMMA.16816.F32.BF16` is a 16×8×16 bf16 multiply into fp32 accumulators (PTX's `mma.sync`) |
| `ISETP`, `IADD3`, `S2R`, `NOP` | integer compare-and-set-predicate, three-input add, read a special register (thread/block index), do nothing |

All the SASS in this post writes its numbers in decimal: `[R11+4096]`, not `[R11+0x1000]`. The one exception is the constant bank, `c[0x0][...]`, which cubit (see below) only accepts in hex.

## Step 0a: cubit

Enter [cubit](https://github.com/kacper-daftcode/cubit), a third-party assembler/disassembler for Blackwell SASS.
It does two things that make this project possible:

1. it round-trips: `cubit disassemble --frozen` of an `nvcc` cubin produces text that `cubit asm` reassembles byte-for-byte, control words included;
2. it schedules: if you **omit** the control words, it fills them in itself, using latency tables and a scoreboard model for `sm_120`.

(2) is the big one.
It means I can write a kernel generator in Python that emits plain instructions (`HMMA`, `LDSM`, `LDGSTS`, ...), let cubit do the bookkeeping, and then read cubit's scheduled output (with every control word) to see what actually happened.
That loop (generate, assemble, run, read the frozen schedule, repeat) is the whole methodology of this post.

## Step 0b: assembling and running

A cubit source file is a kernel header followed by instructions:

```
.entry matmul_bf16
    .reg R0-R247
    .param ptr A
    .param ptr B
    .param ptr C
    .param u32 M
    .param u32 N
    .param u32 K
    ...
    S2R R120, SR_TID.X ;
    LDC.64 R124, c[0x0][896] ;  // A: parameters start at c[0x0][896]
    ...
```

`cubit asm -t tables/sm120.json.gz matmul_bf16.sass -o matmul_bf16.cubin` turns it into a cubin, and the host side never sees CUDA C for the kernel at all: it loads the cubin with the driver API and launches it like any other kernel.

```c++
CUmodule mod;
CUfunction fn;
cuModuleLoad(&mod, "matmul_bf16.cubin");
cuModuleGetFunction(&fn, mod, "matmul_bf16");
cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 98304);

void* args[] = {&dA, &dB, &dC, &M, &N, &K, &glog, &gmask};  // in .param order
cuLaunchKernel(fn, gridX, gridY, 1,   // grid
               256, 1, 1,             // block
               98304, nullptr,        // dynamic smem, stream
               args, nullptr);
cuCtxSynchronize();
```

The harness then checks the output against `cublasGemmEx`, times both, and saves cubit's scheduled output (`cubit disassemble --frozen`) next to the result so I can read what actually ran.

# The kernel

`C[M,N] (fp32) = A[M,K] (bf16) · B[N,K]ᵀ (bf16)`, i.e. the `nn.Linear` layout.
The building block is `HMMA.16816.F32.BF16`: one warp-wide tensor core instruction that does a 16×8×16 matrix multiply-accumulate, i.e. 4096 FLOPs.
The fragments it consumes come from shared memory via `LDSM` (`ldmatrix`), which loads 8×8 tiles straight into the register layout the `HMMA` wants.

Peak is easy to compute once you know (from `ptxas`'s own schedules) that each of the four sub-partitions (SMSPs)[^smsp] of an SM can issue one `HMMA.16816` every 16 cycles:

$$
188\ \text{SMs} \times 4\ \text{SMSPs} \times \frac{4096\ \text{FLOPs}}{16\ \text{cycles}} \times 2.43\ \text{GHz} \approx 468\ \text{TFLOP/s}
$$

at the maximum clock.
Keep that number in mind; it will get smaller.

The kernel comes out of a Python generator that emits about 470 lines of SASS; the stream-K version has a generator of its own.
It went through 6 versions and then a stream-K fork; at the end I went back and ablated all of them (more on that [below](#what-actually-mattered)).
Here's the journey, with every number measured in one harness at steady state (each kernel alone for 3 s, stats over the last second), against cuBLAS at the same size (this is the second chart at the top)[^wallclock]:

| step | 4096³ TFLOP/s | vs cuBLAS | 8192³ TFLOP/s | vs cuBLAS |
|---|---|---|---|---|
| v1: first HMMA kernel | 137 | 36.5% | 89 | 22.8% |
| v2: 64×64 warp tiles | 163 | 43.5% | 109 | 27.9% |
| v3: 4-stage `LDGSTS` ring | 293 | 78.2% | 318 | 81.6% |
| v4: overlapped fragment loads | 312 | 83.3% | 333 | 85.3% |
| v5: prefetch after the last wait | 345 | 91.9% | 357 | 91.6% |
| v6: loop bookkeeping in the `HMMA` gaps | 369 | 98.5% | 383 | 98.1% |
| v7: stream-K | 379 | **100.9%** | 382 | 98.0% |
| cuBLAS | 375 | | 390 | |

## v1 and v2: tiles

v1 is the textbook kernel: a 128×128 block tile, 8 warps with 64×32 warp tiles, `LDG` global → registers → `STS` registers → shared, barrier, `LDSM` + `HMMA`, barrier, repeat.
It's correct and it's slow, because every k-tile the whole SM waits for a DRAM round trip and then does math, never both.

v2 grows the warp tile to 64×64 (block 128×256): each warp now loads 4 A fragments and 8 B fragments and does 4 × 8 × 2 = 64 `HMMA`s per 32-deep k-tile, so more math per fragment loaded from shared memory (32 `HMMA`s per 12 fragments vs 16 per 8).
It also swizzles the shared memory layout (16 B chunks XORed with `(row >> 1) & 3` in 64 B rows) so the `LDSM`s are bank-conflict free.
128 fp32 accumulators per thread; the register file is now basically full.

## v3: an asynchronous copy ring

This is the big one: **−44% cycles at 4096³, −67% at 8192³**.
Ampere and later have `LDGSTS` (`cp.async`): a load that goes from global straight to shared memory, without passing through registers, and without the issuing warp waiting for it.
You commit groups of them with `LDGDEPBAR` and later wait for "all but the newest N groups" with `DEPBAR.LE SB0, N` (`SB0` is scoreboard 0; more on scoreboards in v5).
So you allocate a 4-stage ring in 96 KB of dynamic shared memory and keep three tiles in flight while computing on the fourth.

Two nice details:
- copies past the end of K are predicated off but still committed, so the group counting stays uniform and there's no peeled tail loop;
- there's exactly one `DEPBAR` + one `BAR.SYNC` per iteration.

After this the kernel is at ~74% of cuBLAS in cycles at *both* sizes, which is the tell that it's no longer memory bound: the remaining problem is the instruction stream itself.

## v4: overlapping fragment loads with math

A k-tile is 32 deep, i.e. two k16 halves.
v3 loads all fragments, then does all `HMMA`s.
v4 keeps two register sets, one per half: the second half's `LDSM`s issue under the first half's `HMMA`s, and the *next tile's* first-half `LDSM`s issue under the second half's `HMMA`s.
−6% cycles.

## v5: the shared scoreboard (prefetch after the last wait)

This is where reading cubit's output started paying off, and where the first control-word field matters.
Instructions with variable latency (memory loads, mostly) don't block; instead each one names one of six **scoreboards** (0–5) to release when its result lands, and a consumer lists the scoreboards it has to wait for in the control word's `B` field: `[B-1----]` means "don't issue until scoreboard 1 is released".
The catch is that a scoreboard is a counter, not a tag: if several loads share one, waiting on it means waiting for all of them.

cubit puts every `LDSM` on the *same* scoreboard.
So an `HMMA` that waits for its fragment (`[B-1----]`) waits for **all** outstanding `LDSM`s, including the prefetch for the next tile that I'd helpfully issued just before it.
The prefetch's full latency was being exposed twice per iteration.

The fix is to find the last `HMMA` of the half that waits for a fragment (#25 of 32) and issue the prefetch after it.
Nothing else changes; −10% cycles.

## v6: filling the gaps

The second field that matters is the last one, `S`: the number of cycles (0–15) the warp stalls after this instruction before issuing its next one.
For fixed-latency instructions there's no other hazard check; stall too little and the next instruction silently reads a stale register.
(You can ignore the other fields in the listings below.)

Here's what the main loop looked like after v5, straight out of cubit[^decimal]:

```
L_1040:  [B-12---:R-:W-:Y:S01] HMMA.16816.F32.BF16 R120, R56, R88, R120 ;
    [B------:R-:W-:-:S15] NOP ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R124, R56, R90, R124 ;
    [B------:R-:W-:-:S15] NOP ;
    [B-1-3--:R-:W-:Y:S01] HMMA.16816.F32.BF16 R128, R56, R92, R128 ;
    [B------:R-:W-:-:S15] NOP ;
```

cubit enforces that tensor instructions issue at least 16 cycles apart (that's the pipe's rate, see peak above), and it does so by inserting a `NOP S15` after each `HMMA`.
Those are 15 free issue slots per `HMMA`... and the loop's bookkeeping (stage pointer math, the next tile's 6 `LDGSTS`s and their commit, pointer increments, the K counter) was sitting in a block of its own *outside* the `HMMA` stream.
cubit keeps source order and doesn't fill the gaps, so the generator does: one bookkeeping instruction per gap.
cubit then moves the stall onto the filler instead of adding a `NOP`:

```
    [B------:R1:W-:-:S15] @!P1 LDGSTS.E.BYPASS.LTC128B.128 [R11+4096], desc[UR4][R22.64+192] ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R148, R72, R118, R148 ;
    [B------:R1:W-:-:S15] @!P1 LDGSTS.E.BYPASS.LTC128B.128 [R11+8192], desc[UR4][R24.64+192] ;
    [B---3--:R-:W-:Y:S01] HMMA.16816.F32.BF16 R152, R76, R104, R152 ;
    ...
    [B------:R-:W0:-:S15] LDGDEPBAR ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R168, R76, R112, R168 ;
    [B------:R-:W-:-:S15] IADD3 R10, PT, PT, R7, 32, RZ ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R172, R76, R114, R172 ;
```

The bookkeeping is now free; only the `DEPBAR` and the barrier remain outside the `HMMA` stream.
−10% cycles, and we're at 98% of cuBLAS.

A natural question at this point is "why 16? isn't that just cubit being conservative?".
I tried: the tensor pipe interlocks, so any spacing is *correct*, but 12 ties 16 and 8/4/2 are 1–3% slower.
Issuing sooner just moves the wait into the pipe.

## v7: stream-K

Stream-K ([Osama et al.](https://arxiv.org/abs/2301.03598)) is what actually matters at 4096³.
With 128×256 tiles, 4096³ is 32 × 16 = 512 tiles, which is 2.72 waves on 188 SMs: in the last wave 52 SMs sit idle while 136 finish their third tile.
Stream-K takes the k-iterations of the last `T mod P` tiles and splits them evenly over all CTAs.
The kernel launches one CTA per SM (188); each loops over its share of the full tiles and then takes its slice of the tail. A CTA whose range covers the later part of a tile writes its fp32 partial to a workspace and raises a flag, and the CTA holding that tile's start waits on the flags and adds the partials (in a fixed order, so the result is deterministic).
The host precomputes the split as a table so the kernel needs no integer division.

−7% cycles at 4096³ (the ideal is ~9%), which is what takes us past cuBLAS.
At 8192³ (2048 tiles = 10.9 waves) the tail is small and stream-K gains ~0.2%.

Is that fair? cuBLAS's best kernels use the same 128×256 tiles with no K split, and when I asked `cublasLt` for its top algorithms with a big workspace, the only fix it offered for the uneven last wave was split-K 2 or 3, which was 9–16% *slower*.
So yes, at 4096³ we beat it by having a better answer to wave quantization, not a better main loop.

# Measuring is hard

For a while I had a table showing the kernel at **105–106%** of cuBLAS at both sizes.
It was a lie, though not an intentional one.

The RTX PRO 6000 is a 600 W card, and a GEMM that keeps the tensor cores busy hits that limit quickly.
When it does, the clock drops from 2430 MHz to ~2130 MHz (at 8192³), and *how far* it drops depends on the kernel.
A short benchmark (a few dozen launches after a warm-up) measures whatever transient the power limiter happens to be in, and whoever runs first gets the boost clock.
I only figured this out after adding NVML sampling (instantaneous power, SM clock, throttle reasons) to the harness: everything was pinned at 600 W, the temperature was fine, and the clock depended on who ran when.

So the final methodology is:
1. **solo steady state**: each contender runs alone for 3 s, and only the last second is measured, so the limiter settles on that kernel's own clock;
2. report **Mcyc** = ms × MHz / 1000, i.e. SM cycles per GEMM, alongside wall time. Cycles are stable across passes even as the clock drifts with temperature, so they tell you what the kernel does independent of what the power limiter does.

Under that methodology the 105% at 8192³ became 98% (in cycles too, so that one really was the clock).
At 4096³, stream-K's lead is real in cycles (0.803 vs 0.845 M cycles per GEMM, i.e. 105%), but it keeps every SM busy through the tail, draws more power per cycle, and so the limiter settles it ~80 MHz lower than cuBLAS (2212 vs 2295 MHz); in wall time that leaves about 1%.
At the power cap's 2130 MHz the peak from above is 410 TFLOP/s, so at 8192³ cuBLAS runs at ~95% of it and we run at ~93%.

# What actually mattered

At the end I re-ran every commit in one harness (same cubit, same GPU, same methodology), and then built the final non-stream-K kernel (v6) again with each change taken out, one at a time.
The generator grew switches for that; with no switches it emits the committed SASS byte-for-byte, and every variant was checked by an offline simulator (and on the GPU against cuBLAS) before being timed.

| change | cost of removing it from v6, 4096³ | same, 8192³ | gain when it went in (vN−1 → vN) |
|---|---|---|---|
| overlapped fragment loads | +11.0% | +11.7% | −6.3% |
| prefetch after the last wait | +12.4% | +12.8% | −10% |
| bookkeeping in the `HMMA` gaps | +11.1% | +11.5% | −10% |

(percent change in cycles; positive is slower)

Some takeaways:

1. **Tiles and the async ring are the big, independent wins.** Together they take 2.43 M cycles down to 1.14 M at 4096³. Everything after that is about the instruction stream.
2. **Overlap, prefetch placement and gap filling are not orthogonal.** Removing any *one* of them costs ~11–13% and lands you at the same ~88% of cuBLAS. Each one removes a different stall from the `HMMA` stream, and the loop only runs at full rate when all three are present. This is also why overlap looked like a 6% win when it went in but costs 11% to remove: at v4 the other two stalls were still there, hiding part of its gain. The order you do things in lies to you about how much each thing was worth.
3. **Stream-K is purely a wave-quantization fix**: big at 2.7 waves, nothing at 10.9.

# The last 2%

TODO

# Footnotes

[^wallclock]: These are wall-clock throughputs. cuBLAS was measured twice in the same job (377 and 373 TFLOP/s at 4096³, 391 and 390 at 8192³) and the reference is the mean, so treat stream-K's lead at 4096³ as "about 1%". The early versions don't draw enough power to hit the 600 W cap and run at the full 2430 MHz, so in cycles they look a bit worse than here (e.g. v1 needs 2.9× cuBLAS's cycles at 4096³, not 2.7×).
[^decimal]: With the numbers respelled in decimal: cubit's disassembler prints hex, like nvdisasm. cubit's parser has always read decimal, but parts of cubit match hex spellings in an instruction's text, and for a kernel assembled without a Mercury stub they then write different metadata. A small patch to cubit respells decimal as hex internally; with it, the decimal and hex versions of every kernel here assemble to byte-identical cubins.
[^smsp]: An SM is physically four copies of the same core around one shared memory system. Each sub-partition has its own warp scheduler and dispatch unit, a 64 KB slice of the register file, 32 integer/FP32 ALU lanes, a tensor core, special-function and load/store units, and an L0 instruction cache; only the L1 cache / shared memory, the L1 instruction cache, the texture units and the RT core are shared by all four (NVIDIA's architecture whitepapers draw it as four identical quadrants). A warp is pinned to one sub-partition for its whole life, and each sub-partition issues at most one instruction per cycle, from one of its warps. Our kernel runs one 8-warp block per SM, so each sub-partition has just two warps to choose from. NVIDIA's [Nsight Compute profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#sm-sub-partitions) has a diagram.
