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
But the kernel is real, it's bit-identical to cuBLAS (the non-split modes are, anyway), and all of the code is [here](https://github.com/makslevental/modal-sass).

# Disclaimer

1. The kernels, the harness, the charts and the first draft of these words came out of a long session with Claude; I steered, reviewed and ran every measurement.
2. All numbers are from one GPU model: an RTX PRO 6000 (Blackwell, `sm_120`, 188 SMs, 600 W). They probably don't transfer to datacenter Blackwell (`sm_100`), which has a completely different tensor core story (`tcgen05`, TMEM, etc.).

# Prologue: why SASS and how do you even write it

When you compile CUDA, `nvcc` lowers it to PTX, which is a virtual ISA: it looks like assembly but it's really an IR, with infinite virtual registers and no scheduling.
Then `ptxas` (closed source) lowers PTX to SASS, which is the real ISA.
`ptxas` is where all the interesting decisions are made: register allocation, instruction scheduling, and (on recent architectures) the **control words**.

Every SASS instruction on Volta and later carries a few bits of scheduling information alongside it.
In disassembled form they look like this:

```
[B---3--:R-:W-:-:S05] FFMA R36, R28, R32, R36 ;
```

| Field | Meaning |
|---|---|
| `B------` | wait until these scoreboards (0–5) are released before issuing |
| `R-` | release a scoreboard once this instruction has *read* its source registers |
| `W-` | release a scoreboard once this instruction's result is *written* (loads, `S2R`, …) |
| `Y` / `-` | yield hint to the warp scheduler |
| `S05` | stall this many cycles (0–15) before this warp's next instruction |

That's it: that's the whole hazard model[^scoreboard].
There's no interlock for fixed-latency instructions; if you say `S01` after an `FFMA` whose result is used by the next instruction you just get the wrong answer.
Not a fault, not a hang, the wrong answer.
So the real reason nobody writes SASS by hand is not that the instructions are weird (they're mostly pretty sane) but that you're on the hook for every one of these words and NVIDIA doesn't document them, nor ship an assembler.

## Step 0a: cubit

Enter [cubit](https://github.com/kacper-daftcode/cubit), a third-party assembler/disassembler for Blackwell SASS.
It does two things that make this project possible:

1. it round-trips: `cubit disassemble --frozen` of an `nvcc` cubin produces text that `cubit asm` reassembles byte-for-byte, control words included;
2. it schedules: if you **omit** the control words, it fills them in itself, using latency tables and a scoreboard model for `sm_120`.

(2) is the big one.
It means I can write a kernel generator in Python that emits plain instructions (`HMMA`, `LDSM`, `LDGSTS`, ...), let cubit do the bookkeeping, and then read cubit's scheduled output (with every control word) to see what actually happened.
That loop (generate, assemble, run, read the frozen schedule, repeat) is the whole methodology of this post.

## Step 0b: Modal

I don't own a Blackwell GPU.
I do own a Modal account; [Modal](https://modal.com) rents GPUs by the second and lets you describe the container in Python:

```python
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .apt_install("curl", "ca-certificates", "build-essential", "pkg-config")
    .run_commands("curl ... https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .add_local_dir(CUBIT_DIR, "/opt/cubit", copy=True, ...)       # the cubit submodule
    .run_commands(". $HOME/.cargo/env && cd /opt/cubit && cargo build --release --locked --bin cubit")
)

@app.function(gpu="RTX-PRO-6000", timeout=600)
def assemble_and_run(kernel: str, sass_text: str, host_args: list[str]) -> str:
    _sh([CUBIT, "asm", "-t", TABLE, "/tmp/kernel.sass", "-o", "/tmp/kernel.cubin"])
    print(_sh([f"/work/{kernel}_host", "/tmp/kernel.cubin", *host_args]))
    return _sh([CUBIT, "disassemble", "-t", TABLE, "--frozen", "/tmp/kernel.cubin"])
```

So `modal run run_sass.py --kernel matmul_bf16` ships the `.sass` file up, assembles it on the box, loads the cubin with the CUDA driver API (`cuModuleLoad`, `cuLaunchKernel`), checks it against cuBLAS, times both, and ships the scheduled SASS back.
No local CUDA install, no local GPU; nothing is built locally at all.

There is one big catch, which I only found out much later: **profiling is disabled on Modal GPUs** (`ncu` fails with `LibraryNotLoaded`, and Modal's docs confirm it's off by default; turning it on means contacting their support, on the Enterprise plan).
So everything below was done with a stopwatch and by reading SASS, with no hardware counters.

## Step 0c: warming up

Two warm-ups before the real thing:

1. `add_const`: compile a trivial CUDA kernel with `nvcc`, disassemble it, change an immediate, reassemble into the same ELF and run. This proves the round trip works.
2. An fp32 matmul written from scratch in SASS, one thread per output element, every control word by hand. It passes, and it runs at a glorious **7.5 TFLOP/s** (about 6% of fp32 peak). It's mostly useful for learning the control words, e.g. that the predicated branch after an `ISETP` needs `S13` in front of it.

# The kernel

`C[M,N] (fp32) = A[M,K] (bf16) · B[N,K]ᵀ (bf16)`, i.e. the `nn.Linear` layout.
The building block is `HMMA.16816.F32.BF16`: one warp-wide tensor core instruction that does a 16×8×16 matrix multiply-accumulate, i.e. 4096 FLOPs.
The fragments it consumes come from shared memory via `LDSM` (`ldmatrix`), which loads 8×8 tiles straight into the register layout the `HMMA` wants.

Peak is easy to compute once you know (from `ptxas`'s own schedules) that each of the four sub-partitions (SMSPs) of an SM can issue one `HMMA.16816` every 16 cycles:

$$
188\ \text{SMs} \times 4\ \text{SMSPs} \times \frac{4096\ \text{FLOPs}}{16\ \text{cycles}} \times 2.43\ \text{GHz} \approx 468\ \text{TFLOP/s}
$$

at the maximum clock.
Keep that number in mind; it will get smaller.

The final kernel is a generator ([`gen_matmul_bf16.py`](https://github.com/makslevental/modal-sass/blob/main/gen_matmul_bf16.py)) that emits about 470 lines of SASS.
It went through 8 versions and then 2 more as a persistent fork; at the end I went back and ablated all of them (more on that [below](#what-actually-mattered)).
Here's the journey, with every number measured in one harness at steady state (each kernel alone for 3 s, stats over the last second), against cuBLAS at the same size (this is the second chart at the top)[^wallclock]:

| step | 4096³ TFLOP/s | vs cuBLAS | 8192³ TFLOP/s | vs cuBLAS |
|---|---|---|---|---|
| v1: first HMMA kernel | 137 | 36.5% | 89 | 22.8% |
| v2: 64×64 warp tiles | 163 | 43.5% | 109 | 27.9% |
| v3: 4-stage `LDGSTS` ring | 293 | 78.2% | 318 | 81.6% |
| v4: overlapped fragment loads | 312 | 83.3% | 333 | 85.3% |
| v5: grouped rasterization | 312 | 83.2% | 335 | 85.7% |
| v6: prefetch after the last wait | 345 | 91.9% | 357 | 91.6% |
| v7: loop bookkeeping in the `HMMA` gaps | 369 | 98.3% | 382 | 97.8% |
| v8: 2 `LDSM`s per gap | 369 | 98.5% | 383 | 98.1% |
| v9: persistent | 367 | 97.9% | 382 | 97.9% |
| v10: stream-K | 379 | **100.9%** | 382 | 98.0% |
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
You commit groups of them with `LDGDEPBAR` and later wait for "all but the newest N groups" with `DEPBAR.LE SB0, N`.
So you allocate a 4-stage ring in 96 KB of dynamic shared memory and keep three tiles in flight while computing on the fourth.

Two nice details:
- copies past the end of K are predicated off but still committed, so the group counting stays uniform and there's no peeled tail loop;
- there's exactly one `DEPBAR` + one `BAR.SYNC` per iteration.

After this the kernel is at ~74% of cuBLAS at *both* sizes, which is the tell that it's no longer memory bound: the remaining problem is the instruction stream itself.

## v4: overlapping fragment loads with math

A k-tile is 32 deep, i.e. two k16 halves.
v3 loads all fragments, then does all `HMMA`s.
v4 keeps two register sets, one per half: the second half's `LDSM`s issue under the first half's `HMMA`s, and the *next tile's* first-half `LDSM`s issue under the second half's `HMMA`s.
−6% cycles.

## v6: the shared scoreboard (prefetch after the last wait)

This is where reading cubit's output started paying off.
cubit puts every `LDSM` on the *same* write scoreboard.
So an `HMMA` that waits for its fragment (`[B-1----]`) waits for **all** outstanding `LDSM`s, including the prefetch for the next tile that I'd helpfully issued just before it.
The prefetch's full latency was being exposed twice per iteration.

The fix is to find the last `HMMA` of the half that waits for a fragment (#25 of 32) and issue the prefetch after it.
Nothing else changes; −10% cycles.

## v7: filling the gaps

Here's what the main loop looked like after v6, straight out of cubit:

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
    [B------:R1:W-:-:S15] @!P1 LDGSTS.E.BYPASS.LTC128B.128 [R11+0x1000], desc[UR4][R22.64+0xc0] ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R148, R72, R118, R148 ;
    [B------:R1:W-:-:S15] @!P1 LDGSTS.E.BYPASS.LTC128B.128 [R11+0x2000], desc[UR4][R24.64+0xc0] ;
    [B---3--:R-:W-:Y:S01] HMMA.16816.F32.BF16 R152, R76, R104, R152 ;
    ...
    [B------:R-:W0:-:S15] LDGDEPBAR ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R168, R76, R112, R168 ;
    [B------:R-:W-:-:S15] IADD3 R10, PT, PT, R7, 0x20, RZ ;
    [B------:R-:W-:Y:S01] HMMA.16816.F32.BF16 R172, R76, R114, R172 ;
```

The bookkeeping is now free; only the `DEPBAR` and the barrier remain outside the `HMMA` stream.
−9.5% cycles, and we're at 97% of cuBLAS.

v8 also puts the prefetch `LDSM`s two per gap. That's worth about half a percent.

A natural question at this point is "why 16? isn't that just cubit being conservative?".
I tried: the tensor pipe interlocks, so any spacing is *correct*, but 12 ties 16 and 8/4/2 are 1–3% slower.
Issuing sooner just moves the wait into the pipe.

## v9 and v10: persistent and stream-K

v9 forks the kernel into a persistent one: launch one CTA per SM (188) and have each loop over tiles `c, c + 188, ...` in the same raster order, issuing the next tile's prologue loads while storing the current tile's C.
At steady state it does... nothing (see [below](#measuring-is-hard)).

Stream-K ([Osama et al.](https://arxiv.org/abs/2301.03598)) is what actually matters at 4096³.
With 128×256 tiles, 4096³ is 32 × 16 = 512 tiles, which is 2.72 waves on 188 SMs: in the last wave 52 SMs sit idle while 136 finish their third tile.
Stream-K takes the k-iterations of the last `T mod P` tiles and splits them evenly over all CTAs; a CTA whose range covers the later part of a tile writes its fp32 partial to a workspace and raises a flag, and the CTA holding that tile's start waits on the flags and adds the partials (in a fixed order, so the result is deterministic).
The host precomputes the split as a table so the kernel needs no integer division.

−7.5% cycles at 4096³ (the ideal is ~9%), which is what takes us past cuBLAS.
At 8192³ (2048 tiles = 10.9 waves) the tail is small and stream-K gains ~0.2%.

Is that fair? cuBLAS's best kernels (more on what they are below) use the same 128×256 tiles with no K split, and when I asked `cublasLt` for its top algorithms with a big workspace, the only fix it offered for the uneven last wave was split-K 2 or 3, which was 9–16% *slower*.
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
Also, two of my "optimizations" (grouped rasterization's 3% and the persistent kernel's 3.3%, both measured with short runs) evaporated entirely.
At the power cap's 2130 MHz the peak from above is 410 TFLOP/s, so at 8192³ cuBLAS runs at ~95% of it and we run at ~93%.

# What actually mattered

At the end I re-ran every commit in one harness (same cubit, same GPU, same methodology), and then built the final kernel (v8) again with each change taken out, one at a time.
The generator grew switches for that; with no switches it emits the committed SASS byte-for-byte, and every variant was checked by an offline simulator (and on the GPU against cuBLAS) before being timed.

| removed from v8 | 4096³ | 8192³ | what adding it gained, in order |
|---|---|---|---|
| overlapped fragment loads | +11.0% | +11.7% | −6.3% |
| prefetch after the last wait | +12.4% | +12.8% | −10% |
| bookkeeping in the `HMMA` gaps | +11.1% | +11.5% | −9.6% |
| 2 `LDSM`s per gap | +0.8% | +1.0% | −0.5% |
| the 4th ring stage (i.e., 3 stages) | −0.2% | +0.1% | |

(percent change in cycles; positive is slower)

Some takeaways:

1. **Tiles and the async ring are the big, independent wins.** Together they take 2.43 M cycles down to 1.14 M at 4096³. Everything after that is about the instruction stream.
2. **Overlap, prefetch placement and gap filling are not orthogonal.** Removing any *one* of them costs ~11–13% and lands you at the same ~88% of cuBLAS. Each one removes a different stall from the `HMMA` stream, and the loop only runs at full rate when all three are present. This is also why overlap looked like a 6% win when it went in but costs 11% to remove: at v4 the other two stalls were still there, hiding part of its gain. The order you do things in lies to you about how much each thing was worth.
3. **Grouped rasterization does nothing** at steady state on this card, at any step, at either size. **Neither does the persistent loop**, nor the fourth pipeline stage (3 stages is just as fast and frees 24 KB of shared memory).
4. **Stream-K is purely a wave-quantization fix**: big at 2.7 waves, nothing at 10.9.

# The last 2%

cuBLAS doesn't ship a native `sm_120` kernel for this; `cuobjdump` on `libcublasLt` finds nothing.
What it runs is `cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_tn_align8` (the `256x128` version at 8192³), an *Ampere* CUTLASS kernel JIT-compiled from PTX at load time, which I captured with CUPTI's module-loaded callback.
It's the same design as ours: `mma.16816`, `LDGSTS` ring, `LDSM`, 32-deep k-tiles, 8 warps of 64×64.

Sweeping K at fixed M = N = 4096 and fitting cycles per wave = fixed + slope × k-tiles:

| | fixed (per wave) | cycles per k-tile | vs 2048 (1 `HMMA` / 16 cycles / SMSP) |
|---|---|---|---|
| ours | 17.9k | 2129 | 96.2% |
| cuBLAS | 16.1k | 2086 | 98.2% |

So most of the gap is in the main loop's steady-state rate, 43 cycles per k-tile.
Diffing the two loops gives a nice list of suspects: cuBLAS spaces `HMMA`s at 11 cycles (vs our 16), spreads its `LDSM`s over 5 scoreboards (vs our 1), walks the `HMMA`s in serpentine order with `.reuse` on the shared operand, puts its barrier after `HMMA` 9 rather than between the halves, and uses 3 stages.
I tried every one of them, and every one measured **exactly the same as before**, within noise[^reuse].
Without hardware counters I don't know where the last 2% is, and I've run out of things that don't need a profiler to find.

# Footnotes

[^scoreboard]: Fixed-latency instructions (ALU ops) are covered by the stall count; variable-latency ones (memory, `S2R`, ...) by the six scoreboards. A load sets `W2`, the consumer waits on `B--2---`. Some units do interlock (the tensor pipe, for one), but for ordinary ALU results the stall count is the only thing standing between you and stale registers.
[^wallclock]: These are wall-clock throughputs. cuBLAS was measured twice in the same job (377 and 373 TFLOP/s at 4096³, 391 and 390 at 8192³) and the reference is the mean, so treat stream-K's lead at 4096³ as "about 1%". The early versions don't draw enough power to hit the 600 W cap and run at the full 2430 MHz, so in cycles they look a bit worse than here (e.g. v1 needs 2.9× cuBLAS's cycles at 4096³, not 2.7×).
[^reuse]: The `.reuse` test is weak: cubit only keeps reuse marks on an instruction whose stall is 1–2 with yield set, so with our 16-cycle spacing a `NOP` or filler always sits between the marked `HMMA` and the one that would use the cached operand. Testing it properly would mean `S11` spacing *with* reuse, which cubit currently drops.
