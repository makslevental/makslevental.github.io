---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: "Scoreboards: how NVIDIA GPUs wait for memory, and allocating them optimally"
tags: [gpu, nvidia, sass, performance, compilers]
measure: 920px
---

**TL;DR**: On NVIDIA GPUs the compiler, not the hardware, decides which instruction waits for which memory load, by assigning each load to one of six per-warp counters called scoreboards.
We took the instruction stream of a hand-written SASS GEMM, held it fixed (no instruction moved), and re-assigned the scoreboards with an exact allocator.
On the order that is 12.5–12.7% slower than our best kernel because a prefetch sits in the wrong place, this recovers about two thirds of the gap (87.0% to 93.4–93.5% of cuBLAS at 4096³, 87.0% to 93.6–93.7% at 8192³), but not all of it; on our best order nothing changes (all allocators within noise at 97.7–98.2%).
Most of the recovery comes from deleting redundant waits, not from the assignment itself.
A greedy allocator found what was optimal under our first cost model, but the hardware disagreed with that model in one place; we tested why, found the explanation we first guessed was wrong, refined the model, and the refined model's optimum (a different assignment of the same instructions) is a further 1.0–1.1% faster on hardware (94.3% and 94.8% of cuBLAS), about half of what the model predicted.
`ptxas`-style round-robin assignment, as we read it, lands at 88.3–88.6%.
<!--more-->

<img style="display:block; margin:auto;" src="{{ "/images/scoreboarding/allocators.svg" | absolute_url }}">

Percentages are cuBLAS cycles divided by ours, i.e. throughput at equal clock.
The dots are two instruction orders (the final kernel from [the previous post]({% post_url 2026-12-23-beating-cublas-by-being-sassy %}), and the same kernel with its prefetch placed badly), each assembled with up to six different scoreboard assignments (the last, greedy under a refined model, exists only for the badly placed order: on the final order it produces the same kernel as greedy, so its filled dot repeats greedy's).
The CUDA twin is a `ptxas`-compiled kernel with a simpler software pipeline; it is there to show what `ptxas` emits, not as a verdict on allocation (see [below](#how-ptxas-does-it)).

# Disclaimer

1. The allocator, the harness, the charts and the first draft of these words came out of a long session with Claude; I steered, reviewed and ran every measurement.
2. All numbers are from one GPU model: an RTX PRO 6000 (Blackwell, `sm_120`). They probably don't transfer to datacenter Blackwell (`sm_100`) or to anything else without being re-measured. Profiling (Nsight Compute) is disabled on the rented machines we used, so there are no hardware counters anywhere in this post; everything is cycles from timing the kernels.

# Why scoreboards exist

Some instructions take a fixed, known number of cycles: an integer add, a move, a compare.
Others don't: a load from shared or global memory, a read of a special register, a transcendental.
Their latency depends on cache state, bank conflicts, queueing in the load/store unit, and so on.

A CPU deals with this in hardware: it renames registers, tracks which ones are pending, and holds back a dependent instruction until its inputs are ready.
NVIDIA's GPUs moved most of that bookkeeping into the compiler, because the hardware to do it for thousands of resident warps is expensive and the compiler can usually work it out statically.
Every SASS instruction carries a few bits of scheduling information, its **control word**, that `ptxas` fills in:

- for fixed-latency results there is no interlock at all. The producer says how many cycles the warp must **stall** before issuing anything else (the `S` field), and the compiler makes sure that is enough for the next consumer. If it isn't, the consumer silently reads the old register value;
- for variable-latency results the producer is attached to one of six per-warp **scoreboards**, and a consumer says which scoreboards it must wait for before issuing. Which scoreboard each load uses, and which instruction waits for which, are decisions the compiler makes.

A brief history, from public reverse engineering: control information has been explicit in the instruction stream since Kepler and Maxwell (the [maxas control-code notes](https://github.com/NervanaSystems/maxas/wiki/Control-Codes) document it for Maxwell), and since Volta it is attached to every instruction ([Jia et al.](https://arxiv.org/abs/1804.06826) describe the Volta encoding).

The consequence for us is that the *assignment* of scoreboards to loads is a compiler decision with a performance cost, and a bad assignment is not a bug: it still produces correct code, only slower.
That makes it a clean optimisation problem, and this post is about solving it.

# The mechanism

Here is a control word, from our kernel, in the notation `cubit` (see [the previous post]({% post_url 2026-12-23-beating-cublas-by-being-sassy %})) uses:

```
[B-1----:R-:W-:Y:S01] HMMA.16816.F32.BF16 R120, R56, R88, R120 ;
```

- `S01` is the **stall count**: cycles to wait after issuing this instruction (0 to 15).
- `Y` is the **yield** flag, which lets the scheduler switch to another warp after this instruction; it doesn't matter for this post.
- `W` is the **write barrier**: the scoreboard (`W-` means none) that is released when the instruction's result has been written to its destination registers.
- `R` is the **read barrier**: the scoreboard that is released when the instruction has finished reading its source registers (`R-`: none).
- `B` is the **wait mask**: one position per scoreboard, SB0 to SB5, `1` here meaning "do not issue until scoreboard 1 is released". The leading `B-1----` is "wait for SB1".

(The disassembly also marks operands that use the register reuse cache with `.reuse`; it doesn't matter for this post.)

## W and R

`W` is for the read-after-write hazard: an `LDSM` loads registers, and the first `HMMA` that reads them waits for its `W` scoreboard.
`R` is for the write-after-read hazard, which people forget about because the load has "already been issued".
A load reads its address registers some time after issue, not at issue.
If the next instruction overwrites one of those registers, it has to wait for the read to happen.
Here is a real pair from the loop, an asynchronous copy and the pointer update that follows it:

```
344  [B------:R1:W-:-:S15] @!P1 LDGSTS.E.BYPASS.LTC128B.128 [R11], desc[UR4][R20.64+192] ;
...
371  [B-1----:R-:W-:-:S04] IMAD.WIDE R20, R8, 1, R20 ;
```

The `LDGSTS` reads `R20:R21` (the 64-bit global address), and arms a read barrier on SB1 (`R1`).
The `IMAD.WIDE` at 371 advances that address, so it waits on SB1 (`B-1`) before it overwrites `R20`.
The epilogue has the same shape with a store: eight `STG.E.64` instructions each arm `R1`, and the `IMAD.WIDE` that advances the output pointer waits on SB1 once for all of them:

```
409  [B------:R1:W-:Y:S02] STG.E.64 desc[UR4][R18.64+224], R148 ;
410  [B-1----:R-:W-:-:S05] IMAD.WIDE R18, R1, 32, R18 ;
```

## A scoreboard is a counter

Each scoreboard is a small counter per warp, not a flag.
Issuing an instruction that names it increments it; the matching release (the result written, or the sources read) decrements it; a consumer that waits on it stalls until it is zero.
So three loads that share a scoreboard, followed by a consumer of the first one only:

```
325  [B------:R1:W2:Y:S04] LDSM.16.M88.4 R56, [R13] ;          // counter SB2 = 1
326  [B------:R1:W2:Y:S04] LDSM.16.M88.4 R60, [R13+1024] ;     // SB2 = 2
327  [B------:R1:W2:Y:S04] LDSM.16.M88.4 R64, [R13+2048] ;     // SB2 = 3
     ...
254  [B--2---:R-:W-:Y:S01] HMMA.16816.F32.BF16 R120, R56, R88, R120 ;   // stalls until SB2 = 0
```

The `HMMA` only needs `R56`, but the counter does not remember which load is which, so it waits until all three have landed.
That is the whole source of the allocation problem: **sharing a scoreboard is free in bits and costs time**.

(Those lines are real ones from the greedy allocator's version of our kernel, from different places in the loop body; the `HMMA` at 254 is reached on the next trip around the loop, by which time the three loads have long landed, so this particular wait costs nothing. Its cost appears when the loads on the counter are young.)

## DEPBAR.LE and the copy ring

The asynchronous copies (`LDGSTS`, what PTX calls `cp.async`) use scoreboard 0 differently.
`LDGDEPBAR` commits all the `LDGSTS` issued since the last commit as one **group** (it has a write barrier on SB0), and then

```
317  [B------:R-:W-:-:S04] DEPBAR.LE SB0, 1 ;
```

waits until the SB0 counter is at most 1, i.e. all but the newest group have landed.
That is how a multi-stage copy ring knows that the oldest tile is in shared memory while the newer ones are still in flight.
It only works as "the oldest groups are the ones that finished" if groups complete in order, which is what the compiler relies on here.
SB0 is reserved for this copy group, as in cubit's configuration, and the allocators below only assign SB1 to SB5.

## The trick ptxas uses and we don't

One more thing the counter semantics allow: if two loads complete in order and a consumer waits for the later one, then the earlier one is done too, so the earlier one doesn't need a barrier of its own.
This is the first `LDSM` of the main loop in cuBLAS's 128×256 kernel[^cublas]:

```
6272 [B------:R-:W-:Y:S01] LDSM.16.M88.4 R164, [R2+UR5] ;
...
6400 [B------:R-:W1:Y:S01] LDSM.16.M88.4 R168, [R0+UR4] ;
```

The first has no `W` barrier at all.
Nothing waits for it directly; the wait on SB1 that covers the second one (and `LDSM`s complete in order) covers it too.
Our allocators do not do this: every producer that cubit gave a barrier keeps one, and the allocator's job is only to choose which.
It is an extra degree of freedom that we leave on the table, and I will come back to it in the discussion.

# The allocation problem

We have five scoreboards (SB1 to SB5), and inside the main loop a few dozen events that need one: every `LDSM` result (`W`), the read barriers of every `LDSM` and `LDGSTS` whose address registers get rewritten (`R`), and so on.
Events that share a scoreboard create **false dependencies**: a wait for event A also waits for B.

The obvious analogy is register allocation. Events are live ranges (from the producer until the first wait that needs them), scoreboards are the colours, and sharing a colour between two live ranges is a conflict.
The analogy breaks in three places that matter:

1. **The cost is time, not spills.** There is always a valid colouring, because sharing is always legal. Sharing costs cycles, and how many depends on the instruction schedule.
2. **It depends on when each event lands.** A wait on a shared scoreboard is expensive only if something else on it was issued recently, so that its latency has not elapsed. Two events on one scoreboard that are far apart in the instruction stream cost nothing. Whether they are "far apart" is a statement about time, which means about latencies.
3. **The loop back-edge carries events into the next iteration.** The prefetch `LDSM`s at the bottom of the loop are consumed by `HMMA`s at the top of the next trip, so a decision at the bottom changes the cost at the top.

## What we run it on

The instruction order stays fixed; only the scoreboard fields change.
We use two orders, both from the generator behind [the previous post]({% post_url 2026-12-23-beating-cublas-by-being-sassy %}):

- **v6**: the final kernel, with the prefetch of the next tile's fragments issued after the last wait in the half-tile;
- **v6 − prefetch placement**: v6 built with the generator's existing leave-one-out switch that moves the prefetch `LDSM`s to the start of each half-tile, as one block. Everything else is identical. This is the placement mistake the previous post's v5 step fixed, reintroduced on purpose; with cubit's own control words it costs 12.5% in cycles at 4096³ and 12.7% at 8192³ in the runs below.

The question is how much of that 12% a better allocation can win back, and how close cubit and `ptxas` get to it.
The tables below call the second order **pe** (prefetch early).

The assignments we compare:

- **cubit (as emitted)**: cubit's own control words, untouched;
- **cubit's assignment, minimal waits**: cubit's scoreboard choice for every producer, but with the wait masks re-derived from scratch by our dataflow, so they contain only waits that are needed;
- **ptxas-style round-robin**: our reading of what `ptxas` does (next section);
- **greedy** and **exact**: ours, optimising the cost model of the next section;
- **greedy2**: greedy again, under the refined model of [where the model is wrong](#where-the-model-is-wrong). It exists only for pe, because on v6 it produces the same assignment as greedy.

# How ptxas does it

We can read `ptxas`'s output but not its source, so "how it does it" means "what is in the SASS".
This is the main loop of the cuBLAS kernel `cutlass_80_tensorop_s16816gemm_bf16_128x256_32x3_tn_align8` (the one cuBLAS picks at 4096³), abridged; the control words are decoded from the raw encoding.

```
6256 [B--2---:R-:W-:Y:S01] HMMA.16816.F32.BF16 R4, R132, R136, R4 ;
6272 [B------:R-:W-:Y:S01] LDSM.16.M88.4 R164, [R2+UR5] ;
6400 [B------:R-:W1:Y:S01] LDSM.16.M88.4 R168, [R0+UR4] ;
6512 [B------:R-:W2:Y:S01] LDSM.16.M88.4 R172, [R0+UR4+3072] ;
6592 [B------:R-:W3:Y:S01] LDSM.16.M88.4 R176, [R0+UR4+6144] ;
6656 [B------:R-:W4:Y:S01] LDSM.16.M88.4 R180, [R0+UR4+9216] ;
6688 [B------:R-:W5:Y:S06] LDSM.16.M88.4 R184, [R2+UR5+3072] ;
6720 [B------:R-:W5:Y:S04] LDSM.16.M88.4 R188, [R2+UR5+6144] ;
6736 [B------:R-:W5:Y:S01] LDSM.16.M88.4 R192, [R2+UR5+9216] ;
6832 [B------:R1:W-:Y:S04] @P1 LDGSTS.E.BYPASS.LTC128B.128 [R219], [R202.64+UR24] ;
6928 [B-1----:R-:W-:Y:S02] IADD.64 R218, R204, UR20 ;
7040 [B--2---:R-:W-:-:S03] IADD.64 R202, R212, UR18 ;
7088 [B------:R-:W0:Y:S01] LDGDEPBAR ;
7200 [B---3--:R-:W-:Y:S02] IADD.64 R204, R218, UR16 ;
7216 [B------:R-:W-:-:S04] DEPBAR.LE SB0, 1 ;
7232 [B------:R-:W-:Y:S04] BAR.SYNC.DEFER_BLOCKING 0 ;
   ... 24 HMMAs ...
7712 [B----4-:R-:W-:Y:S11] HMMA.16816.F32.BF16 R28, R164, R180, R28 ;
7744 [B-----5:R-:W-:Y:S11] HMMA.16816.F32.BF16 R36, R184, R182, R36 ;
   ... 
8000 [B------:R1:W2:Y:S04] LDSM.16.M88.4 R132, [R213] ;
   (next iteration's fragments: W2, W4, W3, W1, W2, W4, W3, W1)
```

What we can read off it:

- the first `LDSM` has no write barrier, as above; the other seven in the head batch get `W1`, `W2`, `W3`, `W4`, `W5`, `W5`, `W5`: a rotation over the five scoreboards, with the last three sharing one;
- the next iteration's prefetch, in the middle of the loop, rotates `W2, W4, W3, W1` twice;
- SB1 carries both `LDSM` results (`W1`) and `LDGSTS` read barriers (`R1`), and the copy reads use SB1, SB2 and SB3, so scoreboards are shared between the two kinds of use;
- as far as we can tell the waits are mostly not on the `HMMA`s that need the data: they sit on cheap integer instructions (`6928`, `7040`, `7200`) well ahead of them, and only three `HMMA`s in the loop carry a wait at all;
- all five of SB1 to SB5 are in use.

We also compiled our own CUDA kernel with the same tile and ring design (the **CUDA twin**) and read `ptxas`'s choices in the main loop:

```
LDSM  W1: 2   W3: 2   W4: 2   W5: 1     (7 of the 16 LDSMs; rotation 1,3,4,5,1,3,4)
LDGSTS R2: 3   R1: 1                    (SB2 is held by LDGSTS read barriers)
HMMA waits: SB1 x2, SB3 x2, SB4 x2, SB5 x1    (7 in the loop)
LDGDEPBAR W0                            (the copy group)
```

The twin is not a controlled comparison: it has a simpler software pipeline than our hand-scheduled kernel (the barrier sits at the top of the iteration, there is no cross-iteration fragment prefetch, the `LDGSTS`s are issued back to back), and `ptxas` is free to reorder everything.
Its 84.0–84.3% of cuBLAS is therefore not a statement about scoreboard allocation.
We use it only to see the pattern, and the pattern is: several loads rotate over the scoreboards, and every one of the six scoreboards is used.

**ptxas-style round-robin** (what the figure calls `ptxas-emu`) is our reading of that: in the main loop, the `LDSM` write barriers are dealt round-robin over SB1 to SB5 in issue order, and everything else is left as cubit has it.
It is a coarse reading.
The twin and cuBLAS agree with each other on the rotation but not on the details: `ptxas` leaves 9 of 16 `LDSM`s without a barrier in the twin and 1 of 16 in cuBLAS, and in the twin it keeps SB2 for the copy reads, while in cuBLAS the copy reads share SB1 to SB3 with `LDSM` results. Our emulation gives every `LDSM` a barrier and skips nothing.
The twin is the check on the emulation, and what it checks is the shape of the policy, not the exact assignment; what we measure under that name is "round-robin", and not necessarily what `ptxas` would do to our instruction order.

# How cubit does it

[cubit](https://github.com/kacper-daftcode/cubit) assigns scoreboards by interval colouring: every event gets the lowest scoreboard that is free over the event's flight (the function is `reallocate_barriers`).
We run it with `CUBIT_SYNC_CLASSES=1` and `CUBIT_WAIT_POLICY=1`.
The second is a bundle: among other things it switches on `CUBIT_SB_SHARE`, so that an event that finds no free scoreboard shares one (scoreboards are counters) instead of forcing a drain.
Under that configuration almost all the `LDSM`s of our loop land on SB1: 16 of 16 in the pe order and 13 of 16 in v6.

That is correct, and it is not what `ptxas` does. cubit has more opt-in patches that change the colouring policy, all off by default and all off in our runs; in one line each:

- `CUBIT_SB_KIND`: choose a scoreboard by the kind of use, so read barriers stay off the scoreboards where global loads fly;
- `CUBIT_SB_APART`: a write-barrier use does not share a scoreboard with a read barrier still pending over its flight;
- `CUBIT_SB_NEAR`: in a loop that holds a copy word, a near result (a constant load, say) and the copy's read barrier each get a scoreboard to themselves;
- `CUBIT_SB_DEALIAS`: re-colour overlapping short and shared-memory write-barrier uses before the waits are placed.

None of them looks at the cost of a wait as a function of time.
They are rules about kinds of events, added for particular kernels.

# A better allocator

## The model

We want a cost to minimise, so we simulate a single warp, in order, with a table of estimated latencies:

- an instruction issues at the maximum of (the previous issue time plus the previous stall count) and (the release time of every scoreboard it waits for);
- an event lands at its issue time plus the latency of its class (an `LDSM` result at 32 cycles, `LDGSTS` source reads at 12, a few more in the footnote[^lat]);
- a scoreboard is released when everything in flight on it has landed (the counter semantics above).

That is the **first model**. The **refined model**, which we only arrived at after the hardware disagreed with the first one, adds one thing: `LDSM`s go through a per-warp shared-memory pipe with an initiation interval, so a batch of `LDSM`s issued back to back is serviced one every II cycles (II = 8) and the last of eight lands much later than the first (the result latency becomes 34 cycles, counted from when the `LDSM` is serviced, not when it issues). Both are in [where the model is wrong](#where-the-model-is-wrong), with the measurements that motivate the change.

The objective is the steady-state number of cycles for one trip around the main loop.
That is what the "modelled loop cycles" columns report, one column per model.
The limits, plainly: one warp, no dual-warp interleaving, no pipe interlocks except the `LDSM` pipe above, no queueing in the load/store unit for anything else, latencies that are estimates and not measurements (two of them were fit to a microbenchmark, see below).
We know the first model is wrong in one place and I come back to it in [where the model is wrong](#where-the-model-is-wrong).

The dataflow that turns an assignment into wait masks is the first piece (it is a forward may-analysis over the control-flow graph, with the back edge, tracking which events are in flight at each instruction):

```python
def _conflicts(e, defs, uses):
    # a W event conflicts with any reader or writer of its registers (RAW, WAW);
    # an R event conflicts with any writer of them (WAR)
    return bool(e.regs & (defs | uses)) if e.kind == "W" else bool(e.regs & defs)

...
    while work:
        i = work.pop(0)
        s = inflow[i]                       # events possibly in flight on entry to i
        d, u = def_use[i]
        need = {assign[e.id] for e in s if _conflicts(e, d, u)}   # i waits on these scoreboards
        out_w[i] = need
        # a wait drains everything on those scoreboards, not just the event it needed
        nxt = frozenset(e for e in s if assign[e.id] not in need) | frozenset(made.get(i, []))
        for j in succ[i]:
            ...
```

The last two lines are the false dependency, in code: after waiting on scoreboard 2 for one event, every event on scoreboard 2 is out of flight.

A wait is *needed* only when the instruction conflicts with an in-flight event, and a wait is *costly* if the issue time it forces is later than the landing of the events the instruction actually needed.
The "costly false waits" column counts those.

## Greedy and exact

**Greedy** takes the events of the loop in issue order and puts each on whichever scoreboard gives the lowest modelled loop cycles, with every event not yet assigned held on a private scoreboard of its own (which can only make the loop faster than reality: sharing never removes a wait).
Ties break toward the lowest scoreboard number; there is no cleverness about packing.

**Exact** is a branch-and-bound over the same events and colours.
The bound is the same trick: the cost with every unassigned event private is a lower bound for any completion, since sharing only adds waits.
Symmetry is broken by letting an event open only the lowest unused scoreboard, since scoreboards are interchangeable.
It starts from greedy's answer as the incumbent:

```python
def dfs(n, part, used):
    if best <= ideal or timed_out:      # ideal = every event on a private scoreboard
        return
    if n == len(order):
        ...                             # complete assignment: keep it if it beats the incumbent
    e = order[n]
    for s in SBS[:min(used + 1, len(SBS))]:     # symmetry: open at most one new scoreboard
        part[e.id] = s
        if cost(part) < best:           # cost() leaves the rest private: a valid lower bound
            dfs(n + 1, part, max(used, s))
        del part[e.id]
```

Under the first model, on both orders greedy's answer already equals the private-scoreboard lower bound (1027 modelled cycles per loop for v6, 1105 for pe), so the search closes immediately: **0 branch-and-bound nodes**, about 0.5 s (v6) and 0.7 s (pe), most of that being greedy and the dataflow.
So `exact` is optimal under that model, and the proof is the bound, not a search that found it.
We checked the search itself against brute force on a small synthetic case only; on our kernels it never had anything to do.
The same is true under the refined model (greedy2 reaches the bound for pe, 0 nodes), which is why this post says "greedy" more than "exact".

# Getting it right

A missing wait is silent. The kernel runs, and the wrong register contents are read, sometimes, depending on how long the load took.
Passing on one run proves almost nothing.
So there are three gates, and every kernel in the tables passes all of them.

1. **cubit's verifier.** We assemble each rewritten kernel with cubit's hazard checking on (`CUBIT_VERIFY=1`, `CUBIT_VERIFY_FLOW=1`) and require that it has no hazard that cubit's own schedule of the same kernel does not have. (cubit's "recycle-stale" warning is excluded on purpose: reusing a scoreboard before it has been waited is legal sharing under counter semantics, which is exactly what the allocators do.)
2. **The output is bit-identical to cuBLAS** at 1024³, 4096³ and 8192³, for all 12 kernels (11 SASS variants and the twin). Not "close": identical.
3. **A negative test per allocator.** For each rewritten kernel we delete the first scoreboard wait in the main loop (the one on the first `HMMA`) and require that the verifier then reports hazards. Here is the start of what it says for cubit's assignment on pe:

```
WARN [matmul_bf16] HAZ RAW @4064 HMMA.16816.F32.BF16 R120, R56, R88, R120 reads R56 <- 3776 LDSM (wb1, NOT waited)
WARN [matmul_bf16] HAZ RAW @4064 HMMA.16816.F32.BF16 R120, R56, R88, R120 reads R57 <- 3776 LDSM (wb1, NOT waited)
WARN [matmul_bf16] HAZ RAW @4064 HMMA.16816.F32.BF16 R120, R56, R88, R120 reads R58 <- 3776 LDSM (wb1, NOT waited)
...
```

The warning count, one line per register read without its wait, is 306 for pe on cubit's assignment, 234 on round-robin and 192 on greedy, exact and greedy2; for v6 it is 192, 192, 144 and 144.
Every allocator's kernel is flagged, which is the point: the gate can see the class of bug it is there for.

The row "cubit's assignment, minimal waits" has a second job: the scoreboards are cubit's own, so the only thing that differs from cubit's output is that the wait masks were re-derived by our dataflow.
That it passes all three gates is the check that our emitter is faithful.

# Results

The tables have one row per assignment, per order, and the cuBLAS and CUDA twin rows for reference.
Each kernel runs alone for 3 s, with stats over the last second, 2 passes, as in the previous post.
SM clocks varied between 2152 and 2422 MHz across this run (8192³ ran at 2152–2265 MHz), so the metric is **Mcyc** (ms × MHz / 1000) and "% of cuBLAS" is cuBLAS cycles over ours.
Wall-clock % is cuBLAS ms over ours, from the mean of the two passes; it is contaminated by the clock and is there only to show that.
There are two "modelled loop cycles" columns, one per model above; "waits" is the number of nonzero wait masks per loop iteration; "false waits" is `count (cycles)` of costly false waits under the refined model.
The `†` rows (cubit as emitted) are not in the allocator report: they come from simulating the wait masks as written in cubit's output, 33 nonzero masks per iteration for v6 and 53 for pe, many of them repeats, and the figure in the false-waits column is the total issue delay caused by waits (120 cycles for pe in the refined model: two 60-cycle stalls; 60 in the first), not the "excess" metric the others use.
SBs is how many of SB1 to SB5 the loop uses.
greedy and exact are the same SASS as in the first run of this experiment; greedy2 is new.
Its v6 row is omitted because it is the same kernel as v6 greedy.

### 4096×4096×4096

| order | assignment | Mcyc | % of cuBLAS (cycles) | % (wall) | loop cycles, first model | loop cycles, refined model | waits | false waits | SBs |
|---|---|---|---|---|---|---|---|---|---|
| | cuBLAS | 0.847 | 100.0% | 100.0% | | | | | |
| v6 | cubit (as emitted) | 0.866 | 97.9% | 98.2% | 1027† | 1027† | 33 | 0† | 5 |
| v6 | cubit's assignment, minimal waits | 0.865 | 97.9% | 98.2% | 1027 | 1027 | 8 | 0 | 5 |
| v6 | ptxas-style round-robin | 0.866 | 97.8% | 98.0% | 1027 | 1027 | 9 | 0 | 5 |
| v6 | greedy | 0.866 | 97.8% | 98.1% | 1027 | 1027 | 4 | 0 | 2 |
| v6 | exact | 0.867 | 97.7% | 98.1% | 1027 | 1027 | 4 | 0 | 2 |
| pe | cubit (as emitted) | 0.974 | 87.0% | 89.6% | 1165† | 1225† | 53 | 120† | 5 |
| pe | cubit's assignment, minimal waits | 0.922 | 91.9% | 94.1% | 1135 | 1165 | 4 | 1 (60) | 5 |
| pe | ptxas-style round-robin | 0.959 | 88.3% | 91.0% | 1153 | 1201 | 6 | 2 (96) | 5 |
| pe | greedy | 0.907 | 93.4% | 95.5% | 1105 | 1133 | 3 | 1 (28) | 2 |
| pe | exact | 0.906 | 93.5% | 95.5% | 1105 | 1133 | 3 | 1 (28) | 2 |
| pe | greedy2 (refined model) | 0.898 | 94.3% | 96.0% | 1105 | 1105 | 4 | 0 | 3 |
| | CUDA twin (ptxas) | 1.005 | 84.3% | 86.9% | | | | | |

### 8192×8192×8192

| order | assignment | Mcyc | % of cuBLAS (cycles) | % (wall) | loop cycles, first model | loop cycles, refined model | waits | false waits | SBs |
|---|---|---|---|---|---|---|---|---|---|
| | cuBLAS | 6.008 | 100.0% | 100.0% | | | | | |
| v6 | cubit (as emitted) | 6.126 | 98.1% | 97.9% | 1027† | 1027† | 33 | 0† | 5 |
| v6 | cubit's assignment, minimal waits | 6.123 | 98.1% | 97.9% | 1027 | 1027 | 8 | 0 | 5 |
| v6 | ptxas-style round-robin | 6.117 | 98.2% | 97.9% | 1027 | 1027 | 9 | 0 | 5 |
| v6 | greedy | 6.117 | 98.2% | 98.0% | 1027 | 1027 | 4 | 0 | 2 |
| v6 | exact | 6.120 | 98.2% | 98.0% | 1027 | 1027 | 4 | 0 | 2 |
| pe | cubit (as emitted) | 6.905 | 87.0% | 90.8% | 1165† | 1225† | 53 | 120† | 5 |
| pe | cubit's assignment, minimal waits | 6.533 | 92.0% | 94.1% | 1135 | 1165 | 4 | 1 (60) | 5 |
| pe | ptxas-style round-robin | 6.785 | 88.6% | 91.8% | 1153 | 1201 | 6 | 2 (96) | 5 |
| pe | greedy | 6.411 | 93.7% | 95.0% | 1105 | 1133 | 3 | 1 (28) | 2 |
| pe | exact | 6.419 | 93.6% | 95.1% | 1105 | 1133 | 3 | 1 (28) | 2 |
| pe | greedy2 (refined model) | 6.340 | 94.8% | 95.9% | 1105 | 1105 | 4 | 0 | 3 |
| | CUDA twin (ptxas) | 7.155 | 84.0% | 88.1% | | | | | |

What the tables say:

1. **On v6 nothing matters.** All five assignments are within 97.7–98.2% of cuBLAS (0.865–0.867 Mcyc at 4096³, 6.117–6.126 at 8192³), and both models predict exactly that: 1027 cycles per iteration for every one of them. When the prefetch is placed well there are no costly false waits to remove, whatever the assignment. This meets the success criterion we set before measuring ("no allocator is slower than cubit's"), within noise.
2. **On pe the assignment matters, and the exact allocator is best of the first five.** Relative to cubit as emitted it takes 0.974 to 0.906 Mcyc at 4096³ (−7.0%) and 6.905 to 6.419 at 8192³ (−7.0%). Against the v6 kernel as cubit emits it, the same instructions in the right order, that closes about 63% (4096³) and 62% (8192³) of the gap. Most of it, not all: 93.5–93.6% versus v6's ~98%, so allocation alone does not buy back the prefetch placement.
3. **`exact` equals `greedy`.** Same modelled cycles on both orders under either model (1027, 1105 in the first; 1027, 1133 in the refined one) and the same measured cycles within noise (0.907/0.906 and 6.411/6.419). The exact search buys nothing over the greedy pass here, because greedy already reaches the bound under the model it was run on.
4. **The round-robin policy is not optimal on pe.** 1153 modelled cycles (1201 refined) against 1105, and 88.3–88.6% of cuBLAS, barely better than cubit as emitted. Rotating loads over the scoreboards is not the same as separating the ones that matter.
5. **Most of the recovery over cubit as emitted comes from the waits, not the assignment.** Compare the two cubit rows on pe: the same scoreboards, 53 wait masks against 4, 87.0% against 91.9–92.0%. Changing the assignment as well takes it from 91.9–92.0% to 93.4–93.7%, a further 1.7% (4096³) and 1.9% (8192³).
6. **greedy2 is the fastest kernel, and it is not what the first model called optimal.** It is 1.0% (4096³) and 1.1% (8192³) fewer cycles than greedy, at 94.3% and 94.8% of cuBLAS. The model that produced it predicted 2.5%. Where that comes from is in [where the model is wrong](#where-the-model-is-wrong).

Why are the redundant waits so expensive? Cubit's masks repeat waits: an instruction waits on SB1 although an earlier instruction already did.
With a counter scoreboard a repeated wait is free only if nothing new has been issued on that scoreboard since, and cubit issues new loads on SB1 all the time.
The clearest case is instruction 333, `[B-1----]` on an `HMMA`, right after the eight `LDSM`s 325–332 that prefetch the next tile's fragments, all on SB1.
The `HMMA` does not need any of them (it reads registers loaded at the top of the loop), but its wait drains the counter, so it stands for the whole latency of the eight loads just issued: 30 cycles in the first model, 60 in the refined one.
The re-derived waits don't have it.

What the greedy allocator adds is the one false wait that survives the re-derivation, at `HMMA` 254 in the next trip.
With cubit's scoreboards (as emitted, and with minimal waits) it waits on SB1 for the prefetch fragments of the previous trip, which share the counter with the eight head loads (246–253) issued just before it:

```
cubit (as emitted)                                      greedy
325 [...:R2:W1:...] LDSM R56, [R13]                     325 [...:R1:W2:...] LDSM R56, [R13]
...                                                     ...
332 [...:R1:W1:...] LDSM R100, [R15+3072]               332 [...:R2:W2:...] LDSM R100, [R15+3072]
333 [B-1----:...]   HMMA R120, R72, R104, R120          333 [B------:...]   HMMA R120, R72, R104, R120
...                                                     ...
246-253  LDSM x8, W1                                    246-253  LDSM x8, W1
254 [B-1----:...]   HMMA R120, R56, R88, R120          254 [B--2---:...]   HMMA R120, R56, R88, R120
```

Greedy moves the next-iteration prefetch (325–332) onto SB2, so the `HMMA` at 254 waits on SB2 (the previous trip's prefetch, long landed) and the head loads on SB1 are left alone.
One separation suffices, which is why greedy uses two scoreboards, SB1 and SB2, where cubit uses five; the greedy ties break to the lowest scoreboard, so this is not clever packing, just the cheapest legal choice.
That is the story under the first model. Under the refined model greedy still has one costly wait, and greedy2 removes it (see below).

## Does the model rank them correctly?

Relative to greedy on pe, both models against the hardware:

| variant | first model | refined model | Mcyc ratio 4096³ | Mcyc ratio 8192³ |
|---|---|---|---|---|
| greedy2 | 1.000 | 0.975 | 0.990 | 0.989 |
| greedy | 1.000 | 1.000 | 1.000 | 1.000 |
| exact | 1.000 | 1.000 | 0.999 | 1.001 |
| cubit's assignment, minimal waits | 1.027 | 1.028 | 1.017 | 1.019 |
| ptxas-style round-robin | 1.043 | 1.060 | 1.057 | 1.058 |
| cubit (as emitted) | 1.054 | 1.081 | 1.074 | 1.077 |

Both models rank the five rows of the first run correctly (greedy = exact < cubit's assignment < round-robin < cubit as emitted).
The first model is within a point or two for greedy, exact and cubit's assignment, but it under-predicts the two rows with the most waits: 1.054 against 1.074 and 1.077 for cubit as emitted, and 1.043 against 1.057 and 1.058 for round-robin.
The refined model is within about a point for all three pass-through rows (1.081 against 1.074 and 1.077, 1.060 against 1.057 and 1.058, 1.028 against 1.017 and 1.019).
The root-mean-square error over the three pass-through rows, at both sizes, goes from 1.6 points to 0.7.
The first model cannot see greedy2 at all (it calls it equal to greedy); the refined model sees it and over-predicts it (0.975 against 0.990 and 0.989), and including greedy2 the RMS goes from 1.5 to 0.9 points.
This is partly in-sample: the refined model was built after seeing where the first one failed.

## Sensitivity

The latency table is an estimate, so we re-solved over grids.
First model (as measured in the first run): 18 combinations per order, `LDSM` result latency of 20, 24, 28, 32, 36 and 40 cycles with all the other latencies scaled by 0.5, 1.0 and 1.5.
For v6 the answer is 1027 at every point, with one distinct assignment.
For pe, greedy and exact, re-derived at each point, reach the ideal 1105 at all 18, with 12 distinct tied assignments: the optimum is a plateau, not a point.
The nominal pe assignment (greedy at `LDSM` latency 32) is not robust, though: it stays at 1105 only up to a latency of about 34, and costs 2 more cycles at 36 and 6 more at 40, independent of the scaling of the other latencies.
cubit's own pe assignment runs between 1123 (latency 20) and 1143 (latency 40), above the 1105 ideal everywhere.
The same 18-point sweep under the refined model (where the scaling also scales the `LDSM` initiation interval, so II runs from 4 to 12) gives 1027 for v6 and 1105 for pe at every point, optimal at all of them, with 9 distinct tied assignments for pe.
The ranking does not change anywhere in the sweep.

That was a warning for the nominal first-model assignment, so we ran the same test on greedy2: `LDSM` II of 6, 7, 8, 9 and 10 against `LDSM` latency of 30, 32, 34 and 36 (20 points, other latencies nominal), re-solving at each point and evaluating the nominal greedy2 assignment.
It is at 1105 modelled cycles at all 20, equal to the private-scoreboard bound and to the re-derived optimum, so unlike greedy (1115 to 1149 over the same grid, always above the optimum) it does not need to be re-derived when the latencies move within this range.

# Where the model is wrong

The first model ranked the pe variants correctly but not their sizes.
It says cubit as emitted should be 5.4% slower than greedy on pe, and the GPU says 7.4–7.7%; for round-robin it says 4.3% and the GPU says 5.7–5.8%.
The gap is in the waits: the model gives cubit as emitted 1165 cycles against 1135 for cubit's assignment (+2.6%), and the hardware gives +5.6% at 4096³ and +5.7% at 8192³.

## A hypothesis that did not survive

Our first guess, which we wrote down before testing it: the repeated waits at `HMMA`s 345, 349 and 365 are on SB1, and SB1 at that point holds the read barriers of the `LDGSTS`s just issued at 344–354.
The model charges those almost nothing because it gives an `LDGSTS` read release 12 cycles.
If the real release were more like 35–40 cycles under load (the copy's source address has to get through a busy load/store unit), the first model gives the measured numbers: an `LDGSTS` read release of 30 cycles gives +5.3%, of 40 cycles +7.0%.
That is a fit of one parameter to one observation, so we tested it two ways.

**A causal A/B in the real kernel.** We took the pe kernel with cubit's scoreboards and added or removed single waits, leaving every instruction where it was (Mcyc, mean of two passes):

| kernel | Mcyc 4096³ | % of cuBLAS | Mcyc 8192³ | % of cuBLAS | change vs base 4096³ / 8192³ |
|---|---|---|---|---|---|
| cubit's assignment, minimal waits (base) | 0.919 | 92.1% | 6.530 | 91.9% | |
| base + the `HMMA` 333 wait | 0.971 | 87.1% | 6.896 | 87.0% | +5.7% / +5.6% |
| base + the waits after the `LDGSTS` batch | 0.934 | 90.6% | 6.631 | 90.5% | +1.6% / +1.5% |
| cubit as emitted (base) | 0.970 | 87.2% | 6.895 | 87.0% | |
| cubit − the 333 wait | 0.949 | 89.1% | 6.750 | 88.9% | −2.2% / −2.1% |
| cubit − its waits after the `LDGSTS` batch | 0.971 | 87.1% | 6.891 | 87.1% | +0.1% / −0.1% |

(All six kernels are bit-identical to cuBLAS. These runs are separate from the main table, so the bases differ from it by up to 0.4%.)
Adding the single wait at 333 to cubit's assignment reproduces all of cubit's gap.
Removing cubit's waits after the `LDGSTS` batch, the ones the hypothesis blamed, changes nothing; adding them to the minimal-wait kernel costs 1.5–1.6%.
Removing only the 333 wait from cubit recovers 2.1–2.2% of the 5.6–5.7%, so the edits are not additive; presumably other repeated SB1 waits in cubit pay for the same young batch of `LDSM`s, but we did not check.

**A latency probe in SASS.** We wrote a small kernel that reads the clock around one scoreboard wait and subtracts a calibration run without it (cycles; "idle" is one warp alone, "load" is the matmul's occupancy, 188 CTAs of 256 threads):

| probe | idle, median | idle, min | load, median | load, min |
|---|---|---|---|---|
| one `LDGSTS`, wait on its read barrier | 0 | 0 | 2 | 0 |
| six `LDGSTS` interleaved with `HMMA`, wait on a read barrier | 0 | 0 | 319 | 0 |
| one `LDSM.x4`, wait on its result | 30 | 30 | 31 | 30 |
| eight back-to-back `LDSM.x4`, wait on the 8th result | 58 | 58 | 26 (calibration itself 144) | 83 |

An `LDGSTS` source read is released within about 0–2 cycles of the point where it could be, when one is interleaved with `HMMA`s on an idle warp, and for a single `LDGSTS` under load too.
The six-`LDGSTS` rows under load are heavy-tailed (the median is 319 over a calibration median of 224, with a minimum of 0), so the probe alone does not rule out a slow release in the tail of the real kernel; the A/B is what shows that the waits that hypothesis blamed are not where cubit's gap is.
One `LDSM` result lands about 30 cycles after it issues, which is what the first model had (32).
But the eighth of eight back-to-back `LDSM.x4`s waits 58 cycles, not 30.
The `LDSM`s are throughput-limited: roughly one is serviced every 7.5–8 cycles per warp, while the warp can issue one every 4. They form a queue.
(Under load the eight-`LDSM` rows cannot be read as a latency, since the calibration is itself 144 cycles; we use the idle rows.)

The hypothesis is refuted as the explanation of cubit's gap.
What was wrong is what draining a young batch of `LDSM`s costs: about twice what the first model charged.
Instruction 333 waits on SB1 right after eight `LDSM`s were issued on it, so it waits for the last of a queue of eight, not for one.

## The refined model, and what it says about greedy

The refined model gives each warp an `LDSM` pipe, II = 8 and a result latency of 34, fit to the probe's 30 and 58.
Simulating cubit's masks as written, it now gives 1225 cycles against 1165 for cubit's assignment (+5.2%, against +5.6–5.7% on the hardware); the RMS error against the hardware ratios of the pass-through rows is 0.7 points where the first model's was 1.6 (see above).

The refined model also says something about greedy itself, which was optimal only under the first model.
Under the refined model the pe loop costs 1133 cycles with greedy's (and exact's) assignment, 28 above the 1105 bound.
The one wait it pays for is the `HMMA` at 258, on SB1.
That wait exists only because two prologue `LDSM`s (241 and 242) share SB1 with the head batch of eight (246–253), and on SB1 it drains the eight queued head loads.
Re-running greedy under the refined model gives **greedy2**: it moves the two prologue loads to SB3 and three of the loop's `LDSM` read barriers to SB2, uses three scoreboards instead of two, and has no costly wait.
The model says 1133 to 1105 (−2.5%); the hardware says −1.0% at 4096³ and −1.1% at 8192³ (0.907 to 0.898 and 6.411 to 6.340 Mcyc), in the right direction and about half the size.
The refined model still over-charges queueing; the likely reason is that the second warp on each scheduler fills part of the stall, but we have not verified that.
`exact` under the refined model gives the same assignment as greedy2 (0 nodes), and greedy2 stays at the optimum over the sensitivity grid above.

## Still unexplained

The +1.5–1.6% that adding the waits after the `LDGSTS` batch costs is not in the model at all: it charges those waits nothing, in both models.
It may be the heavy tail of `LDGSTS` read release that the probe saw under load, or something else; we have not tested it.

# Discussion

**What allocation alone can and cannot fix.** On the order with the badly placed prefetch it recovers about two thirds of the loss with no instruction moved, from 87.0% to 93.4–93.7% of cuBLAS (94.3–94.8% with greedy2), and most of that is by not waiting on the same scoreboard twice.
It cannot fix the instruction order: the missing third is not a scoreboard wait at all.
With every event on a private scoreboard of its own, the model still gives pe 1105 cycles per loop against v6's 1027, because the badly placed order needs more stall cycles and padding `NOP`s between its instructions (44 `NOP`s in the loop against 31) before any scoreboard comes into it.
And on the good order there is nothing to recover, which is the more useful result: if the instruction stream is already right, even cubit's defaults are within noise of the optimum.

**How much of the previous post's v5 fix was "really" allocation?** The v5 step there ("prefetch after the last wait") was presented as an instruction placement fix, and it is: with the best allocation we found the badly-placed order is still about 3.5 points behind v6.
But cubit's waits made that mistake much more expensive than it had to be.
Splitting the cycle gap between pe and v6 (both as cubit emits them; 0.108 Mcyc at 4096³, 0.779 at 8192³): about half (48% at 4096³, 48% at 8192³) goes away just by re-deriving the waits with cubit's own assignment, another 14–16% by changing the assignment to greedy's, another 8–9% by greedy2's, and the remaining 30% and 28% is the placement itself.
So the previous post's v5 step fixed a real placement problem, but about half of what it was credited with was cubit's waits, and only about 30% is placement that no scoreboard assignment we tried can touch.

**Limitations.**

- The model is a single warp. There are two per scheduler in this kernel, and the second one's issue slots are not modelled; a stall may cost less than the model says whenever the other warp can fill it. This is the likely reason the refined model predicts twice the gain of greedy2 that we measured, though we have not tested it.
- The latencies are estimates, and the model has now been wrong in exactly the place where we assumed a latency. The refined one fits two probe numbers from an idle warp and was built after seeing the first model's error, so its lower error is partly in-sample; greedy2's gain is the only prediction it made that we then measured, and it was right in sign and off by about 2× in size. The +1.5% of waits after the `LDGSTS` batch is still outside both models.
- Nothing in the allocators uses the in-order elision above, where `ptxas` leaves an `LDSM` without a barrier because a later one's wait covers it. We did not model what it would be worth.
- All of this is on one kernel family, on one chip, with two instruction orders. The finding that `greedy` reaches the bound (under the first model, and again under the refined one) is a statement about these loops, with their short event lists (a few dozen events, five colours): a loop with much heavier sharing could need the search.
- The `ptxas`-style row is our reading of `ptxas`, not `ptxas`.

**What would need hardware counters.** Stall reasons per instruction would tell us directly how much of the loop's time is a scoreboard wait at all, whether the second warp really hides part of the `LDSM` queueing, and what the +1.5% after the `LDGSTS` batch is. The machines we rented have profiling disabled, so we can only infer from cycle counts.

# Footnotes

[^cublas]: The listing is the main loop of the kernel cuBLAS launches at 4096³ for this problem, disassembled from the cubin. We decoded the control words from the raw instruction encoding and respelled the numbers in decimal, so the lines are in the same notation as ours; the leading numbers are byte offsets in the kernel, in decimal. It uses a 3-stage ring; ours uses 4.
[^lat]: Modelled latencies, in cycles: `LDSM` result 32 (34 in the refined model), `LDS` result 32, `S2R` result 24, `LDC` result 24, `LDCU` result 24; read-release: `LDSM` 8, `LDGSTS` 12, `STG` 12, `LDS` 8. The refined model adds the per-warp `LDSM` pipe: an `LDSM` is serviced at max(its issue time, the previous service start + II) with II = 8 (the first model is II = 0), its result lands at the service start + 34 and its source read is released at the service start + 8. The two refined parameters were chosen to reproduce the probe in [where the model is wrong](#where-the-model-is-wrong) (30 cycles for one `LDSM`, 58 for the eighth of eight). These are estimates (the sweeps vary them), not measurements of the kernel. For v6, one loop iteration is 1027 cycles in both models, and it contains 64 `HMMA`s at 16 cycles apiece (1024), so the model's loop is within 3 cycles of the tensor pipe's issue rate; for pe the ideal (every event on its own scoreboard) is 1105 in both.
