---
layout: post
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: Wtf is a swizzle
tags: [gpu, amd, performance]
measure: 920px
---

**TL;DR**: A swizzle is a cheap permutation (usually an XOR) of *where* a tile lives in shared memory, chosen so that the threads writing the tile and the threads reading it back both avoid bank conflicts, even though they access it in completely different orders. On an AMD W7900 it takes an fp16 WMMA ("tensor core") GEMM from 24 TFLOPs to 86 TFLOPs and costs one `v_xor` per address.
<!--more-->

If you read GPU kernels (CUTLASS, Triton, Composable Kernel, anything FlashAttention-shaped) you will eventually run into a line like

```c++
int col = c ^ (r % 8);
```

with no comment, or a type like `Swizzle<3, 3, 3>`, and the word "swizzle" is supposed to explain it.
It doesn't, because a swizzle is the answer to a question nobody wrote down. The question involves three things:

1. **Memory coalescing**: global memory wants each wave to read *contiguous* bytes.
2. **Bank conflicts**: shared memory wants each wave to hit *different banks*.
3. **Tensor cores**: the matrix instructions want each lane to hold a specific, fixed piece of the tile, and that piece usually isn't what you loaded contiguously.

I'll go through each one, measuring as I go, until the XOR line is the obvious thing to write.

Everything here runs on an **AMD Radeon PRO W7900** (RDNA3, `gfx1100`, 96 CUs, wave32) with ROCm 6.4.
AMD calls shared memory **LDS** (local data share), a warp a **wave**, and its tensor-core instructions **WMMA**; I'll use the AMD names.
All the code is in [`assets/wtf-swizzle`](https://github.com/makslevental/makslevental.github.io/tree/master/assets/wtf-swizzle), and each file builds with `hipcc -O3 --offload-arch=gfx1100 <file>.hip`.

# Part 1: coalescing (global memory wants contiguous)

When a wave of 32 lanes executes a load, the hardware does not do 32 separate trips to DRAM.
It takes the 32 addresses, works out which cache lines (128 B on this part) they fall in, and fetches *those lines*.
If all 32 lanes read consecutive 4-byte floats, that's exactly one line: 128 B moved, 128 B used.
If they read every other float, the same 32 floats are spread over two lines, so 256 B move to deliver 128 B of data.
Every eighth float: eight lines, 1024 B moved, 87.5% of it wasted.

<img style="display:block; margin:auto;" src="{{ "/images/wtf-swizzle/coalescing.svg" | absolute_url }}">

That's all "coalescing" means: lanes that are adjacent in the wave should touch adjacent addresses, so the wave's request *coalesces* into as few lines as possible.

To measure it, here's a kernel where every variant reads every element of a 1 GiB buffer exactly once and writes every element exactly once.
Only the *mapping* from lane to element changes ([`coalesce.hip`]({{ "/assets/wtf-swizzle/coalesce.hip" | absolute_url }})):

```c++
// View `in` as an (n/stride) x stride matrix and read it column-major:
// adjacent lanes read addresses `stride` floats apart.
__global__ void gather_strided(const float *in, float *out, size_t n, size_t stride) {
  size_t gid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t rows = n / stride;
  size_t idx = (gid % rows) * stride + gid / rows;
  out[gid] = in[idx];
}
```

| read pattern | GB/s |
|---|---:|
| stride 1 (contiguous) | 671 |
| lanes shuffled *within* one 128 B line | 668 |
| stride 2 | 429 |
| stride 4 | 257 |
| stride 8 | 143 |
| stride 16 | 76 |
| stride 32 | 40 |

Two things to notice.
First, bandwidth falls off almost exactly as 1/stride until each lane is in its own line: we're paying for the bytes we fetch, not the bytes we use.
Second, the shuffled row: lane `l` reads element `(13 l + 7) % 32` of its line, a scrambled order, and it's as fast as a straight copy.
**Coalescing is about which lines a wave touches, not the order the lanes touch them in.**
Hold onto that; it's half of why swizzling is legal.

# Part 2: bank conflicts (LDS wants different banks)

LDS is the small (64 KB per workgroup on RDNA3) on-chip scratchpad that a workgroup's waves share.
You use it to stage data you'll reuse: load a tile from global memory once, coalesced, then have many lanes read it many times at on-chip speed.

LDS isn't one big array, though. It's split into **banks**: 32 of them, each 4 bytes wide, with consecutive 4-byte words going to consecutive banks (word `w` lives in bank `w % 32`).
Each bank can serve one word per cycle.
If the lanes of a wave all hit different banks, the access completes in one pass.
If several lanes hit *different words in the same bank*, the hardware serializes them, and that's a **bank conflict**.
(Several lanes reading the *same* word is fine; that's a broadcast.)

To measure it, each lane reads LDS at word address `lane * stride` in a tight loop ([`lds_stride.hip`]({{ "/assets/wtf-swizzle/lds_stride.hip" | absolute_url }})):

```c++
int base = (lane * stride) & (WORDS - 1);
float acc = 0.0f;
for (int i = 0; i < ITERS; i++) {
  int idx = (base + (int)acc) & (WORDS - 1);  // acc is always 0, but the compiler can't know
  acc += lds[idx];
}
```

| stride (4-byte words) | G reads/s | slowdown |
|---:|---:|---:|
| 1 | 2362 | 1.0× |
| 2 | 2196 | 1.1× |
| 4 | 1187 | 2.0× |
| 8 | 557 | 4.2× |
| 16 | 289 | 8.2× |
| 32 | 143 | 16.5× |
| 64 | 144 | 16.4× |
| **33** | **2258** | **1.0×** |

Stride 32 is the classic disaster: `lane * 32 % 32 == 0`, so every lane is in bank 0.
The slowdown tops out at 16× rather than 32×, and stride 2 is (almost) free, which fits LDS serving a wave32 access as two halves of 16 lanes against 32 banks.
16 lanes at stride 2 land in 16 different banks (0, 2, …, 30), none of them twice; at stride 4 they share 8 banks two at a time, and at stride 32 all 16 land in bank 0.
Here are those 16 lanes, drawn on the banks:

<img style="display:block; margin:auto;" src="{{ "/images/wtf-swizzle/banks.svg" | absolute_url }}">

The bottom-right panel is the traditional fix: **pad** the row length from 32 words to 33 so that walking down a "column" moves you one bank to the right each row.
Stride 33 is as fast as stride 1.

# Part 3: the two disagree (transpose)

So far each constraint is easy to satisfy on its own. The trouble starts when one tile has to satisfy both, with *different* access orders on the two sides.
The textbook example is a matrix transpose staged through LDS:

1. Read a 32×32 tile from global memory **row by row** (lanes walk along a row: coalesced) and store it into LDS row by row.
2. Read it back out of LDS **column by column**, so that the write to the transposed output is also row by row (coalesced).

Step 2 is exactly the stride-32 pattern from Part 2: lane `i` reads `tile[i][r]`, which with a 32-word row is word `32 i + r`, which is bank `r` for every lane.
Here are the three layouts, scaled down to 8×8 and 8 banks so the labels fit.
Each cell is labeled with the *logical* `(row, col)` it holds, and the outlined cells are what one column read touches:

<img style="display:block; margin:auto;" src="{{ "/images/wtf-swizzle/tiles.svg" | absolute_url }}">

- **Naive**: column 0 is stacked entirely in bank 0. 8-way conflict (32-way at full size, 16-way per half-wave).
- **Padded**: one dead word per row skews each row one bank over, so column 0 runs diagonally across all the banks. That costs 1/32 of the LDS.
- **Swizzled**: store element `(r, c)` at physical column `c ^ r`. Each row is still all 8 (or 32) of its elements, just permuted, and column 0 lands in bank `0 ^ r = r`, one per bank. No dead space.

In code the three differ in one function ([`transpose.hip`]({{ "/assets/wtf-swizzle/transpose.hip" | absolute_url }})):

```c++
template <> int slot<0>(int r, int c) { return r * 32 + c; }        // naive
template <> int slot<1>(int r, int c) { return r * 33 + c; }        // padded
template <> int slot<2>(int r, int c) { return r * 32 + (c ^ r); }  // swizzled

  // global -> LDS, lanes walk a row (coalesced read)
  for (int r = ty; r < 32; r += 8)
    tile[slot<V>(r, tx)] = in[(by + r) * n + bx + tx];
  __syncthreads();
  // LDS -> global, lanes walk a column of the tile (coalesced write)
  for (int r = ty; r < 32; r += 8)
    out[(bx + r) * n + by + tx] = tile[slot<V>(tx, r)];
```

Why XOR in particular? For a fixed row `r`, `c -> c ^ r` is a *permutation* of `0..31`, so a row still occupies all 32 banks and the row-wise store stays conflict-free (and since a permutation within a row doesn't change which global lines get touched, coalescing doesn't care either, per the shuffled result in Part 1).
For a fixed column `c`, `r -> c ^ r` is *also* a permutation, so a column read hits every bank once.
One cheap integer instruction gets you both properties. That's the whole trick.

Here's the twist, though:

| n × n (fp32) | naive GB/s | padded GB/s | swizzled GB/s |
|---|---:|---:|---:|
| 2048 (32 MiB in+out, fits in cache) | 837 | 1114 | 1117 |
| 8192 (512 MiB) | 424 | 425 | 426 |

At 8192 the 16-way conflict costs **nothing**.
That kernel is waiting on DRAM: every byte goes through LDS exactly once, and the extra LDS cycles hide behind the global-memory latency.
Only when the matrix fits in the W7900's 96 MB Infinity Cache, and global memory stops being the bottleneck, does the conflict surface, as a 33% slowdown.
**Bank conflicts matter in proportion to how much your kernel leans on LDS.**
A transpose barely leans on it.
A matmul leans on it hard.

# Part 4: tensor cores (the fragment layout is not up to you)

RDNA3's matrix instruction is `v_wmma_f32_16x16x16_f16`: one wave computes `D = A·B + C` for a 16×16×16 tile, fp16 in and fp32 out.
The catch is that the instruction defines *which lane holds what*, and you don't get a say.
For the A operand, lane `l` (for `l < 16`) must hold all 16 k-values of **row `l`** of the 16×16 A tile, and lanes 16–31 must hold a copy of the same thing[^b-operand].
That's 16 halves = 32 bytes per lane, which means two 16-byte `ds_load_b128` loads per lane per fragment.

Now put that next to how the tile got into LDS.
A GEMM block in my kernel ([`wmma_gemm.hip`]({{ "/assets/wtf-swizzle/wmma_gemm.hip" | absolute_url }})) stages a 128 × 64 fp16 tile of A per k-step.
A row is 64 halves = **128 bytes = exactly 32 banks**.
The global→LDS copy is the nice coalesced one: 8 consecutive threads copy one row, 16 bytes each.
Then the fragment read has lane `l` reading 16 bytes from row `l`, at the same column offset as every other lane.
Every row starts at bank 0, so every lane's 16 bytes land in the same four banks:

<img style="display:block; margin:auto;" src="{{ "/images/wtf-swizzle/wmma_tile.svg" | absolute_url }}">

On the left, the numbers are the logical 16-byte chunk index within the row, and the outlined cells are what lanes 0–7 read for the first k-step: all of them in banks 0–3.
On the right, the same tile is swizzled at 16-byte granularity, so chunk `c` of row `r` is stored at physical chunk `c ^ (r % 8)`.
Lanes 0–7 now read from eight different chunks, which is all 32 banks, and the row-wise store is still a permutation within each row, so it's still conflict-free.
It's the transpose trick again. Only the unit changed: instead of permuting 4-byte words, we permute 16-byte chunks, because that's the granularity of the vector loads on both sides.

It's worth being precise about what the instruction dictates here. WMMA never touches LDS; it reads registers, so the layout that isn't up to you is the *register* layout: which lane holds which values. That layout isn't arbitrary, and it isn't designed around LDS banks either. The instruction computes dot products along k, so having lane `l` hold all of row `l`'s k-values (and the matching column of B) lets each lane feed a whole dot product from its own registers. The odder details, like lanes 16–31 duplicating 0–15 and the accumulator's interleaved rows, look like consequences of how the matrix unit is wired to the register file (vendors don't publish the reasoning, so that part is an inference). The bank conflict comes from the *mismatch* between that and the obvious way to store the tile: the math wants each lane to hold a k-run of one row, memory stores rows contiguously, and one row here is exactly one pass over all 32 banks. Neither layout is wrong; they disagree, and the swizzle reconciles them. How the tile sits in LDS is entirely your choice. The naive layout gives correct results too, just slowly.

The kernel is a plain 128×128×64 block tile: 8 waves, each computing a 64×32 output piece with 8 WMMAs per 16-deep k-step, and no double buffering or other tricks.
The three variants differ *only* in `slot`:

```c++
template <int L> int slot(int r, int c) {  // r = row, c = 16 B chunk (0..7)
  if constexpr (L == NAIVE)    return r * 8 + c;
  if constexpr (L == PADDED)   return r * 9 + c;               // one spare chunk per row
  if constexpr (L == SWIZZLED) return r * 8 + (c ^ (r % 8));
}

  // global -> LDS: 8 consecutive threads copy one 128 B row (coalesced)
  As[slot<L>(r, c)] = *(const half8 *)&A[(bm + r) * K + k0 + c * 8];
  ...
  // LDS -> WMMA fragment: lane l needs row l, chunks 2kk and 2kk+1
  int r = wm * 64 + f * 16 + (lane & 15);
  a[f] = concat(As[slot<L>(r, 2 * kk)], As[slot<L>(r, 2 * kk + 1)]);
  ...
  acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], b[j], acc[i][j]);
```

Results for square fp16 GEMMs, checked against a CPU reference[^exact]:

| M = N = K | naive TFLOPs | padded TFLOPs | swizzled TFLOPs |
|---:|---:|---:|---:|
| 2048 | 21.1 | 74.7 | **83.4** |
| 4096 | 23.7 | 80.5 | **86.4** |
| 8192 | 24.7 | 65.9 | **68.2** |

That's **3.6×** at 4096 (up to 4× at 2048) from changing nothing but where the bytes sit.
I checked the ISA to make sure nothing else changed: all three variants compile to exactly 48 `ds_load_b128`, 8 `ds_store_b128` and 32 `v_wmma_f32_16x16x16_f16` per k-iteration.
The swizzled version adds 11 `v_xor_b32` and nothing else.

Padding fixes the conflict too, but it isn't free. It grows the two LDS tiles from 32 KB to 36 KB, and it breaks the "row length is a power of two" property that address math (and fancier hardware copy engines) like to rely on.
Here it's a few percent slower than swizzling.
In a real kernel with double- or triple-buffered tiles, that 12.5% of LDS is often the difference between fitting another stage (or another workgroup per CU) and not.

# So, wtf is a swizzle

A swizzle is a **bijective remapping of addresses within a tile** (in practice almost always `chunk ^ (row % N)`) that you apply on *both* the store and the load, so that:

- the side talking to global memory can keep moving whole rows (coalesced),
- the side feeding the matrix instructions can read in whatever lane order the instruction dictates,
- and neither side piles up in one bank,

all without spending any LDS on padding.
The XOR is the cheapest function that's a permutation along both rows and columns at the same time.
The granularity (4-byte words, 16-byte chunks) is set by the vector width of the loads, and the period (`% 8`, `% 32`) by how many of those chunks it takes to cover all the banks.
When you see `Swizzle<3, 3, 3>` in CuTe, that's this exact swizzle[^cute].

On RDNA3 (and on NVIDIA up through Ampere's `mma`) the swizzle is a choice you make, because the matrix instruction only sees registers. Newer NVIDIA tensor cores change that. Ampere already added `ldmatrix`, which loads conflict-free 16-byte rows from shared memory and redistributes them into the awkward fragment layout, an instruction that exists because that layout is awkward to load. Hopper's `wgmma` (and Blackwell's `tcgen05`) go further and read A and B straight from shared memory, so the hardware dictates the shared-memory layout. It accepts a few canonical layouts: no swizzle, or 32-, 64- or 128-byte swizzles, and TMA, Hopper's bulk copy engine, writes tiles in those same patterns. The no-swizzle mode is legal but runs into the bank conflicts above, so in practice everyone uses the 128-byte swizzle, which is the same XOR on 16-byte chunks derived here. On those chips the swizzle went from a trick you apply to a layout the hardware expects.

The word comes from graphics, where swizzling means rearranging components (`v.zyxw`) or tiling texture memory so that 2D-neighboring texels are neighbors in memory.
Same spirit: the data is all there, just shuffled into the order the hardware wants.

# Footnotes

[^b-operand]: B works the same way with "column" in place of "row": lane `l` holds all 16 k-values of column `l` of B. I sidestep the transpose by computing `C = A·Bᵀ` with B stored N×K, so a B fragment read is also "lane `l` reads row `l`", and the B tile gets the same swizzle. The accumulator layout is different again: element `e` of lane `l` is row `2e + l/16`, column `l % 16`.
[^exact]: The inputs are small integers, so every exact partial sum is an integer far below 2²⁴ and any fp32 summation order gives the exact answer; a layout bug would be off by at least 1. The WMMA results still weren't bit-exact: at 256×256, 31.5% of outputs were slightly off (8 came back as 7.99999952), identically across all three variants. A single `v_wmma_f32_16x16x16_f16` from registers reproduces it, and two terms are enough: `2·2 + (−2)·1` gives 1.99999976. It only happens when the two products at k = 2j and 2j+1 have opposite signs and their sum is positive; the same terms at, say, k = 0 and 8 come out exact, as do negative results. So the instruction apparently adds products in pairs with an adder that isn't exact under cancellation, and the error grows with K (max 1.3e-5 at 256, 5.5e-5 at 1024). The check uses a 1e-3 tolerance and additionally requires all three variants to agree bit-for-bit.
[^cute]: CuTe's `Swizzle<B, M, S>` takes an element offset and XORs the `B` bits starting at bit `M + S` into the `B` bits starting at bit `M`. In fp16 elements, our offset is `r * 64 + c * 8 + e`: bits 0–2 are the element `e` within a 16-byte chunk (left alone, `M = 3`), bits 3–5 are the chunk `c`, and bits 6–8 are `r % 8` (`B = 3` bits, shifted `S = 3` up). So `c ^ (r % 8)` is `Swizzle<3, 3, 3>`.
