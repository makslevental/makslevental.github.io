---
layout: post
date: 2026-12-21 00:04:00
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: Even more graph algorithms for compiler engineering interviews
tags: [compilers, algorithms]
measure: 920px
render_with_liquid: false
---

**TL;DR**: Eleven more graph problems from the middle and back of the compiler, ML compilers, and runtimes: global code motion, lazy code motion, MemorySSA, shrink wrapping, outlining, spill placement, block frequencies, peak-memory scheduling, sharding propagation, pipeline partitioning, and garbage collection.
<!--more-->

This is the fourth post in the series, after [the LeetCode patterns](/graph-leetcode-patterns/), [the core compiler algorithms](/compiler-graph-algorithms/), and [the second batch](/more-compiler-graph-algorithms/).
Same format: tells, a template in Python and C++, gotchas, and pointers to real implementations (LLVM links pinned to [`llvmorg-23.1.8`](https://github.com/llvm/llvm-project/tree/llvmorg-23.1.8)).
Several templates build on code from [the second post](/compiler-graph-algorithms/): `dominance_checker` / `DomTree`, `min_cut`, and the SSA construction functions `dominance_frontiers`, `place_phis` and `rename`.

# Preliminaries {#preliminaries}

```python
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import reduce
from typing import Literal, TypeVar

# dominance_checker, dominance_frontiers, min_cut, place_phis and rename
# are from the second post

T = TypeVar("T", bound=Hashable)
Graph = Sequence[Sequence[int]]  # succ[b] = successors of block b
```

```cpp
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using Graph = std::vector<std::vector<int>>;  // succ[u] = successors of block u
```

# 1. Global code motion {#gcm}

**Tells**: "sea of nodes", "schedule instructions into blocks", "hoist loop-invariant code", "schedule early / schedule late".

In a "sea of nodes" IR (HotSpot C2, V8's TurboFan, Graal), most instructions don't belong to a block at all: they float, constrained only by their data dependencies.
Before code generation, something has to pick a block for each one.
That's Click's **global code motion** (GCM):
- **Schedule early**: the earliest legal block for an instruction is the deepest (in the dominator tree) of its inputs' blocks.
- **Schedule late**: the latest legal block is the **LCA in the dominator tree** of all its uses. A φ uses its operand at the end of the corresponding predecessor, not in the φ's own block.
- **Pick**: walk up the dominator tree from late to early and choose the block with the shallowest loop nesting, preferring later blocks on ties so values aren't kept alive longer than needed.

Pinned instructions (φs, branches, anything with side effects) keep their blocks.

```python
# inputs[i] = instructions i reads. pinned[i] = block of an instruction that can't move
# (phis, branches, side effects). phi_preds[p][k] = predecessor block of phi p's k-th input.
# Assumes dead code has been removed: an unused instruction would drag its inputs upward.
def global_code_motion(idom: Mapping[int, int], dom_depth: Mapping[int, int],
                       loop_depth: Mapping[int, int], inputs: Mapping[int, Sequence[int]],
                       pinned: Mapping[int, int], phi_preds: Mapping[int, Sequence[int]],
                       entry: int = 0) -> dict[int, int]:
    early = dict(pinned)

    def schedule_early(i: int) -> int:  # the deepest block (in the dominator tree) of the inputs
        if i not in early:
            early[i] = max((schedule_early(x) for x in inputs[i]),
                           key=lambda b: dom_depth[b], default=entry)
        return early[i]

    def lca(a: int, b: int) -> int:  # nearest common dominator
        while dom_depth[a] > dom_depth[b]:
            a = idom[a]
        while dom_depth[b] > dom_depth[a]:
            b = idom[b]
        while a != b:
            a, b = idom[a], idom[b]
        return a

    users: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)
    for i, xs in inputs.items():
        for k, x in enumerate(xs):
            users[x].append((i, k))
    block = dict(pinned)

    def place(i: int) -> int:
        if i in block:
            return block[i]
        late: int | None = None  # the latest legal block: the LCA of all uses
        for u, k in users[i]:  # (a phi uses its operand at the end of the matching pred)
            ub = phi_preds[u][k] if u in phi_preds else place(u)
            late = ub if late is None else lca(late, ub)
        if late is None:  # unused: dead code, which should have been deleted first
            late = schedule_early(i)
        best = b = late  # walk up to `early`, looking for the shallowest loop nest
        while b != schedule_early(i):
            b = idom[b]
            if loop_depth[b] < loop_depth[best]:
                best = b
        block[i] = best
        return best

    for i in inputs:
        schedule_early(i)
    for i in inputs:
        place(i)
    return block
```

```cpp
// inputs[i] = instructions i reads. pinned[i] = block of an instruction that can't move (phis,
// branches, side effects), or -1. phi_preds[p][k] = predecessor block of phi p's k-th input.
// Assumes dead code has been removed: an unused instruction would drag its inputs upward.
std::vector<int> global_code_motion(const std::vector<int>& idom, const std::vector<int>& dom_depth,
                                    const std::vector<int>& loop_depth, const Graph& inputs,
                                    const std::vector<int>& pinned,
                                    const std::map<int, std::vector<int>>& phi_preds,
                                    int entry = 0) {
    int m = inputs.size();
    std::vector<int> early = pinned, block = pinned;

    // the deepest block (in the dominator tree) among the inputs' blocks
    std::function<int(int)> schedule_early = [&](int i) {
        if (early[i] == -1) {
            int b = entry;
            for (int x : inputs[i])
                if (int bx = schedule_early(x); dom_depth[bx] > dom_depth[b]) b = bx;
            early[i] = b;
        }
        return early[i];
    };

    auto lca = [&](int a, int b) {  // nearest common dominator
        while (dom_depth[a] > dom_depth[b]) a = idom[a];
        while (dom_depth[b] > dom_depth[a]) b = idom[b];
        while (a != b) a = idom[a], b = idom[b];
        return a;
    };

    std::vector<std::vector<std::pair<int, int>>> users(m);  // (user, operand index)
    for (int i = 0; i < m; i++)
        for (std::size_t k = 0; k < inputs[i].size(); k++) users[inputs[i][k]].push_back({i, k});

    std::function<int(int)> place = [&](int i) {
        if (block[i] != -1) return block[i];
        int late = -1;  // the latest legal block: the LCA of all uses (a phi uses it in its pred)
        for (auto [u, k] : users[i]) {
            auto it = phi_preds.find(u);
            int ub = it != phi_preds.end() ? it->second[k] : place(u);
            late = late == -1 ? ub : lca(late, ub);
        }
        if (late == -1) late = schedule_early(i);  // unused: dead code
        int best = late;  // walk up to `early`, looking for the shallowest loop nest
        for (int b = late; b != schedule_early(i);) {
            b = idom[b];
            if (loop_depth[b] < loop_depth[best]) best = b;
        }
        return block[i] = best;
    };

    for (int i = 0; i < m; i++) schedule_early(i);
    for (int i = 0; i < m; i++) place(i);
    return block;
}
```

This one pass does loop-invariant code motion (loop-invariant instructions float out of loops) and also sinks computations into the branches that use them.

**Gotchas**:
- **Run dead code elimination first.** An instruction without uses has no "late" block; worse, the template places it early, which then drags the LCA of its *inputs'* uses upward, possibly into a loop.
- **The LCA is in the dominator tree**, not the CFG: the binary-lifting LCA from the LeetCode post works if you need it fast.
- **Speculation**: hoisting out of a loop or above a branch executes the instruction on paths that didn't before. That's fine for pure arithmetic, but not for anything that can trap (division, loads that might fault) unless you can prove it's safe.

**In the wild**:
- HotSpot C2's [`gcm.cpp`](https://github.com/openjdk/jdk/blob/master/src/hotspot/share/opto/gcm.cpp) (`schedule_early`, `dom_lca`)
- V8 TurboFan's [`scheduler.cc`](https://github.com/v8/v8/blob/main/src/compiler/scheduler.cc) (`ScheduleEarly`, `ScheduleLate`)

# 2. Partial redundancy elimination: lazy code motion {#lcm}

**Tells**: "partial redundancy elimination", "PRE", "lazy code motion", "computationally optimal", "four dataflow problems".

An expression is **partially redundant** if it's already been computed on *some* paths to a point but not all.
Inserting it on the paths that lack it makes the later computation fully redundant, so it can be replaced by a temporary.
**Lazy code motion** (Knoop, Rüthing and Steffen) does this optimally: no path evaluates the expression more often than before, and among all such placements, computations go as *late* as possible so temporaries live as briefly as possible.
It's four dataflow analyses chained together:
1. **Anticipated** (backward, must): on every path from here, the expression is evaluated before its operands change.
2. **Available** (forward, must), assuming it's computed wherever anticipated. The *earliest* placements are where it's anticipated but not yet available.
3. **Postponable** (forward, must): how far down each earliest placement can be pushed. The *latest* placements are where postponing has to stop.
4. **Used** (backward, may): is the value computed at a latest point actually needed later?

The template follows the Dragon Book's formulation for a single expression:

```python
# One expression e. use[b]: node b evaluates e; kill[b]: b overwrites one of e's operands.
# Assumes one statement per node and an empty node on every edge into a join point.
# Returns (insert, replace): nodes that get "t = e" at their start, and nodes whose
# evaluation of e becomes a read of t.
def lazy_code_motion(succ: Graph, use: Sequence[bool], kill: Sequence[bool],
                     entry: int = 0) -> tuple[list[int], list[int]]:
    n = len(succ)
    preds: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in succ[u]:
            preds[v].append(u)

    def solve(f: Callable[[int, list[bool]], bool], init: bool) -> list[bool]:
        val, changed = [init] * n, True  # round-robin iteration to a fixpoint
        while changed:
            changed = False
            for b in range(n):
                new = f(b, val)
                if new != val[b]:
                    val[b], changed = new, True
        return val

    def all_preds(b: int, out: Sequence[bool]) -> bool:  # "must" join; nothing flows into entry
        return b != entry and bool(preds[b]) and all(out[p] for p in preds[b])

    # 1. anticipated: on every path from here, e is evaluated before its operands change
    ant = solve(lambda b, a: use[b] or (bool(succ[b]) and all(a[s] for s in succ[b])
                                         and not kill[b]), True)
    # 2. available (assuming we evaluate it everywhere it's anticipated); earliest placement
    av_out = solve(lambda b, o: (ant[b] or all_preds(b, o)) and not kill[b], True)
    earliest = [ant[b] and not all_preds(b, av_out) for b in range(n)]
    # 3. postponable: how far down each evaluation can be pushed; latest placement
    post_out = solve(lambda b, o: (earliest[b] or all_preds(b, o)) and not use[b], True)
    post_in = [all_preds(b, post_out) for b in range(n)]
    latest = [(earliest[b] or post_in[b])
              and (use[b] or not all(earliest[s] or post_in[s] for s in succ[b]))
              for b in range(n)]
    # 4. used: is the value computed at b actually needed later?
    used_in = solve(lambda b, i: (use[b] or any(i[s] for s in succ[b])) and not latest[b], False)
    used_out = [any(used_in[s] for s in succ[b]) for b in range(n)]
    insert = [b for b in range(n) if latest[b] and used_out[b]]
    replace = [b for b in range(n) if use[b] and (not latest[b] or used_out[b])]
    return insert, replace
```

```cpp
// One expression e. use[b]: node b evaluates e; kill[b]: b overwrites one of e's operands.
// Assumes one statement per node and an empty node on every edge into a join point.
// Returns (insert, replace): nodes that get "t = e" at their start, and nodes whose evaluation
// of e becomes a read of t.
std::pair<std::vector<int>, std::vector<int>> lazy_code_motion(const Graph& succ,
                                                               const std::vector<bool>& use,
                                                               const std::vector<bool>& kill,
                                                               int entry = 0) {
    using Bits = std::vector<bool>;
    int n = succ.size();
    Graph preds(n);
    for (int u = 0; u < n; u++)
        for (int v : succ[u]) preds[v].push_back(u);

    auto solve = [&](auto f, bool init) {  // round-robin iteration to a fixpoint
        Bits val(n, init);
        for (bool changed = true; changed;) {
            changed = false;
            for (int b = 0; b < n; b++) {
                bool v = f(b, val);
                if (v != val[b]) {
                    val[b] = v;
                    changed = true;
                }
            }
        }
        return val;
    };
    auto every = [](const std::vector<int>& xs, auto pred) {
        return std::all_of(xs.begin(), xs.end(), pred);
    };
    auto all_preds = [&](int b, const Bits& out) {  // "must" join; nothing flows into the entry
        return b != entry && !preds[b].empty() && every(preds[b], [&](int p) { return out[p]; });
    };

    // 1. anticipated: on every path from here, e is evaluated before its operands change
    Bits ant = solve([&](int b, const Bits& a) {
        return use[b] || (!succ[b].empty() && every(succ[b], [&](int s) { return a[s]; }) &&
                          !kill[b]);
    }, true);
    // 2. available (assuming we evaluate it everywhere it's anticipated); earliest placement
    Bits av_out = solve([&](int b, const Bits& o) {
        return (ant[b] || all_preds(b, o)) && !kill[b];
    }, true);
    Bits earliest(n), post_in(n), latest(n), used_out(n);
    for (int b = 0; b < n; b++) earliest[b] = ant[b] && !all_preds(b, av_out);
    // 3. postponable: how far down each evaluation can be pushed; latest placement
    Bits post_out = solve([&](int b, const Bits& o) {
        return (earliest[b] || all_preds(b, o)) && !use[b];
    }, true);
    for (int b = 0; b < n; b++) post_in[b] = all_preds(b, post_out);
    for (int b = 0; b < n; b++)
        latest[b] = (earliest[b] || post_in[b]) &&
                    (use[b] || !every(succ[b], [&](int s) { return earliest[s] || post_in[s]; }));
    // 4. used: is the value computed at b actually needed later?
    Bits used_in = solve([&](int b, const Bits& in) {
        bool later = std::any_of(succ[b].begin(), succ[b].end(), [&](int s) { return in[s]; });
        return (use[b] || later) && !latest[b];
    }, false);
    std::vector<int> insert, replace;
    for (int b = 0; b < n; b++) {
        const std::vector<int>& ss = succ[b];
        used_out[b] = std::any_of(ss.begin(), ss.end(), [&](int s) { return used_in[s]; });
        if (latest[b] && used_out[b]) insert.push_back(b);
        if (use[b] && (!latest[b] || used_out[b])) replace.push_back(b);
    }
    return {insert, replace};
}
```

For the classic case, `0 → {1, 2} → 3` with the expression computed in 1 and in 3, it inserts `t = e` in 1 and on the path through 2, and turns the evaluation in 3 into a read of `t`.

**Gotchas**:
- **This formulation assumes an empty node on every edge into a join point**, not just on critical edges, because it only inserts at the *start* of nodes. Without them, the only place to recompute after a kill can be a join that a loop's back edge also passes through, and the result evaluates the expression *more* often on that loop path.
- **"Must" analyses start from ⊤** (everything true) and "may" analyses from ⊥, as in the dataflow section of the previous post.
- Real implementations solve all expressions at once with bit vectors, one bit per expression, and work on basic blocks with edge insertions.
- LLVM has no lazy code motion pass; its PRE is part of GVN. GCC implements LCM directly.

**In the wild**:
- GCC's [`lcm.cc`](https://github.com/gcc-mirror/gcc/blob/master/gcc/lcm.cc) ("generic partial redundancy elimination with lazy code motion support")
- LLVM's [`GVN.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/GVN.cpp) (`performPRE`)

# 3. MemorySSA {#memoryssa}

**Tells**: "which store does this load depend on?", "dead store elimination", "clobber", "memory dependence".

Scalars are easy to reason about in SSA, but memory isn't SSA: any store might change what a later load sees.
**MemorySSA** fixes that by treating *all of memory* as a single SSA variable.
Every store (or call) defines a new memory state (a `MemoryDef`), every load reads the current one (a `MemoryUse`), and where control flow merges you get `MemoryPhi`s.
Building it is exactly the SSA construction from the previous post, applied to one variable named `mem`:

```python
@dataclass
class MemState:
    kind: Literal["entry", "store", "phi"]
    loc: int = -1  # store: the location written
    prev: list[str] = field(default_factory=list)  # store: [state before]; phi: incoming states

# code[b] = [("store", loc) | ("load", loc), ...]. Memory is a single SSA "variable": each
# store defines a new memory state and each load reads the current one. Returns (info,
# loads): info[state] describes each memory state, loads[(b, k)] = (state read, loc).
Loads = dict[tuple[int, int], tuple[str, int]]  # (block, index) -> (state read, location)

def memory_ssa(code: Sequence[Sequence[tuple[str, int]]], succ: Graph, idom: Mapping[int, int],
               entry: int = 0) -> tuple[dict[str, MemState], Loads]:
    stmts = [[("mem", ["mem"]) if op == "store" else (f"v{b}.{k}", ["mem"])
              for k, (op, _) in enumerate(ops)] for b, ops in enumerate(code)]
    store_blocks = {b for b, ops in enumerate(code) if any(op == "store" for op, _ in ops)}
    phis = place_phis(dominance_frontiers(succ, idom), {"mem": store_blocks})
    renamed, phi = rename(stmts, succ, idom, phis, entry)  # SSA construction, previous post
    info = {"undef": MemState("entry")}  # "undef" = the memory state on function entry
    loads: Loads = {}
    for b, stmts_b in renamed.items():
        for k, ((op, loc), (dst, srcs)) in enumerate(zip(code[b], stmts_b)):
            if op == "store":
                info[dst] = MemState("store", loc, [srcs[0]])
            else:
                loads[b, k] = (srcs[0], loc)
    for b, nodes in phi.items():
        node = nodes["mem"]
        info[node.dst] = MemState("phi", prev=list(node.args.values()))
    return info, loads

# Returns the memory state that may last have written `loc` before `state`.
def find_clobber(state: str, loc: int, info: Mapping[str, MemState],
                 may_alias: Callable[[int, int], bool],
                 visiting: frozenset[str] = frozenset()) -> str | None:
    s = info[state]
    while s.kind == "store" and not may_alias(s.loc, loc):  # skip stores that can't alias
        state = s.prev[0]
        s = info[state]
    if s.kind != "phi":
        return state
    if state in visiting:  # came back around a loop without meeting an aliasing store
        return None
    found = {find_clobber(p, loc, info, may_alias, visiting | {state}) for p in s.prev} - {None}
    return found.pop() if len(found) == 1 else state  # all paths agree: look through the phi
```

```cpp
struct MemOp {
    bool is_store;  // a store or a load
    int loc;
};

struct MemState {
    enum Kind { Entry, Store, Phi } kind;
    int loc = -1;                        // Store: the location written
    std::vector<std::string> prev = {};  // Store: {the state before it}; Phi: incoming states
};

using MemStates = std::map<std::string, MemState>;
using Loads = std::map<std::pair<int, int>, std::pair<std::string, int>>;  // (b, k) -> (state, loc)

// Memory is a single SSA "variable": each store defines a new memory state and each load reads
// the current one. Uses place_phis(), dominance_frontiers() and rename() from the last post.
std::pair<MemStates, Loads> memory_ssa(const std::vector<std::vector<MemOp>>& code,
                                       const Graph& succ, const std::vector<int>& idom,
                                       int entry = 0) {
    int n = code.size();
    std::vector<std::vector<Stmt>> stmts(n);
    std::set<int> store_blocks;
    for (int b = 0; b < n; b++) {
        for (std::size_t k = 0; k < code[b].size(); k++) {
            bool store = code[b][k].is_store;
            stmts[b].push_back({store ? "mem" : "v" + std::to_string(b) + "." + std::to_string(k),
                                {"mem"}});
            if (store) store_blocks.insert(b);
        }
    }
    auto phis = place_phis(dominance_frontiers(succ, idom), {{"mem", store_blocks}});
    auto phi = rename(stmts, succ, idom, phis, entry);  // SSA construction, previous post
    MemStates info = {{"undef", {MemState::Entry}}};    // "undef" = the state on function entry
    Loads loads;
    for (int b = 0; b < n; b++) {
        if (idom[b] == -1) continue;  // unreachable
        for (std::size_t k = 0; k < code[b].size(); k++) {
            const Stmt& s = stmts[b][k];
            if (code[b][k].is_store) info[s.dst] = {MemState::Store, code[b][k].loc, {s.srcs[0]}};
            else loads[{b, (int)k}] = {s.srcs[0], code[b][k].loc};
        }
        if (auto it = phi[b].find("mem"); it != phi[b].end()) {
            MemState p{MemState::Phi};
            for (auto& [pred, in] : it->second.args) p.prev.push_back(in);
            info[it->second.dst] = p;
        }
    }
    return {info, loads};
}

// Returns the memory state that may last have written `loc` before `state` ("" if we came back
// around a loop without meeting an aliasing store).
std::string find_clobber(std::string state, int loc, const MemStates& info,
                         const std::function<bool(int, int)>& may_alias,
                         std::set<std::string> visiting = {}) {
    while (info.at(state).kind == MemState::Store && !may_alias(info.at(state).loc, loc))
        state = info.at(state).prev[0];  // skip stores that can't alias
    const MemState& s = info.at(state);
    if (s.kind != MemState::Phi) return state;
    if (visiting.count(state)) return "";
    visiting.insert(state);
    std::set<std::string> found;
    for (auto& in : s.prev)
        if (std::string c = find_clobber(in, loc, info, may_alias, visiting); !c.empty())
            found.insert(c);
    return found.size() == 1 ? *found.begin() : state;  // all paths agree: look through the phi
}
```

`memory_ssa` deliberately chains every store to the previous memory state, aliasing or not, which keeps construction cheap.
Precision comes from the **clobber walk**: starting from the state a load reads, walk up the def chain, skipping stores that can't alias the load's location.
At a φ, look through it if all incoming paths lead to the same clobber; otherwise the φ itself is the answer.

**Gotchas**:
- **There's one memory variable, not one per location.** That's what keeps MemorySSA small; alias queries happen during the walk, not during construction.
- **Loops**: walking around a loop back to the same φ without meeting an aliasing store adds nothing, which is what the `visiting` set handles. Without it, the walk never terminates.
- **Calls** are both a def and a use: they may read and write memory.
- Clobber walks can be expensive, so LLVM caches the results ("optimized" uses).

**In the wild**:
- [`MemorySSA.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/MemorySSA.h) and [`MemorySSA.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Analysis/MemorySSA.cpp), used by e.g. [`DeadStoreElimination.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/DeadStoreElimination.cpp) and [`LICM.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/LICM.cpp)

# 4. Shrink wrapping {#shrink-wrapping}

**Tells**: "prologue / epilogue placement", "callee-saved registers", "the fast path doesn't need a stack frame".

By default, callee-saved registers are saved in the prologue and restored in the epilogue, even on paths that never touch them; a function's early-exit fast path pays for the slow path's register usage.
**Shrink wrapping** moves the save and restore points to just around the blocks that need them:
1. **Save** in the nearest common dominator of those blocks; **restore** in the nearest common post-dominator.
2. Never save or restore inside a loop. If either point is in one, move it out to its immediate (post-)dominator.
3. The two points must pair up: the save dominates the restore and the restore post-dominates the save, so every path through one goes through the other.

```python
# need = blocks that use callee-saved registers. Returns (save block, restore block).
def shrink_wrap(idom: Mapping[int, int], ipdom: Mapping[int, int],
                loop_depth: Mapping[int, int], need: Sequence[int], entry: int,
                exit_block: int) -> tuple[int, int]:
    dom, pdom = dominance_checker(idom, entry), dominance_checker(ipdom, exit_block)

    def ncd(parent: Mapping[int, int], dominates: Callable[[int, int], bool],
            a: int, b: int) -> int:  # nearest common ancestor in a dominator tree
        while not dominates(a, b):
            a = parent[a]
        return a

    save = reduce(lambda a, b: ncd(idom, dom, a, b), need)
    restore = reduce(lambda a, b: ncd(ipdom, pdom, a, b), need)
    while True:
        if loop_depth[save] > 0:  # never save or restore inside a loop
            save = idom[save]
        elif loop_depth[restore] > 0:
            restore = ipdom[restore]
        elif not dom(save, restore):  # every path through save must pass restore, and vice versa
            save = idom[save]
        elif not pdom(restore, save):
            restore = ipdom[restore]
        else:
            return save, restore
```

```cpp
// need = blocks that use callee-saved registers. Uses DomTree from the previous post.
// Returns (save block, restore block).
std::pair<int, int> shrink_wrap(const std::vector<int>& idom, const std::vector<int>& ipdom,
                                const std::vector<int>& loop_depth, const std::vector<int>& need,
                                int entry, int exit_block) {
    DomTree dom(idom, entry), pdom(ipdom, exit_block);
    auto ncd = [](const std::vector<int>& parent, const DomTree& t, int a, int b) {
        while (!t.dominates(a, b)) a = parent[a];  // nearest common ancestor
        return a;
    };
    int save = need[0], restore = need[0];
    for (int b : need) {
        save = ncd(idom, dom, save, b);
        restore = ncd(ipdom, pdom, restore, b);
    }
    while (true) {
        if (loop_depth[save] > 0) save = idom[save];  // never save or restore inside a loop
        else if (loop_depth[restore] > 0) restore = ipdom[restore];
        else if (!dom.dominates(save, restore)) save = idom[save];  // they have to pair up
        else if (!pdom.dominates(restore, save)) restore = ipdom[restore];
        else return {save, restore};
    }
}
```

**Gotchas**:
- **Correctness conditions**: every path to a block that uses the registers passes the save, every path from one to the exit passes the restore, and no path saves twice or restores without saving. Dominance and post-dominance give you exactly that.
- **Single exit.** Post-dominators need one exit, so with multiple returns you use a virtual exit (or give up, as implementations sometimes do).
- **Not always profitable.** If the blocks that need the registers are hot, the new placement saves nothing. LLVM checks block frequencies before committing.

**In the wild**:
- [`ShrinkWrap.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/ShrinkWrap.cpp) (nearest common dominator / post-dominator, plus the loop checks)

# 5. Machine outlining {#outlining}

**Tells**: "reduce code size", "outlining", "repeated instruction sequences", "suffix tree".

**Outlining** is inlining in reverse: find instruction sequences that repeat across the program, move one copy into a new function, and replace each occurrence with a call.
Finding every repeated sequence is a string problem.
Map each instruction to an integer and build a **suffix tree** over the whole instruction stream: every internal node is a substring that occurs at least twice, and its leaves are the occurrences.

Building a suffix tree in linear time (Ukkonen's algorithm) is a lot of code.
A suffix array plus the LCP (longest common prefix) array gives you the same internal nodes, enumerated with a stack:

```python
# seq = the instruction stream, each instruction mapped to an integer
def suffix_array(seq: list[int]) -> list[int]:  # O(n^2 log n) for clarity; use SA-IS for real
    return sorted(range(len(seq)), key=lambda i: seq[i:])

# Kasai: lcp[i] = longest common prefix of suffixes sa[i-1] and sa[i]
def lcp_array(seq: list[int], sa: list[int]) -> list[int]:
    n, rank, lcp, h = len(seq), [0] * len(seq), [0] * len(seq), 0
    for i, s in enumerate(sa):
        rank[s] = i
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and seq[i + h] == seq[j + h]:
                h += 1
            lcp[rank[i]] = h
            h = max(h - 1, 0)
        else:
            h = 0
    return lcp

# yields (length, sorted starts): the internal nodes of the suffix tree
def repeats(seq: list[int]) -> Iterator[tuple[int, list[int]]]:
    sa = suffix_array(seq)
    lcp = lcp_array(seq, sa)
    stack = [(0, 0)]  # (prefix length, left end of its suffix-array interval)
    for i in range(1, len(sa) + 1):
        h, left = (lcp[i] if i < len(sa) else 0), i - 1
        while h < stack[-1][0]:
            length, left = stack.pop()
            yield length, sorted(sa[left:i])
        if h > stack[-1][0]:
            stack.append((h, left))

def outline_candidates(seq: list[int], call_cost: int = 1,
                       ret_cost: int = 1) -> list[tuple[int, int, list[int]]]:
    out = []
    for length, starts in repeats(seq):
        chosen: list[int] = []  # non-overlapping occurrences, greedily from the left
        for s in starts:
            if not chosen or s >= chosen[-1] + length:
                chosen.append(s)
        k = len(chosen)
        benefit = k * length - (k * call_cost + length + ret_cost)  # before - after
        if k >= 2 and benefit > 0:
            out.append((benefit, length, chosen))
    return sorted(out, reverse=True)
```

```cpp
std::vector<int> suffix_array(const std::vector<int>& seq) {  // O(n^2 log n) for clarity
    std::vector<int> sa(seq.size());
    for (std::size_t i = 0; i < sa.size(); i++) sa[i] = i;
    std::sort(sa.begin(), sa.end(), [&](int a, int b) {
        return std::lexicographical_compare(seq.begin() + a, seq.end(), seq.begin() + b, seq.end());
    });
    return sa;
}

// Kasai: lcp[i] = longest common prefix of suffixes sa[i - 1] and sa[i]
std::vector<int> lcp_array(const std::vector<int>& seq, const std::vector<int>& sa) {
    int n = seq.size(), h = 0;
    std::vector<int> rank(n), lcp(n);
    for (int i = 0; i < n; i++) rank[sa[i]] = i;
    for (int i = 0; i < n; i++) {
        if (rank[i] == 0) {
            h = 0;
            continue;
        }
        int j = sa[rank[i] - 1];
        while (i + h < n && j + h < n && seq[i + h] == seq[j + h]) h++;
        lcp[rank[i]] = h;
        h = std::max(h - 1, 0);
    }
    return lcp;
}

// (length, sorted starts) for every internal node of the suffix tree
std::vector<std::pair<int, std::vector<int>>> repeats(const std::vector<int>& seq) {
    std::vector<int> sa = suffix_array(seq), lcp = lcp_array(seq, sa);
    std::vector<std::pair<int, std::vector<int>>> out;
    std::vector<std::pair<int, int>> stack = {{0, 0}};  // (prefix length, interval's left end)
    for (std::size_t i = 1; i <= sa.size(); i++) {
        int h = i < sa.size() ? lcp[i] : 0, left = i - 1;
        while (h < stack.back().first) {
            int length;
            std::tie(length, left) = stack.back();
            stack.pop_back();
            std::vector<int> starts(sa.begin() + left, sa.begin() + i);
            std::sort(starts.begin(), starts.end());
            out.push_back({length, starts});
        }
        if (h > stack.back().first) stack.push_back({h, left});
    }
    return out;
}

struct Candidate {
    int benefit, length;
    std::vector<int> starts;
    auto operator<=>(const Candidate&) const = default;
};

std::vector<Candidate> outline_candidates(const std::vector<int>& seq, int call_cost = 1,
                                          int ret_cost = 1) {
    std::vector<Candidate> out;
    for (auto& [length, starts] : repeats(seq)) {
        std::vector<int> chosen;  // non-overlapping occurrences, greedily from the left
        for (int s : starts)
            if (chosen.empty() || s >= chosen.back() + length) chosen.push_back(s);
        int k = chosen.size();
        int benefit = k * length - (k * call_cost + length + ret_cost);  // before - after
        if (k >= 2 && benefit > 0) out.push_back({benefit, length, chosen});
    }
    std::sort(out.rbegin(), out.rend());
    return out;
}
```

A candidate of length `L` with `k` non-overlapping occurrences saves `k·L` instructions and costs `k` calls, the outlined body (`L`), and a return, so it pays off when `k·L > k·call + L + ret`.
Candidates are then picked greedily by benefit, discarding any that overlap ones already picked.

**Gotchas**:
- **Overlapping occurrences** (`aaaa` contains `aa` three times, but only two copies fit) have to be filtered.
- **Not every sequence is legal to outline**: it can't use the stack pointer in ways the call would change, can't contain returns or position-dependent instructions, and the call clobbers the link register.
- The suffix array here is built by sorting, $$O(n^2 \log n)$$ worst case; SA-IS or a suffix tree gives $$O(n)$$.
- **Code size vs speed**: outlining adds calls, so it's for cold code or when size matters most (embedded targets, mobile apps).

**In the wild**:
- [`MachineOutliner.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/MachineOutliner.cpp) and [`SuffixTree.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Support/SuffixTree.cpp) (Ukkonen's algorithm)

# 6. Spill placement as a min cut {#spill-placement}

**Tells**: "where should this value live in a register and where in memory?", "live range splitting", "minimize spill code".

When a value can't stay in a register for its whole live range, the register allocator splits the range: in some blocks it lives in a register, in others on the stack.
Each block has a preference: blocks with uses want the value in a register (otherwise each use needs a reload), and blocks with high register pressure want it on the stack.
And wherever adjacent blocks disagree, you pay for a spill or a reload on the edge between them.

Minimizing "sum of per-block costs + sum of disagreement costs" over a two-way labeling is a classic **min cut**.
The source means "in a register", the sink means "on the stack", each block has an edge from the source and an edge to the sink weighted by its two costs, and adjacent blocks are joined in both directions by their switch cost:

```python
# For each block of a live range: reg_cost[b] = cost of keeping the value in a register
# there (e.g. interference), stack_cost[b] = cost of keeping it on the stack (reloads for
# its uses). Adjacent blocks that disagree pay switch_cost[(a, b)] (a spill or a reload).
def spill_placement(blocks: Sequence[int], edges: Sequence[tuple[int, int]],
                    reg_cost: Mapping[int, float], stack_cost: Mapping[int, float],
                    switch_cost: Mapping[tuple[int, int], float]) -> tuple[float, set[int]]:
    g: list[tuple[Hashable, Hashable, float]] = []
    for b in blocks:
        g.append(("register", b, stack_cost[b]))  # cut if b ends up on the stack side
        g.append((b, "stack", reg_cost[b]))  # cut if b stays on the register side
    for a, b in edges:
        g.append((a, b, switch_cost[a, b]))
        g.append((b, a, switch_cost[a, b]))
    cost, side = min_cut(g, "register", "stack")
    return cost, {b for b in blocks if b in side}  # blocks where the value lives in a register
```

```cpp
// For each block b of a live range: reg_cost[b] = cost of keeping the value in a register there
// (e.g. interference), stack_cost[b] = cost of keeping it on the stack (reloads for its uses).
// Adjacent blocks that disagree pay switch_cost[e] (a spill or a reload on that edge).
// Uses min_cut() from the previous post. Returns (total cost, in_register[b]).
std::pair<long long, std::vector<bool>> spill_placement(
    int n, const std::vector<std::pair<int, int>>& edges, const std::vector<long long>& reg_cost,
    const std::vector<long long>& stack_cost, const std::vector<long long>& switch_cost) {
    int reg = n, stack = n + 1;  // source = "in a register", sink = "on the stack"
    std::vector<std::vector<long long>> cap(n + 2, std::vector<long long>(n + 2, 0));
    for (int b = 0; b < n; b++) {
        cap[reg][b] += stack_cost[b];  // cut if b ends up on the stack side
        cap[b][stack] += reg_cost[b];  // cut if b stays on the register side
    }
    for (std::size_t e = 0; e < edges.size(); e++) {
        auto [a, b] = edges[e];
        cap[a][b] += switch_cost[e];
        cap[b][a] += switch_cost[e];
    }
    auto [cost, side] = min_cut(cap, reg, stack);
    side.resize(n);
    return {cost, side};
}
```

A cut that puts block `b` on the stack side cuts `source → b` (paying `stack_cost[b]`); one that keeps it on the register side cuts `b → sink` (paying `reg_cost[b]`); and any edge between blocks on different sides is cut too (paying the switch cost).
So the min cut is exactly the cheapest assignment.

**Gotchas**:
- **This works because there are only two labels.** With more (several register classes, or registers vs. multiple stack slots) the problem becomes NP-hard in general.
- **Weight by block frequency.** All of the costs should be scaled by how often the block or edge executes (section 7), or the cut optimizes static spill code instead of dynamic.
- **LLVM uses a different solver for the same objective**: its spill placement treats edge bundles as nodes of a Hopfield network and iterates to a (possibly local) minimum of the energy, which is cheaper than an exact max flow and good enough in practice.

**In the wild**:
- [`SpillPlacement.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/SpillPlacement.cpp) (used by the Greedy allocator's region splitting)

# 7. Block frequency estimation {#block-frequency}

**Tells**: "how often does each block execute?", "branch probabilities to block frequencies", "static profile estimation", "hot/cold".

Given the probability of each CFG edge (from a profile, or from static heuristics like "loop back edges are usually taken"), the expected execution count of each block satisfies a linear system: the entry runs once, and every other block runs as often as the probability-weighted frequencies flowing into it.

$$
\text{freq}(b) = [b = \text{entry}] + \sum_{p \to b} \text{freq}(p) \cdot \text{prob}(p \to b)
$$

For an interview, the direct answer is to solve that system:

```python
# prob[(u, v)] = probability of taking u -> v. Solves freq = [entry] + sum(freq[p] * prob).
def block_frequencies(succ: Graph, prob: Mapping[tuple[int, int], float],
                      entry: int = 0) -> list[float]:
    n = len(succ)
    a = [[float(i == j) for j in range(n)] + [float(i == entry)] for i in range(n)]
    for u in range(n):
        for v in succ[u]:
            a[v][u] -= prob[u, v]  # row v: freq[v] - sum_p prob[p, v] * freq[p] = [v == entry]
    for col in range(n):  # Gaussian elimination with partial pivoting
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        for r in range(n):
            if r != col and a[r][col]:
                f = a[r][col] / a[col][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col])]
    return [a[i][n] / a[i][i] for i in range(n)]
```

```cpp
// prob[{u, v}] = probability of taking u -> v. Solves freq = [entry] + sum(freq[p] * prob).
std::vector<double> block_frequencies(const Graph& succ,
                                      const std::map<std::pair<int, int>, double>& prob,
                                      int entry = 0) {
    int n = succ.size();
    std::vector<std::vector<double>> a(n, std::vector<double>(n + 1, 0.0));
    for (int i = 0; i < n; i++) {
        a[i][i] = 1;
        a[i][n] = i == entry;
    }
    for (int u = 0; u < n; u++)  // row v: freq[v] - sum_p prob[p, v] * freq[p] = [v == entry]
        for (int v : succ[u]) a[v][u] -= prob.at({u, v});
    for (int col = 0; col < n; col++) {  // Gaussian elimination with partial pivoting
        int piv = col;
        for (int r = col + 1; r < n; r++)
            if (std::abs(a[r][col]) > std::abs(a[piv][col])) piv = r;
        std::swap(a[col], a[piv]);
        for (int r = 0; r < n; r++) {
            if (r == col || a[r][col] == 0) continue;
            double f = a[r][col] / a[col][col];
            for (int c = 0; c <= n; c++) a[r][c] -= f * a[col][c];
        }
    }
    std::vector<double> freq(n);
    for (int i = 0; i < n; i++) freq[i] = a[i][n] / a[i][i];
    return freq;
}
```

A loop whose back edge is taken with probability 3/4 runs `1 / (1 - 3/4) = 4` times per entry, which is exactly what the solver finds.

Gaussian elimination is $$O(n^3)$$, which is too slow for real compilers, so LLVM exploits the loop structure instead.
It processes loops innermost first and packages each one into a pseudo-node scaled by `1 / ExitMass` (the loop scale: the expected number of iterations).
Then it propagates "mass" through the remaining acyclic graph in topological order, which is linear time.

**Gotchas**:
- **Loops that never exit** make the system singular (infinite frequency). LLVM caps the loop scale of an infinite loop at 4096.
- **Irreducible control flow** has no loop structure to exploit; LLVM approximates it.
- **Static heuristics** (Ball and Larus; Wu and Larus): back edges are likely taken, branches to blocks that return or throw are unlikely, and so on. They're crude, but they matter when there's no profile.

**In the wild**:
- [`BlockFrequencyInfoImpl.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/BlockFrequencyInfoImpl.h) (loops as pseudo-nodes, `computeLoopScale`)

# 8. Peak memory of a tree of tensor ops: Liu's algorithm {#liu}

**Tells**: "minimize peak memory", "in what order should we evaluate these ops?", "activation memory", "out-of-core".

Sethi-Ullman numbering (in the third post) minimizes *registers* for an expression tree.
The ML-compiler version minimizes *bytes*: each op produces a result of some size; computing an op needs all of its operands' results in memory, plus room for its own result; and after that, the operands' results can be freed.
In what order should you evaluate the subtrees?

**Liu's** answer: if each child subtree has peak memory `P_i` and leaves a result of size `R_i` behind, evaluate the children in decreasing order of `P_i − R_i`.
Intuitively, you want to do the "expensive to compute, cheap to keep" subtrees first, while little else is being held:

```python
# Computing v needs all of its children's results in memory, plus room for its own result.
# Returns (peak memory, evaluation order), optimal among postorder schedules (Liu).
def min_peak(children: Mapping[int, Sequence[int]], out_size: Sequence[int],
             root: int = 0) -> tuple[int, list[int]]:
    def solve(v: int) -> tuple[int, list[int]]:
        subs = [(solve(c), c) for c in children[v]]
        subs.sort(key=lambda s: -(s[0][0] - out_size[s[1]]))  # largest (peak - result) first
        held = peak = 0
        order: list[int] = []
        for (p, o), c in subs:
            peak = max(peak, held + p)  # evaluating c while earlier results are held
            held += out_size[c]
            order += o
        return max(peak, held + out_size[v]), order + [v]

    return solve(root)
```

```cpp
// Computing v needs all of its children's results in memory, plus room for its own result.
// Returns (peak memory, evaluation order), optimal among postorder schedules (Liu).
std::pair<long long, std::vector<int>> min_peak(const Graph& children,
                                                const std::vector<long long>& out_size,
                                                int root = 0) {
    using Result = std::pair<long long, std::vector<int>>;
    std::function<Result(int)> solve = [&](int v) {
        std::vector<std::pair<Result, int>> subs;  // (child's result, child)
        for (int c : children[v]) subs.push_back({solve(c), c});
        std::stable_sort(subs.begin(), subs.end(), [&](auto& x, auto& y) {  // largest first
            return x.first.first - out_size[x.second] > y.first.first - out_size[y.second];
        });
        long long held = 0, peak = 0;
        std::vector<int> order;
        for (auto& [res, c] : subs) {
            peak = std::max(peak, held + res.first);  // evaluating c while earlier results are held
            held += out_size[c];
            order.insert(order.end(), res.second.begin(), res.second.end());
        }
        order.push_back(v);
        return Result{std::max(peak, held + out_size[v]), order};
    };
    return solve(root);
}
```

The peak at a node is the maximum of "results already held + the next child's peak" over the children, and finally "all children's results + this node's result".
The `P - R` ordering minimizes it, by an exchange argument: swapping two adjacent children into `P - R` order never increases the peak.

**Gotchas**:
- **This is optimal among postorder schedules**, which evaluate each subtree completely before starting the next. Interleaving subtrees can do better in some cases; Liu also gave an algorithm for that general case.
- **Only trees.** On DAGs (a result used by several ops, as with residual connections) minimizing peak memory is NP-hard, and ML compilers fall back to heuristics or ILP.
- **In-place ops** don't need room for a separate result, and outputs that alias inputs change the accounting.

**In the wild**:
- The original paper: Joseph W. H. Liu, ["On the storage requirement in the out-of-core multifrontal method for sparse factorization"](https://doi.org/10.1145/7921.11325), *ACM Transactions on Mathematical Software* 12(3), 1986. The ordering comes from sparse direct solvers, decades before ML compilers.

# 9. Sharding propagation {#sharding}

**Tells**: "the user annotated a few tensors; shard the rest", "GSPMD", "auto-sharding", "layout propagation".

In SPMD partitioning, each tensor is either split across devices along some dimension or replicated.
Users annotate a handful of tensors, and the compiler has to propagate shardings to everything else.
That's a dataflow fixpoint over the op graph, running both forward (from operands to results) and backward (from results to operands), with a rule per op:
- elementwise ops: the inputs and output share a sharding;
- a transpose permutes the split dimension;
- a matmul `a[m, k] @ b[k, n]` passes the sharding of `m` (from `a`) and `n` (from `b`) through to the output;
- a reduction over the split dimension leaves the result replicated, after an all-reduce.

```python
@dataclass
class Op:
    kind: Literal["elementwise", "transpose", "matmul", "reduce"]
    ins: list[str]  # matmul: [a, b] for a[m, k] @ b[k, n]
    out: str
    perm: list[int] = field(default_factory=list)  # transpose
    axis: int = -1  # reduce

Sharding = int | Literal["R"]  # the index of the dimension split across devices, or replicated

# annotated = {tensor: sharding} from the user
def propagate_shardings(ops: Sequence[Op],
                        annotated: Mapping[str, Sharding]) -> dict[str, Sharding]:
    sharding = dict(annotated)

    def rules(op: Op) -> list[tuple[str, Sharding]]:  # shardings implied by what's known
        if op.kind == "elementwise":
            ts = op.ins + [op.out]
            return [(t, sharding[s]) for s in ts if s in sharding for t in ts]
        r: list[tuple[str, Sharding]] = []
        if op.kind == "transpose":
            x = op.ins[0]
            if x in sharding:
                d = sharding[x]
                r.append((op.out, op.perm.index(d) if isinstance(d, int) else "R"))
            if op.out in sharding:
                d = sharding[op.out]
                r.append((x, op.perm[d] if isinstance(d, int) else "R"))
        elif op.kind == "matmul":  # a[m, k] @ b[k, n] = out[m, n]
            a, b = op.ins
            if sharding.get(a) == 0:
                r.append((op.out, 0))
            if sharding.get(b) == 1:
                r.append((op.out, 1))
            if sharding.get(op.out) == 0:
                r.append((a, 0))
            if sharding.get(op.out) == 1:
                r.append((b, 1))
        elif op.kind == "reduce" and op.ins[0] in sharding:
            d = sharding[op.ins[0]]  # reducing over the split dimension leaves it replicated
            r.append((op.out, d - (d > op.axis) if isinstance(d, int) and d != op.axis else "R"))
        return r

    changed = True
    while changed:  # assign each tensor the first sharding any rule proposes; never override
        changed = False
        for op in ops:
            for t, s in rules(op):
                if t not in sharding:
                    sharding[t] = s
                    changed = True
    return sharding
```

```cpp
struct Op {
    enum Kind { Elementwise, Transpose, Matmul, Reduce } kind;
    std::vector<std::string> ins;  // Matmul: {a, b} for a[m, k] @ b[k, n]
    std::string out;
    std::vector<int> perm = {};  // Transpose
    int axis = -1;               // Reduce
};

constexpr int REPLICATED = -1, UNKNOWN = -2;  // otherwise, a sharding is the split dimension

std::map<std::string, int> propagate_shardings(const std::vector<Op>& ops,
                                               std::map<std::string, int> sharding) {
    auto get = [&](const std::string& t) {
        auto it = sharding.find(t);
        return it == sharding.end() ? UNKNOWN : it->second;
    };
    auto rules = [&](const Op& op) {  // (tensor, sharding) pairs implied by what's known
        std::vector<std::pair<std::string, int>> r;
        switch (op.kind) {
        case Op::Elementwise: {
            std::vector<std::string> ts = op.ins;
            ts.push_back(op.out);
            for (auto& s : ts)
                if (get(s) != UNKNOWN)
                    for (auto& t : ts) r.push_back({t, get(s)});
            break;
        }
        case Op::Transpose: {
            const std::string& x = op.ins[0];
            if (int d = get(x); d != UNKNOWN) {
                auto pos = std::find(op.perm.begin(), op.perm.end(), d) - op.perm.begin();
                r.push_back({op.out, d == REPLICATED ? d : (int)pos});
            }
            if (int d = get(op.out); d != UNKNOWN)
                r.push_back({x, d == REPLICATED ? d : op.perm[d]});
            break;
        }
        case Op::Matmul: {
            const std::string &a = op.ins[0], &b = op.ins[1];
            if (get(a) == 0) r.push_back({op.out, 0});
            if (get(b) == 1) r.push_back({op.out, 1});
            if (get(op.out) == 0) r.push_back({a, 0});
            if (get(op.out) == 1) r.push_back({b, 1});
            break;
        }
        case Op::Reduce: {
            int d = get(op.ins[0]);
            if (d == UNKNOWN) break;
            bool gone = d == REPLICATED || d == op.axis;  // reduced away: needs an all-reduce
            r.push_back({op.out, gone ? REPLICATED : d - (d > op.axis)});
            break;
        }
        }
        return r;
    };
    for (bool changed = true; changed;) {  // first proposal wins; never override
        changed = false;
        for (const Op& op : ops)
            for (auto& [t, s] : rules(op))
                if (!sharding.count(t)) {
                    sharding[t] = s;
                    changed = true;
                }
    }
    return sharding;
}
```

**Gotchas**:
- **Conflicts.** Two neighbors can propose different shardings for the same tensor. This template keeps the first one; the compiler then inserts a reshard (a collective) on the losing edge. Real implementations order the propagation by priority (user annotations first, then by how much communication a choice would cost).
- **Contraction dimensions**: if both matmul operands are split along `k`, each device holds a *partial sum* of the output, which needs an all-reduce - a state this simple lattice doesn't represent.
- **Propagation vs search.** Propagation is a cheap heuristic. "Auto-sharding" systems (Alpa's intra-operator pass, for example) instead formulate the choice as an ILP over per-op sharding strategies, with communication costs on the edges.

**In the wild**:
- XLA's [`sharding_propagation.cc`](https://github.com/openxla/xla/blob/main/xla/hlo/transforms/sharding_propagation.cc)
- [Shardy](https://github.com/openxla/shardy), the MLIR-based successor

# 10. Pipeline stage partitioning {#pipeline}

**Tells**: "split the model across devices as pipeline stages", "balance the stages", "pipeline parallelism".

For pipeline parallelism, a model's layers are split, in order, into `k` stages on `k` devices.
Microbatches flow through the stages, so the throughput is limited by the slowest stage.
Minimizing the slowest stage over contiguous splits is the classic **linear partition** problem, and a short DP solves it.
`best[j][i]` is the best possible slowest stage when the first `i` layers are split into `j` stages; the last stage is some range `[s, i)`, so `best[j][i] = min over s of max(best[j-1][s], cost(s..i) + comm(i))`.

```python
# Split layers (kept in order) into at most k pipeline stages minimizing the slowest stage.
# comm[i] = cost of sending layer i's output to the next stage (paid by the sender).
# Returns (slowest stage, stages as half-open [first layer, last layer + 1) ranges).
def partition_stages(costs: Sequence[int], k: int,
                     comm: Sequence[int] | None = None) -> tuple[float, list[tuple[int, int]]]:
    n = len(costs)
    comm = comm or [0] * n
    pre = [0]
    for c in costs:
        pre.append(pre[-1] + c)
    INF = float("inf")
    best = [[INF] * (n + 1) for _ in range(k + 1)]  # best[j][i]: first i layers in j stages
    cut = [[0] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0
    for j in range(1, k + 1):
        for i in range(1, n + 1):
            for s in range(j - 1, i):  # the last stage is layers s .. i-1
                stage = pre[i] - pre[s] + (comm[i - 1] if i < n else 0)
                cand = max(best[j - 1][s], stage)
                if cand < best[j][i]:
                    best[j][i], cut[j][i] = cand, s
    j = min(range(1, k + 1), key=lambda j: best[j][n])
    value, stages, i = best[j][n], [], n
    while j:
        stages.append((cut[j][i], i))
        i, j = cut[j][i], j - 1
    return value, stages[::-1]
```

```cpp
// Split layers (kept in order) into at most k pipeline stages minimizing the slowest stage.
// comm[i] = cost of sending layer i's output to the next stage (paid by the sender).
// Returns (slowest stage, stages as [first layer, last layer + 1) ranges).
std::pair<long long, std::vector<std::pair<int, int>>> partition_stages(
    const std::vector<long long>& costs, int k, std::vector<long long> comm = {}) {
    int n = costs.size();
    if (comm.empty()) comm.assign(n, 0);
    std::vector<long long> pre(n + 1, 0);
    for (int i = 0; i < n; i++) pre[i + 1] = pre[i] + costs[i];
    const long long INF = LLONG_MAX / 4;
    std::vector<std::vector<long long>> best(k + 1, std::vector<long long>(n + 1, INF));
    std::vector<std::vector<int>> cut(k + 1, std::vector<int>(n + 1, 0));
    best[0][0] = 0;  // best[j][i]: the first i layers in j stages
    for (int j = 1; j <= k; j++)
        for (int i = 1; i <= n; i++)
            for (int s = j - 1; s < i; s++) {  // the last stage is layers s .. i - 1
                long long stage = pre[i] - pre[s] + (i < n ? comm[i - 1] : 0);
                long long cand = std::max(best[j - 1][s], stage);
                if (cand < best[j][i]) best[j][i] = cand, cut[j][i] = s;
            }
    int j = 1;
    for (int jj = 2; jj <= k; jj++)
        if (best[jj][n] < best[j][n]) j = jj;
    long long value = best[j][n];
    std::vector<std::pair<int, int>> stages;
    for (int i = n; j > 0; i = cut[j][i], j--) stages.push_back({cut[j][i], i});
    std::reverse(stages.begin(), stages.end());
    return {value, stages};
}
```

**Gotchas**:
- **Without communication costs**, binary search on the answer plus a greedy check ("can I fit everything into `k` stages of at most `X`?") is $$O(n \log \sum \text{cost})$$, much faster than this $$O(k n^2)$$ DP.
- **Memory limits.** A stage also has to fit in its device's memory, including activations stashed for in-flight microbatches. Add that as a feasibility check on each candidate stage.
- **Heterogeneous devices or non-chain models** break the simple DP. Alpa's stage construction, for example, runs a DP over both layer ranges and device sub-meshes.

**In the wild**:
- Alpa's [`stage_construction.py`](https://github.com/alpa-projects/alpa/blob/main/alpa/pipeline_parallel/stage_construction.py) (DP over layers and device sub-meshes)

# 11. Garbage collection as graph traversal {#gc}

**Tells**: "mark and sweep", "tri-color invariant", "write barrier", "copying collector", "Cheney".

A garbage collector finds everything reachable from the roots (globals, stacks, registers) and frees the rest: graph reachability on the heap.
**Tri-color marking** names the states of the traversal: white objects haven't been seen, gray ones have been seen but not scanned, and black ones have been scanned (all their pointers followed).
Marking moves objects from white to gray to black until no gray objects remain, and whatever is still white is garbage.

A **copying collector** does the traversal and the compaction at once.
Cheney's algorithm is a BFS in which **to-space itself is the queue**: copied objects are appended at the allocation pointer, a scan pointer walks behind it fixing up each copied object's fields, and the collection is done when the scan pointer catches up.
A forwarding pointer left in each moved object makes sure it's copied only once.

```python
# Tri-color marking: white = unseen, gray = to scan, black = scanned. Returns the live set.
def mark(roots: Iterable[T], refs: Mapping[T, Iterable[T]]) -> set[T]:
    black: set[T] = set()
    gray = list(dict.fromkeys(roots))
    seen = set(gray)  # gray or black
    while gray:
        o = gray.pop()
        black.add(o)
        for t in refs[o]:
            if t not in seen:  # white -> gray
                seen.add(t)
                gray.append(t)
    return black  # everything else is garbage

Ref = int | None  # an object id, or a null pointer

# heap[o] = o's fields. Copies live objects to to-space in BFS order; to-space itself is the
# queue. Returns (new roots, to-space), with objects renumbered.
def cheney(roots: Sequence[int],
           heap: Mapping[int, Sequence[Ref]]) -> tuple[list[Ref], list[list[Ref]]]:
    forward: dict[int, int] = {}  # forward[o] = o's new address (the forwarding pointer)
    to: list[list[Ref]] = []

    def copy(o: Ref) -> Ref:
        if o is None:
            return None
        if o not in forward:
            forward[o] = len(to)
            to.append(list(heap[o]))  # fields still hold from-space pointers for now
        return forward[o]

    new_roots = [copy(r) for r in roots]
    scan = 0
    while scan < len(to):  # the scan pointer chases the allocation pointer
        to[scan] = [copy(f) for f in to[scan]]
        scan += 1
    return new_roots, to
```

```cpp
// Tri-color marking: white = unseen, gray = found but not scanned, black = scanned.
// refs[o] = objects o points to. Returns the black (live) objects; the rest is garbage.
std::set<int> mark(const std::vector<int>& roots, const Graph& refs) {
    std::set<int> black, seen(roots.begin(), roots.end());  // seen = gray or black
    std::vector<int> gray(seen.begin(), seen.end());
    while (!gray.empty()) {
        int o = gray.back();
        gray.pop_back();
        black.insert(o);
        for (int t : refs[o])
            if (seen.insert(t).second) gray.push_back(t);  // white -> gray
    }
    return black;
}

// heap[o] = o's fields: object ids, or -1 for null. Copies live objects to to-space in BFS
// order; to-space itself is the queue. Returns (new roots, to-space), objects renumbered.
std::pair<std::vector<int>, Graph> cheney(const std::vector<int>& roots, const Graph& heap) {
    std::vector<int> forward(heap.size(), -1);  // forward[o] = o's new address
    Graph to;
    auto copy = [&](int o) {
        if (o == -1) return -1;
        if (forward[o] == -1) {
            forward[o] = to.size();
            to.push_back(heap[o]);  // fields still hold from-space pointers for now
        }
        return forward[o];
    };
    std::vector<int> new_roots;
    for (int r : roots) new_roots.push_back(copy(r));
    for (std::size_t scan = 0; scan < to.size(); scan++) {  // scan chases the allocation pointer
        std::vector<int> fields = to[scan];  // copy(): may grow `to`, invalidating references
        for (int& f : fields) f = copy(f);
        to[scan] = fields;
    }
    return {new_roots, to};
}
```

The interview question that follows is almost always **concurrent marking**: the program (the "mutator") keeps running while the collector marks.
An object can be lost if both of these happen:
1. the mutator stores a pointer to a white object into a black object (which won't be scanned again);
2. and it deletes every other path to that white object from gray objects.

**Write barriers** prevent one of the two:
- Dijkstra's *insertion* barrier shades the white object gray when a pointer to it is stored;
- Yuasa's *deletion* barrier shades the old target gray when a pointer is overwritten.

Go uses a hybrid of both.

**Gotchas**:
- **The roots** include every stack, every register, and every global, and scanning stacks is often the expensive, stop-the-world part.
- **Cheney's BFS order** scatters linked structures across to-space, hurting locality. Depth-first copying, or hierarchical orderings, keep parents near their children.
- **Generational collectors** need a barrier for old-to-young pointers (a remembered set), so a minor collection can treat them as roots.
- **In C++**, `copy()` can grow the to-space vector while you hold a reference into it; the template copies the fields out first.

**In the wild**:
- Go's [`mgcmark.go`](https://github.com/golang/go/blob/master/src/runtime/mgcmark.go) (graying and blackening) and [`mbarrier.go`](https://github.com/golang/go/blob/master/src/runtime/mbarrier.go) (the hybrid Yuasa/Dijkstra write barrier)

# Cheat sheet {#cheat-sheet}

| If the interviewer says...                          | Reach for                                                   | Time |
|------------------------------------------------------|-------------------------------------------------------------|------|
| sea of nodes, place instructions, hoist invariants  | [Global code motion: early, late (dom-tree LCA), pick](#gcm) | $$O(n \cdot \text{depth})$$ |
| partial redundancy, PRE                             | [Lazy code motion: four dataflow problems](#lcm)            | four dataflow solves |
| which store does this load see?                     | [MemorySSA + clobber walk](#memoryssa)                      | SSA construction + walks |
| prologue / epilogue placement                       | [Shrink wrapping: nearest common (post-)dominators](#shrink-wrapping) | $$O(\text{depth})$$ per need block |
| reduce code size, repeated sequences                | [Suffix tree / suffix array + LCP](#outlining)              | $$O(n)$$ with a suffix tree |
| where does a split value live?                      | [Min cut](#spill-placement)                                 | max-flow cost |
| block frequencies from branch probabilities         | [Linear system / loop scaling](#block-frequency)            | $$O(n^3)$$ / linear |
| minimize peak memory of a tree of ops               | [Liu: children by decreasing peak − result](#liu)           | $$O(n \log n)$$ |
| shard everything from a few annotations             | [Dataflow propagation with per-op rules](#sharding)         | fixpoint over ops |
| balance pipeline stages                             | [Linear partition DP](#pipeline)                            | $$O(k n^2)$$ |
| mark-and-sweep, copying GC, write barriers          | [Tri-color marking / Cheney's BFS](#gc)                     | $$O(\text{live heap})$$ |
