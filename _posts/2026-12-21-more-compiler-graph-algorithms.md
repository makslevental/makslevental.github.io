---
layout: post
date: 2026-12-21 00:03:00
published: true
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: More graph algorithms for compiler engineering interviews
tags: [compilers, algorithms]
measure: 920px
render_with_liquid: false
---

**TL;DR**: Ten more graph problems from real compilers: lowering φ-nodes, register-optimal evaluation order, e-graphs, difference constraints, profiling, code layout, control dependence, interprocedural dataflow, escape analysis, and SSA liveness.
<!--more-->

This is the third post in a series.
[The first](/graph-leetcode-patterns/) covered the LeetCode graph patterns, and [the second](/compiler-graph-algorithms/) covered the core compiler graph algorithms: dominators, SSA construction, loops, SCCs, dataflow, and so on.
This one picks up the topics that are a little less standard, but that come up regularly in backend, HLS, and ML-compiler interviews.
The format is the same as before: tells, a template in Python and C++, gotchas, and pointers to production implementations (LLVM links are pinned to [`llvmorg-23.1.8`](https://github.com/llvm/llvm-project/tree/llvmorg-23.1.8)).

# Preliminaries {#preliminaries}

The conventions are the same as in the previous post: blocks are integers, `succ[b]` lists block `b`'s successors, and the entry block is `0`.
Section 7 reuses `dominators` and `dominance_frontiers` from [the previous post](/compiler-graph-algorithms/#dominators).

```python
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from functools import cache
from typing import TypeVar

# dominators() and dominance_frontiers() are from the previous post

T = TypeVar("T", bound=Hashable)
Graph = Sequence[Sequence[int]]  # succ[b] = successors of block b
```

```cpp
#include <algorithm>
#include <cstddef>
#include <functional>
#include <iterator>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using Graph = std::vector<std::vector<int>>;  // succ[u] = successors of block u
```

# 1. Sequentializing parallel copies {#parallel-copies}

**Tells**: "lower φ-nodes to copies", "translate out of SSA", "parallel moves", "the swap problem".

Leaving SSA form, a φ-node at the top of block B turns into a copy at the end of each predecessor: `x = φ(a from P1, b from P2)` becomes `x = a` at the end of P1 and `x = b` at the end of P2.
But all the φs at the top of a block execute *simultaneously*, so the copies on each edge form a **parallel copy**: a set of assignments `dst ← src` that read all their sources before writing any destination.
Emitting them one at a time in arbitrary order is wrong: `(a, b) := (b, a)` emitted as `a = b; b = a` leaves both equal to the old `b`.

As a graph, draw an edge `src → dst` for each copy.
Every location is written at most once, so each node has at most one incoming edge, and the graph is a set of cycles with trees hanging off them (the reverse of the functional graphs from the LeetCode post).
The algorithm works from the leaves:
- A copy whose destination nobody still needs to read can go right now. Emitting it may, in turn, free up its source.
- When only cycles are left, save one location in a temporary, point its reader at the temporary, and continue.

```python
# copies = {dst: src}, all executed at once. Returns an equivalent list of (dst, src) moves.
def sequentialize(copies: Mapping[str, str], tmp: str = "tmp") -> list[tuple[str, str]]:
    pending = {d: s for d, s in copies.items() if d != s}
    readers: defaultdict[str, int] = defaultdict(int)  # pending copies that still read each loc
    for s in pending.values():
        readers[s] += 1
    ready = [d for d in pending if readers[d] == 0]  # safe to overwrite: nobody reads them
    moves = []
    while pending:
        while ready:
            d = ready.pop()
            s = pending.pop(d)
            moves.append((d, s))
            readers[s] -= 1
            if readers[s] == 0 and s in pending:  # s has been read: now it can be overwritten
                ready.append(s)
        if pending:  # only disjoint cycles are left: save one location to break its cycle
            d = next(iter(pending))
            moves.append((tmp, d))
            for x in pending:
                if pending[x] == d:
                    pending[x] = tmp
            readers[tmp], readers[d] = readers[d], 0
            ready.append(d)
    return moves
```

```cpp
// copies[dst] = src, all executed at once. Returns an equivalent sequence of (dst, src) moves.
std::vector<std::pair<std::string, std::string>> sequentialize(
    std::map<std::string, std::string> copies, const std::string& tmp = "tmp") {
    for (auto it = copies.begin(); it != copies.end();)  // drop self-copies
        it = it->first == it->second ? copies.erase(it) : std::next(it);
    std::map<std::string, int> readers;  // pending copies that still read each location
    for (auto& [d, s] : copies) readers[s]++;
    std::vector<std::string> ready;  // safe to overwrite: nobody reads them anymore
    for (auto& [d, s] : copies)
        if (readers[d] == 0) ready.push_back(d);
    std::vector<std::pair<std::string, std::string>> moves;
    while (!copies.empty()) {
        while (!ready.empty()) {
            std::string d = ready.back();
            ready.pop_back();
            std::string s = copies[d];
            copies.erase(d);
            moves.push_back({d, s});
            if (--readers[s] == 0 && copies.count(s)) ready.push_back(s);  // s has been read
        }
        if (!copies.empty()) {  // only disjoint cycles are left: save one location to break one
            std::string d = copies.begin()->first;
            moves.push_back({tmp, d});
            for (auto& [x, s] : copies)
                if (s == d) s = tmp;
            readers[tmp] = readers[d];
            readers[d] = 0;
            ready.push_back(d);
        }
    }
    return moves;
}
```

This emits one move per copy plus one per cycle, which is the minimum with a single temporary.
With a swap instruction (e.g. x86's `xchg`), a cycle of length `k` takes `k - 1` swaps and no temporary.

**Gotchas**:
- **Drop self-copies** (`a ← a`) first, or they look like cycles of length one.
- **Fan-out is fine.** One source can feed several destinations; the reader counts handle it.
- **Critical edges.** The copies for edge `P → B` go at the end of `P`, but if `P` has other successors they'd run on those paths too. Split critical edges first. (Briggs et al.'s *lost-copy problem* is caused by exactly this, and their *swap problem* is a cyclic parallel copy emitted in the wrong order.)
- **No free register for the temporary?** Use a swap, or a stack slot.

**In the wild**:
- LLVM's [`PHIElimination.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/PHIElimination.cpp) (lowers machine φs to copies)
- GCC's [`tree-outof-ssa.cc`](https://github.com/gcc-mirror/gcc/blob/master/gcc/tree-outof-ssa.cc) (`elim_graph`)
- regalloc2's [`moves.rs`](https://github.com/bytecodealliance/regalloc2/blob/main/src/moves.rs) (`ParallelMoves`, used by Cranelift)

# 2. Sethi-Ullman numbering {#sethi-ullman}

**Tells**: "the minimum number of registers to evaluate this expression", "which operand should be evaluated first?", "Ershov numbers".

On a machine where every operation reads two registers and writes one, how many registers does an expression tree need?
A leaf needs one (to load it into).
For an operator whose children need `l` and `r` registers:
- if `l != r`, evaluate the needier child first; its result then sits in one register while the other child uses the rest, so the node needs `max(l, r)`;
- if `l == r`, whichever goes first, its result occupies a register while the second needs all `r`, so the node needs `l + 1`.

Code generation follows the same rule, evaluating the needier child first:

```python
Expr = tuple[str, str] | tuple[str, "Expr", "Expr"]  # ("leaf", name) | (op, left, right)

@cache
def need(tree: Expr) -> int:
    if len(tree) == 2:  # a leaf
        return 1
    _, left, right = tree
    l, r = need(left), need(right)
    return max(l, r) if l != r else l + 1

# Evaluate tree into regs[0], using only regs; needs len(regs) >= need(tree).
def gen(tree: Expr, regs: Sequence[str], code: list[tuple[str, ...]]) -> None:
    if len(tree) == 2:
        code.append(("load", regs[0], tree[1]))
        return
    op, left, right = tree
    if need(left) >= need(right):  # the needier subtree goes first
        gen(left, regs, code)
        gen(right, regs[1:], code)
        code.append((op, regs[0], regs[0], regs[1]))
    else:
        gen(right, regs, code)
        gen(left, regs[1:], code)
        code.append((op, regs[0], regs[1], regs[0]))
```

```cpp
struct Expr {
    std::string op;               // the variable name, for leaves
    std::vector<Expr> kids = {};  // empty for leaves, two for operators
};

int need(const Expr& e) {  // recomputed on every call here; cache it in the node in real code
    if (e.kids.empty()) return 1;
    int l = need(e.kids[0]), r = need(e.kids[1]);
    return l != r ? std::max(l, r) : l + 1;
}

struct Instr {
    std::string op;
    int dst, lhs, rhs;  // registers (lhs and rhs are -1 for "load")
    std::string var;    // for "load"
};

// Evaluate e into regs[0], using only registers in regs; requires regs.size() >= need(e).
void gen(const Expr& e, std::span<const int> regs, std::vector<Instr>& code) {
    if (e.kids.empty()) {
        code.push_back({"load", regs[0], -1, -1, e.op});
        return;
    }
    const Expr &left = e.kids[0], &right = e.kids[1];
    if (need(left) >= need(right)) {  // the needier subtree goes first
        gen(left, regs, code);
        gen(right, regs.subspan(1), code);
        code.push_back({e.op, regs[0], regs[0], regs[1], ""});
    } else {
        gen(right, regs, code);
        gen(left, regs.subspan(1), code);
        code.push_back({e.op, regs[0], regs[1], regs[0], ""});
    }
}
```

Evaluating the needier subtree first is optimal: no order that evaluates each subtree in one go uses fewer registers.
If the tree needs more than the `k` registers you have, evaluate a subtree that needs `k` or more into memory first, then continue.

**Gotchas**:
- **Evaluation order isn't operand order.** When the right child goes first, its result lands in `regs[0]`, so the operation is emitted as `op regs[0], regs[1], regs[0]` to keep `left op right` correct for non-commutative operators.
- **Machine variants.** If the right operand can come straight from memory (x86's `add reg, mem`), a right leaf needs zero registers.
- **Only trees.** Shared subexpressions make an expression a DAG, and generating optimal code for DAGs is NP-complete (Aho, Johnson and Ullman).
- LLVM's pre-register-allocation SelectionDAG scheduler still uses Sethi-Ullman numbers as a register-pressure priority.

**In the wild**:
- [`ScheduleDAGRRList.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/SelectionDAG/ScheduleDAGRRList.cpp) (`SethiUllmanNumbers`)

# 3. E-graphs and congruence closure {#egraphs}

**Tells**: "equality saturation", "e-graph", "congruence closure", "the phase-ordering problem", "egg".

Ordinary rewriting is destructive: once you rewrite `x * 2` to `x << 1`, the original is gone, so the order in which you apply rewrites changes what you can reach later (the phase-ordering problem).
An **e-graph** keeps many equivalent expressions at once.
It's a set of **e-classes** (sets of equivalent expressions), where each **e-node** is an operator applied to child *e-classes*, not child expressions.
A hashcons makes sure each e-node exists only once.

When a rewrite proves two classes equal, you merge them.
**Congruence** is then the subtle part: if `a ≡ b`, then `f(a) ≡ f(b)`.
Merging `a` and `b` can therefore make two *parent* e-nodes identical, and those parents' classes have to be merged too, which can cascade upwards.
That's the classic congruence closure problem (Downey, Sethi and Tarjan; Nelson and Oppen).
The insight of [egg](https://egraphs-good.github.io/) is to do many merges first and repair congruence once, in a `rebuild` step:

```python
ENode = tuple[str, *tuple[int, ...]]  # (op, child e-classes...)
Term = tuple[str, *tuple["Term", ...]]  # e.g. ("+", ("x",), ("y",))

class EGraph:
    def __init__(self) -> None:
        self.parent: list[int] = []  # union-find over e-class ids
        self.memo: dict[ENode, int] = {}  # hashcons: canonical e-node -> e-class
        # e-class -> [(e-node, e-class)] that use it as a child
        self.parents: defaultdict[int, list[tuple[ENode, int]]] = defaultdict(list)
        self.dirty: list[int] = []  # merged classes whose parents need repairing

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def canon(self, node: ENode) -> ENode:
        return (node[0], *(self.find(c) for c in node[1:]))

    def add(self, node: ENode) -> int:
        node = self.canon(node)
        if node in self.memo:
            return self.find(self.memo[node])
        c = len(self.parent)
        self.parent.append(c)
        self.memo[node] = c
        for child in node[1:]:
            self.parents[child].append((node, c))
        return c

    def add_expr(self, e: Term) -> int:
        return self.add((e[0], *(self.add_expr(k) for k in e[1:])))

    def merge(self, a: int, b: int) -> int:
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[b] = a
            self.parents[a].extend(self.parents.pop(b, []))
            self.dirty.append(a)
        return a

    def rebuild(self) -> None:  # restore congruence: same op + equal children => equal classes
        while self.dirty:
            todo, self.dirty = self.dirty, []
            for c in {self.find(c) for c in todo}:
                parents = self.parents.pop(c, [])
                for node, cls in parents:  # re-canonicalize the parents in the hashcons
                    self.memo.pop(node, None)
                    self.memo[self.canon(node)] = self.find(cls)
                fresh: dict[ENode, int] = {}
                for node, cls in parents:
                    node = self.canon(node)
                    if node in fresh:  # two parents became identical: merge their classes
                        self.merge(fresh[node], cls)
                    fresh[node] = self.find(cls)
                self.parents[self.find(c)].extend(fresh.items())
```

```cpp
class EGraph {
    using Node = std::pair<std::string, std::vector<int>>;  // (op, child e-classes)
    std::vector<int> parent;                                 // union-find over e-class ids
    std::map<Node, int> memo;  // hashcons: canonical e-node -> e-class
    std::map<int, std::vector<std::pair<Node, int>>> parents;  // e-class -> (e-node, e-class)s
    std::vector<int> dirty;  // merged classes whose parents need repairing

    Node canon(Node node) {
        for (int& c : node.second) c = find(c);
        return node;
    }

public:
    int find(int a) {
        while (parent[a] != a) {
            parent[a] = parent[parent[a]];
            a = parent[a];
        }
        return a;
    }

    int add(const std::string& op, std::vector<int> kids = {}) {
        Node node = canon({op, std::move(kids)});
        if (auto it = memo.find(node); it != memo.end()) return find(it->second);
        int c = parent.size();
        parent.push_back(c);
        memo[node] = c;
        for (int child : node.second) parents[child].push_back({node, c});
        return c;
    }

    int merge(int a, int b) {
        a = find(a), b = find(b);
        if (a == b) return a;
        parent[b] = a;
        auto moved = std::move(parents[b]);
        parents.erase(b);
        parents[a].insert(parents[a].end(), moved.begin(), moved.end());
        dirty.push_back(a);
        return a;
    }

    void rebuild() {  // restore congruence: same op + equal children => equal classes
        while (!dirty.empty()) {
            std::set<int> todo;
            for (int c : dirty) todo.insert(find(c));
            dirty.clear();
            for (int c : todo) {
                auto ps = std::move(parents[c]);
                parents.erase(c);
                for (auto& [node, cls] : ps) {  // re-canonicalize the parents in the hashcons
                    memo.erase(node);
                    memo[canon(node)] = find(cls);
                }
                std::map<Node, int> fresh;
                for (auto& [node, cls] : ps) {
                    Node key = canon(node);
                    auto it = fresh.find(key);
                    if (it != fresh.end()) merge(it->second, cls);  // identical parents: merge
                    fresh[key] = find(cls);
                }
                auto& dst = parents[find(c)];
                dst.insert(dst.end(), fresh.begin(), fresh.end());
            }
        }
    }
};
```

**Equality saturation** then means:
1. apply every rewrite rule everywhere it matches, merging the left- and right-hand sides;
2. rebuild;
3. repeat until nothing changes (saturation) or you hit a budget;
4. **extract** the cheapest expression from each e-class, with a bottom-up DP much like the instruction selection one in the previous post.

**Gotchas**:
- **Rebuild before you query.** Between merges and `rebuild`, the hashcons has stale keys (their children aren't canonical anymore), so lookups and pattern matches can miss.
- **Saturation might not terminate.** Associativity and commutativity blow the graph up, and a rule like `x → x * 1` grows it forever. Use node and iteration limits.
- **Extraction and cycles.** E-classes can be cyclic (`x ≡ x * 1`), so the "cheapest term" DP has to be iterated to a fixpoint. Optimal extraction when shared subterms count only once is NP-hard, which is why people use ILP for it.
- Cranelift's mid-end uses an *acyclic* e-graph ("aegraph"): it rewrites eagerly as nodes are created and keeps multiple equivalent values per class for extraction, instead of running to saturation.

**In the wild**:
- egg's [`egraph.rs`](https://github.com/egraphs-good/egg/blob/main/src/egraph.rs) (`rebuild`, `process_unions`)
- Cranelift's [`egraph/mod.rs`](https://github.com/bytecodealliance/wasmtime/blob/main/cranelift/codegen/src/egraph/mod.rs) (the aegraph)

# 4. Difference constraints and SDC scheduling {#difference-constraints}

**Tells**: "schedule operations with minimum and maximum timing constraints", "SDC scheduling", "HLS scheduling", "initiation interval", "RecMII".

A **difference constraint** has the form `x[j] - x[i] <= c`.
Turn each one into an edge `i → j` with weight `c`, and shortest-path distances from a virtual source satisfy every constraint, because shortest paths obey `dist[j] <= dist[i] + c`.
The system is infeasible exactly when that graph has a negative cycle: adding up the constraints around the cycle gives `0 <= (something negative)`.
So Bellman-Ford both solves the system and detects infeasibility:

```python
# constraints = [(i, j, c)] meaning x[j] - x[i] <= c. Returns a feasible x, or None.
def solve_difference_constraints(n: int,
                                 constraints: Sequence[tuple[int, int, int]]) -> list[int] | None:
    dist = [0] * n  # = a virtual source with a 0-weight edge to every variable
    for _ in range(n + 1):
        changed = False
        for i, j, c in constraints:
            if dist[i] + c < dist[j]:
                dist[j] = dist[i] + c
                changed = True
        if not changed:
            return dist
    return None  # still relaxing after n + 1 rounds: a negative cycle, so infeasible

# deps = [(u, v, latency, distance)]: v in iteration i + distance waits for u in iteration i.
def rec_mii(n: int, deps: Sequence[tuple[int, int, int, int]]) -> int | None:
    def feasible(ii: int) -> bool:  # start[u] + latency <= start[v] + ii * distance
        cons = [(v, u, ii * dist - lat) for u, v, lat, dist in deps]
        return solve_difference_constraints(n, cons) is not None

    lo, hi = 1, max(1, sum(lat for _, _, lat, _ in deps))
    if not feasible(hi):
        return None  # a dependence cycle inside a single iteration
    while lo < hi:  # feasibility is monotone in ii
        mid = (lo + hi) // 2
        if feasible(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo
```

```cpp
struct Constraint {
    int i, j;
    long long c;  // x[j] - x[i] <= c
};

std::optional<std::vector<long long>> solve_difference_constraints(
    int n, const std::vector<Constraint>& cons) {
    std::vector<long long> dist(n, 0);  // = a virtual source with a 0-weight edge to everyone
    for (int round = 0; round <= n; round++) {
        bool changed = false;
        for (auto [i, j, c] : cons) {
            if (dist[i] + c < dist[j]) {
                dist[j] = dist[i] + c;
                changed = true;
            }
        }
        if (!changed) return dist;
    }
    return std::nullopt;  // still relaxing after n + 1 rounds: a negative cycle, so infeasible
}

struct Dep {
    int u, v, latency, distance;  // v in iteration i + distance waits for u in iteration i
};

std::optional<int> rec_mii(int n, const std::vector<Dep>& deps) {
    auto feasible = [&](int ii) {  // start[u] + latency <= start[v] + ii * distance
        std::vector<Constraint> cons;
        for (auto [u, v, lat, dist] : deps) cons.push_back({v, u, (long long)ii * dist - lat});
        return solve_difference_constraints(n, cons).has_value();
    };
    int lo = 1, hi = 0;
    for (const Dep& d : deps) hi += d.latency;
    hi = std::max(hi, 1);
    if (!feasible(hi)) return std::nullopt;  // a dependence cycle inside a single iteration
    while (lo < hi) {  // feasibility is monotone in ii
        int mid = (lo + hi) / 2;
        if (feasible(mid)) hi = mid;
        else lo = mid + 1;
    }
    return lo;
}
```

This is the core of **SDC scheduling** in high-level synthesis (Cong and Zhang).
Each operation gets a start cycle `s`.
A data dependence `u → v` with latency `L` is `s[v] - s[u] >= L`, a maximum-latency constraint is `s[v] - s[u] <= d`, and so on: everything is a difference constraint.
Optimizing an objective over such a system is a linear program whose constraint matrix is totally unimodular, so the LP solution is automatically integral.

For **modulo scheduling** (software pipelining), a loop-carried dependence from `u` to `v`, `distance` iterations later, says `s[v] + distance · II >= s[u] + latency`, where II is the initiation interval: the number of cycles between starting successive iterations.
For a fixed II these are difference constraints, and II is feasible iff there's no negative cycle.
Feasibility only improves as II grows, so `rec_mii` binary searches for the smallest feasible II.
That's the **recurrence-constrained minimum II**, equal to the maximum over dependence cycles of `⌈total latency / total distance⌉`.
The lower bound a modulo scheduler starts from is `MII = max(ResMII, RecMII)`.

**Gotchas**:
- **Normalize the solution.** Bellman-Ford from a virtual source with 0-weight edges produces values `<= 0`. Shift everything by `-min(x)` to get start cycles `>= 0`.
- **A cycle with total distance 0** is a dependence cycle within a single iteration, and no II can satisfy it.
- **Resource constraints aren't difference constraints.** ResMII (operations per resource type divided by the number of units) is computed separately, and SDC handles resources heuristically or through ILP.
- Binary search costs a factor of `log(total latency)`. Karp's or Howard's algorithm computes the maximum cycle ratio directly.
- Retiming (Leiserson and Saxe) is another classic difference-constraint problem.

**In the wild**:
- [`MachinePipeliner.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/MachinePipeliner.cpp) (`calculateRecMII`)
- CIRCT's [`SimplexSchedulers.cpp`](https://github.com/llvm/circt/blob/main/lib/Scheduling/SimplexSchedulers.cpp) (LP-based schedulers; its modulo scheduler gets RecMII as a by-product)

# 5. Profiling: spanning trees and Ball-Larus paths {#profiling}

**Tells**: "minimize instrumentation overhead", "edge profiling", "path profiling", "where do I put the counters?", "Ball-Larus".

**Edge profiling.** Add a virtual edge from the exit block back to the entry, and every block's incoming count equals its outgoing count (flow conservation).
That means the counts on the edges of any spanning tree can be *computed* from the counts on the other edges.
So you only need counters on the edges that aren't in a spanning tree: `E - (V - 1)` of them.
And since every counter costs time when it executes, you want the tree to contain the hottest edges, so the counters land on cold ones: a **maximum** spanning tree, built with Kruskal's algorithm from the LeetCode post.
Afterwards, recover the missing counts by repeatedly finding a block with only one unknown edge:

```python
# edges = [(u, v)], including a virtual exit -> entry edge; weight = estimated frequency.
# Returns the edges to instrument: those not in a maximum spanning tree.
def place_counters(n: int, edges: Sequence[tuple[int, int]], weight: Sequence[int]) -> list[int]:
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    instrument = []
    for e in sorted(range(len(edges)), key=lambda e: -weight[e]):  # Kruskal, heaviest first
        u, v = map(find, edges[e])
        if u == v:
            instrument.append(e)  # would close a cycle: count it at runtime
        else:
            parent[u] = v
    return sorted(instrument)

# counted = {edge: count} for the instrumented edges
def recover_counts(n: int, edges: Sequence[tuple[int, int]],
                   counted: Mapping[int, int]) -> dict[int, int]:
    count = dict(counted)
    while len(count) < len(edges):
        for b in range(n):  # a block with one unknown incident edge: conservation gives it
            unknown = [e for e, (u, v) in enumerate(edges) if e not in count and b in (u, v)]
            if len(unknown) != 1:
                continue
            e = unknown[0]
            inflow = sum(count[f] for f, (u, v) in enumerate(edges) if v == b and f in count)
            outflow = sum(count[f] for f, (u, v) in enumerate(edges) if u == b and f in count)
            count[e] = outflow - inflow if edges[e][1] == b else inflow - outflow
    return count
```

```cpp
using Edges = std::vector<std::pair<int, int>>;

// edges include a virtual exit -> entry edge; weight = estimated frequency.
// Returns the edges to instrument: those not in a maximum spanning tree.
std::vector<int> place_counters(int n, const Edges& edges, const std::vector<int>& weight) {
    std::vector<int> parent(n), order(edges.size()), instrument;
    std::iota(parent.begin(), parent.end(), 0);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return weight[a] > weight[b]; });
    auto find = [&](int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };
    for (int e : order) {  // Kruskal, heaviest first
        int u = find(edges[e].first), v = find(edges[e].second);
        if (u == v) instrument.push_back(e);  // would close a cycle: count it at runtime
        else parent[u] = v;
    }
    std::sort(instrument.begin(), instrument.end());
    return instrument;
}

// count[e] is known for instrumented edges; flow conservation recovers the rest.
std::map<int, long long> recover_counts(int n, const Edges& edges, std::map<int, long long> count) {
    while (count.size() < edges.size()) {
        for (int b = 0; b < n; b++) {  // a block with one unknown incident edge
            int unknown = -1, num_unknown = 0;
            long long inflow = 0, outflow = 0;
            for (int e = 0; e < (int)edges.size(); e++) {
                auto [u, v] = edges[e];
                if (u != b && v != b) continue;
                if (!count.count(e)) {
                    unknown = e;
                    num_unknown++;
                    continue;
                }
                if (v == b) inflow += count[e];
                if (u == b) outflow += count[e];
            }
            if (num_unknown == 1)
                count[unknown] = edges[unknown].second == b ? outflow - inflow : inflow - outflow;
        }
    }
    return count;
}
```

**Path profiling** (Ball and Larus) counts whole acyclic paths through the function, not just edges.
The trick is to give every entry-to-exit path a unique id in `0 .. N-1` using increments on edges.
Process the DAG in reverse topological order.
The exit has one path; each other block `v` has as many paths as all its successors combined.
The edge to `v`'s `i`-th successor gets the increment "number of paths through the first `i - 1` successors".
At runtime, one register accumulates the increments along the path taken, and at the exit you bump `count[r]`:

```python
# succ = a DAG with one entry and one exit. Returns (number of paths, increment per edge):
# summing the increments along any entry -> exit path gives a unique id in [0, num_paths).
def ball_larus(succ: Graph, entry: int,
               exit_block: int) -> tuple[int, dict[tuple[int, int], int]]:
    order: list[int] = []
    seen = {entry}
    stack: list[tuple[int, Iterator[int]]] = [(entry, iter(succ[entry]))]
    while stack:  # postorder: successors before predecessors
        u, it = stack[-1]
        v = next(it, None)
        if v is None:
            order.append(u)
            stack.pop()
        elif v not in seen:
            seen.add(v)
            stack.append((v, iter(succ[v])))
    num_paths: dict[int, int] = {}
    inc: dict[tuple[int, int], int] = {}
    for v in order:
        if v == exit_block:
            num_paths[v] = 1
            continue
        num_paths[v] = 0
        for w in succ[v]:
            inc[v, w] = num_paths[v]  # paths through earlier successors come first
            num_paths[v] += num_paths[w]
    return num_paths[entry], inc
```

```cpp
// succ = a DAG with one entry and one exit. Returns (number of paths, increment per edge):
// summing the increments along any entry -> exit path gives a unique id in [0, num_paths).
std::pair<long long, std::map<std::pair<int, int>, long long>> ball_larus(const Graph& succ,
                                                                          int entry,
                                                                          int exit_block) {
    int n = succ.size();
    std::vector<int> order;
    std::vector<bool> seen(n);
    std::vector<std::pair<int, std::size_t>> stack = {{entry, 0}};
    seen[entry] = true;
    while (!stack.empty()) {  // postorder: successors before predecessors
        auto& [u, i] = stack.back();
        if (i == succ[u].size()) {
            order.push_back(u);
            stack.pop_back();
            continue;
        }
        int v = succ[u][i++];
        if (!seen[v]) {
            seen[v] = true;
            stack.push_back({v, 0});
        }
    }
    std::vector<long long> num_paths(n, 0);
    std::map<std::pair<int, int>, long long> inc;
    for (int v : order) {
        if (v == exit_block) {
            num_paths[v] = 1;
            continue;
        }
        for (int w : succ[v]) {
            inc[{v, w}] = num_paths[v];  // paths through earlier successors come first
            num_paths[v] += num_paths[w];
        }
    }
    return {num_paths[entry], inc};
}
```

**Gotchas**:
- **The spanning tree ignores edge direction**, and self-loops always need a counter (they'd close a cycle).
- **Don't forget the exit → entry edge**: without it, the entry and exit blocks break flow conservation.
- **Critical edges.** A counter on a critical edge needs the edge split to have somewhere to put it. LLVM multiplies critical edges' weights by 1000 so they tend to end up in the tree, where they need no counter.
- **Loops** in path profiling: replace each back edge `u → h` with dummy edges `entry → h` and `u → exit`, so paths are at most one iteration long.
- **The number of paths can be exponential.** Use a hash table, not an array, when it's large.

**In the wild**:
- [`CFGMST.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Transforms/Instrumentation/CFGMST.h) (LLVM's spanning tree for counter placement: union-find, heaviest edges first) and [`PGOInstrumentation.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Instrumentation/PGOInstrumentation.cpp)

# 6. Code layout {#code-layout}

**Tells**: "basic block placement", "maximize fallthroughs", "i-cache and iTLB misses", "function reordering", "Pettis-Hansen", "ext-TSP".

A taken branch costs something; falling through to the next block in memory is free.
So you want to order blocks so that hot edges become fallthroughs.
Maximizing the total weight of fallthrough edges is a variant of the traveling salesman problem, and NP-hard.
The classic heuristic is **Pettis and Hansen's** greedy chain merging:
1. Start with every block in its own chain.
2. Go through the edges, hottest first. For each edge `u → v`, if `u` ends a chain and `v` starts a different one, glue the chains together.
3. Lay out the entry's chain first, then the rest, hottest first.

```python
# freq = {(u, v): how often the edge is taken}. Greedy (Pettis-Hansen style) chain merging.
def chain_layout(n: int, freq: Mapping[tuple[int, int], int], entry: int = 0) -> list[int]:
    chain_of = list(range(n))
    chains = {b: [b] for b in range(n)}
    for (u, v), _ in sorted(freq.items(), key=lambda kv: -kv[1]):
        cu, cv = chain_of[u], chain_of[v]
        if cu == cv or chains[cu][-1] != u or chains[cv][0] != v or v == entry:
            continue  # u must end one chain and v start another; the entry stays first
        chains[cu].extend(chains[cv])
        for b in chains.pop(cv):
            chain_of[b] = cu
    heat = {c: max((f for (u, v), f in freq.items() if chain_of[v] == c), default=0)
            for c in chains}
    rest = sorted((c for c in chains if c != chain_of[entry]), key=lambda c: -heat[c])
    return [b for c in [chain_of[entry]] + rest for b in chains[c]]
```

```cpp
// freq[(u, v)] = how often edge u -> v is taken. Greedy (Pettis-Hansen style) chain merging.
std::vector<int> chain_layout(int n, const std::map<std::pair<int, int>, int>& freq,
                              int entry = 0) {
    std::vector<int> chain_of(n);
    std::map<int, std::vector<int>> chains;
    for (int b = 0; b < n; b++) {
        chain_of[b] = b;
        chains[b] = {b};
    }
    std::vector<std::pair<std::pair<int, int>, int>> hot(freq.begin(), freq.end());
    std::stable_sort(hot.begin(), hot.end(),
                     [](auto& a, auto& b) { return a.second > b.second; });
    for (auto& [edge, f] : hot) {
        auto [u, v] = edge;
        int cu = chain_of[u], cv = chain_of[v];
        // u must end one chain and v start another; the entry stays first
        if (cu == cv || chains[cu].back() != u || chains[cv].front() != v || v == entry) continue;
        for (int b : chains[cv]) {
            chains[cu].push_back(b);
            chain_of[b] = cu;
        }
        chains.erase(cv);
    }
    std::map<int, int> heat;  // chain -> its hottest incoming edge
    for (auto& [edge, f] : freq) {
        int c = chain_of[edge.second];
        heat[c] = std::max(heat[c], f);
    }
    std::vector<int> rest;
    for (auto& [c, blocks] : chains)
        if (c != chain_of[entry]) rest.push_back(c);
    std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return heat[a] > heat[b]; });
    std::vector<int> layout = chains[chain_of[entry]];
    for (int c : rest) layout.insert(layout.end(), chains[c].begin(), chains[c].end());
    return layout;
}
```

**Ext-TSP** (Newell and Pupyrev) refines the objective: it also gives partial credit to *short* forward and backward jumps, which are nearly as cheap as fallthroughs for the i-cache, and merges chains by the best gain in that score.
**Function ordering** is the same idea one level up, on the call graph: hfsort / C3 (call-chain clustering) merges a caller's cluster with its hottest callee's cluster, up to a size limit (about a page).

**Gotchas**:
- **The entry block stays first.** It's the function's address.
- **Loops**: rotating a loop so its exit test sits at the bottom turns the back edge into the fallthrough-adjacent branch. LLVM's block placement does this explicitly.
- **Without a profile**, layout falls back on static branch-probability heuristics, and the results depend heavily on profile quality.
- **Hot/cold splitting** (moving never-executed blocks into a separate section) complements layout.

**In the wild**:
- [`CodeLayout.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Utils/CodeLayout.cpp) (ext-TSP for blocks; CDSort for functions) and [`MachineBlockPlacement.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/MachineBlockPlacement.cpp) (including loop rotation)
- BOLT's [`ReorderFunctions.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/bolt/lib/Passes/ReorderFunctions.cpp) and [`HFSort.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/bolt/lib/Passes/HFSort.cpp)

# 7. Control dependence, the PDG, and slicing {#control-dependence}

**Tells**: "program dependence graph", "program slicing", "aggressive dead code elimination", "which branches decide whether this runs?".

Block Y is **control-dependent** on block X if X has a successor Z such that Y post-dominates Z, but Y doesn't strictly post-dominate X.
In words: going one way out of X guarantees Y runs, going another way doesn't, so X's branch decides.
Computing it is one line on top of the previous post: control dependences are dominance frontiers in the *reversed* CFG.

```python
# cd[b] = blocks whose branch decides whether b executes (post-dominance frontier of b).
def control_dependence(succ: Graph) -> dict[int, set[int]]:
    n = len(succ)
    rev: list[list[int]] = [[] for _ in range(n + 1)]  # reversed CFG; node n is a virtual exit
    for u in range(n):
        for v in succ[u]:
            rev[v].append(u)
        if not succ[u]:
            rev[n].append(u)
    ipdom = dominators(rev, entry=n)  # dominators of the reversed CFG = post-dominators
    df = dominance_frontiers(rev, ipdom)
    return {b: df[b] for b in range(n)}

# deps[s] = statements s depends on (data or control)
def backward_slice(criterion: T, deps: Mapping[T, Iterable[T]]) -> set[T]:
    seen, work = {criterion}, [criterion]
    while work:
        for t in deps.get(work.pop(), ()):
            if t not in seen:
                seen.add(t)
                work.append(t)
    return seen
```

```cpp
// Uses dominators() and dominance_frontiers() from the previous post.
// cd[b] = blocks whose branch decides whether b executes (post-dominance frontier of b).
std::vector<std::set<int>> control_dependence(const Graph& succ) {
    int n = succ.size();
    Graph rev(n + 1);  // reversed CFG; node n is a virtual exit
    for (int u = 0; u < n; u++) {
        for (int v : succ[u]) rev[v].push_back(u);
        if (succ[u].empty()) rev[n].push_back(u);
    }
    std::vector<int> ipdom = dominators(rev, n);  // dominators of the reversed CFG
    std::vector<std::set<int>> cd = dominance_frontiers(rev, ipdom);
    cd.pop_back();  // drop the virtual exit
    return cd;
}

// deps[s] = statements s depends on (data or control)
std::set<int> backward_slice(int criterion, const std::map<int, std::vector<int>>& deps) {
    std::set<int> seen = {criterion};
    std::vector<int> work = {criterion};
    while (!work.empty()) {
        int s = work.back();
        work.pop_back();
        if (auto it = deps.find(s); it != deps.end())
            for (int t : it->second)
                if (seen.insert(t).second) work.push_back(t);
    }
    return seen;
}
```

The **program dependence graph** (Ferrante, Ottenstein and Warren) combines control-dependence edges with data-dependence (def-use) edges.
**Slicing** (Weiser) then becomes reachability: the backward slice of a statement - everything that can affect it - is everything it can reach by following dependences backwards.
**Aggressive dead code elimination** runs the same walk from the other end: assume everything is dead, mark the instructions with side effects live, and propagate liveness along data dependences and control dependences (a branch is live if a live block is control-dependent on it).

Related structure: **SESE regions** (single entry, single exit), organized into the program structure tree (Johnson, Pearson and Pingali), and **CFG structurization**, which GPU backends need because the hardware wants structured control flow.

**Gotchas**:
- **Infinite loops.** Blocks that can't reach an exit have no post-dominators, so this template computes no control dependences for them. LLVM's post-dominator tree adds virtual roots to handle them.
- **Control dependence isn't "lexically inside the if".** The block after the merge point isn't control-dependent on the branch.
- **Precise slicing** needs interprocedural and alias information; a slice built from an intraprocedural PDG alone can include far too much.

**In the wild**:
- [`ADCE.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/ADCE.cpp) (control dependences via the iterated *reverse* dominance frontier)
- [`RegionInfo.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/RegionInfo.h) (SESE regions), [`StructurizeCFG.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/StructurizeCFG.cpp), [`DDG.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/DDG.h) (data dependence graph)

# 8. IFDS: interprocedural dataflow as graph reachability {#ifds}

**Tells**: "interprocedural dataflow", "context sensitivity", "taint analysis", "realizable paths", "function summaries".

IFDS problems (Reps, Horwitz and Sagiv) are **i**nterprocedural, **f**inite, **d**istributive, **s**ubset problems: the facts are subsets of a finite set D, and the flow functions distribute over union.
Taint tracking, uninitialized variables, and reaching definitions all qualify.
Distributivity means each flow function is determined by what it does to individual facts, so it can be drawn as a small bipartite graph.
Glue those graphs together along the program and you get the **exploded supergraph**, whose nodes are `(program point, fact)` pairs.
A fact holds at a point iff its node is reachable from `(main's entry, 0)`, where `0` is a special "zero" fact that always holds and lets flow functions create facts out of nothing.

The catch is calls.
A path that enters a function from one call site and returns to a *different* call site isn't a real execution, and following it leaks facts between unrelated callers.
Only **realizable** paths count, where calls and returns match like parentheses.
The tabulation algorithm handles this with:
- **path edges** `(d1, n, d2)`: "if `d1` held at the start of `n`'s procedure, `d2` holds at `n`";
- **summaries**: a callee's start fact → exit fact pairs, computed once and reused at every call site that enters the callee with that fact.

```python
Fact = Hashable
PathEdge = tuple[Fact, int, Fact]  # (d1, n, d2): d2 holds at n if d1 held at the proc's start

# succ[n]: intraprocedural successors. calls[c] = (callee, return site) for call nodes.
# procs[p] = (start, exit). Flow functions map one fact to a set of facts.
def ifds(succ: Mapping[int, Sequence[int]], calls: Mapping[int, tuple[int, int]],
         procs: Mapping[int, tuple[int, int]], proc_of: Mapping[int, int], main: int,
         normal: Callable[[int, int, Fact], Iterable[Fact]],
         call: Callable[[int, Fact], Iterable[Fact]], ret: Callable[[int, Fact], Iterable[Fact]],
         call_to_ret: Callable[[int, Fact], Iterable[Fact]],
         zero: Fact = "0") -> defaultdict[int, set[Fact]]:
    path_edges: set[PathEdge] = set()
    work: list[PathEdge] = []

    def propagate(edge: PathEdge) -> None:
        if edge not in path_edges:
            path_edges.add(edge)
            work.append(edge)

    # (callee start, d) -> {(call, caller's d1, d at the call)}
    callers: defaultdict[tuple[int, Fact], set[tuple[int, Fact, Fact]]] = defaultdict(set)
    # (callee start, d at start) -> {d at callee exit}
    summaries: defaultdict[tuple[int, Fact], set[Fact]] = defaultdict(set)
    propagate((zero, procs[main][0], zero))
    while work:
        d1, n, d2 = work.pop()
        if n in calls:
            callee, ret_site = calls[n]
            start = procs[callee][0]
            for d3 in call(n, d2):
                callers[start, d3].add((n, d1, d2))
                propagate((d3, start, d3))
                for d4 in summaries[start, d3]:  # the callee was already analyzed for d3
                    for d5 in ret(n, d4):
                        propagate((d1, ret_site, d5))
            for d3 in call_to_ret(n, d2):
                propagate((d1, ret_site, d3))
        elif n == procs[proc_of[n]][1]:  # procedure exit: record a summary, return to callers
            start = procs[proc_of[n]][0]
            if d2 not in summaries[start, d1]:
                summaries[start, d1].add(d2)
                for c, d_caller, _ in callers[start, d1]:
                    for d5 in ret(c, d2):
                        propagate((d_caller, calls[c][1], d5))
        else:
            for m in succ[n]:
                for d3 in normal(n, m, d2):
                    propagate((d1, m, d3))
    facts: defaultdict[int, set[Fact]] = defaultdict(set)
    for _, n, d in path_edges:
        facts[n].add(d)
    return facts
```

```cpp
struct Icfg {
    Graph succ;                                // intraprocedural successors
    std::map<int, std::pair<int, int>> calls;  // call node -> (callee, return site)
    std::vector<std::pair<int, int>> procs;    // procedure -> (start node, exit node)
    std::vector<int> proc_of;                  // node -> its procedure
};

struct FlowFunctions {  // each maps one fact to a set of facts
    std::function<std::set<int>(int n, int m, int d)> normal;
    std::function<std::set<int>(int call, int d)> call, ret, call_to_ret;
};

// Fact 0 is the "zero" fact, which always holds. Returns facts[n].
std::vector<std::set<int>> ifds(const Icfg& g, int main_proc, const FlowFunctions& f) {
    using PathEdge = std::tuple<int, int, int>;  // (d1, n, d2): d2 at n if d1 at proc start
    std::set<PathEdge> path_edges;
    std::vector<PathEdge> work;
    auto propagate = [&](PathEdge e) {
        if (path_edges.insert(e).second) work.push_back(e);
    };
    // (callee start, d) -> {(call, caller's d1, d at the call)}
    std::map<std::pair<int, int>, std::set<std::tuple<int, int, int>>> callers;
    // (callee start, d at start) -> {d at callee exit}
    std::map<std::pair<int, int>, std::set<int>> summaries;
    propagate({0, g.procs[main_proc].first, 0});
    while (!work.empty()) {
        auto [d1, n, d2] = work.back();
        work.pop_back();
        if (auto it = g.calls.find(n); it != g.calls.end()) {
            auto [callee, ret_site] = it->second;
            int start = g.procs[callee].first;
            for (int d3 : f.call(n, d2)) {
                callers[{start, d3}].insert({n, d1, d2});
                propagate({d3, start, d3});
                for (int d4 : summaries[{start, d3}])  // the callee was already analyzed for d3
                    for (int d5 : f.ret(n, d4)) propagate({d1, ret_site, d5});
            }
            for (int d3 : f.call_to_ret(n, d2)) propagate({d1, ret_site, d3});
        } else if (n == g.procs[g.proc_of[n]].second) {  // exit: summarize, return to callers
            int start = g.procs[g.proc_of[n]].first;
            if (!summaries[{start, d1}].insert(d2).second) continue;
            for (auto [c, d_caller, d_call] : callers[{start, d1}])
                for (int d5 : f.ret(c, d2)) propagate({d_caller, g.calls.at(c).second, d5});
        } else {
            for (int m : g.succ[n])
                for (int d3 : f.normal(n, m, d2)) propagate({d1, m, d3});
        }
    }
    std::vector<std::set<int>> facts(g.succ.size());
    for (auto [d1, n, d] : path_edges) facts[n].insert(d);
    return facts;
}
```

This is fully context-sensitive for realizable paths, handles recursion naturally (summaries are a fixpoint), and runs in $$O(E \cdot \lvert D \rvert^3)$$.

**Gotchas**:
- **Don't forget the zero fact.** Without it, there's no way to generate a fact (e.g. at a "this value is tainted" source).
- **`call_to_ret`** carries facts the callee can't affect (typically about the caller's locals) around the call; facts about globals go through the callee. (The tests use only globals, so `call_to_ret` is empty there.)
- **Non-distributive problems** like full constant propagation (`x = y + z`) don't fit. IDE (Sagiv, Reps and Horwitz) extends IFDS with values on the edges and handles linear constant propagation.

**In the wild**:
- [Phasar](https://github.com/secure-software-engineering/phasar/blob/development/include/phasar/DataFlow/IfdsIde/Solver/IDESolver.h) (an IFDS/IDE framework on LLVM IR)

# 9. Escape analysis {#escape}

**Tells**: "allocate this object on the stack", "scalar replacement", "does this allocation escape?", "remove locks on thread-local objects".

An allocation **escapes** if it may outlive the function: it's stored somewhere reachable from a global, returned, or passed to code you can't see (which might do either).
Objects that don't escape can live on the stack, or be broken up into individual fields kept in registers (scalar replacement), and locks on them can be removed.

The basic analysis is reachability on top of points-to analysis: compute what each variable and each object's fields may point to, then mark everything reachable from the roots (globals, return values, arguments to unknown calls).
Whatever isn't marked doesn't escape:

```python
# stmts: ("new", p, site) | ("copy", p, q) | ("store", p, f, q) [p.f = q] | ("load", p, q, f)
# [p = q.f]. roots = variables that outlive the function (globals, the return value).
def escape_analysis(stmts: Sequence[tuple[str, ...]], roots: Iterable[str]) -> set[str]:
    pts: defaultdict[str, set[str]] = defaultdict(set)  # variable -> allocation sites
    heap: defaultdict[tuple[str, str], set[str]] = defaultdict(set)  # (site, field) -> sites
    changed = True

    def add(dst: set[str], src: set[str]) -> None:
        nonlocal changed
        if not src <= dst:
            dst |= src
            changed = True

    while changed:  # Andersen-style points-to, to a fixpoint
        changed = False
        for kind, *args in stmts:
            if kind == "new":
                add(pts[args[0]], {args[1]})
            elif kind == "copy":
                add(pts[args[0]], pts[args[1]])
            elif kind == "store":
                p, f, q = args
                for o in list(pts[p]):
                    add(heap[o, f], pts[q])
            elif kind == "load":
                p, q, f = args
                for o in list(pts[q]):
                    add(pts[p], heap[o, f])
    fields: defaultdict[str, set[str]] = defaultdict(set)  # site -> sites one field away
    for (o, _), targets in heap.items():
        fields[o] |= targets
    escaped = {o for r in roots for o in pts[r]}
    work = list(escaped)
    while work:  # anything reachable from an escaping object escapes too
        for t in fields[work.pop()]:
            if t not in escaped:
                escaped.add(t)
                work.append(t)
    return escaped  # every other allocation site can go on the stack
```

```cpp
struct PtrStmt {
    enum Kind { New, Copy, Store, Load } kind;
    // New: a = new b (b names the allocation site); Copy: a = b; Store: a.field = b;
    // Load: a = b.field
    std::string a, b, field;
};

// roots = variables that outlive the function (globals, the return value).
std::set<std::string> escape_analysis(const std::vector<PtrStmt>& stmts,
                                      const std::vector<std::string>& roots) {
    using Sites = std::set<std::string>;
    std::map<std::string, Sites> pts;                            // variable -> allocation sites
    std::map<std::pair<std::string, std::string>, Sites> heap;  // (site, field) -> sites
    bool changed = true;
    auto add = [&](Sites& dst, const Sites& src) {
        for (auto& s : src) changed |= dst.insert(s).second;
    };
    while (changed) {  // Andersen-style points-to, to a fixpoint
        changed = false;
        for (const PtrStmt& s : stmts) {
            switch (s.kind) {
            case PtrStmt::New: add(pts[s.a], {s.b}); break;
            case PtrStmt::Copy: add(pts[s.a], pts[s.b]); break;
            case PtrStmt::Store:
                for (auto& o : Sites(pts[s.a])) add(heap[{o, s.field}], pts[s.b]);
                break;
            case PtrStmt::Load:
                for (auto& o : Sites(pts[s.b])) add(pts[s.a], heap[{o, s.field}]);
                break;
            }
        }
    }
    std::map<std::string, Sites> fields;  // site -> sites reachable through one field
    for (auto& [key, targets] : heap) fields[key.first].insert(targets.begin(), targets.end());
    Sites escaped;
    std::vector<std::string> work;
    for (auto& r : roots)
        for (auto& o : pts[r])
            if (escaped.insert(o).second) work.push_back(o);
    while (!work.empty()) {  // anything reachable from an escaping object escapes too
        std::string o = work.back();
        work.pop_back();
        for (auto& t : fields[o])
            if (escaped.insert(t).second) work.push_back(t);
    }
    return escaped;  // every other allocation site can go on the stack
}
```

Choi et al.'s **connection graph** refines this with escape *states* (no escape, escapes through an argument, escapes globally) and per-method summaries, so calls don't have to be treated as "escapes".
Go's compiler builds a data-flow graph of locations whose edges are weighted by dereference counts (taking an address is -1, dereferencing +1) and walks it Bellman-Ford style from the roots: a location escapes if its *address* can flow into something that outlives the function.

**Gotchas**:
- **Calls.** Without summaries, every argument to a call escapes, which makes the analysis nearly useless. Interprocedural summaries are what make it work.
- **Flow insensitivity.** If an object escapes on any path, it's heap-allocated on all of them. Partial escape analysis (Graal) allocates lazily, only on the paths where the object actually escapes.
- **Stack allocation needs more than "doesn't escape"**: the size has to be known and bounded, and an allocation inside a loop can't grow the stack unboundedly.
- **Closures**: variables captured by a closure escape if the closure does.

**In the wild**:
- Go's [`escape.go`](https://github.com/golang/go/blob/master/src/cmd/compile/internal/escape/escape.go) and [`solve.go`](https://github.com/golang/go/blob/master/src/cmd/compile/internal/escape/solve.go) (the Bellman-Ford walk over dereference counts)
- HotSpot C2's [`escape.cpp`](https://github.com/openjdk/jdk/blob/master/src/hotspot/share/opto/escape.cpp) (connection graph)

# 10. Liveness on SSA without iteration {#ssa-liveness}

**Tells**: "compute liveness on SSA form", "do we need a fixpoint?", "liveness checking", "live-in sets for register allocation".

The previous post computed liveness with an iterative dataflow analysis.
On **strict SSA** there's a simpler way, because each variable has exactly one definition and it dominates every use.
For each use, walk backwards through predecessors, marking the variable live-in, and stop when you reach the defining block.
No fixpoint iteration is needed, and the total work is proportional to the total size of the live sets:

```python
# SSA: variable v is defined once, in def_block[v]. uses[v] = blocks that use v (for a phi
# operand, the corresponding predecessor block). Returns live_in[b].
def ssa_liveness(preds: Graph, def_block: Mapping[T, int],
                 uses: Mapping[T, Iterable[int]]) -> defaultdict[int, set[T]]:
    live_in: defaultdict[int, set[T]] = defaultdict(set)
    for v, blocks in uses.items():
        work = [b for b in blocks if b != def_block[v]]
        while work:  # walk backwards from each use until reaching the definition
            b = work.pop()
            if v in live_in[b]:
                continue
            live_in[b].add(v)
            work.extend(p for p in preds[b] if p != def_block[v])
    return live_in
```

```cpp
// SSA: variable v is defined once, in def_block[v]. uses[v] = blocks that use v (for a phi
// operand, the corresponding predecessor block). Returns live_in[b].
std::vector<std::set<int>> ssa_liveness(const Graph& preds, const std::vector<int>& def_block,
                                        const std::vector<std::set<int>>& uses) {
    std::vector<std::set<int>> live_in(preds.size());
    for (int v = 0; v < (int)uses.size(); v++) {
        std::vector<int> work;
        for (int b : uses[v])
            if (b != def_block[v]) work.push_back(b);
        while (!work.empty()) {  // walk backwards from each use until reaching the definition
            int b = work.back();
            work.pop_back();
            if (!live_in[b].insert(v).second) continue;
            for (int p : preds[b])
                if (p != def_block[v]) work.push_back(p);
        }
    }
    return live_in;
}
```

A φ operand counts as a use at the *end of the corresponding predecessor*, not in the φ's own block.
Live-out sets follow from live-in: `v` is live-out of `b` if it's live-in at a successor, or used by a φ in a successor along the edge from `b`.
For answering "is `v` live at point `q`?" without building sets at all, Boissinot et al.'s **liveness checking** uses the dominator tree plus precomputed loop and reachability information, which pays off when the program changes too often to keep live sets up to date.

**Gotchas**:
- **φ operands live on edges.** Treating a φ operand as a use in the φ's block makes it live-in along *every* incoming edge, which is wrong and inflates interference.
- **Uses in the defining block** don't make the variable live-in there, because the definition comes first. That includes a φ operand on a loop's back edge whose predecessor is the defining block.
- **Strict SSA only.** If some use isn't dominated by the definition (e.g. a value that's undefined on some paths), the backward walk can run past the definition's region.
- MLIR's `Liveness` analysis uses the iterative fixpoint version.

**In the wild**:
- LLVM's [`LiveVariables.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/LiveVariables.cpp) (`MarkVirtRegAliveInBlock`: the per-use backward walk for virtual registers)
- MLIR's [`Liveness.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/mlir/lib/Analysis/Liveness.cpp) (iterative)

# Cheat sheet {#cheat-sheet}

| If the interviewer says...                         | Reach for                                                     | Time |
|-----------------------------------------------------|---------------------------------------------------------------|------|
| lower φs, parallel moves, swap problem             | [Sequentialize parallel copies](#parallel-copies)             | $$O(n)$$ moves |
| fewest registers, evaluation order                  | [Sethi-Ullman numbering](#sethi-ullman)                       | $$O(n)$$ |
| equality saturation, phase ordering                 | [E-graph: union-find + hashcons + rebuild](#egraphs)          | near-linear per rebuild |
| timing constraints, HLS scheduling, II / RecMII     | [Difference constraints via Bellman-Ford](#difference-constraints) | $$O(VE)$$ per feasibility check |
| cheap instrumentation, path ids                     | [Max spanning tree + Ball-Larus numbering](#profiling)        | $$O(E \log E)$$ / $$O(V + E)$$ |
| block or function ordering, fallthroughs            | [Greedy chain merging](#code-layout)                          | $$O(E \log E)$$ |
| which branch decides, slicing, ADCE                 | [Post-dominance frontiers + reachability](#control-dependence) | $$O(V + E)$$ after post-dominators |
| context-sensitive interprocedural dataflow          | [IFDS tabulation](#ifds)                                      | $$O(E \cdot \lvert D \rvert^3)$$ |
| stack-allocate, scalar replacement                  | [Points-to + reachability from roots](#escape)                | points-to cost + $$O(V + E)$$ |
| liveness on SSA                                     | [Backward walks from uses](#ssa-liveness)                     | $$O(\text{size of live sets})$$ |
