---
layout: post
date: 2026-12-21 00:05:00
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: Still more graph algorithms for compiler engineering interviews
tags: [compilers, algorithms]
measure: 920px
render_with_liquid: false
---

**TL;DR**: The last batch: stream assignment via Dilworth's theorem, Dyck reachability, PBQP register allocation, SLP vectorization, peak memory on DAGs, HEFT, Belady spilling, devirtualization, HLS binding, superblocks, and reference-counting cycle collection.
<!--more-->

This is the fifth and last post in the series, after [the LeetCode patterns](/graph-leetcode-patterns/), [the core compiler algorithms](/compiler-graph-algorithms/), [the second batch](/more-compiler-graph-algorithms/), and [the third](/even-more-compiler-graph-algorithms/).
These are the more specialized ones, so several sections are follow-ups to earlier ones (Dyck reachability generalizes IFDS, DAG peak memory generalizes Liu's algorithm, HEFT extends list scheduling).
Same format as before: tells, Python and C++ templates, gotchas, and pointers to real implementations (LLVM links pinned to [`llvmorg-23.1.8`](https://github.com/llvm/llvm-project/tree/llvmorg-23.1.8)).

# Preliminaries {#preliminaries}

```python
import heapq
from collections import defaultdict, deque
from collections.abc import Callable, Hashable, Iterable, Mapping, MutableMapping, Sequence
from typing import TypeVar

T = TypeVar("T", bound=Hashable)
Graph = Sequence[Sequence[int]]  # succ[u] = successors of u
```

```cpp
#include <algorithm>
#include <climits>
#include <deque>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>

using Graph = std::vector<std::vector<int>>;  // succ[u] = successors of u
```

# 1. Minimum stream assignment: Dilworth's theorem {#streams}

**Tells**: "how many CUDA streams (or queues) do we need?", "maximize concurrency with the fewest streams", "minimum chain cover", "the width of a DAG".

Kernels on the same stream run in order; kernels on different streams can run concurrently, with events for the cross-stream dependencies.
To let every set of mutually independent kernels run at the same time, those kernels have to be on different streams, so you need at least as many streams as the DAG's **width** (its largest set of pairwise-independent kernels).
**Dilworth's theorem** says the width also equals the minimum number of chains (sequences of kernels, each depending on the previous) needed to cover all the kernels.
So that many streams always suffices: one per chain.

A minimum chain cover comes from bipartite matching on the transitive closure.
Put every kernel on both sides, connect `u` on the left to `v` on the right whenever `v` (transitively) depends on `u`, and find a maximum matching.
Each matched pair `u → v` means "`v` runs right after `u` on the same stream", and the number of chains is `n − |matching|`:

```python
# succ = a DAG of kernels, numbered in topological order. Returns (stream per kernel, count):
# the fewest streams that let every set of mutually independent kernels run concurrently.
def assign_streams(n: int, succ: Graph) -> tuple[list[int], int]:
    reach: list[set[int]] = [set() for _ in range(n)]  # transitive closure
    for u in reversed(range(n)):
        for v in succ[u]:
            reach[u] |= {v} | reach[v]
    match_right = [-1] * n  # bipartite matching: u (left) -> v (right) if v can follow u

    def augment(u: int, seen: set[int]) -> bool:  # Kuhn's augmenting path search
        for v in reach[u]:
            if v not in seen:
                seen.add(v)
                if match_right[v] == -1 or augment(match_right[v], seen):
                    match_right[v] = u
                    return True
        return False

    for u in range(n):
        augment(u, set())
    nxt = {u: v for v, u in enumerate(match_right) if u != -1}  # matched pairs form chains
    stream, count = [-1] * n, 0
    for u in range(n):
        if match_right[u] == -1:  # u starts a chain (nothing is matched into it)
            w: int | None = u
            while w is not None:
                stream[w] = count
                w = nxt.get(w)
            count += 1
    return stream, count
```

```cpp
// succ = a DAG of kernels, numbered in topological order. Returns (stream per kernel, count):
// the fewest streams that still let every set of independent kernels run concurrently.
std::pair<std::vector<int>, int> assign_streams(const Graph& succ) {
    int n = succ.size();
    std::vector<std::vector<bool>> reach(n, std::vector<bool>(n));  // transitive closure
    for (int u = n - 1; u >= 0; u--) {
        for (int v : succ[u]) {
            reach[u][v] = true;
            for (int w = 0; w < n; w++)
                if (reach[v][w]) reach[u][w] = true;
        }
    }
    std::vector<int> match_right(n, -1), next(n, -1);  // matching: u (left) -> v (right)
    std::vector<bool> seen;
    std::function<bool(int)> augment = [&](int u) {  // Kuhn's augmenting path search
        for (int v = 0; v < n; v++) {
            if (!reach[u][v] || seen[v]) continue;
            seen[v] = true;
            if (match_right[v] == -1 || augment(match_right[v])) {
                match_right[v] = u;
                return true;
            }
        }
        return false;
    };
    for (int u = 0; u < n; u++) {
        seen.assign(n, false);
        augment(u);
    }
    for (int v = 0; v < n; v++)  // matched pairs form chains
        if (match_right[v] != -1) next[match_right[v]] = v;
    std::vector<int> stream(n, -1);
    int count = 0;
    for (int u = 0; u < n; u++) {
        if (match_right[u] != -1) continue;  // u starts a chain (nothing is matched into it)
        for (int v = u; v != -1; v = next[v]) stream[v] = count;
        count++;
    }
    return {stream, count};
}
```

**Gotchas**:
- **Use the transitive closure**, not just the direct edges. With `a → c`, `b → c`, `c → d`, `c → e`, two chains suffice (`a, c, d` and `b, e`, since `e` depends on `b` through `c`), but covering with vertex-disjoint paths along direct edges takes three.
- **Kuhn's algorithm** is $$O(V \cdot E)$$ on the closure; Hopcroft-Karp is $$O(E \sqrt{V})$$.
- **Fewer streams isn't always better in practice**: hardware queues, kernel launch overhead, and contention for the GPU's resources all matter. XLA's GPU backend, for example, simply assigns execution streams round-robin.

**In the wild**:
- XLA's [`execution_stream_assignment.cc`](https://github.com/openxla/xla/blob/main/xla/backends/gpu/thunk_emitter/execution_stream_assignment.cc) (round-robin, for contrast)

# 2. CFL and Dyck reachability {#dyck}

**Tells**: "context-sensitive reachability", "matched calls and returns", "CFL reachability", "field-sensitive alias analysis".

[IFDS](/more-compiler-graph-algorithms/#ifds) only follows *realizable* paths, where calls and returns match.
That's an instance of a general problem: **CFL reachability**, where a path counts only if the labels along it spell a word in some context-free language.
The most common language is the **Dyck language** of balanced parentheses, with one parenthesis kind per call site (call = `(i`, return = `)i`) or per field (store into field `f` = `(f`, load from `f` = `)f`).
Then "may `p` point to what `q` points to?" and "can this value flow from here to there through matching calls?" both become Dyck reachability questions.

The algorithm is a worklist over **summary edges** `u ~> v` meaning "there's a balanced path from `u` to `v`".
Balanced paths are empty, plain edges, two balanced paths concatenated, or a balanced path wrapped in matching parentheses:

```python
Label = tuple[str, int] | None  # ("(", i) | (")", i) | None for a plain edge

# edges = [(u, v, label)]. Returns the pairs (u, v) connected by a path whose parentheses are
# balanced (each "(i" matched by a ")i").
def dyck_reachability(n: int, edges: Iterable[tuple[int, int, Label]]) -> set[tuple[int, int]]:
    opens_into: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)  # v -> [(u, i)]
    closes_from: defaultdict[int, list[tuple[int, int]]] = defaultdict(list)  # u -> [(v, i)]
    reach: set[tuple[int, int]] = set()
    work: list[tuple[int, int]] = []
    out_s: defaultdict[int, set[int]] = defaultdict(set)
    in_s: defaultdict[int, set[int]] = defaultdict(set)

    def add(u: int, v: int) -> None:
        if (u, v) not in reach:
            reach.add((u, v))
            out_s[u].add(v)
            in_s[v].add(u)
            work.append((u, v))

    for v in range(n):
        add(v, v)  # the empty path is balanced
    for u, v, label in edges:
        if label is None:
            add(u, v)
        elif label[0] == "(":
            opens_into[v].append((u, label[1]))
        else:
            closes_from[u].append((v, label[1]))
    while work:
        u, v = work.pop()  # a new balanced path u ~> v
        for w in list(out_s[v]):  # S S -> S
            add(u, w)
        for x in list(in_s[u]):
            add(x, v)
        for x, i in opens_into[u]:  # (i S )i -> S
            for y, j in closes_from[v]:
                if i == j:
                    add(x, y)
    return reach
```

```cpp
struct LabeledEdge {
    int u, v;
    char paren;  // '(' or ')', or 0 for a plain edge
    int kind;    // which kind of parenthesis (e.g. which call site)
};

// Returns the pairs (u, v) connected by a path whose parentheses are balanced.
std::set<std::pair<int, int>> dyck_reachability(int n, const std::vector<LabeledEdge>& edges) {
    std::vector<std::vector<std::pair<int, int>>> opens_into(n), closes_from(n);
    std::vector<std::set<int>> out_s(n), in_s(n);
    std::set<std::pair<int, int>> reach;
    std::vector<std::pair<int, int>> work;
    auto add = [&](int u, int v) {
        if (!reach.insert({u, v}).second) return;
        out_s[u].insert(v);
        in_s[v].insert(u);
        work.push_back({u, v});
    };
    for (int v = 0; v < n; v++) add(v, v);  // the empty path is balanced
    for (auto [u, v, paren, kind] : edges) {
        if (paren == '(') opens_into[v].push_back({u, kind});
        else if (paren == ')') closes_from[u].push_back({v, kind});
        else add(u, v);
    }
    while (!work.empty()) {
        auto [u, v] = work.back();  // a new balanced path u ~> v
        work.pop_back();
        for (int w : std::vector<int>(out_s[v].begin(), out_s[v].end())) add(u, w);  // S S -> S
        for (int x : std::vector<int>(in_s[u].begin(), in_s[u].end())) add(x, v);
        for (auto [x, i] : opens_into[u])  // (i S )i -> S
            for (auto [y, j] : closes_from[v])
                if (i == j) add(x, y);
    }
    return reach;
}
```

**Gotchas**:
- **Cubic.** Worst-case $$O(n^3)$$, and for general Dyck reachability that's believed to be close to optimal. Real analyses scale by exploiting sparsity, or by approximating.
- **Partially balanced paths.** For "realizable" interprocedural paths you also allow unmatched *returns* at the start (the path began inside a callee) and unmatched *calls* at the end (it ends inside one). Track those as separate grammar symbols.
- **Two kinds of parentheses at once** (calls *and* fields, for a context- and field-sensitive alias analysis) makes the problem undecidable in general, so practical tools approximate one of the two.

**In the wild**:
- SVF's [`CFLSolver.h`](https://github.com/SVF-tools/SVF/blob/master/svf/include/CFL/CFLSolver.h) (a CFL reachability solver over LLVM IR)

# 3. PBQP register allocation {#pbqp}

**Tells**: "register allocation with irregular constraints", "register pairs and classes", "partitioned boolean quadratic programming".

Graph coloring treats registers as interchangeable, but real register files aren't: some instructions need specific registers, some values want register pairs, and some registers cost more to use.
**PBQP** models all of that.
Each variable `u` has a **cost vector** with one entry per option (register, or spill), and each edge has a **cost matrix**: `M[i][j]` is the extra cost when `u` picks `i` and `v` picks `j` (infinity on the diagonal for interfering values that can't share a register).
The goal is to minimize the total cost.

That's NP-hard in general, but low-degree nodes can be eliminated *exactly*:
- **R0** (degree 0): pick the cheapest option, later.
- **R1** (degree 1): fold the node into its neighbor. For each of the neighbor's options `j`, add `min over i of (cost[u][i] + M[i][j])`.
- **R2** (degree 2): replace the node with an edge between its two neighbors, whose matrix holds the best cost of `u` for each pair of their choices.
- **RN** (degree 3 or more): no exact rule. Pick the option that looks locally best, fold it into the neighbors, and move on.

Removed nodes go on a stack; at the end they're popped in reverse, each choosing its best option given its already-decided neighbors:

```python
Matrix = list[list[float]]

# costs[u] = cost of each option (e.g. register) for u; edges[(u, v)][i][j] = extra cost if u
# picks i and v picks j (infinity to forbid). Returns (choice per node, used the heuristic?).
def pbqp(costs: Mapping[int, Sequence[float]],
         edges: Mapping[tuple[int, int], Sequence[Sequence[float]]]) -> tuple[dict[int, int], bool]:
    cost = {u: list(c) for u, c in costs.items()}
    mat: dict[int, dict[int, Matrix]] = {}  # mat[u][v]: rows = u's options, columns = v's

    def add_edge(u: int, v: int, m: Sequence[Sequence[float]]) -> None:
        old = mat.setdefault(u, {}).get(v)
        if old is not None:
            m = [[a + b for a, b in zip(r1, r2)] for r1, r2 in zip(old, m)]
        mat[u][v] = [list(row) for row in m]
        mat.setdefault(v, {})[u] = [list(col) for col in zip(*m)]

    for (u, v), m in edges.items():
        add_edge(u, v, m)
    for u in cost:
        mat.setdefault(u, {})

    def remove(u: int) -> None:
        for v in mat.pop(u):
            del mat[v][u]

    stack: list[tuple[int, dict[int, Matrix], int | None]] = []
    used_heuristic = False
    while mat:
        u = min(mat, key=lambda x: len(mat[x]))
        nbrs = list(mat[u])
        if len(nbrs) == 1:  # R1: fold u into its neighbor exactly
            v = nbrs[0]
            m = mat[u][v]
            for j in range(len(cost[v])):
                cost[v][j] += min(cost[u][i] + m[i][j] for i in range(len(cost[u])))
        elif len(nbrs) == 2:  # R2: replace u by an edge between its two neighbors, exactly
            v, w = nbrs
            mv, mw = mat[u][v], mat[u][w]
            add_edge(v, w, [[min(cost[u][i] + mv[i][j] + mw[i][k] for i in range(len(cost[u])))
                             for k in range(len(cost[w]))] for j in range(len(cost[v]))])
        elif len(nbrs) > 2:  # RN: no exact rule; pick u's locally best option now
            used_heuristic = True
            pick = min(range(len(cost[u])), key=lambda i: cost[u][i] + sum(
                min(mat[u][v][i]) for v in nbrs))
            for v in nbrs:
                for j in range(len(cost[v])):
                    cost[v][j] += mat[u][v][pick][j]
            stack.append((u, {}, pick))
            remove(u)
            continue
        stack.append((u, {v: mat[u][v] for v in nbrs}, None))
        remove(u)  # degree 0 nodes (R0) just get pushed
    choice: dict[int, int] = {}
    for u, saved, fixed in reversed(stack):  # back-propagate: neighbors are already decided
        choice[u] = fixed if fixed is not None else min(
            range(len(cost[u])),
            key=lambda i: cost[u][i] + sum(m[i][choice[v]] for v, m in saved.items()))
    return choice, used_heuristic
```

```cpp
using Vec = std::vector<double>;
using Mat = std::vector<Vec>;

// cost[u] = cost of each option (e.g. register) for u; edges[{u, v}][i][j] = extra cost if u
// picks i and v picks j (infinity to forbid). Returns (choice per node, used the heuristic?).
std::pair<std::vector<int>, bool> pbqp(std::vector<Vec> cost,
                                       const std::map<std::pair<int, int>, Mat>& edges) {
    int n = cost.size();
    std::vector<std::map<int, Mat>> mat(n);  // mat[u][v]: rows = u's options, columns = v's
    std::vector<bool> alive(n, true);
    auto add_edge = [&](int u, int v, Mat m) {
        if (auto it = mat[u].find(v); it != mat[u].end())
            for (std::size_t i = 0; i < m.size(); i++)
                for (std::size_t j = 0; j < m[i].size(); j++) m[i][j] += it->second[i][j];
        Mat t(m[0].size(), Vec(m.size()));
        for (std::size_t i = 0; i < m.size(); i++)
            for (std::size_t j = 0; j < m[i].size(); j++) t[j][i] = m[i][j];
        mat[u][v] = std::move(m);
        mat[v][u] = std::move(t);
    };
    for (auto& [e, m] : edges) add_edge(e.first, e.second, m);
    auto remove = [&](int u) {
        for (auto& [v, m] : mat[u]) mat[v].erase(u);
        mat[u].clear();
        alive[u] = false;
    };
    auto argmin = [](int k, auto f) {
        int best = 0;
        for (int i = 1; i < k; i++)
            if (f(i) < f(best)) best = i;
        return best;
    };
    struct Reduced {
        int u;
        std::map<int, Mat> saved;  // edges to neighbors still in the graph when u was removed
        int pick;                  // fixed choice (RN), or -1 to decide during back-propagation
    };
    std::vector<Reduced> stack;
    bool used_heuristic = false;
    for (int left = n; left > 0; left--) {
        int u = -1;
        for (int x = 0; x < n; x++)
            if (alive[x] && (u == -1 || mat[x].size() < mat[u].size())) u = x;
        int ku = cost[u].size();
        if (mat[u].size() == 1) {  // R1: fold u into its neighbor exactly
            auto& [v, m] = *mat[u].begin();
            for (std::size_t j = 0; j < cost[v].size(); j++) {
                double best = std::numeric_limits<double>::infinity();
                for (int i = 0; i < ku; i++) best = std::min(best, cost[u][i] + m[i][j]);
                cost[v][j] += best;
            }
        } else if (mat[u].size() == 2) {  // R2: replace u by an edge between its neighbors, exactly
            auto it = mat[u].begin();
            auto& [v, mv] = *it++;
            auto& [w, mw] = *it;
            Mat m(cost[v].size(), Vec(cost[w].size(), std::numeric_limits<double>::infinity()));
            for (std::size_t j = 0; j < cost[v].size(); j++)
                for (std::size_t k = 0; k < cost[w].size(); k++)
                    for (int i = 0; i < ku; i++)
                        m[j][k] = std::min(m[j][k], cost[u][i] + mv[i][j] + mw[i][k]);
            add_edge(v, w, m);
        } else if (mat[u].size() > 2) {  // RN: no exact rule; pick u's locally best option now
            used_heuristic = true;
            int pick = argmin(ku, [&](int i) {
                double c = cost[u][i];
                for (auto& [v, m] : mat[u]) c += *std::min_element(m[i].begin(), m[i].end());
                return c;
            });
            for (auto& [v, m] : mat[u])
                for (std::size_t j = 0; j < cost[v].size(); j++) cost[v][j] += m[pick][j];
            stack.push_back({u, {}, pick});
            remove(u);
            continue;
        }
        stack.push_back({u, mat[u], -1});  // degree-0 nodes (R0) are just pushed
        remove(u);
    }
    std::vector<int> choice(n);
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {  // neighbors are already decided
        int u = it->u;
        choice[u] = it->pick != -1 ? it->pick : argmin(cost[u].size(), [&](int i) {
            double c = cost[u][i];
            for (auto& [v, m] : it->saved) c += m[i][choice[v]];
            return c;
        });
    }
    return {choice, used_heuristic};
}
```

If the solver never needs RN (true for trees and, more generally, for graphs that R0-R2 can reduce completely), the answer is optimal.

**Gotchas**:
- **RN is where quality is lost.** Implementations choose *which* node to apply RN to carefully, e.g. by spill cost and degree.
- **Infinity arithmetic.** Use real infinity (or saturating arithmetic) so that "forbidden" stays forbidden after costs are added together.
- **Matrix orientation.** Every edge's matrix is stored in both directions (transposed for the other end), and R2 can merge a new matrix into an existing edge, which is easy to get wrong.

**In the wild**:
- [`RegAllocPBQP.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/RegAllocPBQP.cpp) and [`PBQP/ReductionRules.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/CodeGen/PBQP/ReductionRules.h) (`applyR1`, `applyR2`)

# 4. SLP vectorization {#slp}

**Tells**: "superword-level parallelism", "vectorize straight-line code", "pack isomorphic instructions", "the SLP tree".

Loop vectorization needs loops; **SLP vectorization** (Larsen and Amarasinghe) finds parallelism in straight-line code: independent, identical operations on adjacent data.
The usual bottom-up approach, as in LLVM, starts from **seeds**: pairs of stores to adjacent addresses.
From the pair of stored values, grow a tree upward through the operands:
- If both operands come from the same operation and are independent of each other, pack them into one vector operation and recurse into *their* operands.
- Loads pack only if their addresses are adjacent.
- Anything else ends the tree, and you pay to build a vector out of scalars (a "gather"), or a single broadcast if both lanes need the same value.

```python
Def = tuple[str, Sequence[str]]  # (op, operands); loads have no operands
Pack = tuple[str, str]

# defs = the values computed in the block; addr[v] = (base, offset) for loads. seed = two values
# to put side by side in a vector, e.g. the values stored by two adjacent stores. Returns
# (packs, gain): the isomorphic pairs to vectorize, and scalar instructions saved minus the cost
# of building operand vectors.
def slp_tree(defs: Mapping[str, Def], seed: Pack, addr: Mapping[str, tuple[str, int]] | None = None,
             gather_cost: int = 1) -> tuple[list[Pack], int]:
    addr = addr or {}

    def depends(x: str, y: str) -> bool:  # does x (transitively) use y?
        stack, seen = [x], set()
        while stack:
            v = stack.pop()
            if v == y:
                return True
            if v in defs and v not in seen:
                seen.add(v)
                stack.extend(defs[v][1])
        return False

    packs: list[Pack] = []
    gain = 0

    def build(a: str, b: str) -> None:
        nonlocal gain
        if a == b:
            gain -= gather_cost  # same value in both lanes: one broadcast
            return
        packable = (a in defs and b in defs and defs[a][0] == defs[b][0]
                    and len(defs[a][1]) == len(defs[b][1])
                    and (a, b) not in packs and not depends(a, b) and not depends(b, a))
        if packable and defs[a][0] == "load":  # a vector load needs adjacent addresses
            (ba, oa), (bb, ob) = addr[a], addr[b]
            packable = ba == bb and ob == oa + 1
        if not packable:
            gain -= 2 * gather_cost  # insert both scalars into a vector
            return
        packs.append((a, b))
        gain += 1  # two scalar instructions become one vector instruction
        for x, y in zip(defs[a][1], defs[b][1]):
            build(x, y)

    build(*seed)
    return packs, gain
```

```cpp
struct Def {
    std::string op;
    std::vector<std::string> operands;  // empty for loads
};

using Pack = std::pair<std::string, std::string>;

// defs = the values computed in the block; addr[v] = (base, offset) for loads. seed = two values
// to put side by side, e.g. the values stored by two adjacent stores. Returns (packs, gain).
std::pair<std::vector<Pack>, int> slp_tree(
    const std::map<std::string, Def>& defs, const Pack& seed,
    const std::map<std::string, std::pair<std::string, int>>& addr = {}, int gather_cost = 1) {
    auto depends = [&](const std::string& x, const std::string& y) {  // does x use y?
        std::vector<std::string> stack = {x};
        std::set<std::string> seen;
        while (!stack.empty()) {
            std::string v = stack.back();
            stack.pop_back();
            if (v == y) return true;
            if (auto it = defs.find(v); it != defs.end() && seen.insert(v).second)
                stack.insert(stack.end(), it->second.operands.begin(), it->second.operands.end());
        }
        return false;
    };
    std::vector<Pack> packs;
    int gain = 0;
    std::function<void(const std::string&, const std::string&)> build = [&](auto& a, auto& b) {
        if (a == b) {
            gain -= gather_cost;  // the same value in both lanes: one broadcast
            return;
        }
        auto ia = defs.find(a), ib = defs.find(b);
        bool packable = ia != defs.end() && ib != defs.end() && ia->second.op == ib->second.op &&
                        ia->second.operands.size() == ib->second.operands.size() &&
                        std::find(packs.begin(), packs.end(), Pack{a, b}) == packs.end() &&
                        !depends(a, b) && !depends(b, a);
        if (packable && ia->second.op == "load") {  // a vector load needs adjacent addresses
            auto [ba, oa] = addr.at(a);
            auto [bb, ob] = addr.at(b);
            packable = ba == bb && ob == oa + 1;
        }
        if (!packable) {
            gain -= 2 * gather_cost;  // insert both scalars into a vector
            return;
        }
        packs.push_back({a, b});
        gain += 1;  // two scalar instructions become one vector instruction
        for (std::size_t k = 0; k < ia->second.operands.size(); k++)
            build(ia->second.operands[k], ib->second.operands[k]);
    };
    build(seed.first, seed.second);
    return {packs, gain};
}
```

If the total gain is positive, the tree is vectorized.

**Gotchas**:
- **Independence**: two operations can only share a vector instruction if neither depends on the other, which is why `q = p + p` and `r = q + p` can't be packed.
- **Commutative operations**: `a + b` and `d + c` should still match `[a, d] + [b, c]`. Real vectorizers reorder commutative operands to maximize matches.
- **Cost models decide everything**: gathers, shuffles, and the target's vector widths make the decision target-specific. Wider vectors grow the seeds from pairs to longer groups.

**In the wild**:
- [`SLPVectorizer.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Vectorize/SLPVectorizer.cpp) (seeds from adjacent stores, builds the tree through use-def chains, vectorizes if profitable)

# 5. Peak memory on DAGs {#dag-memory}

**Tells**: "minimize peak memory for this graph" (one with residual connections), "memory-aware scheduling", "what if the graph isn't a tree?".

[Liu's algorithm](/even-more-compiler-graph-algorithms/#liu) handles trees.
Real models are DAGs: residual connections and other values with several consumers.
Minimizing peak memory over the topological orders of a DAG is NP-hard, but for the small graphs you meet in an interview (or within a single block of a model), there's an exact DP.
The memory in use depends only on **which ops have already run**, not the order they ran in: a result stays alive until all its consumers have run.
So you can DP over executed sets (Serenity, MLSys 2020): `best[S]` is the lowest peak needed to reach state `S`, and running a ready op `v` costs the live results plus room for `v`'s output:

```python
# succ = a DAG of ops; size[v] = size of v's result, freed once all of its consumers have run.
# Exact minimum peak memory over all topological orders (exponential). Returns (peak, order).
def min_peak_dag(n: int, succ: Graph, size: Sequence[int]) -> tuple[int, list[int]]:
    preds: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in succ[u]:
            preds[v].append(u)

    def live(done: frozenset[int]) -> int:  # results still needed by an op that hasn't run
        return sum(size[u] for u in done if any(v not in done for v in succ[u]))

    best: dict[frozenset[int], tuple[int, list[int]]] = {frozenset(): (0, [])}
    frontier = [frozenset[int]()]
    for _ in range(n):  # states with k ops executed, for k = 0 .. n - 1
        nxt: dict[frozenset[int], tuple[int, list[int]]] = {}
        for done in frontier:
            peak, order = best[done]
            base = live(done)
            for v in range(n):
                if v not in done and all(p in done for p in preds[v]):
                    cand = (max(peak, base + size[v]), order + [v])  # inputs live while v runs
                    key = done | {v}
                    if key not in nxt or cand[0] < nxt[key][0]:
                        nxt[key] = cand
        best.update(nxt)
        frontier = list(nxt)
    return best[frozenset(range(n))]
```

```cpp
// succ = a DAG of ops; size[v] = size of v's result, freed once all of v's consumers have run.
// Exact minimum peak memory over all topological orders: a DP over the set of executed ops
// (a bitmask here, so n <= ~20). Returns (peak, order).
std::pair<long long, std::vector<int>> min_peak_dag(const Graph& succ,
                                                    const std::vector<long long>& size) {
    int n = succ.size();
    unsigned full = (1u << n) - 1;
    std::vector<unsigned> pred_mask(n);
    for (int u = 0; u < n; u++)
        for (int v : succ[u]) pred_mask[v] |= 1u << u;
    auto live = [&](unsigned done) {  // results still needed by an op that hasn't run
        long long s = 0;
        for (int u = 0; u < n; u++)
            if (done >> u & 1)
                for (int v : succ[u])
                    if (!(done >> v & 1)) {
                        s += size[u];
                        break;
                    }
        return s;
    };
    std::vector<long long> best(full + 1, LLONG_MAX);
    std::vector<int> last(full + 1, -1);
    best[0] = 0;
    for (unsigned done = 0; done < full; done++) {  // subsets before supersets
        if (best[done] == LLONG_MAX) continue;
        long long base = live(done);
        for (int v = 0; v < n; v++) {
            if ((done >> v & 1) || (pred_mask[v] & ~done)) continue;  // done, or not ready
            unsigned next = done | 1u << v;
            long long cand = std::max(best[done], base + size[v]);  // inputs live while v runs
            if (cand < best[next]) {
                best[next] = cand;
                last[next] = v;
            }
        }
    }
    std::vector<int> order;
    for (unsigned s = full; s; s &= ~(1u << last[s])) order.push_back(last[s]);
    std::reverse(order.begin(), order.end());
    return {best[full], order};
}
```

**Gotchas**:
- **Exponential in the graph's width**: the number of reachable states is the number of downward-closed sets, which explodes for wide graphs. Serenity uses divide and conquer (split the graph at narrow points) and pruning to keep it tractable.
- **On trees this can beat Liu**, because it allows interleaving subtrees, which postorder schedules don't.
- **The schedule interacts with everything else**: fusion, rematerialization, and in-place updates all change the sizes and lifetimes this DP sees.

**In the wild**:
- Serenity: Byung Hoon Ahn, Jinwon Lee, Jamie Menjay Lin, Hsin-Pai Cheng, Jilei Hou and Hadi Esmaeilzadeh, ["Ordering Chaos: Memory-Aware Scheduling of Irregularly Wired Neural Networks for Edge Devices"](https://arxiv.org/abs/2003.02369), MLSys 2020 (the DP over executed sets, plus divide and conquer and pruning).

# 6. HEFT: list scheduling on heterogeneous devices {#heft}

**Tells**: "schedule tasks across CPU and GPU", "heterogeneous scheduling", "task graph mapping".

[List scheduling](/compiler-graph-algorithms/#scheduling) assumes identical units.
**HEFT** (Heterogeneous Earliest Finish Time) extends it to devices with different speeds, plus data transfer costs between them:
1. Compute each task's **upward rank**: its average cost across devices, plus the most expensive path (computation and transfers) from it to an exit task.
2. Process tasks in decreasing rank. Because costs are positive, that's a valid topological order.
3. Put each task on whichever device lets it **finish earliest**, accounting for when that device is free and for transfers from predecessors on other devices.

```python
# cost[t][d] = run time of task t on device d (> 0); comm[(u, v)] = transfer time when u and
# v run on different devices. Returns (device, start, finish) per task.
def heft(n: int, succ: Graph, cost: Sequence[Sequence[float]],
         comm: Mapping[tuple[int, int], float]) -> tuple[
             dict[int, int], dict[int, float], dict[int, float]]:
    ndev = len(cost[0])
    preds: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in succ[u]:
            preds[v].append(u)
    rank: dict[int, float] = {}

    def upward_rank(t: int) -> float:  # average cost + the longest path to an exit
        if t not in rank:
            rank[t] = sum(cost[t]) / ndev + max(
                (comm[t, s] + upward_rank(s) for s in succ[t]), default=0)
        return rank[t]

    order = sorted(range(n), key=lambda t: -upward_rank(t))  # a topological order
    device: dict[int, int] = {}
    start: dict[int, float] = {}
    finish: dict[int, float] = {}
    free_at = [0.0] * ndev
    for t in order:
        best: tuple[float, int, float] | None = None
        for d in range(ndev):  # the device where t would finish earliest
            ready = max((finish[p] + (comm[p, t] if device[p] != d else 0) for p in preds[t]),
                        default=0)
            s = max(ready, free_at[d])
            if best is None or s + cost[t][d] < best[0]:
                best = (s + cost[t][d], d, s)
        assert best is not None  # there's at least one device
        finish[t], device[t], start[t] = best
        free_at[device[t]] = finish[t]
    return device, start, finish
```

```cpp
struct Placement {
    int device;
    double start, finish;
};

// cost[t][d] = run time of task t on device d (> 0); comm[{u, v}] = transfer time when u and v
// run on different devices.
std::vector<Placement> heft(const Graph& succ, const std::vector<std::vector<double>>& cost,
                            const std::map<std::pair<int, int>, double>& comm) {
    int n = succ.size(), ndev = cost.empty() ? 0 : cost[0].size();
    Graph preds(n);
    for (int u = 0; u < n; u++)
        for (int v : succ[u]) preds[v].push_back(u);
    std::vector<double> rank(n, -1);
    std::function<double(int)> upward_rank = [&](int t) {  // average cost + longest path to exit
        if (rank[t] < 0) {
            double longest = 0, avg = 0;
            for (double c : cost[t]) avg += c / ndev;
            for (int s : succ[t]) longest = std::max(longest, comm.at({t, s}) + upward_rank(s));
            rank[t] = avg + longest;
        }
        return rank[t];
    };
    std::vector<int> order(n);
    for (int t = 0; t < n; t++) order[t] = t;
    std::stable_sort(order.begin(), order.end(),  // a topological order
                     [&](int a, int b) { return upward_rank(a) > upward_rank(b); });
    std::vector<Placement> place(n);
    std::vector<double> free_at(ndev, 0);
    for (int t : order) {
        Placement best{-1, 0, 0};
        for (int d = 0; d < ndev; d++) {  // the device where t would finish earliest
            double ready = 0;
            for (int p : preds[t]) {
                double transfer = place[p].device != d ? comm.at({p, t}) : 0;
                ready = std::max(ready, place[p].finish + transfer);
            }
            double s = std::max(ready, free_at[d]);
            if (best.device == -1 || s + cost[t][d] < best.finish) best = {d, s, s + cost[t][d]};
        }
        place[t] = best;
        free_at[best.device] = best.finish;
    }
    return place;
}
```

**Gotchas**:
- **Insertion-based scheduling.** The original HEFT can also slot a task into an idle gap between two tasks already scheduled on a device. This template only appends, which is simpler and sometimes worse.
- **It's a heuristic.** Optimal scheduling is NP-hard even on identical machines, so check the result against lower bounds such as the critical path using each task's fastest device.
- **Transfer costs dominate on real systems.** Moving a large tensor between devices can cost more than computing it, which pushes work toward the device that already has the data.

**In the wild**:
- The original paper: Haluk Topcuoglu, Salim Hariri and Min-You Wu, ["Performance-effective and low-complexity task scheduling for heterogeneous computing"](https://doi.org/10.1109/71.993206), *IEEE Transactions on Parallel and Distributed Systems* 13(3), 2002.

# 7. Belady's algorithm for spilling {#belady}

**Tells**: "which value should be spilled?", "furthest next use", "spilling on SSA", "MIN algorithm".

When every register is occupied and a new value needs one, which value do you evict?
**Belady's MIN algorithm**, originally for page replacement, evicts the value whose **next use is furthest in the future** (or that has no future use at all).
Within a basic block that minimizes the number of reloads:

```python
# code = [(dst, [srcs])], straight-line; k registers (k > the most operands of any
# instruction). Values live into the block start in memory. Returns (reloads, evictions).
def belady_spill(code: Sequence[tuple[str, Sequence[str]]], k: int) -> tuple[int, list[str]]:
    uses: defaultdict[str, deque[int]] = defaultdict(deque)  # value -> positions of its uses
    for pos, (_, srcs) in enumerate(code):
        for s in srcs:
            uses[s].append(pos)
    regs: set[str] = set()
    evictions: list[str] = []
    reloads = 0

    def next_use(v: str) -> float:
        return uses[v][0] if uses[v] else float("inf")

    def make_room(keep: set[str]) -> None:
        if len(regs) >= k:  # evict the value whose next use is furthest away
            victim = max(regs - keep, key=next_use)
            regs.discard(victim)
            evictions.append(victim)

    for dst, srcs in code:
        for s in srcs:
            if s not in regs:
                make_room(set(srcs))
                regs.add(s)
                reloads += 1
        for s in srcs:
            uses[s].popleft()
        for s in [s for s in regs if not uses[s]]:  # dead values free their registers
            regs.discard(s)
        make_room(set())
        regs.add(dst)
    return reloads, evictions
```

```cpp
// code = straight-line statements (Stmt from the previous posts); k registers, more than the
// most operands of any instruction. Values live into the block start in memory.
// Returns (reloads, evicted values).
std::pair<int, std::vector<std::string>> belady_spill(const std::vector<Stmt>& code, int k) {
    std::map<std::string, std::deque<int>> uses;  // value -> positions where it's used
    for (int pos = 0; pos < (int)code.size(); pos++)
        for (auto& s : code[pos].srcs) uses[s].push_back(pos);
    std::set<std::string> regs;
    std::vector<std::string> evictions;
    int reloads = 0;
    auto next_use = [&](const std::string& v) {
        auto& u = uses[v];
        return u.empty() ? INT_MAX : u.front();
    };
    auto make_room = [&](const std::set<std::string>& keep) {
        if ((int)regs.size() < k) return;
        std::string victim;  // evict the value whose next use is furthest away
        for (auto& r : regs)
            if (!keep.count(r) && (victim.empty() || next_use(r) > next_use(victim))) victim = r;
        regs.erase(victim);
        evictions.push_back(victim);
    };
    for (const Stmt& st : code) {
        std::set<std::string> srcs(st.srcs.begin(), st.srcs.end());
        for (auto& s : st.srcs) {
            if (regs.count(s)) continue;
            make_room(srcs);
            regs.insert(s);
            reloads++;
        }
        for (auto& s : st.srcs) uses[s].pop_front();
        for (auto& s : std::set<std::string>(regs))  // dead values free their registers
            if (uses[s].empty()) regs.erase(s);
        make_room({});
        regs.insert(st.dst);
    }
    return {reloads, evictions};
}
```

Across a CFG, "next use" has to be generalized: Braun and Hack compute **next-use distances** with a backward dataflow analysis and apply Belady per block, deciding at block boundaries which values arrive in registers.
That's the spilling half of SSA-based register allocation, where spilling is done first, so that coloring afterwards can't fail (see the chordal coloring in [the second post](/compiler-graph-algorithms/#regalloc)).

**Gotchas**:
- **Belady minimizes reloads, not total spill cost.** Evicting a value that has never been stored to memory costs a store too. Minimizing loads plus stores is NP-hard (Farach-Colton and Liberatore), so real spillers prefer evicting values that are already in memory, other things being equal.
- **An instruction's own operands can't be evicted** while you're loading the others, so `k` has to exceed the largest number of operands.
- **Rematerialization**: a value that's cheap to recompute (a constant, an address) shouldn't be spilled at all, just recomputed at its next use.

**In the wild**:
- libFirm's [`bespillbelady.c`](https://github.com/libfirm/libfirm/blob/master/ir/be/bespillbelady.c) (Belady spilling on SSA)

# 8. Devirtualization: CHA and RTA {#devirtualization}

**Tells**: "devirtualize this call", "call graph construction for an OO language", "class hierarchy analysis", "which methods are reachable?".

A virtual call `x.f()` where `x` has static type `A` could run `A.f` or any override in a subclass.
**Class hierarchy analysis** (CHA) takes all of them: walk `A`'s subclasses, and for each one resolve `f` by walking up the hierarchy to the nearest definition.
If there's only one target, the call can be devirtualized (and then inlined).

**Rapid type analysis** (RTA, Bacon and Sweeney) sharpens this cheaply: a receiver can only be of a class that is actually *instantiated* somewhere in reachable code.
It iterates to a fixpoint: reachable methods contribute instantiated classes, and instantiated classes narrow the call targets that make more methods reachable:

```python
Method = tuple[str, str]  # (class, method name)

# The implementation that a call on an object of class `cls` runs.
def resolve(cls: str | None, name: str, parent: Mapping[str, str | None],
            defines: Mapping[str, set[str]]) -> Method | None:
    while cls is not None and name not in defines[cls]:
        cls = parent[cls]
    return (cls, name) if cls is not None else None

# Class hierarchy analysis: the receiver can be static_type or any subclass. Passing
# `instantiated` restricts that to classes that are actually allocated (RTA).
def cha_targets(static_type: str, name: str, children: Mapping[str, Sequence[str]],
                parent: Mapping[str, str | None], defines: Mapping[str, set[str]],
                instantiated: set[str] | None = None) -> set[Method]:
    targets, stack = set(), [static_type]
    while stack:
        c = stack.pop()
        if instantiated is None or c in instantiated:
            t = resolve(c, name, parent, defines)
            if t:
                targets.add(t)
        stack.extend(children[c])
    return targets

Body = tuple[Sequence[str], Sequence[tuple[str, str]]]  # (classes allocated, virtual calls)

# body[m] = what method m allocates and which virtual calls (static type, name) it makes.
# Rapid type analysis: reachable methods and instantiated classes, to a fixpoint.
def rta(main: Hashable, body: Mapping[Hashable, Body], children: Mapping[str, Sequence[str]],
        parent: Mapping[str, str | None],
        defines: Mapping[str, set[str]]) -> tuple[set[Hashable], set[str]]:
    reachable, changed = {main}, True
    instantiated: set[str] = set()
    while changed:
        changed = False
        for m in list(reachable):
            allocs, calls = body.get(m, ((), ()))
            if not set(allocs) <= instantiated:
                instantiated |= set(allocs)
                changed = True
            for static_type, name in calls:
                for t in cha_targets(static_type, name, children, parent, defines, instantiated):
                    if t not in reachable:
                        reachable.add(t)
                        changed = True
    return reachable, instantiated
```

```cpp
using Method = std::pair<std::string, std::string>;  // (class, method name)
using Hierarchy = std::map<std::string, std::vector<std::string>>;  // class -> subclasses
using Parents = std::map<std::string, std::string>;                 // class -> superclass, or ""
using Defines = std::map<std::string, std::set<std::string>>;       // class -> methods it defines

// The implementation that a call on an object of class `cls` runs.
std::optional<Method> resolve(std::string cls, const std::string& name, const Parents& parent,
                              const Defines& defines) {
    while (!cls.empty() && !defines.at(cls).count(name)) cls = parent.at(cls);
    if (cls.empty()) return std::nullopt;
    return Method{cls, name};
}

// Class hierarchy analysis: the receiver can be static_type or any subclass. Passing
// `instantiated` restricts that to classes that are actually allocated (RTA).
std::set<Method> cha_targets(const std::string& static_type, const std::string& name,
                             const Hierarchy& children, const Parents& parent,
                             const Defines& defines,
                             const std::set<std::string>* instantiated = nullptr) {
    std::set<Method> targets;
    std::vector<std::string> stack = {static_type};
    while (!stack.empty()) {
        std::string c = stack.back();
        stack.pop_back();
        if (!instantiated || instantiated->count(c))
            if (auto t = resolve(c, name, parent, defines)) targets.insert(*t);
        if (auto it = children.find(c); it != children.end())
            stack.insert(stack.end(), it->second.begin(), it->second.end());
    }
    return targets;
}

struct Body {
    std::vector<std::string> allocs;                           // classes allocated
    std::vector<std::pair<std::string, std::string>> calls;  // virtual calls: (static type, name)
};

// Rapid type analysis: reachable methods and instantiated classes, to a fixpoint.
std::pair<std::set<Method>, std::set<std::string>> rta(const Method& main,
                                                       const std::map<Method, Body>& body,
                                                       const Hierarchy& children,
                                                       const Parents& parent,
                                                       const Defines& defines) {
    std::set<Method> reachable = {main};
    std::set<std::string> instantiated;
    for (bool changed = true; changed;) {
        changed = false;
        for (const Method& m : std::set<Method>(reachable)) {
            auto it = body.find(m);
            if (it == body.end()) continue;
            for (auto& c : it->second.allocs) changed |= instantiated.insert(c).second;
            for (auto& [st, name] : it->second.calls)
                for (auto& t : cha_targets(st, name, children, parent, defines, &instantiated))
                    changed |= reachable.insert(t).second;
        }
    }
    return {reachable, instantiated};
}
```

**Gotchas**:
- **The closed-world assumption.** CHA and RTA need to see the whole program. Dynamically loaded classes, reflection, or a shared library that subclasses your types break the "single target" conclusion. JITs devirtualize speculatively and deoptimize when a new class shows up.
- **CHA vs RTA vs points-to**: they're increasingly precise and increasingly expensive. RTA is flow-insensitive and ignores *which* objects reach a call; variable type analysis and points-to analysis track that.
- **Interfaces and multiple inheritance** make the "walk up to the nearest definition" step more involved (C++ virtual bases, Java default methods).

**In the wild**:
- LLVM's [`WholeProgramDevirt.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/IPO/WholeProgramDevirt.cpp) (uses `!type` metadata on vtables to find calls with a single implementation)
- WALA's [`Util.java`](https://github.com/wala/WALA/blob/master/core/src/main/java/com/ibm/wala/ipa/callgraph/impl/Util.java) (`makeRTABuilder`)

# 9. HLS binding {#hls-binding}

**Tells**: "resource sharing", "functional unit binding", "register binding", "left-edge algorithm", "clique partitioning".

After scheduling (see the [difference constraints section](/more-compiler-graph-algorithms/#difference-constraints)), high-level synthesis has to **bind** operations to hardware: which multiplier runs which multiply, which register holds which value.
Operations of the same kind whose execution intervals don't overlap can share a unit.
That's interval graph coloring again, and the classic **left-edge algorithm** (sort by start, reuse the first free unit) is optimal: the number of units of each kind is the most of that kind running at once.

```python
# ops = [(kind, start, end)], end exclusive: scheduled operations. Binds each to a functional
# unit of its kind; units of a kind = the most of that kind running at once (optimal).
def left_edge(ops: Sequence[tuple[str, int, int]]) -> tuple[list[int], dict[str, int]]:
    unit = [-1] * len(ops)
    count: defaultdict[str, int] = defaultdict(int)
    busy: defaultdict[str, list[tuple[int, int]]] = defaultdict(list)  # kind -> (free at, unit)
    free: defaultdict[str, list[int]] = defaultdict(list)  # kind -> heap of idle units
    for i in sorted(range(len(ops)), key=lambda i: ops[i][1]):
        kind, start, end = ops[i]
        while busy[kind] and busy[kind][0][0] <= start:
            heapq.heappush(free[kind], heapq.heappop(busy[kind])[1])
        if free[kind]:
            unit[i] = heapq.heappop(free[kind])
        else:
            unit[i] = count[kind]
            count[kind] += 1
        heapq.heappush(busy[kind], (end, unit[i]))
    return unit, dict(count)

# Greedy (Tseng-Siewiorek style): repeatedly merge the two compatible groups that share the
# most compatible neighbors. compatible(a, b) is symmetric.
def clique_partition(nodes: Iterable[T], compatible: Callable[[T, T], bool]) -> list[set[T]]:
    groups = [{v} for v in nodes]

    def ok(g: set[T], h: set[T]) -> bool:
        return all(compatible(a, b) for a in g for b in h)

    while True:
        best: tuple[int, int, int] | None = None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if ok(groups[i], groups[j]):
                    common = sum(ok(groups[i], g) and ok(groups[j], g)
                                 for x, g in enumerate(groups) if x not in (i, j))
                    if best is None or common > best[0]:
                        best = (common, i, j)
        if best is None:
            return groups
        _, i, j = best
        groups[i] |= groups.pop(j)
```

```cpp
struct HlsOp {
    std::string kind;
    int start, end;  // scheduled cycles, end exclusive
};

// Binds each op to a functional unit of its kind; units per kind = the most of that kind
// running at once (optimal). Returns (unit per op, units per kind).
std::pair<std::vector<int>, std::map<std::string, int>> left_edge(const std::vector<HlsOp>& ops) {
    using MinHeap = std::priority_queue<std::pair<int, int>, std::vector<std::pair<int, int>>,
                                        std::greater<>>;
    std::vector<int> order(ops.size()), unit(ops.size());
    for (std::size_t i = 0; i < ops.size(); i++) order[i] = i;
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return ops[a].start < ops[b].start; });
    std::map<std::string, int> count;
    std::map<std::string, MinHeap> busy;  // kind -> (free at, unit)
    std::map<std::string, std::priority_queue<int, std::vector<int>, std::greater<>>> idle;
    for (int i : order) {
        auto& [kind, start, end] = ops[i];
        while (!busy[kind].empty() && busy[kind].top().first <= start) {
            idle[kind].push(busy[kind].top().second);
            busy[kind].pop();
        }
        if (!idle[kind].empty()) {
            unit[i] = idle[kind].top();
            idle[kind].pop();
        } else {
            unit[i] = count[kind]++;
        }
        busy[kind].push({end, unit[i]});
    }
    return {unit, count};
}

// Greedy (Tseng-Siewiorek style): repeatedly merge the two compatible groups that share the most
// compatible neighbors. compatible(a, b) must be symmetric.
std::vector<std::set<int>> clique_partition(int n,
                                            const std::function<bool(int, int)>& compatible) {
    std::vector<std::set<int>> groups(n);
    for (int v = 0; v < n; v++) groups[v] = {v};
    auto ok = [&](const std::set<int>& g, const std::set<int>& h) {
        for (int a : g)
            for (int b : h)
                if (!compatible(a, b)) return false;
        return true;
    };
    while (true) {
        int best = -1, bi = -1, bj = -1;
        for (std::size_t i = 0; i < groups.size(); i++)
            for (std::size_t j = i + 1; j < groups.size(); j++) {
                if (!ok(groups[i], groups[j])) continue;
                int common = 0;
                for (std::size_t x = 0; x < groups.size(); x++)
                    if (x != i && x != j && ok(groups[i], groups[x]) && ok(groups[j], groups[x]))
                        common++;
                if (common > best) best = common, bi = i, bj = j;
            }
        if (best == -1) return groups;
        groups[bi].insert(groups[bj].begin(), groups[bj].end());
        groups.erase(groups.begin() + bj);
    }
}
```

When sharing depends on more than time (operations that need multiplexers on their inputs, units with different capabilities), the compatibility graph is no longer an interval graph.
Then binding is **clique partitioning**: group operations so that everyone in a group is pairwise compatible, using as few groups as possible.
That's NP-hard, and the classic heuristic (Tseng and Siewiorek) greedily merges the pair of compatible groups with the most compatible neighbors in common.

**Gotchas**:
- **Sharing isn't free**: every shared unit needs multiplexers on its inputs, which cost area and can lengthen the critical path. Binding usually optimizes units *plus* muxes.
- **Scheduling and binding interact.** Shifting an operation by one cycle can free a unit, which is why some tools iterate between the two or solve both at once.
- **Register binding** is the same left-edge algorithm over variable lifetimes.

**In the wild**:
- Bambu's [`clique_covering.hpp`](https://github.com/ferrandi/PandA-bambu/blob/main/src/algorithms/clique_covering/clique_covering.hpp) (several clique covering heuristics for binding)

# 10. Trace selection and superblocks {#traces}

**Tells**: "trace scheduling", "superblock formation", "tail duplication", "scheduling across basic blocks".

Scheduling one basic block at a time leaves parallelism on the table, since blocks are short.
**Trace scheduling** (Fisher) schedules along the most likely *path* instead.
Trace selection is greedy, much like [code layout](/more-compiler-graph-algorithms/#code-layout): seed with the hottest unplaced block, then grow forward and backward along **mutually most likely** edges (`u`'s hottest successor is `v`, and `v`'s hottest predecessor is `u`), never following a back edge.

A trace can have **side entrances**, edges into the middle from outside, and those make moving code within the trace hard.
A **superblock** is a trace with a single entry.
To get one, **tail-duplicate** everything from the first side entrance to the end, and redirect the side entrances to the copy:

```python
# Greedy trace selection (Fisher): seed with the hottest unplaced block and grow forward
# along "mutually most likely" edges that aren't back edges, then backward the same way.
def select_traces(n: int, succ: Graph, block_freq: Sequence[int],
                  edge_freq: Mapping[tuple[int, int], int],
                  back_edges: set[tuple[int, int]]) -> list[list[int]]:
    preds: list[list[int]] = [[] for _ in range(n)]
    for u in range(n):
        for v in succ[u]:
            preds[v].append(u)

    def ok(u: int, v: int) -> bool:  # u -> v is u's hottest out-edge and v's hottest in-edge
        return ((u, v) not in back_edges
                and max(succ[u], key=lambda w: edge_freq[u, w]) == v
                and max(preds[v], key=lambda w: edge_freq[w, v]) == u)

    placed: set[int] = set()
    traces: list[list[int]] = []
    for seed in sorted(range(n), key=lambda b: -block_freq[b]):
        if seed in placed:
            continue
        trace = [seed]
        placed.add(seed)
        while succ[trace[-1]]:  # grow forward
            v = max(succ[trace[-1]], key=lambda w: edge_freq[trace[-1], w])
            if v in placed or not ok(trace[-1], v):
                break
            trace.append(v)
            placed.add(v)
        while preds[trace[0]]:  # grow backward
            u = max(preds[trace[0]], key=lambda w: edge_freq[w, trace[0]])
            if u in placed or not ok(u, trace[0]):
                break
            trace.insert(0, u)
            placed.add(u)
        traces.append(trace)
    return traces

# A superblock has a single entry. Everything from the first side entrance to the end of the
# trace gets a copy so that side entrances jump to the copy instead.
def tail_to_duplicate(trace: Sequence[int], preds: Graph) -> list[int]:
    for k in range(1, len(trace)):
        if any(p != trace[k - 1] for p in preds[trace[k]]):
            return list(trace[k:])
    return []
```

```cpp
using EdgeFreq = std::map<std::pair<int, int>, long long>;

// Greedy trace selection (Fisher): seed with the hottest unplaced block and grow forward along
// "mutually most likely" edges that aren't back edges, then backward the same way.
std::vector<std::vector<int>> select_traces(const Graph& succ,
                                            const std::vector<long long>& block_freq,
                                            const EdgeFreq& edge_freq,
                                            const std::set<std::pair<int, int>>& back_edges) {
    int n = succ.size();
    Graph preds(n);
    for (int u = 0; u < n; u++)
        for (int v : succ[u]) preds[v].push_back(u);
    auto hottest_succ = [&](int u) {
        int best = succ[u][0];
        for (int w : succ[u])
            if (edge_freq.at({u, w}) > edge_freq.at({u, best})) best = w;
        return best;
    };
    auto hottest_pred = [&](int v) {
        int best = preds[v][0];
        for (int w : preds[v])
            if (edge_freq.at({w, v}) > edge_freq.at({best, v})) best = w;
        return best;
    };
    auto ok = [&](int u, int v) {  // u -> v is u's hottest out-edge and v's hottest in-edge
        return !back_edges.count({u, v}) && hottest_succ(u) == v && hottest_pred(v) == u;
    };
    std::vector<int> seeds(n);
    for (int b = 0; b < n; b++) seeds[b] = b;
    std::stable_sort(seeds.begin(), seeds.end(),
                     [&](int a, int b) { return block_freq[a] > block_freq[b]; });
    std::vector<bool> placed(n);
    std::vector<std::vector<int>> traces;
    for (int seed : seeds) {
        if (placed[seed]) continue;
        std::deque<int> trace = {seed};
        placed[seed] = true;
        while (!succ[trace.back()].empty()) {  // grow forward
            int v = hottest_succ(trace.back());
            if (placed[v] || !ok(trace.back(), v)) break;
            trace.push_back(v);
            placed[v] = true;
        }
        while (!preds[trace.front()].empty()) {  // grow backward
            int u = hottest_pred(trace.front());
            if (placed[u] || !ok(u, trace.front())) break;
            trace.push_front(u);
            placed[u] = true;
        }
        traces.push_back({trace.begin(), trace.end()});
    }
    return traces;
}

// A superblock has a single entry: everything from the first side entrance to the end of the
// trace gets a copy, so that side entrances jump to the copy instead.
std::vector<int> tail_to_duplicate(const std::vector<int>& trace, const Graph& preds) {
    for (std::size_t k = 1; k < trace.size(); k++)
        for (int p : preds[trace[k]])
            if (p != trace[k - 1]) return {trace.begin() + k, trace.end()};
    return {};
}
```

**Gotchas**:
- **Code growth.** Tail duplication copies blocks, so it's limited to hot traces and capped by size.
- **Compensation code.** Moving an instruction above a side exit means it also runs when the exit is taken; it must be safe to execute speculatively, or the exit path needs fix-up code.
- **Hyperblocks** go further: they use predication (if-conversion) to merge both sides of a branch into one block.

**In the wild**:
- GCC's [`tracer.cc`](https://github.com/gcc-mirror/gcc/blob/master/gcc/tracer.cc) (tail duplication for superblock formation)
- LLVM's [`TailDuplicator.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/TailDuplicator.cpp)

# 11. Cycle collection for reference counting {#cycle-collection}

**Tells**: "reference counting leaks cycles", "trial deletion", "Bacon-Rajan", "how does CPython's GC work?".

Reference counting frees an object as soon as its count hits zero, but a cycle of garbage objects keeps every count in it above zero forever.
**Bacon and Rajan's** synchronous cycle collector finds such cycles by **trial deletion**, starting from *candidates* (objects whose count was decremented but didn't reach zero, which are the only possible roots of garbage cycles):
1. **Mark gray**: from each candidate, traverse the subgraph and subtract every reference that comes from *inside* it.
2. **Scan**: whatever still has a positive count is referenced from *outside* the subgraph, so it and everything it reaches are alive. Restore their counts (scan black). Everything else is white.
3. **Collect** the white objects: they were kept alive only by each other.

```python
# Bacon-Rajan synchronous cycle collection. rc[o] = reference count (including references
# from roots); refs[o] = objects o points to. candidates = objects whose count was decremented
# to a nonzero value. Returns the garbage found; rc is updated in place.
def collect_cycles(candidates: Sequence[int], rc: MutableMapping[int, int],
                   refs: Mapping[int, Sequence[int]]) -> set[int]:
    color: dict[int, str] = {}

    def mark_gray(o: int) -> None:  # subtract the references from inside the candidate subgraph
        if color.get(o) != "gray":
            color[o] = "gray"
            for t in refs[o]:
                rc[t] -= 1
                mark_gray(t)

    def scan(o: int) -> None:
        if color[o] == "gray":
            if rc[o] > 0:  # something outside still references o: it and its subgraph live
                scan_black(o)
            else:
                color[o] = "white"
                for t in refs[o]:
                    scan(t)

    def scan_black(o: int) -> None:  # restore the counts that mark_gray subtracted
        color[o] = "black"
        for t in refs[o]:
            rc[t] += 1
            if color[t] != "black":
                scan_black(t)

    for c in candidates:
        mark_gray(c)
    for c in candidates:
        scan(c)
    return {o for o, c in color.items() if c == "white"}
```

```cpp
// Bacon-Rajan synchronous cycle collection. rc[o] = reference count (including references from
// roots); refs[o] = objects o points to. candidates = objects whose count was decremented to a
// nonzero value. Returns the garbage found; rc is updated in place.
std::set<int> collect_cycles(const std::vector<int>& candidates, std::vector<long long>& rc,
                             const Graph& refs) {
    enum Color { None, Gray, White, Black };
    std::vector<Color> color(refs.size(), None);
    std::function<void(int)> mark_gray = [&](int o) {  // subtract references from inside
        if (color[o] == Gray) return;
        color[o] = Gray;
        for (int t : refs[o]) {
            rc[t]--;
            mark_gray(t);
        }
    };
    std::function<void(int)> scan_black = [&](int o) {  // restore what mark_gray subtracted
        color[o] = Black;
        for (int t : refs[o]) {
            rc[t]++;
            if (color[t] != Black) scan_black(t);
        }
    };
    std::function<void(int)> scan = [&](int o) {
        if (color[o] != Gray) return;
        if (rc[o] > 0) {  // something outside still references o: it and its subgraph live
            scan_black(o);
            return;
        }
        color[o] = White;
        for (int t : refs[o]) scan(t);
    };
    for (int c : candidates) mark_gray(c);
    for (int c : candidates) scan(c);
    std::set<int> garbage;
    for (std::size_t o = 0; o < refs.size(); o++)
        if (color[o] == White) garbage.insert(o);
    return garbage;
}
```

**Gotchas**:
- **Only candidate-reachable cycles are found.** A garbage object outside the traversed subgraph that points into it makes its targets look externally referenced, so it's only collected once it becomes a candidate too.
- **Recursion depth**: long chains blow the stack; real implementations use explicit worklists.
- **Concurrency**: the concurrent version (Bacon et al.) needs extra checks because the mutator keeps changing counts during collection.
- **CPython** does the same "subtract internal references" trick, but over *all* container objects in a generation, not over candidate roots.

**In the wild**:
- PHP's [`zend_gc.c`](https://github.com/php/php-src/blob/master/Zend/zend_gc.c) (follows Bacon and Rajan's MarkGray / ScanBlack)
- CPython's [`gc.c`](https://github.com/python/cpython/blob/main/Python/gc.c) (`subtract_refs`)

# Cheat sheet {#cheat-sheet}

| If the interviewer says...                          | Reach for                                                       | Time |
|------------------------------------------------------|-----------------------------------------------------------------|------|
| fewest streams with full concurrency                | [Min chain cover: bipartite matching on the closure](#streams)  | $$O(V^3)$$ closure + matching |
| matched calls/returns, CFL reachability             | [Dyck reachability with summary edges](#dyck)                   | $$O(n^3)$$ |
| irregular register constraints                      | [PBQP with R0/R1/R2 reductions](#pbqp)                          | $$O(n d^3)$$ for `d` options |
| vectorize straight-line code                        | [SLP tree from store seeds](#slp)                               | tree size |
| peak memory on a DAG                                | [DP over executed sets](#dag-memory)                            | exponential (downsets) |
| heterogeneous task scheduling                       | [HEFT: upward rank + earliest finish time](#heft)               | $$O(V \cdot D + E \cdot D)$$ |
| which value to spill                                | [Belady: furthest next use](#belady)                            | $$O(n \cdot k)$$ |
| devirtualize, build the call graph                  | [CHA / RTA fixpoint](#devirtualization)                         | near-linear per iteration |
| share functional units / registers in HLS           | [Left-edge / clique partitioning](#hls-binding)                 | $$O(n \log n)$$ / heuristic |
| schedule across blocks                              | [Trace selection + tail duplication](#traces)                   | $$O(V + E)$$ per trace |
| reference counting leaks cycles                     | [Trial deletion (Bacon-Rajan)](#cycle-collection)               | $$O(\text{candidate subgraph})$$ |
