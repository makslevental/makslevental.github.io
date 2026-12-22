---
layout: post
date: 2026-12-21 00:02:00
published: true
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: Graph algorithms for compiler engineering interviews
tags: [compilers, algorithms]
measure: 920px
render_with_liquid: false
---

**TL;DR**: Compiler interviews have their own graph canon: dominators, SSA construction, loops, SCCs, dataflow fixpoints, and a handful of backend problems that turn out to be graph coloring, longest paths, and min cuts in disguise.
<!--more-->

This is the companion to [the LeetCode graph patterns post](/graph-leetcode-patterns/).
There, the graphs were grids and edge lists; here they're control-flow graphs, call graphs, dependence graphs, and interference graphs.
The format is the same: for each topic you get the tells (what the interviewer will say), a template in Python and C++, the gotchas, and - instead of LeetCode problems - pointers to where the algorithm actually lives in production compilers.
All LLVM links are pinned to the latest release at the time of writing, [`llvmorg-23.1.8`](https://github.com/llvm/llvm-project/tree/llvmorg-23.1.8).

# Preliminaries: CFGs and a toy IR {#preliminaries}

A control-flow graph (CFG) is a directed graph whose vertices are basic blocks (straight-line code) and whose edges are possible jumps.
Throughout, blocks are integers `0 .. n-1`, `succ[b]` lists the successors of block `b`, and the entry block is `0`.
Unless stated otherwise, **the entry block has no predecessors** - LLVM enforces the same thing (the verifier rejects a function whose entry block has predecessors), and several algorithms below quietly depend on it.

For the SSA and register allocation sections we also need instructions; a block's code is a list of statements, each of which assigns one variable from some others: `code[b] = [(dst, [srcs...]), ...]`.

```python
import heapq
from collections import defaultdict, deque
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, reduce
from typing import Literal, TypeVar

T = TypeVar("T", bound=Hashable)  # any hashable value: a block, a variable name, a tuple, ...
F = TypeVar("F")  # a dataflow fact
Graph = Sequence[Sequence[int]]  # succ[b] = successors of block b
EdgeKind = Literal["tree", "back", "forward", "cross"]
Stmt = tuple[str, Sequence[str]]  # (dst, [srcs])
```

```cpp
#include <algorithm>
#include <climits>
#include <cstddef>
#include <deque>
#include <functional>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <string>
#include <utility>
#include <vector>

using Graph = std::vector<std::vector<int>>;  // succ[u] = successors of block u
```

# 1. DFS orderings and edge classification {#dfs-orders}

**Tells**: "in what order should a forward analysis visit the blocks?", "find the back edges", "is this graph acyclic?".

Almost every CFG algorithm starts with a depth-first search, and the orders it produces matter:

- **Preorder**: the order blocks are first discovered.
- **Postorder**: the order blocks are *finished* (all successors explored).
- **Reverse postorder (RPO)**: postorder, reversed.

RPO is the one you want for forward problems: for every edge `u -> v` that isn't a back edge, `u` comes before `v` in RPO.
So a forward analysis that visits blocks in RPO sees all of a block's predecessors (except along back edges) before the block itself, and on an acyclic CFG it converges in a single pass.

The DFS also classifies every edge `u -> v`:

| Edge kind | `v` relative to `u` when the edge is examined |
|-----------|------------------------------------------------|
| tree      | `v` is undiscovered (DFS descends into it)      |
| back      | `v` is on the DFS stack: an ancestor of `u` (including `u` itself) |
| forward   | `v` is a finished descendant of `u`            |
| cross     | `v` is finished and not a descendant of `u`    |

A directed graph is acyclic iff its DFS has no back edges.
The template is the same "stack of (vertex, iterator)" trick from the iterative cycle detection in the LeetCode post, so it never recurses:

```python
def dfs_orders(succ: Graph, entry: int = 0) -> tuple[
        list[int], list[int], list[int], dict[tuple[int, int], EdgeKind]]:
    n = len(succ)
    pre, post = [-1] * n, [-1] * n
    preorder: list[int] = [entry]
    postorder: list[int] = []
    kinds: dict[tuple[int, int], EdgeKind] = {}
    pre[entry] = 0
    stack: list[tuple[int, Iterator[int]]] = [(entry, iter(succ[entry]))]
    while stack:
        u, it = stack[-1]
        v = next(it, None)
        if v is None:
            post[u] = len(postorder)
            postorder.append(u)
            stack.pop()
        elif pre[v] == -1:
            kinds[u, v] = "tree"
            pre[v] = len(preorder)
            preorder.append(v)
            stack.append((v, iter(succ[v])))
        elif post[v] == -1:
            kinds[u, v] = "back"  # v is still on the stack: an ancestor of u
        elif pre[v] > pre[u]:
            kinds[u, v] = "forward"  # v is a finished descendant of u
        else:
            kinds[u, v] = "cross"
    return preorder, postorder, postorder[::-1], kinds
```

```cpp
enum class Edge { Tree, Back, Forward, Cross };

struct DfsOrders {
    std::vector<int> preorder, postorder, rpo;
    std::map<std::pair<int, int>, Edge> kinds;
};

DfsOrders dfs_orders(const Graph& succ, int entry = 0) {
    int n = succ.size();
    std::vector<int> pre(n, -1), post(n, -1);
    DfsOrders r;
    pre[entry] = 0;
    r.preorder.push_back(entry);
    std::vector<std::pair<int, std::size_t>> stack = {{entry, 0}};  // (block, next successor)
    while (!stack.empty()) {
        auto& [u, i] = stack.back();
        if (i == succ[u].size()) {
            post[u] = r.postorder.size();
            r.postorder.push_back(u);
            stack.pop_back();
            continue;
        }
        int v = succ[u][i++];
        if (pre[v] == -1) {
            r.kinds[{u, v}] = Edge::Tree;
            pre[v] = r.preorder.size();
            r.preorder.push_back(v);
            stack.push_back({v, 0});
        } else if (post[v] == -1) {
            r.kinds[{u, v}] = Edge::Back;  // v is still on the stack: an ancestor of u
        } else if (pre[v] > pre[u]) {
            r.kinds[{u, v}] = Edge::Forward;  // v is a finished descendant of u
        } else {
            r.kinds[{u, v}] = Edge::Cross;
        }
    }
    r.rpo.assign(r.postorder.rbegin(), r.postorder.rend());
    return r;
}
```

**Gotchas**:
- **RPO is not preorder.** On the diamond `A -> B, A -> C, B -> D, C -> D`, preorder can be `A B D C` (D before C!) while RPO is `A C B D` - D, the join, always comes after both of its predecessors.
- For backward problems the usual choice is plain postorder of the forward CFG. Strictly, the "ideal" order is RPO of the *reversed* CFG, which isn't the same thing in general - but any order is correct, only the number of iterations changes.
- Unreachable blocks never get visited. Everything below ignores them, as does LLVM's `ReversePostOrderTraversal`.
- Which edges are classified as "back" can depend on the order successors are visited - but only in irreducible graphs (see [section 4](#loops)). In a reducible CFG the set of back edges is the same for every DFS.

**In the wild**:
- [`llvm/ADT/PostOrderIterator.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/ADT/PostOrderIterator.h) (`po_iterator`, `ReversePostOrderTraversal`)
- [`llvm/ADT/DepthFirstIterator.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/ADT/DepthFirstIterator.h)

# 2. Dominators and the dominator tree {#dominators}

**Tells**: "A dominates B", "immediate dominator", "dominator tree", "can we hoist this?", "is this definition available at that use?".

Block `A` **dominates** block `B` if every path from the entry to `B` goes through `A`.
Every block dominates itself; the **immediate dominator** `idom(B)` is the closest strict dominator, and the `idom` links form a tree rooted at the entry: the **dominator tree**.
A dominates B iff A is an ancestor of B in that tree.

The algorithm to know is Cooper, Harvey and Kennedy's ["A Simple, Fast Dominance Algorithm"](https://www.cs.tufts.edu/comp/150FP/archive/keith-cooper/dom14.pdf).
It's really an iterative dataflow analysis, but instead of storing a set of dominators per block it stores just `idom` and computes "intersections" by walking two blocks up the partial tree until they meet, using postorder numbers to tell which one is deeper:

```python
def dominators(succ: Graph, entry: int = 0) -> dict[int, int]:
    _, postorder, rpo, _ = dfs_orders(succ, entry)
    po = {b: i for i, b in enumerate(postorder)}
    preds: defaultdict[int, list[int]] = defaultdict(list)
    for u in rpo:  # reachable blocks only
        for v in succ[u]:
            preds[v].append(u)
    idom = {entry: entry}

    def intersect(a: int, b: int) -> int:  # walk up the (partial) dominator tree until they meet
        while a != b:
            while po[a] < po[b]:
                a = idom[a]
            while po[b] < po[a]:
                b = idom[b]
        return a

    changed = True
    while changed:
        changed = False
        for b in rpo[1:]:
            new: int | None = None
            for p in preds[b]:
                if p in idom:
                    new = p if new is None else intersect(p, new)
            assert new is not None  # in RPO, some predecessor is always processed already
            if idom.get(b) != new:
                idom[b] = new
                changed = True
    return idom

def dominance_checker(idom: Mapping[int, int], entry: int = 0) -> Callable[[int, int], bool]:
    children: defaultdict[int, list[int]] = defaultdict(list)
    for b, d in idom.items():
        if b != entry:
            children[d].append(b)
    tin: dict[int, int] = {}
    tout: dict[int, int] = {}
    t = 0
    stack = [(entry, False)]
    while stack:
        b, finished = stack.pop()
        if finished:
            tout[b] = t
        else:
            tin[b] = t
            stack.append((b, True))
            stack.extend((c, False) for c in children[b])
        t += 1
    # a dominates b  <=>  b's interval nests inside a's
    return lambda a, b: tin[a] <= tin[b] and tout[b] <= tout[a]
```

```cpp
std::vector<int> dominators(const Graph& succ, int entry = 0) {  // idom[b], -1 if unreachable
    int n = succ.size();
    DfsOrders d = dfs_orders(succ, entry);
    std::vector<int> po(n, -1), idom(n, -1);
    for (std::size_t i = 0; i < d.postorder.size(); i++) po[d.postorder[i]] = i;
    Graph preds(n);
    for (int u : d.rpo)  // reachable blocks only
        for (int v : succ[u]) preds[v].push_back(u);
    idom[entry] = entry;

    auto intersect = [&](int a, int b) {  // walk up the (partial) dominator tree until they meet
        while (a != b) {
            while (po[a] < po[b]) a = idom[a];
            while (po[b] < po[a]) b = idom[b];
        }
        return a;
    };

    for (bool changed = true; changed;) {
        changed = false;
        for (std::size_t k = 1; k < d.rpo.size(); k++) {
            int b = d.rpo[k], new_idom = -1;
            for (int p : preds[b])
                if (idom[p] != -1) new_idom = new_idom == -1 ? p : intersect(p, new_idom);
            if (idom[b] != new_idom) {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    return idom;
}

struct DomTree {
    std::vector<int> tin, tout;

    DomTree(const std::vector<int>& idom, int entry = 0)
        : tin(idom.size(), -1), tout(idom.size(), -1) {
        int n = idom.size(), t = 0;
        Graph children(n);
        for (int b = 0; b < n; b++)
            if (b != entry && idom[b] != -1) children[idom[b]].push_back(b);
        std::vector<std::pair<int, bool>> stack = {{entry, false}};
        while (!stack.empty()) {
            auto [b, finished] = stack.back();
            stack.pop_back();
            if (finished) {
                tout[b] = t++;
            } else {
                tin[b] = t++;
                stack.push_back({b, true});
                for (int c : children[b]) stack.push_back({c, false});
            }
        }
    }

    // a dominates b  <=>  b's interval nests inside a's
    bool dominates(int a, int b) const { return tin[a] <= tin[b] && tout[b] <= tout[a]; }
};
```

`dominance_checker` answers "does A dominate B?" in $$O(1)$$: number the dominator tree with a DFS, and A dominates B iff B's `[tin, tout]` interval nests inside A's.
LLVM's dominator tree does the same thing (`DFSNumIn` / `DFSNumOut` on each tree node).

**Post-dominators** are dominators of the reversed CFG, rooted at a virtual exit block that every exit (return) block branches to.
They give you **control dependence**: block Y is control-dependent on exactly the blocks in Y's dominance frontier (see [section 3](#ssa)) *in the reversed CFG*.

**Gotchas**:
- **In `intersect`, the block with the *smaller* postorder number is deeper**, so that's the one you walk up. Get it backwards and the loop never terminates.
- On the first pass, some predecessors (those along back edges) don't have an `idom` yet. Skip them. Processing in RPO guarantees at least one predecessor of every block is already done.
- Cooper-Harvey-Kennedy is $$O(n^2)$$ in the worst case and very fast in practice. Lengauer-Tarjan is the near-linear algorithm everyone cites; LLVM actually uses **Semi-NCA**, a simpler relative of it.
- **Unreachable blocks.** They have no dominators, and LLVM's convention is that *every* block dominates an unreachable block - make sure you know what your API does.
- **Post-dominators and infinite loops.** A block inside an infinite loop can't reach any exit, so it has no post-dominator unless you add one. LLVM's post-dominator tree connects such blocks to the virtual root.

**In the wild**:
- [`llvm/IR/Dominators.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/IR/Dominators.h) and [`llvm/Support/GenericDomTreeConstruction.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Support/GenericDomTreeConstruction.h) (Semi-NCA)
- [`llvm/Analysis/PostDominators.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/PostDominators.h)
- [`mlir/IR/Dominance.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/mlir/include/mlir/IR/Dominance.h) (dominance across MLIR's nested regions)

# 3. Dominance frontiers and SSA construction {#ssa}

**Tells**: "convert this to SSA", "where do the φ-nodes go?", "what does mem2reg do?", "minimal vs pruned SSA".

This is probably *the* canonical compiler graph question.
In SSA form every variable is assigned exactly once, and where control flow merges, a **φ-node** picks the incoming value based on which predecessor you came from.
The standard construction (Cytron et al., 1991) has two phases: decide where φs go, then rename.

**Where φs go.** The **dominance frontier** of X, `DF(X)`, is the set of blocks Y such that X dominates a predecessor of Y but doesn't strictly dominate Y - the places where X's dominance "ends".
If X assigns `v`, then at every Y in `DF(X)` there's a path that carries X's definition and (since X doesn't dominate Y) another that might not, so Y needs a φ for `v`.
That φ is itself a new definition of `v`, so it needs φs in *its* frontier too: you place φs at the **iterated dominance frontier** of the original definitions, with a worklist.
Computing the frontiers is another short Cooper-Harvey-Kennedy algorithm: for each join point, walk up the dominator tree from each predecessor until you reach the join point's `idom`, adding the join point to every frontier you pass:

```python
def dominance_frontiers(succ: Graph, idom: Mapping[int, int]) -> defaultdict[int, set[int]]:
    preds: defaultdict[int, list[int]] = defaultdict(list)
    for u in idom:
        for v in succ[u]:
            preds[v].append(u)
    df: defaultdict[int, set[int]] = defaultdict(set)
    for b in idom:
        if len(preds[b]) >= 2:  # only join points can be in a frontier
            for p in preds[b]:
                runner = p
                while runner != idom[b]:
                    df[runner].add(b)
                    runner = idom[runner]
    return df

# defsites[var] = set of blocks that assign var. Returns phis[b] = vars that need a phi in b.
def place_phis(df: Mapping[int, set[int]],
               defsites: Mapping[str, set[int]]) -> defaultdict[int, set[str]]:
    phis: defaultdict[int, set[str]] = defaultdict(set)
    for var, blocks in defsites.items():
        work, has_phi = list(blocks), set()
        while work:
            b = work.pop()
            for y in df[b]:
                if y not in has_phi:
                    has_phi.add(y)
                    phis[y].add(var)
                    if y not in blocks:  # the phi is a new definition of var
                        work.append(y)
    return phis
```

```cpp
std::vector<std::set<int>> dominance_frontiers(const Graph& succ, const std::vector<int>& idom) {
    int n = succ.size();
    Graph preds(n);
    for (int u = 0; u < n; u++)
        if (idom[u] != -1)
            for (int v : succ[u]) preds[v].push_back(u);
    std::vector<std::set<int>> df(n);
    for (int b = 0; b < n; b++) {
        if (preds[b].size() < 2) continue;  // only join points can be in a frontier
        for (int p : preds[b])
            for (int runner = p; runner != idom[b]; runner = idom[runner]) df[runner].insert(b);
    }
    return df;
}

// defsites[var] = blocks that assign var. Returns phis[b] = vars that need a phi in block b.
std::vector<std::set<std::string>> place_phis(
    const std::vector<std::set<int>>& df, const std::map<std::string, std::set<int>>& defsites) {
    std::vector<std::set<std::string>> phis(df.size());
    for (auto& [var, blocks] : defsites) {
        std::vector<int> work(blocks.begin(), blocks.end());
        std::set<int> has_phi;
        while (!work.empty()) {
            int b = work.back();
            work.pop_back();
            for (int y : df[b]) {
                if (!has_phi.insert(y).second) continue;
                phis[y].insert(var);
                if (!blocks.count(y)) work.push_back(y);  // the phi is a new definition of var
            }
        }
    }
    return phis;
}
```

**Renaming.** Walk the dominator tree in preorder, keeping a stack of live versions per variable.
At each block: φs and assignments push a fresh name; uses read the top of the stack; then fill in this block's operand of each successor's φs; recurse into dominator-tree children; and finally pop everything the block pushed.
This works because the definition that reaches a use is always the nearest one above it in the dominator tree (counting φs):

```python
@dataclass
class Phi:
    dst: str = ""
    args: dict[int, str] = field(default_factory=dict)  # predecessor block -> incoming name

def rename(code: Sequence[Sequence[Stmt]], succ: Graph, idom: Mapping[int, int],
           phis: Mapping[int, set[str]], entry: int = 0) -> tuple[
               dict[int, list[tuple[str, list[str]]]], dict[int, dict[str, Phi]]]:
    # code[b] = [(dst, [srcs]), ...]. Returns the renamed code and the phis, phi[b][var].
    # "undef" marks a use with no reaching definition.
    children: defaultdict[int, list[int]] = defaultdict(list)
    for b, d in idom.items():
        if b != entry:
            children[d].append(b)
    count: defaultdict[str, int] = defaultdict(int)
    stacks: defaultdict[str, list[str]] = defaultdict(list)  # stacks[var] = live versions
    phi = {b: {v: Phi() for v in vs} for b, vs in phis.items()}
    out: dict[int, list[tuple[str, list[str]]]] = {}

    def new_name(var: str) -> str:
        count[var] += 1
        stacks[var].append(f"{var}{count[var]}")
        return stacks[var][-1]

    def current(var: str) -> str:
        return stacks[var][-1] if stacks[var] else "undef"

    def visit(b: int) -> None:  # preorder walk of the dominator tree
        defined = []
        for var, node in phi.get(b, {}).items():
            node.dst = new_name(var)
            defined.append(var)
        out[b] = []
        for dst, srcs in code[b]:
            renamed = [current(s) for s in srcs]  # read before writing dst
            out[b].append((new_name(dst), renamed))
            defined.append(dst)
        for s in succ[b]:  # fill in our operand of each successor's phis
            for var, node in phi.get(s, {}).items():
                node.args[b] = current(var)
        for c in children[b]:
            visit(c)
        for var in defined:  # leaving b's subtree: its definitions go out of scope
            stacks[var].pop()

    visit(entry)
    return out, phi
```

```cpp
struct Stmt {
    std::string dst;
    std::vector<std::string> srcs;
};

struct Phi {
    std::string dst;
    std::map<int, std::string> args;  // predecessor block -> incoming name
};

// Renames `code` in place and returns phi[b][var]. "undef" marks a use with no reaching def.
std::vector<std::map<std::string, Phi>> rename(std::vector<std::vector<Stmt>>& code,
                                               const Graph& succ, const std::vector<int>& idom,
                                               const std::vector<std::set<std::string>>& phis,
                                               int entry = 0) {
    int n = succ.size();
    Graph children(n);
    for (int b = 0; b < n; b++)
        if (b != entry && idom[b] != -1) children[idom[b]].push_back(b);
    std::map<std::string, int> count;
    std::map<std::string, std::vector<std::string>> stacks;  // var -> live versions
    std::vector<std::map<std::string, Phi>> phi(n);
    for (int b = 0; b < n; b++)
        for (auto& var : phis[b]) phi[b][var] = {};

    auto new_name = [&](const std::string& var) {
        stacks[var].push_back(var + std::to_string(++count[var]));
        return stacks[var].back();
    };
    auto current = [&](const std::string& var) {
        return stacks[var].empty() ? std::string("undef") : stacks[var].back();
    };

    auto visit = [&](auto&& self, int b) -> void {  // preorder walk of the dominator tree
        std::vector<std::string> defined;
        for (auto& [var, node] : phi[b]) {
            node.dst = new_name(var);
            defined.push_back(var);
        }
        for (Stmt& s : code[b]) {
            for (auto& src : s.srcs) src = current(src);  // read before writing dst
            defined.push_back(s.dst);
            s.dst = new_name(s.dst);
        }
        for (int s : succ[b])  // fill in our operand of each successor's phis
            for (auto& [var, node] : phi[s]) node.args[b] = current(var);
        for (int c : children[b]) self(self, c);
        for (auto& var : defined) stacks[var].pop_back();  // leaving b's subtree
    };

    visit(visit, entry);
    return phi;
}
```

**Gotchas**:
- **This is minimal SSA, not pruned SSA.** It places a φ for `v` at a join even if `v` is dead there. Pruned SSA only places φs where the variable is live-in, which means running liveness first ([section 6](#dataflow)) - LLVM's mem2reg computes live-in blocks for exactly this reason.
- **φs at the top of a block execute simultaneously.** All of them read their operands before any of them writes. Forgetting this when you *leave* SSA (lowering φs to copies) gives you the classic "lost copy" and "swap" bugs; that's also why out-of-SSA translation splits critical edges.
- The frontier algorithm above relies on the entry block having no predecessors (otherwise it misses `entry ∈ DF(entry)`).
- `visit` recurses once per level of the dominator tree. That's usually shallow, but a long chain of blocks can blow Python's recursion limit; the fix is the same explicit "enter/exit" stack as in `dominance_checker`.

**In the wild**:
- [`llvm/Support/GenericIteratedDominanceFrontier.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Support/GenericIteratedDominanceFrontier.h) - LLVM computes the iterated frontier directly (Sreedhar and Gao's linear-time algorithm) instead of building every `DF(X)`
- [`PromoteMemoryToRegister.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Utils/PromoteMemoryToRegister.cpp) (mem2reg: allocas to SSA values, pruned by liveness)
- [`mlir/lib/Transforms/Mem2Reg.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/mlir/lib/Transforms/Mem2Reg.cpp) (MLIR has no φ-nodes; merged values become block arguments)

# 4. Natural loops and reducibility {#loops}

**Tells**: "find the loops", "what's a back edge?", "loop header / latch / preheader", "loop nesting", "is this CFG reducible?".

An edge `u -> h` is a **back edge** if `h` dominates `u`; `h` is the loop **header** and `u` a **latch**.
The **natural loop** of that back edge is `h` plus every block that can reach `u` without going through `h` - a backwards walk from the latch that stops at the header.
Back edges that share a header are merged into a single loop.
Two loops with different headers are either disjoint or one is nested inside the other, which gives you the loop nesting forest.

A CFG is **reducible** if every DFS back edge (a "retreating" edge, from [section 1](#dfs-orders)) is also a dominator back edge.
Equivalently, every cycle has a single entry.
The canonical irreducible CFG is `0 -> 1, 0 -> 2, 1 <-> 2`: the cycle `{1, 2}` can be entered at either block, so neither dominates the other and there's no header.

```python
def natural_loops(succ: Graph, idom: Mapping[int, int],
                  entry: int = 0) -> defaultdict[int, set[int]]:
    dom = dominance_checker(idom, entry)
    preds: defaultdict[int, list[int]] = defaultdict(list)
    for u in idom:  # reachable blocks only
        for v in succ[u]:
            preds[v].append(u)
    loops: defaultdict[int, set[int]] = defaultdict(set)  # header -> blocks in its loop
    for u in idom:
        for h in succ[u]:
            if dom(h, u):  # u -> h is a back edge
                body = loops[h]
                body.add(h)
                work = [u]
                while work:  # everything that reaches u without going through h
                    x = work.pop()
                    if x not in body:
                        body.add(x)
                        work.extend(preds[x])
    return loops

def is_reducible(succ: Graph, idom: Mapping[int, int], entry: int = 0) -> bool:
    _, _, _, kinds = dfs_orders(succ, entry)
    dom = dominance_checker(idom, entry)
    return all(dom(v, u) for (u, v), kind in kinds.items() if kind == "back")
```

```cpp
std::map<int, std::set<int>> natural_loops(const Graph& succ, const std::vector<int>& idom,
                                           int entry = 0) {
    int n = succ.size();
    DomTree dom(idom, entry);
    Graph preds(n);
    for (int u = 0; u < n; u++)
        if (idom[u] != -1)  // reachable blocks only
            for (int v : succ[u]) preds[v].push_back(u);
    std::map<int, std::set<int>> loops;  // header -> blocks in the loop (header included)
    for (int u = 0; u < n; u++) {
        if (idom[u] == -1) continue;
        for (int h : succ[u]) {
            if (!dom.dominates(h, u)) continue;  // not a back edge
            std::set<int>& body = loops[h];
            body.insert(h);
            std::vector<int> work = {u};
            while (!work.empty()) {  // everything that reaches u without going through h
                int x = work.back();
                work.pop_back();
                if (!body.insert(x).second) continue;
                work.insert(work.end(), preds[x].begin(), preds[x].end());
            }
        }
    }
    return loops;
}

bool is_reducible(const Graph& succ, const std::vector<int>& idom, int entry = 0) {
    DomTree dom(idom, entry);
    for (auto& [edge, kind] : dfs_orders(succ, entry).kinds)
        if (kind == Edge::Back && !dom.dominates(edge.second, edge.first)) return false;
    return true;
}
```

**Gotchas**:
- **Exclude unreachable predecessors** in the backward walk. An unreachable block can branch into the loop body, and you don't want it pulled into the loop.
- A DFS back edge `u -> v` where `v` doesn't dominate `u` is how you detect irreducibility.
- Optimizations want canonical loops: a single **preheader** (the one block outside the loop that branches to the header), a single latch, and dedicated exit blocks. LLVM's LoopSimplify creates them.
- Irreducible control flow is rare in compiler-generated code but shows up from `goto`, some lowerings, and other frontends. The textbook fix is node splitting (which can blow up exponentially); LLVM's FixIrreducible pass instead routes all entries into the cycle through a new header block, turning it into a natural loop. LLVM's `CycleInfo` generalizes loops to arbitrary (possibly irreducible) cycles.

**In the wild**:
- [`llvm/Analysis/LoopInfo.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/LoopInfo.h)
- [`LoopSimplify.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Utils/LoopSimplify.cpp)
- [`llvm/ADT/GenericCycleInfo.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/ADT/GenericCycleInfo.h) and [`FixIrreducible.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Utils/FixIrreducible.cpp)

# 5. Strongly connected components {#sccs}

**Tells**: "process the call graph bottom-up", "find mutually recursive functions", "which statements in this loop can be split into separate loops?", "condense the graph".

In the LeetCode post I called SCCs niche; in compilers they're everywhere.
Tarjan's algorithm finds them in one DFS: each vertex gets a discovery `index` and a `low` value (the smallest index reachable from its DFS subtree through vertices still on the stack), and a vertex whose `low` equals its own `index` is the root of an SCC, which is everything above it on the stack.

The property that makes Tarjan's the right choice for compilers is the **output order**: SCCs come out in *reverse topological order* of the condensation (the DAG you get by collapsing each SCC to a single vertex).
For a call graph, that's exactly "callees before callers", the order a bottom-up interprocedural analysis (inlining, function attribute inference) wants.

```python
def sccs(succ: Graph) -> list[list[int]]:
    n = len(succ)
    index, low, on_stack = [-1] * n, [0] * n, [False] * n
    stack: list[int] = []
    out: list[list[int]] = []
    t = 0
    for s in range(n):
        if index[s] != -1:
            continue
        index[s] = low[s] = t
        t += 1
        stack.append(s)
        on_stack[s] = True
        work: list[tuple[int, Iterator[int]]] = [(s, iter(succ[s]))]
        while work:
            u, it = work[-1]
            v = next(it, None)
            if v is None:  # u is finished
                work.pop()
                if work:
                    parent = work[-1][0]
                    low[parent] = min(low[parent], low[u])
                if low[u] == index[u]:  # u is the root of an SCC
                    comp = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp.append(w)
                        if w == u:
                            break
                    out.append(comp)
            elif index[v] == -1:
                index[v] = low[v] = t
                t += 1
                stack.append(v)
                on_stack[v] = True
                work.append((v, iter(succ[v])))
            elif on_stack[v]:
                low[u] = min(low[u], index[v])
    return out  # reverse topological order: callees before callers
```

```cpp
std::vector<std::vector<int>> sccs(const Graph& succ) {
    int n = succ.size(), t = 0;
    std::vector<int> index(n, -1), low(n, 0), stack;
    std::vector<bool> on_stack(n);
    std::vector<std::vector<int>> out;
    auto discover = [&](int v) {
        index[v] = low[v] = t++;
        stack.push_back(v);
        on_stack[v] = true;
    };
    for (int s = 0; s < n; s++) {
        if (index[s] != -1) continue;
        discover(s);
        std::vector<std::pair<int, std::size_t>> work = {{s, 0}};  // (vertex, next successor)
        while (!work.empty()) {
            auto [u, i] = work.back();
            if (i == succ[u].size()) {  // u is finished
                work.pop_back();
                if (!work.empty()) {
                    int parent = work.back().first;
                    low[parent] = std::min(low[parent], low[u]);
                }
                if (low[u] == index[u]) {  // u is the root of an SCC
                    std::vector<int> comp;
                    int w;
                    do {
                        w = stack.back();
                        stack.pop_back();
                        on_stack[w] = false;
                        comp.push_back(w);
                    } while (w != u);
                    out.push_back(comp);
                }
                continue;
            }
            int v = succ[u][work.back().second++];
            if (index[v] == -1) {
                discover(v);
                work.push_back({v, 0});
            } else if (on_stack[v]) {
                low[u] = std::min(low[u], index[v]);
            }
        }
    }
    return out;  // reverse topological order: callees before callers
}
```

**Gotchas**:
- **A self-recursive function is an SCC of size one with a self-edge.** "Is this function recursive?" has to check for the self-loop, not just the component size.
- On meeting an on-stack vertex `v`, the textbook update is `low[u] = min(low[u], index[v])`. Using `low[v]` there also identifies SCCs correctly, but don't carry it over to bridges/articulation points, where it's wrong.
- The call graph changes *while* you're walking it (inlining adds and removes edges), which is why LLVM's CGSCC pass manager sits on top of a `LazyCallGraph` that can update SCCs in place.
- **Loop distribution** (Allen and Kennedy): build the dependence graph between the statements of a loop body and find its SCCs. Statements in a non-trivial SCC (a dependence cycle) have to stay together in one sequential loop; every other statement can get its own loop - often a vectorizable one - emitted in topological order of the condensation.

**In the wild**:
- [`llvm/ADT/SCCIterator.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/ADT/SCCIterator.h) (Tarjan's, as an iterator)
- [`llvm/Analysis/LazyCallGraph.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/LazyCallGraph.h) and [`CGSCCPassManager.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/Analysis/CGSCCPassManager.h)
- [`LoopDistribute.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/LoopDistribute.cpp)

# 6. Dataflow analysis as a fixpoint {#dataflow}

**Tells**: "liveness", "reaching definitions", "available expressions", "constant propagation", "will your analysis terminate?".

A dataflow analysis assigns each block a fact from a **lattice** (sets of live variables, constant values, ...).
Each block has a **transfer function** (how the block changes the fact) and facts from multiple predecessors are combined with a **join**.
You iterate until nothing changes.
A **worklist** makes that efficient: only revisit a block when one of its inputs changed.

Why does it terminate?
If the transfer functions are **monotone** and the lattice has **finite height**, each block's fact can only move up the lattice a bounded number of times.
(If they're also **distributive**, the fixpoint is as precise as considering every path separately - the "meet over all paths" solution.)

A backward analysis is just a forward analysis on the reversed CFG.
Liveness is the classic example: `live_in(b) = use(b) ∪ (live_out(b) - def(b))`, where `live_out(b)` is the union of the successors' `live_in`:

```python
def forward_dataflow(succ: Graph, entry: int, entry_fact: F, bottom: F,
                     join: Callable[[F, F], F],
                     transfer: Callable[[int, F], F]) -> tuple[dict[int, F], dict[int, F]]:
    preds: defaultdict[int, list[int]] = defaultdict(list)
    for u, vs in enumerate(succ):
        for v in vs:
            preds[v].append(u)
    _, _, rpo, _ = dfs_orders(succ, entry)
    out = {b: bottom for b in rpo}
    inn: dict[int, F] = {}
    work, queued = deque(rpo), set(rpo)  # seed in reverse postorder
    while work:
        b = work.popleft()
        queued.discard(b)
        facts = [out[p] for p in preds[b] if p in out]
        if b == entry:
            facts.append(entry_fact)
        inn[b] = reduce(join, facts, bottom)
        new = transfer(b, inn[b])
        if new != out[b]:
            out[b] = new
            for s in succ[b]:
                if s not in queued:
                    queued.add(s)
                    work.append(s)
    return inn, out

Live = frozenset[str]

# Backward analysis = forward analysis on the reversed CFG. Returns (live_in, live_out).
def liveness(succ: Graph, use: Sequence[set[str]],
             defs: Sequence[set[str]]) -> tuple[dict[int, Live], dict[int, Live]]:
    n = len(succ)
    rev: list[list[int]] = [[] for _ in range(n + 1)]  # node n is a virtual exit
    for u in range(n):
        for v in succ[u]:
            rev[v].append(u)
        if not succ[u]:
            rev[n].append(u)
    use, defs = [*use, set()], [*defs, set()]
    empty: Live = frozenset()
    live_out, live_in = forward_dataflow(
        rev, n, empty, empty, lambda a, b: a | b,
        lambda b, out: frozenset(use[b]) | (out - defs[b]))
    return live_in, live_out
```

```cpp
template <class Fact, class Join, class Transfer>
std::pair<std::vector<Fact>, std::vector<Fact>> forward_dataflow(
    const Graph& succ, int entry, const Fact& entry_fact, const Fact& bottom, Join join,
    Transfer transfer) {
    int n = succ.size();
    Graph preds(n);
    for (int u = 0; u < n; u++)
        for (int v : succ[u]) preds[v].push_back(u);
    std::vector<int> rpo = dfs_orders(succ, entry).rpo;
    std::vector<bool> reachable(n), queued(n);
    for (int b : rpo) reachable[b] = queued[b] = true;
    std::vector<Fact> in(n, bottom), out(n, bottom);
    std::deque<int> work(rpo.begin(), rpo.end());  // seed in reverse postorder
    while (!work.empty()) {
        int b = work.front();
        work.pop_front();
        queued[b] = false;
        Fact fact = b == entry ? join(bottom, entry_fact) : bottom;
        for (int p : preds[b])
            if (reachable[p]) fact = join(fact, out[p]);
        in[b] = fact;
        Fact next = transfer(b, in[b]);
        if (next != out[b]) {
            out[b] = std::move(next);
            for (int s : succ[b]) {
                if (!queued[s]) {
                    queued[s] = true;
                    work.push_back(s);
                }
            }
        }
    }
    return {in, out};
}

using VarSet = std::set<std::string>;

// Backward analysis = forward analysis on the reversed CFG. Returns (live_in, live_out).
std::pair<std::vector<VarSet>, std::vector<VarSet>> liveness(const Graph& succ,
                                                             std::vector<VarSet> use,
                                                             std::vector<VarSet> defs) {
    int n = succ.size();
    Graph rev(n + 1);  // node n is a virtual exit
    for (int u = 0; u < n; u++) {
        for (int v : succ[u]) rev[v].push_back(u);
        if (succ[u].empty()) rev[n].push_back(u);
    }
    use.emplace_back();
    defs.emplace_back();
    auto join = [](VarSet a, const VarSet& b) {
        a.insert(b.begin(), b.end());
        return a;
    };
    auto transfer = [&](int b, const VarSet& out) {
        VarSet in = use[b];
        for (auto& v : out)
            if (!defs[b].count(v)) in.insert(v);
        return in;
    };
    auto [live_out, live_in] = forward_dataflow(rev, n, VarSet{}, VarSet{}, join, transfer);
    live_in.pop_back();  // drop the virtual exit
    live_out.pop_back();
    return {live_in, live_out};
}
```

**Gotchas**:
- **Seed the worklist in RPO** (forward) - or in RPO of the reversed CFG for backward problems, which `liveness` gets for free by running the forward solver on the reversed graph.
- **Blocks that can't reach an exit** (infinite loops) are unreachable in the reversed CFG and get no facts from this template. If you care about them, connect them to the virtual exit too.
- **May vs must.** "May" analyses (liveness, reaching definitions) join with union and start from the empty set. "Must" analyses (available expressions - and dominators: `Dom(b) = {b} ∪ ⋂ Dom(preds)`) join with intersection and must start from ⊤, "everything"; start them from the empty set and you get a correct but useless answer.
- **Sparse conditional constant propagation** (Wegman and Zadeck) is the one interviewers love. It runs over SSA with *two* worklists - CFG edges newly found executable, and SSA def-use edges whose value changed - and a three-level lattice (undefined → constant → overdefined). Because it's optimistic (unreached code is assumed not to execute) it finds constants that constant propagation and dead code elimination can't find even when run alternately.

**In the wild**:
- [`mlir/Analysis/DataFlowFramework.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/mlir/include/mlir/Analysis/DataFlowFramework.h) (MLIR's generic `DataFlowSolver`) and [`LivenessAnalysis.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/mlir/include/mlir/Analysis/DataFlow/LivenessAnalysis.h)
- [`SCCPSolver.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Utils/SCCPSolver.cpp) and [`mlir/lib/Transforms/SCCP.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/mlir/lib/Transforms/SCCP.cpp)

# 7. Union-find in disguise: alias analysis and unification {#union-find}

**Tells**: "points-to analysis", "may these two pointers alias?", "Steensgaard vs Andersen", "type inference", "unification".

**Steensgaard's** points-to analysis is union-find with one extra field: every equivalence class of abstract locations points to *at most one* other class.
An assignment like `p = q` doesn't add "q's targets to p's targets"; it *unifies* what `p` and `q` point to.
Unifying two classes forces their pointees to be unified as well, recursively.
The result is near-linear time and flow- and context-insensitive.

**Andersen's** analysis is the precise alternative: `p = q` means `pts(q) ⊆ pts(p)`, solved by propagating along a constraint graph until a fixpoint, which is cubic in the worst case.

**Hindley-Milner** type inference is the same unification idea applied to types: type variables are union-find nodes, and unifying `List[a]` with `List[Int]` merges the two nodes and then recursively unifies `a` with `Int`.

```python
class Steensgaard:
    def __init__(self) -> None:
        self.parent: dict[Hashable, Hashable] = {}
        self.pointee: dict[Hashable, Hashable] = {}  # root -> the one node it may point to

    def find(self, x: Hashable) -> Hashable:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def pts(self, x: Hashable) -> Hashable:  # x's pointee, created on demand
        x = self.find(x)
        if x not in self.pointee:
            self.pointee[x] = ("loc", x)  # a fresh abstract location
        return self.find(self.pointee[x])

    def join(self, a: Hashable, b: Hashable) -> None:
        a, b = self.find(a), self.find(b)
        if a == b:
            return
        pa, pb = self.pointee.pop(a, None), self.pointee.pop(b, None)
        self.parent[b] = a
        if pa is not None and pb is not None:
            self.pointee[a] = pa
            self.join(pa, pb)  # merged nodes must have merged pointees
        elif pa is not None or pb is not None:
            self.pointee[a] = pa if pa is not None else pb

    def addr(self, p: Hashable, x: Hashable) -> None:  # p = &x
        self.join(self.pts(p), x)

    def copy(self, p: Hashable, q: Hashable) -> None:  # p = q
        self.join(self.pts(p), self.pts(q))

    def load(self, p: Hashable, q: Hashable) -> None:  # p = *q
        self.join(self.pts(p), self.pts(self.pts(q)))

    def store(self, p: Hashable, q: Hashable) -> None:  # *p = q
        self.join(self.pts(self.pts(p)), self.pts(q))

    def may_alias(self, p: Hashable, q: Hashable) -> bool:
        return self.pts(p) == self.pts(q)
```

```cpp
class Steensgaard {
    std::vector<int> parent, pointee;  // pointee[root] = the node its members may point to

    int make_node() {
        parent.push_back(parent.size());
        pointee.push_back(-1);
        return parent.size() - 1;
    }

public:
    explicit Steensgaard(int num_vars) {  // variables are nodes 0 .. num_vars - 1
        for (int i = 0; i < num_vars; i++) make_node();
    }

    int find(int x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    }

    int pts(int x) {  // x's pointee, created on demand
        x = find(x);
        if (pointee[x] == -1) {
            int loc = make_node();  // a fresh abstract location
            pointee[x] = loc;
        }
        return find(pointee[x]);
    }

    void join(int a, int b) {
        a = find(a), b = find(b);
        if (a == b) return;
        int pa = pointee[a], pb = pointee[b];
        pointee[b] = -1;
        parent[b] = a;
        if (pa != -1 && pb != -1) {
            join(pa, pb);  // merged nodes must have merged pointees
        } else {
            pointee[a] = pa != -1 ? pa : pb;
        }
    }

    void addr(int p, int x) { join(pts(p), x); }                // p = &x
    void copy(int p, int q) { join(pts(p), pts(q)); }           // p = q
    void load(int p, int q) { join(pts(p), pts(pts(q))); }      // p = *q
    void store(int p, int q) { join(pts(pts(p)), pts(q)); }     // *p = q
    bool may_alias(int p, int q) { return pts(p) == pts(q); }
};
```

**Gotchas**:
- **`join` must merge pointees recursively.** That's the difference between unification and plain union-find. It terminates because every non-trivial `join` reduces the number of classes by one.
- **Steensgaard's imprecision comes from symmetry.** With `p = &x; q = &y; r = p; r = q`, Andersen says `pts(r) = {x, y}` and `p` and `q` don't alias. Steensgaard merges `x` and `y` into one class (both are "what `r` points to"), so now `p` and `q` *may* alias.
- **Andersen and cycles.** Variables on a cycle of `⊆` constraints must have identical points-to sets, so practical solvers collapse such cycles into one node as they find them (e.g. Hardekopf and Lin's lazy cycle detection).
- **Hindley-Milner needs an occurs check**: unifying `a` with `List[a]` must fail, or you've built an infinite type.

**In the wild**:
- [`llvm/ADT/EquivalenceClasses.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/ADT/EquivalenceClasses.h) (LLVM's union-find)
- LLVM shipped both Steensgaard-style and Andersen-style alias analyses ([`CFLSteensAliasAnalysis.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-15.0.0/llvm/lib/Analysis/CFLSteensAliasAnalysis.cpp), [`CFLAndersAliasAnalysis.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-15.0.0/llvm/lib/Analysis/CFLAndersAliasAnalysis.cpp)) until they were removed in LLVM 16

# 8. Partition refinement: global value numbering {#gvn}

**Tells**: "global value numbering", "prove these two expressions compute the same value", "congruence", "minimize this DFA".

The simple approach to value numbering is hashing: give each expression the number of `(opcode, numbers of its operands)`.
That's **pessimistic**: it needs operand numbers before it can number an expression, and in a loop the φ-node's operands include values computed *later* in the loop.
So with `x = φ(0, x + 1)` and `y = φ(0, y + 1)` it can never prove `x == y`.

The **optimistic** approach (Alpern, Wegman and Zadeck) runs the other way: start by assuming every pair of nodes with the same label (opcode, constant) is congruent, then repeatedly *split* any class whose members have operands in different classes, until nothing splits.
That computes the greatest fixpoint, and it proves `x == y` above, because nothing ever forces them apart:

```python
# label[v] = opcode (+ constant value, + block for phis); operands[v] = operand nodes
def congruence_classes(label: Sequence[Hashable], operands: Sequence[Sequence[int]]) -> list[int]:
    ids: dict[Hashable, int] = {}
    cls = [ids.setdefault(label[v], len(ids)) for v in range(len(label))]  # optimistic start
    while True:
        sig: dict[tuple[int, tuple[int, ...]], int] = {}
        new = [sig.setdefault((cls[v], tuple(cls[o] for o in operands[v])), len(sig))
               for v in range(len(label))]
        if len(sig) == len(set(cls)):  # nothing split: stable
            return new
        cls = new
```

```cpp
// label[v] = opcode (+ constant value, + block for phis); operands[v] = operand nodes
std::vector<int> congruence_classes(const std::vector<std::string>& label, const Graph& operands) {
    int n = label.size();
    std::map<std::string, int> ids;
    std::vector<int> cls(n);
    for (int v = 0; v < n; v++)  // optimistic start: same label => same class
        cls[v] = ids.emplace(label[v], ids.size()).first->second;
    for (std::size_t num_classes = ids.size();;) {
        std::map<std::vector<int>, int> sig;  // (class, operand classes...) -> new class
        std::vector<int> next(n);
        for (int v = 0; v < n; v++) {
            std::vector<int> key = {cls[v]};
            for (int o : operands[v]) key.push_back(cls[o]);
            next[v] = sig.emplace(key, sig.size()).first->second;
        }
        if (sig.size() == num_classes) return next;  // nothing split: stable
        num_classes = sig.size();
        cls = std::move(next);
    }
}
```

**Gotchas**:
- **Labels must contain everything that distinguishes nodes**: a constant's value, and for φs, the block they're in (φs in different blocks merge different control flow, even if their operands are congruent).
- **Commutative operations**: canonicalize the operand order (e.g. sort the operand classes for `add`) or `a + b` and `b + a` end up in different classes.
- **Congruent isn't the same as replaceable.** You can only replace `y` with a congruent `x` if `x`'s definition dominates `y`. Otherwise you need code motion (partial redundancy elimination).
- This round-based version is $$O(n^2)$$. The original uses Hopcroft's partition refinement ("always process the smaller half"), which is $$O(n \log n)$$ - the same algorithm that minimizes DFAs, where states start split into accepting/non-accepting and the "operands" are the transitions on each symbol.

**In the wild**:
- [`NewGVN.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/NewGVN.cpp) (congruence classes, based on Gargi's "A Sparse Algorithm for Predicated Global Value Numbering")
- [`GVN.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/Transforms/Scalar/GVN.cpp) (the older, hash-based pass)

# 9. Register allocation as graph coloring {#regalloc}

**Tells**: "interference graph", "allocate registers", "spill", "coalesce", "is this graph k-colorable?", "why is register allocation easier on SSA?".

Two variables **interfere** if they're live at the same time; then they can't share a register.
Build the interference graph from liveness: walk each block backwards, maintaining the live set, and make each definition interfere with everything live just after it:

```python
# code[b] = [(dst, [srcs]), ...]; live_out[b] from liveness
def build_interference(code: Sequence[Sequence[Stmt]],
                       live_out: Mapping[int, Iterable[str]] | Sequence[Iterable[str]]
                       ) -> defaultdict[str, set[str]]:
    graph: defaultdict[str, set[str]] = defaultdict(set)
    for b, stmts in enumerate(code):
        live = set(live_out[b])
        for dst, srcs in reversed(stmts):
            graph[dst]  # every definition is a node, even if it interferes with nothing
            for v in live - {dst}:
                graph[dst].add(v)
                graph[v].add(dst)
            live.discard(dst)
            live.update(srcs)
    return graph
```

```cpp
using Interference = std::map<std::string, std::set<std::string>>;

// code[b] = statements of block b; live_out from liveness
Interference build_interference(const std::vector<std::vector<Stmt>>& code,
                                const std::vector<VarSet>& live_out) {
    Interference graph;
    for (std::size_t b = 0; b < code.size(); b++) {
        VarSet live = live_out[b];
        for (auto it = code[b].rbegin(); it != code[b].rend(); ++it) {
            graph[it->dst];  // every definition is a node, even if it interferes with nothing
            for (auto& v : live) {
                if (v == it->dst) continue;
                graph[it->dst].insert(v);
                graph[v].insert(it->dst);
            }
            live.erase(it->dst);
            live.insert(it->srcs.begin(), it->srcs.end());
        }
    }
    return graph;
}
```

Assigning registers is then coloring that graph with `k` colors (registers).
Graph coloring is NP-complete, and Chaitin showed any graph can show up as an interference graph, so allocators use a heuristic.
**Chaitin's** observation: a node with fewer than `k` neighbors can always be colored, whatever its neighbors get, so remove it and recurse ("simplify").
When every remaining node has `k` or more neighbors, pick one to spill.
**Briggs'** improvement: don't spill it yet, push it *optimistically* - its neighbors may end up sharing colors, leaving one free.
Then pop the nodes back off ("select"), giving each the lowest color its already-colored neighbors don't use:

```python
# Chaitin-Briggs: simplify, (optimistically) spill, select. Returns (coloring, spilled).
def color(graph: Mapping[T, set[T]], k: int) -> tuple[dict[T, int], list[T]]:
    degree = {v: len(ns) for v, ns in graph.items()}
    removed: set[T] = set()
    stack: list[T] = []
    while len(stack) < len(graph):
        v = next((v for v in graph if v not in removed and degree[v] < k), None)
        if v is None:  # everyone has >= k neighbors: pick a spill candidate, push it anyway
            v = max((v for v in graph if v not in removed), key=degree.__getitem__)
        removed.add(v)
        stack.append(v)
        for u in graph[v]:
            degree[u] -= 1
    coloring: dict[T, int] = {}
    spilled: list[T] = []
    while stack:
        v = stack.pop()
        used = {coloring[u] for u in graph[v] if u in coloring}
        free = next((c for c in range(k) if c not in used), None)
        if free is None:
            spilled.append(v)  # an actual spill
        else:
            coloring[v] = free
    return coloring, spilled

# Optimal for chordal graphs, e.g. interference graphs of programs in SSA form.
def color_chordal(graph: Mapping[T, set[T]]) -> dict[T, int]:
    weight = {v: 0 for v in graph}
    order: list[T] = []
    done: set[T] = set()
    while len(order) < len(graph):  # maximum cardinality search
        v = max((v for v in graph if v not in done), key=weight.__getitem__)
        order.append(v)
        done.add(v)
        for u in graph[v]:
            if u not in done:
                weight[u] += 1
    coloring: dict[T, int] = {}
    for v in order:
        used = {coloring[u] for u in graph[v] if u in coloring}
        coloring[v] = next(c for c in range(len(graph)) if c not in used)
    return coloring
```

```cpp
// Chaitin-Briggs: simplify, (optimistically) spill, select. Returns (coloring, spilled).
std::pair<std::map<std::string, int>, std::vector<std::string>> color(const Interference& graph,
                                                                      int k) {
    std::map<std::string, int> degree, coloring;
    for (auto& [v, ns] : graph) degree[v] = ns.size();
    std::set<std::string> removed;
    std::vector<std::string> stack, spilled;
    while (stack.size() < graph.size()) {
        const std::string* pick = nullptr;
        for (auto& [v, ns] : graph) {
            if (!removed.count(v) && degree[v] < k) {
                pick = &v;
                break;
            }
        }
        if (!pick)  // everyone has >= k neighbors: pick a spill candidate, push it anyway
            for (auto& [v, ns] : graph)
                if (!removed.count(v) && (!pick || degree[v] > degree[*pick])) pick = &v;
        removed.insert(*pick);
        stack.push_back(*pick);
        for (auto& u : graph.at(*pick)) degree[u]--;
    }
    while (!stack.empty()) {
        std::string v = stack.back();
        stack.pop_back();
        std::set<int> used;
        for (auto& u : graph.at(v))
            if (coloring.count(u)) used.insert(coloring[u]);
        int c = 0;
        while (used.count(c)) c++;
        if (c < k) coloring[v] = c;
        else spilled.push_back(v);  // an actual spill
    }
    return {coloring, spilled};
}

// Optimal for chordal graphs, e.g. interference graphs of programs in SSA form.
std::map<std::string, int> color_chordal(const Interference& graph) {
    std::map<std::string, int> weight, coloring;
    std::vector<std::string> order;
    std::set<std::string> done;
    while (order.size() < graph.size()) {  // maximum cardinality search
        const std::string* best = nullptr;
        for (auto& [v, ns] : graph)
            if (!done.count(v) && (!best || weight[v] > weight[*best])) best = &v;
        order.push_back(*best);
        done.insert(*best);
        for (auto& u : graph.at(*best))
            if (!done.count(u)) weight[u]++;
    }
    for (auto& v : order) {
        std::set<int> used;
        for (auto& u : graph.at(v))
            if (coloring.count(u)) used.insert(coloring[u]);
        int c = 0;
        while (used.count(c)) c++;
        coloring[v] = c;
    }
    return coloring;
}
```

The second function is the punchline for **SSA**: the interference graph of a strict SSA program is **chordal** (Hack, and independently Bouchez et al. and Brisk et al.).
Chordal graphs can be colored *optimally* in polynomial time - visit the nodes in maximum cardinality search order and color greedily - and the number of colors needed is exactly the maximum number of variables live at once.
So on SSA you can decide spilling first (bring the maximum number of live variables down to `k`) and then color without any further spills.

**Gotchas**:
- **Copies**: for `a = b`, `a` and `b` don't interfere just because of the copy (otherwise you could never coalesce them). **Coalescing** merges such pairs to delete the move, using a conservative test (Briggs or George) so it doesn't turn a colorable graph into an uncolorable one.
- The "find a node with degree < k" scan here is $$O(n)$$ per step; real implementations keep nodes in degree buckets.
- **Spill choice**: spill cost divided by degree is the classic heuristic, and the short live ranges created by spill code get infinite cost so you never spill them again.
- **Precolored nodes**: physical registers required by calling conventions or instruction constraints are fixed colors in the graph.
- **LLVM doesn't color graphs.** Its default "Greedy" allocator assigns live intervals in priority order, evicting and splitting live ranges as needed (and there's a PBQP-based allocator as an alternative). GCC's IRA does use Chaitin-Briggs coloring. **Linear scan** (Poletto and Sarkar) treats live ranges as intervals - which is [section 12](#memory-planning).

**In the wild**:
- [`RegAllocGreedy.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/RegAllocGreedy.cpp), [`RegAllocBasic.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/RegAllocBasic.cpp), [`RegAllocPBQP.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/RegAllocPBQP.cpp), [`LiveIntervals.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/LiveIntervals.cpp)
- [GCC's `ira-color.cc`](https://github.com/gcc-mirror/gcc/blob/master/gcc/ira-color.cc) (Chaitin-Briggs)

# 10. List scheduling {#scheduling}

**Tells**: "schedule these instructions", "critical path", "instruction-level parallelism", "hide latency", "modulo scheduling".

Inside a basic block, instructions form a **dependence DAG**: an edge `u -> v` means `v` can't issue until `u`'s result is ready, `latency[u]` cycles later.
Finding an optimal schedule with limited issue slots is NP-hard, so everyone uses **list scheduling**: each cycle, among the *ready* instructions (all predecessors issued and their latencies elapsed), issue the highest-priority ones that fit.
The standard priority is the **critical path**: the longest latency-weighted path from the instruction to the end of the block - i.e. DP on a DAG, pattern 11 in the LeetCode post.

```python
# deps = [(u, v)]: v may issue latency[u] cycles after u. width = issue slots per cycle.
def list_schedule(n: int, deps: Iterable[tuple[int, int]], latency: Sequence[int],
                  width: int) -> list[int]:
    succ: defaultdict[int, list[int]] = defaultdict(list)
    indeg = [0] * n
    for u, v in deps:
        succ[u].append(v)
        indeg[v] += 1
    # priority = critical path: the longest latency-weighted path from u to a sink
    prio, order, q = [0] * n, [], deque(u for u in range(n) if indeg[u] == 0)
    remaining = indeg[:]
    while q:
        u = q.popleft()
        order.append(u)
        for v in succ[u]:
            remaining[v] -= 1
            if remaining[v] == 0:
                q.append(v)
    for u in reversed(order):
        prio[u] = latency[u] + max((prio[v] for v in succ[u]), default=0)
    earliest, start = [0] * n, [-1] * n
    pending = [(0, u) for u in range(n) if indeg[u] == 0]  # (earliest cycle, node)
    ready: list[tuple[int, int]] = []  # max-heap on priority
    cycle = issued = 0
    while issued < n:
        while pending and pending[0][0] <= cycle:
            _, u = heapq.heappop(pending)
            heapq.heappush(ready, (-prio[u], u))
        for _ in range(width):
            if not ready:
                break
            _, u = heapq.heappop(ready)
            start[u] = cycle
            issued += 1
            for v in succ[u]:
                earliest[v] = max(earliest[v], cycle + latency[u])
                indeg[v] -= 1
                if indeg[v] == 0:
                    heapq.heappush(pending, (earliest[v], v))
        cycle += 1
    return start
```

```cpp
// deps = {(u, v)}: v may issue latency[u] cycles after u. width = issue slots per cycle.
std::vector<int> list_schedule(int n, const std::vector<std::pair<int, int>>& deps,
                               const std::vector<int>& latency, int width) {
    Graph succ(n);
    std::vector<int> indeg(n);
    for (auto [u, v] : deps) {
        succ[u].push_back(v);
        indeg[v]++;
    }
    // priority = critical path: the longest latency-weighted path from u to a sink
    std::vector<int> order, remaining = indeg, prio(n);
    for (int u = 0; u < n; u++)
        if (indeg[u] == 0) order.push_back(u);
    for (std::size_t i = 0; i < order.size(); i++)  // Kahn's, using `order` as the queue
        for (int v : succ[order[i]])
            if (--remaining[v] == 0) order.push_back(v);
    for (int i = n - 1; i >= 0; i--) {
        int u = order[i];
        prio[u] = latency[u];
        for (int v : succ[u]) prio[u] = std::max(prio[u], latency[u] + prio[v]);
    }
    using Item = std::pair<int, int>;
    std::priority_queue<Item, std::vector<Item>, std::greater<>> pending;  // (earliest, node)
    std::priority_queue<Item> ready;                                       // (priority, node)
    std::vector<int> earliest(n, 0), start(n, -1);
    for (int u = 0; u < n; u++)
        if (indeg[u] == 0) pending.push({0, u});
    for (int cycle = 0, issued = 0; issued < n; cycle++) {
        while (!pending.empty() && pending.top().first <= cycle) {
            int u = pending.top().second;
            pending.pop();
            ready.push({prio[u], u});
        }
        for (int slot = 0; slot < width && !ready.empty(); slot++) {
            int u = ready.top().second;
            ready.pop();
            start[u] = cycle;
            issued++;
            for (int v : succ[u]) {
                earliest[v] = std::max(earliest[v], cycle + latency[u]);
                if (--indeg[v] == 0) pending.push({earliest[v], v});
            }
        }
    }
    return start;
}
```

With unlimited issue width, this schedule finishes in exactly the critical path length, which is optimal.

**Gotchas**:
- **Top-down vs bottom-up.** This template schedules from the roots; you can also schedule from the sinks, and LLVM's machine scheduler can do both at once ("bidirectional").
- **Register pressure.** Maximizing parallelism stretches live ranges, which causes spills. Real schedulers balance latency against pressure, and scheduling before register allocation has different goals from scheduling after it.
- **Anti and output dependences** (write-after-read, write-after-write) are artifacts of reusing names; register renaming removes them. That's why scheduling *after* register allocation is more constrained.
- **Loops**: scheduling a loop body by itself leaves the pipeline draining at every back edge. **Software pipelining** (modulo scheduling) overlaps successive iterations instead.

**In the wild**:
- [`llvm/CodeGen/ScheduleDAG.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/CodeGen/ScheduleDAG.h) and [`MachineScheduler.h`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/include/llvm/CodeGen/MachineScheduler.h)
- [`MachinePipeliner.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/MachinePipeliner.cpp) (Swing Modulo Scheduling)

# 11. Instruction selection by tree covering {#isel}

**Tells**: "instruction selection", "tiling", "maximal munch", "BURS", "pattern matching on the DAG".

Instruction selection turns IR expressions into machine instructions.
Model each machine instruction as a **tree pattern** with a cost: `addi` covers `+(_, const)`, a load with an offset covers `load(+(_, const))`, a multiply-add covers `+(*(_, _), _)`.
Selecting instructions for an expression tree is then **tiling** it with patterns at minimum total cost, and on trees that's a bottom-up DP: the best tiling of a node is the cheapest pattern that matches there, plus the best tilings of the subtrees left uncovered (the `_` holes):

```python
Tree = tuple[str, *tuple["Tree", ...]]  # e.g. ("+", ("reg",), ("const",))
Pattern = str | tuple[str, *tuple["Pattern", ...]]  # like a Tree, where "_" matches any subtree

PATTERNS: list[tuple[str | None, Pattern, int]] = [  # (instruction, tree pattern, cost)
    (None, ("reg",), 0),
    ("li", ("const",), 1),
    ("add", ("+", "_", "_"), 1),
    ("addi", ("+", "_", ("const",)), 1),
    ("mul", ("*", "_", "_"), 3),
    ("madd", ("+", ("*", "_", "_"), "_"), 3),
    ("load", ("load", "_"), 4),
    ("loadoff", ("load", ("+", "_", ("const",))), 4),
]

def match(pat: Pattern, tree: Tree, holes: list[Tree]) -> bool:
    if pat == "_":
        holes.append(tree)
        return True
    return (pat[0] == tree[0] and len(pat) == len(tree)
            and all(match(p, t, holes) for p, t in zip(pat[1:], tree[1:])))

@cache
def select(tree: Tree) -> tuple[float, tuple[str, ...]]:  # (cost, instructions in order)
    best: tuple[float, tuple[str, ...]] = (float("inf"), ())
    for name, pat, cost in PATTERNS:
        holes: list[Tree] = []
        if match(pat, tree, holes):
            subs = [select(h) for h in holes]
            total = cost + sum(c for c, _ in subs)
            if total < best[0]:
                emitted = tuple(i for _, ins in subs for i in ins)
                best = (total, emitted + ((name,) if name else ()))
    return best
```

```cpp
struct Tree {
    std::string op;  // in a pattern, "_" matches any subtree (computed into a register)
    std::vector<Tree> kids = {};
};

struct Pattern {
    std::string instr;  // empty: emits nothing
    Tree tree;
    int cost;
};

const std::vector<Pattern> PATTERNS = {
    {"", {"reg"}, 0},
    {"li", {"const"}, 1},
    {"add", {"+", {{"_"}, {"_"}}}, 1},
    {"addi", {"+", {{"_"}, {"const"}}}, 1},
    {"mul", {"*", {{"_"}, {"_"}}}, 3},
    {"madd", {"+", {{"*", {{"_"}, {"_"}}}, {"_"}}}, 3},
    {"load", {"load", {{"_"}}}, 4},
    {"loadoff", {"load", {{"+", {{"_"}, {"const"}}}}}, 4},
};

bool match(const Tree& pat, const Tree& tree, std::vector<const Tree*>& holes) {
    if (pat.op == "_") {
        holes.push_back(&tree);
        return true;
    }
    if (pat.op != tree.op || pat.kids.size() != tree.kids.size()) return false;
    for (std::size_t i = 0; i < pat.kids.size(); i++)
        if (!match(pat.kids[i], tree.kids[i], holes)) return false;
    return true;
}

struct Selection {
    long long cost;
    std::vector<std::string> instrs;  // in emission order
};

Selection select(const Tree& tree, std::map<const Tree*, Selection>& memo) {
    if (auto it = memo.find(&tree); it != memo.end()) return it->second;
    Selection best{LLONG_MAX / 4, {}};  // "no tiling"; small enough that sums can't overflow
    for (const Pattern& p : PATTERNS) {
        std::vector<const Tree*> holes;
        if (!match(p.tree, tree, holes)) continue;
        Selection s{p.cost, {}};
        for (const Tree* h : holes) {
            Selection sub = select(*h, memo);
            s.cost += sub.cost;
            s.instrs.insert(s.instrs.end(), sub.instrs.begin(), sub.instrs.end());
        }
        if (!p.instr.empty()) s.instrs.push_back(p.instr);
        if (s.cost < best.cost) best = s;
    }
    return memo[&tree] = best;
}
```

For example, `load(+(*(r, r), const))` is cheapest as `mul` then `loadoff` (cost 7), not `madd`-based: the DP considers both.
The alternative, **maximal munch**, works top-down and always takes the biggest pattern that matches at the root. It's simple and usually fine, but not optimal.
BURS and iburg-style generators precompute the DP into tables when the compiler is *built*, so selection is a table lookup per node.

**Gotchas**:
- **Trees vs DAGs.** A value used twice makes the IR a DAG, and optimal DAG tiling is NP-complete. The usual compromise is to cut the DAG into trees at shared nodes (compute the shared value once, into a register) or to match greedily directly on the DAG.
- **Side effects.** Loads and stores need ordering edges in addition to data edges (SelectionDAG's "chain" operands), and patterns can't be allowed to reorder across them.
- The memo key: the Python version keys on the tree *structure* (nested tuples), so identical subtrees share one entry; the C++ version keys on node identity.

**In the wild**:
- [`SelectionDAGISel.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/SelectionDAG/SelectionDAGISel.cpp) (runs the generated matcher) and [`DAGISelEmitter.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/utils/TableGen/DAGISelEmitter.cpp) (TableGen builds the matcher from the target's `.td` patterns, trying more complex patterns first)
- [`GlobalISel/InstructionSelect.cpp`](https://github.com/llvm/llvm-project/blob/llvmorg-23.1.8/llvm/lib/CodeGen/GlobalISel/InstructionSelect.cpp)

# 12. Memory planning as interval coloring {#memory-planning}

**Tells**: "reuse buffers", "minimize peak memory", "assign offsets in an arena", "linear scan".

Every tensor (or buffer, or virtual register) is live over an interval of steps, and two of them can share memory iff their intervals don't overlap.
The graph where overlapping intervals are connected is an **interval graph**, and interval graphs are chordal, so coloring them is easy.

**All buffers the same size** (or registers, which is linear scan without spilling): sort by start, and give each buffer a slot freed by a buffer that's already dead, or a new slot.
This uses exactly as many slots as the maximum number of buffers live at once, which is optimal:

```python
# intervals = [(start, end)], end exclusive; all buffers the same size
def assign_slots(intervals: Sequence[tuple[int, int]]) -> tuple[list[int], int]:
    order = sorted(range(len(intervals)), key=lambda i: intervals[i])
    slot, n_slots = [-1] * len(intervals), 0
    free: list[int] = []
    busy: list[tuple[int, int]] = []  # (end, slot)
    for i in order:
        start, end = intervals[i]
        while busy and busy[0][0] <= start:  # release slots whose buffers are dead
            heapq.heappush(free, heapq.heappop(busy)[1])
        if free:
            slot[i] = heapq.heappop(free)
        else:
            slot[i], n_slots = n_slots, n_slots + 1
        heapq.heappush(busy, (end, slot[i]))
    return slot, n_slots
```

```cpp
// intervals = {[start, end)}, all buffers the same size. Returns (slot per buffer, slot count).
std::pair<std::vector<int>, int> assign_slots(const std::vector<std::pair<int, int>>& intervals) {
    int n = intervals.size(), n_slots = 0;
    std::vector<int> order(n), slot(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(),
              [&](int a, int b) { return intervals[a] < intervals[b]; });
    std::priority_queue<int, std::vector<int>, std::greater<>> free_slots;
    using Busy = std::pair<int, int>;  // (end, slot)
    std::priority_queue<Busy, std::vector<Busy>, std::greater<>> busy;
    for (int i : order) {
        auto [start, end] = intervals[i];
        while (!busy.empty() && busy.top().first <= start) {  // release dead buffers' slots
            free_slots.push(busy.top().second);
            busy.pop();
        }
        if (!free_slots.empty()) {
            slot[i] = free_slots.top();
            free_slots.pop();
        } else {
            slot[i] = n_slots++;
        }
        busy.push({end, slot[i]});
    }
    return {slot, n_slots};
}
```

**Different sizes**: now you're choosing byte offsets in one arena such that buffers that are live at the same time don't overlap in memory.
That's the "dynamic storage allocation" problem, and it's NP-hard.
A greedy heuristic that works well in practice: place the biggest buffers first, each at the lowest offset that doesn't collide with an already-placed buffer whose lifetime overlaps:

```python
# tensors = [(first_use, last_use, size)], inclusive. Returns (offsets, arena size).
def plan_memory(tensors: Sequence[tuple[int, int, int]]) -> tuple[list[int], int]:
    order = sorted(range(len(tensors)), key=lambda i: -tensors[i][2])  # biggest first
    offsets = [0] * len(tensors)
    placed: list[tuple[int, int, int, int]] = []  # (offset, size, first, last)
    for i in order:
        first, last, size = tensors[i]
        live = sorted((o, s) for o, s, f, l in placed if f <= last and first <= l)
        offset = 0
        for o, s in live:  # lowest gap that fits between overlapping buffers
            if o - offset >= size:
                break
            offset = max(offset, o + s)
        offsets[i] = offset
        placed.append((offset, size, first, last))
    arena = max((o + t[2] for o, t in zip(offsets, tensors)), default=0)
    return offsets, arena
```

```cpp
struct Tensor {
    int first_use, last_use, size;  // lifetime is inclusive
};

// Returns (offset per tensor, arena size).
std::pair<std::vector<int>, int> plan_memory(const std::vector<Tensor>& tensors) {
    int n = tensors.size(), arena = 0;
    std::vector<int> order(n), offsets(n), placed;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),  // biggest first
                     [&](int a, int b) { return tensors[a].size > tensors[b].size; });
    for (int i : order) {
        const Tensor& t = tensors[i];
        std::vector<std::pair<int, int>> live;  // (offset, size) of placed tensors live with t
        for (int j : placed)
            if (tensors[j].first_use <= t.last_use && t.first_use <= tensors[j].last_use)
                live.push_back({offsets[j], tensors[j].size});
        std::sort(live.begin(), live.end());
        int offset = 0;
        for (auto [o, s] : live) {  // lowest gap that fits between overlapping buffers
            if (o - offset >= t.size) break;
            offset = std::max(offset, o + s);
        }
        offsets[i] = offset;
        placed.push_back(i);
        arena = std::max(arena, offset + t.size);
    }
    return {offsets, arena};
}
```

The lower bound to compare against is the maximum, over all steps, of the total size of the buffers live at that step.

**Gotchas**:
- **Inclusive or exclusive ends?** Can a buffer freed at step `t` share memory with one allocated at step `t`? Only if the op at step `t` finishes reading its inputs before it writes its output. That off-by-one decides correctness; `plan_memory` uses inclusive lifetimes (conservative), `assign_slots` exclusive ends.
- **Alignment**: round sizes and offsets up.
- **Aliases** (views, in-place ops) have to be planned as one buffer whose lifetime covers all of them - union-find again ([section 7](#union-find)).
- The op order determines the lifetimes. Reordering ops to reduce peak memory is a separate, harder scheduling problem.

**In the wild**:
- XLA's [`heap_simulator.h`](https://github.com/openxla/xla/blob/main/xla/service/heap_simulator/heap_simulator.h) (`GlobalDecreasingSizeBestFitHeap` is exactly "biggest first, best fit")

# 13. Legal operator fusion {#fusion}

**Tells**: "fuse these ops", "will fusing these create a cycle?", "merge nodes of a DAG", "producer-consumer fusion".

An ML compiler's dataflow graph of ops is a DAG, and fusing a group of ops contracts the group into one node.
That's legal only if the graph stays acyclic, and it stays acyclic iff **no path leaves the group and comes back in**: otherwise the fused node would (indirectly) depend on itself.
For example with `A -> B` and `A -> C -> B`, fusing `{A, B}` is illegal even though `A -> B` is a direct edge, because of the path through `C`.

```python
# Merging `group` into one node keeps the graph acyclic iff no path leaves it and comes back.
def can_fuse(succ: Graph, group: set[int]) -> bool:
    stack = [w for u in group for w in succ[u] if w not in group]
    seen = set(stack)
    while stack:
        w = stack.pop()
        for x in succ[w]:
            if x in group:
                return False
            if x not in seen:
                seen.add(x)
                stack.append(x)
    return True
```

```cpp
// Merging `group` into one node keeps the graph acyclic iff no path leaves it and comes back.
bool can_fuse(const Graph& succ, const std::set<int>& group) {
    std::vector<int> stack;
    std::set<int> seen;
    for (int u : group)
        for (int w : succ[u])
            if (!group.count(w) && seen.insert(w).second) stack.push_back(w);
    while (!stack.empty()) {
        int w = stack.back();
        stack.pop_back();
        for (int x : succ[w]) {
            if (group.count(x)) return false;
            if (seen.insert(x).second) stack.push_back(x);
        }
    }
    return true;
}
```

**Gotchas**:
- **Checking direct edges isn't enough** - see the `A -> C -> B` example.
- **Repeated queries.** A fusion pass asks this question many times. Either precompute reachability (a bitset of reachable nodes per node, updated as you fuse) or prune the search with topological indices: a path back into the group can only go through nodes whose topological index is below the group's largest index.
- **Legal isn't the same as profitable.** If the producer has other consumers, fusing it means recomputing it (or not fusing); and the fused kernel has to fit the hardware's resource limits.

**In the wild**:
- XLA's [`hlo_reachability.h`](https://github.com/openxla/xla/blob/main/xla/hlo/analysis/hlo_reachability.h) (`HloReachabilityMap`: reachability bitsets) and [`instruction_fusion.cc`](https://github.com/openxla/xla/blob/main/xla/hlo/transforms/instruction_fusion.cc), which checks reachability before fusing
- TorchInductor's [`scheduler.py`](https://github.com/pytorch/pytorch/blob/main/torch/_inductor/scheduler.py) (`will_fusion_create_cycle`)

# 14. Min cut for rematerialization {#min-cut}

**Tells**: "what should we save for the backward pass and what should we recompute?", "activation checkpointing", "rematerialization", "max flow / min cut".

This is where max flow - which almost never comes up on LeetCode - shows up for real.
By the max-flow min-cut theorem, the maximum flow from `s` to `t` equals the minimum total capacity of edges whose removal disconnects `t` from `s`, and once you've found a max flow, the vertices still reachable from `s` in the residual graph form the source side of a minimum cut.
Edmonds-Karp finds the max flow by repeatedly augmenting along shortest (BFS) paths:

```python
# edges = [(u, v, capacity)]; Edmonds-Karp. Returns (cut value, source side).
def min_cut(edges: Iterable[tuple[T, T, float]], s: T, t: T) -> tuple[float, set[T]]:
    cap: defaultdict[tuple[T, T], float] = defaultdict(float)
    adj: defaultdict[T, set[T]] = defaultdict(set)
    for u, v, c in edges:
        cap[u, v] += c
        adj[u].add(v)
        adj[v].add(u)  # residual edge
    flow = 0.0
    while True:
        parent: dict[T, T | None] = {s: None}
        q = deque([s])
        while q and t not in parent:  # BFS for a shortest augmenting path
            u = q.popleft()
            for v in adj[u]:
                if v not in parent and cap[u, v] > 0:
                    parent[v] = u
                    q.append(v)
        if t not in parent:
            return flow, set(parent)  # source side = still reachable in the residual graph
        path, v = [], t
        while (p := parent[v]) is not None:
            path.append((p, v))
            v = p
        push = min(cap[e] for e in path)
        for u, v in path:
            cap[u, v] -= push
            cap[v, u] += push
        flow += push

def choose_saved(nodes: Sequence[T], edges: Iterable[tuple[T, T]], size: Mapping[T, float],
                 inputs: Iterable[T], needed_by_backward: Iterable[T]) -> list[T]:
    INF = float("inf")
    g: list[tuple[Hashable, Hashable, float]] = [
        ((v, "in"), (v, "out"), size[v]) for v in nodes]  # cutting = saving v
    g += [((u, "out"), (v, "in"), INF) for u, v in edges]
    g += [("source", (v, "in"), INF) for v in inputs]
    g += [((v, "out"), "sink", INF) for v in needed_by_backward]
    _, side = min_cut(g, "source", "sink")
    return [v for v in nodes if (v, "in") in side and (v, "out") not in side]
```

```cpp
// cap[u][v] = capacity. Edmonds-Karp. Returns (min cut value, source side of a min cut).
std::pair<long long, std::vector<bool>> min_cut(std::vector<std::vector<long long>> cap, int s,
                                                int t) {
    int n = cap.size();
    long long flow = 0;
    while (true) {
        std::vector<int> parent(n, -1);
        parent[s] = s;
        std::queue<int> q;
        q.push(s);
        while (!q.empty() && parent[t] == -1) {  // BFS for a shortest augmenting path
            int u = q.front();
            q.pop();
            for (int v = 0; v < n; v++) {
                if (parent[v] == -1 && cap[u][v] > 0) {
                    parent[v] = u;
                    q.push(v);
                }
            }
        }
        if (parent[t] == -1) {  // source side = still reachable in the residual graph
            std::vector<bool> side(n);
            for (int v = 0; v < n; v++) side[v] = parent[v] != -1;
            return {flow, side};
        }
        long long push = LLONG_MAX;
        for (int v = t; v != s; v = parent[v]) push = std::min(push, cap[parent[v]][v]);
        for (int v = t; v != s; v = parent[v]) {
            cap[parent[v]][v] -= push;
            cap[v][parent[v]] += push;
        }
        flow += push;
    }
}

std::vector<int> choose_saved(int n, const std::vector<std::pair<int, int>>& edges,
                              const std::vector<long long>& size, const std::vector<int>& inputs,
                              const std::vector<int>& needed_by_backward) {
    const long long INF = LLONG_MAX / 4;
    int source = 2 * n, sink = 2 * n + 1;  // node v is split into 2v ("in") and 2v + 1 ("out")
    std::vector<std::vector<long long>> cap(2 * n + 2, std::vector<long long>(2 * n + 2, 0));
    for (int v = 0; v < n; v++) cap[2 * v][2 * v + 1] = size[v];  // cutting = saving v
    for (auto [u, v] : edges) cap[2 * u + 1][2 * v] = INF;
    for (int v : inputs) cap[source][2 * v] = INF;
    for (int v : needed_by_backward) cap[2 * v + 1][sink] = INF;
    std::vector<bool> side = min_cut(cap, source, sink).second;
    std::vector<int> saved;
    for (int v = 0; v < n; v++)
        if (side[2 * v] && !side[2 * v + 1]) saved.push_back(v);
    return saved;
}
```

`choose_saved` is a simplified version of the formulation PyTorch's AOTAutograd partitioner uses.
Split every tensor `v` into `v_in -> v_out` with capacity `size(v)`: cutting that edge means *saving* `v` for the backward pass.
Data dependencies get infinite capacity (you can't cut them), the source feeds the forward inputs, and every tensor the backward pass needs feeds the sink.
A finite cut can only cut tensor edges, and it has to block every path from the inputs to what backward needs.
So it's a set of saved tensors from which backward can recompute everything it needs, and the *minimum* cut is the one that saves the fewest bytes.

**Gotchas**:
- **Vertex splitting** is the standard trick for turning a *vertex* cut ("which tensors?") into the *edge* cut that max flow computes.
- **Infinite capacities** mark edges that must never be cut. In C++, use a large finite value so the arithmetic can't overflow.
- Tensors that are free to keep (e.g. already-saved parameters) get capacity 0. The real partitioner adds heuristics on top, such as never recomputing expensive ops, but the core is this cut.
- Edmonds-Karp is $$O(VE^2)$$; Dinic's algorithm is the usual upgrade for big graphs.

**In the wild**:
- PyTorch's [`partitioners.py`](https://github.com/pytorch/pytorch/blob/main/torch/_functorch/partitioners.py) (`min_cut_rematerialization_partition`, which hands the graph to NetworkX's `minimum_cut`)

# Cheat sheet {#cheat-sheet}

| If the interviewer says...                                  | Reach for                                                  | Time |
|--------------------------------------------------------------|------------------------------------------------------------|------|
| visit order, back edges, acyclic?                           | [DFS orders / edge classification](#dfs-orders)            | $$O(V + E)$$ |
| dominates, idom, hoisting                                   | [Cooper-Harvey-Kennedy dominators](#dominators)            | $$O(V^2)$$ worst, fast in practice |
| convert to SSA, φ placement                                 | [Dominance frontiers + renaming](#ssa)                     | $$O(V + E + \text{DF size})$$ |
| find loops, reducible?                                      | [Natural loops](#loops)                                    | $$O(V + E)$$ per loop |
| bottom-up over the call graph, mutual recursion            | [Tarjan's SCCs](#sccs)                                     | $$O(V + E)$$ |
| liveness, reaching defs, will it terminate?                 | [Worklist dataflow](#dataflow)                             | $$O(\text{height} \cdot E)$$ transfers |
| points-to, unification, type inference                      | [Steensgaard / union-find](#union-find)                    | near-linear |
| prove two expressions equal, loops with φs                  | [Optimistic partition refinement](#gvn)                    | $$O(n^2)$$, or $$O(n \log n)$$ with Hopcroft |
| allocate registers, spill, coalesce                         | [Interference graph + Chaitin-Briggs](#regalloc)           | $$O(n^2)$$ as written |
| schedule instructions, critical path                        | [List scheduling](#scheduling)                             | $$O(n \log n + E)$$ |
| instruction selection, tiling                               | [Tree covering DP](#isel)                                  | $$O(\text{nodes} \times \text{patterns})$$ |
| reuse buffers, minimize peak memory                         | [Interval coloring / greedy by size](#memory-planning)     | $$O(n \log n)$$ / $$O(n^2)$$ |
| will fusing create a cycle?                                 | [Reachability check](#fusion)                              | $$O(V + E)$$ per query |
| save or recompute for backward                              | [Min cut](#min-cut)                                        | $$O(VE^2)$$ |
