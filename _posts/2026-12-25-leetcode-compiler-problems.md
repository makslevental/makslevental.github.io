---
layout: post
date: 2026-12-25 00:02:00
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: LeetCode problems that are secretly compiler algorithms
tags: [algorithms, leetcode, compilers]
measure: 920px
render_with_liquid: false
---

A surprising number of LeetCode problems are compiler passes with the serial numbers filed off.
None of them say "dataflow analysis" or "register allocation", but the algorithm you need is exactly the one a compiler runs, and knowing the connection tells you both how to solve the problem and why the solution is correct.
At the end there are a few classic compiler algorithms that LeetCode doesn't have at all, written up as LeetCode-style problems.

<!--more-->

# Types and equivalence {#types-and-equivalence}

## 990. Satisfiability of Equality Equations {#satisfiability-of-equality-equations}

[990](https://leetcode.com/problems/satisfiability-of-equality-equations/) gives you equations like `a==b` and `b!=c` over single-letter variables and asks whether they can all hold at once.
The standard solution is two passes: union the two sides of every `==`, then check that no `!=` has both sides in the same set.

That is a miniature **type checker**.
Hindley-Milner type inference walks the program and generates equality constraints between type variables: applying a function of type $$\alpha \to \beta$$ to an argument of type $$\gamma$$ produces the constraint $$\alpha = \gamma$$.
The solver (**unification**) processes the constraints with union-find, merging the classes of types that must be equal, and reports a type error when two classes with different concrete types (say `int` and `bool`) end up merged, which is exactly 990's `!=` check.
Generating all the constraints first and solving them afterwards, rather than interleaving the two, is the same two-pass structure.

The real thing is structural: unifying $$\alpha \to \beta$$ with `int` $$\to \gamma$$ recursively unifies the argument and result types, and it needs an "occurs check" so that $$\alpha = \alpha \to \beta$$ is rejected. 990 is the flat case where every type is just a variable.
The same union-find also powers **Steensgaard's points-to analysis**, which runs in almost linear time by unifying the targets of pointers that may be assigned to each other.

## 1061. Lexicographically Smallest Equivalent String {#lexicographically-smallest-equivalent-string}

[1061](https://leetcode.com/problems/lexicographically-smallest-equivalent-string/) gives you pairs of equivalent letters (equivalence is transitive) and asks you to rewrite a string, replacing every letter with the smallest letter in its class.
The trick is union-find where the root of each class is always its smallest member.

Compilers do this whenever they discover that several values are the same.
**Value numbering** groups expressions into congruence classes, and then every use of any member is rewritten to a single **class leader**.
Which member leads matters: it has to be available everywhere the class is used (typically the one defined first, i.e., the one that dominates the others), and it has to be chosen deterministically, so that compiling the same program twice gives the same output.
"Always make the smallest element the root" is that deterministic leader rule, with the alphabet as the total order.
The same choice comes up in **register coalescing**, where merged virtual registers need one representative name.

## 399. Evaluate Division {#evaluate-division}

[399](https://leetcode.com/problems/evaluate-division/) gives you facts like `a / b = 2.0` and asks for other ratios, such as `a / c`, or -1.0 if they can't be determined.
The clean solution is a weighted union-find in which every node stores its ratio to its root, and path compression multiplies the ratios along the way.

The compiler analogue is tracking **linear relations between variables**.
**Induction variable analysis** expresses derived induction variables in terms of a basic one (for example, `j = 4 * i + 8` in a loop over `i`), which is what lets **strength reduction** replace the multiplication with an addition, and lets the compiler prove two array indices equal or different.
More generally, abstract interpretation over the domain of affine equalities (Karr's analysis) maintains a system of facts like `x = 2 * y + 1`, and composing relations along a chain is exactly what the weighted path compression does.
399's -1.0 for "unrelated variables" is that analysis's "no known relation".

# IR transformations {#ir-transformations}

## 652. Find Duplicate Subtrees and 1948. Delete Duplicate Folders in System {#find-duplicate-subtrees}

[652](https://leetcode.com/problems/find-duplicate-subtrees/) asks for every subtree shape that appears more than once in a binary tree.
The linear-time solution assigns each subtree an integer id, bottom up: the id of a node is the id of the tuple `(val, id(left), id(right))`, looked up in (or added to) a hash table.
Two subtrees are identical exactly when they get the same id.

This is **hash-consing**, and in a compiler it's **local value numbering**: each instruction `op(a, b)` gets the number of the tuple `(op, vn(a), vn(b))`, and if that tuple has been seen before, the instruction computes a value that already exists, so it's replaced by the earlier one. That's **common subexpression elimination**, and the same bottom-up numbering is how an expression tree is turned into a DAG (the "DAG representation of a basic block" in the Dragon Book).
**Global value numbering** extends the idea across basic blocks.

[1948](https://leetcode.com/problems/delete-duplicate-folders-in-system/) adds a twist: two folders are duplicates if they have the same *set* of subfolders, regardless of order, so before hashing a folder you have to sort its children's names.
That's **canonicalizing commutative operations**: compilers sort the operands of `+`, `*`, `&` and so on into a fixed order before value numbering, so that `a + b` and `b + a` get the same number.

## 770. Basic Calculator IV {#basic-calculator-iv}

[770](https://leetcode.com/problems/basic-calculator-iv/) asks you to simplify an expression with variables, given values for some of them, and print the result as a polynomial in a fixed format (terms sorted by degree, then lexicographically, with like terms combined and zero terms dropped).

That fixed format is a **normal form**, and normal forms are how compilers decide that two expressions are equal: put both into normal form and compare.
LLVM's **Reassociate** pass reorders chains of additions and multiplications into a canonical operand order so constants end up together (and can be folded) and equal subexpressions line up (and can be CSE'd); **scalar evolution** represents loop-dependent integer expressions as canonical polynomials in the loop's iteration count.
Substituting the known variables is **constant propagation**, and combining the resulting numbers is **constant folding**.

## 133. Clone Graph and 138. Copy List with Random Pointer {#clone-graph}

[133](https://leetcode.com/problems/clone-graph/) asks for a deep copy of a graph, and [138](https://leetcode.com/problems/copy-list-with-random-pointer/) for a deep copy of a linked list where every node also has a pointer to an arbitrary node.
Both are solved with a map from old nodes to new nodes: create the copy of a node before following its edges (otherwise cycles loop forever), and translate every pointer through the map.

That map is exactly what a compiler keeps when it **clones IR**.
**Inlining** copies the callee's body into the caller, and **loop unrolling** copies the loop body once per unrolled iteration; each copied instruction's operands have to point at the *copies* of the original operands, not the originals.
LLVM calls the map a `ValueToValueMap` and MLIR calls it an `IRMapping`.
138's random pointer is the hard case, the one that forces two passes: an operand can refer to an instruction that hasn't been copied yet (a φ node referring to a value defined later in the loop, for instance).
So the cloner first copies every instruction, and then walks the copies and remaps their operands, which is the two-pass solution to 138.

## 1047. Remove All Adjacent Duplicates In String {#remove-all-adjacent-duplicates-in-string}

[1047](https://leetcode.com/problems/remove-all-adjacent-duplicates-in-string/) repeatedly deletes two equal adjacent characters until none are left.
Deleting a pair can bring two new equal characters together, so the naive "scan and delete until nothing changes" is quadratic; a stack does it in one pass.

That's a **peephole optimization** run to a fixpoint.
A peephole pass looks at short windows of adjacent instructions and deletes or rewrites patterns that cancel: a push followed by a pop of the same register, two negations in a row, a store to `x` immediately followed by a load from `x`.
As in 1047, deleting one pair can create a new one, so the pass has to run until nothing changes.
Good implementations don't rescan from the start; like the stack, they only revisit the neighbors of whatever just changed. That's what MLIR's greedy pattern rewrite driver does with its worklist.

## 191. Number of 1 Bits {#number-of-1-bits}

[191](https://leetcode.com/problems/number-of-1-bits/) asks for the number of set bits in an integer; the classic loop is `while (n) { n &= n - 1; count++; }`, which runs once per set bit.

Compilers recognize this loop.
LLVM's **LoopIdiomRecognize** pass matches it (and the shift-and-test variant), proves it computes the population count, and replaces the entire loop with the `llvm.ctpop` intrinsic, which becomes a single `popcnt` instruction on hardware that has one.
The same pass turns hand-written loops that fill or copy memory into calls to `memset` and `memcpy`.
It's **idiom recognition**: matching what a piece of code *computes*, not just the syntax of individual instructions.

## 968. Binary Tree Cameras {#binary-tree-cameras}

[968](https://leetcode.com/problems/binary-tree-cameras/) asks for the fewest cameras such that every node is watched, where a camera watches its node, its parent and its children.
The solution is a bottom-up DP where every node reports one of three states to its parent (has a camera, is covered, needs coverage).

The analogy here is looser, but it's the same shape as **tree-pattern instruction selection**.
The compiler's job is to cover an expression tree with *tiles*, each a pattern that one machine instruction can compute (e.g., `load(add(reg, const))` is a single load with a displacement), at minimum total cost.
The optimal algorithm (Aho-Johnson dynamic programming, as in BURS and generators like iburg) goes bottom up and, for every node, computes the cheapest way to produce its value in each possible *form*: in a register, as an addressing mode, as an immediate, and so on.
Those forms play the role of 968's three states, and the parent's best choice is computed from the children's tables in the same way.
The difference is that a camera covers neighbors in both directions, while a tile covers a connected chunk of the tree below its root.

# Analysis on graphs {#graph-analysis}

## 802. Find Eventual Safe States and 1059. All Paths from Source Lead to Destination {#find-eventual-safe-states}

[802](https://leetcode.com/problems/find-eventual-safe-states/) asks for the nodes from which *every* path ends at a terminal node, and [1059](https://leetcode.com/problems/all-paths-from-source-lead-to-destination/) 🔒 asks whether every path from a source ends at one specific destination (so a cycle, or any other dead end, makes the answer false).
The clean solution peels nodes off in reverse: keep a counter of each node's unresolved successors, and a node becomes safe when its counter reaches zero.

Both are **"must" analyses**: properties that have to hold on all paths, as opposed to "may" analyses that hold on some path.
In dataflow terms, the value at a node is the *intersection* (logical AND) of the values at its successors, and the solution is computed with a **worklist** that only revisits nodes whose inputs changed; the counter is just an efficient AND.
Compilers run exactly these checks: "not all code paths return a value" in C# and Rust, Java's **definite assignment** rule (a variable must be assigned on every path before it's read), and verifying that every path out of a function releases a lock or frees a resource.
1059's "a cycle means false" is a termination concern: a path that can loop forever never reaches the destination, which is the same reason a compiler can't prove that code after an infinite loop is reachable.

## 2115. Find All Possible Recipes from Given Supplies {#find-all-possible-recipes-from-given-supplies}

[2115](https://leetcode.com/problems/find-all-possible-recipes-from-given-supplies/) gives you recipes, each needing some ingredients (which can themselves be recipes), plus a set of supplies you start with, and asks which recipes you can make.
It's Kahn's algorithm: a recipe becomes makeable when its last missing ingredient becomes available.

That's **dependency resolution**, as done by `make`, Bazel and package managers: a target can be built once all its dependencies are built, and the build proceeds in that order.
Inside a compiler, the same structure decides **module compilation order** (a module can be compiled once every module it imports has been), and recipes stuck on a cycle are a **circular import**.
It also resembles sparse constant propagation, where an instruction becomes foldable once all its operands are known constants, and the worklist pushes the instructions that use each newly-known value.

## 3310. Remove Methods From Project {#remove-methods-from-project}

[3310](https://leetcode.com/problems/remove-methods-from-project/) gives you a call graph and a known-buggy method `k`; `k` and everything it (transitively) invokes are suspicious, and you should remove them all, unless some method outside the suspicious set invokes one of them, in which case you remove nothing.

This is **dead code elimination** on a call graph, and the catch in the problem is the catch in the real thing: you can't delete code just because you'd like to. Anything still referenced from live code has to stay.
Linkers do this with `--gc-sections` and JavaScript bundlers call it **tree shaking**: start from the roots (`main`, exported symbols), mark everything reachable, and delete the rest.
3310 runs the check in the other direction, asking whether a candidate set has any incoming edge from outside, but it's the same reachability question.

## 841. Keys and Rooms {#keys-and-rooms}

[841](https://leetcode.com/problems/keys-and-rooms/) gives you rooms containing keys to other rooms and asks whether, starting in room 0, you can open all of them.
It's plain reachability with DFS or BFS.

That's the **mark phase of a tracing garbage collector**: room 0 is the root set (globals, stack slots, registers), keys are pointers, and any room you can't reach is garbage.
Real collectors run the mark phase with an explicit mark stack, for the same reason you'd write 841 iteratively: recursing through a long linked list would overflow the call stack.
The compiler-side version is **unreachable code elimination**: blocks of the control-flow graph that can't be reached from the entry block are deleted during CFG simplification.

## 1462. Course Schedule IV and 2192. All Ancestors of a Node in a DAG {#course-schedule-iv}

[1462](https://leetcode.com/problems/course-schedule-iv/) asks, for many pairs `(u, v)`, whether `u` is a direct or indirect prerequisite of `v`, and [2192](https://leetcode.com/problems/all-ancestors-of-a-node-in-a-directed-acyclic-graph/) asks for the full set of ancestors of every node.
Both are **transitive closure**: either Floyd-Warshall on booleans or one traversal per node.

Compilers ask this question constantly.
An **instruction scheduler** may reorder two instructions only if neither transitively depends on the other in the dependence DAG.
**Interprocedural effect analysis** asks whether a function may, through any chain of calls, write to memory, throw, or allocate, so that calls to it can be moved, deleted, or marked `nounwind`.
And a **build system** asks which targets transitively depend on a changed file and so need rebuilding.

## 236. Lowest Common Ancestor of a Binary Tree {#lowest-common-ancestor-of-a-binary-tree}

[236](https://leetcode.com/problems/lowest-common-ancestor-of-a-binary-tree/) asks for the deepest node that has both `p` and `q` as descendants.

In a compiler the tree that matters is the **dominator tree** ([problem A](#immediate-dominators)), and the LCA of two blocks is their **nearest common dominator**: the latest point that every path to both of them passes through.
**Global code motion** (Click, 1995) uses it to place each instruction: the latest legal block for an instruction is the LCA, in the dominator tree, of the blocks of all its uses, since a value computed there is available to all of them; it then moves the instruction up the dominator tree, toward that earliest legal block, to get it out of as many loops as possible.
The `intersect` function in problem A's solution is also an LCA computation: walk two nodes up the tree until they meet.

## 1192. Critical Connections in a Network {#critical-connections-in-a-network}

[1192](https://leetcode.com/problems/critical-connections-in-a-network/) asks for the bridges of an undirected graph: the edges whose removal disconnects it.
The solution is Tarjan's DFS with discovery times and `low` values.

The same `disc`/`low` bookkeeping, run on a directed graph with a stack, is **Tarjan's strongly connected components** algorithm ([problem E](#recursive-function-groups)), which compilers use to find **recursion in the call graph** and to order functions bottom-up for interprocedural analysis; variants of it also identify loops in CFGs that aren't reducible.
Don't confuse bridges with the compiler term **critical edge**, which means something else: an edge from a block with several successors to a block with several predecessors, which has to be split before code can be inserted on it (for example when SSA's φ nodes are turned back into copies).

## 631. Design Excel Sum Formula {#design-excel-sum-formula}

[631](https://leetcode.com/problems/design-excel-sum-formula/) 🔒 asks you to implement spreadsheet cells that can hold numbers or sums over other cells, so that reading a cell always reflects the current values of everything it depends on.

That's **incremental computation** over a dependency graph, which is how modern compilers avoid redoing work.
`rustc`'s query system and frameworks like **salsa** model compilation as a graph of memoized queries ("type of this function", "MIR of that function"); when a source file changes, only the queries that transitively depend on it are invalidated and recomputed.
The two classic designs for 631, recomputing on read versus pushing updates to dependents on write, are the same "pull versus push" choice that incremental build systems make.

# Scheduling {#scheduling}

## 210. Course Schedule II {#course-schedule-ii}

[210](https://leetcode.com/problems/course-schedule-ii/) asks for any order of courses that respects all prerequisites, or an empty list if there's a cycle.

Any **topological order** of a **dependence DAG** is a legal order to execute it, so this is the skeleton of every scheduler.
Within a basic block, the instruction scheduler builds a DAG whose edges are data dependences (and memory orderings), and every schedule it considers is some topological order of that DAG.
The same sort orders **module compilation** and static initializers, and LLVM's legacy pass manager used it to run analyses before the passes that required them.
The cycle case is the familiar error: a **circular import** or a cyclic dependency between build targets.

## 1203. Sort Items by Groups Respecting Dependencies {#sort-items-by-groups-respecting-dependencies}

[1203](https://leetcode.com/problems/sort-items-by-groups-respecting-dependencies/) adds a constraint to topological sort: items belong to groups, and all items of a group must be contiguous in the output.
The solution is two topological sorts, one over the groups (using the edges between groups) and one over the items inside each group.

The two-level structure is how code gets laid out.
Each **basic block's** instructions have to be emitted contiguously (that's the group constraint), the blocks themselves have to be ordered (that's the group-level sort), and the instructions within each block are scheduled separately.
The same pattern appears in a **linker**, which orders object files or sections, and then the symbols within each.

## 2050. Parallel Courses III {#parallel-courses-iii}

[2050](https://leetcode.com/problems/parallel-courses-iii/) gives every course a duration and asks for the minimum time to finish all of them, taking as many courses at once as you like.
The answer is the weight of the heaviest path through the DAG.

In **instruction scheduling** the durations are **latencies**: a multiply might take 3 cycles before its result is available.
The heaviest path is the **critical path**, and its length is a lower bound on the length of any schedule, which is achieved when the machine can issue unlimited instructions per cycle.
Real **list schedulers** use the same number as their priority: each instruction's *height*, the length of the longest latency-weighted path from it to the end of the block, and they issue the tallest ready instruction first, because delaying it delays everything.

## 1494. Parallel Courses II {#parallel-courses-ii}

[1494](https://leetcode.com/problems/parallel-courses-ii/) adds a limit: at most `k` courses per semester. With `n <= 15`, the intended solution is a DP over bitmasks of completed courses.

That's an **issue-width** constraint: a machine that can start at most `k` instructions per cycle.
With unit latencies and `k` as part of the input, finding the shortest schedule is NP-hard, which is why compilers use heuristics (list scheduling by height), and also why the obvious greedy fails 1494: picking the courses with the most dependents first is not always optimal.
For `k = 2` there is an exact polynomial algorithm (Coffman-Graham, 1972), which is one of the few optimality results in this area.

## 621. Task Scheduler {#task-scheduler}

[621](https://leetcode.com/problems/task-scheduler/) asks for the minimum time to run a list of tasks when two copies of the same task must be at least `n` time units apart; idle slots are allowed.
The closed-form answer is `max(len(tasks), (max_count - 1) * (n + 1) + num_with_max_count)`.

The cooldown is a **structural hazard**.
Some functional units aren't fully pipelined (a divider can be busy for many cycles), so two instructions that need the same unit can't issue back to back. The scheduler fills the gap with independent instructions, or with stalls (621's idle slots) if there aren't any.
The closed form is the scheduler's **resource bound**: the busiest resource determines a lower bound on the schedule length no matter how the dependences work out. In **modulo scheduling** of loops this bound is called the ResMII (the resource-constrained minimum initiation interval).

## 1834. Single-Threaded CPU {#single-threaded-cpu}

[1834](https://leetcode.com/problems/single-threaded-cpu/) has tasks that become available at given times; whenever the CPU is free, it runs the available task with the shortest processing time (ties broken by index), and idles until the next arrival if nothing is available.
The solution sorts by arrival time and keeps a min-heap of available tasks.

That's the main loop of **list scheduling**.
The scheduler keeps a **ready list** of instructions whose operands are available at the current cycle (1834's "enqueue time" plays the role of the cycle at which an instruction's inputs are ready), picks the highest-priority one, and advances the clock, jumping ahead when nothing is ready.
The only difference is the priority: 1834 uses shortest processing time, while compilers usually use critical-path height ([2050](#parallel-courses-iii)).

# Register allocation {#register-allocation}

## 1042. Flower Planting With No Adjacent {#flower-planting-with-no-adjacent}

[1042](https://leetcode.com/problems/flower-planting-with-no-adjacent/) asks you to pick one of 4 flower types for each garden so that no two connected gardens match, where every garden is connected to at most 3 others.
Greedy works in any order: when you get to a garden, at most 3 types are taken by its neighbors, so one of the 4 is free.

That argument is the heart of **Chaitin-Briggs graph-coloring register allocation**.
The **interference graph** has a node per variable and an edge between two variables that are live at the same time; coloring it with `k` colors assigns `k` registers.
The **simplify** step repeatedly removes a node with fewer than `k` neighbors and pushes it on a stack; the **select** step pops nodes off and colors them, and each one is guaranteed a free color for exactly 1042's reason, since fewer than `k` of its neighbors can already be colored.
1042 is the case where every node has degree below `k` from the start. When the allocator gets stuck, with every remaining node having `k` or more neighbors, it picks a variable to **spill** to memory (or, in Briggs's optimistic version, pushes it anyway and hopes a color is free when it's popped).

## 886. Possible Bipartition {#possible-bipartition}

[886](https://leetcode.com/problems/possible-bipartition/) asks whether people can be split into two groups so that no two people who dislike each other are in the same group; that's a bipartiteness check.

In register-allocation terms, it asks whether an interference graph can be colored with **`k = 2` registers**, which is easy: BFS and alternate colors.
For `k >= 3`, coloring is NP-complete, and Chaitin and colleagues showed in the early 1980s that *any* graph can arise as the interference graph of some program, so register allocation by coloring is NP-complete in general; that's why allocators are heuristics.
One notable exception: programs in **SSA form** have **chordal** interference graphs, which can be colored optimally in polynomial time (Hack, Grund and Goos, 2006), and that's one of the reasons several modern allocators work on SSA directly.

## 2406. Divide Intervals Into Minimum Number of Groups and 253. Meeting Rooms II {#divide-intervals-into-minimum-number-of-groups}

[2406](https://leetcode.com/problems/divide-intervals-into-minimum-number-of-groups/) and [253](https://leetcode.com/problems/meeting-rooms-ii/) 🔒 ask for the minimum number of groups (rooms) such that no two intervals in the same group overlap.
The answer is the maximum number of intervals overlapping at any point, and the greedy that achieves it sorts by start time and reuses the room that frees up earliest (a min-heap of end times).

Replace "meeting" with "a variable's live range in straight-line code" and "room" with "register", and that's **linear-scan register allocation** (Poletto and Sarkar, 1999).
The maximum overlap is **MAXLIVE**, the number of registers needed, and the greedy is optimal because **interval graphs** are perfect: their chromatic number equals their largest clique.
Linear scan sorts live intervals by start, expires the ones that have ended (returning their registers to the free pool), and assigns a free register to each new interval; when none is free, it spills, usually the active interval that ends last.
With real control flow, live ranges have holes and the interval picture is an approximation, which is why linear scan trades some code quality for much faster compilation, and why it's popular in JITs.

## 2402. Meeting Rooms III {#meeting-rooms-iii}

[2402](https://leetcode.com/problems/meeting-rooms-iii/) assigns each meeting, in order of start time, to the lowest-numbered free room; if no room is free, the meeting waits for the room that frees up first (keeping its duration), and you report the most-used room.
The solution uses two heaps: free rooms by number, and busy rooms by end time.

Those two heaps are linear scan's two data structures: the **free register pool** and the **active list** sorted by end point.
"Take the lowest-numbered free register" is also a common tie-breaking rule in allocators, because it makes the output deterministic and keeps register usage compact.
The difference is the overflow policy: an allocator that runs out of registers spills a value to memory, whereas 2402 delays the meeting, which is closer to an instruction scheduler **stalling** until a resource frees up.

## 1094. Car Pooling {#car-pooling}

[1094](https://leetcode.com/problems/car-pooling/) asks whether a car of a given capacity can carry every trip, where each trip picks up some passengers at one point and drops them off at a later one.
Sweep the events in order (or use a difference array) and check that the running passenger count never exceeds capacity.

That running count is **register pressure**: the number of values live at each program point, and the question is whether it ever exceeds `k`, the number of registers.
Trips with several passengers are values that need more than one register, like a 64-bit value on a 32-bit target, or a wide vector split across registers.
Compilers compute this number to decide whether spilling is needed at all, and **register-pressure-aware schedulers** use it to avoid reordering instructions in ways that would push it over the limit.

## 435. Non-overlapping Intervals {#non-overlapping-intervals}

[435](https://leetcode.com/problems/non-overlapping-intervals/) asks for the minimum number of intervals to remove so that the rest don't overlap.
The greedy keeps intervals in order of end time, taking each one that doesn't overlap the last one kept.

With one register, the intervals you keep are the live ranges that stay in the register and the ones you remove are **spilled** to memory, so 435 is "spill as few live ranges as possible".
The greedy generalizes: with `k` registers, choosing the largest set of intervals that can be colored with `k` colors is also solvable exactly on interval graphs, with a similar greedy.
Real spill decisions are weighted, since spilling a value used inside a hot loop costs far more than spilling one used once, and that's where heuristics come back in.

## 56. Merge Intervals {#merge-intervals}

[56](https://leetcode.com/problems/merge-intervals/) asks you to merge overlapping intervals: sort by start and extend the current interval while the next one overlaps it.

A register allocator stores the **live range** of each value as a sorted list of disjoint segments of program points (LLVM's `LiveInterval`).
Building it means adding the segment for each use, def and block in which the value is live, and merging any that overlap or touch, which is 56 done incrementally.
(This isn't what register allocators call *coalescing*, which merges the live ranges of two values connected by a copy, so that the copy can be deleted; that is only allowed when the ranges *don't* overlap.)
The same merging shows up when a compiler assigns stack slots or combines adjacent memory accesses.

# Runtime {#runtime}

## 2502. Design Memory Allocator {#design-memory-allocator}

[2502](https://leetcode.com/problems/design-memory-allocator/) asks you to implement `allocate(size, mID)`, which takes the leftmost block of `size` free consecutive units, and `freeMemory(mID)`, which frees every unit allocated with that id.

That's a **first-fit allocator**, the simplest policy a `malloc` can use: scan free memory and take the first hole that's big enough.
Run a sequence of allocations and frees and you'll see the problem real allocators are designed around, **fragmentation**: plenty of free memory in total, but no single hole large enough. That's why production allocators use size classes and free lists instead of a linear scan.
Freeing everything with the same id at once is **region-based** (or arena) allocation, which compilers use internally (LLVM's `BumpPtrAllocator`, MLIR's context-owned storage) because freeing a whole arena at once is much cheaper than freeing objects one by one.

## 636. Exclusive Time of Functions {#exclusive-time-of-functions}

[636](https://leetcode.com/problems/exclusive-time-of-functions/) gives you a log of `start` and `end` events for function calls on a single thread, and asks for each function's **exclusive time**: the time spent in the function itself, not in the functions it called.
The solution keeps a call stack: when a call starts, pause the function on top of the stack; when it ends, resume the caller.

That log is what an **instrumenting profiler** produces.
Compilers can insert hooks at every function entry and exit (`-finstrument-functions`, or the `mcount` calls inserted by `-pg` for gprof), and the profiler reconstructs the call stack from the event stream to compute exactly 636's numbers: **self time** (exclusive) and **total time** (inclusive).
Those are the two numbers every profiler reports, and what a flame graph draws.
636's off-by-one (an `end` timestamp is inclusive, so it counts as one more unit) is the same detail a real profiler has to get right about whether a timestamp marks the start or the end of a tick.

# The ones LeetCode doesn't have {#missing}

As far as I know, LeetCode has nothing for dominators, natural loops, liveness, SSA construction, or SCCs in call graphs.
Here they are as LeetCode-style problems.
All of them use the same conventions: a **control-flow graph** (CFG) has nodes `0..n-1` (basic blocks), directed `edges[i] = [u, v]` meaning control can flow from `u` to `v`, and **node 0 is the entry**; every node is reachable from node 0.

## A. Immediate Dominators {#immediate-dominators}

Node `d` **dominates** node `v` if every path from the entry to `v` goes through `d` (every node dominates itself).
For every `v != 0`, the strict dominators of `v` form a chain, and the one closest to `v` is its **immediate dominator**, `idom[v]`.
Return the array `idom`, with `idom[0] = -1`.

**Example**:

```text
Input:  n = 6, edges = [[0,1],[1,2],[1,3],[2,4],[3,4],[4,1],[4,5]]
Output: [-1,0,1,1,1,4]
```

Node 4 is reached through either 2 or 3, so neither dominates it, but every path to 4 goes through 1, so `idom[4] = 1`.
The back edge `4 -> 1` doesn't change anything: every path to 1 still starts with `0 -> 1`.

**Constraints**: `1 <= n <= 10^4`, `0 <= edges.length <= 3 * 10^4`.

**What it's really**: the dominator tree, which nearly every optimizing compiler builds first. The simple algorithm is Cooper-Harvey-Kennedy ("A Simple, Fast Dominance Algorithm"): iterate `idom[v] = intersect(preds of v)` in reverse postorder until nothing changes. Lengauer-Tarjan is the near-linear one.

**Solution**: compute a reverse postorder (RPO) with an iterative DFS, start with `idom[0] = 0`, and repeatedly set each node's `idom` to the "intersection" of its already-processed predecessors.
`intersect(a, b)` walks the two nodes up the current dominator tree, always moving whichever is later in RPO, until they meet, which is their nearest common ancestor (the [LCA](#lowest-common-ancestor-of-a-binary-tree) again).
Processing in RPO means that, on a reducible CFG, one pass gets every `idom` right and a second pass confirms nothing changed.

```python
def immediate_dominators(n: int, edges: list[list[int]]) -> list[int]:
    succ: list[list[int]] = [[] for _ in range(n)]
    preds: list[list[int]] = [[] for _ in range(n)]
    for u, v in edges:
        succ[u].append(v)
        preds[v].append(u)
    order: list[int] = []  # postorder, via an iterative DFS from the entry
    seen = [False] * n
    seen[0] = True
    stack = [(0, iter(succ[0]))]
    while stack:
        u, it = stack[-1]
        w = next(it, None)
        if w is None:
            order.append(u)
            stack.pop()
        elif not seen[w]:
            seen[w] = True
            stack.append((w, iter(succ[w])))
    order.reverse()  # now reverse postorder
    rpo = [0] * n
    for i, u in enumerate(order):
        rpo[u] = i

    idom = [-1] * n  # -1 = not computed yet
    idom[0] = 0

    def intersect(a: int, b: int) -> int:
        while a != b:
            while rpo[a] > rpo[b]:
                a = idom[a]
            while rpo[b] > rpo[a]:
                b = idom[b]
        return a

    changed = True
    while changed:
        changed = False
        for v in order[1:]:
            new = -1
            for p in preds[v]:
                if idom[p] != -1:  # only predecessors processed so far
                    new = p if new == -1 else intersect(p, new)
            if new != idom[v]:
                idom[v] = new
                changed = True
    idom[0] = -1
    return idom
```

```cpp
#include <utility>
#include <vector>

std::vector<int> immediate_dominators(int n, const std::vector<std::vector<int>>& edges) {
    std::vector<std::vector<int>> succ(n), preds(n);
    for (auto& e : edges) {
        succ[e[0]].push_back(e[1]);
        preds[e[1]].push_back(e[0]);
    }
    std::vector<int> order;  // postorder, via an iterative DFS from the entry
    std::vector<bool> seen(n);
    std::vector<std::pair<int, std::size_t>> stack = {{0, 0}};
    seen[0] = true;
    while (!stack.empty()) {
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
    std::vector<int> rpo(n);
    for (int i = 0; i < n; i++) rpo[order[n - 1 - i]] = i;

    std::vector<int> idom(n, -1);  // -1 = not computed yet
    idom[0] = 0;
    auto intersect = [&](int a, int b) {
        while (a != b) {
            while (rpo[a] > rpo[b]) a = idom[a];
            while (rpo[b] > rpo[a]) b = idom[b];
        }
        return a;
    };
    for (bool changed = true; changed;) {
        changed = false;
        for (int i = n - 2; i >= 0; i--) {  // reverse postorder, skipping the entry
            int v = order[i], next = -1;
            for (int p : preds[v])
                if (idom[p] != -1) next = next == -1 ? p : intersect(p, next);
            if (next != idom[v]) {
                idom[v] = next;
                changed = true;
            }
        }
    }
    idom[0] = -1;
    return idom;
}
```

Every predecessor is a candidate, but only the ones that already have an `idom` participate in a given pass. In RPO, a node's DFS parent always comes before it, so `new` is never left at -1.

## B. Loop Nesting Depth {#loop-nesting-depth}

An edge `u -> h` is a **back edge** if `h` dominates `u` (see problem A).
The **natural loop** of a header `h` is `h` together with every node that can reach the source of one of `h`'s back edges without going through `h`.
Return, for every node, how many natural loops contain it.

**Example**:

```text
Input:  n = 6, edges = [[0,1],[1,2],[2,3],[3,2],[3,4],[4,1],[4,5]]
Output: [0,1,2,2,1,0]
```

There are two back edges: `3 -> 2` gives the inner loop `{2, 3}`, and `4 -> 1` gives the outer loop `{1, 2, 3, 4}`.

**Gotcha**: a cycle that can be entered at two different nodes (e.g., `[[0,1],[0,2],[1,2],[2,1],[2,3]]`) has no back edge at all, because neither 1 nor 2 dominates the other, so it contains no natural loop and every depth is 0. Graphs like that are called **irreducible**.

**Constraints**: `1 <= n <= 10^4`, `0 <= edges.length <= 3 * 10^4`.

**What it's really**: loop detection, which drives loop-invariant code motion, unrolling, and vectorization. Find the back edges with the dominator tree, then walk predecessors backwards from each back edge's source until you hit the header.

**Solution**: get the dominator tree from problem A, and number it with an Euler tour (`tin`/`tout`) so that "`h` dominates `u`" is an $$O(1)$$ check: `tin[h] <= tin[u] and tout[u] <= tout[h]`.
Then, for every back edge `u -> h`, flood backwards from `u` through predecessors, stopping at nodes already in `h`'s loop (which starts as `{h}`, so the flood can't escape through the header).
Back edges with the same header share one loop.

```python
def loop_nesting_depth(n: int, edges: list[list[int]]) -> list[int]:
    idom = immediate_dominators(n, edges)  # problem A
    children: list[list[int]] = [[] for _ in range(n)]
    preds: list[list[int]] = [[] for _ in range(n)]
    for v in range(1, n):
        children[idom[v]].append(v)
    for u, v in edges:
        preds[v].append(u)
    tin, tout, t = [0] * n, [0] * n, 0  # Euler tour of the dominator tree
    stack = [(0, False)]
    while stack:
        u, done = stack.pop()
        if done:
            tout[u] = t
        else:
            tin[u] = t
            stack.append((u, True))
            stack.extend((c, False) for c in children[u])
        t += 1

    loops: dict[int, set[int]] = {}  # header -> loop body
    for u, h in edges:
        if tin[h] <= tin[u] and tout[u] <= tout[h]:  # h dominates u: a back edge
            body = loops.setdefault(h, {h})
            stack2 = [u]
            while stack2:
                x = stack2.pop()
                if x not in body:
                    body.add(x)
                    stack2.extend(preds[x])
    depth = [0] * n
    for body in loops.values():
        for x in body:
            depth[x] += 1
    return depth
```

```cpp
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

std::vector<int> loop_nesting_depth(int n, const std::vector<std::vector<int>>& edges) {
    std::vector<int> idom = immediate_dominators(n, edges);  // problem A
    std::vector<std::vector<int>> children(n), preds(n);
    for (int v = 1; v < n; v++) children[idom[v]].push_back(v);
    for (auto& e : edges) preds[e[1]].push_back(e[0]);
    std::vector<int> tin(n), tout(n);  // Euler tour of the dominator tree
    std::vector<std::pair<int, bool>> stack = {{0, false}};
    for (int t = 0; !stack.empty(); t++) {
        auto [u, done] = stack.back();
        stack.pop_back();
        if (done) {
            tout[u] = t;
        } else {
            tin[u] = t;
            stack.push_back({u, true});
            for (int c : children[u]) stack.push_back({c, false});
        }
    }

    std::unordered_map<int, std::unordered_set<int>> loops;  // header -> loop body
    for (auto& e : edges) {
        int u = e[0], h = e[1];
        if (!(tin[h] <= tin[u] && tout[u] <= tout[h])) continue;  // not a back edge
        auto& body = loops[h];
        body.insert(h);
        std::vector<int> todo = {u};
        while (!todo.empty()) {
            int x = todo.back();
            todo.pop_back();
            if (body.insert(x).second)
                for (int p : preds[x]) todo.push_back(p);
        }
    }
    std::vector<int> depth(n);
    for (auto& [h, body] : loops)
        for (int x : body) depth[x]++;
    return depth;
}
```

The flood never leaves the loop: any node that can reach `u` without passing through `h` is itself dominated by `h` (otherwise there'd be a path from the entry to `u` that avoids `h`).

## C. Live Variables {#live-variables}

Each basic block `blocks[i]` is a list of statements, and each statement is `[def, use_1, use_2, ...]`: it reads the `use` variables, then writes `def` (an empty `def` means the statement writes nothing).
`succ[i]` lists the blocks that can run after block `i`.
A variable is **live** at the start of block `i` if some path starting there reads it before writing it.
Return, for every block, the sorted list of variables live at its start.

**Example**:

```text
Input:  blocks = [[["a"], ["b"]],                 // B0: a = ...; b = ...
                  [["c", "a", "b"], ["a", "c"]],  // B1: c = a + b; a = c
                  [["b", "b"]],                   // B2: b = b + 1
                  [["", "c"]]],                   // B3: return c
        succ   = [[1], [2], [1, 3], []]
Output: [[], ["a","b"], ["a","b","c"], ["c"]]
```

`c` is live at the start of B2 because B2 can fall through to B3, which reads it; `a` and `b` are live there because B2 can loop back to B1, which reads them.

**Constraints**: `1 <= blocks.length <= 10^4`, at most `10^5` statements in total, variable names are short lowercase strings.

**What it's really**: liveness analysis, the input to register allocation (two variables interfere if they're live at the same time). It's a backward dataflow problem: `live_in[b] = use[b] ∪ (live_out[b] − def[b])` with `live_out[b] = ⋃ live_in[s]` over successors `s`, iterated to a fixpoint with a worklist. Compare [802](#find-eventual-safe-states) above, which has the same shape.

**Solution**: first summarize each block by `use` (variables read before being written in the block) and `def` (variables written), scanning its statements in order, reads before the write.
Then run the dataflow equations with a worklist: whenever a block's `live_in` grows, its predecessors have to be recomputed.
Starting from the empty sets and only ever growing them, this converges to the smallest solution, which is the right one.

```python
from collections import deque

def live_variables(blocks: list[list[list[str]]], succ: list[list[int]]) -> list[list[str]]:
    m = len(blocks)
    use: list[set[str]] = []
    defs: list[set[str]] = []
    for block in blocks:
        u: set[str] = set()
        d: set[str] = set()
        for stmt in block:
            u.update(x for x in stmt[1:] if x not in d)  # reads happen before the write
            if stmt[0]:
                d.add(stmt[0])
        use.append(u)
        defs.append(d)
    preds: list[list[int]] = [[] for _ in range(m)]
    for b in range(m):
        for s in succ[b]:
            preds[s].append(b)

    live_in: list[set[str]] = [set() for _ in range(m)]
    work = deque(reversed(range(m)))  # backward problem: start from the end
    queued = [True] * m
    while work:
        b = work.popleft()
        queued[b] = False
        live_out: set[str] = set()
        for s in succ[b]:
            live_out |= live_in[s]
        new = use[b] | (live_out - defs[b])
        if new != live_in[b]:
            live_in[b] = new
            for p in preds[b]:
                if not queued[p]:
                    queued[p] = True
                    work.append(p)
    return [sorted(s) for s in live_in]
```

```cpp
#include <deque>
#include <set>
#include <string>
#include <vector>

std::vector<std::vector<std::string>> live_variables(
    const std::vector<std::vector<std::vector<std::string>>>& blocks,
    const std::vector<std::vector<int>>& succ
) {
    int m = blocks.size();
    std::vector<std::set<std::string>> use(m), defs(m), live_in(m);
    for (int b = 0; b < m; b++) {
        for (auto& stmt : blocks[b]) {
            for (std::size_t i = 1; i < stmt.size(); i++)  // reads happen before the write
                if (!defs[b].count(stmt[i])) use[b].insert(stmt[i]);
            if (!stmt[0].empty()) defs[b].insert(stmt[0]);
        }
    }
    std::vector<std::vector<int>> preds(m);
    for (int b = 0; b < m; b++)
        for (int s : succ[b]) preds[s].push_back(b);

    std::deque<int> work;
    std::vector<bool> queued(m, true);
    for (int b = m - 1; b >= 0; b--) work.push_back(b);  // backward problem: start from the end
    while (!work.empty()) {
        int b = work.front();
        work.pop_front();
        queued[b] = false;
        std::set<std::string> next = use[b];
        for (int s : succ[b])
            for (auto& x : live_in[s])
                if (!defs[b].count(x)) next.insert(x);
        if (next != live_in[b]) {
            live_in[b] = std::move(next);
            for (int p : preds[b])
                if (!queued[p]) {
                    queued[p] = true;
                    work.push_back(p);
                }
        }
    }
    std::vector<std::vector<std::string>> result;
    for (auto& s : live_in) result.push_back({s.begin(), s.end()});  // std::set is already sorted
    return result;
}
```

The order of the worklist only affects speed, not the answer. Seeding it in reverse block order is a cheap approximation of the ideal order for a backward problem (postorder of the CFG).

## D. Place the Phi Functions {#phi-placement}

A program is in **SSA form** when every variable is assigned exactly once; where control flow merges two different assignments of `x`, you insert `x = φ(x, x)` at the start of the merge block.
You're given a CFG and, for each variable `j`, the list `defs[j]` of blocks that assign it.
Return, for each variable, the sorted list of blocks that need a φ for it (minimal SSA: place a φ wherever two different definitions can meet, even if the variable is dead there).

**Example**:

```text
Input:  n = 6, edges = [[0,1],[1,2],[1,3],[2,4],[3,4],[4,1],[4,5]],
        defs = [[0,2], [5], [2,3]]
Output: [[1,4], [], [1,4]]
```

This is the CFG from problem A.
The first variable is assigned in 0 and 2. The two assignments meet at 4 (via 2, and via 3 which doesn't assign it), and the merged value then goes around the loop and meets the original assignment from 0 at 1.
The second variable is only assigned in the exit block 5, so nothing ever merges.

**Constraints**: `1 <= n <= 10^4`, `0 <= edges.length <= 3 * 10^4`, at most `10^3` variables.

**What it's really**: SSA construction (Cytron et al., 1991). The blocks that need a φ for `x` are the **iterated dominance frontier** of the blocks that assign `x`. The dominance frontier of `b` is the set of blocks where `b`'s dominance ends: `b` dominates a predecessor but doesn't strictly dominate the block itself. If you also want **pruned SSA** (no φ for dead variables), combine this with problem C.

**Solution**: compute the dominance frontiers with the "runner" trick from the same Cooper-Harvey-Kennedy paper: for every edge `p -> v`, walk from `p` up the dominator tree until you reach `idom[v]`; every node you pass dominates a predecessor of `v` but doesn't strictly dominate `v`, so `v` is in its frontier.
Then, for each variable, run a worklist over its definition blocks: every block in the frontier of a block that defines (or now has a φ for) the variable gets a φ, and the φ is itself a new definition.

```python
def place_phis(n: int, edges: list[list[int]], defs: list[list[int]]) -> list[list[int]]:
    idom = immediate_dominators(n, edges)  # problem A
    frontier: list[set[int]] = [set() for _ in range(n)]
    for p, v in edges:
        runner = p
        while runner != idom[v]:  # stops after the entry, whose idom is -1
            frontier[runner].add(v)
            runner = idom[runner]
    result: list[list[int]] = []
    for sites in defs:
        phis: set[int] = set()
        work = list(set(sites))
        while work:
            b = work.pop()
            for y in frontier[b]:
                if y not in phis:
                    phis.add(y)
                    work.append(y)  # a phi is a new definition
        result.append(sorted(phis))
    return result
```

```cpp
#include <algorithm>
#include <set>
#include <vector>

std::vector<std::vector<int>> place_phis(
    int n,
    const std::vector<std::vector<int>>& edges,
    const std::vector<std::vector<int>>& defs
) {
    std::vector<int> idom = immediate_dominators(n, edges);  // problem A
    std::vector<std::set<int>> frontier(n);
    for (auto& e : edges)
        for (int runner = e[0]; runner != idom[e[1]]; runner = idom[runner])  // stops after the entry
            frontier[runner].insert(e[1]);
    std::vector<std::vector<int>> result;
    for (auto& sites : defs) {
        std::set<int> phis;
        std::vector<int> work(sites.begin(), sites.end());
        while (!work.empty()) {
            int b = work.back();
            work.pop_back();
            for (int y : frontier[b])
                if (phis.insert(y).second) work.push_back(y);  // a phi is a new definition
        }
        result.push_back({phis.begin(), phis.end()});
    }
    return result;
}
```

The runner loop also handles edges back into the entry: the entry's `idom` is -1, so the walk goes all the way up and puts the entry in the frontier, which is right, since a variable assigned in a loop through the entry needs a φ there.

## E. Recursive Function Groups {#recursive-function-groups}

Functions are numbered `0..n-1`, and `calls[i] = [a, b]` means function `a` calls function `b`.
A group of functions is **recursive** if each of them can (directly or indirectly) call each of the others, and the group is as large as possible; a single function counts only if it calls itself.
Return all recursive groups, each sorted, in sorted order.

**Example**:

```text
Input:  n = 6, calls = [[0,1],[1,2],[2,1],[2,3],[3,3],[4,5],[5,0]]
Output: [[1,2],[3]]
```

1 and 2 call each other, and 3 calls itself. 0, 4 and 5 are on a call chain but not on any cycle.

**Constraints**: `1 <= n <= 10^5`, `0 <= calls.length <= 2 * 10^5`.

**What it's really**: the strongly connected components of the call graph (Tarjan or Kosaraju), keeping the components that contain a cycle. Compilers use this to decide what can be inlined (never a whole recursive group), and to process functions bottom-up for interprocedural analysis: in reverse topological order of the SCCs, every callee is analyzed before its callers.

**Solution**: Tarjan's algorithm, written iteratively so that a $$10^5$$-deep call chain doesn't overflow the stack.
Each function gets a discovery index and a `low` value, the smallest index reachable from its DFS subtree through edges into the current stack; a function whose `low` equals its own index is the root of an SCC, and the SCC is everything above it on the stack.

```python
def recursive_function_groups(n: int, calls: list[list[int]]) -> list[list[int]]:
    g: list[list[int]] = [[] for _ in range(n)]
    calls_itself = [False] * n
    for a, b in calls:
        g[a].append(b)
        if a == b:
            calls_itself[a] = True
    index, low, on_stack = [-1] * n, [0] * n, [False] * n
    scc_stack: list[int] = []
    groups: list[list[int]] = []
    t = 0
    for s in range(n):
        if index[s] != -1:
            continue
        index[s] = low[s] = t
        t += 1
        scc_stack.append(s)
        on_stack[s] = True
        work = [(s, 0)]  # (function, index of its next call to explore)
        while work:
            u, i = work[-1]
            if i < len(g[u]):
                work[-1] = (u, i + 1)
                v = g[u][i]
                if index[v] == -1:
                    index[v] = low[v] = t
                    t += 1
                    scc_stack.append(v)
                    on_stack[v] = True
                    work.append((v, 0))
                elif on_stack[v]:
                    low[u] = min(low[u], index[v])
                continue
            work.pop()
            if work:
                parent = work[-1][0]
                low[parent] = min(low[parent], low[u])
            if low[u] == index[u]:  # u is the root of an SCC
                comp: list[int] = []
                while True:
                    x = scc_stack.pop()
                    on_stack[x] = False
                    comp.append(x)
                    if x == u:
                        break
                if len(comp) > 1 or calls_itself[u]:
                    groups.append(sorted(comp))
    return sorted(groups)
```

```cpp
#include <algorithm>
#include <utility>
#include <vector>

std::vector<std::vector<int>> recursive_function_groups(
    int n,
    const std::vector<std::vector<int>>& calls
) {
    std::vector<std::vector<int>> g(n);
    std::vector<bool> calls_itself(n), on_stack(n);
    for (auto& c : calls) {
        g[c[0]].push_back(c[1]);
        if (c[0] == c[1]) calls_itself[c[0]] = true;
    }
    std::vector<int> index(n, -1), low(n), scc_stack;
    std::vector<std::vector<int>> groups;
    int t = 0;
    for (int s = 0; s < n; s++) {
        if (index[s] != -1) continue;
        index[s] = low[s] = t++;
        scc_stack.push_back(s);
        on_stack[s] = true;
        std::vector<std::pair<int, std::size_t>> work = {{s, 0}};  // (function, next call to explore)
        while (!work.empty()) {
            auto& [u, i] = work.back();
            if (i < g[u].size()) {
                int v = g[u][i++];
                if (index[v] == -1) {
                    index[v] = low[v] = t++;
                    scc_stack.push_back(v);
                    on_stack[v] = true;
                    work.push_back({v, 0});  // invalidates u and i, but we're done with them
                } else if (on_stack[v]) {
                    low[u] = std::min(low[u], index[v]);
                }
                continue;
            }
            int done = u;
            work.pop_back();
            if (!work.empty()) {
                int parent = work.back().first;
                low[parent] = std::min(low[parent], low[done]);
            }
            if (low[done] == index[done]) {  // done is the root of an SCC
                std::vector<int> comp;
                int x;
                do {
                    x = scc_stack.back();
                    scc_stack.pop_back();
                    on_stack[x] = false;
                    comp.push_back(x);
                } while (x != done);
                if (comp.size() > 1 || calls_itself[done]) {
                    std::sort(comp.begin(), comp.end());
                    groups.push_back(comp);
                }
            }
        }
    }
    std::sort(groups.begin(), groups.end());
    return groups;
}
```

Tarjan emits the SCCs in reverse topological order (callees before callers), which is exactly the bottom-up order interprocedural analyses want, so a compiler would use the order as is instead of sorting.
