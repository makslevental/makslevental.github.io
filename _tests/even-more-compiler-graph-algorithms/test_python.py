import random, itertools, sys
from collections import defaultdict
sys.setrecursionlimit(100000)
from tpl4 import *  # built from the post by extract_blocks.py
from tpl import dominators, natural_loops
random.seed(4)

def rand_cfg(n, extra):
    succ = [[] for _ in range(n)]
    for v in range(1, n): succ[random.randrange(v)].append(v)
    for _ in range(extra if n > 1 else 0):
        u, v = random.randrange(n), random.randrange(1, n)
        if v not in succ[u]: succ[u].append(v)
    return succ
def reach(succ, s, banned=None):
    if s == banned: return set()
    seen, st = {s}, [s]
    while st:
        u = st.pop()
        for v in succ[u]:
            if v != banned and v not in seen: seen.add(v); st.append(v)
    return seen
def depths(idom, entry=0):
    d = {}
    def f(b):
        if b not in d: d[b] = 0 if b == entry else f(idom[b]) + 1
        return d[b]
    for b in idom: f(b)
    return d
def loop_depths(succ, idom):
    ld = defaultdict(int)
    for h, body in natural_loops(succ, idom).items():
        for b in body: ld[b] += 1
    return ld

# 1 GCM
for _ in range(1500):
    n = random.randint(1, 8); succ = rand_cfg(n, random.randint(0, 10))
    idom = dominators(succ); dd = depths(idom); ld = loop_depths(succ, idom)
    chk = dominance_checker(idom)
    preds = defaultdict(list)
    for u in idom:
        for v in succ[u]: preds[v].append(u)
    inputs, pinned, phi_preds, orig = {}, {}, {}, {}
    for i in range(random.randint(1, 12)):
        b = random.choice(list(idom))
        cands = [x for x in range(i) if chk(orig[x], b) and x not in phi_preds]
        if random.random() < .15 and len(preds[b]) >= 2:  # a phi: inputs must dominate the preds
            ins, pp = [], []
            for p in preds[b]:
                ok = [x for x in range(i) if chk(orig[x], p) and x not in phi_preds]
                if not ok: break
                ins.append(random.choice(ok)); pp.append(p)
            else:
                inputs[i], pinned[i], phi_preds[i], orig[i] = ins, b, pp, b; continue
        inputs[i] = random.sample(cands, min(len(cands), random.randint(0, 2)))
        orig[i] = b
        if random.random() < .2: pinned[i] = b
    live, work = set(pinned), list(pinned)  # remove dead code first
    while work:
        for x in inputs[work.pop()]:
            if x not in live: live.add(x); work.append(x)
    inputs = {i: xs for i, xs in inputs.items() if i in live}
    blk = global_code_motion(idom, dd, ld, inputs, pinned, phi_preds)
    for i in inputs:
        if i in pinned: assert blk[i] == pinned[i]; continue
        for x in inputs[i]: assert chk(blk[x], blk[i])  # inputs available
        for u in inputs:
            for k, x in enumerate(inputs[u]):
                if x == i:
                    ub = phi_preds[u][k] if u in phi_preds else blk[u]
                    assert chk(blk[i], ub)  # dominates every use
        assert ld[blk[i]] <= ld[orig[i]]  # never moved into a deeper loop
succ = [[1], [2], [1, 3], []]
idom = dominators(succ); dd = depths(idom); ld = loop_depths(succ, idom)
blk = global_code_motion(idom, dd, ld, {0: [], 1: [0], 2: [1]}, {0: 0, 2: 2}, {})
assert blk[1] == 0  # loop-invariant: placed before the loop

# 2 LCM
def split_joins(succ):  # an empty node on every edge into a join point
    succ = [list(s) for s in succ]; n = len(succ)
    preds = defaultdict(list)
    for u in range(n):
        for v in succ[u]: preds[v].append(u)
    for u in range(n):
        for k, v in enumerate(list(succ[u])):
            if len(preds[v]) > 1:
                w = len(succ); succ.append([v]); succ[u][k] = w
    return succ
for _ in range(3000):
    n = random.randint(1, 8); succ = split_joins(rand_cfg(n, random.randint(0, 10)))
    N = len(succ)
    use = [random.random() < .3 for _ in range(N)]; kill = [random.random() < .2 for _ in range(N)]
    for b in range(n, N): use[b] = kill[b] = False  # the inserted nodes are empty
    ins, rep_ = lazy_code_motion(succ, use, kill)
    ins, rep_ = set(ins), set(rep_)
    valid_out = [True] * N; ch = True
    while ch:  # t is valid wherever a replaced evaluation reads it
        ch = False
        for b in range(N):
            preds = [p for p in range(N) if b in succ[p]]
            vin = b != 0 and bool(preds) and all(valid_out[p] for p in preds)
            vo = (b in ins or vin) and not kill[b]
            if vo != valid_out[b]: valid_out[b] = vo; ch = True
    for b in rep_:
        preds = [p for p in range(N) if b in succ[p]]
        assert b in ins or (b != 0 and bool(preds) and all(valid_out[p] for p in preds))
    for _ in range(10):  # never more evaluations on a complete entry-to-exit path
        b, before, after, done = 0, 0, 0, False
        for _ in range(200):
            before += use[b]; after += (b in ins) + (use[b] and b not in rep_)
            if not succ[b]: done = True; break
            b = random.choice(succ[b])
        assert not done or after <= before
ins, rep_ = lazy_code_motion([[1, 2], [4], [5], [], [3], [3]], [False, True, False, True, False, False], [False] * 6)
assert (ins, rep_) == ([1, 5], [1, 3])

# 3 MemorySSA + clobber walk vs brute-force reaching stores
for _ in range(2000):
    n = random.randint(1, 7); succ = rand_cfg(n, random.randint(0, 9))
    idom = dominators(succ)
    code = [[(random.choice(["store", "load"]), random.choice([0, 1, 2])) for _ in range(random.randint(0, 3))] for _ in range(n)]
    may_alias = lambda a, b: a == b or a == 2 or b == 2  # location 2 = unknown, aliases all
    info, loads = memory_ssa(code, succ, idom)
    for (b, k), (state, loc) in loads.items():
        res = find_clobber(state, loc, info, may_alias)
        reaching = set()
        def walk_back(blk, idx, seen):
            for j in range(idx - 1, -1, -1):
                op, l2 = code[blk][j]
                if op == "store" and may_alias(l2, loc): reaching.add((blk, j)); return
            if blk == 0: reaching.add("entry")
            for p in [p for p in idom if blk in succ[p]]:
                if p not in seen: seen.add(p); walk_back(p, len(code[p]), seen)
        walk_back(b, k, set())
        if res is None:
            continue
        kind = info[res]
        if kind.kind == "entry":  # no aliasing store can reach the load
            assert reaching == {"entry"}
        elif kind.kind == "store":  # exactly one aliasing store reaches it, and it's this one
            assert len(reaching) == 1 and "entry" not in reaching
            (rb, rk), = reaching
            assert code[rb][rk] == ("store", kind.loc) and may_alias(kind.loc, loc)
info, loads = memory_ssa([[("store", 0), ("store", 1), ("load", 0)]], [[]], {0: 0})
st, loc = loads[0, 2]; c = find_clobber(st, 0, info, lambda a, b: a == b)
assert info[c] == MemState("store", 0, ["undef"])  # skips the store to location 1

# 4 shrink wrapping
for _ in range(2000):
    n = random.randint(2, 9); succ = rand_cfg(n, random.randint(0, 10)); succ[n - 1] = []
    for u in range(n - 1):
        if n - 1 not in reach(succ, u): succ[u].append(n - 1)
    rev = [[] for _ in range(n)]
    for u in range(n):
        for v in succ[u]: rev[v].append(u)
    idom = dominators(succ); ipdom = dominators(rev, entry=n - 1); ld = loop_depths(succ, idom)
    need = random.sample(range(n), random.randint(1, min(3, n)))
    save, restore = shrink_wrap(idom, ipdom, ld, need, 0, n - 1)
    dom, pdom = dominance_checker(idom, 0), dominance_checker(ipdom, n - 1)
    assert all(dom(save, b) for b in need) and all(pdom(restore, b) for b in need)
    assert dom(save, restore) and pdom(restore, save) and ld[save] == 0 and ld[restore] == 0
s, r = shrink_wrap(dominators([[1, 2], [3], [3], []]), dominators([[], [0], [0], [1, 2]], 3), defaultdict(int), [1], 0, 3)
assert (s, r) == (1, 1)  # only the left branch needs the registers

# 5 repeats / outliner
for _ in range(1500):
    seq = [random.choice("ab") for _ in range(random.randint(1, 12))]
    seen_iv = list(repeats(seq))
    for L, starts in seen_iv:
        sub = seq[starts[0]:starts[0] + L]
        occ = [i for i in range(len(seq) - L + 1) if seq[i:i + L] == sub]
        assert L >= 1 and occ == starts and len(starts) >= 2
    for L in range(1, len(seq)):
        for i in range(len(seq) - L + 1):
            sub = seq[i:i + L]; occ = [j for j in range(len(seq) - L + 1) if seq[j:j + L] == sub]
            if len(occ) >= 2:
                assert any(L2 >= L and seq[s[0]:s[0] + L] == sub and s == occ for L2, s in seen_iv)
    for benefit, L, chosen in outline_candidates(seq):
        assert all(b - a >= L for a, b in zip(chosen, chosen[1:]))
        assert benefit == len(chosen) * L - (len(chosen) + L + 1) > 0
c = outline_candidates(list("xabcdyabcdzabcd"))
assert c[0][1:] == (4, [1, 6, 11])

# 6 spill placement vs brute force
for _ in range(1000):
    n = random.randint(1, 6); blocks = list(range(n))
    edges = [(a, b) for a, b in itertools.combinations(blocks, 2) if random.random() < .4]
    rc = {b: random.randint(0, 9) for b in blocks}; sc = {b: random.randint(0, 9) for b in blocks}
    sw = {e: random.randint(0, 9) for e in edges}
    cost, in_reg = spill_placement(blocks, edges, rc, sc, sw)
    def total(R): return sum(rc[b] if b in R else sc[b] for b in blocks) + sum(sw[e] for e in edges if (e[0] in R) != (e[1] in R))
    best = min(total(set(S)) for r in range(n + 1) for S in itertools.combinations(blocks, r))
    assert cost == best == total(in_reg)

# 7 block frequencies vs iterating the flow equations
for _ in range(1500):
    n = random.randint(1, 8); succ = rand_cfg(n, random.randint(0, 10))
    succ[n - 1] = []
    for u in range(n - 1):
        if n - 1 not in reach(succ, u): succ[u].append(n - 1)
    prob = {}
    for u in range(n):
        w = [random.random() + .05 for _ in succ[u]]; s = sum(w)
        for v, x in zip(succ[u], w): prob[u, v] = x / s
    f = block_frequencies(succ, prob)
    g = [0.0] * n
    for _ in range(20000):
        g2 = [float(b == 0) for b in range(n)]
        for u in range(n):
            for v in succ[u]: g2[v] += g[u] * prob[u, v]
        if max(abs(a - b) for a, b in zip(g, g2)) < 1e-13: g = g2; break
        g = g2
    assert all(abs(a - b) < 1e-6 * max(1, abs(b)) for a, b in zip(f, g))
f = block_frequencies([[1], [1, 2], []], {(0, 1): 1, (1, 1): .75, (1, 2): .25})
assert abs(f[1] - 4) < 1e-9 and abs(f[2] - 1) < 1e-9  # a loop with a 3/4 back edge runs 4 times

# 8 Liu vs brute force over child orders
def brute(children, out, v):
    best = float("inf")
    subs = [brute(children, out, c) for c in children[v]]
    for perm in itertools.permutations(range(len(children[v]))):
        held = peak = 0
        for i in perm:
            peak = max(peak, held + subs[i]); held += out[children[v][i]]
        best = min(best, max(peak, held + out[v]))
    return best
for _ in range(1500):
    n = random.randint(1, 8)
    children = defaultdict(list)
    for v in range(1, n): children[random.randrange(v)].append(v)
    out = [random.randint(1, 9) for _ in range(n)]
    peak, order = min_peak(children, out)
    assert peak == brute(children, out, 0) and sorted(order) == list(range(n)) and order[-1] == 0
    pos = {v: i for i, v in enumerate(order)}
    for v in range(n):
        for c in children[v]: assert pos[c] < pos[v]

# 9 sharding propagation
s = propagate_shardings([Op("elementwise", ["x", "y"], "z"), Op("transpose", ["z"], "zt", perm=[1, 0]),
                         Op("matmul", ["zt", "w"], "o"), Op("reduce", ["o"], "r", axis=0)], {"x": 0})
assert s == {"x": 0, "y": 0, "z": 0, "zt": 1}  # zt is split along the contraction dim: o unknown
s = propagate_shardings([Op("matmul", ["a", "b"], "c"), Op("reduce", ["c"], "d", axis=1)], {"a": 0})
assert s["c"] == 0 and s["d"] == 0
s = propagate_shardings([Op("elementwise", ["a"], "b"), Op("elementwise", ["b"], "c")], {"c": 1, "a": 0})
assert s["a"] == 0 and s["c"] == 1 and s["b"] in (0, 1)  # conflict: b takes one, a reshard goes in
s = propagate_shardings([Op("reduce", ["x"], "y", axis=1)], {"x": 2})
assert s["y"] == 1
s = propagate_shardings([Op("reduce", ["x"], "y", axis=1)], {"x": 1})
assert s["y"] == "R"  # reducing over the split dimension leaves the result replicated
s = propagate_shardings([Op("transpose", ["x"], "y", perm=[1, 0])], {"y": "R"})
assert s["x"] == "R"

# 10 pipeline partitioning vs brute force
for _ in range(2000):
    n = random.randint(1, 8); k = random.randint(1, 4)
    costs = [random.randint(1, 9) for _ in range(n)]; comm = [random.randint(0, 3) for _ in range(n)]
    val, stages = partition_stages(costs, k, comm)
    best = float("inf")
    for j in range(1, min(k, n) + 1):
        for cuts in itertools.combinations(range(1, n), j - 1):
            b = [0, *cuts, n]
            best = min(best, max(sum(costs[b[i]:b[i + 1]]) + (comm[b[i + 1] - 1] if b[i + 1] < n else 0) for i in range(j)))
    assert val == best and stages[0][0] == 0 and stages[-1][1] == n and len(stages) <= k
    assert all(a[1] == b[0] for a, b in zip(stages, stages[1:]))
    assert max(sum(costs[a:b]) + (comm[b - 1] if b < n else 0) for a, b in stages) == val

# 11 GC
for _ in range(2000):
    n = random.randint(1, 10)
    heap = {o: [random.choice([None] + list(range(n))) for _ in range(random.randint(0, 3))] for o in range(n)}
    roots = random.sample(range(n), random.randint(0, min(3, n)))
    refs = {o: [f for f in heap[o] if f is not None] for o in heap}
    live = set()
    for r in roots: live |= reach([refs[o] for o in range(n)], r)
    assert mark(roots, refs) == live
    nr, to = cheney(roots, heap)
    assert len(to) == len(live)
    m = {}
    for r, r2 in zip(roots, nr): m[r] = r2
    st = list(m.items())
    while st:  # to-space is isomorphic to the live heap
        o, o2 = st.pop()
        assert len(heap[o]) == len(to[o2])
        for f, f2 in zip(heap[o], to[o2]):
            assert (f is None) == (f2 is None)
            if f is not None:
                if f in m: assert m[f] == f2
                else: m[f] = f2; st.append((f, f2))
    assert len(set(m.values())) == len(m)
    dist, q = {}, []
    for r in roots:
        if r not in dist: dist[r] = 0; q.append(r)
    for o in q:
        for f in refs[o]:
            if f not in dist: dist[f] = dist[o] + 1; q.append(f)
    inv = {v: k for k, v in m.items()}
    ds = [dist[inv[i]] for i in range(len(to))]
    assert ds == sorted(ds)  # BFS order
print("all ok")
