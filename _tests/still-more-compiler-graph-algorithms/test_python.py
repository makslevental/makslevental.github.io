import random, itertools, sys
from collections import defaultdict
from functools import lru_cache
sys.setrecursionlimit(100000)
from tpl5 import *  # built from the post by extract_blocks.py
from tpl4 import min_peak
from tpl import dominators
random.seed(5)

def rand_dag(n, p):
    return [[v for v in range(u + 1, n) if random.random() < p] for u in range(n)]
def closure(n, succ):
    R = [set() for _ in range(n)]
    for u in reversed(range(n)):
        for v in succ[u]: R[u] |= {v} | R[v]
    return R

# 1 streams: count = brute-force width, each stream a chain
for _ in range(2000):
    n = random.randint(1, 8); succ = rand_dag(n, random.random() * .6)
    stream, cnt = assign_streams(n, succ)
    R = closure(n, succ)
    width = max(len(S) for r in range(1, n + 1) for S in itertools.combinations(range(n), r)
                if all(b not in R[a] and a not in R[b] for a, b in itertools.combinations(S, 2)))
    assert cnt == width and sorted(set(stream)) == list(range(cnt))
    for s in range(cnt):
        ks = [v for v in range(n) if stream[v] == s]
        assert all(b in R[a] for a, b in zip(ks, ks[1:]))
assert assign_streams(5, [[2], [2], [3, 4], [], []])[1] == 2  # the example in the post

# 2 Dyck reachability vs naive relational fixpoint
for _ in range(1500):
    n = random.randint(1, 5)
    edges = [(random.randrange(n), random.randrange(n), random.choice([None, ("(", 0), (")", 0), ("(", 1), (")", 1)])) for _ in range(random.randint(0, 8))]
    got = dyck_reachability(n, edges)
    S = {(v, v) for v in range(n)} | {(u, v) for u, v, l in edges if l is None}
    while True:
        new = set(S)
        new |= {(a, c) for a, b in S for b2, c in S if b == b2}
        for x, u, l in edges:
            if l and l[0] == "(":
                for v, y, l2 in edges:
                    if l2 and l2[0] == ")" and l2[1] == l[1] and (u, v) in S: new.add((x, y))
        if new == S: break
        S = new
    assert got == S

# 3 PBQP: optimal whenever the heuristic rule isn't needed
for _ in range(2000):
    n = random.randint(1, 6); k = random.randint(1, 3)
    costs = {u: [random.choice([0, 1, 2, 3, 5]) for _ in range(k)] for u in range(n)}
    edges = {}
    for u, v in itertools.combinations(range(n), 2):
        if random.random() < .45:
            edges[u, v] = [[random.choice([0, 1, 4, float("inf") if i == j else 0]) for j in range(k)] for i in range(k)]
    choice, heur = pbqp(costs, edges)
    def total(ch): return sum(costs[u][ch[u]] for u in range(n)) + sum(m[ch[u]][ch[v]] for (u, v), m in edges.items())
    best = min(total(dict(enumerate(ch))) for ch in itertools.product(range(k), repeat=n))
    assert set(choice) == set(range(n))
    assert total(choice) == best if not heur else total(choice) >= best

# 4 SLP
defs = {"a0": ("load", []), "a1": ("load", []), "b0": ("load", []), "b1": ("load", []),
        "s0": ("+", ["a0", "b0"]), "s1": ("+", ["a1", "b1"])}
addr = {"a0": ("a", 0), "a1": ("a", 1), "b0": ("b", 0), "b1": ("b", 1)}
packs, gain = slp_tree(defs, ("s0", "s1"), addr)
assert set(packs) == {("s0", "s1"), ("a0", "a1"), ("b0", "b1")} and gain == 3
packs, gain = slp_tree(defs, ("s0", "s1"), dict(addr, b1=("b", 7)))
assert set(packs) == {("s0", "s1"), ("a0", "a1")} and gain == 0
packs, gain = slp_tree({"x": ("load", []), "m0": ("*", ["x", "x"]), "m1": ("*", ["x", "x"])}, ("m0", "m1"), {"x": ("p", 0)})
assert packs == [("m0", "m1")] and gain == -1
packs, gain = slp_tree({"p": ("load", []), "q": ("+", ["p", "p"]), "r": ("+", ["q", "p"])}, ("q", "r"), {"p": ("p", 0)})
assert packs == [] and gain == -2

# 5 exact DAG peak memory vs every topological order; never worse than Liu on trees
for _ in range(800):
    n = random.randint(1, 7); succ = rand_dag(n, .4); size = [random.randint(1, 9) for _ in range(n)]
    peak, order = min_peak_dag(n, succ, size)
    preds = [[u for u in range(n) if v in succ[u]] for v in range(n)]
    def sim(order):
        done, mx = set(), 0
        for v in order:
            live = sum(size[u] for u in done if any(w not in done for w in succ[u]))
            mx = max(mx, live + size[v]); done.add(v)
        return mx
    best = min(sim(p) for p in itertools.permutations(range(n)) if all(all(q in p[:p.index(v)] for q in preds[v]) for v in p))
    assert peak == best == sim(order)
for _ in range(500):
    n = random.randint(1, 8); children = defaultdict(list)
    for v in range(1, n): children[random.randrange(v)].append(v)
    out = [random.randint(1, 9) for _ in range(n)]
    succ = [[] for _ in range(n)]
    for p, cs in children.items():
        for c in cs: succ[n - 1 - c].append(n - 1 - p)
    peak, _ = min_peak_dag(n, succ, [out[n - 1 - i] for i in range(n)])
    assert peak <= min_peak(children, out)[0]

# 6 HEFT validity
for _ in range(2000):
    n = random.randint(1, 8); succ = rand_dag(n, .35); nd = random.randint(1, 3)
    cost = [[random.randint(1, 9) for _ in range(nd)] for _ in range(n)]
    comm = {(u, v): random.randint(0, 5) for u in range(n) for v in succ[u]}
    dev, st, fin = heft(n, succ, cost, comm)
    for u in range(n):
        assert fin[u] == st[u] + cost[u][dev[u]]
        for v in succ[u]: assert st[v] >= fin[u] + (comm[u, v] if dev[u] != dev[v] else 0)
    for a, b in itertools.combinations(range(n), 2):
        if dev[a] == dev[b]: assert fin[a] <= st[b] or fin[b] <= st[a]

# 7 Belady vs brute-force minimum reloads
def brute_reloads(code, k):
    uses = defaultdict(list)
    for pos, (_, srcs) in enumerate(code):
        for s in srcs: uses[s].append(pos)
    @lru_cache(None)
    def go(pos, regs):
        if pos == len(code): return 0
        dst, srcs = code[pos]
        need = [s for s in dict.fromkeys(srcs) if s not in regs]
        best = float("inf")
        live = [r for r in regs if any(p >= pos for p in uses[r])]
        for keep_n in range(len(live) + 1):
            for keep in itertools.combinations(live, keep_n):
                cur = set(keep) | set(srcs)
                if len(cur) > k: continue
                after = sorted(r for r in cur if any(p > pos for p in uses[r]))
                for kept_n in range(len(after) + 1):  # which values stay in registers afterwards
                    for kept in itertools.combinations(after, kept_n):
                        if len(kept) + 1 <= k:
                            best = min(best, len(need) + go(pos + 1, frozenset(set(kept) | {dst})))
        return best
    return go(0, frozenset())
for _ in range(600):
    m = random.randint(1, 7); vals = ["x", "y", "z"]; code = []
    for i in range(m):
        srcs = random.sample(vals, random.randint(0, min(2, len(vals))))
        code.append((f"t{i}", srcs)); vals.append(f"t{i}")
    k = random.randint(3, 4)
    r, ev = belady_spill(code, k)
    assert r == brute_reloads(code, k)

# 8 CHA / RTA
parent = {"A": None, "B": "A", "C": "A", "D": "B"}
children = defaultdict(list, {"A": ["B", "C"], "B": ["D"]})
defines = {"A": {"f"}, "B": {"f"}, "C": set(), "D": {"f", "g"}}
assert cha_targets("A", "f", children, parent, defines) == {("A", "f"), ("B", "f"), ("D", "f")}
reach_m, inst = rta("main", {"main": (["B"], [("A", "f")]), ("B", "f"): ([], [])}, children, parent, defines)
assert inst == {"B"} and reach_m == {"main", ("B", "f")}  # monomorphic: devirtualize to B.f
for _ in range(1500):
    cls = ["A", "B", "C", "D", "E"]
    parent = {"A": None}; children = defaultdict(list)
    for c in cls[1:]: p = random.choice(cls[:cls.index(c)]); parent[c] = p; children[p].append(c)
    defines = {c: {m for m in "fg" if random.random() < .5} for c in cls}
    methods = [(c, m) for c in cls for m in defines[c]]
    body = {mm: (random.sample(cls, random.randint(0, 2)), [(random.choice(cls), random.choice("fg")) for _ in range(random.randint(0, 2))]) for mm in methods + ["main"]}
    reach_m, inst = rta("main", body, children, parent, defines)
    for m in reach_m:
        assert set(body.get(m, ((), ()))[0]) <= inst
        for st, nm in body.get(m, ((), ()))[1]:
            assert cha_targets(st, nm, children, parent, defines, inst) <= reach_m
    cha_reach, work = {"main"}, ["main"]
    while work:
        for st, nm in body.get(work.pop(), ((), ()))[1]:
            for t in cha_targets(st, nm, children, parent, defines):
                if t not in cha_reach: cha_reach.add(t); work.append(t)
    assert reach_m <= cha_reach  # RTA is never less precise than CHA

# 9 HLS binding
for _ in range(2000):
    ops = [(random.choice("am"), s, s + random.randint(1, 4)) for s in (random.randint(0, 8) for _ in range(random.randint(1, 10)))]
    unit, count = left_edge(ops)
    for i, j in itertools.combinations(range(len(ops)), 2):
        if ops[i][0] == ops[j][0] and unit[i] == unit[j]:
            assert ops[i][2] <= ops[j][1] or ops[j][2] <= ops[i][1]
    for kind in count:
        assert count[kind] == max(sum(1 for k2, s, e in ops if k2 == kind and s <= t < e) for t in range(15))
    nodes = list(range(random.randint(1, 7))); comp = {frozenset(p) for p in itertools.combinations(nodes, 2) if random.random() < .5}
    groups = clique_partition(nodes, lambda a, b: frozenset((a, b)) in comp)
    assert sorted(v for g in groups for v in g) == nodes
    for g in groups: assert all(frozenset(p) in comp for p in itertools.combinations(g, 2))

# 10 traces and tail duplication
for _ in range(1500):
    n = random.randint(1, 9)
    succ = [[] for _ in range(n)]
    for v in range(1, n): succ[random.randrange(v)].append(v)
    for _ in range(random.randint(0, 6) if n > 1 else 0):
        u, v = random.randrange(n), random.randrange(1, n)
        if v not in succ[u]: succ[u].append(v)
    idom = dominators(succ)
    def dom(a, b):
        while b != a and b != 0: b = idom[b]
        return b == a
    back = {(u, v) for u in range(n) for v in succ[u] if dom(v, u)}
    ef = {(u, v): random.randint(1, 20) for u in range(n) for v in succ[u]}
    bf = [random.randint(1, 50) for _ in range(n)]
    traces = select_traces(n, succ, bf, ef, back)
    assert sorted(b for t in traces for b in t) == list(range(n))
    preds = [[u for u in range(n) if v in succ[u]] for v in range(n)]
    for t in traces:
        for u, v in zip(t, t[1:]):
            assert v in succ[u] and (u, v) not in back
            assert max(succ[u], key=lambda w: ef[u, w]) == v and max(preds[v], key=lambda w: ef[w, v]) == u
        dup = tail_to_duplicate(t, preds)
        if dup:
            k = t.index(dup[0]); assert any(p != t[k - 1] for p in preds[dup[0]]) and dup == t[k:]
            assert all(all(p == t[j - 1] for p in preds[t[j]]) for j in range(1, k))
assert tail_to_duplicate([0, 1, 2, 3], [[], [0], [1, 5], [2]]) == [2, 3]

# 11 RC cycle collection vs an exact characterization of trial deletion
for _ in range(3000):
    n = random.randint(1, 9)
    refs = {o: [random.randrange(n) for _ in range(random.randint(0, 2))] for o in range(n)}
    root_refs = {o: random.choice([0, 0, 0, 1]) for o in range(n)}
    rc = {o: root_refs[o] + sum(refs[x].count(o) for x in range(n)) for o in range(n)}
    cands = random.sample(range(n), random.randint(0, min(3, n)))
    garbage = collect_cycles(cands, dict(rc), refs)
    R = set(); st = list(cands)
    while st:
        o = st.pop()
        if o not in R: R.add(o); st.extend(refs[o])
    ext = {o for o in R if root_refs[o] or any(o in refs[x] for x in range(n) if x not in R)}
    alive, st = set(ext), list(ext)
    while st:
        for t in refs[st.pop()]:
            if t in R and t not in alive: alive.add(t); st.append(t)
    assert garbage == R - alive
assert collect_cycles([0], {0: 1, 1: 1}, {0: [1], 1: [0]}) == {0, 1}
assert collect_cycles([0], {0: 2, 1: 1}, {0: [1], 1: [0]}) == set()
print("all ok")
