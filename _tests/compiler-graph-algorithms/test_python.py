import random, itertools, sys
sys.setrecursionlimit(100000)
from tpl import *  # built from the post by extract_blocks.py
random.seed(1)

def rand_cfg(n, extra, entry_preds=False):
    succ = [[] for _ in range(n)]
    for v in range(1, n):  # each node gets a pred among earlier nodes => all reachable
        succ[random.randrange(v)].append(v)
    for _ in range(extra):
        u, v = random.randrange(n), random.randrange(n)
        if not entry_preds and v == 0: continue
        if v not in succ[u]: succ[u].append(v)
    return succ

def reach(succ, s, banned=None):
    seen, st = {s}, [s]
    if banned == s: return set()
    while st:
        u = st.pop()
        for v in succ[u]:
            if v != banned and v not in seen: seen.add(v); st.append(v)
    return seen

def brute_dom(succ, n):  # a dom b iff b unreachable from 0 when a removed (or a == b)
    R = reach(succ, 0)
    return {(a, b) for a in R for b in R if a == b or b not in reach(succ, 0, banned=a)}

# 1: orders + edge kinds
for _ in range(2000):
    n = random.randint(1, 9); succ = rand_cfg(n, random.randint(0, 12), True)
    pre, post, rpo, kinds = dfs_orders(succ)
    assert sorted(pre) == list(range(n)) and rpo[0] == 0
    P = {b: i for i, b in enumerate(pre)}; Q = {b: i for i, b in enumerate(post)}
    for (u, v), k in kinds.items():
        anc = P[v] <= P[u] and Q[u] <= Q[v]
        if k == "back": assert anc
        if k in ("tree", "forward"): assert P[u] < P[v] and Q[v] < Q[u]
        if k == "cross": assert P[v] < P[u] and Q[v] < Q[u]
    assert all(k != "back" for k in kinds.values()) == (not any(len(c) > 1 or c[0] in succ[c[0]] for c in sccs(succ)))

# 2, 3, 4: dominators, frontiers, loops, reducibility
for _ in range(3000):
    n = random.randint(1, 10); succ = rand_cfg(n, random.randint(0, 14))
    if random.random() < .3:  # add unreachable junk
        succ += [[random.randrange(n + 2)] for _ in range(2)]
    N = len(succ)
    idom = dominators(succ)
    D = brute_dom(succ, N)
    dom = dominance_checker(idom)
    for a, b in itertools.product(idom, idom):
        assert dom(a, b) == ((a, b) in D)
    for b in idom:
        if b == 0: continue
        sd = [a for a in idom if a != b and (a, b) in D]
        assert idom[b] in sd and all((a, idom[b]) in D for a in sd)
    df = dominance_frontiers(succ, idom)
    for x in idom:
        exp = {y for y in idom for p in idom if y in succ[p] and (x, p) in D and not (x != y and (x, y) in D)}
        assert df[x] == exp
    loops = natural_loops(succ, idom)
    for h, body in loops.items():
        srcs = [u for u in idom if h in succ[u] and (h, u) in D]
        assert srcs
        rev = [[] for _ in range(N)]
        for u in idom:
            for v in succ[u]: rev[v].append(u)
        exp = {h}
        for s in srcs: exp |= reach(rev, s, banned=h)
        assert body == exp
    fw = [[v for v in succ[u] if not (v in idom and (v, u) in D)] if u in idom else [] for u in range(N)]
    acyclic = all(len(c) == 1 and c[0] not in fw[c[0]] for c in sccs(fw))
    assert is_reducible(succ, idom) == acyclic
s = [[1, 2], [2], [1]]; assert not is_reducible(s, dominators(s))

# 3: SSA construction, semantic test
def run_original(code, succ, path):
    env, log = {}, []
    for b in path:
        for k, (dst, srcs) in enumerate(code[b]):
            log.append(tuple(env.get(s) for s in srcs))
            env[dst] = (b, k)
    return log

def run_ssa(out, phi, succ, path):
    env, log, prev = {"undef": None}, [], None
    for b in path:
        if b in phi:
            vals = {node.dst: env[node.args[prev]] for node in phi[b].values()}  # parallel copy
            env.update(vals)
        for k, (dst, srcs) in enumerate(out[b]):
            log.append(tuple(env[s] for s in srcs))
            env[dst] = (b, k)
        prev = b
    return log

for _ in range(3000):
    n = random.randint(1, 8); succ = rand_cfg(n, random.randint(0, 10))
    V = "xyz"[:random.randint(1, 3)]
    code = [[(random.choice(V), random.sample(V, random.randint(0, len(V)))) for _ in range(random.randint(0, 3))] for _ in range(n)]
    idom = dominators(succ)
    defsites = defaultdict(set)
    for b in range(n):
        for dst, _ in code[b]: defsites[dst].add(b)
    phis = place_phis(dominance_frontiers(succ, idom), defsites)
    out, phi = rename(code, succ, idom, phis)
    names = [d for b in out for d, _ in out[b]] + [node.dst for b in phi for node in phi[b].values()]
    assert len(names) == len(set(names))  # single assignment
    for _ in range(5):
        path, b = [0], 0
        for _ in range(random.randint(0, 15)):
            if not succ[b]: break
            b = random.choice(succ[b]); path.append(b)
        assert run_original(code, succ, path) == run_ssa(out, phi, succ, path)

# 5: SCCs vs brute force + reverse topological order
for _ in range(3000):
    n = random.randint(1, 9); succ = [[random.randrange(n) for _ in range(random.randint(0, 3))] for _ in range(n)]
    R = [reach(succ, u) for u in range(n)]
    comps = sccs(succ)
    assert sorted(tuple(sorted(c)) for c in comps) == sorted({tuple(sorted(v for v in range(n) if v in R[u] and u in R[v])) for u in range(n)})
    pos = {v: i for i, c in enumerate(comps) for v in c}
    for u in range(n):
        for v in succ[u]: assert pos[v] <= pos[u]  # callees first
big = [[i + 1] for i in range(199999)] + [[0]]
assert len(sccs(big)) == 1

# 6: liveness vs naive round-robin fixpoint (CFGs where every block reaches an exit)
for _ in range(3000):
    n = random.randint(1, 9); succ = rand_cfg(n, random.randint(0, 12))
    succ[n - 1] = []
    for u in range(n):
        if n - 1 not in reach(succ, u): succ[u].append(n - 1)
    V = "abcd"
    use = [set(random.sample(V, random.randint(0, 2))) for _ in range(n)]
    defs = [set(random.sample(V, random.randint(0, 2))) for _ in range(n)]
    li, lo = liveness(succ, use, defs)
    IN = [set() for _ in range(n)]; OUT = [set() for _ in range(n)]
    ch = True
    while ch:
        ch = False
        for b in range(n):
            o = set().union(*(IN[s] for s in succ[b])); i = use[b] | (o - defs[b])
            if (o, i) != (OUT[b], IN[b]): OUT[b], IN[b], ch = o, i, True
    for b in range(n): assert li[b] == IN[b] and lo[b] == OUT[b]

# 7: Steensgaard is sound w.r.t. Andersen
for _ in range(3000):
    V = list("pqrsxyz"[:random.randint(2, 7)])
    stmts = [(random.choice("acls"), random.choice(V), random.choice(V)) for _ in range(random.randint(1, 8))]
    pts = defaultdict(set); ch = True
    while ch:
        ch = False
        for k, a, b in stmts:
            before = sum(map(len, pts.values()))
            if k == "a": pts[a].add(b)
            if k == "c": pts[a] |= pts[b]
            if k == "l":
                for t in list(pts[b]): pts[a] |= pts[t]
            if k == "s":
                for t in list(pts[a]): pts[t] |= pts[b]
            ch |= sum(map(len, pts.values())) != before
    st = Steensgaard()
    for k, a, b in stmts: {"a": st.addr, "c": st.copy, "l": st.load, "s": st.store}[k](a, b)
    for p in V:
        for x in pts[p]: assert st.find(x) == st.pts(p)
        for q in V:
            if pts[p] & pts[q]: assert st.may_alias(p, q)
st = Steensgaard(); st.addr("p", "x"); st.addr("q", "y"); assert not st.may_alias("p", "q"); st.copy("p", "q"); assert st.may_alias("p", "q")
st = Steensgaard(); st.addr("p", "x"); st.addr("q", "y"); st.copy("r", "p"); st.copy("r", "q")
assert st.may_alias("p", "q")  # the imprecision example from the post

# 8: congruence = greatest fixpoint, vs pairwise brute force
for _ in range(3000):
    n = random.randint(1, 8)
    label = [random.choice(["c0", "c1", "add", "phi"]) for _ in range(n)]
    operands = [[] if l.startswith("c") else [random.randrange(n) for _ in range(2)] for l in label]
    E = {(a, b) for a in range(n) for b in range(n) if label[a] == label[b]}
    ch = True
    while ch:
        ch = False
        for a, b in list(E):
            if any((x, y) not in E for x, y in zip(operands[a], operands[b])): E.discard((a, b)); ch = True
    cls = congruence_classes(label, operands)
    for a in range(n):
        for b in range(n): assert (cls[a] == cls[b]) == ((a, b) in E)
label = ["c0", "c1", "phi", "add", "phi", "add"]; ops = [[], [], [0, 3], [2, 1], [0, 5], [4, 1]]
c = congruence_classes(label, ops); assert c[2] == c[4] and c[3] == c[5]

# 9: interference + coloring; 12: same-size slots
code = [[("a", []), ("b", []), ("c", ["a", "b"]), ("d", ["c"]), ("e", ["a", "d"])]]
g = build_interference(code, [set()])
assert g["a"] == {"b", "c", "d"} and g["e"] == set()
for _ in range(2000):
    n = random.randint(1, 10); g = {v: set() for v in range(n)}
    for u, v in itertools.combinations(range(n), 2):
        if random.random() < .4: g[u].add(v); g[v].add(u)
    k = random.randint(1, 4)
    col, sp = color(g, k)
    assert set(col) | set(sp) == set(g) and not (set(col) & set(sp))
    for u in col:
        assert 0 <= col[u] < k and all(col.get(v) != col[u] for v in g[u])
    iv = [(s, s + random.randint(1, 5)) for s in (random.randint(0, 10) for _ in range(n))]
    g = {i: {j for j in range(n) if j != i and iv[i][0] < iv[j][1] and iv[j][0] < iv[i][1]} for i in range(n)}
    col = color_chordal(g)
    assert all(col[u] != col[v] for u in g for v in g[u])
    clique = max(sum(s <= t < e for s, e in iv) for t in range(20))
    assert max(col.values()) + 1 == clique
    slots, ns = assign_slots(iv)
    assert ns == clique and all(slots[i] != slots[j] for i in g for j in g[i])

# 10: list scheduling
for _ in range(2000):
    n = random.randint(1, 10)
    deps = [(u, v) for u, v in itertools.combinations(range(n), 2) if random.random() < .3]
    lat = [random.randint(1, 4) for _ in range(n)]; w = random.randint(1, 3)
    st = list_schedule(n, deps, lat, w)
    assert all(st[v] >= st[u] + lat[u] for u, v in deps)
    assert all(st.count(c) <= w for c in set(st))
    big = list_schedule(n, deps, lat, n)
    cp = [0] * n
    for u in reversed(range(n)):
        cp[u] = lat[u] + max((cp[v] for a, v in deps if a == u), default=0)
    assert max(s + l for s, l in zip(big, lat)) == max(cp)

# 11: instruction selection
r, k = ("reg",), ("const",)
assert select(("+", r, k)) == (1, ("addi",))
assert select(("load", ("+", r, k))) == (4, ("loadoff",))
assert select(("+", ("*", r, r), r)) == (3, ("madd",))
assert select(("+", ("*", r, r), k))[0] == 4
assert select(("load", ("+", ("*", r, r), k))) == (7, ("mul", "loadoff"))

# 12: memory planning validity
for _ in range(2000):
    n = random.randint(1, 10)
    T = [(f, f + random.randint(0, 4), random.randint(1, 8)) for f in (random.randint(0, 8) for _ in range(n))]
    off, arena = plan_memory(T)
    for i, j in itertools.combinations(range(n), 2):
        (fi, li_, si), (fj, lj, sj) = T[i], T[j]
        if fi <= lj and fj <= li_: assert off[i] + si <= off[j] or off[j] + sj <= off[i]
    assert arena >= max(sum(s for f, l, s in T if f <= t <= l) for t in range(15))

# 13: fusion legality vs contract-and-check
for _ in range(3000):
    n = random.randint(2, 9)
    succ = [[v for v in range(u + 1, n) if random.random() < .35] for u in range(n)]
    grp = set(random.sample(range(n), random.randint(1, min(4, n))))
    rep = min(grp)
    m = [rep if v in grp else v for v in range(n)]
    cs = defaultdict(set)
    for u in range(n):
        for v in succ[u]:
            if m[u] != m[v]: cs[m[u]].add(m[v])
    nodes = set(m)
    acyclic = all(len(c) == 1 for c in sccs([sorted(cs[u]) if u in nodes else [] for u in range(n)]))
    assert can_fuse(succ, grp) == acyclic

# 14: min cut vs brute force; choose_saved minimality
for _ in range(1500):
    n = random.randint(2, 6)
    E = [(u, v, random.randint(1, 5)) for u in range(n) for v in range(n) if u != v and random.random() < .4]
    f, side = min_cut(E, 0, n - 1)
    best = min(sum(c for u, v, c in E if u in S and v not in S)
               for r in range(n) for S in map(set, itertools.combinations(range(n), r)) if 0 in S and n - 1 not in S)
    assert f == best and 0 in side and n - 1 not in side
    assert sum(c for u, v, c in E if u in side and v not in side) == f
for _ in range(500):
    n = random.randint(2, 7)
    edges = [(u, v) for u, v in itertools.combinations(range(n), 2) if random.random() < .4]
    size = {v: random.randint(1, 9) for v in range(n)}
    inputs = [0]; need = [n - 1]
    saved = choose_saved(range(n), edges, size, inputs, need)
    succ = [[v for a, v in edges if a == u] for u in range(n)]
    def blocked(S):
        st, seen = [i for i in inputs if i not in S], set()
        while st:
            u = st.pop()
            if u in need: return False
            for v in succ[u]:
                if v not in S and v not in seen: seen.add(v); st.append(v)
        return True
    assert blocked(set(saved))
    best = min(sum(size[v] for v in S) for r in range(n + 1) for S in map(set, itertools.combinations(range(n), r)) if blocked(S))
    assert sum(size[v] for v in saved) == best
print("all ok")
