import random, itertools, sys
from collections import defaultdict
sys.setrecursionlimit(100000)
from tpl3 import *  # built from the post by extract_blocks.py
random.seed(3)

# 1 parallel copies
for _ in range(5000):
    locs = list("abcdef"[:random.randint(1, 6)])
    dsts = random.sample(locs, random.randint(0, len(locs)))
    copies = {d: random.choice(locs) for d in dsts}
    before = {l: l.upper() for l in locs}
    after = dict(before); after.update({d: before[s] for d, s in copies.items()})
    moves = sequentialize(copies)
    st = dict(before)
    for d, s in moves: st[d] = st[s]
    assert all(st[l] == after[l] for l in locs)
    nt = {d: s for d, s in copies.items() if d != s}
    cycles, seen = 0, set()
    for d in nt:
        x, path = d, []
        while x in nt and x not in seen and x not in path: path.append(x); x = nt[x]
        if x in path: cycles += 1
        seen |= set(path)
    assert len(moves) == len(nt) + cycles
assert sequentialize({"a": "b", "b": "a"}) in ([("tmp", "a"), ("a", "b"), ("b", "tmp")], [("tmp", "b"), ("b", "a"), ("a", "tmp")])

# 2 Sethi-Ullman
def rand_tree(d):
    if d == 0 or random.random() < .3: return ("leaf", random.choice("xyzw"))
    return (random.choice("+-*"), rand_tree(d - 1), rand_tree(d - 1))
def ev(t, env):
    if t[0] == "leaf": return env[t[1]]
    a, b = ev(t[1], env), ev(t[2], env)
    return {"+": a + b, "-": a - b, "*": a * b}[t[0]]
def brute_need(t):
    if t[0] == "leaf": return 1
    l, r = brute_need(t[1]), brute_need(t[2])
    return min(max(l, r + 1), max(r, l + 1))
for _ in range(3000):
    t = rand_tree(random.randint(0, 6))
    k = need(t)
    assert k == brute_need(t)
    regs = [f"r{i}" for i in range(k)]
    code = []; gen(t, regs, code)
    env = {v: random.randint(-9, 9) for v in "xyzw"}; R = {}
    for ins in code:
        if ins[0] == "load": R[ins[1]] = env[ins[2]]
        else: a, b = R[ins[2]], R[ins[3]]; R[ins[1]] = {"+": a + b, "-": a - b, "*": a * b}[ins[0]]
    assert R["r0"] == ev(t, env) and set(R) <= set(regs)

# 3 e-graph vs naive congruence closure
for _ in range(1500):
    def rt(d):
        if d == 0 or random.random() < .35: return (random.choice("abc"),)
        if random.random() < .5: return ("f", rt(d - 1))
        return ("g", rt(d - 1), rt(d - 1))
    terms = [rt(3) for _ in range(random.randint(1, 6))]
    allt = set()
    def collect(t):
        allt.add(t)
        for k in t[1:]: collect(k)
    for t in terms: collect(t)
    allt = list(allt)
    eqs = [(random.choice(allt), random.choice(allt)) for _ in range(random.randint(0, 3))]
    eg = EGraph(); ids = {t: eg.add_expr(t) for t in allt}
    for a, b in eqs: eg.merge(ids[a], ids[b])
    eg.rebuild()
    P = {t: t for t in allt}
    def f(t):
        while P[t] != t: t = P[t]
        return t
    for a, b in eqs: P[f(a)] = f(b)
    ch = True
    while ch:
        ch = False
        for s, t in itertools.combinations(allt, 2):
            if f(s) != f(t) and s[0] == t[0] and len(s) == len(t) and all(f(x) == f(y) for x, y in zip(s[1:], t[1:])):
                P[f(s)] = f(t); ch = True
    for s, t in itertools.combinations(allt, 2):
        assert (eg.find(ids[s]) == eg.find(ids[t])) == (f(s) == f(t))
    for t in allt:
        assert eg.find(eg.add_expr(t)) == eg.find(ids[t])
eg = EGraph(); a, b = eg.add_expr(("a",)), eg.add_expr(("b",)); fa, fb = eg.add_expr(("f", ("a",))), eg.add_expr(("f", ("b",)))
eg.merge(a, b); eg.rebuild(); assert eg.find(fa) == eg.find(fb)

# 4 difference constraints + RecMII
for _ in range(3000):
    n = random.randint(1, 6)
    cons = [(random.randrange(n), random.randrange(n), random.randint(-5, 5)) for _ in range(random.randint(0, 10))]
    x = solve_difference_constraints(n, cons)
    INF = float("inf"); d = [[0 if i == j else INF for j in range(n)] for i in range(n)]
    for i, j, c in cons: d[i][j] = min(d[i][j], c)
    for k in range(n):
        for i in range(n):
            for j in range(n): d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    neg = any(d[i][i] < 0 for i in range(n))
    assert (x is None) == neg
    if x is not None: assert all(x[j] - x[i] <= c for i, j, c in cons)
assert solve_difference_constraints(0, []) == []
def simple_cycles(n, edges):
    out = []
    def dfs(start, u, path, used):
        for e in range(len(edges)):
            a, b = edges[e][0], edges[e][1]
            if a != u or e in used: continue
            if b == start: out.append(used + [e])
            elif b > start and b not in path: dfs(start, b, path + [b], used + [e])
    for s in range(n): dfs(s, s, [s], [])
    return out
for _ in range(1500):
    n = random.randint(1, 5)
    deps = [(random.randrange(n), random.randrange(n), random.randint(1, 4), random.randint(0, 2)) for _ in range(random.randint(0, 7))]
    cyc = simple_cycles(n, deps)
    if any(sum(deps[e][3] for e in c) == 0 for c in cyc):
        assert rec_mii(n, deps) is None; continue
    exp = max([-(-sum(deps[e][2] for e in c) // sum(deps[e][3] for e in c)) for c in cyc], default=1)
    assert rec_mii(n, deps) == max(1, exp)

# 5 profiling
for _ in range(2000):
    n = random.randint(2, 8)
    succ = [[] for _ in range(n)]
    for v in range(1, n): succ[random.randrange(v)].append(v)
    for _ in range(random.randint(0, 6)):
        u, v = random.randrange(n), random.randrange(1, n)
        if v not in succ[u]: succ[u].append(v)
    exit_ = n - 1; succ[exit_] = []
    for u in range(n - 1):
        if not succ[u]: succ[u].append(exit_)
    edges = [(u, v) for u in range(n) for v in succ[u]] + [(exit_, 0)]
    idx = {e: i for i, e in enumerate(edges)}
    cnt = [0] * len(edges)
    for _ in range(random.randint(1, 10)):
        b, trace = 0, []
        while b != exit_ and len(trace) < 50:
            nb = random.choice(succ[b]); trace.append(idx[b, nb]); b = nb
        if b == exit_:
            for e in trace: cnt[e] += 1
            cnt[idx[exit_, 0]] += 1
    w = [random.randint(0, 9) for _ in edges]
    inst = place_counters(n, edges, w)
    assert len(inst) == len(edges) - (n - 1)
    rec = recover_counts(n, edges, {e: cnt[e] for e in inst})
    assert [rec[e] for e in range(len(edges))] == cnt
for _ in range(2000):
    n = random.randint(2, 9)
    succ = [[] for _ in range(n)]
    for v in range(1, n): succ[random.randrange(v)].append(v)
    for _ in range(random.randint(0, 8)):
        u, v = sorted(random.sample(range(n), 2))
        if v not in succ[u]: succ[u].append(v)
    for u in range(n - 1):
        if not succ[u]: succ[u].append(n - 1)
    num, inc = ball_larus(succ, 0, n - 1)
    ids = []
    def paths(u, acc):
        if u == n - 1: ids.append(acc); return
        for v in succ[u]: paths(v, acc + inc[u, v])
    paths(0, 0)
    assert sorted(ids) == list(range(num))

# 6 chain layout
for _ in range(2000):
    n = random.randint(1, 8)
    freq = {(u, v): random.randint(1, 20) for u in range(n) for v in range(n) if u != v and random.random() < .3}
    lay = chain_layout(n, freq)
    assert sorted(lay) == list(range(n)) and lay[0] == 0
lay = chain_layout(4, {(0, 1): 1, (0, 2): 10, (2, 3): 10, (1, 3): 1})
assert lay[:3] == [0, 2, 3]

# 7 control dependence vs definition
def reach(succ, s, banned=None):
    if s == banned: return set()
    seen, st = {s}, [s]
    while st:
        u = st.pop()
        for v in succ[u]:
            if v != banned and v not in seen: seen.add(v); st.append(v)
    return seen
for _ in range(2000):
    n = random.randint(1, 8)
    succ = [[] for _ in range(n)]
    for v in range(1, n): succ[random.randrange(v)].append(v)
    for _ in range(random.randint(0, 8) if n > 1 else 0):
        u, v = random.randrange(n), random.randrange(1, n)
        if v not in succ[u]: succ[u].append(v)
    succ[n - 1] = []
    for u in range(n - 1):
        if n - 1 not in reach(succ, u): succ[u].append(n - 1)
    ext = [list(s) for s in succ] + [[]]
    for u in range(n):
        if not succ[u]: ext[u].append(n)
    def pdom(y, z):
        return y == z or n not in reach(ext, z, banned=y)
    cd = control_dependence(succ)
    for y in range(n):
        exp = {x for x in range(n) for z in ext[x] if z < n and pdom(y, z) and not (y != x and pdom(y, x))}
        assert cd[y] == exp
assert backward_slice(3, {3: [1, 2], 2: [0], 1: []}) == {0, 1, 2, 3}

# 8 IFDS vs inlining (taint over globals)
def make_prog():
    P = random.randint(1, 4); procs = {}; proc_of = {}; succ = {}; calls = {}; stmt = {}
    nid = 0
    for p in range(P):
        k = random.randint(2, 6); ids = list(range(nid, nid + k)); nid += k
        procs[p] = (ids[0], ids[-1])
        for x in ids:
            proc_of[x] = p; succ[x] = []
        for i, x in enumerate(ids[:-1]):
            succ[x].append(ids[i + 1])
            if random.random() < .3: succ[x].append(random.choice(ids[i + 1:]))
        for x in ids[1:-1]:
            if p < P - 1 and random.random() < .3:
                calls[x] = (random.randint(p + 1, P - 1), succ[x][0]); succ[x] = []
            else:
                stmt[x] = random.choice([("taint", "a"), ("taint", "b"), ("copy", "a", "b"), ("copy", "b", "a"), ("clear", "a"), ("clear", "b"), ("nop",)])
    return procs, proc_of, succ, calls, stmt
def apply(st, d):
    if st is None or st[0] == "nop": return {d}
    if st[0] == "taint": return {d, st[1]} if d == "0" else {d}
    if st[0] == "clear": return set() if d == st[1] else {d}
    dst, src = st[1], st[2]
    out = set() if d == dst else {d}
    if d == src: out.add(dst)
    return out
for _ in range(1500):
    procs, proc_of, succ, calls, stmt = make_prog()
    facts = ifds(succ, calls, procs, proc_of, 0,
                 normal=lambda n, m, d: apply(stmt.get(n), d),
                 call=lambda c, d: {d}, ret=lambda c, d: {d}, call_to_ret=lambda c, d: set())
    big_succ, origin, cnt = {}, {}, [0]
    def clone(p):
        m = {}
        s, e = procs[p]
        for x in proc_of:
            if proc_of[x] == p: m[x] = cnt[0]; origin[cnt[0]] = x; big_succ[cnt[0]] = []; cnt[0] += 1
        for x in m:
            if x in calls:
                callee, rs = calls[x]
                cs, ce = clone(callee)
                big_succ[m[x]].append(("call", cs)); big_succ[ce].append(("ret", m[rs]))
            else:
                for y in succ[x]: big_succ[m[x]].append(("n", m[y]))
        return m[s], m[e]
    root, _ = clone(0)
    seen = {(root, "0")}; st = [(root, "0")]
    while st:
        u, d = st.pop()
        for kind, v in big_succ[u]:
            outs = apply(stmt.get(origin[u]), d) if kind == "n" else {d}
            for d2 in outs:
                if (v, d2) not in seen: seen.add((v, d2)); st.append((v, d2))
    exp = defaultdict(set)
    for u, d in seen: exp[origin[u]].add(d)
    for x in proc_of: assert facts[x] == exp[x]
ifds({0: [], 1: [], 2: []}, {0: (0, 1)}, {0: (0, 2)}, {0: 0, 1: 0, 2: 0}, 0, lambda n, m, d: {d}, lambda c, d: {d}, lambda c, d: {d}, lambda c, d: {d})  # recursion terminates

# 9 escape analysis
e = escape_analysis([("new", "p", "A"), ("new", "q", "B"), ("store", "p", "f", "q"), ("copy", "g", "p"), ("new", "r", "C")], roots=["g"])
assert e == {"A", "B"}
e = escape_analysis([("new", "p", "A"), ("new", "q", "B"), ("store", "q", "f", "p"), ("load", "r", "q", "f"), ("copy", "ret", "r")], roots=["ret"])
assert e == {"A"}
for _ in range(2000):
    V = list("pqrs"); S = list("ABC")
    stmts = []
    for _ in range(random.randint(1, 8)):
        k = random.choice(["new", "copy", "store", "load"])
        if k == "new": stmts.append(("new", random.choice(V), random.choice(S)))
        if k == "copy": stmts.append(("copy", random.choice(V), random.choice(V)))
        if k == "store": stmts.append(("store", random.choice(V), "f", random.choice(V)))
        if k == "load": stmts.append(("load", random.choice(V), random.choice(V), "f"))
    roots = random.sample(V, random.randint(0, 2))
    esc = escape_analysis(stmts, roots)
    for _ in range(3):  # soundness against concrete executions
        env, heap, cntr = {}, {}, [0]
        for st in random.choices(stmts, k=12):
            if st[0] == "new": cntr[0] += 1; env[st[1]] = (st[2], cntr[0])
            elif st[0] == "copy" and st[2] in env: env[st[1]] = env[st[2]]
            elif st[0] == "store" and st[1] in env and st[3] in env: heap[env[st[1]], "f"] = env[st[3]]
            elif st[0] == "load" and st[2] in env and (env[st[2]], "f") in heap: env[st[1]] = heap[env[st[2]], "f"]
        reach_o = {env[r] for r in roots if r in env}; work = list(reach_o)
        while work:
            o = work.pop()
            if (o, "f") in heap and heap[o, "f"] not in reach_o: reach_o.add(heap[o, "f"]); work.append(heap[o, "f"])
        assert {o[0] for o in reach_o} <= esc

# 10 SSA liveness vs iterative liveness
for _ in range(3000):
    n = random.randint(1, 9)
    succ = [[] for _ in range(n)]
    for v in range(1, n): succ[random.randrange(v)].append(v)
    for _ in range(random.randint(0, 10) if n > 1 else 0):
        u, v = random.randrange(n), random.randrange(1, n)
        if v not in succ[u]: succ[u].append(v)
    preds = [[] for _ in range(n)]
    for u in range(n):
        for v in succ[u]: preds[v].append(u)
    idom = dominators(succ)
    def dom(a, b):
        while b != a and b != 0: b = idom[b]
        return b == a
    def_block, uses = {}, {}
    for v in range(random.randint(1, 4)):
        d = random.randrange(n); def_block[v] = d
        uses[v] = {b for b in range(n) if dom(d, b) and random.random() < .4}
    li = ssa_liveness(preds, def_block, uses)
    USE = [{v for v in uses if b in uses[v] and b != def_block[v]} for b in range(n)]
    DEF = [{v for v in def_block if def_block[v] == b} for b in range(n)]
    IN = [set() for _ in range(n)]; ch = True
    while ch:
        ch = False
        for b in range(n):
            out = set().union(*(IN[s] for s in succ[b])); i = USE[b] | (out - DEF[b])
            if i != IN[b]: IN[b] = i; ch = True
    for b in range(n): assert li[b] == IN[b]
print("all ok")
