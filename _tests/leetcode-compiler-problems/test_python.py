"""Tests the post's solutions against brute-force references computed straight from the definitions."""
import random
import string
from itertools import chain

from templates import immediate_dominators, live_variables, loop_nesting_depth, place_phis, recursive_function_groups

random.seed(2026)


def reach(n, edges, src, banned=None):
    g = [[] for _ in range(n)]
    for u, v in edges:
        g[u].append(v)
    if src == banned:
        return set()
    seen, st = {src}, [src]
    while st:
        u = st.pop()
        for v in g[u]:
            if v != banned and v not in seen:
                seen.add(v)
                st.append(v)
    return seen


def ref_dom(n, edges):  # dom[v] = {d : removing d makes v unreachable} plus v itself
    return [{d for d in range(n) if d == v or v not in reach(n, edges, 0, banned=d)} for v in range(n)]


def ref_idom(n, edges):
    dom = ref_dom(n, edges)
    out = []
    for v in range(n):
        strict = dom[v] - {v}
        out.append(-1 if not strict else next(d for d in strict if strict <= dom[d]))
    return out


def ref_depth(n, edges):
    dom = ref_dom(n, edges)
    preds = [[] for _ in range(n)]
    for u, v in edges:
        preds[v].append(u)
    loops = {}
    for u, h in edges:
        if h in dom[u]:
            body = loops.setdefault(h, {h})
            st = [u]
            while st:
                x = st.pop()
                if x not in body:
                    body.add(x)
                    st.extend(preds[x])
    return [sum(v in b for b in loops.values()) for v in range(n)]


def ref_phis(n, edges, defsites):
    dom = ref_dom(n, edges)
    df = [set() for _ in range(n)]
    for u, v in edges:
        for x in range(n):
            if x in dom[u] and not (x in dom[v] and x != v):
                df[x].add(v)
    out = []
    for sites in defsites:
        res, work = set(), list(sites)
        while work:
            b = work.pop()
            for y in df[b]:
                if y not in res:
                    res.add(y)
                    work.append(y)
        out.append(sorted(res))
    return out


def ref_live(blocks, succ):  # live at block start iff some path reads it before writing it
    m = len(blocks)

    def live_at(b, x):
        seen, st = set(), [b]
        while st:
            c = st.pop()
            if c in seen:
                continue
            seen.add(c)
            killed = False
            for stmt in blocks[c]:
                if x in stmt[1:]:
                    return True
                if stmt[0] == x:
                    killed = True
                    break
            if not killed:
                st.extend(succ[c])
        return False

    names = sorted({x for blk in blocks for stmt in blk for x in stmt if x})
    return [[x for x in names if live_at(b, x)] for b in range(m)]


def ref_groups(n, calls):
    r = [reach(n, calls, s) for s in range(n)]
    selfcall = {u for u, v in calls if u == v}
    groups = set()
    for s in range(n):
        comp = frozenset(t for t in range(n) if t in r[s] and s in r[t])
        if len(comp) > 1 or s in selfcall:
            groups.add(tuple(sorted(comp)))
    return [list(g) for g in sorted(groups)]


def random_cfg(n):  # every node reachable from 0; random extra edges, including back edges and self-loops
    edges = [[random.randrange(v), v] for v in range(1, n)]
    for _ in range(random.randint(0, 2 * n)):
        edges.append([random.randrange(n), random.randrange(n)])
    random.shuffle(edges)
    return edges


# the post's examples
E1 = [[0, 1], [1, 2], [1, 3], [2, 4], [3, 4], [4, 1], [4, 5]]
assert immediate_dominators(6, E1) == [-1, 0, 1, 1, 1, 4]
assert loop_nesting_depth(6, [[0, 1], [1, 2], [2, 3], [3, 2], [3, 4], [4, 1], [4, 5]]) == [0, 1, 2, 2, 1, 0]
assert loop_nesting_depth(4, [[0, 1], [0, 2], [1, 2], [2, 1], [2, 3]]) == [0, 0, 0, 0]
B = [[["a"], ["b"]], [["c", "a", "b"], ["a", "c"]], [["b", "b"]], [["", "c"]]]
assert live_variables(B, [[1], [2], [1, 3], []]) == [[], ["a", "b"], ["a", "b", "c"], ["c"]]
assert place_phis(6, E1, [[0, 2], [5], [2, 3]]) == [[1, 4], [], [1, 4]]
assert recursive_function_groups(6, [[0, 1], [1, 2], [2, 1], [2, 3], [3, 3], [4, 5], [5, 0]]) == [[1, 2], [3]]
assert immediate_dominators(1, []) == [-1] and immediate_dominators(1, [[0, 0]]) == [-1]

# random CFGs against the definitions
for _ in range(1500):
    n = random.randint(1, 9)
    edges = random_cfg(n)
    assert immediate_dominators(n, edges) == ref_idom(n, edges), (n, edges)
    assert loop_nesting_depth(n, edges) == ref_depth(n, edges), (n, edges)
    defs = [random.sample(range(n), random.randint(1, n)) for _ in range(3)]
    assert place_phis(n, edges, defs) == ref_phis(n, edges, defs), (n, edges, defs)

for _ in range(1500):
    m = random.randint(1, 7)
    names = string.ascii_lowercase[: random.randint(1, 4)]
    blocks = [[[random.choice(names + " ").strip()] + random.sample(names, random.randint(0, min(2, len(names))))
               for _ in range(random.randint(0, 3))] for _ in range(m)]
    succ = [random.sample(range(m), random.randint(0, min(2, m))) for _ in range(m)]
    assert live_variables(blocks, succ) == ref_live(blocks, succ), (blocks, succ)

for _ in range(1500):
    n = random.randint(1, 9)
    calls = [[random.randrange(n), random.randrange(n)] for _ in range(random.randint(0, 2 * n))]
    assert recursive_function_groups(n, calls) == ref_groups(n, calls), (n, calls)

# no recursion-depth or quadratic blowups at the stated limits
n = 10**4
chain_edges = [[i, i + 1] for i in range(n - 1)] + [[n - 1, 0]]
assert immediate_dominators(n, chain_edges) == [-1] + list(range(n - 1))
assert loop_nesting_depth(n, chain_edges) == [1] * n
assert recursive_function_groups(10**5, [[i, i + 1] for i in range(10**5 - 1)] + [[10**5 - 1, 0]]) == [list(range(10**5))]
print("ok")
