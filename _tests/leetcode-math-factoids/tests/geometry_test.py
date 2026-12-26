import math
import random
from collections.abc import Callable

from templates import get_min_dist_sum, num_points, outer_trees, visible_points

rng = random.Random(1234)
Pt = tuple[int, int]


def cross(o: Pt, a: Pt, b: Pt) -> int:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def rand_points(n: int, lo: int, hi: int) -> list[list[int]]:
    n = min(n, (hi - lo + 1) ** 2)
    seen: set[Pt] = set()
    while len(seen) < n:
        seen.add((rng.randint(lo, hi), rng.randint(lo, hi)))
    out = [list(p) for p in seen]
    rng.shuffle(out)
    return out


# ---------- 587: a point is on the hull boundary iff it lies on a supporting line through two points
def brute_hull(trees: list[list[int]]) -> set[Pt]:
    pts = [(x, y) for x, y in trees]
    if len(pts) == 1:
        return set(pts)
    out: set[Pt] = set()
    for a in pts:
        for b in pts:
            if a == b:
                continue
            cs = [cross(a, b, q) for q in pts]
            if all(c >= 0 for c in cs):
                out |= {q for q, c in zip(pts, cs) if c == 0}
    return out


def check_hull(trees: list[list[int]]) -> None:
    got = outer_trees([t[:] for t in trees])
    s = {(x, y) for x, y in got}
    assert len(s) == len(got), ("duplicates", trees, got)
    assert s == brute_hull(trees), (trees, got)


check_hull([[1, 1], [2, 2], [2, 0], [2, 4], [3, 3], [4, 2]])
assert {tuple(p) for p in outer_trees([[1, 1], [2, 2], [2, 0], [2, 4], [3, 3], [4, 2]])} == {
    (1, 1), (2, 0), (3, 3), (2, 4), (4, 2)
}
assert {tuple(p) for p in outer_trees([[1, 2], [2, 2], [4, 2]])} == {(1, 2), (2, 2), (4, 2)}
for case in ([[0, 0]], [[0, 0], [1, 1]], [[0, 0], [0, 1], [0, 2], [0, 3]], [[0, 0], [1, 1], [2, 2], [3, 3]],
             [[0, 0], [0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1], [2, 2], [1, 1]]):
    check_hull(case)
for _ in range(400):
    k = rng.randint(1, 5)
    check_hull(rand_points(rng.randint(1, 20), 0, k))
for _ in range(100):  # collinear: random line through the grid
    dx, dy = rng.choice([(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 3)])
    ts = rng.sample(range(0, 10), rng.randint(1, 8))
    check_hull([[20 + t * dx, 20 + t * dy] for t in ts])
big = rand_points(3000, 0, 100)
full = [[x, y] for x in range(101) for y in range(30)]  # 3030 points: hull = the rectangle's border
assert {(x, y) for x, y in outer_trees(full)} == {(x, y) for x, y in full if x in (0, 100) or y in (0, 29)}
outer_trees(big)


# ---------- 1515: nested ternary search (min over y of a convex f is convex in x)
def f_sum(pts: list[list[int]], x: float, y: float) -> float:
    return sum(math.hypot(a - x, b - y) for a, b in pts)


def ternary(g: Callable[[float], float], lo: float, hi: float, it: int) -> float:
    for _ in range(it):
        m1, m2 = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if g(m1) < g(m2):
            hi = m2
        else:
            lo = m1
    return float(g((lo + hi) / 2))


def brute_median(pts: list[list[int]]) -> float:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    ylo, yhi = min(ys), max(ys)

    def inner(x: float) -> float:
        return ternary(lambda y: f_sum(pts, x, y), ylo, yhi + 1e-9, 60)

    return ternary(inner, min(xs), max(xs) + 1e-9, 60)


def check_median(pts: list[list[int]]) -> None:
    got = get_min_dist_sum(pts)
    want = brute_median(pts)
    assert abs(got - want) < 1e-5, (pts, got, want)


assert abs(get_min_dist_sum([[0, 1], [1, 0], [1, 2], [2, 1]]) - 4.0) < 1e-5
assert abs(get_min_dist_sum([[1, 1], [3, 3]]) - 2.82843) < 1e-5
for case in (
    [[5, 5]],
    [[5, 5], [5, 5], [5, 5]],
    [[0, 0], [10, 0], [20, 0], [40, 0]],  # collinear: flat between the middle two
    [[0, 0], [10, 0], [5, 1]],  # obtuse triangle (angle > 120°): median is the vertex (5, 1)
    [[9, 1], [12, 1], [12, 2], [12, 0], [0, 1]],  # centroid is a data point that is NOT the median
    [[1, 1], [2, 1], [0, 1], [1, 2], [1, 0]],  # centroid is a data point that IS the median
    [[3, 3]] * 5 + [[0, 0], [100, 100], [0, 100]],  # heavy duplicate wins
    [[0, 0], [0, 0], [10, 0], [0, 10]],
):
    check_median(case)
for _ in range(150):
    k = rng.choice([3, 10, 100])
    pts = [[rng.randint(0, k), rng.randint(0, k)] for _ in range(rng.randint(1, 8))]
    if rng.random() < 0.3:
        pts += [pts[0]] * rng.randint(1, 4)
    check_median(pts)
get_min_dist_sum([[rng.randint(0, 100), rng.randint(0, 100)] for _ in range(50)])


# ---------- 1453: grid of centers, sandwich brute(r) <= answer <= brute(r + delta)
def brute_darts(darts: list[list[int]], r: int) -> tuple[int, int]:
    h, delta = 0.1, 0.075  # a disk of radius delta always contains a grid point
    xs = [p[0] for p in darts]
    ys = [p[1] for p in darts]
    lo_x, lo_y = min(xs) - r - 1, min(ys) - r - 1
    nx = int((max(xs) + r + 1 - lo_x) / h) + 1
    ny = int((max(ys) + r + 1 - lo_y) / h) + 1
    tight = loose = 0
    for i in range(nx):
        cx = lo_x + i * h
        for j in range(ny):
            cy = lo_y + j * h
            ds = [math.hypot(x - cx, y - cy) for x, y in darts]
            tight = max(tight, sum(d <= r for d in ds))
            loose = max(loose, sum(d <= r + delta for d in ds))
    return tight, loose


assert num_points([[-2, 0], [2, 0], [0, 2], [0, -2]], 2) == 4
assert num_points([[-3, 0], [3, 0], [2, 6], [5, 4], [0, 9], [7, 8]], 5) == 5
assert num_points([[0, 0]], 1) == 1
assert num_points([[0, 0], [10, 0]], 1) == 1
assert num_points([[0, 0], [2, 0]], 1) == 2  # only the one tangent circle works
assert num_points([[0, 0], [1, 0], [2, 0], [3, 0]], 1) == 3
for _ in range(80):
    darts = rand_points(rng.randint(1, 8), 0, 5)
    r = rng.randint(1, 3)
    got = num_points(darts, r)
    tight, loose = brute_darts(darts, r)
    assert tight <= got <= loose, (darts, r, got, tight, loose)
big_d = rand_points(100, -10_000, 10_000)
assert num_points(big_d, 5000) >= 1


# ---------- 1610: try each point's direction as the start of the window
def brute_visible(points: list[list[int]], angle: int, location: list[int]) -> int:
    lx, ly = location
    vs = [(x - lx, y - ly) for x, y in points if (x, y) != (lx, ly)]
    here = len(points) - len(vs)
    best = 0
    for sx, sy in vs:
        cnt = 0
        for qx, qy in vs:
            ccw = math.degrees(math.atan2(sx * qy - sy * qx, sx * qx + sy * qy)) % 360
            cnt += ccw <= angle + 1e-9
        best = max(best, cnt)
    return here + best


assert visible_points([[2, 1], [2, 2], [3, 3]], 90, [1, 1]) == 3
assert visible_points([[2, 1], [2, 2], [3, 4], [1, 1]], 90, [1, 1]) == 4
assert visible_points([[1, 0], [2, 1]], 13, [1, 1]) == 1
assert visible_points([[1, 1], [1, 1]], 0, [1, 1]) == 2
assert visible_points([[0, 1], [0, -1]], 0, [0, 0]) == 1
assert visible_points([[-1, 1], [-1, -1]], 90, [0, 0]) == 2  # wraps past 180°
assert visible_points([[1, 0], [-1, 0]], 180, [0, 0]) == 2
assert visible_points([[1, 0], [1, 1]], 45, [0, 0]) == 2  # boundary is inclusive
for _ in range(400):
    pts = [[rng.randint(0, 6), rng.randint(0, 6)] for _ in range(rng.randint(1, 15))]
    loc = [rng.randint(0, 6), rng.randint(0, 6)]
    ang = rng.choice([0, 45, 90, 180, 270, 359, rng.randint(0, 359)])
    assert visible_points(pts, ang, loc) == brute_visible(pts, ang, loc), (pts, ang, loc)
visible_points([[rng.randint(0, 100), rng.randint(0, 100)] for _ in range(100_000)], 37, [50, 50])

# 1515 aside: closed forms for 3 and 4 points
import math as _gm, random as _gr
_gr.seed(1515)
def _f(pts, q): return sum(_gm.dist(q, a) for a in pts)
def _cross(o, a, b): return (a[0]-o[0])*(b[1]-o[1]) - (a[1]-o[1])*(b[0]-o[0])
def _angle(at, u, v):
    a = (u[0]-at[0], u[1]-at[1]); b = (v[0]-at[0], v[1]-at[1])
    return _gm.degrees(_gm.acos(max(-1.0, min(1.0, (a[0]*b[0]+a[1]*b[1]) / (_gm.hypot(*a)*_gm.hypot(*b))))))
def _line_meet(p1, p2, p3, p4):  # intersection of lines p1p2 and p3p4
    d = (p1[0]-p2[0])*(p3[1]-p4[1]) - (p1[1]-p2[1])*(p3[0]-p4[0])
    t = ((p1[0]-p3[0])*(p3[1]-p4[1]) - (p1[1]-p3[1])*(p3[0]-p4[0])) / d
    return (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]))
def _apex(a, b, c):  # apex of the equilateral triangle on side ab, on the far side from c
    for s in (1, -1):
        m = ((a[0]+b[0])/2 + s*_gm.sqrt(3)/2*(a[1]-b[1]), (a[1]+b[1])/2 + s*_gm.sqrt(3)/2*(b[0]-a[0]))
        if _cross(a, b, m) * _cross(a, b, c) < 0: return m
    raise AssertionError
n3 = n4c = n4i = 0
while n3 < 300 or n4c < 200 or n4i < 200:
    k = _gr.choice((3, 4)); pts = [(float(_gr.randint(0, 30)), float(_gr.randint(0, 30))) for _ in range(k)]
    if any(_cross(a, b, c) == 0 for a in pts for b in pts for c in pts if len({a, b, c}) == 3) or len(set(pts)) < k: continue
    got = get_min_dist_sum([[int(x), int(y)] for x, y in pts])
    if k == 3:
        a, b, c = pts; angs = [_angle(a, b, c), _angle(b, a, c), _angle(c, a, b)]
        if max(angs) >= 120: q = pts[angs.index(max(angs))]
        else: q = _line_meet(c, _apex(a, b, c), a, _apex(b, c, a))  # Torricelli construction
        if max(angs) < 120: assert all(abs(_angle(q, u, v) - 120) < 1e-6 for u, v in ((a, b), (b, c), (a, c)))
        assert abs(got - _f(pts, q)) < 1e-5; n3 += 1
    else:
        inside = [j for j in range(4) if all(_cross(*[pts[t] for t in tri]) * _cross(pts[tri[0]], pts[tri[1]], pts[j]) > 0
                  for tri in [[o for o in range(4) if o != j][r:] + [o for o in range(4) if o != j][:r] for r in range(3)])]
        if inside: q = pts[inside[0]]; n4i += 1
        else:
            hull = sorted(pts, key=lambda t: _gm.atan2(t[1]-sum(y for _, y in pts)/4, t[0]-sum(x for x, _ in pts)/4))
            q = _line_meet(hull[0], hull[2], hull[1], hull[3]); n4c += 1
        assert abs(got - _f(pts, q)) < 1e-5, (pts, got, _f(pts, q))

print("ok")
