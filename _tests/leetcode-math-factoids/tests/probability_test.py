import itertools
import math
import random
from collections import Counter
from fractions import Fraction

import templates
from templates import (
    LinkedListRandomNode,
    ListNode,
    RandomPickIndex,
    RandomPointInCircle,
    ShuffleArray,
    nth_person_gets_nth_seat,
    rand10,
    soup_servings,
)

# chi-square critical values at p = 0.001, by degrees of freedom
CHI2_001 = {4: 18.47, 5: 20.52, 9: 27.88, 23: 49.73}


def chi2(counts: Counter, keys: list, total: int) -> float:
    e = total / len(keys)
    return sum((counts[k] - e) ** 2 / e for k in keys)


random.seed(12345)

# 470: uniform on 1..10, ~2.45 rand7 calls per rand10
calls = 0
real_rand7 = templates.rand7


def counting_rand7() -> int:
    global calls
    calls += 1
    return real_rand7()


templates.rand7 = counting_rand7
N = 200_000
c = Counter(rand10() for _ in range(N))
templates.rand7 = real_rand7
assert set(c) == set(range(1, 11)), c
assert chi2(c, list(range(1, 11)), N) < CHI2_001[9], c
assert abs(calls / N - 2.45) < 0.02, calls / N

# 382: reservoir over a linked list is uniform
vals = [10, 20, 30, 40, 50, 60]
head = None
for v in reversed(vals):
    head = ListNode(v, head)
rn = LinkedListRandomNode(head)
N = 60_000
c = Counter(rn.get_random() for _ in range(N))
assert chi2(c, vals, N) < CHI2_001[5], c
assert LinkedListRandomNode(ListNode(7)).get_random() == 7

# 398: uniform over matching indices only
nums = [1, 2, 3, 3, 3, 1, 3, 2, 3]
rp = RandomPickIndex(nums)
idx3 = [i for i, x in enumerate(nums) if x == 3]
N = 50_000
c = Counter(rp.pick(3) for _ in range(N))
assert set(c) == set(idx3), c
assert chi2(c, idx3, N) < CHI2_001[4], c
assert all(rp.pick(2) in (1, 7) for _ in range(100))
assert rp.pick(1) in (0, 5)

# 384: Fisher-Yates hits all 4! permutations uniformly; reset restores
orig = [1, 2, 3, 4]
sa = ShuffleArray(orig)
perms = list(itertools.permutations(orig))
N = 120_000
c = Counter(tuple(sa.shuffle()) for _ in range(N))
assert set(c) == set(perms), len(c)
assert chi2(c, perms, N) < CHI2_001[23], c
assert sa.reset() == orig and orig == [1, 2, 3, 4]
assert sorted(sa.shuffle()) == orig


# contrast: the naive swap-with-anything shuffle, enumerated exactly for n = 3
def naive_outcome(choices: tuple[int, ...]) -> tuple[int, ...]:
    a = [0, 1, 2]
    for i, j in enumerate(choices):
        a[i], a[j] = a[j], a[i]
    return tuple(a)


naive = Counter(naive_outcome(ch) for ch in itertools.product(range(3), repeat=3))
assert sum(naive.values()) == 27 and len(naive) == 6
assert sorted(naive.values()) == [4, 4, 4, 5, 5, 5], naive


# and Fisher-Yates enumerated exactly: each permutation exactly once out of 3! choice sequences
def fy_outcome(choices: tuple[int, ...]) -> tuple[int, ...]:
    a = [0, 1, 2]
    for i, j in zip((2, 1), choices):
        a[i], a[j] = a[j], a[i]
    return tuple(a)


fy = Counter(fy_outcome((j2, j1)) for j2 in range(3) for j1 in range(2))
assert len(fy) == 6 and set(fy.values()) == {1}


# Sattolo (j in 0..i-1) only gives the (n-1)! cyclic permutations
def sattolo_outcome(choices: tuple[int, ...]) -> tuple[int, ...]:
    a = [0, 1, 2, 3]
    for i, j in zip((3, 2, 1), choices):
        a[i], a[j] = a[j], a[i]
    return tuple(a)


sat = {sattolo_outcome((a, b, 0)) for a in range(3) for b in range(2)}
assert len(sat) == 6 and all(all(p[i] != i for i in range(4)) for p in sat)

# 478: uniform by area, all inside
R, X, Y = 2.0, 1.0, -3.0
pc = RandomPointInCircle(R, X, Y)
N = 100_000
pts = [pc.rand_point() for _ in range(N)]
d2 = [((px - X) ** 2 + (py - Y) ** 2) / R**2 for px, py in pts]
assert all(t <= 1 + 1e-12 for t in d2)
inner = sum(t <= 0.25 for t in d2) / N
assert abs(inner - 0.25) < 0.005, inner
# ten equal-area annuli
c = Counter(min(int(t * 10), 9) for t in d2)
assert chi2(c, list(range(10)), N) < CHI2_001[9], c
# five equal angular sectors
c = Counter(min(int((math.atan2(py - Y, px - X) + math.pi) / (2 * math.pi) * 5), 4) for px, py in pts)
assert chi2(c, list(range(5)), N) < CHI2_001[4], c
# without the sqrt, half the points land in the inner quarter of the area
naive_inner = sum(random.random() <= 0.5 for _ in range(N)) / N
assert abs(naive_inner - 0.5) < 0.01


# 1227: exact recurrence f(n) = 1/n + (1/n) sum_{k=2}^{n-1} f(n-k+1)
f: list[Fraction] = [Fraction(0), Fraction(1)]
for n in range(2, 80):
    f.append((1 + sum((f[n - k + 1] for k in range(2, n)), Fraction(0))) / n)
for n in range(1, 80):
    assert f[n] == Fraction(nth_person_gets_nth_seat(n)), (n, f[n])
assert nth_person_gets_nth_seat(10**5) == 0.5


def board(n: int) -> list[bool]:
    seat = [False] * (n + 1)
    got = [False] * (n + 1)
    first = random.randint(1, n)
    seat[first] = True
    got[1] = first == 1
    for p in range(2, n + 1):
        if not seat[p]:
            seat[p] = got[p] = True
        else:
            seat[random.choice([s for s in range(1, n + 1) if not seat[s]])] = True
    return got


n, T = 6, 40_000
hits = [0] * (n + 1)
for _ in range(T):
    for p, g in enumerate(board(n)):
        hits[p] += g
assert abs(hits[n] / T - 0.5) < 0.01
for k in range(2, n + 1):  # passenger k: (n-k+1)/(n-k+2)
    assert abs(hits[k] / T - (n - k + 1) / (n - k + 2)) < 0.01, (k, hits[k] / T)

# 808: exact bottom-up table, monotone, cutoff at 179 units (n >= 4451)
M = 400
P = [[0.0] * (M + 1) for _ in range(M + 1)]
for a in range(M + 1):
    for b in range(M + 1):
        if a == 0 or b == 0:
            P[a][b] = 0.0 if a > 0 else 1.0 if b > 0 else 0.5
        else:
            P[a][b] = 0.25 * sum(P[max(0, a - k)][max(0, b - 4 + k)] for k in range(1, 5))
diag = [P[m][m] for m in range(M + 1)]
assert all(diag[m] < diag[m + 1] for m in range(2, M)) and diag[1] == diag[2]
last_bad = max(m for m in range(M + 1) if 1 - diag[m] >= 1e-5)
assert last_bad == 178, last_bad
assert 1 - diag[178] > 1e-5 > 1 - diag[179]
assert abs(diag[178] - 0.9999894) < 1e-7
for n in list(range(0, 300)) + list(range(300, 4451, 37)) + [4425, 4426, 4450]:
    assert abs(soup_servings(n) - diag[(n + 24) // 25]) < 1e-12, n
for n in [4451, 4475, 4476, 4800, 9999, 10**9]:
    assert soup_servings(n) == 1.0
    assert abs(soup_servings(n) - diag[min(M, (n + 24) // 25)]) < 1e-5
assert soup_servings(0) == 0.5 and soup_servings(1) == 0.625 and soup_servings(50) == 0.625
assert abs(soup_servings(100) - 0.71875) < 1e-12

# 470 follow-up: recycle rejected entropy (1..49 keep 40; 1..9 x rand7 -> 1..63 keep 60; 1..3 x rand7 -> 1..21 keep 20)
from fractions import Fraction as _F
_e = (2 + _F(9, 49) * (1 + _F(3, 63))) / (1 - _F(9, 49) * _F(3, 63) * _F(1, 21))
assert abs(float(_e) - 2.193) < 5e-4
import math as _m
assert abs(_m.log(10) / _m.log(7) - 1.183) < 5e-4

print("ok")
