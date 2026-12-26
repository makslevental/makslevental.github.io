import math
import random
import sys

from templates import (
    Fancy,
    is_power_of_four,
    is_power_of_three,
    nth_magical_number,
    nth_ugly_number,
    super_pow,
    trailing_zeroes,
)

sys.set_int_max_str_digits(0)
rng = random.Random(1234)
INT_MIN, INT_MAX = -(2**31), 2**31 - 1

# ---- 326 / 342
assert 3**19 == 1162261467 and 3**19 <= INT_MAX < 3**20 == 3486784401
assert 4**15 == 1073741824
pow3 = {3**k for k in range(20)}
pow4 = {4**k for k in range(16)}
probes = set(range(-1000, 200_000)) | {INT_MIN, INT_MAX}
for p in pow3 | pow4 | {2**k for k in range(31)}:
    probes |= {p - 1, p, p + 1, -p}
probes |= {rng.randint(INT_MIN, INT_MAX) for _ in range(100_000)}
for n in probes:
    if INT_MIN <= n <= INT_MAX:
        assert is_power_of_three(n) == (n in pow3), n
        assert is_power_of_four(n) == (n in pow4), n
assert is_power_of_three(27) and not is_power_of_three(0) and not is_power_of_three(-1)
assert is_power_of_four(16) and not is_power_of_four(5) and is_power_of_four(1)
# claim: 1162261467 % -3 == 0, so the n > 0 guard is needed
assert 1162261467 % -3 == 0
# claim: the 4**15 divisor trick wrongly accepts 2, 8, 32
assert all(4**15 % n == 0 for n in (2, 8, 32))
# claim: the log trick fails at 243
assert math.log(243) / math.log(3) == 4.999999999999999
# claim: mod-3 residues of powers of two alternate 1, 2
assert all(pow(2, k) % 3 == (1 if k % 2 == 0 else 2) for k in range(64))
# claim: the 0x55555555 mask version agrees
for n in range(1, 1 << 16):
    assert (n & (n - 1) == 0 and n & 0x55555555 != 0) == (n in pow4)

# ---- 172
assert trailing_zeroes(3) == 0 and trailing_zeroes(5) == 1 and trailing_zeroes(0) == 0
f = 1
for n in range(0, 1501):
    if n:
        f *= n
    s = str(f)
    assert trailing_zeroes(n) == len(s) - len(s.rstrip("0")), n
assert trailing_zeroes(25) == 6
assert len(str(math.factorial(10**4))) == 35660


def vp(x: int, p: int) -> int:
    k = 0
    while x % p == 0:
        x //= p
        k += 1
    return k


for p in (2, 3, 5, 7):  # Legendre's formula, and v2 >= v5
    tot = 0
    for n in range(1, 2000):
        tot += vp(n, p)
        assert tot == sum(n // p**i for i in range(1, 20)), (n, p)
for n in range(1, 2000):
    assert sum(n // 2**i for i in range(1, 20)) >= sum(n // 5**i for i in range(1, 20))
for n in [rng.randint(0, 10**9) for _ in range(1000)] + [INT_MAX]:
    assert trailing_zeroes(n) == sum(n // 5**i for i in range(1, 20))
# claim (793): each value of v5(n!) is hit by exactly 0 or 5 values of n
from collections import Counter

hits = Counter(trailing_zeroes(n) for n in range(0, 100_000))
top = trailing_zeroes(100_000 - 1)
assert all(hits[z] in (0, 5) for z in range(top))

# ---- 1201
assert nth_ugly_number(3, 2, 3, 5) == 4
assert nth_ugly_number(4, 2, 3, 4) == 6
assert nth_ugly_number(5, 2, 11, 13) == 10
assert nth_ugly_number(1000000000, 2, 217983653, 336916467) == 1999999984


def ugly_brute(n: int, a: int, b: int, c: int) -> int:
    x = 0
    while n:
        x += 1
        if x % a == 0 or x % b == 0 or x % c == 0:
            n -= 1
    return x


for a in range(1, 9):
    for b in range(1, 9):
        for c in range(1, 9):
            for n in (1, 2, 5, 13, 30):
                assert nth_ugly_number(n, a, b, c) == ugly_brute(n, a, b, c)
for _ in range(300):
    a, b, c = (rng.randint(1, 60) for _ in range(3))
    n = rng.randint(1, 300)
    assert nth_ugly_number(n, a, b, c) == ugly_brute(n, a, b, c)
# claim: ab != lcm(a, b) matters (a = 2, b = 4)
assert math.lcm(2, 4) == 4 != 8

# ---- 878
assert nth_magical_number(1, 2, 3) == 2
assert nth_magical_number(4, 2, 3) == 6
assert nth_magical_number(5, 2, 4) == 10
assert nth_magical_number(3, 6, 4) == 8


def magical_brute(n: int, a: int, b: int) -> int:
    x = 0
    while n:
        x += 1
        if x % a == 0 or x % b == 0:
            n -= 1
    return x


def magical_closed(n: int, a: int, b: int) -> int:
    L = math.lcm(a, b)
    M = L // a + L // b - 1
    q, r = divmod(n - 1, M)
    inblock = sorted({k * a for k in range(1, L // a + 1)} | {k * b for k in range(1, L // b + 1)})
    return q * L + inblock[r]


for a in range(1, 15):
    for b in range(1, 15):
        for n in range(1, 40):
            want = magical_brute(n, a, b)
            assert nth_magical_number(n, a, b) == want % (10**9 + 7)
            assert magical_closed(n, a, b) == want
for _ in range(200):
    a, b, n = rng.randint(1, 40000), rng.randint(1, 40000), rng.randint(1, 10**9)
    assert nth_magical_number(n, a, b) == magical_closed(n, a, b) % (10**9 + 7)
assert math.lcm(39999, 40000) == 1599960000

# ---- 1622
FMOD = 10**9 + 7
assert math.isqrt(FMOD) < 31623 and all(FMOD % d for d in range(2, 31623))  # 10**9 + 7 is prime
assert pow(2, FMOD - 1, FMOD) == 1 and pow(3, FMOD - 1, FMOD) == 1
for a in (1, 2, 99, 100, 12345, FMOD - 1):
    assert a * pow(a, FMOD - 2, FMOD) % FMOD == 1 == a * pow(a, -1, FMOD) % FMOD

fz = Fancy()
out: list[int | None] = []
for op, arg in [("append", 2), ("add_all", 3), ("append", 7), ("mult_all", 2), ("get_index", 0),
                ("add_all", 3), ("append", 10), ("mult_all", 2), ("get_index", 0),
                ("get_index", 1), ("get_index", 2)]:
    out.append(getattr(fz, op)(arg))
assert out == [None, None, None, None, 10, None, None, None, 26, 34, 20]

for trial in range(200):
    fz, naive = Fancy(), list[int]()
    for _ in range(rng.randint(1, 300)):
        op = rng.randrange(4)
        if op == 0:
            v = rng.randint(1, 100)
            fz.append(v)
            naive.append(v)
        elif op == 1:
            v = rng.randint(1, 100)
            fz.add_all(v)
            naive = [(x + v) % FMOD for x in naive]
        elif op == 2:
            v = rng.randint(1, 100)
            fz.mult_all(v)
            naive = [x * v % FMOD for x in naive]
        else:
            i = rng.randint(0, len(naive) + 1)
            assert fz.get_index(i) == (naive[i] if i < len(naive) else -1)

# ---- 372
assert super_pow(2, [3]) == 8
assert super_pow(2, [1, 0]) == 1024
assert super_pow(1, [4, 3, 3, 8, 5, 2]) == 1
assert super_pow(2147483647, [2, 0, 0]) == 1198
assert super_pow(5, [0]) == 1
for _ in range(2000):
    a = rng.choice([rng.randint(1, INT_MAX), rng.randint(1, 3000), 7 * rng.randint(1, 1000)])
    digits = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(rng.randint(0, 60))]
    assert super_pow(a, digits) == pow(a, int("".join(map(str, digits))), 1337)
big = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(1999)]
assert super_pow(INT_MAX, big) == pow(INT_MAX, int("".join(map(str, big))), 1337)
# claims: 1337 = 7 * 191, phi = 1140, lambda = 570, naive Euler fails, the shifted version works
assert 7 * 191 == 1337 and math.lcm(6, 190) == 570
assert sum(math.gcd(k, 1337) == 1 for k in range(1, 1337)) == 1140
assert pow(7, 1140, 1337) != 1
for a in range(1337):
    pa = [pow(a, b, 1337) for b in range(0, 2400)]
    for b in range(1, 2400):
        assert pa[b] == pa[(b - 1) % 1140 + 1] == pa[(b - 1) % 570 + 1]
    if math.gcd(a, 1337) == 1:
        assert pa[570] == 1
print("ok")
