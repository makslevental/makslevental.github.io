import random
from collections import deque
from functools import reduce
from math import gcd, isqrt

from templates import (
    add_digits,
    bulb_switch,
    can_measure_water,
    consecutive_numbers_sum,
    is_good_array,
    num_squares,
    smallest_repunit_div_by_k,
)

random.seed(1)

# 279: DP reference, Legendre / Lagrange claims, answer(4n) == answer(n)
N = 10_000
dp = [0] + [5] * N
for i in range(1, N + 1):
    dp[i] = min(dp[i - j * j] for j in range(1, isqrt(i) + 1)) + 1
assert num_squares(12) == 3 and num_squares(13) == 2
for n in range(1, N + 1):
    assert num_squares(n) == dp[n], n
    m = n
    while m % 4 == 0:
        m //= 4
    assert (dp[n] == 4) == (m % 8 == 7), n
    assert dp[n] <= 4
    if 4 * n <= N:
        assert dp[4 * n] == dp[n]

# 279: Fermat two-square criterion
def two_sq_fermat(n: int) -> bool:
    p = 2
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        if p % 4 == 3 and e % 2:
            return False
        p += 1
    return not (n > 1 and n % 4 == 3)

for n in range(1, 3000):
    assert two_sq_fermat(n) == (dp[n] <= 2), n

# 365: BFS reference
def jug_bfs(x: int, y: int, t: int) -> bool:
    seen = {(0, 0)}
    q = deque([(0, 0)])
    while q:
        a, b = q.popleft()
        if a + b == t:
            return True
        p1 = min(a, y - b)
        p2 = min(b, x - a)
        for s in ((x, b), (a, y), (0, b), (a, 0), (a - p1, b + p1), (a + p2, b - p2)):
            if s not in seen:
                seen.add(s)
                q.append(s)
    return False

assert can_measure_water(3, 5, 4) and not can_measure_water(2, 6, 5) and can_measure_water(1, 2, 3)
assert not can_measure_water(3, 5, 9)
for x in range(1, 16):
    for y in range(1, 16):
        for t in range(1, x + y + 4):
            assert can_measure_water(x, y, t) == jug_bfs(x, y, t), (x, y, t)
for _ in range(30):
    x, y = random.randint(1, 1000), random.randint(1, 1000)
    t = random.randint(1, 1000)
    assert can_measure_water(x, y, t) == jug_bfs(x, y, t)

# 1250: bounded search over integer combinations
def good_brute(nums: list[int], bound: int = 12) -> bool:
    sums = {0}
    for a in nums:
        sums = {s + c * a for s in sums for c in range(-bound, bound + 1) if abs(s + c * a) <= 200}
    return 1 in sums

assert is_good_array([12, 5, 7, 23]) and is_good_array([29, 6, 10]) and not is_good_array([3, 6])
assert is_good_array([1])
for _ in range(1000):
    nums = [random.randint(1, 12) for _ in range(random.randint(1, 3))]
    assert is_good_array(nums) == good_brute(nums) == (reduce(gcd, nums) == 1), nums

# 829: brute force over (start, length) and the odd-divisor claim
def consec_brute(n: int) -> int:  # enumerate lengths k
    count, k = 0, 1
    while k * (k + 1) // 2 <= n:
        count += (n - k * (k - 1) // 2) % k == 0
        k += 1
    return count

def consec_very_brute(n: int) -> int:  # enumerate (start, length)
    return sum(1 for a in range(1, n + 1) for k in range(1, n + 1) if k * a + k * (k - 1) // 2 == n)

assert consecutive_numbers_sum(5) == 2 and consecutive_numbers_sum(9) == 3 and consecutive_numbers_sum(15) == 4
for n in range(1, 120):
    assert consec_very_brute(n) == consec_brute(n), n
for n in range(1, 5000):
    odd_divs = sum(1 for d in range(1, n + 1, 2) if n % d == 0)
    assert consecutive_numbers_sum(n) == consec_brute(n) == odd_divs, n
for _ in range(200):
    n = random.randint(1, 10**9)
    assert consecutive_numbers_sum(n) == consec_brute(n), n
for k in range(31):
    assert consecutive_numbers_sum(2**k) == 1

# 319: simulation, odd divisor count iff square
for n in range(0, 400):
    bulbs = [False] * (n + 1)
    for i in range(1, n + 1):
        for j in range(i, n + 1, i):
            bulbs[j] = not bulbs[j]
    assert bulb_switch(n) == sum(bulbs), n
for j in range(1, 3000):
    ndiv = sum(1 for d in range(1, j + 1) if j % d == 0)
    assert (ndiv % 2 == 1) == (isqrt(j) ** 2 == j)
assert bulb_switch(10**9) == 31622
assert all(int(n**0.5) == isqrt(n) for n in [random.randint(0, 2**31 - 1) for _ in range(10000)])

# 258: repeated digit sums
def digits_brute(n: int) -> int:
    while n >= 10:
        n = sum(map(int, str(n)))
    return n

assert add_digits(38) == 2 and add_digits(0) == 0
for n in list(range(0, 20000)) + [random.randint(0, 2**31 - 1) for _ in range(2000)] + [2**31 - 1]:
    assert add_digits(n) == digits_brute(n), n

# 1015: big-int repunits, -1 iff 2|k or 5|k, answer <= k, answer == ord_{9k}(10)
def repunit_brute(k: int) -> int:
    r = 0
    for n in range(1, 2 * k + 5):
        r = 10 * r + 1
        if r % k == 0:
            return n
    return -1

def order10(m: int) -> int:
    e, p = 1, 10 % m
    while p != 1:
        p = p * 10 % m
        e += 1
    return e

assert smallest_repunit_div_by_k(1) == 1 and smallest_repunit_div_by_k(2) == -1 and smallest_repunit_div_by_k(3) == 3
assert smallest_repunit_div_by_k(7) == 6 and smallest_repunit_div_by_k(17) == 16
for k in range(1, 600):
    ans = smallest_repunit_div_by_k(k)
    assert ans == repunit_brute(k), k
    assert (ans == -1) == (k % 2 == 0 or k % 5 == 0)
    assert ans <= k
    if ans != -1:
        assert ans == order10(9 * k), k
for k in [random.randint(1, 10**5) for _ in range(30)] + [99999, 10**5]:
    ans = smallest_repunit_div_by_k(k)
    assert (ans == -1) == (k % 2 == 0 or k % 5 == 0)
    if ans != -1:
        assert ans == order10(9 * k) and pow(10, ans, 9 * k) == 1

print("ok")
