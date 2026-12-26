import random
from functools import reduce
from operator import xor

from templates import decode_xored_permutation, find_maximum_xor, range_bitwise_and, single_number_iii

random.seed(0)
INT_MIN, INT_MAX = -(2**31), 2**31 - 1

# x & -x is the lowest set bit, including for negative Python ints
for x in [*range(1, 5000), *range(-5000, 0), INT_MIN, INT_MAX]:
    low = x & -x
    assert low > 0 and low & (low - 1) == 0 and x & low and x % (2 * low) == low % (2 * low)
    assert (x & (low - 1)) == 0

# 260
assert sorted(single_number_iii([1, 2, 1, 3, 2, 5])) == [3, 5]
assert sorted(single_number_iii([-1, 0])) == [-1, 0]
assert sorted(single_number_iii([0, 1])) == [0, 1]
assert sorted(single_number_iii([INT_MIN, 0, 1, 1])) == [INT_MIN, 0]
for _ in range(2000):
    vals = random.sample(range(-50, 50), random.randint(2, 20)) if random.random() < 0.5 else \
        random.sample(range(INT_MIN, INT_MAX + 1), random.randint(2, 20))
    a, b = vals[0], vals[1]
    nums = [a, b] + vals[2:] * 2
    random.shuffle(nums)
    assert sorted(single_number_iii(nums)) == sorted([a, b])


# 1734
def encode(perm: list[int]) -> list[int]:
    return [perm[i] ^ perm[i + 1] for i in range(len(perm) - 1)]


assert decode_xored_permutation([3, 1]) == [1, 2, 3]
assert decode_xored_permutation([6, 5, 4, 6]) == [2, 4, 1, 5, 3]
for _ in range(500):
    n = random.choice([3, 5, 7, 9, 11, 101, 999, 2 * random.randrange(1, 5000) + 1])
    perm = random.sample(range(1, n + 1), n)
    assert decode_xored_permutation(encode(perm)) == perm
decode_xored_permutation(encode(random.sample(range(1, 99_999 + 1), 99_999)))


# even n: ambiguous exactly when {1..n} is closed under XOR by some c != 0, i.e. n = 2^k - 2 (n < 200)
def ambiguous(n: int) -> bool:
    s = set(range(1, n + 1))
    return any({x ^ c for x in s} == s for c in range(1, 512))


assert [n for n in range(2, 200, 2) if ambiguous(n)] == [2, 6, 14, 30, 62, 126]
assert encode([1, 2]) == encode([2, 1]) == [3]
assert not any(ambiguous(n) for n in range(1, 200, 2))
# XOR 1..n closed form
for n in range(1, 1000):
    assert reduce(xor, range(1, n + 1)) == [n, 1, n + 1, 0][n % 4]

# 201
assert range_bitwise_and(5, 7) == 4
assert range_bitwise_and(0, 0) == 0
assert range_bitwise_and(1, INT_MAX) == 0
for left in range(300):
    acc = left
    for right in range(left, 300):
        acc &= right
        assert range_bitwise_and(left, right) == acc
for _ in range(2000):
    left = random.randrange(INT_MAX + 1)
    right = min(INT_MAX, left + random.randrange(1 << random.randrange(1, 32)))
    r = right
    while r > left:
        r &= r - 1
    assert range_bitwise_and(left, right) == r
assert range_bitwise_and(INT_MAX, INT_MAX) == INT_MAX
assert range_bitwise_and(2**30 - 1, 2**30) == 0

# 421
assert find_maximum_xor([3, 10, 5, 25, 2, 8]) == 28
assert find_maximum_xor([14, 70, 53, 83, 49, 91, 36, 80, 92, 51, 66, 70]) == 127
assert find_maximum_xor([7]) == 0
for _ in range(500):
    hi = random.choice([4, 100, 1 << 16, INT_MAX])
    nums = [random.randint(0, hi) for _ in range(random.randint(1, 40))]
    assert find_maximum_xor(nums) == max(a ^ b for a in nums for b in nums)
assert find_maximum_xor([0, INT_MAX]) == INT_MAX
big = [random.randint(0, INT_MAX) for _ in range(20_000)]
find_maximum_xor(big)

print("ok")
