import math
import random
from fractions import Fraction
from itertools import permutations, product

from templates import (
    count_orders,
    count_vowel_strings,
    find_derangement,
    get_permutation,
    num_of_ways,
    num_trees,
    ways_to_build_rooms,
    ways_to_fill_array,
)

MOD = 1_000_000_007
random.seed(1234)

Shape = tuple["Shape", "Shape"] | None


def bst_shape(order: tuple[int, ...] | list[int]) -> Shape:
    def build(xs: list[int]) -> Shape:
        if not xs:
            return None
        r = xs[0]
        return (build([x for x in xs if x < r]), build([x for x in xs if x > r]))

    return build(list(order))


def linear_extensions(parent: list[int]) -> int:
    """Count orders of 0..n-1 where every vertex comes after its parent (subset DP)."""
    n = len(parent)
    dp = [0] * (1 << n)
    dp[0] = 1
    for mask in range(1 << n):
        if not dp[mask]:
            continue
        for v in range(n):
            if not mask >> v & 1 and (parent[v] == -1 or mask >> parent[v] & 1):
                dp[mask | 1 << v] += dp[mask]
    return dp[-1]


def random_tree(n: int) -> list[int]:
    """Random parent array rooted at 0, with labels shuffled so parents can exceed children."""
    labels = [0] + random.sample(range(1, n), n - 1)
    par = [-1] * n
    for i in range(1, n):
        par[labels[i]] = labels[random.randrange(i)]
    return par


# 96: Catalan numbers
assert num_trees(1) == 1 and num_trees(3) == 5
assert num_trees(19) == 1767263190
cat = [1]
for m in range(25):
    cat.append(sum(cat[i] * cat[m - i] for i in range(m + 1)))
for n in range(1, 20):
    assert num_trees(n) == cat[n] == cat[n - 1] * 2 * (2 * n - 1) // (n + 1)
    assert cat[n] == math.comb(2 * n + 1, n) // (2 * n + 1)
for n in range(1, 8):
    assert len({bst_shape(p) for p in permutations(range(n))}) == num_trees(n)

# 60: factorial number system
assert get_permutation(3, 3) == "213"
assert get_permutation(4, 9) == "2314"
assert get_permutation(3, 1) == "123"
for n in range(1, 8):
    for k, p in enumerate(permutations(range(1, n + 1)), 1):
        assert get_permutation(n, k) == "".join(map(str, p))
assert get_permutation(9, math.factorial(9)) == "987654321"

# 1359: (2n)! / 2^n = prod i(2i - 1)
assert [count_orders(n) for n in (1, 2, 3)] == [1, 6, 90]
for n in range(1, 60):
    exact = math.prod(i * (2 * i - 1) for i in range(1, n + 1))
    assert exact == math.factorial(2 * n) // 2**n and math.factorial(2 * n) % 2**n == 0
    assert count_orders(n) == exact % MOD
for n in range(1, 5):
    good = 0
    for perm in permutations([(i, kind) for i in range(n) for kind in "PD"]):
        pos = {e: j for j, e in enumerate(perm)}
        good += all(pos[(i, "P")] < pos[(i, "D")] for i in range(n))
    assert good == count_orders(n)
# insertion count: 2i - 1 gaps, same gap or two gaps
for i in range(1, 50):
    assert (2 * i - 1) + math.comb(2 * i - 1, 2) == math.comb(2 * i, 2) == i * (2 * i - 1)

# 1641: stars and bars
assert [count_vowel_strings(n) for n in (1, 2, 33)] == [5, 15, 66045]
for n in range(1, 7):
    brute = sum(list(s) == sorted(s) for s in product("aeiou", repeat=n))
    assert brute == count_vowel_strings(n)
for n in range(1, 51):
    assert count_vowel_strings(n) == math.comb(n + 4, 4)
    assert ((n + 1) * (n + 2) * (n + 3) * (n + 4)) % 24 == 0
for m in range(1, 5):
    for n in range(6):
        brute = sum(sum(x) == n for x in product(range(n + 1), repeat=m))
        assert brute == math.comb(n + m - 1, m - 1)

# 1735: per-prime stars and bars
assert ways_to_fill_array([[2, 6], [5, 1], [73, 660]]) == [4, 1, 50734910]
assert ways_to_fill_array([[1, 1], [2, 2], [3, 3], [4, 4], [5, 5]]) == [1, 2, 3, 10, 5]
queries = [[n, k] for n in range(1, 5) for k in range(1, 37)]
expected = []
for n, k in queries:
    divs = [d for d in range(1, k + 1) if k % d == 0]
    expected.append(sum(math.prod(a) == k for a in product(divs, repeat=n)))
assert ways_to_fill_array(queries) == expected
assert max(math.floor(math.log2(k)) for k in range(1, 10**4 + 1)) == 13  # max exponent
big = [[random.randint(1, 10**4), random.randint(1, 10**4)] for _ in range(10**4)]
assert len(ways_to_fill_array(big)) == len(big)

# 1916: hook-length formula for trees
assert ways_to_build_rooms([-1, 0, 1]) == 1
assert ways_to_build_rooms([-1, 0, 0, 1, 2]) == 6
for _ in range(200):
    n = random.randint(1, 10)
    par = random_tree(n)
    assert ways_to_build_rooms(par) == linear_extensions(par) % MOD
n = 10**5
assert ways_to_build_rooms([-1] + list(range(n - 1))) == 1  # path
assert ways_to_build_rooms([-1] + [0] * (n - 1)) == math.factorial(n - 1) % MOD  # star
# path with parents larger than children: 0 <- n-1 <- n-2 <- ... <- 1
assert ways_to_build_rooms([-1, 2, 3, 4, 0]) == 1
assert ways_to_build_rooms([-1] + [i + 1 for i in range(1, n - 1)] + [0]) == 1

# 1569: same BST iff linear extension of the BST
assert num_of_ways([2, 1, 3]) == 1
assert num_of_ways([3, 4, 5, 1, 2]) == 5
assert num_of_ways([1, 2, 3]) == 0
for _ in range(60):
    n = random.randint(1, 7)
    nums = random.sample(range(1, n + 1), n)
    target = bst_shape(nums)
    brute = sum(bst_shape(p) == target for p in permutations(nums)) - 1
    assert num_of_ways(nums) == brute


def bst_recursive(nums: list[int]) -> int:
    if len(nums) <= 2:
        return 1
    lo = [x for x in nums if x < nums[0]]
    hi = [x for x in nums if x > nums[0]]
    return math.comb(len(lo) + len(hi), len(lo)) * bst_recursive(lo) * bst_recursive(hi)


for _ in range(50):
    n = random.randint(1, 60)
    nums = random.sample(range(1, n + 1), n)
    assert num_of_ways(nums) == (bst_recursive(nums) - 1) % MOD
assert num_of_ways(list(range(1, 1001))) == 0
assert num_of_ways(random.sample(range(1, 1001), 1000)) >= 0
assert num_of_ways([1]) == 0

# 634: derangements
assert find_derangement(3) == 2 and find_derangement(2) == 1 and find_derangement(1) == 0
d = [1, 0]
for i in range(2, 40):
    d.append((i - 1) * (d[-1] + d[-2]))
for i in range(1, 40):
    assert d[i] == i * d[i - 1] + (-1) ** i
    inc_exc = math.factorial(i) * sum(Fraction((-1) ** j, math.factorial(j)) for j in range(i + 1))
    assert inc_exc == d[i]
    assert find_derangement(i) == d[i] % MOD
for i in range(1, 19):
    assert round(math.factorial(i) / math.e) == d[i]
assert round(math.factorial(19) / math.e) != d[19]  # floating point gives out here
for n in range(1, 9):
    assert sum(all(p[j] != j for j in range(n)) for p in permutations(range(n))) == d[n]
assert 0 <= find_derangement(10**6) < MOD

print("ok")
