import datetime
import random
from collections import Counter

from templates import (
    TreeNode,
    day_of_the_week,
    longest_palindrome,
    longest_prefix,
    longest_prefix_pi,
    majority_element,
    majority_element_ii,
    recover_tree,
    repeated_substring_pattern,
    repeated_substring_pattern_kmp,
)

rng = random.Random(1234)

# 169
assert majority_element([3, 2, 3]) == 3
assert majority_element([2, 2, 1, 1, 1, 2, 2]) == 2
for _ in range(3000):
    n = rng.randint(1, 30)
    m = rng.randint(-5, 5)
    k = n // 2 + 1 + rng.randint(0, n - n // 2 - 1)
    nums = [m] * k + [rng.randint(-5, 5) for _ in range(n - k)]
    rng.shuffle(nums)
    assert majority_element(nums) == Counter(nums).most_common(1)[0][0], nums

# 229
assert majority_element_ii([3, 2, 3]) == [3]
assert majority_element_ii([1]) == [1]
assert sorted(majority_element_ii([1, 2])) == [1, 2]
for _ in range(5000):
    n = rng.randint(1, 20)
    nums = [rng.choice([0, 1, 2, rng.randint(-3, 5)]) for _ in range(n)]
    want = sorted(x for x, c in Counter(nums).items() if c > n // 3)
    got = majority_element_ii(nums)
    assert sorted(got) == want and len(got) == len(set(got)), (nums, got)


# 459
def brute_repeated(s: str) -> bool:
    n = len(s)
    return any(n % d == 0 and s[:d] * (n // d) == s for d in range(1, n))


for s, want in [("abab", True), ("aba", False), ("abcabcabcabc", True), ("a", False), ("aa", True)]:
    assert repeated_substring_pattern(s) == want and repeated_substring_pattern_kmp(s) == want
for _ in range(5000):
    if rng.random() < 0.5:
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 16)))
    else:
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 4))) * rng.randint(1, 5)
    want = brute_repeated(s)
    assert repeated_substring_pattern(s) == want, s
    assert repeated_substring_pattern_kmp(s) == want, s


# 1392
def brute_border(s: str) -> str:
    return next(s[:k] for k in range(len(s) - 1, -1, -1) if s[:k] == s[len(s) - k:])


assert longest_prefix("level") == "l"
assert longest_prefix("ababab") == "abab"
for _ in range(3000):
    s = "".join(rng.choice("ab" if rng.random() < 0.7 else "abc") for _ in range(rng.randint(1, 25)))
    assert longest_prefix(s) == brute_border(s), s
    pi = longest_prefix_pi(s)
    assert all(pi[i] == len(brute_border(s[: i + 1])) for i in range(len(s)))
assert longest_prefix("a" * 100000) == "a" * 99999


# 5
def brute_palindrome_len(s: str) -> int:
    return max(j - i for i in range(len(s)) for j in range(i + 1, len(s) + 1) if s[i:j] == s[i:j][::-1])


assert longest_palindrome("babad") in ("bab", "aba")
assert longest_palindrome("cbbd") == "bb"
assert longest_palindrome("a") == "a"
for _ in range(3000):
    s = "".join(rng.choice("ab" if rng.random() < 0.7 else "abc") for _ in range(rng.randint(1, 20)))
    got = longest_palindrome(s)
    assert got == got[::-1] and got in s and len(got) == brute_palindrome_len(s), (s, got)


# 99
def inorder(root: TreeNode | None) -> list[TreeNode]:
    out: list[TreeNode] = []
    stack: list[TreeNode] = []
    cur = root
    while stack or cur is not None:
        while cur is not None:
            stack.append(cur)
            cur = cur.left
        cur = stack.pop()
        out.append(cur)
        cur = cur.right
    return out


def structure(root: TreeNode | None) -> list[tuple[int, int, int]]:
    return [(id(x), id(x.left), id(x.right)) for x in inorder(root)]


def random_bst(n: int) -> TreeNode | None:
    root: TreeNode | None = None
    vals = rng.sample(range(-1000, 1000), n)
    for v in vals:
        if root is None:
            root = TreeNode(v)
            continue
        cur = root
        while True:
            if v < cur.val:
                if cur.left is None:
                    cur.left = TreeNode(v)
                    break
                cur = cur.left
            else:
                if cur.right is None:
                    cur.right = TreeNode(v)
                    break
                cur = cur.right
    return root


ex = TreeNode(1, TreeNode(3, None, TreeNode(2)))
recover_tree(ex)
assert ex.val == 3 and ex.left is not None and ex.left.val == 1
assert ex.left.right is not None and ex.left.right.val == 2
for _ in range(2000):
    n = rng.randint(2, 40)
    root = random_bst(n)
    nodes = inorder(root)
    before_vals = [x.val for x in nodes]
    before = structure(root)
    a, b = rng.sample(nodes, 2)
    a.val, b.val = b.val, a.val
    recover_tree(root)
    assert structure(root) == before
    assert [x.val for x in inorder(root)] == before_vals

# 1185
assert day_of_the_week(31, 8, 2019) == "Saturday"
assert day_of_the_week(18, 7, 1999) == "Sunday"
assert day_of_the_week(15, 8, 1993) == "Sunday"
names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
d = datetime.date(1971, 1, 1)
while d.year <= 2100:
    assert day_of_the_week(d.day, d.month, d.year) == names[d.weekday()], d
    d += datetime.timedelta(days=1)

print("ok")
