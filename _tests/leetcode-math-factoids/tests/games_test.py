"""Check the game-theory one-liners against exhaustive memoized game search."""

import random
from functools import cache
from itertools import combinations_with_replacement, product

from templates import can_win, can_win_nim, divisor_game, nim_game, stone_game, xor_game

random.seed(0)

# ---- 292: remove 1-3 stones, taking the last stone wins.
nim_win = [False] * 2001
for n in range(1, 2001):
    nim_win[n] = any(not nim_win[n - k] for k in (1, 2, 3) if k <= n)
for n in range(1, 2001):
    assert can_win_nim(n) == nim_win[n], n
assert not can_win_nim(4) and can_win_nim(1) and can_win_nim(2)
assert can_win_nim(2**31 - 1) and not can_win_nim(2**31 - 4)


# ---- 877: interval minimax on the score difference.
def stone_diff(piles: list[int]) -> int:
    @cache
    def best(i: int, j: int) -> int:  # max (mover - other) on piles[i..j]
        if i > j:
            return 0
        return max(piles[i] - best(i + 1, j), piles[j] - best(i, j - 1))

    return best(0, len(piles) - 1)


def parity_strategy_min_score(piles: list[int]) -> int:
    """Alice's worst-case total if she always takes the end with her chosen parity."""
    want = 0 if sum(piles[0::2]) > sum(piles[1::2]) else 1

    @cache
    def go(i: int, j: int, alice: bool) -> int:
        if i > j:
            return 0
        if alice:
            k = i if i % 2 == want else j
            assert k % 2 == want
            return piles[k] + go(i + (k == i), j - (k == j), False)
        return min(go(i + 1, j, True), go(i, j - 1, True))

    return go(0, len(piles) - 1, True)


assert stone_game([5, 3, 4, 5]) and stone_game([3, 7, 2, 3])
stone_cases = 0
for length in range(2, 11, 2):
    for _ in range(300):
        piles = [random.randint(1, 20) for _ in range(length)]
        if sum(piles) % 2 == 0:
            continue
        stone_cases += 1
        assert (stone_diff(piles) > 0) == stone_game(piles), piles
        assert 2 * parity_strategy_min_score(piles) > sum(piles), piles
assert stone_cases > 500


# ---- 1025: subtract a proper divisor; no move loses.
div_win = [False] * 1001
for n in range(2, 1001):
    div_win[n] = any(not div_win[n - x] for x in range(1, n) if n % x == 0)
for n in range(1, 1001):
    assert divisor_game(n) == div_win[n], n
assert divisor_game(2) and not divisor_game(3)


# ---- 810: erase a number; making the XOR 0 loses, starting on XOR 0 wins.
def xor_of(xs: tuple[int, ...]) -> int:
    r = 0
    for x in xs:
        r ^= x
    return r


@cache
def xor_brute(board: tuple[int, ...]) -> bool:  # board is sorted
    if xor_of(board) == 0:
        return True
    for i in range(len(board)):
        rest = board[:i] + board[i + 1 :]
        if xor_of(rest) != 0 and not xor_brute(rest):
            return True
    return False


assert not xor_game([1, 1, 2]) and xor_game([0, 1]) and xor_game([1, 2, 3])
for length in range(1, 8):
    for board in combinations_with_replacement(range(8), length):
        assert xor_game(list(board)) == xor_brute(board), board
for _ in range(200):  # order doesn't matter to the one-liner, but check unsorted inputs too
    nums = [random.randrange(8) for _ in range(random.randint(1, 7))]
    assert xor_game(nums) == xor_brute(tuple(sorted(nums))), nums


# ---- 1908: Nim, no move loses.
@cache
def nim_brute(piles: tuple[int, ...]) -> bool:  # piles is sorted
    for i, p in enumerate(piles):
        for q in range(p):
            nxt = tuple(sorted(piles[:i] + (q,) + piles[i + 1 :]))
            if not nim_brute(nxt):
                return True
    return False


assert nim_game([1]) and not nim_game([1, 1]) and not nim_game([1, 2, 3])
for length in range(1, 6):
    for piles_t in combinations_with_replacement(range(1, 8), length):
        assert nim_game(list(piles_t)) == nim_brute(piles_t), piles_t


# ---- 294: flip "++" to "--", no move loses.
@cache
def flip_brute(s: str) -> bool:
    return any(
        s[i : i + 2] == "++" and not flip_brute(s[:i] + "--" + s[i + 2 :])
        for i in range(len(s) - 1)
    )


assert can_win("++++") and not can_win("+") and not can_win("+++++")
assert not can_win("++++-++++")
for length in range(1, 15):
    for chars in product("+-", repeat=length):
        s = "".join(chars)
        assert can_win(s) == flip_brute(s), s
for _ in range(200):  # full-size inputs just have to run
    can_win("".join(random.choice("++-") for _ in range(60)))
assert can_win("+" * 60) == can_win("+" * 60 + "-")


# Grundy values of Dawson's Kayles: the sequence quoted in the post, and period 34 from k = 53.
def dawson(n: int) -> list[int]:
    g = [0] * (n + 1)
    for k in range(2, n + 1):
        opts = {g[i] ^ g[k - 2 - i] for i in range(k - 1)}
        g[k] = next(m for m in range(k) if m not in opts)
    return g


dk = dawson(600)
assert dk[:12] == [0, 0, 1, 1, 2, 0, 3, 1, 1, 0, 3, 3]
assert all(dk[k + 34] == dk[k] for k in range(53, 600 - 34))
assert dk[52 + 34] != dk[52]
assert dk[5] == 0 and dk[4] == 2

# 294's state-count claim: positions reachable from n pluses = F(n + 1).
fib = [0, 1]
for _ in range(70):
    fib.append(fib[-1] + fib[-2])


def reachable(s: str) -> set[str]:
    seen = {s}
    stack = [s]
    while stack:
        t = stack.pop()
        for i in range(len(t) - 1):
            if t[i : i + 2] == "++":
                u = t[:i] + "--" + t[i + 2 :]
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
    return seen


for n in range(1, 15):
    assert len(reachable("+" * n)) == fib[n + 1], n
# with LeetCode's cap of 20 consecutive '+', the worst length-60 input is runs 20, 20, 18
best = max((fib[a + 1] * fib[b + 1] * fib[c + 1], (a, b, c)) for a in range(21) for b in range(21) for c in range(21)
           if a + b + c + 2 <= 60)
assert best[1] == (20, 20, 18) and fib[21] ** 2 * fib[19] == best[0] and 4.9e11 < best[0] < 5.1e11
for runs in range(4, 21):  # more runs is never worse than three
    for size in range(1, 21):
        if runs * size + runs - 1 <= 60:
            assert fib[size + 1] ** runs < best[0]

print("ok")
