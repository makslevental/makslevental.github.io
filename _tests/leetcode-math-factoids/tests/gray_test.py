import random
from collections import deque

from templates import find_the_winner, gray_code, last_remaining, minimum_one_bit_operations

random.seed(0)


def popcount(x: int) -> int:
    return bin(x).count("1")


# 89: examples, and a valid cyclic Gray code for every n
assert gray_code(1) == [0, 1]
assert gray_code(2) == [0, 1, 3, 2]
for n in range(1, 17):
    g = gray_code(n)
    assert len(g) == 1 << n and sorted(g) == list(range(1 << n)) and g[0] == 0
    assert all(popcount(g[i] ^ g[(i + 1) % len(g)]) == 1 for i in range(len(g)))
    assert g[-1] == 1 << (n - 1)
# "reflect and prefix" builds the same sequence
refl = [0]
for n in range(1, 13):
    refl = refl + [x | (1 << (n - 1)) for x in reversed(refl)]
    assert refl == gray_code(n)


# 1611: the two operations
def ops(x: int) -> list[int]:
    res = [x ^ 1]
    if x:
        res.append(x ^ ((x & -x) << 1))
    return res


# each Gray step is one of the operations, flipping bit t = trailing ones of k
for k in range(1 << 14):
    gk, gk1 = k ^ (k >> 1), (k + 1) ^ ((k + 1) >> 1)
    t = (~k & (k + 1)).bit_length() - 1
    assert gk ^ gk1 == 1 << t
    assert gk1 in ops(gk)
# degrees: 0 has one neighbor, everything else two; both ops are involutions
assert ops(0) == [1] and ops(1) == [0, 3]
for x in range(1, 1 << 14):
    nb = ops(x)
    assert len(set(nb)) == 2
    assert all(x in ops(y) for y in nb)

# BFS from 0 in a box bigger than the queried range
BOX = 1 << 14
dist = {0: 0}
q = deque([0])
while q:
    u = q.popleft()
    for v in ops(u):
        if v < BOX and v not in dist:
            dist[v] = dist[u] + 1
            q.append(v)
for n in range(1 << 12):
    assert minimum_one_bit_operations(n) == dist[n], n
assert minimum_one_bit_operations(3) == 2 and minimum_one_bit_operations(6) == 4
assert minimum_one_bit_operations(0) == 0


# the top-bit recurrence, doubling trick, and range claim on big inputs
def f_rec(n: int) -> int:
    if n == 0:
        return 0
    k = n.bit_length() - 1
    return (1 << (k + 1)) - 1 - f_rec(n ^ (1 << k))


def f_doubling(n: int) -> int:
    for s in (1, 2, 4, 8, 16):
        n ^= n >> s
    return n


for n in [*range(5000), 10**9, (1 << 30) - 1, *(random.randrange(10**9 + 1) for _ in range(2000))]:
    a = minimum_one_bit_operations(n)
    assert a == f_rec(n) == f_doubling(n)
    assert a ^ (a >> 1) == n  # it really is the Gray rank
    assert n >= 1 << 30 or a < 1 << 30


# 1823
def josephus_sim(n: int, k: int) -> int:
    people = list(range(1, n + 1))
    i = 0
    while len(people) > 1:
        i = (i + k - 1) % len(people)
        people.pop(i)
    return people[0]


assert find_the_winner(5, 2) == 3 and find_the_winner(6, 5) == 1
for n in range(1, 80):
    for k in range(1, 80):
        assert find_the_winner(n, k) == josephus_sim(n, k)
for n in range(1, 2000):
    L = n - (1 << (n.bit_length() - 1))
    assert find_the_winner(n, 2) == 2 * L + 1
find_the_winner(500, 500)


# 390
def elim_sim(n: int) -> int:
    a = list(range(1, n + 1))
    left = True
    while len(a) > 1:
        a = a[1::2] if left else a[::-1][1::2][::-1]
        left = not left
    return a[0]


assert last_remaining(9) == 6 and last_remaining(1) == 1
for n in range(1, 2000):
    assert last_remaining(n) == elim_sim(n), n


def elim_head(n: int) -> int:
    head, step, rem, left = 1, 1, n, True
    while rem > 1:
        if left or rem % 2:
            head += step
        step *= 2
        rem //= 2
        left = not left
    return head


for n in [*range(1, 3000), *(random.randrange(1, 10**9 + 1) for _ in range(2000)), 10**9]:
    assert last_remaining(n) == elim_head(n)

print("ok")
