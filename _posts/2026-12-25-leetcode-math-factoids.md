---
layout: post
date: 2026-12-25 00:01:00
published: false
author:
- Maksim Levental
excerpt_separator: <!--more-->
title: LeetCode problems that are secretly one arcane theorem
tags: [algorithms, leetcode, math]
measure: 920px
render_with_liquid: false
---

Some LeetCode problems are hard because the algorithm is hard.
These are hard because the answer is a one-liner, *if* you happen to know a specific theorem, identity, or trick; if you don't, you're stuck writing a search or a DP that's slower, longer, or both.
Each problem below gets the fact, why it's true (a proof or at least a convincing sketch), a Python and a C++ solution, and the gotchas; there's a [cheat sheet](#cheat-sheet) at the end.

<!--more-->

# Number theory {#number-theory}

Most of these come down to one of three moves: **reduce mod something** (9, 8, $$k$$), **Bézout** ($$\gcd$$ is the smallest positive integer combination), or **count divisors** and notice that they pair up.
The code is always short; the work is in convincing yourself the short code is right.

## 279. Perfect Squares {#perfect-squares}

[279](https://leetcode.com/problems/perfect-squares/) asks for the fewest perfect squares that sum to $$n$$ ($$n \le 10^4$$).
The intended solution is a coin-change DP (or BFS) over all squares $$\le n$$, which is $$O(n\sqrt{n})$$: about $$10^6$$ steps, and notoriously borderline in Python.

**The fact**: **Lagrange's four-square theorem**: every non-negative integer is a sum of four squares, so the answer is at most 4.
**Legendre's three-square theorem**: $$n$$ is a sum of three squares iff $$n$$ is *not* of the form $$4^a(8b + 7)$$ with $$a, b \ge 0$$.
So the answer is 4 exactly for $$n = 4^a(8b+7)$$, and otherwise it's 1 (if $$n$$ is a square), 2 (if $$n$$ is a sum of two squares), or 3.

**Why it's true**: the "only if" direction of Legendre is a two-line exercise.
Squares are $$0, 1, 4 \pmod 8$$, and no three of those sum to $$7 \pmod 8$$.
And squares are $$0, 1 \pmod 4$$, so if $$4 \mid x^2 + y^2 + z^2$$ then $$x, y, z$$ are all even, and you can divide everything by 4 and recurse; so $$4^a(8b+7)$$ is never a sum of three squares.
The "if" direction is genuinely deep (Gauss proved it via ternary quadratic forms; modern proofs use Dirichlet's theorem on primes in arithmetic progressions or the geometry of numbers), so you're not expected to reproduce it.
You don't need Lagrange separately: it falls out of Legendre, since if $$n = 4^a(8b+7)$$ then $$n - (2^a)^2 = 4^a(8b+6)$$, which isn't of the excluded form, so it's a sum of three squares and $$n$$ is a sum of four.

For the two-square case there's also a theorem (**Fermat/Euler**: $$n$$ is a sum of two squares iff every prime $$p \equiv 3 \pmod 4$$ divides $$n$$ to an even power), but trying every $$i \le \sqrt{n}$$ is simpler and just as fast here.

**Solution**: $$O(\sqrt{n})$$.

```python
from math import isqrt

def num_squares(n: int) -> int:
    def is_square(m: int) -> bool:
        return isqrt(m) ** 2 == m

    if is_square(n):
        return 1
    if any(is_square(n - i * i) for i in range(1, isqrt(n) + 1)):
        return 2
    while n % 4 == 0:
        n //= 4
    return 4 if n % 8 == 7 else 3
```

```cpp
int num_squares(int n) {
    auto is_square = [](int m) {
        int r = 0;
        while ((r + 1) * (r + 1) <= m) ++r;  // m <= 1e4: at most 100 steps
        return r * r == m;
    };
    if (is_square(n)) return 1;
    for (int i = 1; i * i <= n; ++i)
        if (is_square(n - i * i)) return 2;
    while (n % 4 == 0) n /= 4;
    return n % 8 == 7 ? 4 : 3;
}
```

**Gotchas**:
- Lagrange alone ("the answer is at most 4") isn't an algorithm; Legendre is what separates 3 from 4. Without it you're back to the DP.
- The answer for $$4n$$ is the same as for $$n$$ (if $$4 \mid x^2 + y^2$$ then $$x, y$$ are both even), which is why stripping factors of 4 is safe.
- Don't use `int(n ** 0.5)` to test squares on big inputs; `math.isqrt` is exact. It doesn't matter at $$10^4$$, but it's a bad habit.

## 365. Water and Jug Problem {#water-and-jug-problem}

[365](https://leetcode.com/problems/water-and-jug-problem/): jugs of capacity $$x$$ and $$y$$; you can fill a jug, empty a jug, or pour one into the other until one is empty or the other is full. Can you end up with exactly $$target$$ liters in total across both jugs?
The obvious approach is BFS over the $$(x+1)(y+1)$$ states, which is $$10^6$$ states at the constraints ($$x, y, target \le 1000$$) and fine-ish, but the answer is one line.

**The fact**: **Bézout's identity**: for integers $$x, y$$ (not both zero) the set $$\{ax + by : a, b \in \mathbb{Z}\}$$ is exactly the multiples of $$\gcd(x, y)$$.
Consequently, $$target$$ is measurable iff $$target \le x + y$$ and $$\gcd(x, y) \mid target$$.

**Why it's true**: every move changes the total by $$0$$, $$\pm x$$, or $$\pm y$$ and keeps each jug's content a combination $$ax + by$$ (fill/empty adds or removes a full jug, pouring moves water between jugs without changing the total), so every reachable total is a multiple of $$g = \gcd(x, y)$$, and of course it's at most $$x + y$$.
Conversely, say $$x \le y$$. Repeat: fill $$x$$, pour it into $$y$$, and whenever $$y$$ fills up, empty it and keep pouring.
Each time the small jug empties, the big jug holds $$kx \bmod y$$, and since $$x/g$$ is invertible mod $$y/g$$, as $$k$$ ranges over $$0, \dots, y/g - 1$$ these hit every multiple of $$g$$ in $$[0, y)$$, with the small jug empty.
So any multiple of $$g$$ up to $$y$$ is reachable in the big jug alone, and for $$y < target \le x + y$$ you get $$target - x$$ into the big jug (it's in $$(y - x, y]$$, a multiple of $$g$$) and then fill the small one.

**Solution**:

```python
from math import gcd

def can_measure_water(x: int, y: int, target: int) -> bool:
    return target <= x + y and target % gcd(x, y) == 0
```

```cpp
#include <numeric>

bool can_measure_water(int x, int y, int target) {
    return target <= x + y && target % std::gcd(x, y) == 0;
}
```

**Gotchas**:
- Forgetting `target <= x + y`: $$\gcd(3, 5) = 1$$ divides 9, but you can't hold 9 liters in 8 liters of jugs.
- Older versions of the problem allowed $$x = 0$$ or $$y = 0$$ (and $$target = 0$$). The formula still works as long as `gcd(0, 0)` doesn't get used as a divisor: in Python `t % 0` raises, so guard with `target == 0 or ...` if you ever meet that version.

## 1250. Check If It Is a Good Array {#check-if-it-is-a-good-array}

[1250](https://leetcode.com/problems/check-if-it-is-a-good-array/) asks whether you can pick a subset of `nums`, multiply each chosen element by any integer, and add them up to get 1.
"Subset" and "any integer multiplier" sound like an exponential search; they aren't.

**The fact**: **Bézout's identity** for $$n$$ numbers: the integer combinations $$\sum_i c_i a_i$$ are exactly the multiples of $$\gcd(a_1, \dots, a_n)$$. So the array is good iff $$\gcd(\text{nums}) = 1$$.

**Why it's true**: the set $$S = \{\sum_i c_i a_i\}$$ is closed under addition and negation, i.e. it's a subgroup of $$\mathbb{Z}$$, so it's $$d\mathbb{Z}$$ where $$d$$ is its smallest positive element (divide any element by $$d$$; the remainder is in $$S$$ and smaller than $$d$$, so it's 0).
Every $$a_i \in S$$, so $$d$$ divides every $$a_i$$, so $$d \le \gcd$$; and the $$\gcd$$ divides every element of $$S$$, so $$\gcd \le d$$.
The subset doesn't matter: using the whole array is never worse, because not choosing an element is the same as multiplier 0.

**Solution**:

```python
from functools import reduce
from math import gcd

def is_good_array(nums: list[int]) -> bool:
    return reduce(gcd, nums) == 1
```

```cpp
#include <numeric>
#include <vector>

bool is_good_array(const std::vector<int>& nums) {
    int g = 0;
    for (int a : nums)
        if ((g = std::gcd(g, a)) == 1) return true;
    return g == 1;
}
```

**Gotchas**:
- `[1]` is good (gcd of a single element is the element), and the C++ seed `g = 0` works because $$\gcd(0, a) = a$$.
- You can stop as soon as the running gcd hits 1. That's the only optimization there is.

## 829. Consecutive Numbers Sum {#consecutive-numbers-sum}

[829](https://leetcode.com/problems/consecutive-numbers-sum/): in how many ways can $$n \le 10^9$$ be written as a sum of one or more consecutive positive integers?
Enumerating start points is $$O(n)$$ or worse; enumerating lengths is the usual $$O(\sqrt{n})$$ answer.

**The fact**: the number of ways equals the **number of odd divisors of $$n$$**. (E.g. $$15 = 15 = 7+8 = 4+5+6 = 1+2+3+4+5$$, and 15 has odd divisors 1, 3, 5, 15.)

**Why it's true**: a run of $$k$$ terms starting at $$a \ge 1$$ sums to $$n = k(2a + k - 1)/2$$, i.e. $$2n = k \cdot m$$ with $$m = 2a + k - 1$$.
Note $$m - k = 2a - 1$$ is odd and positive, so $$k$$ and $$m$$ have **opposite parity** and $$k < m$$.
Conversely, any factorization $$2n = k \cdot m$$ into factors of opposite parity with $$k < m$$ gives a valid run ($$a = (m - k + 1)/2 \ge 1$$).
Now, factorizations of $$2n$$ into an odd and an even factor are in bijection with odd divisors $$d$$ of $$n$$ (the odd factor is $$d$$, the even one is $$2n/d$$), and the two factors are never equal, so exactly one way to assign them to $$(k, m)$$ has $$k < m$$.
So: one run per odd divisor.

Counting odd divisors: strip the factors of 2, factor the odd part $$n' = \prod p_i^{e_i}$$ by trial division, and the answer is $$\prod (e_i + 1)$$. That's $$O(\sqrt{n})$$ in the worst case (the same as the "enumerate lengths" solution), and faster when $$n$$ has small odd factors, since the loop bound shrinks as $$n$$ does.

**Solution**:

```python
def consecutive_numbers_sum(n: int) -> int:
    while n % 2 == 0:
        n //= 2
    count, p = 1, 3
    while p * p <= n:
        e = 0
        while n % p == 0:
            n //= p
            e += 1
        count *= e + 1
        p += 2
    return count * (2 if n > 1 else 1)  # leftover n > 1 is a prime
```

```cpp
int consecutive_numbers_sum(int n) {
    while (n % 2 == 0) n /= 2;
    int count = 1;
    for (int p = 3; p * p <= n; p += 2) {  // p <= sqrt(1e9) ~ 31623, no overflow
        int e = 0;
        while (n % p == 0) n /= p, ++e;
        count *= e + 1;
    }
    return n > 1 ? 2 * count : count;
}
```

**Gotchas**:
- The single-term "sum" $$n = n$$ counts (it's the odd divisor 1: $$k = 1$$, $$m = 2n$$). Powers of two have exactly one way.
- If you go with the enumerate-lengths version (`for k while k*(k+1)/2 <= n: if (n - k*(k-1)/2) % k == 0`), compute `k*(k+1)/2` in 64 bits in C++.

## 319. Bulb Switcher {#bulb-switcher}

[319](https://leetcode.com/problems/bulb-switcher/): $$n$$ bulbs, all off; in round $$i$$ (for $$i = 1, \dots, n$$) you toggle every $$i$$-th bulb. How many are on at the end?
Simulating is $$O(n \log n)$$, but $$n \le 10^9$$.

**The fact**: a positive integer has an **odd number of divisors iff it's a perfect square**. So the answer is $$\lfloor \sqrt{n} \rfloor$$.

**Why it's true**: bulb $$j$$ is toggled once per divisor of $$j$$ (all of which are $$\le j \le n$$, so they all get a round), and it ends up on iff that count is odd.
Divisors pair up as $$d \leftrightarrow j/d$$; the pairs are distinct except when $$d = j/d$$, i.e. $$d = \sqrt{j}$$. So the count is odd iff $$j$$ is a square, and there are $$\lfloor\sqrt{n}\rfloor$$ squares in $$[1, n]$$.

**Solution**:

```python
from math import isqrt

def bulb_switch(n: int) -> int:
    return isqrt(n)
```

```cpp
#include <cmath>

int bulb_switch(int n) {
    auto r = (long long)std::sqrt((double)n);
    while (r * r > n) --r;             // fix up any floating-point
    while ((r + 1) * (r + 1) <= n) ++r;  // rounding in either direction
    return (int)r;
}
```

**Gotchas**:
- `int(math.sqrt(n))` is exact for every 32-bit `n` (doubles have 53 bits), but not for large 64-bit values; `math.isqrt` is always exact. The C++ fix-up loops make it exact regardless.
- $$n = 0$$ is allowed: the answer is 0.

## 258. Add Digits {#add-digits}

[258](https://leetcode.com/problems/add-digits/): repeatedly replace `num` by the sum of its digits until it's a single digit. The follow-up asks for $$O(1)$$ without loops.

**The fact**: the result is the **digital root**: $$0$$ if $$n = 0$$, and otherwise $$1 + (n - 1) \bmod 9$$, i.e. $$n \bmod 9$$ except that multiples of 9 give 9.

**Why it's true**: $$10 \equiv 1 \pmod 9$$, so $$10^i \equiv 1$$ and $$n = \sum d_i 10^i \equiv \sum d_i \pmod 9$$: the digit sum preserves the residue mod 9 (this is "casting out nines").
For $$n \ge 10$$ the digit sum is strictly smaller than $$n$$ and still positive, so the process terminates at a single digit in $$1, \dots, 9$$ with the same residue as $$n$$, and there's exactly one such digit: $$1 + (n - 1) \bmod 9$$.

**Solution**:

```python
def add_digits(num: int) -> int:
    return 0 if num == 0 else 1 + (num - 1) % 9
```

```cpp
int add_digits(int num) {
    return num == 0 ? 0 : 1 + (num - 1) % 9;
}
```

**Gotchas**:
- `num % 9` alone returns 0 for 9, 18, 27, .... The `1 + (num - 1) % 9` shift fixes that, but needs the `num == 0` special case in Python, where `(-1) % 9 == 8` gives 9. (In C++, `(-1) % 9 == -1` happens to give 0, so the bare formula works by accident; keep the explicit check anyway.)
- The same trick works in any base $$b$$ with $$b - 1$$ in place of 9.

## 1015. Smallest Integer Divisible by K {#smallest-integer-divisible-by-k}

[1015](https://leetcode.com/problems/smallest-integer-divisible-by-k/): find the length of the smallest **repunit** ($$1, 11, 111, \dots$$) divisible by $$k \le 10^5$$, or -1 if none is.
The numbers themselves get huge fast, and it's not obvious when to stop searching.

**The fact**: if $$2 \mid k$$ or $$5 \mid k$$, no repunit is divisible by $$k$$ (repunits are odd and end in 1). Otherwise one is, and by the **pigeonhole principle** the shortest has at most $$k$$ digits.
(More precisely, the answer is the **multiplicative order of 10 mod $$9k$$**, since $$R_n = (10^n - 1)/9$$.)

**Why it's true**: work with remainders, $$r_n = R_n \bmod k$$, which satisfy $$r_{n+1} = (10 r_n + 1) \bmod k$$, so you never need the big numbers.
Look at $$R_1, \dots, R_k$$. If none is $$0 \bmod k$$, then these $$k$$ numbers take at most $$k - 1$$ nonzero residues, so two of them agree: $$R_i \equiv R_j$$ with $$i < j$$.
Then $$k \mid R_j - R_i = R_{j-i} \cdot 10^i$$, and when $$\gcd(k, 10) = 1$$ that means $$k \mid R_{j-i}$$, contradicting that none of $$R_1, \dots, R_k$$ was divisible.
So within $$k$$ steps you either find 0 or $$\gcd(k, 10) > 1$$, which means you can drop the special case entirely: loop $$k$$ times, and if you didn't hit 0, return -1.

**Solution**:

```python
def smallest_repunit_div_by_k(k: int) -> int:
    r = 0
    for length in range(1, k + 1):
        r = (10 * r + 1) % k
        if r == 0:
            return length
    return -1  # only when 2 | k or 5 | k
```

```cpp
int smallest_repunit_div_by_k(int k) {
    int r = 0;
    for (int length = 1; length <= k; ++length) {
        r = (10 * r + 1) % k;  // < 10 * 1e5 + 1, fits easily
        if (r == 0) return length;
    }
    return -1;  // only when 2 | k or 5 | k
}
```

**Gotchas**:
- Without a bound, a naive `while r != 0` loop runs forever on $$k = 2$$. Either check `k % 2` and `k % 5` up front, or bound the loop by $$k$$ (or do both, to exit early).
- The bound $$k$$ is tight-ish: for $$k = 7$$ the answer is 6, and for $$k = 17$$ it's 16 (10 is a primitive root mod 17).

## 326. Power of Three {#power-of-three}

Decide whether a 32-bit signed `n` is a power of 3 ([326](https://leetcode.com/problems/power-of-three/)).
The obvious approach divides by 3 until you can't, which is $$O(\log n)$$ and fine; the follow-up asks for no loops and no recursion.

**The fact**: by **unique factorization** (the fundamental theorem of arithmetic), if $$p$$ is prime then the positive divisors of $$p^k$$ are exactly $$1, p, p^2, \dots, p^k$$.
And $$3^{19} = 1162261467$$ is the largest power of 3 below $$2^{31} - 1 = 2147483647$$ (since $$3^{20} = 3486784401$$).

**Why it's true**: if $$d \mid p^k$$, then every prime factor of $$d$$ is a prime factor of $$p^k$$, and the only one of those is $$p$$; so $$d = p^j$$, and $$j \le k$$ because $$d \le p^k$$.
Hence, for $$0 < n < 2^{31}$$: $$n \mid 3^{19}$$ iff $$n = 3^j$$ with $$j \le 19$$, iff $$n$$ is a power of 3 that fits in an `int`.

**Solution**:

```python
def is_power_of_three(n: int) -> bool:
    return n > 0 and 1162261467 % n == 0  # 1162261467 == 3**19
```

```cpp
bool is_power_of_three(int n) {
    return n > 0 && 1162261467 % n == 0;  // 1162261467 == 3^19
}
```

**Gotchas**:
- The `n > 0` has to come first: `n == 0` is a division by zero, and negative `n` would pass (`1162261467 % -3 == 0` in both languages).
- This only works because 3 is **prime**. For a composite base it breaks: $$2^{30} = 4^{15}$$ is divisible by $$2$$, $$8$$, $$32, \dots$$, none of which are powers of 4. That's why [342](#power-of-four) needs a different trick.
- Floating-point `log(n) / log(3)` and checking for an integer is the classic wrong answer: $$\log 243 / \log 3$$ comes out as `4.999999999999999`.

## 342. Power of Four {#power-of-four}

Decide whether a 32-bit signed `n` is a power of 4 ([342](https://leetcode.com/problems/power-of-four/)); again, the loop is easy and the follow-up forbids it.

**The fact**: $$n$$ is a power of 4 iff $$n$$ is a power of 2 and $$n \equiv 1 \pmod 3$$.

**Why it's true**: powers of 2 are $$4^k$$ (even exponent) or $$2 \cdot 4^k$$ (odd exponent).
Since $$4 \equiv 1 \pmod 3$$, we get $$4^k \equiv 1^k = 1$$ and $$2 \cdot 4^k \equiv 2 \pmod 3$$, so the residue mod 3 tells the two kinds apart.
"Power of 2" itself is the bit trick `n > 0 and n & (n - 1) == 0`: subtracting 1 clears the lowest set bit and sets everything below it, so the AND is zero iff there was only one set bit.

**Solution**:

```python
def is_power_of_four(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0 and n % 3 == 1
```

```cpp
bool is_power_of_four(int n) {
    return n > 0 && (n & (n - 1)) == 0 && n % 3 == 1;
}
```

**Gotchas**:
- The bit-mask version is equally good: a power of 2 whose single bit is in an even position, `n & 0x55555555 != 0` (`0x5` is `0101`).
- In C++, `&` binds looser than `==`, so `n & (n - 1) == 0` means `n & ((n - 1) == 0)`. Parenthesize. (In Python `&` binds tighter than `==`, so the Python version is fine as written.)
- The [326](#power-of-three) trick `1073741824 % n == 0` (with $$1073741824 = 4^{15}$$) is wrong here, because 4 isn't prime: it accepts 2, 8, 32, ...

## 172. Factorial Trailing Zeroes {#factorial-trailing-zeroes}

Count the trailing zeros of $$n!$$ for $$n \le 10^4$$ ([172](https://leetcode.com/problems/factorial-trailing-zeroes/)).
Computing $$n!$$ is a ~35,000-digit number in Python and an instant overflow in C++; the follow-up asks for $$O(\log n)$$.

**The fact**: **Legendre's formula**: for a prime $$p$$, the exponent of $$p$$ in $$n!$$ is

$$v_p(n!) = \sum_{i \ge 1} \left\lfloor \frac{n}{p^i} \right\rfloor.$$

The number of trailing zeros is $$\min(v_2(n!), v_5(n!)) = v_5(n!)$$, since every factor of 10 needs one 2 and one 5, and there are always at least as many 2s as 5s.

**Why it's true**: $$v_p(n!) = \sum_{m=1}^{n} v_p(m)$$, and $$v_p(m)$$ counts how many of $$p, p^2, p^3, \dots$$ divide $$m$$.
Swap the order of summation: each $$p^i$$ contributes 1 for every multiple of $$p^i$$ in $$[1, n]$$, of which there are $$\lfloor n / p^i \rfloor$$.
So 25 gets counted once as a multiple of 5 and once more as a multiple of 25, which is exactly right.
And $$v_2(n!) \ge v_5(n!)$$ termwise, since $$\lfloor n/2^i \rfloor \ge \lfloor n/5^i \rfloor$$.

**Solution**: divide `n` by 5 repeatedly; the successive quotients are exactly $$\lfloor n/5 \rfloor, \lfloor n/25 \rfloor, \dots$$ (because $$\lfloor \lfloor n/a \rfloor / b \rfloor = \lfloor n/(ab) \rfloor$$).

```python
def trailing_zeroes(n: int) -> int:
    zeros = 0
    while n:
        n //= 5
        zeros += n
    return zeros
```

```cpp
int trailing_zeroes(int n) {
    int zeros = 0;
    while (n) zeros += (n /= 5);
    return zeros;
}
```

**Gotchas**:
- Counting only multiples of 5 (`n // 5`) undercounts at 25, 125, ...: $$25!$$ has 6 zeros, not 5.
- Writing the loop as `for (p = 5; p <= n; p *= 5)` overflows `p` when `n` is near `INT_MAX`. Dividing `n` can't overflow.
- Inverse problem: [793. Preimage Size of Factorial Zeroes Function](https://leetcode.com/problems/preimage-size-of-factorial-zeroes-function/). $$v_5(n!)$$ only changes at multiples of 5, so every value is hit by exactly 5 consecutive $$n$$ or by none, and the answer is always 0 or 5 (binary search for it).

## 1201. Ugly Number III {#ugly-number-iii}

Find the $$n$$-th positive integer divisible by `a`, `b`, or `c` ([1201](https://leetcode.com/problems/ugly-number-iii/)), with everything up to $$10^9$$ and the answer guaranteed to be at most $$2 \cdot 10^9$$.
(Despite the name, this isn't [264](https://leetcode.com/problems/ugly-number-ii/): it's "divisible by", not "only these prime factors".)
Generating the sequence with a three-pointer merge is $$O(n)$$, which is $$10^9$$ steps.

**The fact**: **inclusion-exclusion**: the number of integers in $$[1, x]$$ divisible by at least one of $$a, b, c$$ is

$$f(x) = \left\lfloor \tfrac{x}{a} \right\rfloor + \left\lfloor \tfrac{x}{b} \right\rfloor + \left\lfloor \tfrac{x}{c} \right\rfloor - \left\lfloor \tfrac{x}{[a,b]} \right\rfloor - \left\lfloor \tfrac{x}{[b,c]} \right\rfloor - \left\lfloor \tfrac{x}{[a,c]} \right\rfloor + \left\lfloor \tfrac{x}{[a,b,c]} \right\rfloor$$

where $$[a, b] = \operatorname{lcm}(a, b) = ab / \gcd(a, b)$$.

**Why it's true**: inclusion-exclusion says $$\lvert A \cup B \cup C\rvert = \lvert A\rvert + \lvert B\rvert + \lvert C\rvert - \lvert A \cap B\rvert - \lvert B \cap C\rvert - \lvert A \cap C\rvert + \lvert A \cap B \cap C\rvert $$.
With $$A$$ the multiples of $$a$$ in $$[1, x]$$, $$\lvert A\rvert = \lfloor x/a \rfloor$$, and $$A \cap B$$ is the common multiples of $$a$$ and $$b$$, which are exactly the multiples of $$\operatorname{lcm}(a, b)$$ (not of $$ab$$, unless they're coprime).

**Solution**: $$f$$ is nondecreasing, so binary search for the smallest $$x$$ with $$f(x) \ge n$$.
That $$x$$ is automatically divisible by one of $$a, b, c$$: otherwise $$f(x - 1) = f(x)$$, and $$x$$ wouldn't be the smallest.

```python
from math import lcm


def nth_ugly_number(n: int, a: int, b: int, c: int) -> int:
    def count(x: int) -> int:
        return (x // a + x // b + x // c
                - x // lcm(a, b) - x // lcm(b, c) - x // lcm(a, c)
                + x // lcm(a, b, c))

    lo, hi = 1, 2 * 10**9
    while lo < hi:
        mid = (lo + hi) // 2
        if count(mid) >= n:
            hi = mid
        else:
            lo = mid + 1
    return lo
```

```cpp
#include <numeric>

int nth_ugly_number(int n, int a, int b, int c) {
    const long long HI = 2'000'000'000;
    // lcm, saturated at HI + 1: anything bigger contributes x / l == 0 anyway
    auto lcm = [&](long long x, long long y) {
        long long q = x / std::gcd(x, y);
        return q > (HI + 1) / y ? HI + 1 : q * y;
    };
    long long ab = lcm(a, b), bc = lcm(b, c), ac = lcm(a, c), abc = lcm(ab, c);
    auto count = [&](long long x) {
        return x / a + x / b + x / c - x / ab - x / bc - x / ac + x / abc;
    };
    long long lo = 1, hi = HI;
    while (lo < hi) {
        long long mid = lo + (hi - lo) / 2;
        if (count(mid) >= n) hi = mid;
        else lo = mid + 1;
    }
    return (int)lo;
}
```

**Gotchas**:
- **Overflow in the lcm**: $$\operatorname{lcm}(a, b)$$ can be $$\approx 10^{18}$$ (fits in 64 bits), but $$\operatorname{lcm}(a, b, c)$$ can be $$\approx 10^{27}$$. Saturate it, as above. Also compute `a / gcd * b`, not `a * b / gcd`.
- Using $$ab$$ instead of $$\operatorname{lcm}(a, b)$$ is wrong whenever they share a factor; try $$a = 2, b = 4$$.
- `hi = 2e9` doesn't fit in an `int`, so `lo`, `hi`, and `mid` are `long long`.

## 878. Nth Magical Number {#nth-magical-number}

Same thing with two numbers ([878](https://leetcode.com/problems/nth-magical-number/)): the $$n$$-th positive integer divisible by `a` or `b`, for $$n \le 10^9$$ and $$a, b \le 4 \cdot 10^4$$, modulo $$10^9 + 7$$.

**The fact**: inclusion-exclusion again, with two sets: $$f(x) = \lfloor x/a \rfloor + \lfloor x/b \rfloor - \lfloor x/\operatorname{lcm}(a, b) \rfloor$$.

**Why it's true**: see [1201](#ugly-number-iii). There's also a closed form here, because the pattern is periodic with period $$L = \operatorname{lcm}(a, b)$$: each block of length $$L$$ contains exactly $$M = L/a + L/b - 1$$ magical numbers, so the answer is $$\lfloor (n-1)/M \rfloor \cdot L$$ plus the $$((n-1) \bmod M) + 1$$-th magical number, which is at most $$L$$.
The binary search is less to get wrong, though.

**Solution**: the answer is at most $$n \cdot \min(a, b) \le 4 \cdot 10^{13}$$, so search $$[\min(a, b), n \cdot \min(a, b)]$$ and take the mod only at the end.

```python
from math import lcm


def nth_magical_number(n: int, a: int, b: int) -> int:
    both = lcm(a, b)
    lo, hi = min(a, b), n * min(a, b)
    while lo < hi:
        mid = (lo + hi) // 2
        if mid // a + mid // b - mid // both >= n:
            hi = mid
        else:
            lo = mid + 1
    return lo % (10**9 + 7)
```

```cpp
#include <algorithm>
#include <numeric>

int nth_magical_number(int n, int a, int b) {
    long long both = (long long)a / std::gcd(a, b) * b;
    long long lo = std::min(a, b), hi = (long long)n * std::min(a, b);
    while (lo < hi) {
        long long mid = lo + (hi - lo) / 2;
        if (mid / a + mid / b - mid / both >= n) hi = mid;
        else lo = mid + 1;
    }
    return (int)(lo % 1'000'000'007);
}
```

**Gotchas**:
- The modulo is a red herring for the search: the answer itself fits easily in 64 bits, so don't reduce anything until the end (reducing `mid` would break the monotonicity you're searching on).
- $$\operatorname{lcm}(a, b)$$ is up to $$1.6 \cdot 10^9$$ and $$n \cdot \min(a, b)$$ up to $$4 \cdot 10^{13}$$: both overflow `int`.

## 1622. Fancy Sequence {#fancy-sequence}

Implement a sequence with `append(val)`, `addAll(inc)`, `multAll(m)`, and `getIndex(idx)`, everything mod $$10^9 + 7$$, with up to $$10^5$$ calls ([1622](https://leetcode.com/problems/fancy-sequence/)).
Applying `addAll`/`multAll` to every element is $$O(n)$$ per call, $$O(n^2)$$ total: too slow.

**The fact**: **Fermat's little theorem**: if $$p$$ is prime and $$p \nmid a$$, then $$a^{p-1} \equiv 1 \pmod p$$, so $$a^{p-2}$$ is the **modular inverse** of $$a$$: $$a \cdot a^{p-2} \equiv 1 \pmod p$$.
$$10^9 + 7$$ is prime, so in Python the inverse is `pow(a, MOD - 2, MOD)` (or, since 3.8, `pow(a, -1, MOD)`).

**Why it's true**: multiplication by $$a$$ permutes the nonzero residues mod $$p$$ (if $$ax \equiv ay$$ then $$p \mid a(x - y)$$, so $$p \mid x - y$$ because $$p$$ is prime and $$p \nmid a$$).
So $$\prod_{x=1}^{p-1} ax \equiv \prod_{x=1}^{p-1} x$$, i.e. $$a^{p-1} (p-1)! \equiv (p-1)!$$, and $$(p-1)!$$ is invertible (it's a product of nonzero residues mod a prime), so cancel it.

**Solution**: every operation is an affine map $$x \mapsto ux + v$$, and affine maps compose into affine maps.
So keep one global map $$(u, v)$$ that's been applied to *everything*, and store each element "pre-transformed" so that applying the current global map to it gives its true value.
`addAll(inc)` is $$(u, v) \to (u, v + inc)$$, `multAll(m)` is $$(u, v) \to (um, vm)$$, and `getIndex(i)` returns $$u \cdot s_i + v$$.
The only tricky part is `append(val)`: the new element must *not* be affected by the operations that came before it, so store $$s = (val - v) \cdot u^{-1}$$, which the global map takes back to exactly $$val$$.

```python
FANCY_MOD = 10**9 + 7


class Fancy:
    def __init__(self) -> None:
        self.stored: list[int] = []
        self.mul, self.add = 1, 0  # every element's true value is mul * stored + add

    def append(self, val: int) -> None:
        inv = pow(self.mul, FANCY_MOD - 2, FANCY_MOD)  # Fermat
        self.stored.append((val - self.add) * inv % FANCY_MOD)

    def add_all(self, inc: int) -> None:
        self.add = (self.add + inc) % FANCY_MOD

    def mult_all(self, m: int) -> None:
        self.mul = self.mul * m % FANCY_MOD
        self.add = self.add * m % FANCY_MOD

    def get_index(self, idx: int) -> int:
        if idx >= len(self.stored):
            return -1
        return (self.mul * self.stored[idx] + self.add) % FANCY_MOD
```

```cpp
#include <vector>

class Fancy {
    static constexpr long long MOD = 1'000'000'007;
    std::vector<long long> stored;
    long long mul = 1, add = 0;  // every element's true value is mul * stored + add

    static long long power(long long b, long long e) {
        long long r = 1;
        for (b %= MOD; e; e >>= 1, b = b * b % MOD)
            if (e & 1) r = r * b % MOD;
        return r;
    }

public:
    void append(int val) {
        long long inv = power(mul, MOD - 2);  // Fermat
        stored.push_back((val - add + MOD) % MOD * inv % MOD);
    }
    void add_all(int inc) { add = (add + inc) % MOD; }
    void mult_all(int m) { mul = mul * m % MOD; add = add * m % MOD; }
    int get_index(int idx) {
        if (idx >= (int)stored.size()) return -1;
        return (int)((mul * stored[idx] + add) % MOD);
    }
};
```

**Gotchas**:
- The inverse exists only because $$u$$ is never $$0 \bmod p$$: $$1 \le m \le 100 < p$$, and a product of nonzero residues mod a prime is nonzero. If `multAll(0)` were allowed, you'd have to special-case it (it zeroes everything, so you could just reset).
- In C++, `val - add` is negative whenever `add > val`; add `MOD` before taking `%`, since C++'s `%` keeps the sign of the dividend. Python's `%` is always nonnegative.
- The alternative that inverts at query time (store the global map at append time, and "divide out" the prefix when reading) works too, but it also needs an inverse. The only inverse-free route I know is a lazy segment tree over all $$10^5$$ possible slots, with affine-map tags.

## 372. Super Pow {#super-pow}

Compute $$a^b \bmod 1337$$, where $$a < 2^{31}$$ and $$b$$ is given as an array of up to 2000 decimal digits ([372](https://leetcode.com/problems/super-pow/)).
In Python you can literally write `pow(a, int("".join(map(str, b))), 1337)`, but in C++ $$b$$ doesn't fit in any integer type.

**The fact**: Horner's rule in the exponent: if $$b = 10x + d$$, then $$a^b = (a^x)^{10} \cdot a^d$$.
So you can process the digits of $$b$$ left to right, keeping $$r = a^{(\text{prefix so far})} \bmod 1337$$ and updating $$r \leftarrow r^{10} \cdot a^d \bmod 1337$$.

**Why it's true**: it's just $$a^{m+n} = a^m a^n$$ and $$a^{mn} = (a^m)^n$$, plus the fact that reducing mod 1337 commutes with multiplication.

The other approach is to reduce the exponent with **Euler's theorem**, $$a^{\varphi(m)} \equiv 1 \pmod m$$, where $$\varphi(1337) = \varphi(7) \varphi(191) = 6 \cdot 190 = 1140$$.
But that **requires $$\gcd(a, m) = 1$$**, and 1337 isn't prime, so plenty of $$a$$ (any multiple of 7 or 191) share a factor with it.
E.g., $$a = 7, b = 1140$$: naively $$7^{1140} \equiv 7^0 = 1$$, but $$7^{1140}$$ is divisible by 7, so it can't be $$\equiv 1 \pmod{1337}$$.
The fix: since 1337 is squarefree, $$a^b \equiv a^{((b - 1) \bmod 1140) + 1} \pmod{1337}$$ for all $$a$$ and all $$b \ge 1$$ (check each prime factor $$p$$ separately: if $$p \mid a$$ both sides are $$0 \bmod p$$, otherwise it's Fermat, since $$p - 1 \mid 1140$$).

**Solution**: the Horner version needs no number theory at all.

```python
def super_pow(a: int, b: list[int]) -> int:
    r = 1
    for d in b:
        r = pow(r, 10, 1337) * pow(a, d, 1337) % 1337
    return r
```

```cpp
#include <vector>

int super_pow(int a, const std::vector<int>& b) {
    auto power = [](long long x, int e) {  // x^e mod 1337
        long long r = 1;
        for (x %= 1337; e; e >>= 1, x = x * x % 1337)
            if (e & 1) r = r * x % 1337;
        return r;
    };
    long long r = 1;
    for (int d : b) r = power(r, 10) * power(a, d) % 1337;
    return (int)r;
}
```

**Gotchas**:
- Reduce `a` mod 1337 before squaring: $$a$$ is up to $$2^{31} - 1$$, and $$a^2$$ overflows 64 bits. (After reducing, everything is below $$1337^2 \approx 1.8 \cdot 10^6$$.)
- Going right to left also works ($$a^b = \prod_i (a^{10^i})^{d_i}$$, keeping a running $$a^{10^i}$$), but the left-to-right version needs one less variable.
- If you do use Euler: as above, plain `b mod 1140` is wrong when $$\gcd(a, 1337) > 1$$. (You can even use the **Carmichael function** $$\lambda(1337) = \operatorname{lcm}(6, 190) = 570$$ in place of 1140.)

# Game theory {#game-theory}

All six of these are two-player, perfect-information games with no chance, and LeetCode always asks the same thing: "assuming both players play optimally, does the first player win?"
Every position is either **winning** (the player to move can force a win) or **losing**, and the definition is recursive: a position is **losing iff every move leads to a winning position** (vacuously true when there are no moves at all), and winning iff *some* move leads to a losing position.
That recursion, memoized, is always a correct solution; it's also exponential, or linear in a number that goes up to $$2^{31}$$.
The one-liners below come from guessing the set $$L$$ of losing positions and then checking three things: (1) the terminal positions are in $$L$$, (2) every move from a position in $$L$$ leaves $$L$$, and (3) from every position outside $$L$$ there's a move into $$L$$.
Induction on the length of the game then shows that $$L$$ is exactly the set of losing positions, and (3) is the winning strategy: always move into $$L$$.

## 292. Nim Game {#nim-game}

There's a heap of $$n$$ stones; players alternately remove 1, 2, or 3, and whoever takes the last stone wins ([292](https://leetcode.com/problems/nim-game/)).
The recursion `win(n) = not (win(n - 1) and win(n - 2) and win(n - 3))` is right, but $$n$$ goes up to $$2^{31} - 1$$.

**The fact**: the losing positions are exactly the multiples of 4, so you win iff $$n \not\equiv 0 \pmod 4$$.

**Why it's true**: take $$L = \{0, 4, 8, \ldots\}$$.
$$n = 0$$ is in $$L$$ (your opponent just took the last stone).
From $$4k$$, removing 1, 2, or 3 lands on $$4k - 1$$, $$4k - 2$$, or $$4k - 3$$, none of which is a multiple of 4.
From any other $$n$$, removing $$n \bmod 4 \in \{1, 2, 3\}$$ lands on a multiple of 4.

**Solution**:

```python
def can_win_nim(n: int) -> bool:
    return n % 4 != 0
```

```cpp
bool can_win_nim(int n) { return n % 4 != 0; }
```

**Gotchas**:
- The DP is $$O(n)$$ time *and* memory, which is 2 billion entries here (and the memoized recursion blows the stack long before that). If you write the DP for small $$n$$ and print it, the period-4 pattern jumps out; that's a good habit for every problem in this section.
- The general version, "remove between 1 and $$m$$", has losing positions at the multiples of $$m + 1$$, by the same argument.

## 877. Stone Game {#stone-game}

An even number of piles sit in a row, and Alice and Bob alternately take a whole pile from either end; the total number of stones is odd, and the player with more stones wins ([877](https://leetcode.com/problems/stone-game/)).
The obvious solution is an $$O(n^2)$$ interval DP on "best score difference the player to move can get from `piles[i..j]`".

**The fact**: Alice always wins, so `return True`. It's a **parity strategy**: with an even number of piles, the first player can take *all* the even-indexed piles or *all* the odd-indexed ones, her choice.

**Why it's true**: whenever it's Alice's turn, an even number of piles remain, so the two ends of the row have indices of *opposite* parity (in the original numbering), and she can take the end of whichever parity she likes, say even.
That leaves an odd-length row whose ends both have odd indices, so Bob has to take an odd-indexed pile, which hands Alice an even-length row again.
So Alice can collect exactly the even-indexed piles, or, symmetrically, exactly the odd-indexed ones.
The two groups sum to an odd total, so they can't tie, and she picks the larger group.
This is a strategy, not necessarily the *optimal* one; it just guarantees a strict win, which is all the question asks.

**Solution**:

```python
def stone_game(piles: list[int]) -> bool:
    return True  # even number of piles: take all the evens or all the odds
```

```cpp
#include <vector>

bool stone_game(const std::vector<int>& /*piles*/) { return true; }
```

**Gotchas**:
- Both constraints matter. With an odd number of piles the parity trick is gone, and if ties are possible Alice can only guarantee a draw. [486. Predict the Winner](https://leetcode.com/problems/predict-the-winner/) is the same game without those constraints, and there you really need the interval DP.
- The rest of the Stone Game series (II through IX) mostly *doesn't* have a one-liner. Stone Game IX ([2029](https://leetcode.com/problems/stone-game-ix/)) is a case analysis on counts mod 3, so check before you write a DP.

## 1025. Divisor Game {#divisor-game}

Starting from $$n$$, a move picks some $$x$$ with $$0 < x < n$$ and $$x \mid n$$, and replaces $$n$$ with $$n - x$$; whoever can't move loses ([1025](https://leetcode.com/problems/divisor-game/)).
The DP over all $$m \le n$$, trying every divisor, is $$O(n \sqrt n)$$.

**The fact**: the first player wins iff $$n$$ is even.

**Why it's true**: take $$L$$ = the odd numbers.
The only terminal position is $$n = 1$$ (it has no proper divisor), which is odd.
If $$n$$ is odd, then every divisor $$x$$ of $$n$$ is odd, so $$n - x$$ is even: every move leaves $$L$$.
If $$n$$ is even, $$x = 1$$ is always legal and $$n - 1$$ is odd.
So the winning strategy is just "subtract 1", forever.

**Solution**:

```python
def divisor_game(n: int) -> bool:
    return n % 2 == 0
```

```cpp
bool divisor_game(int n) { return n % 2 == 0; }
```

**Gotchas**:
- $$x < n$$ is strict, so $$n = 1$$ is a loss for the player to move. With $$x \le n$$ allowed, everyone would just take $$x = n$$.

## 810. Chalkboard XOR Game {#chalkboard-xor-game}

Alice and Bob alternately erase one number from a chalkboard.
If you erase a number and the XOR of what's left becomes 0, you lose (the XOR of an empty board is 0); and if the XOR of the board is already 0 at the start of your turn, you win ([810](https://leetcode.com/problems/chalkboard-xor-game/)).
A search over subsets of up to 1000 numbers is hopeless.

**The fact**: Alice wins iff the XOR of all the numbers is 0 *or* the count is even. The values otherwise don't matter.

**Why it's true**: if the XOR is already 0, Alice wins on the spot.
Otherwise, claim that a player facing an **even** number of numbers with nonzero XOR $$S$$ always has a safe move.
Erasing $$x$$ leaves XOR $$S \oplus x$$, which is 0 only if $$x = S$$, so the only unsafe moves erase a copy of $$S$$.
If *every* number were equal to $$S$$, the XOR of an even number of copies of $$S$$ would be 0, not $$S$$; so some number differs from $$S$$, and erasing it is safe.
After that safe move the opponent faces an odd count with nonzero XOR, so they can't win on the spot, and after their move (if it doesn't lose immediately) you face an even count with nonzero XOR again.
The count drops by one per turn, so eventually the opponent faces a single number and has to erase it, leaving the empty board with XOR 0.
If the count is odd and the XOR is nonzero, Bob is the one who gets to play this strategy.

**Solution**:

```python
from functools import reduce
from operator import xor

def xor_game(nums: list[int]) -> bool:
    return len(nums) % 2 == 0 or reduce(xor, nums, 0) == 0
```

```cpp
#include <functional>
#include <numeric>
#include <vector>

bool xor_game(const std::vector<int>& nums) {
    return nums.size() % 2 == 0 ||
           std::reduce(nums.begin(), nums.end(), 0, std::bit_xor<>()) == 0;
}
```

**Gotchas**:
- There are two rules, and they point in opposite directions: *making* the XOR 0 loses, *starting your turn on* XOR 0 wins. The second one is why `[1, 2, 3]` (odd count, XOR 0) is an instant Alice win.
- Erasing the last number always loses (the empty board's XOR is 0), so "no moves left" never actually happens to the player to move.

## 1908. Game of Nim {#game-of-nim}

Real Nim: several piles, and a move removes any positive number of stones from one pile; whoever can't move loses ([1908](https://leetcode.com/problems/game-of-nim/) 🔒).
With at most 7 piles of at most 7 stones, memoized search over $$8^7$$ states passes, but the follow-up asks for linear time.

**The fact**: **Bouton's theorem** (1901): the player to move loses iff the **nim-sum** $$p_1 \oplus p_2 \oplus \cdots \oplus p_n$$ (the XOR of the pile sizes) is 0.

**Why it's true**: take $$L$$ = positions with nim-sum 0.
The terminal position (all piles empty) has nim-sum 0.
A move changes exactly one pile from $$p$$ to some $$p' \ne p$$, which changes the nim-sum by $$p \oplus p' \ne 0$$, so from nim-sum 0 every move leads to a nonzero nim-sum.
From nim-sum $$s \ne 0$$, let $$h$$ be the highest set bit of $$s$$, and pick a pile $$p$$ that has bit $$h$$ set (there must be one, since an XOR has bit $$h$$ only if some input does).
Then $$p \oplus s < p$$: it agrees with $$p$$ above bit $$h$$ and clears bit $$h$$.
So shrinking that pile to $$p \oplus s$$ is a legal move, and the new nim-sum is $$s \oplus p \oplus (p \oplus s) = 0$$.

**Solution**:

```python
from functools import reduce
from operator import xor

def nim_game(piles: list[int]) -> bool:
    return reduce(xor, piles, 0) != 0
```

```cpp
#include <functional>
#include <numeric>
#include <vector>

bool nim_game(const std::vector<int>& piles) {
    return std::reduce(piles.begin(), piles.end(), 0, std::bit_xor<>()) != 0;
}
```

**Gotchas**:
- The proof is also the strategy: from a winning position, find the top bit of the nim-sum and shrink a pile with that bit set to `p ^ s`.
- 292 is Nim with one pile and moves capped at 3. Capping the moves at $$m$$ turns each pile of size $$p$$ into, effectively, a pile of size $$p \bmod (m + 1)$$; that's the first taste of the next problem.

## 294. Flip Game II {#flip-game-ii}

Given a string of `+` and `-`, a move flips two consecutive `"++"` into `"--"`; the player who can't move loses, and you're asked whether the first player can force a win ([294](https://leetcode.com/problems/flip-game-ii/) 🔒; length $$\le 60$$, and no more than 20 consecutive `+`).
The standard answer is backtracking with a memo keyed on the string.
That's exponential: the positions reachable from $$n$$ pluses are the ways to place non-overlapping flipped pairs, which is the Fibonacci number $$F(n + 1)$$ for a single run of $$n$$, and the product over the runs in general. The cap of 20 per run is what keeps this feasible at all: the worst input is runs of 20, 20 and 18 (`"+" * 20 + "-" + "+" * 20 + "-" + "+" * 18`), with $$F(21)^2 F(19) \approx 5 \times 10^{11}$$ reachable strings, and memoized search passes only because LeetCode's tests don't include it.

The key observation is that a `-` is a wall.
A string like `+++-++++-+` is really three independent games, on runs of 3, 4, and 1 pluses, and each move is made in exactly one of them.
That's a **sum of games**, and it's exactly what the Sprague-Grundy theorem is for.

**The fact**: the **Sprague-Grundy theorem**. In an *impartial* game (both players have the same moves) under the *normal play* convention (whoever can't move loses), give each position $$P$$ a **Grundy value**

$$g(P) = \operatorname{mex}\{\, g(Q) : Q \text{ is reachable from } P \text{ in one move} \,\}$$

where $$\operatorname{mex}$$ ("minimum excludant") is the smallest non-negative integer *not* in the set, so a terminal position has $$g = \operatorname{mex}\emptyset = 0$$. Then:

1. $$P$$ is losing iff $$g(P) = 0$$.
2. If $$P$$ is a sum of independent games $$P_1, \ldots, P_k$$ (a move is a move in exactly one component), then $$g(P) = g(P_1) \oplus \cdots \oplus g(P_k)$$.

For Flip Game, let $$g(k)$$ be the Grundy value of a run of $$k$$ pluses.
Flipping the pair at offsets $$i, i + 1$$ of the run leaves runs of $$i$$ and $$k - 2 - i$$ pluses, so

$$g(k) = \operatorname{mex}\{\, g(i) \oplus g(k - 2 - i) : 0 \le i \le k - 2 \,\}, \qquad g(0) = g(1) = 0$$

and the first player wins iff the XOR of $$g(\text{len})$$ over all the runs is nonzero.

**Why it's true**: (1) is just the winning/losing recursion: if $$g(P) = 0$$ then no option has value 0, and if $$g(P) \ne 0$$ then, by the definition of mex, some option has value 0. So the positions with $$g = 0$$ satisfy the three conditions from the intro.
For (2), it's enough to do two components with values $$a = g(G)$$ and $$b = g(H)$$, and to show that $$a \oplus b$$ is the mex of the sum's options:
- *No option has value $$a \oplus b$$.* An option moves in one component, say $$G \to G'$$, giving (by induction) $$g(G') \oplus b$$, and $$g(G') \ne a$$ because $$a$$ is the mex of $$G$$'s options.
- *Every $$c < a \oplus b$$ is reachable.* This is Bouton's argument from [1908](#game-of-nim): let $$d = a \oplus b \oplus c$$ and let $$h$$ be its top bit. Bit $$h$$ is set in $$a \oplus b$$ but not in $$c$$, so it's set in exactly one of $$a, b$$, say $$a$$. Then $$a \oplus d < a$$, so by the definition of mex $$G$$ has an option with value $$a \oplus d$$, and moving there gives $$(a \oplus d) \oplus b = c$$.

The intuition: a position with Grundy value $$a$$ *behaves like a Nim pile of size $$a$$*. It can move to any smaller value, and while it may also be able to move to larger values, any such move can be reversed by the opponent. So every impartial game is secretly Nim, and Bouton's theorem is the special case where each component is literally a pile ($$g(p) = \operatorname{mex}\{0, \ldots, p - 1\} = p$$).

**Solution**: compute $$g(0), \ldots, g(n)$$ bottom-up, then XOR over the runs. That's $$O(n^2)$$ time and $$O(n)$$ space.

```python
from functools import reduce
from operator import xor

def can_win(current_state: str) -> bool:
    runs = [len(r) for r in current_state.split("-")]
    g = [0] * (max(runs) + 1)
    for k in range(2, len(g)):
        options = {g[i] ^ g[k - 2 - i] for i in range(k - 1)}
        g[k] = next(m for m in range(k) if m not in options)  # mex; <= k - 1 options
    return reduce(xor, (g[r] for r in runs), 0) != 0
```

```cpp
#include <algorithm>
#include <string>
#include <vector>

bool can_win(const std::string& current_state) {
    int n = current_state.size();
    std::vector<int> g(n + 1, 0);
    for (int k = 2; k <= n; k++) {
        std::vector<bool> seen(k, false);  // k - 1 options, so the mex is < k
        for (int i = 0; i <= k - 2; i++)
            if (int v = g[i] ^ g[k - 2 - i]; v < k) seen[v] = true;
        g[k] = std::find(seen.begin(), seen.end(), false) - seen.begin();
    }
    int total = 0, run = 0;
    for (char c : current_state + '-') {
        if (c == '+') {
            run++;
        } else {
            total ^= g[run];
            run = 0;
        }
    }
    return total != 0;
}
```

**Gotchas**:
- It's not about the parity of the number of moves. `"++++"` is a win (flip the middle pair, leaving two single `+`s), but `"+++++"` is a loss: every move leaves runs with Grundy values XORing to 1, so $$g(5) = 0$$.
- The XOR is the whole point. Two runs of 4 pluses each have $$g = 2$$, so `"++++-++++"` is a loss (the second player mirrors you), even though each run alone is a win. Combining components with `or`/`and` of their win/loss bits gives wrong answers.
- A halfway fix that's worth knowing for interviews: memoize on the *sorted multiset of run lengths* instead of the raw string. Runs of length 0 or 1 are dead, and the order of the runs doesn't matter, so this collapses a lot of equivalent strings; but it's still a slower, partial version of the XOR formula above.
- This game is **Dawson's Kayles** (knock down exactly two adjacent pins), and its Grundy sequence $$0, 0, 1, 1, 2, 0, 3, 1, 1, 0, 3, 3, \ldots$$ is eventually periodic: $$g(k + 34) = g(k)$$ for all $$k \ge 53$$. So a 34-entry table plus the first 53 values gives $$O(n)$$, though with runs capped at 20 the periodic part never even kicks in.

# Combinatorics {#combinatorics}

These are counting problems where the obvious approach is to enumerate, or to write a DP over states you invent, and the slick approach is to notice that the thing being counted is a textbook object: Catalan structures, multisets, linear extensions of a tree, derangements.
Most of them want the answer mod $$10^9 + 7$$, which means factorials and binomials mod a prime; that machinery is explained once, in [1735](#count-ways-to-make-array-with-product), and every code block below that needs it builds its own copy.

## 96. Unique Binary Search Trees {#unique-binary-search-trees}

[96](https://leetcode.com/problems/unique-binary-search-trees/) asks how many structurally distinct BSTs store the keys $$1, \dots, n$$ ($$n \le 19$$).
The usual solution is the $$O(n^2)$$ DP "pick a root $$r$$, multiply the counts for the left and right sides"; that DP *is* the Catalan recurrence, so you might as well use the closed form.

**The fact**: the answer is the $$n$$th **Catalan number**

$$C_n = \frac{1}{n + 1}\binom{2n}{n}, \qquad C_0 = 1,\quad C_{n+1} = \sum_{i=0}^{n} C_i C_{n-i} = \frac{2(2n + 1)}{n + 2} C_n.$$

**Why it's true**: a BST on $$1..n$$ is determined by its shape (the keys are forced by the in-order traversal), so we're counting binary trees with $$n$$ nodes.
Choosing the root $$r$$ leaves $$r - 1$$ nodes on the left and $$n - r$$ on the right, which gives the convolution recurrence above, and that recurrence defines the Catalan numbers.
The closed form comes from the generating function $$C(x) = 1 + x C(x)^2$$, or from the cycle lemma: of the $$\binom{2n}{n}$$ sequences of $$n$$ opens and $$n$$ closes, rotating a sequence of $$n$$ opens and $$n + 1$$ closes gives exactly one valid one per $$2n + 1$$ rotations, so $$C_n = \binom{2n+1}{n}/(2n + 1) = \binom{2n}{n}/(n + 1)$$.

**Solution**: use the ratio $$C_{i+1} = C_i \cdot 2(2i + 1)/(i + 2)$$, which is an exact integer division at every step.

```python
from math import comb


def num_trees(n: int) -> int:
    return comb(2 * n, n) // (n + 1)
```

```cpp
int num_trees(int n) {
    long long c = 1;  // C_0
    for (int i = 0; i < n; ++i) c = c * 2 * (2 * i + 1) / (i + 2);  // C_{i+1}
    return (int)c;
}
```

**Gotchas**:
- Multiply before dividing: `c * 2 * (2i + 1)` is divisible by `i + 2`, but `2 * (2i + 1) / (i + 2)` on its own isn't an integer. $$C_{19} = 1767263190$$ fits in an `int`, but the intermediate product doesn't, hence `long long`.
- Same numbers, different costume: [22. Generate Parentheses](https://leetcode.com/problems/generate-parentheses/) produces $$C_n$$ strings, [894. All Possible Full Binary Trees](https://leetcode.com/problems/all-possible-full-binary-trees/) has $$C_{(n-1)/2}$$ trees, and [1259. Handshakes That Don't Cross](https://leetcode.com/problems/handshakes-that-dont-cross/) 🔒 is $$C_{n/2} \bmod 10^9 + 7$$.
- The follow-up [95](https://leetcode.com/problems/unique-binary-search-trees-ii/) asks you to *list* the trees, and no formula saves you there.

## 60. Permutation Sequence {#permutation-sequence}

[60](https://leetcode.com/problems/permutation-sequence/) asks for the $$k$$th permutation (1-indexed, lexicographic order) of $$1, \dots, n$$, with $$n \le 9$$.
Calling `next_permutation` $$k - 1$$ times costs up to $$9! \approx 3.6 \times 10^5$$ steps; you can read the answer off directly.

**The fact**: the **factorial number system** (the **Lehmer code**). Every $$0 \le m < n!$$ has a unique representation

$$m = \sum_{i=1}^{n} d_i \,(i - 1)!, \qquad 0 \le d_i < i,$$

and the $$m$$th permutation (0-indexed) picks, at the step with $$i$$ symbols left, the $$d_i$$th smallest unused symbol.

**Why it's true**: in lex order the permutations come in $$n$$ blocks of $$(n - 1)!$$, one block per first element, so the first element is the $$\lfloor m / (n-1)! \rfloor$$th smallest symbol, and $$m \bmod (n - 1)!$$ is the rank of the rest among the permutations of the remaining $$n - 1$$ symbols.
Recurse. The digits are just repeated `divmod` by $$(n-1)!, (n-2)!, \dots, 0!$$.

**Solution**:

```python
from math import factorial


def get_permutation(n: int, k: int) -> str:
    digits = [str(i) for i in range(1, n + 1)]
    k -= 1  # 0-indexed rank
    out = []
    for i in range(n, 0, -1):
        idx, k = divmod(k, factorial(i - 1))
        out.append(digits.pop(idx))
    return "".join(out)
```

```cpp
#include <string>

std::string get_permutation(int n, int k) {
    std::string digits, out;
    int f = 1;
    for (int i = 1; i <= n; ++i) {
        digits += char('0' + i);
        f *= i;
    }
    --k;  // 0-indexed rank
    for (int i = n; i >= 1; --i) {
        f /= i;  // (i - 1)!
        out += digits[k / f];
        digits.erase(k / f, 1);
        k %= f;
    }
    return out;
}
```

**Gotchas**:
- `k` is 1-indexed; forgetting `k -= 1` gives you the next permutation over.
- `pop`/`erase` from the middle makes this $$O(n^2)$$, which doesn't matter for $$n \le 9$$. For big $$n$$ use a Fenwick tree to find the $$d$$th unused symbol in $$O(\log n)$$.
- Run it backwards (count the smaller unused symbols to the right of each position) and you get the rank of a given permutation, which (in its multiset version) is the core of [1830](https://leetcode.com/problems/minimum-number-of-operations-to-make-string-sorted/).

## 1359. Count All Valid Pickup and Delivery Options {#count-all-valid-pickup-and-delivery-options}

[1359](https://leetcode.com/problems/count-all-valid-pickup-and-delivery-options/) has $$n \le 500$$ orders, each a pickup $$P_i$$ and a delivery $$D_i$$; count the sequences of all $$2n$$ events in which every $$P_i$$ comes before its $$D_i$$, mod $$10^9 + 7$$.
The DP over "how many picked up, how many delivered" works, but there's a closed form.

**The fact**:

$$\#\text{valid} = \frac{(2n)!}{2^n} = \prod_{i=1}^{n} i\,(2i - 1).$$

**Why it's true**: of the $$(2n)!$$ orderings of the $$2n$$ distinct events, swapping $$P_i$$ and $$D_i$$ is an involution that flips whether pair $$i$$ is in order and leaves the other pairs alone, so exactly $$1/2^n$$ of them have every pair in order.
For the product form, build the sequence one order at a time: with $$2(i - 1)$$ events already placed there are $$2i - 1$$ gaps, and $$P_i, D_i$$ go into either the same gap (in one way) or two different gaps ($$\binom{2i-1}{2}$$ ways), for $$2i - 1 + \binom{2i-1}{2} = \binom{2i}{2} = i(2i - 1)$$ total.

**Solution**: the product form needs no division, so no modular inverse.

```python
def count_orders(n: int) -> int:
    ans = 1
    for i in range(1, n + 1):
        ans = ans * i * (2 * i - 1) % 1_000_000_007
    return ans
```

```cpp
int count_orders(int n) {
    const long long MOD = 1'000'000'007;
    long long ans = 1;
    for (long long i = 1; i <= n; ++i) ans = ans * i % MOD * (2 * i - 1) % MOD;
    return (int)ans;
}
```

**Gotchas**:
- Computing $$(2n)! / 2^n$$ mod $$p$$ is fine too, but then the division has to be a multiplication by the inverse of $$2^n$$ (see [1735](#count-ways-to-make-array-with-product)).

## 1641. Count Sorted Vowel Strings {#count-sorted-vowel-strings}

[1641](https://leetcode.com/problems/count-sorted-vowel-strings/) asks how many length-$$n$$ strings over `aeiou` are lexicographically sorted ($$n \le 50$$). The DP "number of strings ending in each vowel" is $$O(5n)$$; the answer is a single binomial.

**The fact**: **stars and bars**. The number of multisets of size $$n$$ drawn from $$m$$ kinds (equivalently, solutions of $$x_1 + \dots + x_m = n$$ in nonnegative integers) is

$$\left(\!\binom{m}{n}\!\right) = \binom{n + m - 1}{m - 1}, \qquad \text{so here the answer is } \binom{n + 4}{4}.$$

**Why it's true**: a sorted string is determined by how many of each vowel it has, i.e., by a multiset.
Write the multiset as $$n$$ stars with $$m - 1$$ bars separating the kinds: with $$n = 5$$, `**|*|**||` is `aaeii` (no `o` or `u`). Every arrangement of the $$n + m - 1$$ symbols is one multiset, and choosing where the $$m - 1$$ bars go is $$\binom{n+m-1}{m-1}$$.

**Solution**:

```python
from math import comb


def count_vowel_strings(n: int) -> int:
    return comb(n + 4, 4)
```

```cpp
int count_vowel_strings(int n) {
    return (n + 1) * (n + 2) * (n + 3) * (n + 4) / 24;
}
```

**Gotchas**:
- The product of four consecutive integers is always divisible by $$4! = 24$$, so the integer division is exact; for $$n = 50$$ the numerator is about $$7.6 \times 10^6$$, nowhere near overflow.
- Stars and bars counts *unordered* selections. The next problem uses it once per prime to count *ordered* arrays, which works because the positions become the kinds.

## 1735. Count Ways to Make Array With Product {#count-ways-to-make-array-with-product}

[1735](https://leetcode.com/problems/count-ways-to-make-array-with-product/) gives up to $$10^4$$ queries $$(n, k)$$, with $$n, k \le 10^4$$, and asks, for each, how many arrays of $$n$$ positive integers have product exactly $$k$$, mod $$10^9 + 7$$.
A DP over divisors per query is slow and fiddly; factoring makes it a product of binomials.

**The fact**: if $$k = \prod_j p_j^{e_j}$$, then

$$\#\{(a_1, \dots, a_n) : a_1 a_2 \cdots a_n = k\} = \prod_j \binom{n - 1 + e_j}{e_j}.$$

**Why it's true**: by unique factorization, an array with product $$k$$ is the same thing as choosing, independently for each prime $$p_j$$, how to split the exponent $$e_j$$ among the $$n$$ positions: $$e_j = x_1 + \dots + x_n$$ with $$x_i \ge 0$$ (so $$p_j^{x_i}$$ divides $$a_i$$).
That's stars and bars with $$e_j$$ stars and $$n$$ kinds (the positions), $$\binom{n - 1 + e_j}{n - 1}$$ ways, and the primes don't interact.

**Binomials mod a prime.** With $$p = 10^9 + 7$$ prime, you can't divide, but **Fermat's little theorem** gives $$a^{p-1} \equiv 1$$ for $$a \not\equiv 0$$, so $$a^{-1} \equiv a^{p-2} \pmod p$$, computable by fast exponentiation (`pow(a, p - 2, p)`, or `pow(a, -1, p)` in Python 3.8+).
To get many binomials, precompute `fact[i]` $$= i! \bmod p$$ up to the largest top argument $$N$$, then *one* inverse `inv[N]` $$= (N!)^{-1}$$, and walk down with `inv[i - 1] = inv[i] * i`; then $$\binom{a}{b} = $$ `fact[a] * inv[b] * inv[a - b]`.
That's $$O(N + \log p)$$ setup and $$O(1)$$ per binomial, and it's valid as long as $$N < p$$ (otherwise $$N!$$ is $$0 \bmod p$$ and you need Lucas's theorem).

**Solution**: trial-divide $$k$$ up to $$\sqrt{k}$$; what's left, if bigger than 1, is a prime with exponent 1 and contributes $$\binom{n}{1} = n$$.
Since $$k \le 10^4 < 2^{14}$$, every exponent is at most 13, so factorials up to $$\max n + 13$$ suffice. In Python the exponent is small enough that bignum `math.comb` is simpler than the tables.

```python
from math import comb


def ways_to_fill_array(queries: list[list[int]]) -> list[int]:
    out = []
    for n, k in queries:
        ways, p = 1, 2
        while p * p <= k:
            e = 0
            while k % p == 0:
                k //= p
                e += 1
            ways = ways * comb(n - 1 + e, e) % 1_000_000_007
            p += 1
        if k > 1:  # one prime left over, exponent 1
            ways = ways * n % 1_000_000_007
        out.append(ways)
    return out
```

```cpp
#include <algorithm>
#include <vector>

std::vector<int> ways_to_fill_array(const std::vector<std::vector<int>>& queries) {
    const long long MOD = 1'000'000'007;
    auto power = [&](long long b, long long e) {
        long long r = 1;
        for (b %= MOD; e > 0; e >>= 1, b = b * b % MOD)
            if (e & 1) r = r * b % MOD;
        return r;
    };
    int top = 13;  // k <= 10^4 < 2^14, so every exponent is <= 13
    for (auto& q : queries) top = std::max(top, q[0] + 13);
    std::vector<long long> fact(top + 1, 1), inv(top + 1, 1);
    for (int i = 1; i <= top; ++i) fact[i] = fact[i - 1] * i % MOD;
    inv[top] = power(fact[top], MOD - 2);
    for (int i = top; i > 0; --i) inv[i - 1] = inv[i] * i % MOD;
    auto binom = [&](int a, int b) { return fact[a] * inv[b] % MOD * inv[a - b] % MOD; };

    std::vector<int> out;
    for (auto& q : queries) {
        int n = q[0], k = q[1];
        long long ways = 1;
        for (int p = 2; p * p <= k; ++p) {
            int e = 0;
            while (k % p == 0) {
                k /= p;
                ++e;
            }
            ways = ways * binom(n - 1 + e, e) % MOD;
        }
        if (k > 1) ways = ways * n % MOD;  // one prime left over, exponent 1
        out.push_back((int)ways);
    }
    return out;
}
```

**Gotchas**:
- Arrays are *ordered* and may contain 1s: $$(2, 3)$$ and $$(3, 2)$$ are different, and $$(1, 6)$$ counts. Both are exactly what the per-position stars and bars counts.
- Don't forget the leftover prime after trial division (e.g., $$k = 660 = 2^2 \cdot 3 \cdot 5 \cdot 11$$ ends the loop with $$k = 11$$).
- Building factorial tables inside the per-query loop is the classic TLE; build them once.

## 1916. Count Ways to Build Rooms in an Ant Colony {#count-ways-to-build-rooms-in-an-ant-colony}

[1916](https://leetcode.com/problems/count-ways-to-build-rooms-in-an-ant-colony/) gives a rooted tree on $$n \le 10^5$$ rooms (`prevRoom[i]` is the parent of room $$i$$, room 0 is the root) and asks for the number of orders to build all the rooms, where a room can be built only after its parent, mod $$10^9 + 7$$.
In other words, count the topological orders of a tree. The natural DP merges children with multinomials at every node; there's a one-line formula.

**The fact**: the **hook-length formula for trees** (Knuth): the number of linear extensions of a rooted tree (orderings where every vertex comes before its descendants) is

$$\frac{n!}{\prod_{v} \text{size}(v)},$$

where $$\text{size}(v)$$ is the number of vertices in $$v$$'s subtree, $$v$$ included.

**Why it's true**: induction on $$n$$. The root must come first. Its children's subtrees $$T_1, \dots, T_c$$ (sizes $$s_1 + \dots + s_c = n - 1$$) don't constrain each other, so a valid order is a valid order of each $$T_i$$, interleaved in any of $$\binom{n-1}{s_1, \dots, s_c} = \frac{(n-1)!}{s_1! \cdots s_c!}$$ ways.
By induction $$T_i$$ has $$s_i! / \prod_{v \in T_i} \text{size}(v)$$ valid orders, so the $$s_i!$$ cancel, leaving $$(n-1)! / \prod_{v \ne \text{root}} \text{size}(v)$$, which is $$n! / \prod_v \text{size}(v)$$ because the root's size is $$n$$.
Read probabilistically: a uniformly random ordering is valid iff each $$v$$ comes first within its own subtree, and these events are independent, each with probability $$1/\text{size}(v)$$.

**Solution**: get subtree sizes without recursion (a path has depth $$10^5$$): BFS from the root gives an order where parents precede children, so walking it backwards pushes each size into its parent.
Then multiply $$n!$$ by the inverse of $$\prod \text{size}(v)$$, one modular inverse total.

```python
def ways_to_build_rooms(prev_room: list[int]) -> int:
    mod = 1_000_000_007
    n = len(prev_room)
    children: list[list[int]] = [[] for _ in range(n)]
    for v in range(1, n):
        children[prev_room[v]].append(v)
    order = [0]
    for u in order:  # BFS: the list grows while we walk it
        order.extend(children[u])
    size = [1] * n
    for v in reversed(order[1:]):  # children before parents
        size[prev_room[v]] += size[v]
    num = den = 1
    for i in range(n):
        num = num * (i + 1) % mod
        den = den * size[i] % mod
    return num * pow(den, mod - 2, mod) % mod
```

```cpp
#include <vector>

int ways_to_build_rooms(const std::vector<int>& prev_room) {
    const long long MOD = 1'000'000'007;
    int n = prev_room.size();
    std::vector<std::vector<int>> children(n);
    for (int v = 1; v < n; ++v) children[prev_room[v]].push_back(v);
    std::vector<int> order{0};
    for (int i = 0; i < (int)order.size(); ++i)  // BFS
        for (int c : children[order[i]]) order.push_back(c);
    std::vector<long long> size(n, 1);
    for (int i = n - 1; i > 0; --i) size[prev_room[order[i]]] += size[order[i]];
    long long num = 1, den = 1;
    for (int i = 0; i < n; ++i) {
        num = num * (i + 1) % MOD;
        den = den * size[i] % MOD;
    }
    long long inv = 1;  // den^(MOD - 2) by fast exponentiation
    for (long long b = den, e = MOD - 2; e > 0; e >>= 1, b = b * b % MOD)
        if (e & 1) inv = inv * b % MOD;
    return num * inv % MOD;
}
```

**Gotchas**:
- `prevRoom[i]` can be larger than `i`, so "iterate $$i$$ from $$n - 1$$ down" doesn't give children before parents; you need a real traversal order.
- Recursive DFS in Python blows the recursion limit (and sometimes the C stack) on the path-shaped test.
- This is special to trees (and forests). For Young diagrams there's the famous Frame-Robinson-Thrall hook-length formula; for general DAGs, counting topological orders is #P-complete (Brightwell and Winkler), so don't go looking for a formula.

## 1569. Number of Ways to Reorder Array to Get Same BST {#number-of-ways-to-reorder-array-to-get-same-bst}

[1569](https://leetcode.com/problems/number-of-ways-to-reorder-array-to-get-same-bst/) gives a permutation `nums` of $$1..n$$ ($$n \le 1000$$), inserted in order into an empty BST, and asks how many *other* orderings of `nums` produce the same BST, mod $$10^9 + 7$$.

**The fact**: an ordering produces the same BST iff every node comes before all of its descendants in that BST, i.e., iff it's a linear extension of the tree. So by the [hook-length formula](#count-ways-to-build-rooms-in-an-ant-colony), the answer is

$$\frac{n!}{\prod_v \text{size}(v)} - 1.$$

Equivalently, the recursion everyone writes: with $$L$$ and $$R$$ nodes in the root's subtrees, $$f(T) = \binom{L + R}{L} f(T_L) f(T_R)$$, then subtract 1 for the original ordering. Unrolled, that recursion is exactly the hook-length product.

**Why it's true**: the first element inserted is the root, so it must come first. After that, elements smaller than the root all go left and larger ones go right, and the two groups never affect each other; the left subtree depends only on the relative order of the smaller elements, and likewise on the right.
So the valid orderings are "root, then any interleaving of a valid left ordering with a valid right ordering": $$\binom{L+R}{L}$$ interleavings, times the recursive counts.

**Solution**: build the BST by plain insertion ($$O(n^2)$$ worst case, fine for $$n \le 1000$$, and no recursion), note that `nums` itself lists every parent before its children, and reuse the size trick from 1916.

```python
def num_of_ways(nums: list[int]) -> int:
    mod = 1_000_000_007
    n = len(nums)
    child = [[0, 0] for _ in range(n + 1)]  # child[v] = [left, right], 0 = none
    parent = [0] * (n + 1)
    for x in nums[1:]:
        u = nums[0]
        while child[u][x > u]:
            u = child[u][x > u]
        child[u][x > u], parent[x] = x, u
    size = [1] * (n + 1)
    for x in reversed(nums[1:]):  # nums is a parents-first order
        size[parent[x]] += size[x]
    num = den = 1
    for i in range(1, n + 1):
        num = num * i % mod
        den = den * size[i] % mod
    return (num * pow(den, mod - 2, mod) - 1) % mod
```

```cpp
#include <array>
#include <vector>

int num_of_ways(const std::vector<int>& nums) {
    const long long MOD = 1'000'000'007;
    int n = nums.size();
    std::vector<std::array<int, 2>> child(n + 1, {0, 0});  // [left, right], 0 = none
    std::vector<int> parent(n + 1, 0);
    for (int i = 1; i < n; ++i) {
        int x = nums[i], u = nums[0];
        while (child[u][x > u]) u = child[u][x > u];
        child[u][x > u] = x;
        parent[x] = u;
    }
    std::vector<long long> size(n + 1, 1);
    for (int i = n - 1; i > 0; --i) size[parent[nums[i]]] += size[nums[i]];
    long long num = 1, den = 1;
    for (int v = 1; v <= n; ++v) {
        num = num * v % MOD;
        den = den * size[v] % MOD;
    }
    long long inv = 1;  // den^(MOD - 2)
    for (long long b = den, e = MOD - 2; e > 0; e >>= 1, b = b * b % MOD)
        if (e & 1) inv = inv * b % MOD;
    return (num * inv % MOD + MOD - 1) % MOD;
}
```

**Gotchas**:
- **Subtract 1** (the problem says "other" orderings), and do it mod $$p$$: if the count is $$\equiv 0$$, the answer is $$p - 1$$, not $$-1$$. Python's `%` handles this; C++'s doesn't, hence `+ MOD - 1`.
- The recursive "split into smaller and larger, recurse" version is $$O(n^2)$$ and recurses $$n$$ deep on sorted input, which is exactly 1000 frames, Python's default limit.
- Sanity check: sorted input gives a path, $$\prod \text{size} = n!$$, and the answer is $$0$$.

## 634. Find the Derangement of An Array {#find-the-derangement-of-an-array}

[634](https://leetcode.com/problems/find-the-derangement-of-an-array/) 🔒 asks for the number of **derangements** of $$n \le 10^6$$ elements (permutations with no fixed point), mod $$10^9 + 7$$.
Brute force is hopeless, and inclusion-exclusion $$D(n) = n! \sum_{i=0}^n (-1)^i / i!$$ needs inverse factorials; there's a two-term recurrence, and an even simpler one-term one.

**The fact**: with $$D(0) = 1$$, $$D(1) = 0$$,

$$D(n) = (n - 1)\big(D(n - 1) + D(n - 2)\big), \qquad\text{equivalently}\qquad D(n) = n\,D(n - 1) + (-1)^n.$$

(And, as a party trick, $$D(n) = \operatorname{round}(n!/e)$$ for $$n \ge 1$$.)

**Why it's true**: in a derangement, element $$n$$ goes to some position $$i \ne n$$ ($$n - 1$$ choices). Then either element $$i$$ goes to position $$n$$ (a swap, and the other $$n - 2$$ elements form any derangement: $$D(n-2)$$), or it doesn't, in which case "element $$i$$ avoids position $$n$$" plays the role of "element $$i$$ avoids position $$i$$" and the $$n - 1$$ elements other than $$n$$ form a derangement onto the remaining positions: $$D(n-1)$$.
For the one-term form, rearrange to $$D(n) - n D(n-1) = -\big(D(n-1) - (n-1) D(n-2)\big)$$, which telescopes down to $$(-1)^{n-1}(D(1) - D(0)) = (-1)^n$$.
The $$n!/e$$ form comes from inclusion-exclusion: the error $$n!\sum_{i > n} (-1)^i/i!$$ has absolute value below $$1/(n+1) \le 1/2$$.

**Solution**: the one-term recurrence needs a single running value.

```python
def find_derangement(n: int) -> int:
    d = 1  # D(0)
    for i in range(1, n + 1):
        d = (i * d + (-1 if i % 2 else 1)) % 1_000_000_007
    return d
```

```cpp
int find_derangement(int n) {
    const long long MOD = 1'000'000'007;
    long long d = 1;  // D(0)
    for (long long i = 1; i <= n; ++i) d = (i * d + (i % 2 ? MOD - 1 : 1)) % MOD;
    return (int)d;
}
```

**Gotchas**:
- In C++, `-1 % MOD` is $$-1$$; add `MOD - 1` instead of subtracting 1.
- `round(factorial(n) / e)` in floating point is wrong from $$n = 19$$ on (a double runs out of mantissa bits), so it's a fun fact, not an algorithm.
- $$D(n)/n! \to 1/e \approx 0.368$$: about 37% of random permutations are derangements, which is also the answer to the "hat-check" problem.

# Gray codes and Josephus {#gray-josephus}

Two families of "count the steps of a process" problems where simulating the process is either exponential or quadratic, and the fix is to notice that the process is a famous sequence (the reflected **Gray code**) or a famous recurrence (**Josephus**).
The trick with both is the same: stop simulating, and find the bijection or the renumbering that makes the process self-similar.

## 89. Gray Code {#gray-code}

[89](https://leetcode.com/problems/gray-code/) asks for any ordering of all $$2^n$$ $$n$$-bit integers, starting at 0, in which consecutive values (including the last and the first) differ in exactly one bit.
You can find one by backtracking, or build it by "reflect and prefix", but there's a closed form.

**The fact**: the **binary-reflected Gray code** is $$g(i) = i \oplus \lfloor i/2 \rfloor$$, i.e. `i ^ (i >> 1)`, and $$g(0), g(1), \ldots, g(2^n - 1)$$ is a cyclic Gray code.

**Why it's true**: going from $$i$$ to $$i + 1$$ flips a block of low bits: if $$i$$ ends in a 0 followed by $$t$$ ones, then $$i \oplus (i + 1) = 2^{t+1} - 1$$.
Since $$g$$ is linear over XOR, $$g(i) \oplus g(i+1) = (2^{t+1} - 1) \oplus (2^t - 1) = 2^t$$: exactly one bit changes.
The wraparound works because $$g(2^n - 1) = 2^{n-1}$$, a single bit.
And $$g$$ is a bijection on $$[0, 2^n)$$ because you can invert it (see the next problem), so every value appears exactly once.

**Solution**:

```python
def gray_code(n: int) -> list[int]:
    return [i ^ (i >> 1) for i in range(1 << n)]
```

```cpp
#include <vector>

std::vector<int> gray_code(int n) {
    std::vector<int> res(1 << n);
    for (int i = 0; i < (1 << n); ++i) res[i] = i ^ (i >> 1);
    return res;
}
```

**Gotchas**:
- The "reflect" construction (take the list for $$n - 1$$, append its reverse with the top bit set) produces *the same* sequence, which is where the name comes from. It's a fine answer too, but the formula is shorter and lets you compute the $$i$$th element directly, which is exactly what the next problem needs.

## 1611. Minimum One Bit Operations to Make Integers Zero {#minimum-one-bit-operations-to-make-integers-zero}

[1611](https://leetcode.com/problems/minimum-one-bit-operations-to-make-integers-zero/) gives you two operations on an integer $$n$$:
1. flip bit 0;
2. flip bit $$i$$, provided bit $$i - 1$$ is 1 and bits $$i - 2, \ldots, 0$$ are all 0.

It asks for the minimum number of operations to turn $$n$$ (up to $$10^9$$) into 0.
BFS works but visits up to $$2^{30}$$ states.

**The fact**: the two operations are exactly the steps of the reflected Gray code, so the answer is the **rank** of $$n$$ in the Gray code sequence, i.e. the **inverse Gray code** $$g^{-1}(n) = n \oplus (n \gg 1) \oplus (n \gg 2) \oplus \cdots$$. Equivalently, bit $$i$$ of the answer is the XOR (parity) of bits $$i$$ and above of $$n$$.

**Why it's true**: there are three steps.

*Each Gray step is a legal operation.*
From above, going from $$g(k)$$ to $$g(k+1)$$ flips bit $$t$$, where $$t$$ is the number of trailing ones of $$k$$.
If $$k$$ is even, $$t = 0$$: that's operation 1.
If $$k$$ is odd, $$k$$ ends in $$0\,1^t$$ with $$t \ge 1$$, and XORing with $$k \gg 1$$ (which ends in $$0\,1^{t-1}$$) shows that $$g(k)$$ ends in $$1\,0^{t-1}$$, i.e. bit $$t - 1$$ is set and everything below it is clear.
Flipping bit $$t$$ is then exactly operation 2.

*The operation graph is a path.*
Both operations are involutions (doing one twice undoes it), so think of an undirected graph on the non-negative integers.
Operation 1 is always available.
Operation 2 is available iff $$n \ne 0$$, and then it's unique: it flips the bit just above the lowest set bit (and for $$n = 1$$, it flips bit 1, giving 3).
So 0 has one neighbor and every other number has exactly two.
The Gray sequence $$g(0), g(1), g(2), \ldots$$ is a walk in this graph that visits every non-negative integer exactly once (since $$g$$ is a bijection), so it uses up both edges at every vertex: the graph *is* that one infinite path, starting at 0.

*Distance on a path is the index difference.*
In a path, the only way from $$n$$ to 0 is to walk back along the path, so the answer is the index $$k$$ with $$g(k) = n$$.

To invert $$g$$: $$n = k \oplus (k \gg 1)$$ says bit $$i$$ of $$n$$ is $$k_i \oplus k_{i+1}$$. Solving from the top down, $$k_i = n_i \oplus k_{i+1} = n_i \oplus n_{i+1} \oplus n_{i+2} \oplus \cdots$$, which is the XOR of all right shifts of $$n$$.

**Worked example**: $$n = 6 = 110_2$$. The Gray sequence starts

| $$k$$ | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| $$g(k)$$ | 000 | 001 | 011 | 010 | 110 |
| step from previous | | op 1 (bit 0) | op 2 (bit 1) | op 1 (bit 0) | op 2 (bit 2) |

so $$6$$ is at index 4, and walking backwards, $$110 \to 010 \to 011 \to 001 \to 000$$ takes 4 operations.
The formula agrees: $$110 \oplus 011 \oplus 001 = 100_2 = 4$$.

**Solution**:

```python
def minimum_one_bit_operations(n: int) -> int:
    ans = 0
    while n:
        ans ^= n
        n >>= 1
    return ans
```

```cpp
int minimum_one_bit_operations(int n) {
    int ans = 0;
    for (; n; n >>= 1) ans ^= n;
    return ans;
}
```

**Gotchas**:
- The commonly posted solution is the recurrence $$f(0) = 0$$, $$f(n) = 2^{k+1} - 1 - f(n \oplus 2^k)$$ where $$2^k$$ is the top bit of $$n$$. It's correct (it's the "reflect" construction run backwards: $$f(2^k) = 2^{k+1} - 1$$, and the upper half of the Gray list is the lower half reversed), but it's the same answer with more ways to get it wrong.
- The XOR-of-shifts can be done in $$O(\log \log n)$$ steps with a prefix-XOR doubling: `n ^= n >> 1; n ^= n >> 2; n ^= n >> 4; n ^= n >> 8; n ^= n >> 16`. Not that 30 iterations was a problem.
- The answer for $$n < 2^{30}$$ is also $$< 2^{30}$$ (the rank stays among the first $$2^{30}$$ Gray codes), so `int` is fine.

## 1823. Find the Winner of the Circular Game {#find-the-winner-of-the-circular-game}

[1823](https://leetcode.com/problems/find-the-winner-of-the-circular-game/) is the **Josephus problem**: $$n$$ people in a circle, count $$k$$ clockwise, remove the $$k$$th, continue counting from the next person, and return the last one standing (1-indexed).
Simulating with a list is $$O(n^2)$$ (fine for $$n \le 500$$), but the recurrence is $$O(n)$$ and three lines.

**The fact**: with 0-indexed positions, the survivor $$J(n, k)$$ satisfies
$$J(1, k) = 0, \qquad J(n, k) = (J(n - 1, k) + k) \bmod n.$$

**Why it's true**: in the first round, person $$(k - 1) \bmod n$$ is removed and counting restarts at person $$k \bmod n$$.
What's left is a circle of $$n - 1$$ people, and if we renumber them so that person $$k \bmod n$$ becomes 0, it's the same game on $$n - 1$$ people.
Its survivor has new label $$J(n - 1, k)$$, and new label $$j$$ is old label $$(j + k) \bmod n$$ (the removed person is the one just before new label 0, so the shift is uniform).

**Solution**:

```python
def find_the_winner(n: int, k: int) -> int:
    j = 0
    for m in range(2, n + 1):
        j = (j + k) % m
    return j + 1
```

```cpp
int find_the_winner(int n, int k) {
    int j = 0;
    for (int m = 2; m <= n; ++m) j = (j + k) % m;
    return j + 1;
}
```

**Gotchas**:
- The recurrence is 0-indexed; the problem is 1-indexed. Add 1 at the end, not in the recurrence.
- Note that $$k$$ may exceed the circle size; the `% m` handles wrapping, so no special case.
- For $$k = 2$$ there's a closed form: write $$n = 2^m + L$$ with $$0 \le L < 2^m$$, then the (1-indexed) survivor is $$2L + 1$$, i.e. "rotate the top bit of $$n$$ to the bottom".
- For huge $$n$$ and small $$k$$ there's an $$O(k \log n)$$ variant that removes $$\lfloor n/k \rfloor$$ people per round, but nothing on LeetCode needs it.

## 390. Elimination Game {#elimination-game}

[390](https://leetcode.com/problems/elimination-game/) starts with $$1, 2, \ldots, n$$ and alternately removes every other number left to right (starting with the first) and then right to left (starting with the last), until one number remains.
$$n$$ goes up to $$10^9$$, so even an $$O(n)$$ simulation is out.

**The fact**: the survivor $$f(n)$$, starting left to right, satisfies
$$f(1) = 1, \qquad f(n) = 2\left(\lfloor n/2 \rfloor + 1 - f(\lfloor n/2 \rfloor)\right),$$
so it's computable in $$O(\log n)$$.

**Why it's true**: after the first left-to-right pass, the survivors are $$2, 4, \ldots, 2m$$ with $$m = \lfloor n/2 \rfloor$$, and the next pass goes right to left.
Divide by 2: that's the list $$1, \ldots, m$$ with the game starting from the *right*.
Now reflect, $$x \mapsto m + 1 - x$$: the reversed list is $$1, \ldots, m$$ again, and starting from the right in the original is starting from the left in the reflection (and the directions keep alternating in lockstep).
So the reflected survivor is $$f(m)$$, the unreflected one is $$m + 1 - f(m)$$, and undoing the halving gives $$2(m + 1 - f(m))$$.

E.g. $$n = 9$$: $$f(1) = 1$$, $$f(2) = 2(2 - 1) = 2$$, $$f(4) = 2(3 - 2) = 2$$, $$f(9) = 2(5 - 2) = 6$$, matching the example ($$1..9 \to 2,4,6,8 \to 2,6 \to 6$$).

**Solution**:

```python
def last_remaining(n: int) -> int:
    return 1 if n == 1 else 2 * (n // 2 + 1 - last_remaining(n // 2))
```

```cpp
int last_remaining(int n) {
    return n == 1 ? 1 : 2 * (n / 2 + 1 - last_remaining(n / 2));
}
```

**Gotchas**:
- The reflection is the whole trick, and it's why this is "Josephus-style": you shrink the problem and *relabel*, rather than simulate.
- The popular alternative tracks the head of the list: keep `head`, `step`, `remaining`, and a direction; the head moves by `step` on every left-to-right pass, and on a right-to-left pass only if `remaining` is odd; then `step *= 2`, `remaining //= 2`. Same $$O(\log n)$$, more state to get wrong.
- Recursion depth is $$\log_2 n \le 30$$, so no stack worries.

# Probability and randomized algorithms {#probability}

These come in two kinds.
Most are "turn one random source into another *exactly*": rejection sampling, reservoir sampling, Fisher-Yates, inverse-CDF sampling.
Each has a tempting version that looks fine, passes small examples, and is subtly non-uniform, so the theorem here is really the uniformity proof.
The last two are probability puzzles where either a symmetry argument or a convergence bound makes the computation collapse.

## 470. Implement Rand10() Using Rand7() {#implement-rand10-using-rand7}

Given `rand7()` (uniform on 1..7), write `rand10()` ([470](https://leetcode.com/problems/implement-rand10-using-rand7/)).
The obvious attempts, `rand7() + rand7()` (triangular), `rand7() * rand7()` (lumpy), and `rand7() % 10` (can't even produce 8, 9, 10), aren't uniform.

**The fact**: **rejection sampling**. If $$X$$ is uniform on a set $$S$$ and $$A \subseteq S$$, then $$X$$ conditioned on $$X \in A$$ is uniform on $$A$$.
So build a uniform variable on a range that's *at least* 10 wide, throw away the excess, and fold what's left onto 1..10.

**Why it's true**: two calls give $$7 \cdot 7 = 49$$ equally likely pairs $$(a, b)$$, and `x = 7 * (a - 1) + b` is a bijection from pairs onto 1..49 (base-7 digits), so `x` is uniform on 1..49.
Conditioned on $$x \le 40$$, each of the 40 values has probability $$1/40$$, and `1 + (x - 1) % 10` maps exactly 4 of them to each output.
Rejecting 41..49 is what makes it work: 49 isn't a multiple of 10, so no fold of all 49 values can be uniform.

**Solution**:

```python
import random


def rand7() -> int:  # LeetCode provides this
    return random.randint(1, 7)


def rand10() -> int:
    while True:
        x = 7 * (rand7() - 1) + rand7()  # uniform on 1..49
        if x <= 40:
            return 1 + (x - 1) % 10
```

```cpp
#include <random>

int rand7() {  // LeetCode provides this
    static std::mt19937 rng{std::random_device{}()};
    return std::uniform_int_distribution<int>{1, 7}(rng);
}

int rand10() {
    while (true) {
        int x = 7 * (rand7() - 1) + rand7();  // uniform on 1..49
        if (x <= 40) return 1 + (x - 1) % 10;
    }
}
```

**Gotchas**:
- The number of rounds is geometric with success probability $$40/49$$, so the expected number of `rand7()` calls is $$2 \cdot 49/40 = 2.45$$. There's no worst-case bound. Every exact solution has this property, because $$10 \nmid 7^k$$ for every $$k$$.
- The follow-up asks you to minimize calls. **Recycle the rejected entropy**: a rejected `x` in 41..49 is uniform on 1..9, so combine it with one more `rand7()` to get 1..63 and keep 1..60. A rejection there leaves 1..3, so combine again to get 1..21 and keep 1..20. That brings the expectation down to $$\approx 2.193$$. The information-theoretic lower bound is $$\log 10 / \log 7 \approx 1.183$$.

## 382. Linked List Random Node and 398. Random Pick Index {#reservoir-sampling}

[382](https://leetcode.com/problems/linked-list-random-node/): return a uniformly random node's value from a linked list.
[398](https://leetcode.com/problems/random-pick-index/): return a uniformly random index `i` with `nums[i] == target`.
The obvious approach, copying to an array (or a `value -> [indices]` map) and picking from it, is honestly fine under today's constraints, and it's faster per query.
The follow-ups ("the list is extremely large and its length is unknown", "use $$O(1)$$ extra space") are what's actually being tested.

**The fact**: **reservoir sampling** (Algorithm R, with a reservoir of size 1). Stream through the items, and replace the current pick with the $$i$$-th item with probability $$1/i$$. After any number $$n$$ of items, the pick is uniform over all $$n$$. You never need to know $$n$$ in advance.

**Why it's true**: item $$i$$ is chosen when it arrives (probability $$1/i$$) and then survives each later item $$j$$ (probability $$1 - 1/j$$). The product telescopes:

$$\Pr[\text{pick} = i] = \frac{1}{i} \cdot \prod_{j=i+1}^{n} \frac{j-1}{j} = \frac{1}{i} \cdot \frac{i}{n} = \frac{1}{n}.$$

Equivalently, by induction: if the pick is uniform over the first $$n-1$$ items, then item $$n$$ takes over with probability $$1/n$$, and each earlier item stays with probability $$\frac{1}{n-1} \cdot \frac{n-1}{n} = \frac{1}{n}$$.
For 398 it's the same algorithm on the filtered stream: $$i$$ counts *matches*, not positions.

**Solution** (382):

```python
import random


class ListNode:
    def __init__(self, val: int = 0, next: "ListNode | None" = None) -> None:
        self.val = val
        self.next = next


class LinkedListRandomNode:
    def __init__(self, head: ListNode | None) -> None:
        self.head = head

    def get_random(self) -> int:
        ans, i, node = 0, 0, self.head
        while node:
            i += 1
            if random.randrange(i) == 0:  # probability 1/i
                ans = node.val
            node = node.next
        return ans
```

```cpp
#include <random>

struct ListNode {
    int val;
    ListNode* next;
    ListNode(int x) : val(x), next(nullptr) {}
};

class LinkedListRandomNode {
    ListNode* head;
    std::mt19937 rng{std::random_device{}()};

public:
    LinkedListRandomNode(ListNode* head) : head(head) {}

    int get_random() {
        int ans = 0, i = 0;  // i = nodes seen before this one
        for (ListNode* node = head; node; node = node->next)
            if (std::uniform_int_distribution<int>{0, i++}(rng) == 0)  // probability 1/(i + 1)
                ans = node->val;
        return ans;
    }
};
```

**Solution** (398):

```python
import random


class RandomPickIndex:
    def __init__(self, nums: list[int]) -> None:
        self.nums = nums

    def pick(self, target: int) -> int:
        ans, count = -1, 0
        for i, x in enumerate(self.nums):
            if x == target:
                count += 1
                if random.randrange(count) == 0:  # probability 1/count
                    ans = i
        return ans
```

```cpp
#include <random>
#include <vector>

class RandomPickIndex {
    std::vector<int> nums;
    std::mt19937 rng{std::random_device{}()};

public:
    RandomPickIndex(std::vector<int>& nums) : nums(nums) {}

    int pick(int target) {
        int ans = -1, count = 0;  // count = matches seen before this one
        for (int i = 0; i < (int)nums.size(); i++)
            if (nums[i] == target && std::uniform_int_distribution<int>{0, count++}(rng) == 0)
                ans = i;  // probability 1/(matches so far)
        return ans;
    }
};
```

**Gotchas**:
- The first item is always taken (`randrange(1) == 0`), so you don't need a special case for it.
- A reservoir of size $$k$$ generalizes this: fill it with the first $$k$$ items, then for item $$i > k$$ draw `j = randrange(i)` and replace slot `j` if `j < k`. Each item ends up in the sample with probability $$k/n$$.
- Reservoir sampling is $$O(n)$$ *per query*. If you get many queries over a fixed array, the index map is $$O(1)$$ per query. Know which one the interviewer wants.

## 384. Shuffle an Array {#shuffle-an-array}

Implement `shuffle()` so that every permutation is equally likely, plus `reset()` ([384](https://leetcode.com/problems/shuffle-an-array/)).
The obvious loop, "for each `i`, swap `a[i]` with `a[randrange(n)]`", looks symmetric, but it's biased.

**The fact**: the **Fisher-Yates (Knuth) shuffle**. For `i` from `n - 1` down to 1, swap `a[i]` with `a[j]`, where `j` is uniform on `0..i` *inclusive*. That produces each of the $$n!$$ permutations with probability exactly $$1/n!$$.

**Why it's true**: step `i` fixes position `i` to a uniformly random element of the not-yet-placed prefix `a[0..i]`.
The choices form $$n \cdot (n-1) \cdots 2 = n!$$ equally likely sequences, and distinct sequences produce distinct permutations (the choice at step `i` determines what lands in slot `i`), so the map is a bijection onto all $$n!$$ permutations.
The naive loop instead has $$n^n$$ equally likely choice sequences.
For uniformity, each permutation would need $$n^n / n!$$ of them, which isn't an integer for $$n \ge 3$$: $$n - 1$$ divides $$n!$$ but shares no factor with $$n^n$$.
For $$n = 3$$, the 27 sequences hit the 6 permutations 4, 5, 5, 5, 4, and 4 times.

**Solution**:

```python
import random


class ShuffleArray:
    def __init__(self, nums: list[int]) -> None:
        self.original = nums[:]
        self.nums = nums[:]

    def reset(self) -> list[int]:
        self.nums = self.original[:]
        return self.nums

    def shuffle(self) -> list[int]:
        a = self.nums
        for i in range(len(a) - 1, 0, -1):
            j = random.randint(0, i)  # inclusive: j == i is allowed
            a[i], a[j] = a[j], a[i]
        return a
```

```cpp
#include <random>
#include <utility>
#include <vector>

class ShuffleArray {
    std::vector<int> original, nums;
    std::mt19937 rng{std::random_device{}()};

public:
    ShuffleArray(std::vector<int>& nums) : original(nums), nums(nums) {}

    std::vector<int> reset() { return nums = original; }

    std::vector<int> shuffle() {
        for (int i = (int)nums.size() - 1; i > 0; i--) {
            int j = std::uniform_int_distribution<int>{0, i}(rng);  // inclusive
            std::swap(nums[i], nums[j]);
        }
        return nums;
    }
};
```

**Gotchas**:
- **`j` must range over `0..i` inclusive.** With `0..i-1` you get **Sattolo's algorithm**, which only produces the $$(n-1)!$$ cyclic permutations (no element ever stays put).
- Keep a copy of the original for `reset()`. Shuffling `self.nums` in place when it aliases the caller's list (or `self.original`) is the usual bug.
- `random.shuffle` and `std::shuffle` are Fisher-Yates. Use them in practice, but the interviewer wants the loop.

## 478. Generate Random Point in a Circle {#generate-random-point-in-a-circle}

Return a uniformly random point inside a circle of radius $$R$$ ([478](https://leetcode.com/problems/generate-random-point-in-a-circle/)).
The obvious polar approach, $$r = R \cdot U$$ and $$\theta = 2\pi V$$ with $$U, V$$ uniform on $$[0, 1)$$, puts half the points within $$R/2$$ of the center, which covers only a quarter of the area.

**The fact**: **inverse transform sampling**. If $$F$$ is a CDF and $$U$$ is uniform on $$[0, 1)$$, then $$F^{-1}(U)$$ has CDF $$F$$. For a uniform point in a disk, the radius has $$F(r) = r^2/R^2$$, so $$r = R\sqrt{U}$$.

**Why it's true**: $$\Pr[F^{-1}(U) \le r] = \Pr[U \le F(r)] = F(r)$$.
For the disk, $$\Pr[\text{dist} \le r]$$ is the area fraction $$\pi r^2 / \pi R^2$$. Solving $$U = r^2/R^2$$ gives $$r = R\sqrt{U}$$.
By rotational symmetry the angle is independent of the radius and uniform.
Equivalently, the density of $$r$$ has to grow like $$2r/R^2$$, because a thin ring at radius $$r$$ has circumference proportional to $$r$$.
Plain $$R \cdot U$$ gives $$r$$ a flat density, which over-samples the small rings.

**Solution**:

```python
import math
import random


class RandomPointInCircle:
    def __init__(self, radius: float, x_center: float, y_center: float) -> None:
        self.radius, self.x, self.y = radius, x_center, y_center

    def rand_point(self) -> list[float]:
        r = self.radius * math.sqrt(random.random())  # NOT radius * random()
        theta = 2 * math.pi * random.random()
        return [self.x + r * math.cos(theta), self.y + r * math.sin(theta)]
```

```cpp
#include <cmath>
#include <numbers>
#include <random>
#include <vector>

class RandomPointInCircle {
    double radius, x, y;
    std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<double> unif{0.0, 1.0};

public:
    RandomPointInCircle(double radius, double x_center, double y_center)
        : radius(radius), x(x_center), y(y_center) {}

    std::vector<double> rand_point() {
        double r = radius * std::sqrt(unif(rng));  // NOT radius * unif(rng)
        double theta = 2 * std::numbers::pi * unif(rng);
        return {x + r * std::cos(theta), y + r * std::sin(theta)};
    }
};
```

**Gotchas**:
- The other correct answer is **rejection sampling**: draw $$(x, y)$$ uniform in the bounding square and retry until $$x^2 + y^2 \le R^2$$. The acceptance rate is $$\pi/4$$, so that's $$4/\pi \approx 1.27$$ tries on average, with no trig or sqrt. It's often the faster of the two.
- The same trick applies in other dimensions: in a $$d$$-ball the radius is $$R \cdot U^{1/d}$$.

## 1227. Airplane Seat Assignment Probability {#airplane-seat-assignment-probability}

$$n$$ passengers board in order. The first has lost their ticket and sits in a uniformly random seat. Everyone after sits in their own seat if it's free, otherwise in a uniformly random free seat. What's the probability the $$n$$-th passenger gets their own seat ([1227](https://leetcode.com/problems/airplane-seat-assignment-probability/))?
The obvious approach is a recurrence over who gets displaced, $$O(n^2)$$ or $$O(n)$$ with prefix sums. It works, but the answer is a constant.

**The fact**: the probability is $$1$$ for $$n = 1$$ and exactly $$\tfrac{1}{2}$$ for every $$n \ge 2$$.

**Why it's true**: whenever someone picks randomly, only two choices matter.
Picking **seat 1** (the lost ticket's seat) ends the chaos: everyone after, including passenger $$n$$, finds their seat free.
Picking **seat $$n$$** dooms passenger $$n$$.
Picking any other seat $$k$$ just hands the problem to passenger $$k$$, who then picks randomly.
Seats 1 and $$n$$ both stay free until one of them is taken, so they're both available at every random pick, and with equal probability.
One of them must be taken before passenger $$n$$ boards (everyone else's seat eventually gets used), so the first of the two to be taken is equally likely to be either, which gives $$\tfrac{1}{2}$$.
The recurrence agrees: if the first passenger takes seat $$k \in [2, n-1]$$, passenger $$k$$ faces the same problem with $$n - k + 1$$ seats, so

$$f(n) = \frac{1}{n} + \frac{1}{n}\sum_{k=2}^{n-1} f(n-k+1),$$

with $$f(2) = \tfrac{1}{2}$$. The arguments $$n - k + 1$$ range over $$2..n-1$$, so by induction $$f(n) = \frac{1}{n}\left(1 + \frac{n-2}{2}\right) = \frac{1}{2}$$.

**Solution**:

```python
def nth_person_gets_nth_seat(n: int) -> float:
    return 1.0 if n == 1 else 0.5
```

```cpp
double nth_person_gets_nth_seat(int n) { return n == 1 ? 1.0 : 0.5; }
```

**Gotchas**:
- **$$n = 1$$ is the trap**: the lone passenger always gets seat 1, so the answer is $$1$$, not $$\tfrac{1}{2}$$.
- The same argument shows that passenger $$k$$ (for $$2 \le k \le n$$) gets their own seat with probability $$\frac{n-k+1}{n-k+2}$$: only seat 1 and seats $$k..n$$ matter, and passenger $$k$$ loses only if seat $$k$$ comes first among those $$n - k + 2$$ seats.

## 808. Soup Servings {#soup-servings}

Two soups A and B each start with $$n$$ mL. Each turn, with probability $$\tfrac14$$ each, serve (A, B) = (100, 0), (75, 25), (50, 50), or (25, 75) mL, or whatever is left. Return $$\Pr[\text{A empties first}] + \tfrac{1}{2}\Pr[\text{both empty at once}]$$ ([808](https://leetcode.com/problems/soup-servings/)).
The obvious memoized DP over (A, B) is fine in units of 25 mL, but $$n$$ goes up to $$10^9$$, so the table would have about $$1.6 \times 10^{15}$$ cells.

**The fact**: the answer never decreases as $$n$$ grows (checked numerically), it tends to 1, and it's **within $$10^{-5}$$ of 1 for every $$n \ge 4451$$** (that's $$\lceil n/25 \rceil \ge 179$$ units). LeetCode accepts answers within $$10^{-5}$$, so for larger $$n$$ just return 1.0.
The often-quoted cutoff of 4800 is safe but loose. At $$n = 4450$$ the answer is $$0.9999894$$, which is just outside the tolerance.

**Why it's true**: each turn takes $$2.5$$ units from A and $$1.5$$ from B on average, so the gap $$B - A$$ drifts up by 1 unit per turn, with bounded steps.
It takes about $$m/2.5$$ turns to empty A, and by then B still has about $$0.4m$$ units left on average, with a standard deviation of only $$O(\sqrt{m})$$.
By a Hoeffding/central-limit bound, the probability that B runs out first decays exponentially in $$m$$.
The exact constant (179 units) isn't something you derive in an interview: you find it by running the DP and watching $$1 - f(m)$$ drop below $$10^{-5}$$.
The table up to 178 units has about $$3 \times 10^4$$ cells, which is trivial.

**Solution**: round up to units of 25 mL (serving 25 mL from a 10 mL remainder empties it, same as a full unit), then memoize.

```python
from functools import cache


def soup_servings(n: int) -> float:
    if n >= 4451:  # answer is within 1e-5 of 1 from here on
        return 1.0
    m = (n + 24) // 25  # units of 25 mL, rounded up

    @cache
    def p(a: int, b: int) -> float:
        if a <= 0 and b <= 0:
            return 0.5
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        return 0.25 * (p(a - 4, b) + p(a - 3, b - 1) + p(a - 2, b - 2) + p(a - 1, b - 3))

    return p(m, m)
```

```cpp
#include <algorithm>
#include <vector>

double soup_servings(int n) {
    if (n >= 4451) return 1.0;  // answer is within 1e-5 of 1 from here on
    int m = (n + 24) / 25;      // units of 25 mL, rounded up
    std::vector<std::vector<double>> p(m + 1, std::vector<double>(m + 1));
    for (int a = 0; a <= m; a++)
        for (int b = 0; b <= m; b++) {
            if (a == 0 || b == 0) {
                p[a][b] = a > 0 ? 0.0 : b > 0 ? 1.0 : 0.5;
                continue;
            }
            for (int k = 1; k <= 4; k++)  // serve k units of A and 4 - k of B
                p[a][b] += 0.25 * p[std::max(0, a - k)][std::max(0, b - 4 + k)];
        }
    return p[m][m];
}
```

**Gotchas**:
- **Round up, not down**: `n = 1` is one unit (answer $$0.625$$), not zero units (which would give $$0.5$$). This is exact: since every serving is a multiple of 25 mL, a remainder $$r > 0$$ survives $$k$$ servings iff $$\lceil r/25 \rceil > k$$.
- $$n = 0$$ means both soups are already empty, so the answer is $$\tfrac{1}{2}$$.
- The operations aren't symmetric: nothing mirrors (100, 0) with (0, 100). That asymmetry is the whole reason the answer tends to 1 instead of $$\tfrac{1}{2}$$.

# Bit tricks {#bit-tricks}

XOR is addition mod 2 in every bit at once, so it's associative, commutative, self-inverse ($$x \oplus x = 0$$), and every XOR equation can be solved for any one of its terms: $$a \oplus b = c \iff a = b \oplus c$$.
Most XOR problems come down to that, plus one or two facts about two's complement and binary prefixes.

## 260. Single Number III {#single-number-iii}

[260](https://leetcode.com/problems/single-number-iii/): every number appears twice except two, $$a \ne b$$, which appear once; find them in $$O(n)$$ time and $$O(1)$$ extra space.
A hash map of counts is easy, but it's $$O(n)$$ space.

**The fact**: in two's complement, `x & -x` is the **lowest set bit** of $$x$$, because $$-x = \lnot x + 1$$: the $$+1$$ ripples through the trailing zeros of $$\lnot x$$ (the trailing zeros of $$x$$, inverted) and stops at the lowest 0 of $$\lnot x$$, which is the lowest 1 of $$x$$. Above that bit, $$-x$$ and $$x$$ are complements, so the AND leaves only that one bit.

**Why it works**: XORing everything cancels the pairs and leaves $$x = a \oplus b \ne 0$$.
Any set bit of $$x$$ is a bit where $$a$$ and $$b$$ differ; take the lowest, $$\ell$$ = `x & -x`.
Split the array by whether `num & ℓ` is set: $$a$$ and $$b$$ land in different groups, and each duplicated pair lands entirely in one group.
So XORing each group gives $$a$$ and $$b$$ separately (in practice, XOR one group and get the other as $$x \oplus a$$).

**Solution**:

```python
from functools import reduce
from operator import xor


def single_number_iii(nums: list[int]) -> list[int]:
    x = reduce(xor, nums)
    low = x & -x
    a = reduce(xor, (v for v in nums if v & low), 0)
    return [a, x ^ a]
```

```cpp
#include <vector>

std::vector<int> single_number_iii(const std::vector<int>& nums) {
    unsigned x = 0;
    for (int v : nums) x ^= unsigned(v);
    unsigned low = x & -x;  // unsigned: well-defined even when x == 0x80000000
    int a = 0, b = 0;
    for (int v : nums) (unsigned(v) & low ? a : b) ^= v;
    return {a, b};
}
```

**Gotchas**:
- In C++, with `int x`, `x & -x` is **undefined behavior** when $$x$$ = `INT_MIN`, since $$-2^{31}$$ doesn't fit in an `int`. And it happens: `[INT_MIN, 0, 1, 1]` has $$a \oplus b$$ = `INT_MIN`. Do the bit twiddling in `unsigned`, where negation is defined mod $$2^{32}$$.
- Python ints are arbitrary precision but act like infinite two's complement for bitwise ops, so `x & -x` works for negative $$x$$ too.
- Any set bit of $$x$$ works for the split; the lowest is just the cheapest to extract.

## 1734. Decode XORed Permutation {#decode-xored-permutation}

[1734](https://leetcode.com/problems/decode-xored-permutation/): `perm` is a permutation of $$1, \ldots, n$$ with $$n$$ odd, and you're given `encoded[i] = perm[i] ^ perm[i + 1]`; recover `perm`.
Once you know `perm[0]`, the rest follows by prefix XOR, so the question is how to find `perm[0]` without trying all $$n$$ candidates (each of which costs $$O(n)$$ to check).

**The fact**: `perm[0]` $$= (1 \oplus 2 \oplus \cdots \oplus n) \oplus$$ `encoded[1]` $$\oplus$$ `encoded[3]` $$\oplus \cdots \oplus$$ `encoded[n - 2]`.

**Why it's true**: the odd-indexed entries are $$(p_1 \oplus p_2), (p_3 \oplus p_4), \ldots, (p_{n-2} \oplus p_{n-1})$$, which tile $$p_1, \ldots, p_{n-1}$$ exactly once each because $$n - 1$$ is even.
Their XOR is everything but $$p_0$$, and since `perm` is a permutation, the XOR of everything is $$1 \oplus \cdots \oplus n$$.

**Why $$n$$ must be odd**: the encoding only sees differences, so `perm` and `perm` XOR $$c$$ (every element XORed with the same constant) have the same `encoded`.
The permutation constraint is what pins down $$c$$, and for odd $$n$$ the XOR of all $$n$$ elements shifts by $$c$$ (an odd number of copies), so knowing the total pins $$c$$ immediately.
For even $$n$$, the $$c$$'s cancel and the total tells you nothing; the encoding can even be ambiguous: for $$n = 2$$, `[1, 2]` and `[2, 1]` both encode to `[3]`, and in general for $$n = 2^k - 2$$, XOR with $$2^k - 1$$ maps $$x \mapsto 2^k - 1 - x$$, which permutes $$1, \ldots, n$$.
(Checking even $$n < 200$$, those are the only ambiguous ones; for other even $$n$$ the answer is unique, but you'd have to search for it.)

**Solution**:

```python
from functools import reduce
from itertools import accumulate
from operator import xor


def decode_xored_permutation(encoded: list[int]) -> list[int]:
    n = len(encoded) + 1
    first = reduce(xor, range(1, n + 1)) ^ reduce(xor, encoded[1::2], 0)
    return list(accumulate(encoded, xor, initial=first))
```

```cpp
#include <vector>

std::vector<int> decode_xored_permutation(const std::vector<int>& encoded) {
    int n = (int)encoded.size() + 1, first = 0;
    for (int i = 1; i <= n; ++i) first ^= i;
    for (int i = 1; i < n - 1; i += 2) first ^= encoded[i];
    std::vector<int> perm{first};
    for (int e : encoded) perm.push_back(perm.back() ^ e);
    return perm;
}
```

**Gotchas**:
- $$1 \oplus \cdots \oplus n$$ has an $$O(1)$$ closed form by $$n \bmod 4$$: $$n, 1, n + 1, 0$$ for remainders $$0, 1, 2, 3$$. Handy, but the loop is already $$O(n)$$ like the rest.
- The odd indices, not the even ones: `encoded[0::2]` covers $$p_0, \ldots, p_{n-1}$$ (all of them), which just gives you back the total.

## 201. Bitwise AND of Numbers Range {#bitwise-and-of-numbers-range}

[201](https://leetcode.com/problems/bitwise-and-of-numbers-range/): return the AND of all integers in $$[\mathit{left}, \mathit{right}]$$, with $$0 \le \mathit{left} \le \mathit{right} < 2^{31}$$.
Looping over the range is up to $$2^{31}$$ iterations.

**The fact**: the answer is the **common binary prefix** of `left` and `right`, followed by zeros.

**Why it's true**: if `left == right` there's nothing to do.
Otherwise let $$p$$ be the highest bit where they differ; `left` has a 0 there and `right` has a 1, and above $$p$$ they agree on some prefix $$P$$.
Every number in between also starts with $$P$$ (it's sandwiched between two numbers that do), so those bits survive.
And the range contains both $$P\,1\,0 \cdots 0$$ and $$P\,0\,1 \cdots 1$$ (the point where bit $$p$$ turns on, and the number just below it), whose AND is $$P\,0\,0 \cdots 0$$: every bit at or below $$p$$ dies.

The number of bits to clear is the bit length of `left ^ right`.

**Solution**:

```python
def range_bitwise_and(left: int, right: int) -> int:
    d = (left ^ right).bit_length()
    return right >> d << d
```

```cpp
#include <bit>

int range_bitwise_and(int left, int right) {
    int d = std::bit_width(unsigned(left ^ right));
    return right >> d << d;
}
```

**Gotchas**:
- The other well-known answer is `while right > left: right &= right - 1` (repeatedly clear the lowest set bit of `right`), which reaches the same prefix; it's at most 31 iterations either way.
- In C++, shifting a 32-bit value by 32 is UB, so if you build a mask like `~0u << d`, make sure $$d < 32$$. Here it's safe: both inputs are below $$2^{31}$$, so $$d \le 31$$.

## 421. Maximum XOR of Two Numbers in an Array {#maximum-xor-of-two-numbers-in-an-array}

[421](https://leetcode.com/problems/maximum-xor-of-two-numbers-in-an-array/): find $$\max_{i,j} a_i \oplus a_j$$ over up to $$2 \cdot 10^5$$ numbers below $$2^{31}$$.
All pairs is $$O(n^2)$$, too slow.

**The fact**: you can build the answer **greedily from the top bit down**: a 1 in bit $$b$$ beats any combination of lower bits ($$2^b > 2^b - 1$$), so at each bit, set it if *any* pair achieves the current prefix with that bit set.
And "does some pair XOR to $$c$$" is a set lookup, because $$x \oplus y = c \iff y = x \oplus c$$.

**Why it works**: after processing bits $$30, \ldots, b + 1$$, `ans` holds the largest achievable value of $$(a_i \oplus a_j) \gg (b + 1)$$.
Try `cand = ans * 2 + 1`: it's achievable for bit $$b$$ iff there are prefixes $$x, y$$ in $$\{a_i \gg b\}$$ with $$x \oplus y = $$ `cand`, i.e. iff `x ^ cand` is in the set for some $$x$$.
If yes, keep it; otherwise the bit is 0 and `ans * 2` is still achievable (by the pair that achieved `ans`).
That's 31 rounds of $$O(n)$$, i.e. $$O(n \log C)$$.

**Solution**:

```python
def find_maximum_xor(nums: list[int]) -> int:
    ans = 0
    for b in reversed(range(31)):
        prefixes = {v >> b for v in nums}
        cand = ans << 1 | 1
        ans = cand if any((p ^ cand) in prefixes for p in prefixes) else ans << 1
    return ans
```

```cpp
#include <unordered_set>
#include <vector>

int find_maximum_xor(const std::vector<int>& nums) {
    int ans = 0;
    for (int b = 30; b >= 0; --b) {
        std::unordered_set<int> prefixes;
        for (int v : nums) prefixes.insert(v >> b);
        int cand = ans << 1 | 1;
        ans <<= 1;
        for (int p : prefixes)
            if (prefixes.count(p ^ cand)) { ans = cand; break; }
    }
    return ans;
}
```

**Gotchas**:
- The **binary trie** version is the same greedy: insert every number bit by bit from the top, then for each number walk down preferring the opposite bit. Same $$O(n \log C)$$, more code, but it generalizes to queries ([1707. Maximum XOR With an Element From Array](https://leetcode.com/problems/maximum-xor-with-an-element-from-array/), offline with sorting).
- Mind operator precedence. Shifts bind tighter than `|`, so `ans << 1 | 1` is fine. But in C++, `==` binds tighter than `^`, so `p ^ cand == q` means `p ^ (cand == q)`; parenthesize. (In Python, comparisons including `in` bind looser than `^`, so `p ^ cand in prefixes` would actually be right, but the parentheses cost nothing.)

# Classic algorithms you just have to know {#classics}

These aren't theorems so much as algorithms with a clever invariant at their core. Every one of them is short once you've seen it, and pretty much impossible to come up with in 45 minutes if you haven't.
The common thread is that the obvious solution is fine on time but wastes something (a hash map, a quadratic scan, a stack), and the classic algorithm gets rid of the waste with one invariant you have to know about in advance.

## 169. Majority Element {#majority-element}

[169](https://leetcode.com/problems/majority-element/) asks for the element that appears more than $$\lfloor n/2 \rfloor$$ times (it's guaranteed to exist).
A `Counter` does it in $$O(n)$$ time and $$O(n)$$ space, and sorting and taking the middle element does it in $$O(n \log n)$$; the follow-up asks for $$O(n)$$ time and $$O(1)$$ space.

**The fact**: **Boyer-Moore majority vote**. Keep one candidate and a counter. On each element: if the counter is 0, adopt the element as the new candidate; then add 1 if the element equals the candidate, else subtract 1. If a majority element exists, it's the final candidate.

**Why it's true**: every decrement cancels one occurrence of the candidate against one occurrence of a *different* value, and when the counter hits zero the prefix so far has been split entirely into such cancelled pairs.
So the algorithm effectively throws away disjoint pairs of distinct elements and keeps whatever survives.
A pair of distinct elements contains at most one copy of the majority element $$m$$, so throwing away $$p$$ pairs removes at most $$p$$ copies of $$m$$ and at least $$p$$ non-$$m$$ elements.
Since $$m$$ outnumbers everything else, it can't run out first, so some copies of $$m$$ survive, and the survivors (the final candidate repeated `count` times) all have the same value.

**Solution**:

```python
def majority_element(nums: list[int]) -> int:
    cand, count = 0, 0
    for x in nums:
        if count == 0:
            cand = x
        count += 1 if x == cand else -1
    return cand
```

```cpp
#include <vector>

int majority_element(const std::vector<int>& nums) {
    int cand = 0, count = 0;
    for (int x : nums) {
        if (count == 0) cand = x;
        count += x == cand ? 1 : -1;
    }
    return cand;
}
```

**Gotchas**:
- The output is only guaranteed correct **if a majority exists**. On `[1, 2, 3]` it returns 3. 169 promises one exists; when it isn't promised, you have to verify with a second counting pass.
- The final `count` is *not* the frequency of the candidate. It's a lower bound on (occurrences of the candidate) minus (everything else).

## 229. Majority Element II {#majority-element-ii}

[229](https://leetcode.com/problems/majority-element-ii/) asks for *all* elements appearing more than $$\lfloor n/3 \rfloor$$ times, again in $$O(1)$$ space.
There are at most two such elements (three of them would add up to more than $$n$$).

**The fact**: the **Misra-Gries** generalization of Boyer-Moore. To find everything with frequency $$> n/k$$, keep $$k - 1$$ (candidate, counter) slots. For each element: if it matches a candidate, bump that counter; else if some slot is empty, put it there with count 1; else decrement *every* counter. Every element with frequency $$> n/k$$ ends up among the candidates, but some candidates may be false positives, so **verify them with a second pass**.

**Why it's true**: same cancellation argument, but now each "decrement everything" step throws away $$k$$ *distinct* elements: the $$k - 1$$ candidates plus the current element.
Each such step removes at least $$k$$ elements, so there are at most $$n/k$$ of them, and each removes at most one copy of any given value.
A value with more than $$n/k$$ copies therefore can't be wiped out, so it's still in a slot at the end.
The converse fails (`[1, 2, 3]` leaves 2 and 3 as candidates), hence the verification pass.
With $$k = 2$$ this is exactly Boyer-Moore.

**Solution**: $$k = 3$$, so two slots:

```python
def majority_element_ii(nums: list[int]) -> list[int]:
    c1, c2, n1, n2 = 0, 1, 0, 0  # distinct dummy candidates
    for x in nums:
        if x == c1:
            n1 += 1
        elif x == c2:
            n2 += 1
        elif n1 == 0:
            c1, n1 = x, 1
        elif n2 == 0:
            c2, n2 = x, 1
        else:
            n1, n2 = n1 - 1, n2 - 1
    return [c for c in (c1, c2) if nums.count(c) > len(nums) // 3]
```

```cpp
#include <algorithm>
#include <iterator>
#include <vector>

std::vector<int> majority_element_ii(const std::vector<int>& nums) {
    int c1 = 0, c2 = 1, n1 = 0, n2 = 0;  // distinct dummy candidates
    for (int x : nums) {
        if (x == c1) n1++;
        else if (x == c2) n2++;
        else if (n1 == 0) c1 = x, n1 = 1;
        else if (n2 == 0) c2 = x, n2 = 1;
        else n1--, n2--;
    }
    std::vector<int> res;
    for (int c : {c1, c2})
        if (std::ranges::count(nums, c) > std::ssize(nums) / 3) res.push_back(c);
    return res;
}
```

**Gotchas**:
- **Check "matches a candidate" before "slot is empty".** If you check `n1 == 0` first, a value already sitting in slot 2 can get copied into slot 1, and now both slots hold the same value, so you report it twice and lose track of the real second answer.
- Start the two candidates at *different* dummy values for the same reason. With the check order above, the two slots then never hold the same value.
- The verification pass is not optional here, unlike in 169: nothing guarantees an answer exists.

## 459. Repeated Substring Pattern {#repeated-substring-pattern}

[459](https://leetcode.com/problems/repeated-substring-pattern/) asks whether `s` is some substring repeated two or more times, like `"abcabc"`.
The obvious solution tries every divisor $$d$$ of $$n$$ and checks `s == s[:d] * (n // d)`, which is $$O(n \cdot \sigma_0(n))$$ (fine, really, but not a one-liner).

**The fact**: `s` is a repetition iff `s` occurs in `(s + s)[1:-1]`, i.e., in `s + s` at some index strictly between $$0$$ and $$n$$.

**Why it's true**: `s` occurs in `s + s` at index $$i$$ exactly when rotating `s` left by $$i$$ gives `s` back, i.e., $$s_j = s_{(j + i) \bmod n}$$ for all $$j$$.
Dropping the first and last characters rules out the trivial matches at $$i = 0$$ and $$i = n$$, so the one-liner asks: *does `s` have a nontrivial rotation equal to itself?*
- If $$s = t^k$$ with $$k \ge 2$$, then rotating by $$\lvert t \rvert$$, which is strictly between 0 and $$n$$, gives `s` back.
- Conversely, the rotations that fix `s` are closed under composition, so they form a subgroup of $$\mathbb{Z}_n$$. If rotation by $$i$$ fixes `s` with $$0 < i < n$$, then so does rotation by $$d = \gcd(i, n)$$ (Bézout: $$d = ai + bn$$, and rotating by $$n$$ does nothing). So $$s_j = s_{j + d}$$ for all $$j$$, i.e., `s` has period $$d$$, where $$d \mid n$$ and $$d \le i < n$$. Hence $$s = (s_{0..d-1})^{n/d}$$ with $$n/d \ge 2$$.

So "nontrivial self-rotation" and "period that divides $$n$$" are the same thing.
There's a second way to see it, via the KMP prefix function, in the [next problem](#longest-happy-prefix).

**Solution**:

```python
def repeated_substring_pattern(s: str) -> bool:
    return s in (s + s)[1:-1]
```

```cpp
#include <string>

bool repeated_substring_pattern(const std::string& s) {
    return (s + s).find(s, 1) < s.size();  // always found at index n; look for an earlier match
}
```

**Gotchas**:
- `s in s + s` is always true. You need the slice (or `find(s, 1)`) to exclude the two trivial matches.
- The library substring search isn't guaranteed linear (CPython's is fast in practice; `std::string::find` is typically $$O(nm)$$ in the worst case). The KMP version below is guaranteed $$O(n)$$.

## 1392. Longest Happy Prefix {#longest-happy-prefix}

[1392](https://leetcode.com/problems/longest-happy-prefix/) asks for the longest proper prefix of `s` that is also a suffix (a **border**).
Trying every length is $$O(n^2)$$ in the worst case (e.g., `"aaa...ab"`, where every comparison runs almost to the end), which times out at $$n = 10^5$$; rolling hashes work but can collide.

**The fact**: the **KMP prefix function**: $$\pi[i]$$ is the length of the longest border of `s[:i + 1]`. It can be computed for every $$i$$ in $$O(n)$$ total, and the answer is `s[:pi[-1]]`.

**Why it's true**: two observations.
1. If `s[:i + 1]` has a border of length $$k + 1$$, chopping off the last character gives a border of length $$k$$ of `s[:i]`, and $$s_i = s_k$$. So the candidates for $$\pi[i]$$ are "a border of `s[:i]`, plus one".
2. The borders of `s[:i]`, from longest to shortest, are $$\pi[i - 1]$$, $$\pi[\pi[i - 1] - 1]$$, ... (a border of a border is a border, and the longest border shorter than $$k$$ is the longest border of the length-$$k$$ prefix).

So walk down that chain until $$s_k = s_i$$ (or $$k = 0$$).
For the running time: $$k$$ goes up by at most 1 per character and every step down the chain decreases it, so there are at most $$n$$ steps down in total.

**Solution**:

```python
def longest_prefix_pi(s: str) -> list[int]:
    pi = [0] * len(s)
    for i in range(1, len(s)):
        k = pi[i - 1]
        while k > 0 and s[i] != s[k]:
            k = pi[k - 1]
        if s[i] == s[k]:
            k += 1
        pi[i] = k
    return pi

def longest_prefix(s: str) -> str:
    return s[:longest_prefix_pi(s)[-1]]
```

```cpp
#include <string>
#include <vector>

std::vector<int> longest_prefix_pi(const std::string& s) {
    int n = s.size();
    std::vector<int> pi(n, 0);
    for (int i = 1; i < n; i++) {
        int k = pi[i - 1];
        while (k > 0 && s[i] != s[k]) k = pi[k - 1];
        if (s[i] == s[k]) k++;
        pi[i] = k;
    }
    return pi;
}

std::string longest_prefix(const std::string& s) {
    return s.substr(0, longest_prefix_pi(s).back());
}
```

**Back to 459**: if the longest border of `s` has length $$b$$, then $$p = n - b$$ is the **smallest period** of `s` (a border of length $$b$$ is the same thing as a period $$n - b$$).
`s` is a repetition iff $$b > 0$$ and $$p \mid n$$.
The "if" direction is clear.
For "only if", suppose `s` has some period $$d \mid n$$ with $$d < n$$, so $$d \le n/2$$. The **Fine-Wilf theorem** says that if a string has periods $$p$$ and $$d$$ and length at least $$p + d - \gcd(p, d)$$, then $$\gcd(p, d)$$ is also a period. Here $$p \le d \le n/2$$, so it applies, and since $$p$$ is the smallest period, $$\gcd(p, d) = p$$, so $$p \mid d \mid n$$.

```python
def repeated_substring_pattern_kmp(s: str) -> bool:
    n, b = len(s), longest_prefix_pi(s)[-1]
    return b > 0 and n % (n - b) == 0
```

```cpp
#include <string>

bool repeated_substring_pattern_kmp(const std::string& s) {
    int n = s.size(), b = longest_prefix_pi(s).back();
    return b > 0 && n % (n - b) == 0;
}
```

**Gotchas**:
- The border must be **proper**. That's why `pi[0] = 0` and the loop starts at 1. Otherwise the whole string is trivially its own border.
- In the 459 check, the `b > 0` matters: if $$b = 0$$ then $$n - b = n$$, and `n % n == 0` would wrongly report `"abc"` as a repetition.

## 5. Longest Palindromic Substring {#longest-palindromic-substring}

[5](https://leetcode.com/problems/longest-palindromic-substring/) asks for the longest palindromic substring of `s`.
Expanding around each of the $$2n - 1$$ centers is $$O(n^2)$$, which passes at $$n \le 1000$$; the DP over `(i, j)` is also $$O(n^2)$$, with $$O(n^2)$$ memory.

**The fact**: **Manacher's algorithm** finds the longest palindrome centered at *every* position in $$O(n)$$ total.
First insert a separator between all characters, `"aba"` becomes `"#a#b#a#"`, so that every palindrome in the new string has odd length and a single center character, and the radius $$p_i$$ of the palindrome centered at index $$i$$ of the new string equals the length of the corresponding palindrome in `s`.
Then sweep left to right, keeping the palindrome $$[c - p_c, c + p_c]$$ whose right end $$r = c + p_c$$ is furthest right so far.

**Why it's true**: inside $$[c - p_c, r]$$ the string is symmetric about $$c$$, so the palindrome centered at $$i$$ (for $$c < i < r$$) looks like the one centered at its mirror $$2c - i$$, at least up to the boundary $$r$$. That gives the head start $$p_i \ge \min(r - i, p_{2c - i})$$ for free, and then you expand naively from there.
For the running time: if the mirrored palindrome fits strictly inside the window, the first expansion step fails (otherwise the big palindrome would have been longer), so you do $$O(1)$$ work. Otherwise the palindrome at $$i$$ reaches at least to $$r$$, each successful expansion pushes the new right end past $$r$$, and then $$r$$ is updated to that new right end. Since $$r$$ only moves right, there are at most $$n$$ successful expansions in total.

**Solution**: `^` and `$` are sentinels at the two ends, so the expansion loop never needs a bounds check.

```python
def longest_palindrome(s: str) -> str:
    t = "^#" + "#".join(s) + "#$"
    p = [0] * len(t)
    c = r = 0
    for i in range(1, len(t) - 1):
        if i < r:
            p[i] = min(r - i, p[2 * c - i])
        while t[i + p[i] + 1] == t[i - p[i] - 1]:
            p[i] += 1
        if i + p[i] > r:
            c, r = i, i + p[i]
    center = max(range(len(t)), key=p.__getitem__)
    start = (center - p[center]) // 2
    return s[start:start + p[center]]
```

```cpp
#include <algorithm>
#include <string>
#include <vector>

std::string longest_palindrome(const std::string& s) {
    std::string t = "^#";
    for (char ch : s) {
        t += ch;
        t += '#';
    }
    t += '$';
    int n = t.size(), c = 0, r = 0;
    std::vector<int> p(n, 0);
    for (int i = 1; i < n - 1; i++) {
        if (i < r) p[i] = std::min(r - i, p[2 * c - i]);
        while (t[i + p[i] + 1] == t[i - p[i] - 1]) p[i]++;
        if (i + p[i] > r) c = i, r = i + p[i];
    }
    int center = std::max_element(p.begin(), p.end()) - p.begin();
    return s.substr((center - p[center]) / 2, p[center]);
}
```

The index arithmetic at the end: `s[k]` sits at `t[2k + 2]`, and a maximal palindrome in `t` starts and ends with `#` (at odd indices), so its first real character is at `t[center - p + 1]`, i.e., `s[(center - p) // 2]`.

**Gotchas**:
- The sentinels and separator must not occur in `s`. That's guaranteed here (`s` is letters and digits), but in general pick characters outside the alphabet, or do explicit bounds checks.
- In an interview, expand-around-center is the right first answer. Manacher is the follow-up.
- The "two arrays" version (odd and even palindromes separately, no separators) is equivalent but has twice as many off-by-ones.

## 99. Recover Binary Search Tree {#recover-binary-search-tree}

In [99](https://leetcode.com/problems/recover-binary-search-tree/), exactly two nodes of a BST have had their values swapped; fix the tree without changing its structure.
An inorder traversal finds them, but a recursive or stack-based traversal uses $$O(h)$$ space, and the follow-up asks for $$O(1)$$.

**The fact**: two facts, actually.
1. Swapping two elements of a sorted sequence creates either one adjacent inversion (if they were neighbors) or two. The swapped elements are the **left element of the first inversion** and the **right element of the last inversion**.
2. **Morris traversal** does an inorder traversal in $$O(1)$$ extra space by temporarily threading each node's inorder predecessor's (null) right pointer back to the node itself, and removing each thread on the way back.

**Why it's true**: for (1), if $$a_i$$ and $$a_j$$ ($$i < j$$) are swapped, then $$a_j$$ now sits at position $$i$$ and is bigger than its right neighbor, and $$a_i$$ sits at position $$j$$ and is smaller than its left neighbor; every other adjacent pair is still in order. If $$j = i + 1$$, those are the same inversion.
For (2), when you arrive at a node `cur` with a left subtree, walk to its inorder predecessor `pred` (the rightmost node of the left subtree). If `pred.right` is null, this is the first visit: set `pred.right = cur` and go left. Later, the traversal of the left subtree finishes at `pred`, follows the thread back to `cur`, and the predecessor walk now finds `pred.right == cur`. That's how you know the left subtree is done: remove the thread, visit `cur`, go right.
Each edge is walked at most a constant number of times by the predecessor searches, so the whole thing is $$O(n)$$ time.

**Solution**:

```python
class TreeNode:
    def __init__(self, val: int = 0, left: "TreeNode | None" = None,
                 right: "TreeNode | None" = None) -> None:
        self.val = val
        self.left = left
        self.right = right

def recover_tree(root: TreeNode | None) -> None:
    first: TreeNode | None = None
    second: TreeNode | None = None
    prev: TreeNode | None = None
    cur = root
    while cur is not None:
        if cur.left is not None:
            pred = cur.left
            while pred.right is not None and pred.right is not cur:
                pred = pred.right
            if pred.right is None:  # first visit: thread and go left
                pred.right = cur
                cur = cur.left
                continue
            pred.right = None  # second visit: left subtree done, unthread
        # visit cur
        if prev is not None and prev.val > cur.val:
            if first is None:
                first = prev
            second = cur
        prev = cur
        cur = cur.right
    if first is not None and second is not None:
        first.val, second.val = second.val, first.val
```

```cpp
#include <utility>

struct TreeNode {
    int val;
    TreeNode* left;
    TreeNode* right;
    TreeNode(int x = 0, TreeNode* l = nullptr, TreeNode* r = nullptr)
        : val(x), left(l), right(r) {}
};

void recover_tree(TreeNode* root) {
    TreeNode *first = nullptr, *second = nullptr, *prev = nullptr, *cur = root;
    while (cur) {
        if (cur->left) {
            TreeNode* pred = cur->left;
            while (pred->right && pred->right != cur) pred = pred->right;
            if (!pred->right) {  // first visit: thread and go left
                pred->right = cur;
                cur = cur->left;
                continue;
            }
            pred->right = nullptr;  // second visit: left subtree done, unthread
        }
        if (prev && prev->val > cur->val) {
            if (!first) first = prev;
            second = cur;
        }
        prev = cur;
        cur = cur->right;
    }
    if (first) std::swap(first->val, second->val);
}
```

**Gotchas**:
- **Don't stop at the first inversion**, and don't assume there are two: set `second` on *every* inversion, and set `first` only once. That handles the adjacent case, where there's only one inversion.
- **Don't `break` out of the Morris loop early**, even once you've found both nodes. Any threads you haven't reached yet are still in the tree, and the result isn't a tree anymore (it has cycles).
- The predecessor walk must stop at `pred.right is cur` as well as at null, or it follows the thread back around and loops forever.

## 1185. Day of the Week {#day-of-the-week}

[1185](https://leetcode.com/problems/day-of-the-week/) asks for the day of the week of a date between 1971 and 2100.
There's no real "slow" approach here; the question is whether you know a formula or have to build one.

**The fact**: **Zeller's congruence**. Treat January and February as months 13 and 14 of the *previous* year, write that year as $$100J + K$$ with $$0 \le K < 100$$, and then

$$h = \left(q + \left\lfloor \frac{13(m + 1)}{5} \right\rfloor + K + \left\lfloor \frac{K}{4} \right\rfloor + \left\lfloor \frac{J}{4} \right\rfloor + 5J\right) \bmod 7,$$

where $$q$$ is the day of the month, $$m \in [3, 14]$$ the month, and $$h = 0$$ means Saturday, $$1$$ Sunday, ..., $$6$$ Friday.
The alternative is to count days: from a reference date you know (1971-01-01 was a Friday), add 365 or 366 per year and the month lengths, and take the total mod 7.

**Why it's true**: it *is* the day count, done mod 7 and in closed form.
- **Years**: $$365 \equiv 1 \pmod 7$$, so each year shifts the weekday by 1, plus 1 more per leap day. Starting the year in March puts February 29 at the *end* of the year, so the number of leap days before year $$Y$$'s March is just the Gregorian count $$\lfloor Y/4 \rfloor - \lfloor Y/100 \rfloor + \lfloor Y/400 \rfloor$$ (up to a constant). With $$Y = 100J + K$$ and $$100 \equiv 2$$, that's $$Y + \lfloor Y/4 \rfloor - \lfloor Y/100 \rfloor + \lfloor Y/400 \rfloor \equiv (2J + K) + (25J + \lfloor K/4 \rfloor) - J + \lfloor J/4 \rfloor \equiv 5J + K + \lfloor K/4 \rfloor + \lfloor J/4 \rfloor$$.
- **Months**: the month lengths March through January are 31, 30, 31, 30, 31, 31, 30, 31, 30, 31, 31, i.e., 28 plus 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 3, and those are exactly the successive differences of $$\lfloor 13(m + 1)/5 \rfloor$$ for $$m = 3, \ldots, 14$$. (The step $$13/5 = 2.6$$ is the average excess over 28 days; the floor rounds it up or down in exactly the right months. That's the whole reason for starting the year in March: February doesn't fit the pattern.)
- The constants all get absorbed into the "$$0 =$$ Saturday" convention.

**Solution**:

```python
def day_of_the_week(day: int, month: int, year: int) -> str:
    if month < 3:
        month += 12
        year -= 1
    k, j = year % 100, year // 100
    h = (day + 13 * (month + 1) // 5 + k + k // 4 + j // 4 + 5 * j) % 7
    return ["Saturday", "Sunday", "Monday", "Tuesday",
            "Wednesday", "Thursday", "Friday"][h]
```

```cpp
#include <string>

std::string day_of_the_week(int day, int month, int year) {
    static const char* const names[] = {"Saturday", "Sunday", "Monday", "Tuesday",
                                        "Wednesday", "Thursday", "Friday"};
    if (month < 3) {
        month += 12;
        year--;
    }
    int k = year % 100, j = year / 100;
    int h = (day + 13 * (month + 1) / 5 + k + k / 4 + j / 4 + 5 * j) % 7;
    return names[h];
}
```

**Gotchas**:
- **The leap-year rule**: divisible by 4, except centuries, unless divisible by 400. 2000 is a leap year, and **2100 is not**, and 2100 is inside LeetCode's range, so "every 4 years" fails at the very end of it.
- You'll often see the year term written $$-2J$$ instead of $$+5J$$ (they're congruent mod 7). In C++, Java, etc., that makes the sum potentially negative, and `%` of a negative number is negative, so you index out of bounds. Use $$+5J$$, or add 7 before taking `%`.
- Writing `13 * (month + 1) // 5` as `13 // 5 * (month + 1)` (or using float division) silently gives wrong answers. The floor has to happen after the multiplication.

# Computational geometry {#geometry}

LeetCode has only a handful of geometry problems, and they're nearly all the same trap: the textbook algorithm is short, but you won't come up with it under time pressure, and the floating-point details will catch you even if you do.
The one primitive you need is the **orientation test**: for points $$o, a, b$$, the cross product $$\text{cross}(o, a, b) = (a_x - o_x)(b_y - o_y) - (a_y - o_y)(b_x - o_x)$$ is positive if $$o \to a \to b$$ turns left (counterclockwise), negative if it turns right, and zero if the three are collinear.
On integer inputs it's exact, so whenever you can phrase a question as an orientation test, do that instead of comparing angles or slopes.

## 587. Erect the Fence {#erect-the-fence}

Given up to 3000 trees on an integer grid, return every tree on the fence, i.e., every point on the boundary of the **convex hull** ([587](https://leetcode.com/problems/erect-the-fence/)).
"Every tree on the boundary" includes trees in the middle of a straight stretch of fence, which is the twist: most hull code throws those away.
Checking every point against every pair of points is $$O(n^3)$$.

**The fact**: **Andrew's monotone chain** builds the hull in $$O(n \log n)$$. Sort the points lexicographically, sweep left to right building the lower hull, then sweep right to left building the upper hull. During each sweep, before pushing a point $$p$$, pop the top of the stack while the last two stack points and $$p$$ make a *right* turn.

**Why it's true**: the leftmost and rightmost points (in sorted order) are on the hull and split its boundary into a lower chain and an upper chain, each of which is monotone in $$x$$. Going left to right along the lower chain, every turn is a left turn (the hull is convex). Each sweep maintains the invariant that the stack is the lower hull of the points seen so far: a new point $$p$$ is the rightmost seen so far, so it's on that hull, and the top of the stack has to go exactly when it ends up above the segment from its predecessor to $$p$$, i.e., when the stack's last two points and $$p$$ turn right. Every point is pushed and popped at most once, so after the sort each sweep is linear.

**Solution**: the standard version pops on `cross <= 0`, which removes collinear points. Pop only on a strict right turn (`cross < 0`) and the collinear points stay on the stack. The two chains share their endpoints, and if all the points are collinear, each chain contains every point, so deduplicate at the end.

```python
def outer_trees(trees: list[list[int]]) -> list[list[int]]:
    Point = tuple[int, int]

    def cross(o: Point, a: Point, b: Point) -> int:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def chain(pts: list[Point]) -> list[Point]:
        stack: list[Point] = []
        for p in pts:
            while len(stack) >= 2 and cross(stack[-2], stack[-1], p) < 0:
                stack.pop()
            stack.append(p)
        return stack

    pts = sorted((x, y) for x, y in trees)
    return [list(p) for p in set(chain(pts) + chain(pts[::-1]))]
```

```cpp
#include <algorithm>
#include <vector>

std::vector<std::vector<int>> outer_trees(std::vector<std::vector<int>> trees) {
    auto cross = [](const std::vector<int>& o, const std::vector<int>& a,
                    const std::vector<int>& b) {
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
    };
    std::sort(trees.begin(), trees.end());
    std::vector<std::vector<int>> hull;
    for (int pass = 0; pass < 2; ++pass) {  // lower chain, then upper chain
        size_t base = hull.size();
        for (const auto& p : trees) {
            while (hull.size() >= base + 2 && cross(hull[hull.size() - 2], hull.back(), p) < 0)
                hull.pop_back();
            hull.push_back(p);
        }
        std::reverse(trees.begin(), trees.end());
    }
    std::sort(hull.begin(), hull.end());
    hull.erase(std::unique(hull.begin(), hull.end()), hull.end());
    return hull;
}
```

**Gotchas**:
- **Sort lexicographically by $$(x, y)$$, not just by $$x$$.** Ties in $$x$$ (vertical edges) have to be ordered by $$y$$, or the chains come out wrong.
- The dedup isn't cosmetic. When every point is collinear, nothing is ever popped, and each chain returns every point.
- Jarvis march (gift wrapping) also works and keeps collinear points easily, but it's $$O(nh)$$, and choosing among collinear candidates is fiddly.

## 1515. Best Position for a Service Centre {#best-position-for-a-service-centre}

Find the point that minimizes the sum of Euclidean distances to $$n \le 50$$ given points, and return that minimum sum, to within $$10^{-5}$$ ([1515](https://leetcode.com/problems/best-position-for-a-service-centre/)).
For squared distances the answer would be the centroid. For plain distances it's the **geometric median**, and there's no formula for it (for five or more points it generally can't even be written with radicals; Bajaj, 1988), so you have to iterate.
Small cases do have closed forms, though. For 3 points it's the **Fermat-Torricelli point**: the point from which every side subtends 120°, or, if some angle of the triangle is at least 120°, that angle's vertex. For 4 points it's where the diagonals cross if the points form a convex quadrilateral, and otherwise it's the point that lies inside the triangle formed by the other three.

**The fact**: $$f(y) = \sum_i \lVert y - x_i \rVert$$ is convex, so any local minimum is global. Away from the data points, $$\nabla f(y) = \sum_i (y - x_i) / \lVert y - x_i \rVert$$, and setting it to zero and solving for the $$y$$ in the numerator gives **Weiszfeld's algorithm**, the fixed-point iteration

$$y_{k+1} = \frac{\sum_i x_i / d_i}{\sum_i 1 / d_i}, \qquad d_i = \lVert y_k - x_i \rVert.$$

**Why it's true**: each term of $$f$$ is a norm composed with a translation, so $$f$$ is a sum of convex functions. If the points aren't all collinear it's strictly convex, and the median is unique. Weiszfeld is a **majorize-minimize** method: by AM-GM, $$\lVert y - x_i \rVert \le \frac{\lVert y - x_i \rVert^2}{2 d_i} + \frac{d_i}{2}$$, with equality at $$y = y_k$$. The right-hand side summed over $$i$$ is a quadratic in $$y$$, and its minimizer is exactly $$y_{k+1}$$, so $$f(y_{k+1}) \le f(y_k)$$, and the iterates converge to the median (Kuhn), provided they never land on a data point.

**That's the pitfall**: if $$y_k = x_j$$ then $$d_j = 0$$ and the update divides by zero. This isn't hypothetical on integer inputs: the centroid you start from can easily be a data point. The common fix of adding $$\varepsilon$$ to every $$d_i$$ hides the crash but not the problem: $$x_j$$ gets weight $$1/\varepsilon$$, so the next iterate moves only about $$\varepsilon$$, and the usual "stop when the step is tiny" rule stops right there, even when $$x_j$$ isn't the median. (For $$(9,1), (12,0), (12,1), (12,2), (0,1)$$ the centroid is $$(9, 1)$$, where $$f \approx 18.32$$, but the true minimum is $$\approx 16.73$$.) What you actually need is the optimality test at a data point: $$x_j$$ is the median iff the pull of the other points, $$R_j = \sum_{x_i \ne x_j} (x_i - x_j) / \lVert x_i - x_j \rVert$$, has length at most the number of copies of $$x_j$$ ($$f$$ has a cone-shaped kink there, so a small enough pull can't move you off it). The **Vardi-Zhang** modification builds that test into the update: with $$\eta$$ copies of $$x_j$$ at $$y_k$$, $$\tilde T$$ the Weiszfeld step over the other points, and $$r = \lVert R \rVert$$,

$$y_{k+1} = \left(1 - \min\left(1, \tfrac{\eta}{r}\right)\right) \tilde T + \min\left(1, \tfrac{\eta}{r}\right) y_k.$$

If $$y_k$$ isn't a data point, $$\eta = 0$$ and this is plain Weiszfeld. If it's an optimal data point, $$r \le \eta$$ and $$y_k$$ is a fixed point. Otherwise it steps off toward $$\tilde T$$.

**Solution**: start at the centroid and iterate Vardi-Zhang until the step is tiny.

```python
import math


def get_min_dist_sum(positions: list[list[int]]) -> float:
    pts = [(float(a), float(b)) for a, b in positions]
    x = sum(a for a, _ in pts) / len(pts)
    y = sum(b for _, b in pts) / len(pts)
    for _ in range(10_000):
        eta, w, tx, ty, rx, ry = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        for a, b in pts:
            d = math.hypot(a - x, b - y)
            if d < 1e-12:  # the iterate sits on this data point
                eta += 1
                continue
            w += 1 / d
            tx, ty = tx + a / d, ty + b / d
            rx, ry = rx + (a - x) / d, ry + (b - y) / d
        r = math.hypot(rx, ry)
        if w == 0 or r <= eta:  # all points coincide, or y is an optimal data point
            break
        g = eta / r
        nx, ny = (1 - g) * tx / w + g * x, (1 - g) * ty / w + g * y
        done = math.hypot(nx - x, ny - y) < 1e-10
        x, y = nx, ny
        if done:
            break
    return sum(math.hypot(a - x, b - y) for a, b in pts)
```

```cpp
#include <cmath>
#include <vector>

double get_min_dist_sum(const std::vector<std::vector<int>>& positions) {
    double x = 0, y = 0;
    for (const auto& p : positions) x += p[0], y += p[1];
    x /= positions.size(), y /= positions.size();
    for (int it = 0; it < 10000; ++it) {
        int eta = 0;
        double w = 0, tx = 0, ty = 0, rx = 0, ry = 0;
        for (const auto& p : positions) {
            double d = std::hypot(p[0] - x, p[1] - y);
            if (d < 1e-12) { ++eta; continue; }  // the iterate sits on this data point
            w += 1 / d;
            tx += p[0] / d, ty += p[1] / d;
            rx += (p[0] - x) / d, ry += (p[1] - y) / d;
        }
        double r = std::hypot(rx, ry);
        if (w == 0 || r <= eta) break;  // all points coincide, or y is an optimal data point
        double g = eta / r;
        double nx = (1 - g) * tx / w + g * x, ny = (1 - g) * ty / w + g * y;
        bool done = std::hypot(nx - x, ny - y) < 1e-10;
        x = nx, y = ny;
        if (done) break;
    }
    double total = 0;
    for (const auto& p : positions) total += std::hypot(p[0] - x, p[1] - y);
    return total;
}
```

**Gotchas**:
- The popular alternative is a **shrinking-step search**: from the centroid, try moving a step $$s$$ in each of the four axis directions, take any move that improves $$f$$, otherwise halve $$s$$, and stop when $$s < 10^{-7}$$. Convexity is what makes "no neighbor is better" mean "we're done", but only where $$f$$ is smooth. At a data point $$f$$ has a kink, and the descent directions can form a narrow cone that misses all four axes, and if the search ever lands there, it halves its step until it quits at a point that isn't optimal. It's usually fine in practice, but Vardi-Zhang doesn't have that failure mode.
- Convexity also justifies a nested ternary search: the minimum over $$y$$ for a fixed $$x$$ is a convex function of $$x$$. It's slower ($$O(n \cdot \text{iters}^2)$$) but very hard to get wrong, which is why the tests use it as the reference.
- Collinear inputs make $$f$$ flat along a segment (two points: anywhere between them). The returned *value* is still unique, which is why the problem asks for the value and not the point.

## 1453. Maximum Number of Darts Inside of a Circular Dartboard {#maximum-number-of-darts-inside-of-a-circular-dartboard}

Given $$n \le 100$$ darts and a radius $$r$$, place a circle of radius $$r$$ to cover as many darts as possible, counting darts on the boundary ([1453](https://leetcode.com/problems/maximum-number-of-darts-inside-of-a-circular-dartboard/)).
The center can be anywhere in the plane, so there's nothing to enumerate until you shrink the search space.

**The fact**: if the answer is at least 2, some optimal circle has **two darts on its boundary**. There are at most two radius-$$r$$ circles through a given pair of points at distance $$d \le 2r$$, so trying both for every pair and counting covered darts is $$O(n^3)$$.

**Why it's true**: take an optimal circle covering a set $$S$$ of darts, $$\lvert S \rvert \ge 2$$. Translate it (say, straight toward one of the darts) until a dart $$p \in S$$ reaches the boundary; every other dart of $$S$$ is still inside. Now rotate the center around $$p$$, which keeps $$p$$ on the boundary. For each other dart $$q \in S$$, the centers that cover $$q$$ form the disk $$D(q, r)$$, and the circle of radius $$r$$ around $$p$$ that the center travels along can't fit inside $$D(q, r)$$ (the two have the same radius, and $$q \ne p$$). So the center eventually leaves some $$D(q, r)$$, and at the first such moment that $$q$$ is on the boundary and all of $$S$$ is still covered. Equivalently: the answer is the deepest point of the arrangement of disks $$D(x_i, r)$$, and the depth is maximized at a vertex of the arrangement, where two of the circles cross.

**Solution**: for points $$a, b$$ at distance $$d$$, the two centers lie on the perpendicular bisector, at distance $$h = \sqrt{r^2 - d^2/4}$$ from the midpoint.

```python
import math


def num_points(darts: list[list[int]], r: int) -> int:
    best = 1
    for i, (x1, y1) in enumerate(darts):
        for x2, y2 in darts[i + 1 :]:
            dx, dy = x2 - x1, y2 - y1
            d = math.hypot(dx, dy)
            if d > 2 * r:
                continue
            h = math.sqrt(max(0.0, r * r - d * d / 4))
            for s in (1, -1):
                cx = (x1 + x2) / 2 - s * h * dy / d
                cy = (y1 + y2) / 2 + s * h * dx / d
                best = max(best, sum(math.hypot(x - cx, y - cy) <= r + 1e-7 for x, y in darts))
    return best
```

```cpp
#include <algorithm>
#include <cmath>
#include <vector>

int num_points(const std::vector<std::vector<int>>& darts, int r) {
    int n = darts.size(), best = 1;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double dx = darts[j][0] - darts[i][0], dy = darts[j][1] - darts[i][1];
            double d = std::hypot(dx, dy);
            if (d > 2.0 * r) continue;
            double h = std::sqrt(std::max(0.0, 1.0 * r * r - d * d / 4));
            for (int s : {1, -1}) {
                double cx = (darts[i][0] + darts[j][0]) / 2.0 - s * h * dy / d;
                double cy = (darts[i][1] + darts[j][1]) / 2.0 + s * h * dx / d;
                int cnt = 0;
                for (const auto& p : darts) cnt += std::hypot(p[0] - cx, p[1] - cy) <= r + 1e-7;
                best = std::max(best, cnt);
            }
        }
    }
    return best;
}
```

**Gotchas**:
- **Start `best` at 1**, not 0: a single dart, or darts pairwise more than $$2r$$ apart, never produce a candidate circle.
- The boundary counts, so compare with a tolerance ($$r + 10^{-7}$$). The two darts that define the circle sit exactly on it, and float error alone can push them out.
- The **angular sweep** gets $$O(n^2 \log n)$$: fix a dart $$p$$ to sit on the boundary; each other dart $$q$$ within $$2r$$ is covered while the center's angle around $$p$$ is in an interval of half-width $$\arccos(d/2r)$$ around the direction of $$q$$. Sort the $$2(n-1)$$ interval endpoints (entries before exits on ties) and sweep for the maximum overlap.

## 1610. Maximum Number of Visible Points {#maximum-number-of-visible-points}

You stand at `location` and can rotate, and you see every point within a field of view of `angle` degrees (boundaries included); maximize the number of points you see at once ([1610](https://leetcode.com/problems/maximum-number-of-visible-points/)).
Trying every starting direction and counting is $$O(n^2)$$ with $$n$$ up to $$10^5$$.

**The fact**: only the *direction* of each point matters, so convert to polar angles with `atan2`, sort, and this is the "longest window with `max - min <= angle`" problem, solved by a **sliding window** on the sorted angles in $$O(n \log n)$$. The circle wraps around, so append a copy of every angle plus 360° to turn it into a line.

**Why it's true**: some optimal field of view can be rotated clockwise until its start edge touches a point (rotating never loses a point until one falls off the start edge), so it suffices to consider windows starting at each point's angle $$\theta_i$$. The window $$[\theta_i, \theta_i + \text{angle}]$$ might cross 360°, but each point appears in the doubled list once in $$[\theta, \theta + 360)$$, and since `angle < 360`, each point is counted at most once. Points exactly at your location have no direction and are visible from every direction, so they're added to every window.

**Solution**:

```python
import math


def visible_points(points: list[list[int]], angle: int, location: list[int]) -> int:
    lx, ly = location
    here = 0
    angles = []
    for x, y in points:
        if x == lx and y == ly:
            here += 1
        else:
            angles.append(math.degrees(math.atan2(y - ly, x - lx)))
    angles.sort()
    angles += [a + 360 for a in angles]
    best = i = 0
    for j, a in enumerate(angles):
        while a - angles[i] > angle + 1e-9:
            i += 1
        best = max(best, j - i + 1)
    return here + best
```

```cpp
#include <algorithm>
#include <cmath>
#include <numbers>
#include <vector>

int visible_points(const std::vector<std::vector<int>>& points, int angle,
                   const std::vector<int>& location) {
    int here = 0;
    std::vector<double> a;
    for (const auto& p : points) {
        int dx = p[0] - location[0], dy = p[1] - location[1];
        if (dx == 0 && dy == 0) ++here;
        else a.push_back(std::atan2(dy, dx) * 180 / std::numbers::pi);
    }
    std::sort(a.begin(), a.end());
    for (size_t k = 0, m = a.size(); k < m; ++k) a.push_back(a[k] + 360);
    int best = 0;
    for (size_t i = 0, j = 0; j < a.size(); ++j) {
        while (a[j] - a[i] > angle + 1e-9) ++i;
        best = std::max(best, int(j - i + 1));
    }
    return here + best;
}
```

**Gotchas**:
- **Points at your location** make `atan2(0, 0)` return 0, which silently puts them at angle 0. Count them separately and add them to the answer.
- **Forgetting the +360° copies** misses every window that wraps past 180° (`atan2`'s range is $$(-180°, 180°]$$), e.g., one point just below the negative $$x$$-axis and one just above it.
- Compare with a small tolerance: `angle` is an integer number of degrees, and points exactly on the edge of the view (like $$(1, 1)$$ at 45°) count, but the converted angles aren't exact.
- Using `angle` in radians against `atan2` in degrees (or vice versa) is the classic silent bug; pick one unit up front.

# Cheat sheet {#cheat-sheet}

| Problem | The fact | The one-liner |
|---|---|---|
| [279](#perfect-squares) | Legendre: 4 squares needed iff $$n = 4^a(8b+7)$$ | square? sum of two squares? $$4^a(8b+7)$$? else 3 |
| [365](#water-and-jug-problem) | Bézout: combinations of $$x, y$$ are the multiples of $$\gcd$$ | `t <= x + y and t % gcd(x, y) == 0` |
| [1250](#check-if-it-is-a-good-array) | Bézout for $$n$$ numbers | `reduce(gcd, nums) == 1` |
| [829](#consecutive-numbers-sum) | Number of ways = number of odd divisors of $$n$$ | strip 2s, multiply $$(e + 1)$$ over odd prime powers |
| [319](#bulb-switcher) | Odd number of divisors iff perfect square | `isqrt(n)` |
| [258](#add-digits) | Digit sum preserves $$n \bmod 9$$ | `0 if n == 0 else 1 + (n - 1) % 9` |
| [1015](#smallest-integer-divisible-by-k) | Pigeonhole on remainders: answer $$\le k$$ or none | iterate `r = (10 * r + 1) % k` up to $$k$$ times |
| [326](#power-of-three) | Divisors of a prime power are prime powers | `n > 0 and 1162261467 % n == 0` |
| [342](#power-of-four) | $$4^k \equiv 1$$, $$2 \cdot 4^k \equiv 2 \pmod 3$$ | `n > 0 and n & (n - 1) == 0 and n % 3 == 1` |
| [172](#factorial-trailing-zeroes) | Legendre: $$v_p(n!) = \sum_i \lfloor n/p^i \rfloor$$ | `while n: n //= 5; z += n` |
| [1201](#ugly-number-iii) | Inclusion-exclusion over lcms counts multiples $$\le x$$ | binary search the smallest $$x$$ with count $$\ge n$$ |
| [878](#nth-magical-number) | Inclusion-exclusion: $$x/a + x/b - x/\text{lcm}$$ | binary search on $$[\min(a, b), n \min(a, b)]$$ |
| [1622](#fancy-sequence) | Fermat: $$a^{p-2} = a^{-1} \bmod p$$ | global affine map; store `(val - add) * inv(mul)` |
| [372](#super-pow) | $$a^{10x+d} = (a^x)^{10} \cdot a^d$$ | `r = pow(r, 10, 1337) * pow(a, d, 1337) % 1337` per digit |
| [292](#nim-game) | Losing positions are the multiples of 4 | `n % 4 != 0` |
| [877](#stone-game) | Even pile count: take all evens or all odds | `return True` |
| [1025](#divisor-game) | Odd $$n$$: every divisor is odd, so $$n - x$$ is even | `n % 2 == 0` |
| [810](#chalkboard-xor-game) | Even count with XOR $$\ne 0$$ always has a safe erase | `len(nums) % 2 == 0 or reduce(xor, nums) == 0` |
| [1908](#game-of-nim) 🔒 | Bouton: the player to move loses iff the nim-sum is 0 | `reduce(xor, piles) != 0` |
| [294](#flip-game-ii) 🔒 | Sprague-Grundy: $$g$$ = mex of options, sums XOR | XOR the Grundy values of the `+` runs |
| [96](#unique-binary-search-trees) | Catalan number $$C_n = \binom{2n}{n}/(n+1)$$ | `comb(2 * n, n) // (n + 1)` |
| [60](#permutation-sequence) | Factorial number system (Lehmer code) | `divmod(k - 1, (i - 1)!)` picks each digit |
| [1359](#count-all-valid-pickup-and-delivery-options) | $$(2n)!/2^n = \prod i(2i - 1)$$ | running product of `i * (2 * i - 1)` |
| [1641](#count-sorted-vowel-strings) | Stars and bars | `comb(n + 4, 4)` |
| [1735](#count-ways-to-make-array-with-product) | Stars and bars per prime exponent | product of `comb(n - 1 + e, e)` over $$p^e$$ |
| [1916](#count-ways-to-build-rooms-in-an-ant-colony) | Hook-length formula for trees | $$n! / \prod_v \text{size}(v)$$ |
| [1569](#number-of-ways-to-reorder-array-to-get-same-bst) | Same BST iff linear extension: hook lengths again | $$n! / \prod_v \text{size}(v) - 1$$ |
| [634](#find-the-derangement-of-an-array) 🔒 | $$D(n) = (n-1)(D(n-1) + D(n-2))$$ | `d = n * d + (-1) ** n` |
| [89](#gray-code) | Reflected Gray code is `i ^ (i >> 1)` | `[i ^ (i >> 1) for i in range(1 << n)]` |
| [1611](#minimum-one-bit-operations-to-make-integers-zero) | The two ops walk the Gray code; answer is the rank | inverse Gray code: XOR of all right shifts of $$n$$ |
| [1823](#find-the-winner-of-the-circular-game) | Josephus: $$J(n) = (J(n-1) + k) \bmod n$$ | `j = (j + k) % m` for `m` in `2..n` |
| [390](#elimination-game) | Halve, then reflect $$x \to m + 1 - x$$ | $$f(n) = 2(\lfloor n/2 \rfloor + 1 - f(\lfloor n/2 \rfloor))$$ |
| [470](#implement-rand10-using-rand7) | Rejection sampling keeps uniform uniform | `x = 7 * (a - 1) + b`, reject `x > 40` |
| [382](#reservoir-sampling) | Reservoir sampling: keep item $$i$$ w.p. $$1/i$$ | `if randrange(i) == 0: ans = node.val` |
| [398](#reservoir-sampling) | Reservoir sampling over the matches | replace the answer w.p. 1/count |
| [384](#shuffle-an-array) | Fisher-Yates: $$n!$$ equally likely choice sequences | swap `a[i]` with `a[randint(0, i)]`, `i` descending |
| [478](#generate-random-point-in-a-circle) | Inverse CDF: the radius CDF is $$r^2/R^2$$ | `r = R * sqrt(random())` |
| [1227](#airplane-seat-assignment-probability) | Seats 1 and $$n$$ are symmetric at every random pick | `1.0 if n == 1 else 0.5` |
| [808](#soup-servings) | Within $$10^{-5}$$ of 1 for $$n \ge 4451$$ | return 1, else memoized DP in 25 mL units |
| [260](#single-number-iii) | `x & -x` is the lowest set bit | split by the lowest set bit of the total XOR |
| [1734](#decode-xored-permutation) | XOR of $$1..n$$ cancels all but `perm[0]` ($$n$$ odd) | `perm[0] = xor(1..n) ^ xor(encoded[1::2])` |
| [201](#bitwise-and-of-numbers-range) | AND of a range = common binary prefix | `r >> d << d` with `d = (l ^ r).bit_length()` |
| [421](#maximum-xor-of-two-numbers-in-an-array) | Greedy from the top bit; $$a \oplus b = c \iff a \oplus c = b$$ | per bit: is some prefix ^ candidate in the set? |
| [169](#majority-element) | Boyer-Moore: cancel pairs of distinct elements | `cand = x if count == 0`; `count += 1 if x == cand else -1` |
| [229](#majority-element-ii) | Misra-Gries: $$k - 1$$ counters find all $$> n/k$$ | two candidates, then verify |
| [459](#repeated-substring-pattern) | Nontrivial self-rotation iff a period divides $$n$$ | `s in (s + s)[1:-1]` |
| [1392](#longest-happy-prefix) | KMP prefix function = longest proper border | `s[:pi[-1]]` |
| [5](#longest-palindromic-substring) | Manacher: mirror radii inside the rightmost palindrome | `p[i] = min(r - i, p[2c - i])`, then expand |
| [99](#recover-binary-search-tree) | Morris traversal threads predecessors | swap first and last inversion |
| [1185](#day-of-the-week) | Zeller's congruence | Jan/Feb are months 13/14 of the previous year |
| [587](#erect-the-fence) | Andrew's monotone chain | pop only on strict right turns, then dedup |
| [1515](#best-position-for-a-service-centre) | Geometric median: convex, no closed form | Weiszfeld with the Vardi-Zhang fix |
| [1453](#maximum-number-of-darts-inside-of-a-circular-dartboard) | Some optimal circle has two darts on its boundary | both radius-$$r$$ circles through each pair |
| [1610](#maximum-number-of-visible-points) | Only directions matter | sorted `atan2` angles + 360° copies, sliding window |
