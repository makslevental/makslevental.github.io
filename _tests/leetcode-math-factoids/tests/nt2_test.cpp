#include <cassert>
#include <climits>
#include <cstdint>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace nt2_test {

inline bool is_pow(long long n, long long base) {
    if (n <= 0) return false;
    while (n % base == 0) n /= base;
    return n == 1;
}

inline long long nth_divisible_brute(long long n, const std::vector<long long>& ds) {
    long long x = 0;
    while (n) {
        x++;
        for (long long d : ds)
            if (x % d == 0) { n--; break; }
    }
    return x;
}

inline int super_pow_brute(int a, const std::vector<int>& b) {  // b small enough to fit
    long long e = 0;
    for (int d : b) e = e * 10 + d;
    long long r = 1, x = a % 1337;
    for (long long i = 0; i < e; i++) r = r * x % 1337;
    return (int)r;
}

}  // namespace nt2_test

void test_nt2() {
    using namespace nt2_test;
    std::mt19937_64 rng(1234);

    // 326 / 342
    std::vector<long long> probes = {INT_MIN, INT_MAX, 0, -1, 1};
    for (long long n = -1000; n < 200000; n++) probes.push_back(n);
    for (long long p = 1; p <= INT_MAX; p *= 2)
        for (long long q : {p - 1, p, p + 1, -p}) probes.push_back(q);
    for (long long p = 1; p <= INT_MAX; p *= 3)
        for (long long q : {p - 1, p, p + 1, -p}) probes.push_back(q);
    std::uniform_int_distribution<long long> any_int(INT_MIN, INT_MAX);
    for (int i = 0; i < 100000; i++) probes.push_back(any_int(rng));
    for (long long n : probes) {
        if (n < INT_MIN || n > INT_MAX) continue;
        assert(is_power_of_three((int)n) == is_pow(n, 3));
        assert(is_power_of_four((int)n) == is_pow(n, 4));
    }

    // 172: compare with Legendre computed by powers, and with exact v5 sums
    assert(trailing_zeroes(3) == 0 && trailing_zeroes(5) == 1 && trailing_zeroes(25) == 6);
    long long v5 = 0;
    for (int n = 1; n <= 100000; n++) {
        for (int m = n; m % 5 == 0; m /= 5) v5++;
        assert(trailing_zeroes(n) == v5);
    }
    assert(trailing_zeroes(INT_MAX) == 536870902);

    // 1201
    assert(nth_ugly_number(3, 2, 3, 5) == 4);
    assert(nth_ugly_number(4, 2, 3, 4) == 6);
    assert(nth_ugly_number(5, 2, 11, 13) == 10);
    assert(nth_ugly_number(1000000000, 2, 217983653, 336916467) == 1999999984);
    // lcm(a, b, c) way past 64 bits: three large pairwise-coprime-ish numbers
    assert(nth_ugly_number(1, 999999937, 999999929, 999999893) == 999999893);
    assert(nth_ugly_number(2, 999999937, 999999929, 999999893) == 999999929);
    for (int a = 1; a <= 8; a++)
        for (int b = 1; b <= 8; b++)
            for (int c = 1; c <= 8; c++)
                for (int n : {1, 2, 5, 13, 30})
                    assert(nth_ugly_number(n, a, b, c) == nth_divisible_brute(n, {a, b, c}));

    // 878
    assert(nth_magical_number(1, 2, 3) == 2);
    assert(nth_magical_number(4, 2, 3) == 6);
    assert(nth_magical_number(5, 2, 4) == 10);
    assert(nth_magical_number(3, 6, 4) == 8);
    for (int a = 1; a <= 14; a++)
        for (int b = 1; b <= 14; b++)
            for (int n = 1; n < 40; n++)
                assert(nth_magical_number(n, a, b) == nth_divisible_brute(n, {a, b}));
    // max constraints: answer is n * a when a == b
    assert(nth_magical_number(1000000000, 40000, 40000) == (int)(40000LL * 1000000000 % 1000000007));

    // 1622: example, then random ops against a naive simulation
    {
        Fancy f;
        f.append(2); f.add_all(3); f.append(7); f.mult_all(2);
        assert(f.get_index(0) == 10);
        f.add_all(3); f.append(10); f.mult_all(2);
        assert(f.get_index(0) == 26 && f.get_index(1) == 34 && f.get_index(2) == 20);
    }
    const long long M = 1000000007;
    std::uniform_int_distribution<int> val(1, 100), op4(0, 3);
    for (int t = 0; t < 200; t++) {
        Fancy f;
        std::vector<long long> naive;
        int ops = 1 + (int)(rng() % 300);
        for (int i = 0; i < ops; i++) {
            int op = op4(rng), v = val(rng);
            if (op == 0) { f.append(v); naive.push_back(v); }
            else if (op == 1) { f.add_all(v); for (auto& x : naive) x = (x + v) % M; }
            else if (op == 2) { f.mult_all(v); for (auto& x : naive) x = x * v % M; }
            else {
                int idx = (int)(rng() % (naive.size() + 2));
                assert(f.get_index(idx) == (idx < (int)naive.size() ? naive[idx] : -1));
            }
        }
    }

    // 372
    assert(super_pow(2, {3}) == 8);
    assert(super_pow(2, {1, 0}) == 1024);
    assert(super_pow(1, {4, 3, 3, 8, 5, 2}) == 1);
    assert(super_pow(2147483647, {2, 0, 0}) == 1198);
    assert(super_pow(5, {0}) == 1);
    for (int t = 0; t < 3000; t++) {
        int a = (t % 3 == 0) ? (int)(rng() % INT_MAX) + 1 : (t % 3 == 1) ? 7 * (int)(1 + rng() % 1000) : (int)(1 + rng() % 3000);
        std::vector<int> b = {(int)(1 + rng() % 9)};
        int len = (int)(rng() % 4);
        for (int i = 0; i < len; i++) b.push_back((int)(rng() % 10));
        assert(super_pow(a, b) == super_pow_brute(a, b));
    }
    std::vector<int> big(2000, 9);  // max length, no overflow / UB
    int r = super_pow(INT_MAX, big);
    assert(0 <= r && r < 1337);
}
