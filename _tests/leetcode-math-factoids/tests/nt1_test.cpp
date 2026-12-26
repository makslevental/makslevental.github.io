#include <cassert>
#include <cmath>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace nt1_test {

inline int isqrt_ref(long long n) {
    long long r = 0;
    while ((r + 1) * (r + 1) <= n) ++r;
    return (int)r;
}

inline bool jug_bfs(int x, int y, int t) {
    std::set<std::pair<int, int>> seen{{0, 0}};
    std::vector<std::pair<int, int>> q{{0, 0}};
    for (std::size_t i = 0; i < q.size(); ++i) {
        auto [a, b] = q[i];
        if (a + b == t) return true;
        int p1 = std::min(a, y - b), p2 = std::min(b, x - a);
        std::pair<int, int> next[] = {{x, b}, {a, y}, {0, b}, {a, 0}, {a - p1, b + p1}, {a + p2, b - p2}};
        for (auto s : next)
            if (seen.insert(s).second) q.push_back(s);
    }
    return false;
}

inline int consec_brute(int n) {
    int count = 0;
    for (long long k = 1; k * (k + 1) / 2 <= n; ++k)
        if ((n - k * (k - 1) / 2) % k == 0) ++count;
    return count;
}

inline int digits_brute(long long n) {
    while (n >= 10) {
        long long s = 0;
        for (; n; n /= 10) s += n % 10;
        n = s;
    }
    return (int)n;
}

inline int repunit_brute(int k) {
    long long r = 0;
    for (int n = 1; n <= 2 * k + 5; ++n) {
        r = (r * 10 + 1) % k;
        if (r == 0) return n;
    }
    return -1;
}

}  // namespace nt1_test

void test_nt1() {
    using namespace nt1_test;
    std::mt19937 rng(1);

    // 279
    const int N = 10000;
    std::vector<int> dp(N + 1, 5);
    dp[0] = 0;
    for (int i = 1; i <= N; ++i)
        for (int j = 1; j * j <= i; ++j) dp[i] = std::min(dp[i], dp[i - j * j] + 1);
    for (int n = 1; n <= N; ++n) {
        assert(num_squares(n) == dp[n]);
        int m = n;
        while (m % 4 == 0) m /= 4;
        assert((dp[n] == 4) == (m % 8 == 7));
    }

    // 365
    assert(can_measure_water(3, 5, 4) && !can_measure_water(2, 6, 5) && can_measure_water(1, 2, 3));
    for (int x = 1; x <= 12; ++x)
        for (int y = 1; y <= 12; ++y)
            for (int t = 1; t <= x + y + 3; ++t) assert(can_measure_water(x, y, t) == jug_bfs(x, y, t));
    assert(can_measure_water(1000, 999, 1999) && !can_measure_water(1000, 1000, 999));

    // 1250
    assert(is_good_array({12, 5, 7, 23}) && is_good_array({29, 6, 10}) && !is_good_array({3, 6}));
    assert(is_good_array({1}) && !is_good_array({1000000000}));
    for (int it = 0; it < 2000; ++it) {
        std::vector<int> v(1 + rng() % 5);
        int g = 0;
        for (int& a : v) g = std::gcd(g, a = 1 + (int)(rng() % 30));
        assert(is_good_array(v) == (g == 1));
    }

    // 829
    assert(consecutive_numbers_sum(5) == 2 && consecutive_numbers_sum(9) == 3 && consecutive_numbers_sum(15) == 4);
    for (int n = 1; n <= 3000; ++n) {
        int odd = 0;
        for (int d = 1; d <= n; d += 2) odd += n % d == 0;
        assert(consecutive_numbers_sum(n) == odd && consec_brute(n) == odd);
    }
    for (int it = 0; it < 300; ++it) {
        int n = 1 + (int)(rng() % 1000000000);
        assert(consecutive_numbers_sum(n) == consec_brute(n));
    }
    assert(consecutive_numbers_sum(1000000000) == consec_brute(1000000000));
    assert(consecutive_numbers_sum(999999937) == 2);  // prime

    // 319
    for (int n = 0; n <= 300; ++n) {
        std::vector<bool> on(n + 1);
        for (int i = 1; i <= n; ++i)
            for (int j = i; j <= n; j += i) on[j] = !on[j];
        int cnt = 0;
        for (int j = 1; j <= n; ++j) cnt += on[j];
        assert(bulb_switch(n) == cnt);
    }
    for (int it = 0; it < 100000; ++it) {
        int n = (int)(rng() % 1000000001u);
        assert(bulb_switch(n) == isqrt_ref(n));
    }
    for (long long r = 31620; r <= 31623; ++r)
        for (long long d = -1; d <= 1; ++d)
            if (r * r + d <= 1000000000) assert(bulb_switch((int)(r * r + d)) == isqrt_ref(r * r + d));

    // 258
    assert(add_digits(38) == 2 && add_digits(0) == 0 && add_digits(2147483647) == digits_brute(2147483647));
    for (int n = 0; n <= 100000; ++n) assert(add_digits(n) == digits_brute(n));
    for (int it = 0; it < 100000; ++it) {
        int n = (int)(rng() & 0x7fffffff);
        assert(add_digits(n) == digits_brute(n));
    }

    // 1015
    assert(smallest_repunit_div_by_k(1) == 1 && smallest_repunit_div_by_k(2) == -1 && smallest_repunit_div_by_k(3) == 3);
    for (int k = 1; k <= 3000; ++k) {
        int ans = smallest_repunit_div_by_k(k);
        assert(ans == repunit_brute(k));
        assert((ans == -1) == (k % 2 == 0 || k % 5 == 0));
        assert(ans <= k);
    }
    assert(smallest_repunit_div_by_k(100000) == -1 && smallest_repunit_div_by_k(99999) == repunit_brute(99999));
}
