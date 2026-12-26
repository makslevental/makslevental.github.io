#include <algorithm>
#include <cassert>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace combinatorics_test {

const long long MOD = 1'000'000'007;

// Shape of the BST built by inserting `order`, as a string like "(()())".
std::string shape(const std::vector<int>& order) {
    if (order.empty()) return "";
    std::vector<int> lo, hi;
    for (int x : order)
        if (x < order[0]) lo.push_back(x);
        else if (x > order[0]) hi.push_back(x);
    return "(" + shape(lo) + "," + shape(hi) + ")";
}

long long linear_extensions(const std::vector<int>& parent) {
    int n = parent.size();
    std::vector<long long> dp(1 << n, 0);
    dp[0] = 1;
    for (int mask = 0; mask < (1 << n); ++mask) {
        if (!dp[mask]) continue;
        for (int v = 0; v < n; ++v)
            if (!(mask >> v & 1) && (parent[v] == -1 || (mask >> parent[v] & 1)))
                dp[mask | 1 << v] += dp[mask];
    }
    return dp.back();
}

}  // namespace combinatorics_test

void test_combinatorics() {
    using namespace combinatorics_test;
    std::mt19937 rng(1234);

    // 96
    long long cat[20] = {1};
    for (int m = 1; m < 20; ++m)
        for (int i = 0; i < m; ++i) cat[m] += cat[i] * cat[m - 1 - i];
    for (int n = 1; n <= 19; ++n) assert(num_trees(n) == cat[n]);
    assert(num_trees(3) == 5 && num_trees(19) == 1767263190);

    // 60
    assert(get_permutation(3, 3) == "213" && get_permutation(4, 9) == "2314");
    for (int n = 1; n <= 7; ++n) {
        std::string p;
        for (int i = 1; i <= n; ++i) p += char('0' + i);
        int k = 1;
        do assert(get_permutation(n, k++) == p);
        while (std::next_permutation(p.begin(), p.end()));
    }
    assert(get_permutation(9, 362880) == "987654321");

    // 1359
    assert(count_orders(1) == 1 && count_orders(2) == 6 && count_orders(3) == 90);
    for (int n = 1; n <= 4; ++n) {
        std::vector<int> ev(2 * n);  // event 2i = pickup i, 2i+1 = delivery i
        std::iota(ev.begin(), ev.end(), 0);
        int good = 0;
        do {
            std::vector<int> pos(2 * n);
            for (int j = 0; j < 2 * n; ++j) pos[ev[j]] = j;
            bool ok = true;
            for (int i = 0; i < n; ++i) ok &= pos[2 * i] < pos[2 * i + 1];
            good += ok;
        } while (std::next_permutation(ev.begin(), ev.end()));
        assert(count_orders(n) == good);
    }
    assert(count_orders(500) == 764678010);

    // 1641
    assert(count_vowel_strings(1) == 5 && count_vowel_strings(2) == 15);
    assert(count_vowel_strings(33) == 66045 && count_vowel_strings(50) == 316251);

    // 1735
    assert((ways_to_fill_array({{2, 6}, {5, 1}, {73, 660}}) == std::vector<int>{4, 1, 50734910}));
    assert((ways_to_fill_array({{1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}}) ==
            std::vector<int>{1, 2, 3, 10, 5}));
    for (int n = 1; n <= 3; ++n)
        for (int k = 1; k <= 30; ++k) {
            int brute = 0;
            for (int a = 1; a <= k; ++a)
                for (int b = 1; b <= (n >= 2 ? k : 1); ++b)
                    for (int c = 1; c <= (n >= 3 ? k : 1); ++c) brute += a * b * c == k;
            assert(ways_to_fill_array({{n, k}})[0] == brute);
        }

    // 1916
    assert(ways_to_build_rooms({-1, 0, 1}) == 1);
    assert(ways_to_build_rooms({-1, 0, 0, 1, 2}) == 6);
    for (int t = 0; t < 200; ++t) {
        int n = rng() % 10 + 1;
        std::vector<int> labels(n), par(n, -1);
        std::iota(labels.begin(), labels.end(), 0);
        std::shuffle(labels.begin() + 1, labels.end(), rng);
        for (int i = 1; i < n; ++i) par[labels[i]] = labels[rng() % i];
        assert(ways_to_build_rooms(par) == linear_extensions(par) % MOD);
    }
    {
        int n = 100000;
        std::vector<int> path(n), star(n, 0);
        path[0] = star[0] = -1;
        for (int i = 1; i < n; ++i) path[i] = i - 1;
        assert(ways_to_build_rooms(path) == 1);
        long long f = 1;
        for (int i = 1; i < n; ++i) f = f * i % MOD;
        assert(ways_to_build_rooms(star) == f);
    }

    // 1569
    assert(num_of_ways({2, 1, 3}) == 1);
    assert(num_of_ways({3, 4, 5, 1, 2}) == 5);
    assert(num_of_ways({1, 2, 3}) == 0);
    for (int t = 0; t < 60; ++t) {
        int n = rng() % 7 + 1;
        std::vector<int> nums(n);
        std::iota(nums.begin(), nums.end(), 1);
        std::shuffle(nums.begin(), nums.end(), rng);
        std::string target = shape(nums);
        std::vector<int> p = nums;
        std::sort(p.begin(), p.end());
        int brute = -1;
        do brute += shape(p) == target;
        while (std::next_permutation(p.begin(), p.end()));
        assert(num_of_ways(nums) == brute);
    }
    {
        std::vector<int> sorted(1000);
        std::iota(sorted.begin(), sorted.end(), 1);
        assert(num_of_ways(sorted) == 0);
    }

    // 634
    assert(find_derangement(1) == 0 && find_derangement(2) == 1 && find_derangement(3) == 2);
    for (int n = 1; n <= 8; ++n) {
        std::vector<int> p(n);
        std::iota(p.begin(), p.end(), 0);
        int brute = 0;
        do {
            bool ok = true;
            for (int j = 0; j < n; ++j) ok &= p[j] != j;
            brute += ok;
        } while (std::next_permutation(p.begin(), p.end()));
        assert(find_derangement(n) == brute);
    }
    long long d2 = 1, d1 = 0;  // D(0), D(1), two-term recurrence mod p
    for (long long n = 2; n <= 1000000; ++n) {
        long long d = (n - 1) * ((d1 + d2) % MOD) % MOD;
        d2 = d1;
        d1 = d;
    }
    assert(find_derangement(1000000) == d1);
}
