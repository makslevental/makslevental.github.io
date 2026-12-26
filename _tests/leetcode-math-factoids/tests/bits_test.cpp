#include <algorithm>
#include <cassert>
#include <climits>
#include <random>
#include <vector>

namespace bits_test {

std::vector<int> sorted(std::vector<int> v) {
    std::sort(v.begin(), v.end());
    return v;
}

int brute_max_xor(const std::vector<int>& nums) {
    int best = 0;
    for (int a : nums)
        for (int b : nums) best = std::max(best, a ^ b);
    return best;
}

}  // namespace bits_test

void test_bits() {
    using namespace bits_test;
    std::mt19937 rng(0);

    assert((sorted(single_number_iii({1, 2, 1, 3, 2, 5})) == std::vector<int>{3, 5}));
    assert((sorted(single_number_iii({-1, 0})) == std::vector<int>{-1, 0}));
    // a ^ b == INT_MIN: the signed x & -x would be UB here
    assert((sorted(single_number_iii({INT_MIN, 0, 1, 1})) == std::vector<int>{INT_MIN, 0}));
    assert((sorted(single_number_iii({INT_MAX, 5, INT_MIN, 5})) == std::vector<int>{INT_MIN, INT_MAX}));
    for (int t = 0; t < 2000; ++t) {
        int a = (int)rng(), b = (int)rng();
        if (a == b) continue;
        std::vector<int> nums{a, b};
        for (int i = 0; i < 10; ++i) {
            int v = (int)rng();
            if (v == a || v == b) continue;
            nums.push_back(v);
            nums.push_back(v);
        }
        std::shuffle(nums.begin(), nums.end(), rng);
        assert(sorted(single_number_iii(nums)) == sorted({a, b}));
    }

    assert((decode_xored_permutation({3, 1}) == std::vector<int>{1, 2, 3}));
    assert((decode_xored_permutation({6, 5, 4, 6}) == std::vector<int>{2, 4, 1, 5, 3}));
    for (int t = 0; t < 200; ++t) {
        int n = 2 * (int)(rng() % 2000) + 3;
        std::vector<int> perm(n);
        for (int i = 0; i < n; ++i) perm[i] = i + 1;
        std::shuffle(perm.begin(), perm.end(), rng);
        std::vector<int> enc;
        for (int i = 0; i + 1 < n; ++i) enc.push_back(perm[i] ^ perm[i + 1]);
        assert(decode_xored_permutation(enc) == perm);
    }

    assert(range_bitwise_and(5, 7) == 4);
    assert(range_bitwise_and(0, 0) == 0);
    assert(range_bitwise_and(1, INT_MAX) == 0);
    assert(range_bitwise_and(INT_MAX, INT_MAX) == INT_MAX);
    assert(range_bitwise_and(0, INT_MAX) == 0);
    for (int l = 0; l < 300; ++l) {
        int acc = l;
        for (int r = l; r < 300; ++r) {
            acc &= r;
            assert(range_bitwise_and(l, r) == acc);
        }
    }

    assert(find_maximum_xor({3, 10, 5, 25, 2, 8}) == 28);
    assert(find_maximum_xor({14, 70, 53, 83, 49, 91, 36, 80, 92, 51, 66, 70}) == 127);
    assert(find_maximum_xor({7}) == 0);
    assert(find_maximum_xor({0, INT_MAX}) == INT_MAX);
    for (int t = 0; t < 300; ++t) {
        std::vector<int> nums(1 + rng() % 40);
        for (int& v : nums) v = (int)(rng() >> 1);
        assert(find_maximum_xor(nums) == brute_max_xor(nums));
    }
}
