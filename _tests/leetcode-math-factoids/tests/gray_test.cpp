#include <cassert>
#include <random>
#include <vector>

namespace gray_test {

int josephus_sim(int n, int k) {
    std::vector<int> people;
    for (int i = 1; i <= n; ++i) people.push_back(i);
    int i = 0;
    while (people.size() > 1) {
        i = (i + k - 1) % (int)people.size();
        people.erase(people.begin() + i);
    }
    return people[0];
}

int elim_head(int n) {
    int head = 1, step = 1, rem = n;
    bool left = true;
    while (rem > 1) {
        if (left || rem % 2) head += step;
        step *= 2;
        rem /= 2;
        left = !left;
    }
    return head;
}

}  // namespace gray_test

void test_gray() {
    using namespace gray_test;
    assert((gray_code(2) == std::vector<int>{0, 1, 3, 2}));
    for (int n = 1; n <= 16; ++n) {
        auto g = gray_code(n);
        std::vector<bool> seen(g.size());
        for (std::size_t i = 0; i < g.size(); ++i) {
            assert(!seen[g[i]]);
            seen[g[i]] = true;
            assert(__builtin_popcount(g[i] ^ g[(i + 1) % g.size()]) == 1);
        }
        assert(g[0] == 0);
    }

    assert(minimum_one_bit_operations(3) == 2);
    assert(minimum_one_bit_operations(6) == 4);
    assert(minimum_one_bit_operations(0) == 0);
    for (int k = 0; k < (1 << 20); ++k) assert(minimum_one_bit_operations(k ^ (k >> 1)) == k);
    assert(minimum_one_bit_operations(1000000000) < (1 << 30));

    assert(find_the_winner(5, 2) == 3);
    assert(find_the_winner(6, 5) == 1);
    for (int n = 1; n <= 60; ++n)
        for (int k = 1; k <= 60; ++k) assert(find_the_winner(n, k) == josephus_sim(n, k));

    assert(last_remaining(9) == 6);
    assert(last_remaining(1) == 1);
    std::mt19937 rng(0);
    for (int n = 1; n <= 3000; ++n) assert(last_remaining(n) == elim_head(n));
    for (int t = 0; t < 2000; ++t) {
        int n = (int)(rng() % 1000000000u) + 1;
        assert(last_remaining(n) == elim_head(n));
    }
}
