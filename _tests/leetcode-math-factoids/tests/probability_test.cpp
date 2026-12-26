#include <algorithm>
#include <cassert>
#include <cmath>
#include <map>
#include <vector>

namespace probability_test {

// chi-square statistic for counts over k equally likely buckets
inline double chi2(const std::vector<int>& counts, int total) {
    double e = (double)total / counts.size(), s = 0;
    for (int c : counts) s += (c - e) * (c - e) / e;
    return s;
}

inline void rand10_uniform() {
    const int N = 200000;
    std::vector<int> c(10);
    for (int i = 0; i < N; i++) {
        int x = rand10();
        assert(1 <= x && x <= 10);
        c[x - 1]++;
    }
    assert(chi2(c, N) < 35.0);  // df 9; p ~ 1e-4
}

inline void reservoir_uniform() {
    std::vector<ListNode> nodes;
    for (int v = 0; v < 6; v++) nodes.emplace_back(v);
    for (int v = 0; v + 1 < 6; v++) nodes[v].next = &nodes[v + 1];
    LinkedListRandomNode rn(&nodes[0]);
    const int N = 60000;
    std::vector<int> c(6);
    for (int i = 0; i < N; i++) c[rn.get_random()]++;
    assert(chi2(c, N) < 27.0);  // df 5

    std::vector<int> nums{1, 2, 3, 3, 3, 1, 3, 2, 3};
    RandomPickIndex rp(nums);
    std::map<int, int> m;
    for (int i = 0; i < 50000; i++) m[rp.pick(3)]++;
    assert(m.size() == 5);
    std::vector<int> cc;
    for (auto [i, k] : m) {
        assert(nums[i] == 3);
        cc.push_back(k);
    }
    assert(chi2(cc, 50000) < 25.0);  // df 4
    for (int i = 0; i < 100; i++) {
        int j = rp.pick(2);
        assert(j == 1 || j == 7);
    }
}

inline void shuffle_uniform() {
    std::vector<int> orig{0, 1, 2, 3};
    ShuffleArray sa(orig);
    std::map<std::vector<int>, int> m;
    const int N = 120000;
    for (int i = 0; i < N; i++) m[sa.shuffle()]++;
    assert(m.size() == 24);
    std::vector<int> c;
    for (auto& [p, k] : m) c.push_back(k);
    assert(chi2(c, N) < 60.0);  // df 23
    assert(sa.reset() == orig);
}

inline void circle_uniform() {
    const double R = 2.0, X = 1.0, Y = -3.0;
    RandomPointInCircle pc(R, X, Y);
    const int N = 100000;
    int inner = 0;
    std::vector<int> annuli(10);
    for (int i = 0; i < N; i++) {
        auto p = pc.rand_point();
        double t = ((p[0] - X) * (p[0] - X) + (p[1] - Y) * (p[1] - Y)) / (R * R);
        assert(t <= 1 + 1e-12);
        inner += t <= 0.25;
        annuli[std::min(9, (int)(t * 10))]++;
    }
    assert(std::abs((double)inner / N - 0.25) < 0.006);
    assert(chi2(annuli, N) < 35.0);
}

inline void airplane() {
    assert(nth_person_gets_nth_seat(1) == 1.0);
    // exact recurrence in doubles: f(n) = (1 + sum_{k=2}^{n-1} f(n-k+1)) / n
    std::vector<double> f{0.0, 1.0};
    for (int n = 2; n < 60; n++) {
        double s = 1;
        for (int k = 2; k < n; k++) s += f[n - k + 1];
        f.push_back(s / n);
        assert(std::abs(f[n] - nth_person_gets_nth_seat(n)) < 1e-12);
    }
    assert(nth_person_gets_nth_seat(100000) == 0.5);
}

inline void soup() {
    assert(soup_servings(0) == 0.5);
    assert(std::abs(soup_servings(1) - 0.625) < 1e-12);
    assert(std::abs(soup_servings(100) - 0.71875) < 1e-12);
    assert(1 - soup_servings(4450) > 1e-5);
    assert(1 - soup_servings(4426) > 1e-5);
    for (int n : {4451, 5000, 1000000000}) assert(soup_servings(n) == 1.0);
    for (int n = 50; n + 25 <= 4450; n += 25) assert(soup_servings(n) < soup_servings(n + 25));
}

}  // namespace probability_test

void test_probability() {
    probability_test::rand10_uniform();
    probability_test::reservoir_uniform();
    probability_test::shuffle_uniform();
    probability_test::circle_uniform();
    probability_test::airplane();
    probability_test::soup();
}
