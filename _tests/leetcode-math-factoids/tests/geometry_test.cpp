#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>
#include <random>
#include <set>
#include <utility>
#include <vector>

namespace geometry_test {

using Pts = std::vector<std::vector<int>>;

long long cross(const std::vector<int>& o, const std::vector<int>& a, const std::vector<int>& b) {
    return 1LL * (a[0] - o[0]) * (b[1] - o[1]) - 1LL * (a[1] - o[1]) * (b[0] - o[0]);
}

std::set<std::pair<int, int>> brute_hull(const Pts& pts) {
    std::set<std::pair<int, int>> out;
    if (pts.size() == 1) out.insert({pts[0][0], pts[0][1]});
    for (const auto& a : pts)
        for (const auto& b : pts) {
            if (a == b) continue;
            bool ok = true;
            for (const auto& q : pts) ok = ok && cross(a, b, q) >= 0;
            if (!ok) continue;
            for (const auto& q : pts)
                if (cross(a, b, q) == 0) out.insert({q[0], q[1]});
        }
    return out;
}

Pts rand_unique(std::mt19937& rng, int n, int lo, int hi) {
    std::set<std::pair<int, int>> s;
    std::uniform_int_distribution<int> c(lo, hi);
    int cap = (hi - lo + 1) * (hi - lo + 1);
    while ((int)s.size() < std::min(n, cap)) s.insert({c(rng), c(rng)});
    Pts out;
    for (auto [x, y] : s) out.push_back({x, y});
    std::shuffle(out.begin(), out.end(), rng);
    return out;
}

double f_sum(const Pts& p, double x, double y) {
    double t = 0;
    for (const auto& q : p) t += std::hypot(q[0] - x, q[1] - y);
    return t;
}

template <class G>
double ternary(G g, double lo, double hi) {
    for (int it = 0; it < 100; ++it) {
        double m1 = lo + (hi - lo) / 3, m2 = hi - (hi - lo) / 3;
        if (g(m1) < g(m2)) hi = m2;
        else lo = m1;
    }
    return g((lo + hi) / 2);
}

double brute_median(const Pts& p) {
    return ternary([&](double x) { return ternary([&](double y) { return f_sum(p, x, y); }, 0, 100); },
                   0, 100);
}

int brute_visible(const Pts& points, int angle, const std::vector<int>& loc) {
    std::vector<std::pair<int, int>> vs;
    int here = 0;
    for (const auto& p : points) {
        if (p[0] == loc[0] && p[1] == loc[1]) ++here;
        else vs.push_back({p[0] - loc[0], p[1] - loc[1]});
    }
    int best = 0;
    for (auto [sx, sy] : vs) {
        int cnt = 0;
        for (auto [qx, qy] : vs) {
            double a = std::atan2(sx * qy - sy * qx, sx * qx + sy * qy) * 180 / std::numbers::pi;
            if (a < 0) a += 360;
            cnt += a <= angle + 1e-9;
        }
        best = std::max(best, cnt);
    }
    return here + best;
}

}  // namespace geometry_test

void test_geometry() {
    using namespace geometry_test;
    std::mt19937 rng(42);

    // 587
    for (int t = 0; t < 200; ++t) {
        Pts pts = rand_unique(rng, 1 + rng() % 15, 0, 1 + rng() % 5);
        auto got = outer_trees(pts);
        std::set<std::pair<int, int>> s;
        for (const auto& p : got) s.insert({p[0], p[1]});
        assert(s.size() == got.size());
        assert(s == brute_hull(pts));
    }
    assert(outer_trees({{0, 0}, {0, 1}, {0, 2}}).size() == 3);

    // 1515
    assert(std::abs(get_min_dist_sum({{0, 1}, {1, 0}, {1, 2}, {2, 1}}) - 4.0) < 1e-5);
    assert(std::abs(get_min_dist_sum({{1, 1}, {3, 3}}) - 2.82843) < 1e-5);
    assert(std::abs(get_min_dist_sum({{9, 1}, {12, 1}, {12, 2}, {12, 0}, {0, 1}}) -
                    brute_median({{9, 1}, {12, 1}, {12, 2}, {12, 0}, {0, 1}})) < 1e-5);
    for (int t = 0; t < 20; ++t) {
        Pts p;
        int n = 1 + rng() % 10, k = t % 2 ? 100 : 5;
        for (int i = 0; i < n; ++i) p.push_back({int(rng() % (k + 1)), int(rng() % (k + 1))});
        assert(std::abs(get_min_dist_sum(p) - brute_median(p)) < 1e-5);
    }

    // 1453
    assert(num_points({{-2, 0}, {2, 0}, {0, 2}, {0, -2}}, 2) == 4);
    assert(num_points({{-3, 0}, {3, 0}, {2, 6}, {5, 4}, {0, 9}, {7, 8}}, 5) == 5);
    assert(num_points({{0, 0}, {10, 0}}, 1) == 1);
    assert(num_points({{0, 0}, {2, 0}}, 1) == 2);
    for (int t = 0; t < 30; ++t) {
        Pts d = rand_unique(rng, 1 + rng() % 10, 0, 6);
        int r = 1 + rng() % 3, got = num_points(d, r), tight = 0, loose = 0;
        for (double cx = -4; cx <= 10; cx += 0.1)
            for (double cy = -4; cy <= 10; cy += 0.1) {
                int a = 0, b = 0;
                for (const auto& p : d) {
                    double dist = std::hypot(p[0] - cx, p[1] - cy);
                    a += dist <= r, b += dist <= r + 0.075;
                }
                tight = std::max(tight, a), loose = std::max(loose, b);
            }
        assert(tight <= got && got <= loose);
    }

    // 1610
    assert(visible_points({{2, 1}, {2, 2}, {3, 3}}, 90, {1, 1}) == 3);
    assert(visible_points({{2, 1}, {2, 2}, {3, 4}, {1, 1}}, 90, {1, 1}) == 4);
    assert(visible_points({{1, 0}, {2, 1}}, 13, {1, 1}) == 1);
    assert(visible_points({{-1, 1}, {-1, -1}}, 90, {0, 0}) == 2);
    for (int t = 0; t < 300; ++t) {
        Pts p;
        int n = 1 + rng() % 15;
        for (int i = 0; i < n; ++i) p.push_back({int(rng() % 7), int(rng() % 7)});
        std::vector<int> loc = {int(rng() % 7), int(rng() % 7)};
        int angles[] = {0, 45, 90, 180, 359, int(rng() % 360)};
        int ang = angles[rng() % 6];
        assert(visible_points(p, ang, loc) == brute_visible(p, ang, loc));
    }
}
