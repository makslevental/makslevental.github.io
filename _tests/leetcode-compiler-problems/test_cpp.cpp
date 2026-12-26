// Tests the post's C++ solutions against brute-force references computed from the definitions.
#include "snippets.inc"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using std::vector;
using Edges = vector<vector<int>>;
std::mt19937 rng(2026);
int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }

std::set<int> reach(int n, const Edges& edges, int src, int banned = -2) {
    vector<vector<int>> g(n);
    for (auto& e : edges) g[e[0]].push_back(e[1]);
    std::set<int> seen;
    if (src == banned) return seen;
    vector<int> st = {src};
    seen.insert(src);
    while (!st.empty()) {
        int u = st.back();
        st.pop_back();
        for (int v : g[u])
            if (v != banned && seen.insert(v).second) st.push_back(v);
    }
    return seen;
}

vector<std::set<int>> ref_dom(int n, const Edges& edges) {
    vector<std::set<int>> dom(n);
    for (int d = 0; d < n; d++) {
        auto r = reach(n, edges, 0, d);
        for (int v = 0; v < n; v++)
            if (v == d || !r.count(v)) dom[v].insert(d);
    }
    return dom;
}

vector<int> ref_idom(int n, const Edges& edges) {
    auto dom = ref_dom(n, edges);
    vector<int> out(n, -1);
    for (int v = 0; v < n; v++)
        for (int d : dom[v])
            if (d != v && std::all_of(dom[v].begin(), dom[v].end(), [&](int e) { return e == v || dom[d].count(e); }))
                out[v] = d;
    return out;
}

vector<int> ref_depth(int n, const Edges& edges) {
    auto dom = ref_dom(n, edges);
    vector<vector<int>> preds(n);
    for (auto& e : edges) preds[e[1]].push_back(e[0]);
    std::map<int, std::set<int>> loops;
    for (auto& e : edges) {
        int u = e[0], h = e[1];
        if (!dom[u].count(h)) continue;
        auto& body = loops[h];
        body.insert(h);
        vector<int> st = {u};
        while (!st.empty()) {
            int x = st.back();
            st.pop_back();
            if (body.insert(x).second)
                for (int p : preds[x]) st.push_back(p);
        }
    }
    vector<int> depth(n);
    for (auto& [h, body] : loops)
        for (int x : body) depth[x]++;
    return depth;
}

vector<vector<int>> ref_phis(int n, const Edges& edges, const vector<vector<int>>& defs) {
    auto dom = ref_dom(n, edges);
    vector<std::set<int>> df(n);
    for (auto& e : edges)
        for (int x = 0; x < n; x++)
            if (dom[e[0]].count(x) && !(dom[e[1]].count(x) && x != e[1])) df[x].insert(e[1]);
    vector<vector<int>> out;
    for (auto& sites : defs) {
        std::set<int> res;
        vector<int> work(sites.begin(), sites.end());
        while (!work.empty()) {
            int b = work.back();
            work.pop_back();
            for (int y : df[b])
                if (res.insert(y).second) work.push_back(y);
        }
        out.push_back({res.begin(), res.end()});
    }
    return out;
}

vector<vector<int>> ref_groups(int n, const Edges& calls) {
    vector<std::set<int>> r(n);
    for (int s = 0; s < n; s++) r[s] = reach(n, calls, s);
    std::set<vector<int>> groups;
    for (int s = 0; s < n; s++) {
        vector<int> comp;
        for (int t = 0; t < n; t++)
            if (r[s].count(t) && r[t].count(s)) comp.push_back(t);
        bool self = std::any_of(calls.begin(), calls.end(), [&](auto& c) { return c[0] == s && c[1] == s; });
        if (comp.size() > 1 || self) groups.insert(comp);
    }
    return {groups.begin(), groups.end()};
}


using Blocks = vector<vector<vector<std::string>>>;
vector<vector<std::string>> ref_live(const Blocks& blocks, const vector<vector<int>>& succ) {
    std::set<std::string> names;
    for (auto& b : blocks)
        for (auto& st : b)
            for (auto& x : st)
                if (!x.empty()) names.insert(x);
    auto live_at = [&](int b0, const std::string& x) {
        std::set<int> seen;
        vector<int> todo = {b0};
        while (!todo.empty()) {
            int c = todo.back();
            todo.pop_back();
            if (!seen.insert(c).second) continue;
            bool killed = false;
            for (auto& st : blocks[c]) {
                if (std::find(st.begin() + 1, st.end(), x) != st.end()) return true;
                if (st[0] == x) { killed = true; break; }
            }
            if (!killed) for (int s : succ[c]) todo.push_back(s);
        }
        return false;
    };
    vector<vector<std::string>> out(blocks.size());
    for (int b = 0; b < (int)blocks.size(); b++)
        for (auto& x : names)
            if (live_at(b, x)) out[b].push_back(x);
    return out;
}

Edges random_cfg(int n) {
    Edges edges;
    for (int v = 1; v < n; v++) edges.push_back({R(0, v - 1), v});
    for (int k = R(0, 2 * n); k--;) edges.push_back({R(0, n - 1), R(0, n - 1)});
    std::shuffle(edges.begin(), edges.end(), rng);
    return edges;
}

int main() {
    Edges e1 = {{0, 1}, {1, 2}, {1, 3}, {2, 4}, {3, 4}, {4, 1}, {4, 5}};
    assert((immediate_dominators(6, e1) == vector<int>{-1, 0, 1, 1, 1, 4}));
    assert((loop_nesting_depth(6, {{0, 1}, {1, 2}, {2, 3}, {3, 2}, {3, 4}, {4, 1}, {4, 5}}) == vector<int>{0, 1, 2, 2, 1, 0}));
    assert((loop_nesting_depth(4, {{0, 1}, {0, 2}, {1, 2}, {2, 1}, {2, 3}}) == vector<int>{0, 0, 0, 0}));
    vector<vector<vector<std::string>>> blocks = {{{"a"}, {"b"}}, {{"c", "a", "b"}, {"a", "c"}}, {{"b", "b"}}, {{"", "c"}}};
    assert((live_variables(blocks, {{1}, {2}, {1, 3}, {}}) == vector<vector<std::string>>{{}, {"a", "b"}, {"a", "b", "c"}, {"c"}}));
    assert((place_phis(6, e1, {{0, 2}, {5}, {2, 3}}) == vector<vector<int>>{{1, 4}, {}, {1, 4}}));
    assert((recursive_function_groups(6, {{0, 1}, {1, 2}, {2, 1}, {2, 3}, {3, 3}, {4, 5}, {5, 0}}) == vector<vector<int>>{{1, 2}, {3}}));

    for (int it = 0; it < 1500; it++) {
        int n = R(1, 9);
        Edges edges = random_cfg(n);
        assert(immediate_dominators(n, edges) == ref_idom(n, edges));
        assert(loop_nesting_depth(n, edges) == ref_depth(n, edges));
        vector<vector<int>> defs(3);
        for (auto& d : defs)
            for (int k = R(1, n); k--;) d.push_back(R(0, n - 1));
        assert(place_phis(n, edges, defs) == ref_phis(n, edges, defs));
        Edges calls;
        for (int k = R(0, 2 * n); k--;) calls.push_back({R(0, n - 1), R(0, n - 1)});
        assert(recursive_function_groups(n, calls) == ref_groups(n, calls));
    }


    for (int it = 0; it < 1500; it++) {
        int m = R(1, 7), k = R(1, 4);
        std::string names = std::string("abcd").substr(0, k);
        Blocks blocks(m);
        for (auto& b : blocks)
            for (int j = R(0, 3); j--;) {
                vector<std::string> st = {R(0, k) == k ? "" : std::string(1, names[R(0, k - 1)])};
                for (int u = R(0, 2); u--;) st.push_back(std::string(1, names[R(0, k - 1)]));
                b.push_back(st);
            }
        vector<vector<int>> succ(m);
        for (auto& s : succ)
            for (int j = R(0, 2); j--;) s.push_back(R(0, m - 1));
        assert(live_variables(blocks, succ) == ref_live(blocks, succ));
    }

    int n = 100000;  // deep chains: no recursion, no quadratic behavior
    Edges ring;
    for (int i = 0; i + 1 < n; i++) ring.push_back({i, i + 1});
    ring.push_back({n - 1, 0});
    vector<int> expect(n);
    std::iota(expect.begin(), expect.end(), -1);
    assert(immediate_dominators(n, ring) == expect);
    assert(loop_nesting_depth(n, ring) == vector<int>(n, 1));
    assert(recursive_function_groups(n, ring).size() == 1);
    std::puts("all ok");
}
