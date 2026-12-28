#include "snippets.inc"
#include <cassert>
#include <cstdio>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <map>
using std::vector; using std::string;
std::mt19937 rng(42);
int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
int oranges(vector<vector<int>> grid) {
    int m = grid.size(), n = grid[0].size();
    vector<vector<int>> g(m * n); vector<int> rotten; int fresh = 0;
    for (int r = 0; r < m; r++) for (int c = 0; c < n; c++) {
        if (grid[r][c] == 2) rotten.push_back(r * n + c);
        if (grid[r][c] == 1) fresh++;
        if (grid[r][c]) for_each_neighbor(grid, r, c, [&](int nr, int nc) { if (grid[nr][nc] == 1) g[r * n + c].push_back(nr * n + nc); });
    }
    auto d = bfs(g, rotten); int reached = 0, mx = 0;
    for (int i = 0; i < m * n; i++) if (d[i] > 0) { reached++; mx = std::max(mx, d[i]); }
    return reached < fresh ? -1 : mx;
}
int open_lock(vector<string> deadends, string target) {
    std::unordered_set<string> dead(deadends.begin(), deadends.end());
    if (dead.count("0000")) return -1;
    return shortest(string("0000"), target, [&](const string& s) {
        vector<string> out;
        for (int i = 0; i < 4; i++) for (int step : {1, 9}) { string v = s; v[i] = '0' + (s[i] - '0' + step) % 10; if (!dead.count(v)) out.push_back(v); }
        return out; });
}
int main() {
    assert(oranges({{2,1,1},{1,1,0},{0,1,1}}) == 4); assert(oranges({{2,1,1},{0,1,1},{1,0,1}}) == -1); assert(oranges({{0,2}}) == 0);
    { vector<string> G = {"11000","11000","00100","00011"}; int m = 4, n = 5; vector<vector<int>> g(m * n); int water = 0;
      for (int r = 0; r < m; r++) for (int c = 0; c < n; c++) { if (G[r][c] == '0') { water++; continue; }
          for_each_neighbor(G, r, c, [&](int nr, int nc) { if (G[nr][nc] == '1') g[r*n+c].push_back(nr*n+nc); }); }
      assert(count_components(g) - water == 3); }
    for (int it = 0; it < 20000; it++) { int n = R(1, 7); vector<vector<int>> g(n); for (int e = R(0, 12); e--; ) g[R(0, n-1)].push_back(R(0, n-1)); assert(has_cycle(g) == iterative::has_cycle(g)); }
    { int n = 200001; vector<vector<int>> g(n); for (int i = 0; i + 1 < n; i++) g[i].push_back(i + 1); assert(!iterative::has_cycle(g)); g[n-1].push_back(0); assert(iterative::has_cycle(g)); }
    { auto o = topo_sort(4, {{0,1},{0,2},{1,3},{2,3}}); assert(o && (*o)[0] == 0 && o->back() == 3); assert(!topo_sort(2, {{0,1},{1,0}})); }
    { auto red = [](vector<vector<int>> e) { DSU d(e.size() + 1); for (auto& x : e) if (!d.unite(x[0], x[1])) return x; return vector<int>{}; };
      assert((red({{1,2},{1,3},{2,3}}) == vector<int>{2,3})); assert((red({{1,2},{2,3},{3,4},{1,4},{1,5}}) == vector<int>{1,4})); }
    { auto ndt = [](vector<vector<int>> t, int n, int k) { vector<vector<std::pair<int,int>>> g(n + 1); for (auto& x : t) g[x[0]].push_back({x[1], x[2]});
        auto d = dijkstra(g, k); long long mx = 0; for (int i = 1; i <= n; i++) { if (d[i] == LLONG_MAX) return -1LL; mx = std::max(mx, d[i]); } return mx; };
      assert(ndt({{2,1,1},{2,3,1},{3,4,1}}, 4, 2) == 2); assert(ndt({{1,2,1}}, 2, 2) == -1); }
    assert(count_paths(7, {{0,6,7},{0,1,2},{1,2,3},{1,3,3},{6,3,3},{3,5,1},{6,5,1},{2,5,1},{0,4,5},{4,6,2}}) == 4);
    for (int it = 0; it < 2000; it++) {
        int n = R(2, 7); vector<vector<int>> roads;
        for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 9) < 6) roads.push_back({u, v, R(1, 3)});
        vector<vector<std::pair<int,int>>> g(n); for (auto& r : roads) { g[r[0]].push_back({r[1], r[2]}); g[r[1]].push_back({r[0], r[2]}); }
        long long best = LLONG_MAX, cnt = 0; vector<bool> seen(n);
        auto dfs = [&](auto&& self, int u, long long cost) -> void { if (u == n - 1) { if (cost < best) best = cost, cnt = 1; else if (cost == best) cnt++; return; }
            for (auto [v, w] : g[u]) if (!seen[v]) { seen[v] = true; self(self, v, cost + w); seen[v] = false; } };
        seen[0] = true; dfs(dfs, 0, 0); assert(count_paths(n, roads) == cnt);
    }
    assert(open_lock({"0201","0101","0102","1212","2002"}, "0202") == 6);
    assert(open_lock({"8887","8889","8878","8898","8788","8988","7888","9888"}, "8888") == -1);
    assert(!is_bipartite({{1,2,3},{0,2},{0,1,3},{0,2}})); assert(is_bipartite({{1,3},{0,2},{1,3},{0,2}}));
    { vector<std::pair<int,int>> P = {{0,0},{2,2},{3,10},{5,2},{7,0}};
      auto man = [&](int i, int j) { return std::abs(P[i].first - P[j].first) + std::abs(P[i].second - P[j].second); };
      assert(prim_dense(5, man) == 20);
      vector<std::array<int,3>> E; for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) E.push_back({man(i, j), i, j});
      assert(kruskal(5, E) == 20);
      vector<int> wells = {1,2,2}; vector<std::array<int,3>> W = {{1,1,2},{1,2,3}}; for (int i = 0; i < 3; i++) W.push_back({wells[i], 0, i + 1});
      assert(kruskal(4, W) == 3); assert(kruskal(3, {{1,0,1}}) == -1); }
    { auto und = [](int n, const vector<std::array<int,3>>& es) { vector<vector<std::pair<int,int>>> g(n);
          for (auto [w, u, v] : es) { g[u].push_back({v, w}); g[v].push_back({u, w}); } return g; };
      vector<std::pair<int,int>> P = {{0,0},{2,2},{3,10},{5,2},{7,0}}; vector<std::array<int,3>> E;
      for (int i = 0; i < 5; i++) for (int j = i + 1; j < 5; j++) E.push_back({std::abs(P[i].first - P[j].first) + std::abs(P[i].second - P[j].second), i, j});
      assert(prim(und(5, E)) == 20); assert(prim(und(3, {{1,0,1}})) == -1); assert(prim(und(1, {})) == 0);
      for (int t = 0; t < 2000; t++) {  // heap Prim agrees with Kruskal, ties and multi-edges included
          int n = R(1, 8); vector<std::array<int,3>> es; int m = R(0, 20);
          for (int i = 0; i < m; i++) es.push_back({R(0, 3), R(0, n - 1), R(0, n - 1)});
          assert(prim(und(n, es)) == kruskal(n, es)); } }
    { auto ch = [](int n, vector<vector<int>> f, int s, int d, int k) { auto r = bellman_ford(n, f, s, k + 1)[d]; return r == LLONG_MAX ? -1LL : r; };
      assert(ch(4, {{0,1,100},{1,2,100},{2,0,100},{1,3,600},{2,3,200}}, 0, 3, 1) == 700);
      assert(ch(3, {{0,1,100},{1,2,100},{0,2,500}}, 0, 2, 1) == 200); assert(ch(3, {{0,1,100},{1,2,100},{0,2,500}}, 0, 2, 0) == 500); }
    for (int it = 0; it < 3000; it++) { int n = R(1, 8); vector<vector<std::pair<int,int>>> g(n); for (int e = R(0, 20); e--; ) g[R(0, n-1)].push_back({R(0, n-1), R(0, 1)});
        auto a = zero_one_bfs(g, 0); auto b = dijkstra(g, 0);
        for (int i = 0; i < n; i++) assert((a[i] == INT_MAX) == (b[i] == LLONG_MAX) && (a[i] == INT_MAX || a[i] == b[i])); }
    assert(min_cost({{1,1,1,1},{2,2,2,2},{1,1,1,1},{2,2,2,2}}) == 3); assert(min_cost({{1,1,3},{3,2,2},{1,1,4}}) == 0); assert(min_cost({{1,2},{4,3}}) == 1);
    { auto pc3 = [](int n, vector<vector<int>> rel, vector<int> t) { for (auto& r : rel) r[0]--, r[1]--; return *heaviest_path(n, rel, t); };
      assert(pc3(3, {{1,3},{2,3}}, {3,2,5}) == 8); assert(pc3(5, {{1,5},{2,5},{3,5},{3,4},{4,5}}, {1,2,3,4,5}) == 12); assert(!heaviest_path(2, {{0,1},{1,0}}, {1,1})); }
    assert(longest_increasing_path({{9,9,4},{6,6,8},{2,1,1}}) == 4); assert(longest_increasing_path({{3,4,5},{3,2,6},{2,2,1}}) == 4);
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 9); vector<int> nxt(n); for (auto& x : nxt) x = R(-1, n - 1);
        std::set<std::set<int>> cyc;
        for (int s = 0; s < n; s++) { vector<int> seen; int u = s;
            while (u != -1 && std::find(seen.begin(), seen.end(), u) == seen.end()) { seen.push_back(u); u = nxt[u]; }
            if (u != -1) cyc.insert(std::set<int>(std::find(seen.begin(), seen.end(), u), seen.end())); }
        vector<int> exp; for (auto& c : cyc) exp.push_back(c.size());
        auto got = cycle_lengths(nxt); std::sort(exp.begin(), exp.end()); std::sort(got.begin(), got.end()); assert(got == exp);
    }
    assert(find_duplicate({1,3,4,2,2}) == 2 && find_duplicate({3,1,3,4,2}) == 3 && find_duplicate({3,3,3,3,3}) == 3);
    assert((sum_of_distances(6, {{0,1},{0,2},{2,3},{2,4},{2,5}}) == vector<int>{8,12,6,10,10,10}));
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 15); vector<vector<int>> edges; for (int i = 1; i < n; i++) edges.push_back({i, R(0, i - 1)});
        auto g = build_graph(n, edges); vector<int> ecc(n), sums(n);
        for (int s = 0; s < n; s++) { auto d = bfs(g, {s}); ecc[s] = *std::max_element(d.begin(), d.end()); for (int x : d) sums[s] += x; }
        assert(tree_diameter(g) == *std::max_element(ecc.begin(), ecc.end()));
        int mn = *std::min_element(ecc.begin(), ecc.end()); vector<int> cen; for (int s = 0; s < n; s++) if (ecc[s] == mn) cen.push_back(s);
        auto tc = tree_centers(n, edges); std::sort(tc.begin(), tc.end()); assert(tc == cen);
        assert(sum_of_distances(n, edges) == sums);
        LCA L(n, edges, 0); vector<int> par(n, -1); for (auto& e : edges) par[e[0]] = e[1];
        auto anc = [&](int x) { vector<int> a; while (x != -1) { a.push_back(x); x = par[x]; } return a; };
        for (int q = 0; q < 10; q++) { int a = R(0, n-1), b = R(0, n-1); auto A = anc(a), Bv = anc(b);
            int exp = *std::find_if(Bv.begin(), Bv.end(), [&](int x) { return std::find(A.begin(), A.end(), x) != A.end(); });
            assert(L.query(a, b) == exp); int k = R(0, A.size() - 1); assert(L.kth_ancestor(a, k) == A[k]); }
    }
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 30); vector<TreeNode> nodes(n, TreeNode{0, nullptr, nullptr}); std::map<TreeNode*, TreeNode*> par;
        for (int i = 1; i < n; i++) { TreeNode* cur = &nodes[R(0, i - 1)]; while (cur->left && cur->right) cur = R(0, 1) ? cur->left : cur->right;
            (cur->left ? cur->right : cur->left) = &nodes[i]; par[&nodes[i]] = cur; }
        auto anc = [&](TreeNode* x) { vector<TreeNode*> a; while (x) { a.push_back(x); x = par.count(x) ? par[x] : nullptr; } return a; };
        for (int q = 0; q < 10; q++) { TreeNode *a = &nodes[R(0, n-1)], *b = &nodes[R(0, n-1)]; auto A = anc(a), Bv = anc(b);
            TreeNode* exp = *std::find_if(Bv.begin(), Bv.end(), [&](TreeNode* x) { return std::find(A.begin(), A.end(), x) != A.end(); });
            assert(lowest_common_ancestor(&nodes[0], a, b) == exp); }
    }
    { vector<vector<int>> g = build_graph(4, {{0,1},{1,2},{2,0},{1,3}}); auto br = bridges(g); assert(br.size() == 1); std::sort(br[0].begin(), br[0].end()); assert((br[0] == vector<int>{1,3})); }
    { auto city = [](int n, vector<vector<int>> e, int thr) { vector<vector<int>> both = e; for (auto& x : e) both.push_back({x[1], x[0], x[2]});
        auto d = floyd_warshall(n, both); int best = -1, bc = INT_MAX;
        for (int i = 0; i < n; i++) { int c = 0; for (int j = 0; j < n; j++) c += d[i][j] <= thr; if (c <= bc) bc = c, best = i; } return best; };
      assert(city(4, {{0,1,3},{1,2,1},{1,3,4},{2,3,1}}, 4) == 3); assert(city(5, {{0,1,2},{0,4,8},{1,2,3},{1,4,2},{2,3,1},{3,4,1}}, 2) == 0); }
    { auto itin = [](vector<vector<string>> t) { std::sort(t.rbegin(), t.rend()); std::unordered_map<string, vector<string>> g; for (auto& x : t) g[x[0]].push_back(x[1]); return euler_path(g, string("JFK")); };
      assert((itin({{"MUC","LHR"},{"JFK","MUC"},{"SFO","SJC"},{"LHR","SFO"}}) == vector<string>{"JFK","MUC","LHR","SFO","SJC"}));
      assert((itin({{"JFK","KUL"},{"JFK","NRT"},{"NRT","JFK"}}) == vector<string>{"JFK","NRT","JFK","KUL"}));
      std::unordered_map<int, vector<int>> g; std::unordered_map<int, int> deg;
      for (auto& p : vector<vector<int>>{{5,1},{4,5},{11,9},{9,4}}) { g[p[0]].push_back(p[1]); deg[p[0]]++; deg[p[1]]--; }
      int start = 5; for (auto [u, d] : deg) if (d == 1) start = u; assert((euler_path(g, start) == vector<int>{11,9,4,5,1})); }
    std::puts("all ok");
}
