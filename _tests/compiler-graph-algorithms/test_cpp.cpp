#include "post2.inc"  // built from the post by extract_blocks.py
#include <cassert>
#include <cstdio>
#include <random>
std::mt19937 rng(7);
int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
using std::vector; using std::set; using std::string; using std::map;

Graph rand_cfg(int n, int extra, bool entry_preds) {
    Graph s(n);
    for (int v = 1; v < n; v++) s[R(0, v - 1)].push_back(v);
    for (int e = 0; e < extra; e++) {
        int u = R(0, n - 1), v = R(0, n - 1);
        if (!entry_preds && v == 0) continue;
        if (std::find(s[u].begin(), s[u].end(), v) == s[u].end()) s[u].push_back(v);
    }
    return s;
}
set<int> reach(const Graph& g, int s, int banned = -1) {
    if (s == banned) return {};
    set<int> seen = {s}; vector<int> st = {s};
    while (!st.empty()) { int u = st.back(); st.pop_back();
        for (int v : g[u]) if (v != banned && seen.insert(v).second) st.push_back(v); }
    return seen;
}
using Val = std::pair<int,int>;  // (block, stmt index); (-1,-1) = undefined
vector<vector<Val>> run_orig(const vector<vector<Stmt>>& code, const vector<int>& path) {
    map<string, Val> env; vector<vector<Val>> log;
    for (int b : path) for (int k = 0; k < (int)code[b].size(); k++) {
        vector<Val> row; for (auto& s : code[b][k].srcs) row.push_back(env.count(s) ? env[s] : Val{-1,-1});
        log.push_back(row); env[code[b][k].dst] = {b, k}; }
    return log;
}
vector<vector<Val>> run_ssa(const vector<vector<Stmt>>& code, const vector<map<string, Phi>>& phi, const vector<int>& path) {
    map<string, Val> env; env["undef"] = {-1,-1}; vector<vector<Val>> log; int prev = -1;
    for (int b : path) {
        map<string, Val> upd; for (auto& [v, node] : phi[b]) upd[node.dst] = env.at(node.args.at(prev));
        for (auto& [k, v] : upd) env[k] = v;
        for (int k = 0; k < (int)code[b].size(); k++) {
            vector<Val> row; for (auto& s : code[b][k].srcs) row.push_back(env.at(s));
            log.push_back(row); env[code[b][k].dst] = {b, k}; }
        prev = b;
    }
    return log;
}

int main() {
    // 1
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 9); Graph s = rand_cfg(n, R(0, 12), true);
        auto d = dfs_orders(s);
        vector<int> P(n), Q(n);
        assert((int)d.preorder.size() == n && d.rpo[0] == 0);
        for (int i = 0; i < n; i++) P[d.preorder[i]] = i, Q[d.postorder[i]] = i;
        for (auto& [e, k] : d.kinds) { auto [u, v] = e;
            if (k == Edge::Back) assert(P[v] <= P[u] && Q[u] <= Q[v]);
            if (k == Edge::Tree || k == Edge::Forward) assert(P[u] < P[v] && Q[v] < Q[u]);
            if (k == Edge::Cross) assert(P[v] < P[u] && Q[v] < Q[u]); }
    }
    // 2, 3, 4
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 10); Graph s = rand_cfg(n, R(0, 14), false);
        if (R(0, 9) < 3) { s.push_back({R(0, n + 1)}); s.push_back({R(0, n + 1)}); }
        int N = s.size();
        auto idom = dominators(s); DomTree dt(idom);
        auto Rch = reach(s, 0);
        auto D = [&](int a, int b) { return a == b || !reach(s, 0, a).count(b); };
        for (int a : Rch) for (int b : Rch) assert(dt.dominates(a, b) == D(a, b));
        for (int b = 0; b < N; b++) assert((idom[b] == -1) == !Rch.count(b));
        for (int b : Rch) { if (b == 0) continue;
            assert(idom[b] != b && D(idom[b], b));
            for (int a : Rch) if (a != b && D(a, b)) assert(D(a, idom[b])); }
        auto df = dominance_frontiers(s, idom);
        for (int x : Rch) { set<int> exp;
            for (int y : Rch) for (int p : Rch)
                if (std::count(s[p].begin(), s[p].end(), y) && D(x, p) && !(x != y && D(x, y))) exp.insert(y);
            assert(df[x] == exp); }
        auto loops = natural_loops(s, idom);
        Graph rev(N); for (int u : Rch) for (int v : s[u]) rev[v].push_back(u);
        for (auto& [h, body] : loops) { set<int> exp = {h};
            for (int u : Rch) if (std::count(s[u].begin(), s[u].end(), h) && D(h, u)) { auto r = reach(rev, u, h); exp.insert(r.begin(), r.end()); }
            assert(body == exp); }
        Graph fw(N); for (int u : Rch) for (int v : s[u]) if (!D(v, u)) fw[u].push_back(v);
        bool acyclic = true; for (auto& c : sccs(fw)) if (c.size() > 1 || std::count(fw[c[0]].begin(), fw[c[0]].end(), c[0])) acyclic = false;
        assert(is_reducible(s, idom) == acyclic);
    }
    { Graph s = {{1, 2}, {2}, {1}}; assert(!is_reducible(s, dominators(s))); }
    // SSA
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 8); Graph s = rand_cfg(n, R(0, 10), false);
        vector<string> V = {"x", "y", "z"}; V.resize(R(1, 3));
        vector<vector<Stmt>> code(n);
        for (auto& blk : code) for (int k = R(0, 3); k--; ) { Stmt st{V[R(0, V.size() - 1)], {}};
            for (auto& v : V) if (R(0, 1)) st.srcs.push_back(v); blk.push_back(st); }
        auto orig = code; auto idom = dominators(s);
        map<string, set<int>> defsites; for (int b = 0; b < n; b++) for (auto& st : code[b]) defsites[st.dst].insert(b);
        auto phis = place_phis(dominance_frontiers(s, idom), defsites);
        auto phi = rename(code, s, idom, phis);
        set<string> names; int cnt = 0;
        for (auto& blk : code) for (auto& st : blk) { names.insert(st.dst); cnt++; }
        for (auto& m : phi) for (auto& [v, node] : m) { names.insert(node.dst); cnt++; }
        assert((int)names.size() == cnt);
        for (int r = 0; r < 5; r++) { vector<int> path = {0}; int b = 0;
            for (int k = R(0, 15); k--; ) { if (s[b].empty()) break; b = s[b][R(0, s[b].size() - 1)]; path.push_back(b); }
            assert(run_orig(orig, path) == run_ssa(code, phi, path)); }
    }
    // 5
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 9); Graph s(n); for (auto& v : s) for (int k = R(0, 3); k--; ) v.push_back(R(0, n - 1));
        vector<set<int>> Rr(n); for (int u = 0; u < n; u++) Rr[u] = reach(s, u);
        auto comps = sccs(s); vector<int> pos(n, -1);
        for (int i = 0; i < (int)comps.size(); i++) for (int v : comps[i]) { assert(pos[v] == -1); pos[v] = i; }
        for (int u = 0; u < n; u++) for (int v = 0; v < n; v++) assert((pos[u] == pos[v]) == (Rr[u].count(v) && Rr[v].count(u)));
        for (int u = 0; u < n; u++) for (int v : s[u]) assert(pos[v] <= pos[u]);
    }
    { Graph big(200000); for (int i = 0; i + 1 < 200000; i++) big[i] = {i + 1}; big.back() = {0}; assert(sccs(big).size() == 1); }
    // 6
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 9); Graph s = rand_cfg(n, R(0, 12), false); s[n - 1].clear();
        for (int u = 0; u < n; u++) if (!reach(s, u).count(n - 1)) s[u].push_back(n - 1);
        vector<string> V = {"a", "b", "c", "d"};
        vector<VarSet> use(n), defs(n);
        for (int b = 0; b < n; b++) for (auto& v : V) { if (R(0, 3) == 0) use[b].insert(v); if (R(0, 3) == 0) defs[b].insert(v); }
        auto [li, lo] = liveness(s, use, defs);
        vector<VarSet> IN(n), OUT(n); bool ch = true;
        while (ch) { ch = false; for (int b = 0; b < n; b++) { VarSet o; for (int x : s[b]) o.insert(IN[x].begin(), IN[x].end());
            VarSet i = use[b]; for (auto& v : o) if (!defs[b].count(v)) i.insert(v);
            if (o != OUT[b] || i != IN[b]) { OUT[b] = o; IN[b] = i; ch = true; } } }
        assert(li == IN && lo == OUT);
    }
    // 7
    for (int it = 0; it < 3000; it++) {
        int nv = R(2, 7); vector<std::tuple<int,int,int>> st;
        for (int k = R(1, 8); k--; ) st.push_back({R(0, 3), R(0, nv - 1), R(0, nv - 1)});
        vector<set<int>> pts(nv); bool ch = true;
        while (ch) { ch = false; for (auto [k, a, b] : st) { size_t before = 0; for (auto& p : pts) before += p.size();
            if (k == 0) pts[a].insert(b);
            if (k == 1) pts[a].insert(pts[b].begin(), pts[b].end());
            if (k == 2) for (int t : set<int>(pts[b])) pts[a].insert(pts[t].begin(), pts[t].end());
            if (k == 3) for (int t : set<int>(pts[a])) pts[t].insert(pts[b].begin(), pts[b].end());
            size_t after = 0; for (auto& p : pts) after += p.size(); ch |= after != before; } }
        Steensgaard sg(nv);
        for (auto [k, a, b] : st) { if (k == 0) sg.addr(a, b); if (k == 1) sg.copy(a, b); if (k == 2) sg.load(a, b); if (k == 3) sg.store(a, b); }
        for (int p = 0; p < nv; p++) { for (int x : pts[p]) assert(sg.find(x) == sg.pts(p));
            for (int q = 0; q < nv; q++) { bool common = false; for (int x : pts[p]) common |= pts[q].count(x) > 0; if (common) assert(sg.may_alias(p, q)); } }
    }
    { Steensgaard sg(4); sg.addr(0, 2); sg.addr(1, 3); assert(!sg.may_alias(0, 1)); sg.copy(0, 1); assert(sg.may_alias(0, 1)); }
    // 8
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 8); vector<string> L = {"c0", "c1", "add", "phi"}; vector<string> label(n); Graph ops(n);
        for (int v = 0; v < n; v++) { label[v] = L[R(0, 3)]; if (label[v][0] != 'c') ops[v] = {R(0, n - 1), R(0, n - 1)}; }
        set<std::pair<int,int>> E; for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if (label[a] == label[b]) E.insert({a, b});
        bool ch = true;
        while (ch) { ch = false; for (auto e : set<std::pair<int,int>>(E)) { auto [a, b] = e;
            for (size_t i = 0; i < ops[a].size(); i++) if (!E.count({ops[a][i], ops[b][i]})) { E.erase(e); ch = true; break; } } }
        auto c = congruence_classes(label, ops);
        for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) assert((c[a] == c[b]) == (E.count({a, b}) > 0));
    }
    { auto c = congruence_classes({"c0", "c1", "phi", "add", "phi", "add"}, {{}, {}, {0, 3}, {2, 1}, {0, 5}, {4, 1}});
      assert(c[2] == c[4] && c[3] == c[5]); }
    // 9 + 12a
    { vector<vector<Stmt>> code = {{{"a", {}}, {"b", {}}, {"c", {"a", "b"}}, {"d", {"c"}}, {"e", {"a", "d"}}}};
      auto g = build_interference(code, {VarSet{}}); assert((g["a"] == set<string>{"b", "c", "d"}) && g["e"].empty()); }
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 10); Interference g; for (int v = 0; v < n; v++) g[std::to_string(v)];
        for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 9) < 4) { g[std::to_string(u)].insert(std::to_string(v)); g[std::to_string(v)].insert(std::to_string(u)); }
        int k = R(1, 4); auto [col, sp] = color(g, k);
        assert(col.size() + sp.size() == g.size());
        for (auto& [u, c] : col) { assert(0 <= c && c < k); for (auto& v : g[u]) assert(!col.count(v) || col[v] != c); }
        vector<std::pair<int,int>> iv(n); for (auto& p : iv) { p.first = R(0, 10); p.second = p.first + R(1, 5); }
        Interference h; for (int i = 0; i < n; i++) { h[std::to_string(i)];
            for (int j = 0; j < n; j++) if (i != j && iv[i].first < iv[j].second && iv[j].first < iv[i].second) h[std::to_string(i)].insert(std::to_string(j)); }
        auto cc = color_chordal(h); int clique = 0, mx = 0;
        for (int t = 0; t < 20; t++) { int c = 0; for (auto [s0, e] : iv) c += s0 <= t && t < e; clique = std::max(clique, c); }
        for (auto& [u, c] : cc) { mx = std::max(mx, c); for (auto& v : h[u]) assert(cc[v] != c); }
        assert(mx + 1 == clique);
        auto [slots, ns] = assign_slots(iv); assert(ns == clique);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (h[std::to_string(i)].count(std::to_string(j))) assert(slots[i] != slots[j]);
    }
    // 10
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 10); vector<std::pair<int,int>> deps;
        for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 9) < 3) deps.push_back({u, v});
        vector<int> lat(n); for (auto& l : lat) l = R(1, 4); int w = R(1, 3);
        auto st = list_schedule(n, deps, lat, w);
        for (auto [u, v] : deps) assert(st[v] >= st[u] + lat[u]);
        map<int,int> per; for (int c : st) assert(++per[c] <= w);
        auto big = list_schedule(n, deps, lat, n);
        vector<int> cp(n); for (int u = n - 1; u >= 0; u--) { cp[u] = lat[u]; for (auto [a, v] : deps) if (a == u) cp[u] = std::max(cp[u], lat[u] + cp[v]); }
        int ms = 0; for (int i = 0; i < n; i++) ms = std::max(ms, big[i] + lat[i]);
        assert(ms == *std::max_element(cp.begin(), cp.end()));
    }
    // 11
    { Tree r{"reg"}, k{"const"};
      auto sel = [](const Tree& t) { std::map<const Tree*, Selection> memo; return select(t, memo); };
      Tree t1{"+", {r, k}}; auto s1 = sel(t1); assert(s1.cost == 1 && s1.instrs == vector<string>{"addi"});
      Tree t2{"load", {{"+", {r, k}}}}; auto s2 = sel(t2); assert(s2.cost == 4 && s2.instrs == vector<string>{"loadoff"});
      Tree t3{"+", {{"*", {r, r}}, r}}; auto s3 = sel(t3); assert(s3.cost == 3 && s3.instrs == vector<string>{"madd"});
      Tree t4{"+", {{"*", {r, r}}, k}}; assert(sel(t4).cost == 4);
      Tree t5{"load", {{"+", {{"*", {r, r}}, k}}}}; auto s5 = sel(t5); assert(s5.cost == 7 && (s5.instrs == vector<string>{"mul", "loadoff"})); }
    // 12b
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 10); vector<Tensor> T(n); for (auto& t : T) { t.first_use = R(0, 8); t.last_use = t.first_use + R(0, 4); t.size = R(1, 8); }
        auto [off, arena] = plan_memory(T);
        for (int i = 0; i < n; i++) for (int j = i + 1; j < n; j++)
            if (T[i].first_use <= T[j].last_use && T[j].first_use <= T[i].last_use) assert(off[i] + T[i].size <= off[j] || off[j] + T[j].size <= off[i]);
        int lb = 0; for (int t = 0; t < 15; t++) { int s0 = 0; for (auto& x : T) if (x.first_use <= t && t <= x.last_use) s0 += x.size; lb = std::max(lb, s0); }
        assert(arena >= lb);
    }
    // 13
    for (int it = 0; it < 3000; it++) {
        int n = R(2, 9); Graph s(n); for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 99) < 35) s[u].push_back(v);
        set<int> grp; for (int k = R(1, std::min(4, n)); (int)grp.size() < k; ) grp.insert(R(0, n - 1));
        int rep = *grp.begin(); vector<int> m(n); for (int v = 0; v < n; v++) m[v] = grp.count(v) ? rep : v;
        Graph cs(n); for (int u = 0; u < n; u++) for (int v : s[u]) if (m[u] != m[v]) cs[m[u]].push_back(m[v]);
        bool acyclic = true; for (auto& c : sccs(cs)) if (c.size() > 1) acyclic = false;
        assert(can_fuse(s, grp) == acyclic);
    }
    // 14
    for (int it = 0; it < 1500; it++) {
        int n = R(2, 6); vector<vector<long long>> cap(n, vector<long long>(n, 0));
        for (int u = 0; u < n; u++) for (int v = 0; v < n; v++) if (u != v && R(0, 9) < 4) cap[u][v] = R(1, 5);
        auto [f, side] = min_cut(cap, 0, n - 1);
        long long best = LLONG_MAX;
        for (int S = 0; S < (1 << n); S++) { if (!(S & 1) || (S >> (n - 1) & 1)) continue; long long c = 0;
            for (int u = 0; u < n; u++) for (int v = 0; v < n; v++) if ((S >> u & 1) && !(S >> v & 1)) c += cap[u][v]; best = std::min(best, c); }
        assert(f == best && side[0] && !side[n - 1]);
        long long c = 0; for (int u = 0; u < n; u++) for (int v = 0; v < n; v++) if (side[u] && !side[v]) c += cap[u][v]; assert(c == f);
    }
    for (int it = 0; it < 500; it++) {
        int n = R(2, 7); vector<std::pair<int,int>> edges;
        for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 9) < 4) edges.push_back({u, v});
        vector<long long> size(n); for (auto& x : size) x = R(1, 9);
        auto saved = choose_saved(n, edges, size, {0}, {n - 1});
        Graph s(n); for (auto [u, v] : edges) s[u].push_back(v);
        auto blocked = [&](int S) { if (S & 1) return true; vector<int> st = {0}; set<int> seen = {0};
            while (!st.empty()) { int u = st.back(); st.pop_back(); if (u == n - 1) return false;
                for (int v : s[u]) if (!(S >> v & 1) && seen.insert(v).second) st.push_back(v); } return true; };
        int mask = 0; long long cost = 0; for (int v : saved) { mask |= 1 << v; cost += size[v]; }
        assert(blocked(mask));
        long long best = LLONG_MAX; for (int S = 0; S < (1 << n); S++) if (blocked(S)) { long long c = 0; for (int v = 0; v < n; v++) if (S >> v & 1) c += size[v]; best = std::min(best, c); }
        assert(cost == best);
    }
    std::puts("all ok");
}
