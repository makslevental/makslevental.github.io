#include "post2.inc"  // the second post (Stmt, dominators, DomTree)
#include "post5.inc"  // built from the post by extract_blocks.py
#include <cassert>
#include <cstdio>
#include <random>
#include <tuple>
std::mt19937 rng(9);
int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
using std::vector; using std::set; using std::string; using std::map;
Graph rand_dag(int n, int pct) { Graph s(n); for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 99) < pct) s[u].push_back(v); return s; }
vector<vector<bool>> closure(const Graph& s) { int n = s.size(); vector<vector<bool>> r(n, vector<bool>(n));
    for (int u = n - 1; u >= 0; u--) for (int v : s[u]) { r[u][v] = true; for (int w = 0; w < n; w++) if (r[v][w]) r[u][w] = true; } return r; }
int main() {
    const double INF = std::numeric_limits<double>::infinity();
    // 1 streams
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 8); Graph s = rand_dag(n, R(0, 60)); auto r = closure(s);
        auto [stream, cnt] = assign_streams(s);
        int width = 0;
        for (int S = 1; S < (1 << n); S++) { bool anti = true;
            for (int a = 0; a < n; a++) for (int b = 0; b < n; b++) if ((S >> a & 1) && (S >> b & 1) && r[a][b]) anti = false;
            if (anti) width = std::max(width, __builtin_popcount(S)); }
        assert(cnt == width);
        for (int c = 0; c < cnt; c++) { vector<int> ks; for (int v = 0; v < n; v++) if (stream[v] == c) ks.push_back(v);
            assert(!ks.empty()); for (size_t i = 1; i < ks.size(); i++) assert(r[ks[i - 1]][ks[i]]); }
    }
    // 2 dyck
    for (int it = 0; it < 1500; it++) {
        int n = R(1, 5); vector<LabeledEdge> edges;
        for (int k = R(0, 8); k--; ) { int t = R(0, 4); edges.push_back({R(0, n - 1), R(0, n - 1), t == 0 ? (char)0 : (t % 2 ? '(' : ')'), (t - 1) / 2}); }
        auto got = dyck_reachability(n, edges);
        set<std::pair<int,int>> S; for (int v = 0; v < n; v++) S.insert({v, v});
        for (auto& e : edges) if (!e.paren) S.insert({e.u, e.v});
        while (true) { auto nw = S;
            for (auto [a, b] : S) for (auto [b2, c] : S) if (b == b2) nw.insert({a, c});
            for (auto& o : edges) if (o.paren == '(') for (auto& c : edges) if (c.paren == ')' && c.kind == o.kind && S.count({o.v, c.u})) nw.insert({o.u, c.v});
            if (nw == S) break; S = nw; }
        assert(got == S);
    }
    // 3 pbqp
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 6), k = R(1, 3); vector<Vec> cost(n, Vec(k)); for (auto& c : cost) for (auto& x : c) x = vector<int>{0, 1, 2, 3, 5}[R(0, 4)];
        map<std::pair<int,int>, Mat> edges;
        for (int u = 0; u < n; u++) for (int v = u + 1; v < n; v++) if (R(0, 99) < 45) { Mat m(k, Vec(k));
            for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) { int t = R(0, 3); m[i][j] = t == 3 ? (i == j ? INF : 0) : vector<double>{0, 1, 4}[t]; } edges[{u, v}] = m; }
        auto [ch, heur] = pbqp(cost, edges);
        auto total = [&](const vector<int>& c) { double t = 0; for (int u = 0; u < n; u++) t += cost[u][c[u]]; for (auto& [e, m] : edges) t += m[c[e.first]][c[e.second]]; return t; };
        double best = INF; vector<int> c(n, 0);
        while (true) { best = std::min(best, total(c)); int i = 0; while (i < n && ++c[i] == k) c[i++] = 0; if (i == n) break; }
        if (!heur) assert(total(ch) == best); else assert(total(ch) >= best);
    }
    // 4 slp
    { map<string, Def> defs = {{"a0", {"load", {}}}, {"a1", {"load", {}}}, {"b0", {"load", {}}}, {"b1", {"load", {}}}, {"s0", {"+", {"a0", "b0"}}}, {"s1", {"+", {"a1", "b1"}}}};
      map<string, std::pair<string,int>> addr = {{"a0", {"a", 0}}, {"a1", {"a", 1}}, {"b0", {"b", 0}}, {"b1", {"b", 1}}};
      auto [p, g] = slp_tree(defs, {"s0", "s1"}, addr); assert(p.size() == 3 && g == 3);
      addr["b1"] = {"b", 7}; auto [p2, g2] = slp_tree(defs, {"s0", "s1"}, addr); assert(p2.size() == 2 && g2 == 0);
      map<string, Def> d3 = {{"x", {"load", {}}}, {"m0", {"*", {"x", "x"}}}, {"m1", {"*", {"x", "x"}}}};
      auto [p3, g3] = slp_tree(d3, {"m0", "m1"}, {{"x", {"p", 0}}}); assert(p3.size() == 1 && g3 == -1);
      map<string, Def> d4 = {{"p", {"load", {}}}, {"q", {"+", {"p", "p"}}}, {"r", {"+", {"q", "p"}}}};
      auto [p4, g4] = slp_tree(d4, {"q", "r"}, {{"p", {"p", 0}}}); assert(p4.empty() && g4 == -2); }
    // 5 dag peak
    for (int it = 0; it < 800; it++) {
        int n = R(1, 7); Graph s = rand_dag(n, 40); vector<long long> size(n); for (auto& x : size) x = R(1, 9);
        auto [peak, order] = min_peak_dag(s, size);
        auto sim = [&](const vector<int>& o) { set<int> done; long long mx = 0;
            for (int v : o) { long long live = 0; for (int u : done) for (int w : s[u]) if (!done.count(w)) { live += size[u]; break; } mx = std::max(mx, live + size[v]); done.insert(v); } return mx; };
        vector<int> p(n); std::iota(p.begin(), p.end(), 0); long long best = LLONG_MAX;
        do { vector<int> pos(n); for (int i = 0; i < n; i++) pos[p[i]] = i; bool ok = true;
             for (int u = 0; u < n; u++) for (int v : s[u]) if (pos[u] > pos[v]) ok = false;
             if (ok) best = std::min(best, sim(p)); } while (std::next_permutation(p.begin(), p.end()));
        assert(peak == best && sim(order) == best);
    }
    // 6 heft
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 8), nd = R(1, 3); Graph s = rand_dag(n, 35); vector<vector<double>> cost(n, vector<double>(nd)); for (auto& c : cost) for (auto& x : c) x = R(1, 9);
        map<std::pair<int,int>, double> comm; for (int u = 0; u < n; u++) for (int v : s[u]) comm[{u, v}] = R(0, 5);
        auto pl = heft(s, cost, comm);
        for (int u = 0; u < n; u++) { assert(pl[u].finish == pl[u].start + cost[u][pl[u].device]);
            for (int v : s[u]) assert(pl[v].start >= pl[u].finish + (pl[u].device != pl[v].device ? comm[{u, v}] : 0)); }
        for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) if (pl[a].device == pl[b].device) assert(pl[a].finish <= pl[b].start || pl[b].finish <= pl[a].start);
    }
    // 7 belady vs exhaustive search
    for (int it = 0; it < 400; it++) {
        int m = R(1, 6); vector<string> vals = {"x", "y", "z"}; vector<Stmt> code;
        for (int i = 0; i < m; i++) { vector<string> srcs; auto pool = vals; std::shuffle(pool.begin(), pool.end(), rng); int c = R(0, 2); for (int j = 0; j < c; j++) srcs.push_back(pool[j]);
            code.push_back({"t" + std::to_string(i), srcs}); vals.push_back("t" + std::to_string(i)); }
        int k = R(3, 4);
        auto [reloads, ev] = belady_spill(code, k);
        std::function<int(int, set<string>)> go = [&](int pos, set<string> regs) -> int {
            if (pos == (int)code.size()) return 0;
            auto future = [&](const string& v, int from) { for (int p = from; p < (int)code.size(); p++) for (auto& s : code[p].srcs) if (s == v) return true; return false; };
            set<string> srcs(code[pos].srcs.begin(), code[pos].srcs.end());
            int need = 0; for (auto& s : srcs) if (!regs.count(s)) need++;
            vector<string> live; for (auto& r : regs) if (future(r, pos)) live.push_back(r);
            int best = INT_MAX;
            for (int mask = 0; mask < (1 << live.size()); mask++) {
                set<string> cur(srcs); for (size_t i = 0; i < live.size(); i++) if (mask >> i & 1) cur.insert(live[i]);
                if ((int)cur.size() > k) continue;
                vector<string> after; for (auto& r : cur) if (future(r, pos + 1)) after.push_back(r);
                for (int keep = 0; keep < (1 << after.size()); keep++) {  // which values stay after
                    if (__builtin_popcount(keep) + 1 > k) continue;
                    set<string> nxt = {code[pos].dst};
                    for (size_t i = 0; i < after.size(); i++) if (keep >> i & 1) nxt.insert(after[i]);
                    int rest = go(pos + 1, nxt); if (rest != INT_MAX) best = std::min(best, need + rest);
                }
            }
            return best;
        };
        assert(reloads == go(0, {}));
    }
    // 8 cha / rta
    { Parents parent = {{"A", ""}, {"B", "A"}, {"C", "A"}, {"D", "B"}}; Hierarchy ch = {{"A", {"B", "C"}}, {"B", {"D"}}};
      Defines def = {{"A", {"f"}}, {"B", {"f"}}, {"C", {}}, {"D", {"f", "g"}}};
      assert((cha_targets("A", "f", ch, parent, def) == set<Method>{{"A", "f"}, {"B", "f"}, {"D", "f"}}));
      map<Method, Body> body = {{{"", "main"}, {{"B"}, {{"A", "f"}}}}};
      auto [reach, inst] = rta({"", "main"}, body, ch, parent, def);
      assert((inst == set<string>{"B"}) && (reach == set<Method>{{"", "main"}, {"B", "f"}})); }
    for (int it = 0; it < 1500; it++) {
        vector<string> cls = {"A", "B", "C", "D", "E"}; Parents parent = {{"A", ""}}; Hierarchy ch; Defines def;
        for (int i = 1; i < 5; i++) { string p = cls[R(0, i - 1)]; parent[cls[i]] = p; ch[p].push_back(cls[i]); }
        vector<Method> ms; for (auto& c : cls) { def[c]; for (string m : {"f", "g"}) if (R(0, 1)) { def[c].insert(m); ms.push_back({c, m}); } }
        ms.push_back({"", "main"}); map<Method, Body> body;
        for (auto& m : ms) { Body b; for (int k = R(0, 2); k--; ) b.allocs.push_back(cls[R(0, 4)]); for (int k = R(0, 2); k--; ) b.calls.push_back({cls[R(0, 4)], R(0, 1) ? "f" : "g"}); body[m] = b; }
        auto [reach, inst] = rta({"", "main"}, body, ch, parent, def);
        for (auto& m : reach) { for (auto& c : body[m].allocs) assert(inst.count(c)); for (auto& [st, nm] : body[m].calls) for (auto& t : cha_targets(st, nm, ch, parent, def, &inst)) assert(reach.count(t)); }
        set<Method> chr = {{"", "main"}}; vector<Method> w = {{"", "main"}};
        while (!w.empty()) { auto m = w.back(); w.pop_back(); for (auto& [st, nm] : body[m].calls) for (auto& t : cha_targets(st, nm, ch, parent, def)) if (chr.insert(t).second) w.push_back(t); }
        for (auto& m : reach) assert(chr.count(m));
    }
    // 9 binding
    for (int it = 0; it < 2000; it++) {
        vector<HlsOp> ops; for (int k = R(1, 10); k--; ) { int s = R(0, 8); ops.push_back({R(0, 1) ? "a" : "m", s, s + R(1, 4)}); }
        auto [unit, count] = left_edge(ops);
        for (size_t i = 0; i < ops.size(); i++) for (size_t j = i + 1; j < ops.size(); j++) if (ops[i].kind == ops[j].kind && unit[i] == unit[j]) assert(ops[i].end <= ops[j].start || ops[j].end <= ops[i].start);
        for (auto& [kind, c] : count) { int mx = 0; for (int t = 0; t < 15; t++) { int x = 0; for (auto& o : ops) x += o.kind == kind && o.start <= t && t < o.end; mx = std::max(mx, x); } assert(c == mx); }
        int n = R(1, 7); set<std::pair<int,int>> comp; for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) if (R(0, 1)) comp.insert({a, b});
        auto groups = clique_partition(n, [&](int a, int b) { return comp.count({std::min(a, b), std::max(a, b)}) > 0; });
        int total = 0; for (auto& g : groups) { total += g.size(); for (int a : g) for (int b : g) if (a < b) assert(comp.count({a, b})); }
        assert(total == n);
    }
    // 10 traces
    for (int it = 0; it < 1500; it++) {
        int n = R(1, 9); Graph s(n); for (int v = 1; v < n; v++) s[R(0, v - 1)].push_back(v);
        for (int e = R(0, 6); e-- && n > 1; ) { int u = R(0, n - 1), v = R(1, n - 1); if (!std::count(s[u].begin(), s[u].end(), v)) s[u].push_back(v); }
        auto idom = dominators(s); DomTree dt(idom);
        set<std::pair<int,int>> back; for (int u = 0; u < n; u++) for (int v : s[u]) if (dt.dominates(v, u)) back.insert({u, v});
        EdgeFreq ef; for (int u = 0; u < n; u++) for (int v : s[u]) ef[{u, v}] = R(1, 20);
        vector<long long> bf(n); for (auto& x : bf) x = R(1, 50);
        auto traces = select_traces(s, bf, ef, back);
        vector<int> all; for (auto& t : traces) all.insert(all.end(), t.begin(), t.end()); std::sort(all.begin(), all.end());
        for (int i = 0; i < n; i++) assert(all[i] == i);
        for (auto& t : traces) for (size_t i = 1; i < t.size(); i++) { int u = t[i - 1], v = t[i]; assert(std::count(s[u].begin(), s[u].end(), v) && !back.count({u, v})); }
    }
    assert((tail_to_duplicate({0, 1, 2, 3}, {{}, {0}, {1, 5}, {2}}) == vector<int>{2, 3}));
    // 11 rc cycles
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 9); Graph refs(n); for (auto& r : refs) for (int k = R(0, 2); k--; ) r.push_back(R(0, n - 1));
        vector<int> root(n); for (auto& x : root) x = R(0, 3) == 0;
        vector<long long> rc(n); for (int o = 0; o < n; o++) rc[o] = root[o]; for (int x = 0; x < n; x++) for (int t : refs[x]) rc[t]++;
        vector<int> cands; for (int k = R(0, std::min(3, n)); k--; ) cands.push_back(R(0, n - 1));
        auto rc2 = rc; auto garbage = collect_cycles(cands, rc2, refs);
        set<int> Rs; vector<int> st = cands; while (!st.empty()) { int o = st.back(); st.pop_back(); if (Rs.insert(o).second) for (int t : refs[o]) st.push_back(t); }
        set<int> alive; for (int o : Rs) { bool ext = root[o]; for (int x = 0; x < n; x++) if (!Rs.count(x) && std::count(refs[x].begin(), refs[x].end(), o)) ext = true; if (ext) alive.insert(o); }
        st.assign(alive.begin(), alive.end()); while (!st.empty()) { int o = st.back(); st.pop_back(); for (int t : refs[o]) if (Rs.count(t) && alive.insert(t).second) st.push_back(t); }
        set<int> exp; for (int o : Rs) if (!alive.count(o)) exp.insert(o);
        assert(garbage == exp);
    }
    std::puts("all ok");
}
