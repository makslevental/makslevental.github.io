#include "post2.inc"  // the previous post (dominators, dominance_frontiers)
#include "post3.inc"  // built from the post by extract_blocks.py
#include <cassert>
#include <cstdio>
#include <random>
std::mt19937 rng(11);
int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
using std::vector; using std::set; using std::string; using std::map;
set<int> reach(const Graph& g, int s, int banned = -1) {
    if (s == banned) return {};
    set<int> seen = {s}; vector<int> st = {s};
    while (!st.empty()) { int u = st.back(); st.pop_back(); for (int v : g[u]) if (v != banned && seen.insert(v).second) st.push_back(v); }
    return seen;
}
Graph rand_dag_cfg(int n, int extra) {
    Graph s(n); for (int v = 1; v < n; v++) s[R(0, v - 1)].push_back(v);
    for (int e = 0; e < extra && n > 1; e++) { int u = R(0, n - 2), v = R(u + 1, n - 1); if (!std::count(s[u].begin(), s[u].end(), v)) s[u].push_back(v); }
    return s;
}
Graph rand_cfg(int n, int extra) {
    Graph s(n); for (int v = 1; v < n; v++) s[R(0, v - 1)].push_back(v);
    for (int e = 0; e < extra && n > 1; e++) { int u = R(0, n - 1), v = R(1, n - 1); if (!std::count(s[u].begin(), s[u].end(), v)) s[u].push_back(v); }
    return s;
}
long long apply_op(const string& op, long long a, long long b) { return op == "+" ? a + b : op == "-" ? a - b : a * b; }
Expr rand_expr(int d) {
    if (d == 0 || R(0, 9) < 3) return {string(1, "xyzw"[R(0, 3)])};
    return {string(1, "+-*"[R(0, 2)]), {rand_expr(d - 1), rand_expr(d - 1)}};
}
long long eval(const Expr& e, map<string, long long>& env) { if (e.kids.empty()) return env[e.op]; return apply_op(e.op, eval(e.kids[0], env), eval(e.kids[1], env)); }
int brute_need(const Expr& e) { if (e.kids.empty()) return 1; int l = brute_need(e.kids[0]), r = brute_need(e.kids[1]); return std::min(std::max(l, r + 1), std::max(r, l + 1)); }

int main() {
    // 1
    for (int it = 0; it < 5000; it++) {
        vector<string> locs; for (int i = 0, n = R(1, 6); i < n; i++) locs.push_back(string(1, 'a' + i));
        map<string, string> copies; for (auto& l : locs) if (R(0, 1)) copies[l] = locs[R(0, locs.size() - 1)];
        map<string, string> st, after; for (auto& l : locs) st[l] = "V" + l;
        after = st; for (auto& [d, s] : copies) after[d] = st[s];
        auto moves = sequentialize(copies);
        for (auto& [d, s] : moves) st[d] = st[s];
        for (auto& l : locs) assert(st[l] == after[l]);
        map<string, string> nt; for (auto& [d, s] : copies) if (d != s) nt[d] = s;
        int cycles = 0; set<string> seen;
        for (auto& [d, s0] : nt) { string x = d; vector<string> path;
            while (nt.count(x) && !seen.count(x) && std::find(path.begin(), path.end(), x) == path.end()) { path.push_back(x); x = nt[x]; }
            if (std::find(path.begin(), path.end(), x) != path.end()) cycles++; seen.insert(path.begin(), path.end()); }
        assert(moves.size() == nt.size() + cycles);
    }
    // 2
    for (int it = 0; it < 3000; it++) {
        Expr e = rand_expr(R(0, 6)); int k = need(e); assert(k == brute_need(e));
        vector<int> regs(k); std::iota(regs.begin(), regs.end(), 0);
        vector<Instr> code; gen(e, regs, code);
        map<string, long long> env; for (char c : string("xyzw")) env[string(1, c)] = R(-9, 9);
        map<int, long long> Rg;
        for (auto& in : code) { assert(0 <= in.dst && in.dst < k);
            if (in.op == "load") Rg[in.dst] = env[in.var]; else Rg[in.dst] = apply_op(in.op, Rg.at(in.lhs), Rg.at(in.rhs)); }
        assert(Rg[0] == eval(e, env));
    }
    // 3
    struct T { string op; vector<int> kids; };
    for (int it = 0; it < 1500; it++) {
        vector<T> terms;
        map<std::pair<string, vector<int>>, int> uniq;
        auto mk = [&](string op, vector<int> kids) { auto key = std::make_pair(op, kids); if (uniq.count(key)) return uniq[key]; terms.push_back({op, kids}); return uniq[key] = terms.size() - 1; };
        std::function<int(int)> rt = [&](int d) -> int {
            if (d == 0 || R(0, 99) < 35) return mk(string(1, "abc"[R(0, 2)]), {});
            if (R(0, 1)) { int k = rt(d - 1); return mk("f", {k}); }
            int a = rt(d - 1), b = rt(d - 1); return mk("g", {a, b}); };
        for (int k = R(1, 6); k--; ) rt(3);
        int N = terms.size();
        EGraph eg; vector<int> ids(N);
        for (int i = 0; i < N; i++) { vector<int> kids; for (int k : terms[i].kids) kids.push_back(ids[k]); ids[i] = eg.add(terms[i].op, kids); }
        vector<std::pair<int,int>> eqs; for (int k = R(0, 3); k--; ) eqs.push_back({R(0, N - 1), R(0, N - 1)});
        for (auto [a, b] : eqs) eg.merge(ids[a], ids[b]);
        eg.rebuild();
        vector<int> P(N); std::iota(P.begin(), P.end(), 0);
        std::function<int(int)> f = [&](int x) { while (P[x] != x) x = P[x]; return x; };
        for (auto [a, b] : eqs) P[f(a)] = f(b);
        bool ch = true;
        while (ch) { ch = false; for (int s = 0; s < N; s++) for (int t = s + 1; t < N; t++) {
            if (f(s) == f(t) || terms[s].op != terms[t].op || terms[s].kids.size() != terms[t].kids.size()) continue;
            bool same = true; for (size_t k = 0; k < terms[s].kids.size(); k++) same &= f(terms[s].kids[k]) == f(terms[t].kids[k]);
            if (same) { P[f(s)] = f(t); ch = true; } } }
        for (int s = 0; s < N; s++) for (int t = 0; t < N; t++) assert((eg.find(ids[s]) == eg.find(ids[t])) == (f(s) == f(t)));
        for (int i = 0; i < N; i++) { vector<int> kids; for (int k : terms[i].kids) kids.push_back(ids[k]); assert(eg.find(eg.add(terms[i].op, kids)) == eg.find(ids[i])); }
    }
    // 4
    for (int it = 0; it < 3000; it++) {
        int n = R(0, 6); vector<Constraint> cons;
        if (n) for (int k = R(0, 10); k--; ) cons.push_back({R(0, n - 1), R(0, n - 1), R(-5, 5)});
        auto x = solve_difference_constraints(n, cons);
        const long long INF = 1e18; vector<vector<long long>> d(n, vector<long long>(n, INF));
        for (int i = 0; i < n; i++) d[i][i] = 0;
        for (auto [i, j, c] : cons) d[i][j] = std::min(d[i][j], c);
        for (int k = 0; k < n; k++) for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (d[i][k] < INF && d[k][j] < INF) d[i][j] = std::min(d[i][j], d[i][k] + d[k][j]);
        bool neg = false; for (int i = 0; i < n; i++) neg |= d[i][i] < 0;
        assert(!x.has_value() == neg);
        if (x) for (auto [i, j, c] : cons) assert((*x)[j] - (*x)[i] <= c);
    }
    for (int it = 0; it < 1500; it++) {
        int n = R(1, 5); vector<Dep> deps; for (int k = R(0, 7); k--; ) deps.push_back({R(0, n - 1), R(0, n - 1), R(1, 4), R(0, 2)});
        vector<vector<int>> cycles;
        std::function<void(int, int, vector<int>, vector<int>)> dfs = [&](int s, int u, vector<int> path, vector<int> used) {
            for (int e = 0; e < (int)deps.size(); e++) { if (deps[e].u != u || std::count(used.begin(), used.end(), e)) continue;
                auto u2 = used; u2.push_back(e);
                if (deps[e].v == s) cycles.push_back(u2);
                else if (deps[e].v > s && !std::count(path.begin(), path.end(), deps[e].v)) { auto p2 = path; p2.push_back(deps[e].v); dfs(s, deps[e].v, p2, u2); } } };
        for (int s = 0; s < n; s++) dfs(s, s, {s}, {});
        bool zero = false; int exp = 1;
        for (auto& c : cycles) { int L = 0, D = 0; for (int e : c) { L += deps[e].latency; D += deps[e].distance; } if (D == 0) zero = true; else exp = std::max(exp, (L + D - 1) / D); }
        auto r = rec_mii(n, deps);
        if (zero) assert(!r); else assert(r && *r == exp);
    }
    // 5
    for (int it = 0; it < 2000; it++) {
        int n = R(2, 8); Graph s = rand_cfg(n, R(0, 6)); int ex = n - 1; s[ex].clear();
        for (int u = 0; u < n - 1; u++) if (s[u].empty()) s[u].push_back(ex);
        Edges edges; map<std::pair<int,int>, int> idx;
        for (int u = 0; u < n; u++) for (int v : s[u]) { idx[{u, v}] = edges.size(); edges.push_back({u, v}); }
        idx[{ex, 0}] = edges.size(); edges.push_back({ex, 0});
        vector<long long> cnt(edges.size());
        for (int r = R(1, 10); r--; ) { int b = 0; vector<int> trace;
            while (b != ex && trace.size() < 50) { int nb = s[b][R(0, s[b].size() - 1)]; trace.push_back(idx[{b, nb}]); b = nb; }
            if (b == ex) { for (int e : trace) cnt[e]++; cnt[idx[{ex, 0}]]++; } }
        vector<int> w(edges.size()); for (auto& x : w) x = R(0, 9);
        auto inst = place_counters(n, edges, w);
        assert((int)inst.size() == (int)edges.size() - (n - 1));
        map<int, long long> known; for (int e : inst) known[e] = cnt[e];
        auto rec = recover_counts(n, edges, known);
        for (int e = 0; e < (int)edges.size(); e++) assert(rec[e] == cnt[e]);
    }
    for (int it = 0; it < 2000; it++) {
        int n = R(2, 9); Graph s = rand_dag_cfg(n, R(0, 8));
        for (int u = 0; u < n - 1; u++) if (s[u].empty()) s[u].push_back(n - 1);
        auto [num, inc] = ball_larus(s, 0, n - 1);
        vector<long long> ids;
        std::function<void(int, long long)> paths = [&](int u, long long acc) { if (u == n - 1) { ids.push_back(acc); return; } for (int v : s[u]) paths(v, acc + inc[{u, v}]); };
        paths(0, 0); std::sort(ids.begin(), ids.end());
        assert((long long)ids.size() == num); for (long long i = 0; i < num; i++) assert(ids[i] == i);
    }
    // 6
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 8); map<std::pair<int,int>, int> freq;
        for (int u = 0; u < n; u++) for (int v = 0; v < n; v++) if (u != v && R(0, 9) < 3) freq[{u, v}] = R(1, 20);
        auto lay = chain_layout(n, freq); auto sorted = lay; std::sort(sorted.begin(), sorted.end());
        for (int i = 0; i < n; i++) assert(sorted[i] == i); assert(lay[0] == 0);
    }
    { auto lay = chain_layout(4, {{{0, 1}, 1}, {{0, 2}, 10}, {{2, 3}, 10}, {{1, 3}, 1}}); assert(lay[0] == 0 && lay[1] == 2 && lay[2] == 3); }
    // 7
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 8); Graph s = rand_cfg(n, R(0, 8)); s[n - 1].clear();
        for (int u = 0; u < n - 1; u++) if (!reach(s, u).count(n - 1)) s[u].push_back(n - 1);
        Graph ext = s; ext.push_back({}); for (int u = 0; u < n; u++) if (s[u].empty()) ext[u].push_back(n);
        auto pdom = [&](int y, int z) { return y == z || !reach(ext, z, y).count(n); };
        auto cd = control_dependence(s);
        for (int y = 0; y < n; y++) { set<int> exp;
            for (int x = 0; x < n; x++) for (int z : ext[x]) if (z < n && pdom(y, z) && !(y != x && pdom(y, x))) exp.insert(x);
            assert(cd[y] == exp); }
    }
    assert((backward_slice(3, {{3, {1, 2}}, {2, {0}}, {1, {}}}) == set<int>{0, 1, 2, 3}));
    // 8: IFDS vs inlining; facts: 0 = zero, 1 = a tainted, 2 = b tainted
    for (int it = 0; it < 1500; it++) {
        int P = R(1, 4), nid = 0; Icfg g; map<int, vector<int>> stmt;
        for (int p = 0; p < P; p++) {
            int k = R(2, 6); vector<int> ids(k); std::iota(ids.begin(), ids.end(), nid); nid += k;
            g.procs.push_back({ids[0], ids.back()});
            for (int x : ids) { g.proc_of.push_back(p); g.succ.push_back({}); }
            for (int i = 0; i + 1 < k; i++) { g.succ[ids[i]].push_back(ids[i + 1]); if (R(0, 9) < 3) g.succ[ids[i]].push_back(ids[R(i + 1, k - 1)]); }
            for (int i = 1; i + 1 < k; i++) { int x = ids[i];
                if (p < P - 1 && R(0, 9) < 3) { g.calls[x] = {R(p + 1, P - 1), g.succ[x][0]}; g.succ[x].clear(); }
                else stmt[x] = {R(0, 3), R(1, 2), R(1, 2)}; }
        }
        auto apply = [&](int n, int d) -> set<int> {
            if (!stmt.count(n)) return {d};
            auto& st = stmt[n]; int kind = st[0], x = st[1], y = st[2];
            if (kind == 0) return {d};
            if (kind == 1) { if (d == 0) return {0, x}; return {d}; }
            if (kind == 2) { if (d == x) return {}; return {d}; }
            set<int> out; if (d != x) out.insert(d); if (d == y) out.insert(x); return out; };
        FlowFunctions ff{[&](int n, int, int d) { return apply(n, d); }, [](int, int d) { return set<int>{d}; },
                         [](int, int d) { return set<int>{d}; }, [](int, int) { return set<int>{}; }};
        auto facts = ifds(g, 0, ff);
        vector<vector<std::pair<int,int>>> big; vector<int> origin;
        std::function<std::pair<int,int>(int)> clone = [&](int p) -> std::pair<int,int> {
            map<int,int> m;
            for (int x = 0; x < nid; x++) if (g.proc_of[x] == p) { m[x] = big.size(); big.push_back({}); origin.push_back(x); }
            for (auto [x, y] : m) {
                if (g.calls.count(x)) { auto [callee, rs] = g.calls.at(x); auto [cs, ce] = clone(callee); big[m[x]].push_back({1, cs}); big[ce].push_back({2, m[rs]}); }
                else for (int z : g.succ[x]) big[m[x]].push_back({0, m[z]});
            }
            return {m[g.procs[p].first], m[g.procs[p].second]}; };
        int root = clone(0).first;
        set<std::pair<int,int>> seen = {{root, 0}}; vector<std::pair<int,int>> st = {{root, 0}};
        while (!st.empty()) { auto [u, d] = st.back(); st.pop_back();
            for (auto [kind, v] : big[u]) { set<int> outs = kind == 0 ? apply(origin[u], d) : set<int>{d};
                for (int d2 : outs) if (seen.insert({v, d2}).second) st.push_back({v, d2}); } }
        vector<set<int>> exp(nid); for (auto [u, d] : seen) exp[origin[u]].insert(d);
        for (int x = 0; x < nid; x++) assert(facts[x] == exp[x]);
    }
    // 9
    { auto e = escape_analysis({{PtrStmt::New, "p", "A", ""}, {PtrStmt::New, "q", "B", ""}, {PtrStmt::Store, "p", "q", "f"}, {PtrStmt::Copy, "g", "p", ""}, {PtrStmt::New, "r", "C", ""}}, {"g"});
      assert((e == set<string>{"A", "B"}));
      e = escape_analysis({{PtrStmt::New, "p", "A", ""}, {PtrStmt::New, "q", "B", ""}, {PtrStmt::Store, "q", "p", "f"}, {PtrStmt::Load, "r", "q", "f"}, {PtrStmt::Copy, "ret", "r", ""}}, {"ret"});
      assert((e == set<string>{"A"})); }
    for (int it = 0; it < 2000; it++) {
        vector<string> V = {"p", "q", "r", "s"}, S = {"A", "B", "C"};
        vector<PtrStmt> stmts;
        for (int k = R(1, 8); k--; ) { int kind = R(0, 3); string a = V[R(0, 3)], b = V[R(0, 3)];
            if (kind == 0) stmts.push_back({PtrStmt::New, a, S[R(0, 2)], ""});
            if (kind == 1) stmts.push_back({PtrStmt::Copy, a, b, ""});
            if (kind == 2) stmts.push_back({PtrStmt::Store, a, b, "f"});
            if (kind == 3) stmts.push_back({PtrStmt::Load, a, b, "f"}); }
        vector<string> roots; for (auto& v : V) if (R(0, 3) == 0) roots.push_back(v);
        auto esc = escape_analysis(stmts, roots);
        for (int rep = 0; rep < 3; rep++) {
            using Obj = std::pair<string, int>; map<string, Obj> env; map<Obj, Obj> hp; int c = 0;
            for (int k = 0; k < 12; k++) { auto& s = stmts[R(0, stmts.size() - 1)];
                if (s.kind == PtrStmt::New) env[s.a] = {s.b, ++c};
                else if (s.kind == PtrStmt::Copy && env.count(s.b)) env[s.a] = env[s.b];
                else if (s.kind == PtrStmt::Store && env.count(s.a) && env.count(s.b)) hp[env[s.a]] = env[s.b];
                else if (s.kind == PtrStmt::Load && env.count(s.b) && hp.count(env[s.b])) env[s.a] = hp[env[s.b]]; }
            set<Obj> ro; vector<Obj> w; for (auto& r : roots) if (env.count(r) && ro.insert(env[r]).second) w.push_back(env[r]);
            while (!w.empty()) { Obj o = w.back(); w.pop_back(); if (hp.count(o) && ro.insert(hp[o]).second) w.push_back(hp[o]); }
            for (auto& o : ro) assert(esc.count(o.first));
        }
    }
    // 10
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 9); Graph s = rand_cfg(n, R(0, 10)); Graph preds(n);
        for (int u = 0; u < n; u++) for (int v : s[u]) preds[v].push_back(u);
        auto idom = dominators(s);
        auto dom = [&](int a, int b) { while (b != a && b != 0) b = idom[b]; return b == a; };
        int nv = R(1, 4); vector<int> defb(nv); vector<set<int>> uses(nv);
        for (int v = 0; v < nv; v++) { defb[v] = R(0, n - 1); for (int b = 0; b < n; b++) if (dom(defb[v], b) && R(0, 9) < 4) uses[v].insert(b); }
        auto li = ssa_liveness(preds, defb, uses);
        vector<set<int>> USE(n), DEF(n), IN(n);
        for (int v = 0; v < nv; v++) { DEF[defb[v]].insert(v); for (int b : uses[v]) if (b != defb[v]) USE[b].insert(v); }
        bool ch = true;
        while (ch) { ch = false; for (int b = 0; b < n; b++) { set<int> out; for (int x : s[b]) out.insert(IN[x].begin(), IN[x].end());
            set<int> i = USE[b]; for (int v : out) if (!DEF[b].count(v)) i.insert(v); if (i != IN[b]) { IN[b] = i; ch = true; } } }
        assert(li == IN);
    }
    std::puts("all ok");
}
