#include "post2.inc"  // the second post (DomTree, dominators, min_cut, SSA construction)
#include "post4.inc"  // built from the post by extract_blocks.py
#include <cassert>
#include <cstdio>
#include <random>
std::mt19937 rng(5);
int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(rng); }
double U() { return std::uniform_real_distribution<double>(0, 1)(rng); }
using std::vector; using std::set; using std::string; using std::map;
Graph rand_cfg(int n, int extra) {
    Graph s(n); for (int v = 1; v < n; v++) s[R(0, v - 1)].push_back(v);
    for (int e = 0; e < extra && n > 1; e++) { int u = R(0, n - 1), v = R(1, n - 1); if (!std::count(s[u].begin(), s[u].end(), v)) s[u].push_back(v); }
    return s;
}
set<int> reach(const Graph& g, int s, int banned = -1) {
    if (s == banned) return {};
    set<int> seen = {s}; vector<int> st = {s};
    while (!st.empty()) { int u = st.back(); st.pop_back(); for (int v : g[u]) if (v != banned && seen.insert(v).second) st.push_back(v); }
    return seen;
}
vector<int> dom_depths(const vector<int>& idom, int entry = 0) {
    vector<int> d(idom.size(), -1);
    std::function<int(int)> f = [&](int b) { if (d[b] == -1) d[b] = b == entry ? 0 : f(idom[b]) + 1; return d[b]; };
    for (int b = 0; b < (int)idom.size(); b++) if (idom[b] != -1) f(b);
    return d;
}
vector<int> loop_depths(const Graph& s, const vector<int>& idom) {
    vector<int> ld(s.size()); for (auto& [h, body] : natural_loops(s, idom)) for (int b : body) ld[b]++; return ld;
}
int main() {
    // 1 GCM
    for (int it = 0; it < 1500; it++) {
        int n = R(1, 8); Graph s = rand_cfg(n, R(0, 10)); auto idom = dominators(s); DomTree dt(idom);
        auto dd = dom_depths(idom); auto ld = loop_depths(s, idom);
        Graph preds(n); for (int u = 0; u < n; u++) for (int v : s[u]) preds[v].push_back(u);
        int m = R(1, 12); Graph inputs(m); vector<int> pinned(m, -1), orig(m); map<int, vector<int>> phi_preds;
        for (int i = 0; i < m; i++) {
            int b = R(0, n - 1); orig[i] = b;
            if (R(0, 99) < 15 && preds[b].size() >= 2) {
                vector<int> ins, pp; bool ok = true;
                for (int p : preds[b]) { vector<int> c; for (int x = 0; x < i; x++) if (dt.dominates(orig[x], p) && !phi_preds.count(x)) c.push_back(x);
                    if (c.empty()) { ok = false; break; } ins.push_back(c[R(0, c.size() - 1)]); pp.push_back(p); }
                if (ok) { inputs[i] = ins; pinned[i] = b; phi_preds[i] = pp; continue; }
            }
            vector<int> c; for (int x = 0; x < i; x++) if (dt.dominates(orig[x], b) && !phi_preds.count(x)) c.push_back(x);
            std::shuffle(c.begin(), c.end(), rng); c.resize(std::min<int>(c.size(), R(0, 2))); inputs[i] = c;
            if (R(0, 9) < 2) pinned[i] = b;
        }
        vector<bool> live(m); vector<int> w; for (int i = 0; i < m; i++) if (pinned[i] != -1) { live[i] = true; w.push_back(i); }
        while (!w.empty()) { int i = w.back(); w.pop_back(); for (int x : inputs[i]) if (!live[x]) { live[x] = true; w.push_back(x); } }
        Graph in2(m); vector<int> pin2(m, -1);
        for (int i = 0; i < m; i++) { if (live[i]) { in2[i] = inputs[i]; pin2[i] = pinned[i]; } else { pin2[i] = orig[i]; } }
        auto blk = global_code_motion(idom, dd, ld, in2, pin2, phi_preds);
        for (int i = 0; i < m; i++) {
            if (!live[i]) continue;
            if (pinned[i] != -1) { assert(blk[i] == pinned[i]); continue; }
            for (int x : inputs[i]) assert(dt.dominates(blk[x], blk[i]));
            for (int u = 0; u < m; u++) if (live[u]) for (size_t k = 0; k < inputs[u].size(); k++) if (inputs[u][k] == i) {
                int ub = phi_preds.count(u) ? phi_preds[u][k] : blk[u]; assert(dt.dominates(blk[i], ub)); }
            assert(ld[blk[i]] <= ld[orig[i]]);
        }
    }
    { Graph s = {{1}, {2}, {1, 3}, {}}; auto idom = dominators(s);
      auto blk = global_code_motion(idom, dom_depths(idom), loop_depths(s, idom), {{}, {0}, {1}}, {0, -1, 2}, {});
      assert(blk[1] == 0); }
    // 2 LCM
    auto split = [](Graph s) { int n = s.size(); Graph preds(n); for (int u = 0; u < n; u++) for (int v : s[u]) preds[v].push_back(u);
        for (int u = 0; u < n; u++) for (auto& v : s[u]) if (preds[v].size() > 1) { int w = s.size(); s.push_back({v}); v = w; } return s; };
    for (int it = 0; it < 3000; it++) {
        int n = R(1, 8); Graph s = split(rand_cfg(n, R(0, 10))); int N = s.size();
        vector<bool> use(N), kill(N); for (int b = 0; b < n; b++) { use[b] = R(0, 9) < 3; kill[b] = R(0, 9) < 2; }
        auto [ins, rep] = lazy_code_motion(s, use, kill);
        set<int> I(ins.begin(), ins.end()), P(rep.begin(), rep.end());
        Graph preds(N); for (int u = 0; u < N; u++) for (int v : s[u]) preds[v].push_back(u);
        vector<bool> vout(N, true); bool ch = true;
        auto vin = [&](int b) { if (b == 0 || preds[b].empty()) return false; for (int p : preds[b]) if (!vout[p]) return false; return true; };
        while (ch) { ch = false; for (int b = 0; b < N; b++) { bool v = (I.count(b) || vin(b)) && !kill[b]; if (v != vout[b]) { vout[b] = v; ch = true; } } }
        for (int b : P) assert(I.count(b) || vin(b));
        for (int r = 0; r < 10; r++) { int b = 0, before = 0, after = 0; bool done = false;
            for (int k = 0; k < 200; k++) { before += use[b]; after += I.count(b) + (use[b] && !P.count(b)); if (s[b].empty()) { done = true; break; } b = s[b][R(0, s[b].size() - 1)]; }
            assert(!done || after <= before); }
    }
    { auto [ins, rep] = lazy_code_motion({{1, 2}, {4}, {5}, {}, {3}, {3}}, {false, true, false, true, false, false}, vector<bool>(6, false));
      assert((ins == vector<int>{1, 5}) && (rep == vector<int>{1, 3})); }
    // 3 MemorySSA
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 7); Graph s = rand_cfg(n, R(0, 9)); auto idom = dominators(s);
        vector<vector<MemOp>> code(n); for (auto& c : code) for (int k = R(0, 3); k--; ) c.push_back({R(0, 1) == 1, R(0, 2)});
        auto may = [](int a, int b) { return a == b || a == 2 || b == 2; };
        auto [info, loads] = memory_ssa(code, s, idom);
        for (auto& [bk, sl] : loads) { auto [b, k] = bk; auto [state, loc] = sl;
            string res = find_clobber(state, loc, info, may);
            set<std::pair<int,int>> reaching; bool entry = false; set<int> seen;
            std::function<void(int, int)> back = [&](int blk, int idx) {
                for (int j = idx - 1; j >= 0; j--) if (code[blk][j].is_store && may(code[blk][j].loc, loc)) { reaching.insert({blk, j}); return; }
                if (blk == 0) entry = true;
                for (int p = 0; p < n; p++) if (idom[p] != -1 && std::count(s[p].begin(), s[p].end(), blk) && seen.insert(p).second) back(p, code[p].size()); };
            back(b, k);
            if (res.empty()) continue;
            const MemState& ms = info.at(res);
            if (ms.kind == MemState::Entry) assert(entry && reaching.empty());
            if (ms.kind == MemState::Store) { assert(!entry && reaching.size() == 1); auto [rb, rk] = *reaching.begin(); assert(code[rb][rk].is_store && code[rb][rk].loc == ms.loc); }
        }
    }
    // 4 shrink wrap
    for (int it = 0; it < 2000; it++) {
        int n = R(2, 9); Graph s = rand_cfg(n, R(0, 10)); s[n - 1].clear();
        for (int u = 0; u < n - 1; u++) if (!reach(s, u).count(n - 1)) s[u].push_back(n - 1);
        Graph rev(n); for (int u = 0; u < n; u++) for (int v : s[u]) rev[v].push_back(u);
        auto idom = dominators(s), ipdom = dominators(rev, n - 1); auto ld = loop_depths(s, idom);
        vector<int> need; for (int k = R(1, std::min(3, n)); k--; ) need.push_back(R(0, n - 1));
        auto [sv, rs] = shrink_wrap(idom, ipdom, ld, need, 0, n - 1);
        DomTree dom(idom, 0), pdom(ipdom, n - 1);
        for (int b : need) assert(dom.dominates(sv, b) && pdom.dominates(rs, b));
        assert(dom.dominates(sv, rs) && pdom.dominates(rs, sv) && ld[sv] == 0 && ld[rs] == 0);
    }
    { Graph s = {{1, 2}, {3}, {3}, {}}, rev = {{}, {0}, {0}, {1, 2}};
      auto [sv, rs] = shrink_wrap(dominators(s), dominators(rev, 3), vector<int>(4, 0), {1}, 0, 3); assert(sv == 1 && rs == 1); }
    // 5 outliner
    for (int it = 0; it < 1500; it++) {
        vector<int> seq(R(1, 12)); for (auto& x : seq) x = R(0, 1);
        auto reps = repeats(seq);
        auto occ = [&](int i, int L) { vector<int> o; for (int j = 0; j + L <= (int)seq.size(); j++) if (std::equal(seq.begin() + i, seq.begin() + i + L, seq.begin() + j)) o.push_back(j); return o; };
        for (auto& [L, st] : reps) { assert(L >= 1 && st.size() >= 2 && occ(st[0], L) == st); }
        for (int L = 1; L < (int)seq.size(); L++) for (int i = 0; i + L <= (int)seq.size(); i++) { auto o = occ(i, L); if (o.size() < 2) continue;
            bool found = false; for (auto& [L2, st] : reps) if (L2 >= L && st == o && std::equal(seq.begin() + st[0], seq.begin() + st[0] + L, seq.begin() + i)) found = true;
            assert(found); }
        for (auto& c : outline_candidates(seq)) { for (size_t k = 1; k < c.starts.size(); k++) assert(c.starts[k] - c.starts[k - 1] >= c.length);
            int k = c.starts.size(); assert(c.benefit == k * c.length - (k + c.length + 1) && c.benefit > 0); }
    }
    { string t = "xabcdyabcdzabcd"; vector<int> seq(t.begin(), t.end()); auto c = outline_candidates(seq);
      assert(c[0].length == 4 && (c[0].starts == vector<int>{1, 6, 11})); }
    // 6 spill placement
    for (int it = 0; it < 1000; it++) {
        int n = R(1, 6); vector<std::pair<int,int>> edges; for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) if (R(0, 9) < 4) edges.push_back({a, b});
        vector<long long> rc(n), sc(n), sw(edges.size()); for (auto& x : rc) x = R(0, 9); for (auto& x : sc) x = R(0, 9); for (auto& x : sw) x = R(0, 9);
        auto [cost, inreg] = spill_placement(n, edges, rc, sc, sw);
        auto total = [&](auto inR) { long long t = 0; for (int b = 0; b < n; b++) t += inR(b) ? rc[b] : sc[b];
            for (size_t e = 0; e < edges.size(); e++) if (inR(edges[e].first) != inR(edges[e].second)) t += sw[e]; return t; };
        long long best = LLONG_MAX; for (int S = 0; S < (1 << n); S++) best = std::min(best, total([&](int b) { return (S >> b & 1) == 1; }));
        assert(cost == best && total([&](int b) { return (bool)inreg[b]; }) == best);
    }
    // 7 BFI
    for (int it = 0; it < 1500; it++) {
        int n = R(1, 8); Graph s = rand_cfg(n, R(0, 10)); s[n - 1].clear();
        for (int u = 0; u < n - 1; u++) if (!reach(s, u).count(n - 1)) s[u].push_back(n - 1);
        map<std::pair<int,int>, double> prob;
        for (int u = 0; u < n; u++) { vector<double> w; double t = 0; for (size_t k = 0; k < s[u].size(); k++) { w.push_back(U() + .05); t += w.back(); } for (size_t k = 0; k < s[u].size(); k++) prob[{u, s[u][k]}] = w[k] / t; }
        auto f = block_frequencies(s, prob);
        vector<double> g(n, 0);
        for (int k = 0; k < 20000; k++) { vector<double> g2(n, 0); g2[0] = 1; for (int u = 0; u < n; u++) for (int v : s[u]) g2[v] += g[u] * prob[{u, v}];
            double d = 0; for (int i = 0; i < n; i++) d = std::max(d, std::abs(g2[i] - g[i])); g = g2; if (d < 1e-13) break; }
        for (int i = 0; i < n; i++) assert(std::abs(f[i] - g[i]) < 1e-6 * std::max(1.0, std::abs(g[i])));
    }
    { auto f = block_frequencies({{1}, {1, 2}, {}}, {{{0, 1}, 1}, {{1, 1}, .75}, {{1, 2}, .25}}); assert(std::abs(f[1] - 4) < 1e-9 && std::abs(f[2] - 1) < 1e-9); }
    // 8 Liu
    for (int it = 0; it < 1500; it++) {
        int n = R(1, 8); Graph ch(n); for (int v = 1; v < n; v++) ch[R(0, v - 1)].push_back(v);
        vector<long long> out(n); for (auto& x : out) x = R(1, 9);
        std::function<long long(int)> brute = [&](int v) { vector<long long> sub; for (int c : ch[v]) sub.push_back(brute(c));
            vector<int> perm(ch[v].size()); std::iota(perm.begin(), perm.end(), 0); long long best = LLONG_MAX;
            do { long long held = 0, peak = 0; for (int i : perm) { peak = std::max(peak, held + sub[i]); held += out[ch[v][i]]; } best = std::min(best, std::max(peak, held + out[v])); } while (std::next_permutation(perm.begin(), perm.end()));
            return best; };
        auto [peak, order] = min_peak(ch, out);
        assert(peak == brute(0) && (int)order.size() == n && order.back() == 0);
        vector<int> pos(n); for (int i = 0; i < n; i++) pos[order[i]] = i;
        for (int v = 0; v < n; v++) for (int c : ch[v]) assert(pos[c] < pos[v]);
    }
    // 9 sharding
    { auto s = propagate_shardings({{Op::Elementwise, {"x", "y"}, "z"}, {Op::Transpose, {"z"}, "zt", {1, 0}}, {Op::Matmul, {"zt", "w"}, "o"}, {Op::Reduce, {"o"}, "r", {}, 0}}, {{"x", 0}});
      assert((s == map<string, int>{{"x", 0}, {"y", 0}, {"z", 0}, {"zt", 1}}));
      s = propagate_shardings({{Op::Matmul, {"a", "b"}, "c"}, {Op::Reduce, {"c"}, "d", {}, 1}}, {{"a", 0}}); assert(s["c"] == 0 && s["d"] == 0);
      s = propagate_shardings({{Op::Reduce, {"x"}, "y", {}, 1}}, {{"x", 2}}); assert(s["y"] == 1);
      s = propagate_shardings({{Op::Reduce, {"x"}, "y", {}, 1}}, {{"x", 1}}); assert(s["y"] == REPLICATED); }
    // 10 pipeline
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 8), k = R(1, 4); vector<long long> costs(n), comm(n); for (auto& x : costs) x = R(1, 9); for (auto& x : comm) x = R(0, 3);
        auto [val, stages] = partition_stages(costs, k, comm);
        long long best = LLONG_MAX;
        for (int mask = 0; mask < (1 << (n - 1)); mask++) { if (__builtin_popcount(mask) + 1 > k) continue;
            long long worst = 0; int start = 0;
            for (int i = 1; i <= n; i++) if (i == n || (mask >> (i - 1) & 1)) { long long c = 0; for (int j = start; j < i; j++) c += costs[j]; if (i < n) c += comm[i - 1]; worst = std::max(worst, c); start = i; }
            best = std::min(best, worst); }
        assert(val == best && stages.front().first == 0 && stages.back().second == n && (int)stages.size() <= k);
        for (size_t i = 1; i < stages.size(); i++) assert(stages[i - 1].second == stages[i].first);
    }
    // 11 GC
    for (int it = 0; it < 2000; it++) {
        int n = R(1, 10); Graph heap(n), refs(n);
        for (int o = 0; o < n; o++) for (int k = R(0, 3); k--; ) { int f = R(-1, n - 1); heap[o].push_back(f); if (f != -1) refs[o].push_back(f); }
        vector<int> roots; for (int k = R(0, std::min(3, n)); k--; ) roots.push_back(R(0, n - 1));
        set<int> live; for (int r : roots) { auto x = reach(refs, r); live.insert(x.begin(), x.end()); }
        assert(mark(roots, refs) == live);
        auto [nr, to] = cheney(roots, heap); assert(to.size() == live.size());
        map<int, int> m; vector<std::pair<int,int>> st;
        for (size_t i = 0; i < roots.size(); i++) { if (m.count(roots[i])) assert(m[roots[i]] == nr[i]); else { m[roots[i]] = nr[i]; st.push_back({roots[i], nr[i]}); } }
        while (!st.empty()) { auto [o, o2] = st.back(); st.pop_back(); assert(heap[o].size() == to[o2].size());
            for (size_t k = 0; k < heap[o].size(); k++) { int f = heap[o][k], f2 = to[o2][k]; assert((f == -1) == (f2 == -1));
                if (f != -1) { if (m.count(f)) assert(m[f] == f2); else { m[f] = f2; st.push_back({f, f2}); } } } }
        set<int> img; for (auto& [a, b] : m) img.insert(b); assert(img.size() == m.size());
    }
    std::puts("all ok");
}
