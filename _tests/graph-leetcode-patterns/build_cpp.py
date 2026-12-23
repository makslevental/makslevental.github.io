"""Extract the C++ templates from the post into snippets.inc (block 9 is a fragment; it is wrapped in a function)."""
import re, sys, textwrap
s = open(sys.argv[1]).read()
bl = [textwrap.dedent(m.group(2)) for m in re.finditer(r"^( *)```cpp\n(.*?)^\1```$", s, re.M | re.S)]
assert len(bl) == 28, len(bl)
B = {i + 1: b for i, b in enumerate(bl)}
parts = [B[1], B[2], B[3], B[4], "namespace iterative {\n" + B[5] + "}\n"]
parts += [B[i] for i in (6, 7, 8)]
parts.append("""
int count_paths(int n, const std::vector<std::vector<int>>& roads) {
    const long long MOD = 1e9 + 7;
    std::vector<std::vector<std::pair<int,int>>> g(n);
    for (auto& r : roads) { g[r[0]].push_back({r[1], r[2]}); g[r[1]].push_back({r[0], r[2]}); }
    std::vector<long long> dist(n, LLONG_MAX), ways(n, 0);
    dist[0] = 0; ways[0] = 1;
    std::priority_queue<std::pair<long long,int>, std::vector<std::pair<long long,int>>, std::greater<>> pq;
    pq.push({0, 0});
    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (d > dist[u]) continue;
        for (auto [v, w] : g[u]) {
            long long nd = d + w;
""" + B[9] + """
        }
    }
    return ways[n - 1];
}
""")
parts += [B[i] for i in range(10, 29)]
open(sys.argv[2], "w").write("\n".join(parts))
