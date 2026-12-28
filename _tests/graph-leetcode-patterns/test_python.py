import random, sys
from collections import defaultdict
sys.setrecursionlimit(10**6)
from templates import *  # built from the post by build_python.py

def oranges(grid):
    rotten = [(r, c) for r in range(len(grid)) for c in range(len(grid[0])) if grid[r][c] == 2]
    fresh = sum(row.count(1) for row in grid)
    dist = bfs(rotten, lambda u: ((r, c) for r, c in grid_neighbors(grid, *u) if grid[r][c] == 1))
    return -1 if len(dist) - len(rotten) < fresh else max(dist.values(), default=0)
assert oranges([[2,1,1],[1,1,0],[0,1,1]]) == 4 and oranges([[2,1,1],[0,1,1],[1,0,1]]) == -1 and oranges([[0,2]]) == 0
assert bfs(iter([0]), lambda u: [u + 1] if u < 3 else []) == {0: 0, 1: 1, 2: 2, 3: 3}
g = [["1","1","0","0","0"],["1","1","0","0","0"],["0","0","1","0","0"],["0","0","0","1","1"]]
land = [(r, c) for r in range(4) for c in range(5) if g[r][c] == "1"]
assert count_components(land, lambda u: ((r, c) for r, c in grid_neighbors(g, *u) if g[r][c] == "1")) == 3
for _ in range(5000):
    n = random.randint(1, 7); gg = defaultdict(list)
    for _ in range(random.randint(0, 12)): gg[random.randrange(n)].append(random.randrange(n))
    assert has_cycle(n, gg) == has_cycle_iterative(n, gg)
o = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]); assert o[0] == 0 and o[-1] == 3 and topo_sort(2, [(0,1),(1,0)]) is None
d = DSU(4); assert d.union(1, 2) and not d.union(2, 1)
gw = defaultdict(list)
for u, v, w in [[2,1,1],[2,3,1],[3,4,1]]: gw[u].append((v, w))
assert max(dijkstra(gw, 2).values()) == 2
def lock(dead, target):
    dead = set(dead)
    def nb(s):
        for i in range(4):
            for step in (1, -1):
                v = s[:i] + str((int(s[i]) + step) % 10) + s[i+1:]
                if v not in dead: yield v
    return shortest("0000", target, nb)
assert lock(["0201","0101","0102","1212","2002"], "0202") == 6
assert not is_bipartite(4, [[1,2,3],[0,2],[0,1,3],[0,2]]) and is_bipartite(4, [[1,3],[0,2],[1,3],[0,2]])
P = [[0,0],[2,2],[3,10],[5,2],[7,0]]; man = lambda i, j: abs(P[i][0]-P[j][0]) + abs(P[i][1]-P[j][1])
assert prim_dense(5, man) == 20 and kruskal(5, [(man(i,j), i, j) for i in range(5) for j in range(i+1,5)]) == 20
def und(n, es):
    g = defaultdict(list)
    for w, u, v in es: g[u].append((v, w)); g[v].append((u, w))
    return g
assert prim(5, und(5, [(man(i,j), i, j) for i in range(5) for j in range(i+1,5)])) == 20
assert prim(3, und(3, [(1, 0, 1)])) == -1 and prim(1, und(1, [])) == 0
for _ in range(2000):  # heap Prim agrees with Kruskal, ties and multi-edges included
    n = random.randint(1, 8); es = [(random.randint(0, 3), random.randrange(n), random.randrange(n)) for _ in range(random.randint(0, 20))]
    assert prim(n, und(n, es)) == kruskal(n, es), (n, es)
assert bellman_ford(4, [[0,1,100],[1,2,100],[2,0,100],[1,3,600],[2,3,200]], 0, 2)[3] == 700
for _ in range(3000):
    n = random.randint(1, 8); gg = defaultdict(list)
    for _ in range(random.randint(0, 20)): gg[random.randrange(n)].append((random.randrange(n), random.randint(0, 1)))
    assert zero_one_bfs(0, lambda u: gg[u]) == dijkstra(gg, 0)
assert min_cost([[1,1,1,1],[2,2,2,2],[1,1,1,1],[2,2,2,2]]) == 3 and min_cost([[1,2],[4,3]]) == 1
assert heaviest_path(3, [(0, 2), (1, 2)], [3, 2, 5]) == 8 and heaviest_path(2, [(0,1),(1,0)], [1,1]) is None
assert longest_increasing_path([[9,9,4],[6,6,8],[2,1,1]]) == 4
assert max(cycle_lengths([3,3,4,2,3])) == 3 and find_duplicate([3,1,3,4,2]) == 3
assert sorted(tree_centers(6, [[3,0],[3,1],[3,2],[3,4],[5,4]])) == [3, 4]
assert sum_of_distances(6, [[0,1],[0,2],[2,3],[2,4],[2,5]]) == [8,12,6,10,10,10]
assert tree_diameter(build_graph([[0,1],[1,2],[1,3],[3,4]])) == 3
assert sorted(map(sorted, bridges(4, build_graph([[0,1],[1,2],[2,0],[1,3]])))) == [[1,3]]
assert floyd_warshall(3, [(0,1,4),(1,2,1),(0,2,9)])[0][2] == 5
gt = defaultdict(list)
for a, b in sorted([["JFK","KUL"],["JFK","NRT"],["NRT","JFK"]], reverse=True): gt[a].append(b)
assert euler_path(gt, "JFK") == ["JFK","NRT","JFK","KUL"]
a, b = TreeNode(1), TreeNode(2); root = TreeNode(0, a, TreeNode(3, None, b))
assert lowest_common_ancestor(root, a, b) is root and lowest_common_ancestor(root, b, b) is b
L = LCA(5, [[0,1],[0,2],[2,3],[2,4]]); assert L.query(3, 4) == 2 and L.query(1, 4) == 0 and L.kth_ancestor(4, 2) == 0
print("all ok")
