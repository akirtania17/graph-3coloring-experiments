import itertools
import networkx as nx
from collections import deque
import sys

# --- Bipartiteness check (unchanged) ---
def is_bipartite_with_colors(sub):
    color = {}
    for u in sub.nodes():
        if u not in color:
            q = deque([u])
            color[u] = 0
            while q:
                x = q.popleft()
                for y in sub.neighbors(x):
                    if y not in color:
                        color[y] = 1 - color[x]
                        q.append(y)
                    elif color[y] == color[x]:
                        return False, {}
    return True, color

# --- Modified heuristic: bail on first Red–Red conflict ---
def try_coloring(G, red_seed):
    color = {v: None for v in G}
    color[red_seed] = 'Red'
    q = deque([red_seed])
    while q:
        u = q.popleft()
        for v in G.neighbors(u):
            if color[v] is None:
                # alternate Red <-> X
                color[v] = 'X' if color[u] == 'Red' else 'Red'
                q.append(v)
            elif color[u] == 'Red' and color[v] == 'Red':
                # conflict on this seed: bail out immediately
                return False

    # Build X-subgraph and test bipartiteness
    X = [v for v, c in color.items() if c == 'X']
    sub = G.subgraph(X)
    bip, _ = is_bipartite_with_colors(sub)
    return bip

def three_colorable(G):
    # Greedy highest-degree first
    seeds = sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True)
    for s in seeds:
        if try_coloring(G, s):
            return True
    return False

# --- Exact backtracking 3-colorability check (unchanged) ---
def is_3_colorable_backtrack(G):
    nodes = list(G)
    n = len(nodes)
    assign = [None]*n
    def bt(i):
        if i==n:
            return True
        for c in range(3):
            ok = True
            for j in range(i):
                if assign[j]==c and nodes[i] in G[nodes[j]]:
                    ok = False
                    break
            if not ok:
                continue
            assign[i] = c
            if bt(i+1):
                return True
            assign[i] = None
        return False
    return bt(0)

# --- Exhaustive test for n=5 ---
def exhaustive_test_n4():
    n = 5
    pairs = list(itertools.combinations(range(n), 2))
    total = 0

    for r in range(len(pairs)+1):
        for edge_set in itertools.combinations(pairs, r):
            G = nx.Graph()
            G.add_nodes_from(range(n))
            G.add_edges_from(edge_set)

            # skip 2-colorable
            if nx.is_bipartite(G):
                continue
            # skip non-3-colorable
            if not is_3_colorable_backtrack(G):
                continue

            total += 1
            if total % 10_000 == 0:
                print(f"{total} three-colorable graphs passed.")

            if not three_colorable(G):
                print(f"\n❌ FAILURE on n={n}, graph #{total}:")
                print("edges = [")
                for u, v in edge_set:
                    print(f"    ({u}, {v}),")
                print("]")
                sys.exit(0)

    print(f"\n✅ All {total} three-colorable graphs on n={n} passed.")

if __name__=="__main__":
    exhaustive_test_n4()
