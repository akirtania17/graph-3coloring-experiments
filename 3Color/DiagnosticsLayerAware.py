import random
import itertools
import networkx as nx
from collections import deque
import pycosat

# SAT check via pycosat (unchanged)
def is_3_colorable_sat_pycosat(G):
    var_map = {}
    counter = 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter
            counter += 1

    clauses = []
    # 1) Each vertex ≥1 color
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    # 2) No vertex >1 color
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    # 3) Adjacent vertices differ
    for u, v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])

    sol = pycosat.solve(clauses)
    return sol != 'UNSAT'

# Bipartite check
def is_bipartite_with_colors(subgraph):
    color = {}
    for node in subgraph.nodes():
        if node not in color:
            queue = deque([node])
            color[node] = 0
            while queue:
                u = queue.popleft()
                for w in subgraph.neighbors(u):
                    if w not in color:
                        color[w] = 1 - color[u]
                        queue.append(w)
                    elif color[w] == color[u]:
                        return False, {}
    return True, color

# Degree-aware BFS with diagnostics
def try_coloring_diagnose_degree(graph, red_seed):
    color = {v: None for v in graph.nodes()}
    color[red_seed] = 'Red'
    queue = deque([red_seed])
    flips = 0
    max_queue = 1

    while queue:
        max_queue = max(max_queue, len(queue))
        u = queue.popleft()
        # sort neighbors by cached degree
        nbrs = list(graph.neighbors(u))
        if color[u] == 'Red':
            # assign X next: low-degree first
            nbrs.sort(key=lambda w: graph.nodes[w]['deg'], reverse=True)
        else:
            # assign Red next: high-degree first
            nbrs.sort(key=lambda w: graph.nodes[w]['deg'])

        for w in nbrs:
            if color[w] is None:
                color[w] = 'X' if color[u]=='Red' else 'Red'
                queue.append(w)
            elif color[u]=='Red' and color[w]=='Red':
                flips += 1
                color[w] = 'X'
                queue.append(w)

    x_nodes = [v for v,c in color.items() if c=='X']
    sub = graph.subgraph(x_nodes)
    bip, _ = is_bipartite_with_colors(sub)
    return bip, flips, max_queue

# Diagnostic runner
def three_colorable_diagnose_degree(graph):
    print("Seed diagnostics (degree-aware heuristic):")
    for seed in graph.nodes():
        ok, flips, max_q = try_coloring_diagnose_degree(graph, seed)
        print(f"Seed {seed:3d}: success={ok}, flips={flips}, max_queue={max_q}")
        if ok:
            return True, seed
    return False, None

# --- Example generation & diagnostics ---
if __name__ == "__main__":
    n = 35
    extra_p = 0.15

    # 1) Plant a random 3-coloring
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    if colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]] + 1) % 3
    for i in range(1, n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
        w = random.choice(cands)
        edges.add((min(v,w), max(v,w)))

    # 2) Sprinkle extra edges
    for u in range(n):
        for v in range(u+1, n):
            if colors[u] != colors[v] and random.random() < extra_p:
                edges.add((u, v))

    # 3) Force a triangle if all three colors present
    C = {c: [v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    if all(len(C[c]) > 0 for c in (0,1,2)):
        v0 = random.choice(C[0])
        v1 = random.choice(C[1])
        v2 = random.choice(C[2])
        for a,b in ((v0,v1),(v1,v2),(v2,v0)):
            edges.add((a,b))

    G = nx.Graph()
    G.add_edges_from(edges)

    # Cache degree
    nx.set_node_attributes(G, dict(G.degree()), 'deg')

    # SAT check
    if not is_3_colorable_sat_pycosat(G):
        print("❌ Generator bug: graph not 3-colorable!")
        exit(1)
    print("✅ SAT check passed.")

    # Run diagnostics
    success, seed = three_colorable_diagnose_degree(G)
    print(f"\nFinal result: success={success}, seed={seed}")
