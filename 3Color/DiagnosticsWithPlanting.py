import random
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import pycosat

# SAT check via pycosat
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
    # 3) Adjacent differ
    for u, v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])

    sol = pycosat.solve(clauses)
    return sol != 'UNSAT'

def is_bipartite_with_colors(subgraph):
    color = {}
    for node in subgraph.nodes():
        if node not in color:
            queue = deque([node])
            color[node] = 0
            while queue:
                u = queue.popleft()
                for v in subgraph.neighbors(u):
                    if v not in color:
                        color[v] = 1 - color[u]
                        queue.append(v)
                    elif color[v] == color[u]:
                        return False, {}
    return True, color

def try_coloring_diagnose(graph, red_seed):
    color = {node: None for node in graph.nodes()}
    color[red_seed] = 'Red'
    queue = deque([red_seed])
    flips = 0
    max_queue = 1

    while queue:
        max_queue = max(max_queue, len(queue))
        current = queue.popleft()
        for neighbor in graph.neighbors(current):
            if color[neighbor] is None:
                color[neighbor] = 'X' if color[current]=='Red' else 'Red'
                queue.append(neighbor)
            elif color[current]=='Red' and color[neighbor]=='Red':
                flips += 1
                color[neighbor] = 'X'
                queue.append(neighbor)

    x_nodes = [node for node in graph.nodes() if color[node]=='X']
    x_subgraph = graph.subgraph(x_nodes)
    bipartite, _ = is_bipartite_with_colors(x_subgraph)
    return bipartite, flips, max_queue

def three_colorable_diagnose(graph):
    for red_seed in graph.nodes():
        ok, flips, max_q = try_coloring_diagnose(graph, red_seed)
        print(f"Seed {red_seed:3d}: success={ok}, flips={flips}, max_queue={max_q}")
        if ok:
            return True, red_seed
    return False, None

if __name__=="__main__":
    # Parameters
    n = 100
    extra_p = 0.05

    # 1) Plant a random 3-coloring
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    # ensure second differs from first
    if colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]]+1)%3
    for i in range(1,n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]]!=colors[v]]
        w = random.choice(cands)
        edges.add((v,w))

    # 2) Sprinkle extra edges
    for u in range(n):
        for v in range(u+1,n):
            if colors[u]!=colors[v] and random.random()<extra_p:
                edges.add((u,v))

    # 3) Force a triangle
    C = {c:[v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    v0,v1,v2 = random.choice(C[0]), random.choice(C[1]), random.choice(C[2])
    for a,b in ((v0,v1),(v1,v2),(v2,v0)):
        edges.add((a,b))

    G = nx.Graph()
    G.add_edges_from(edges)

    # SAT check
    if not is_3_colorable_sat_pycosat(G):
        print("❌ Generator bug: graph not 3-colorable!")
        exit(1)
    print("✅ SAT check passed.")

    # Diagnostic: first test planted-Red seeds only
    print("\n=== Testing planted Red seeds ===")
    planted_red = [v for v,c in enumerate(colors) if c==0]
    for seed in planted_red:
        ok, flips, mq = try_coloring_diagnose(G, seed)
        print(f"Planted seed {seed:3d}: success={ok}, flips={flips}, max_queue={mq}")

    # Full per-seed diagnostics
    print("\n=== Full diagnostics per seed ===")
    success, seed = three_colorable_diagnose(G)
    print(f"\nFinal result: success={success}, seed={seed}")
