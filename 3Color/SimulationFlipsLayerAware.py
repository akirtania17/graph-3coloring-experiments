import random
import itertools
import networkx as nx
from collections import deque
import pycosat
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# --- SAT‐based 3‐colorability check ---
def is_3_colorable_sat_pycosat(G):
    var_map, counter = {}, 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter
            counter += 1

    clauses = []
    for v in G.nodes():  # ≥1 color
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    for v in G.nodes():  # ≤1 color
        for c1,c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    for u,v in G.edges():  # adjacent differ
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])

    return pycosat.solve(clauses) != 'UNSAT'

# --- Degree‐aware BFS diagnostic: returns flips and success flag for one seed ---
def try_coloring_flips(G, red_seed):
    color = {v: None for v in G.nodes()}
    color[red_seed] = 'Red'
    dq = deque([red_seed])
    flips = 0

    while dq:
        u = dq.popleft()
        nbrs = list(G.neighbors(u))
        if color[u] == 'Red':
            nbrs.sort(key=lambda w: G.nodes[w]['deg'])
        else:
            nbrs.sort(key=lambda w: G.nodes[w]['deg'], reverse=True)

        for w in nbrs:
            if color[w] is None:
                color[w] = 'X' if color[u]=='Red' else 'Red'
                dq.append(w)
            elif color[u]=='Red' and color[w]=='Red':
                flips += 1
                color[w] = 'X'
                dq.append(w)

    # check bipartiteness of the X‐subgraph
    xnodes = [v for v,c in color.items() if c=='X']
    sub = G.subgraph(xnodes)
    try:
        nx.algorithms.bipartite.color(sub)
        return flips, True
    except nx.NetworkXError:
        return flips, False

# --- Compute average flips per graph as (total flips)/(seeds tested) ---
def avg_flips_per_graph(G):
    total_flips = 0
    seeds_tested = 0
    for seed in G.nodes():
        flips, success = try_coloring_flips(G, seed)
        total_flips += flips
        seeds_tested += 1
        if success:
            break
    return total_flips / seeds_tested  # seeds_tested == n if no success

# --- Graph generator ---
def generate_planted_graph(n, p):
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    # ensure second differs from first
    if colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]] + 1) % 3
    # spanning tree respecting colors
    for i in range(1, n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
        w = random.choice(cands)
        edges.add((min(v,w), max(v,w)))
    # sprinkle extra cross-color edges
    for u in range(n):
        for v in range(u+1, n):
            if colors[u] != colors[v] and random.random() < p:
                edges.add((u, v))
    # force one triangle if possible
    C = {c: [v for v in range(n) if colors[v] == c] for c in (0,1,2)}
    if all(len(C[c]) > 0 for c in (0,1,2)):
        v0, v1, v2 = random.choice(C[0]), random.choice(C[1]), random.choice(C[2])
        for a, b in ((v0,v1), (v1,v2), (v2,v0)):
            edges.add((a, b))
    G = nx.Graph()
    G.add_edges_from(edges)
    nx.set_node_attributes(G, dict(G.degree()), 'deg')
    return G

# --- Simulation + 3D plot ---
def simulate_and_plot(ns, ps, trials=50):
    avg_matrix = np.zeros((len(ns), len(ps)))
    for i, n in enumerate(ns):
        for j, p in enumerate(ps):
            acc = 0.0
            for t in range(trials):
                G = generate_planted_graph(n, p)
                if not is_3_colorable_sat_pycosat(G):
                    continue
                acc += avg_flips_per_graph(G)
            avg_matrix[i, j] = acc / trials
            print(f"n={n:3d}, p={p:.2f}, avg_flips={avg_matrix[i,j]:.2f}", end='\r')
        print()
    X, Y = np.meshgrid(ps, ns)
    Z = avg_matrix

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis')
    ax.set_xlabel('extra_p')
    ax.set_ylabel('n')
    ax.set_zlabel('Avg flips per seed-run')
    ax.set_title('Avg flips vs p and n')
    fig.colorbar(surf, shrink=0.5, aspect=10)
    plt.show()

if __name__ == "__main__":
    ns = list(range(5, 101, 5))                # n = 5,10,15,…,100
    ps = np.arange(0.0, 1.0001, 0.05)          # p = 0.00,0.05,…,1.00
    simulate_and_plot(ns, ps, trials=50)
