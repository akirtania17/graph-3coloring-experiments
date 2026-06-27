import random
import itertools
import networkx as nx
from collections import deque
import pycosat
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# --- SAT-based 3-colorability check ---
def is_3_colorable_sat_pycosat(G):
    var_map, counter = {}, 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter
            counter += 1
    clauses = []
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    for v in G.nodes():
        for c1,c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])
    return pycosat.solve(clauses) != 'UNSAT'

# --- Degree-aware heuristic success check ---
def heuristic_success(G):
    def is_bipartite(sub):
        try:
            nx.algorithms.bipartite.color(sub)
            return True
        except nx.NetworkXError:
            return False

    for seed in sorted(G.nodes(), key=lambda v: G.degree(v), reverse=True):
        color = {v: None for v in G.nodes()}
        color[seed] = 'Red'
        dq = deque([seed])
        while dq:
            u = dq.popleft()
            nbrs = list(G.neighbors(u))
            if color[u] == 'Red':
                nbrs.sort(key=lambda w: G.nodes[w]['deg'])
            else:
                nbrs.sort(key=lambda w: G.nodes[w]['deg'], reverse = True)
            for w in nbrs:
                if color[w] is None:
                    color[w] = 'X' if color[u]=='Red' else 'Red'
                    dq.append(w)
                elif color[u]=='Red' and color[w]=='Red':
                    color[w] = 'X'
                    dq.append(w)
        xnodes = [v for v,c in color.items() if c=='X']
        if is_bipartite(G.subgraph(xnodes)):
            return True
    return False

# --- Graph generator ---
def generate_planted_graph(n, p):
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    if n > 1 and colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]]+1)%3
    for i in range(1,n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]]!=colors[v]]
        w = random.choice(cands)
        edges.add((min(v,w), max(v,w)))
    for u in range(n):
        for v in range(u+1,n):
            if colors[u]!=colors[v] and random.random()<p:
                edges.add((u,v))
    C = {c:[v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    if all(len(C[c])>0 for c in (0,1,2)):
        v0,v1,v2 = random.choice(C[0]), random.choice(C[1]), random.choice(C[2])
        for a,b in ((v0,v1),(v1,v2),(v2,v0)):
            edges.add((a,b))
    G = nx.Graph()
    G.add_edges_from(edges)
    nx.set_node_attributes(G, dict(G.degree()), 'deg')
    return G

# --- Simulation and 3D plotting ---
def simulate_failure_rate(ns, ps, trials=10):
    failure_matrix = np.zeros((len(ns), len(ps)))
    for i, n in enumerate(ns):
        for j, p in enumerate(ps):
            failures = 0
            for _ in range(trials):
                if n < 1:
                    continue
                G = generate_planted_graph(n, p)
                if not is_3_colorable_sat_pycosat(G) or not heuristic_success(G):
                    failures += 1
            failure_matrix[i, j] = failures / trials
            print(f"n={n:3d}, p={p:.1f}, failure_rate={failure_matrix[i,j]:.2f}", end='\r')
        print()
    X, Y = np.meshgrid(ps, ns)
    Z = failure_matrix
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis')
    ax.set_xlabel('extra_p')
    ax.set_ylabel('n')
    ax.set_zlabel('Failure Rate')
    ax.set_title('Failure Rate vs p and n')
    fig.colorbar(surf, shrink=0.5, aspect=10)
    plt.show()

if __name__ == "__main__":
    ns = list(range(0, 101, 5))      # 0,10,...,100
    ps = np.arange(0.0, 1.01, 0.05)    # 0.0,0.1,...,1.0
    simulate_failure_rate(ns, ps, trials=20)
