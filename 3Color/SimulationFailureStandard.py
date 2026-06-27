import random
import itertools
import networkx as nx
from collections import deque
import pycosat
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

# --- 3-color SAT check (unchanged) ---
def is_3_colorable_sat_pycosat(G):
    var_map, counter = {}, 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter; counter += 1
    clauses = []
    # each vertex ≥1 color
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    # no vertex >1 color
    for v in G.nodes():
        for c1,c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    # adjacent differ
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])
    return pycosat.solve(clauses) != 'UNSAT'

# --- bipartite test helper ---
def is_bipartite_with_colors(sub):
    color = {}
    for node in sub.nodes():
        if node not in color:
            dq = deque([node]); color[node]=0
            while dq:
                u = dq.popleft()
                for w in sub.neighbors(u):
                    if w not in color:
                        color[w] = 1-color[u]
                        dq.append(w)
                    elif color[w] == color[u]:
                        return False, {}
    return True, color

# --- Standard diagnostic coloring for one seed ---
def try_coloring_standard(G, red_seed):
    color = {v: None for v in G.nodes()}
    color[red_seed] = 'Red'
    dq = deque([red_seed])
    flips = 0
    max_q = 1

    while dq:
        max_q = max(max_q, len(dq))
        u = dq.popleft()
        for w in G.neighbors(u):
            if color[w] is None:
                color[w] = 'X' if color[u]=='Red' else 'Red'
                dq.append(w)
            elif color[u]=='Red' and color[w]=='Red':
                flips += 1
                color[w] = 'X'
                dq.append(w)

    xnodes = [v for v,c in color.items() if c=='X']
    bip, _ = is_bipartite_with_colors(G.subgraph(xnodes))
    return bip

# --- Standard algorithm success test ---
def standard_success(G):
    # try every seed until one succeeds
    for seed in G.nodes():
        if try_coloring_standard(G, seed):
            return True
    return False

# --- Graph generator (same as before) ---
def generate_planted_graph(n, p):
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    if n>1 and colors[order[1]]==colors[order[0]]:
        colors[order[1]] = (colors[order[0]]+1)%3
    # build 3-color respecting spanning tree
    for i in range(1,n):
        v=order[i]
        cands=[order[j] for j in range(i) if colors[order[j]]!=colors[v]]
        w=random.choice(cands)
        edges.add((min(v,w),max(v,w)))
    # sprinkle extra cross-color edges
    for u in range(n):
        for v in range(u+1,n):
            if colors[u]!=colors[v] and random.random()<p:
                edges.add((u,v))
    # force one triangle if possible
    C={c:[v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    if all(C[c] for c in C):
        a,b,c = random.choice(C[0]), random.choice(C[1]), random.choice(C[2])
        edges.update({(a,b),(b,c),(c,a)})
    G=nx.Graph(); G.add_edges_from(edges)
    nx.set_node_attributes(G, dict(G.degree()), 'deg')
    return G

# --- Simulation + 3D plot of failure rate ---
def simulate_failure(ns, ps, trials=10):
    fail_mat = np.zeros((len(ns), len(ps)))
    for i,n in enumerate(ns):
        for j,p in enumerate(ps):
            fails = 0
            for _ in range(trials):
                if n<1:
                    continue
                G = generate_planted_graph(n,p)
                if (not is_3_colorable_sat_pycosat(G)) or (not standard_success(G)):
                    fails += 1
            fail_mat[i,j] = fails / trials
            print(f"n={n:3d}, p={p:.1f}, failure_rate={fail_mat[i,j]:.2f}", end='\r')
        print()
    X,Y = np.meshgrid(ps, ns)
    Z = fail_mat
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis')
    ax.set_xlabel('extra_p')
    ax.set_ylabel('n')
    ax.set_zlabel('Failure Rate')
    ax.set_title('Standard Algorithm Failure Rate vs p and n')
    fig.colorbar(surf, shrink=0.5, aspect=10)
    plt.show()

if __name__=="__main__":
    ns = list(range(0, 201, 10))    # 0,10,...,100
    ps = np.arange(0.0, 1.01, 0.05)  # 0.0,0.1,...,1.0
    simulate_failure(ns, ps, trials=10)
