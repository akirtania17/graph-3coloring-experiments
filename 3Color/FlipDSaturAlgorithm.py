import random
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import pycosat

# --- SAT check via pycosat (unchanged) ---
def is_3_colorable_sat_pycosat(G):
    var_map, ctr = {}, 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)], ctr = ctr, ctr+1
    clauses = []
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
        for c1,c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])
    return pycosat.solve(clauses) != 'UNSAT'

# --- Bipartite check and odd-cycle finder ---
def is_bipartite_with_cycle(G):
    color = {}
    parent = {}
    for start in G.nodes():
        if start not in color:
            color[start] = 0
            parent[start] = None
            dq = deque([start])
            while dq:
                u = dq.popleft()
                for w in G.neighbors(u):
                    if w not in color:
                        color[w] = 1-color[u]
                        parent[w] = u
                        dq.append(w)
                    elif color[w] == color[u]:
                        # found conflict edge u-w
                        # reconstruct cycle
                        path_u, path_w = [], []
                        x, y = u, w
                        while x is not None:
                            path_u.append(x)
                            x = parent[x]
                        while y is not None:
                            path_w.append(y)
                            y = parent[y]
                        # find LCA
                        ru, rw = path_u[::-1], path_w[::-1]
                        lca = None
                        for a,b in zip(ru, rw):
                            if a==b:
                                lca = a
                            else:
                                break
                        # build cycle: u -> lca, then reversed(w -> lca)
                        cycle = []
                        x = u
                        while x!=lca:
                            cycle.append(x)
                            x = parent[x]
                        cycle.append(lca)
                        stack = []
                        y = w
                        while y!=lca:
                            stack.append(y)
                            y = parent[y]
                        cycle.extend(stack)
                        return False, color, cycle
    return True, color, None

# --- Hybrid BFS+flip with one backtrack per seed ---
def try_coloring_with_backtrack(G, red_seed, max_backtracks=1):
    deg = dict(G.degree())
    
    for attempt in range(max_backtracks+1):
        # initialize
        color = {v: None for v in G.nodes()}
        color[red_seed] = 'Red'
        frontier = {red_seed}
        flips = 0
        
        # saturation = number of distinct {'Red','X'} neighbors
        def sat(v):
            return len({color[u] for u in G.neighbors(v) if color[u] in ('Red','X')})
        
        # BFS+flip with frontier ordered by (sat, deg)
        while frontier:
            v = max(frontier, key=lambda x: (sat(x), deg[x]))
            frontier.remove(v)
            for w in G.neighbors(v):
                if color[w] is None:
                    color[w] = 'X' if color[v]=='Red' else 'Red'
                    frontier.add(w)
                elif color[v]=='Red' and color[w]=='Red':
                    color[w] = 'X'
                    flips += 1
                    frontier.add(w)
        
        # check bipartiteness and possibly get odd cycle
        Xnodes = [v for v,c in color.items() if c=='X']
        H = G.subgraph(Xnodes)
        bip, bc, cycle = is_bipartite_with_cycle(H)
        if bip:
            # success: 2-color X into Green/Blue
            for v,side in bc.items():
                color[v] = 'Green' if side==0 else 'Blue'
            return True, color, red_seed
        else:
            # failure: odd cycle in X-subgraph
            if attempt == max_backtracks:
                # no more backtracks allowed
                return False, {}, None
            # pick one vertex on the cycle to flip back to Red
            # choose the one with highest (sat, deg)
            b = max(cycle, key=lambda x: (sat(x), deg[x]))
            # restart from this forced decision
            red_seed = b
            # next attempt will recolor from new seed

def three_colorable(graph):
    # try every seed by descending degree
    for seed in sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True):
        ok, coloring, s = try_coloring_with_backtrack(graph, seed, max_backtracks=1)
        if ok:
            return True, coloring, s
    return False, {}, None

def visualize_graph(G, coloring, red_seed):
    pos = nx.spring_layout(G, seed=42)
    node_colors, labels = [], {}
    for v in G.nodes():
        labels[v] = f"{v}*" if v==red_seed else v
        node_colors.append({
            'Red':'red','Green':'green','Blue':'blue'
        }.get(coloring.get(v),'black'))
    plt.figure(figsize=(8,6))
    nx.draw(G, pos, labels=labels, node_color=node_colors,
            edge_color="gray", node_size=30, font_size=1)
    plt.title("3-Coloring with One-Step Backtrack", fontsize=14)
    plt.show()

# --- Example usage ---
if __name__=="__main__":
    n, extra_p = 100, 0.05
    # generate planted graph
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n)); random.shuffle(order)
    if n>1 and colors[order[1]]==colors[order[0]]:
        colors[order[1]]=(colors[order[0]]+1)%3
    for i in range(1,n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]]!=colors[v]]
        w = random.choice(cands); edges.add((min(v,w),max(v,w)))
    for u in range(n):
        for v in range(u+1,n):
            if colors[u]!=colors[v] and random.random()<extra_p:
                edges.add((u,v))
    C = {c:[v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    if all(C[c] for c in C):
        a,b,c = random.choice(C[0]), random.choice(C[1]), random.choice(C[2])
        edges.update({(a,b),(b,c),(c,a)})
    G = nx.Graph(); G.add_edges_from(edges)

    # SAT check
    assert is_3_colorable_sat_pycosat(G)
    ok, cmap, seed = three_colorable(G)
    print("Success?", ok, "Seed:", seed)
    visualize_graph(G, cmap, seed)
