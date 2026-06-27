import random
import itertools
import networkx as nx
import matplotlib.pyplot as plt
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
    # 3) Adjacent differ
    for u,v in G.edges():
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

def try_coloring_adj_flip(graph, red_seed):
    """
    Flip neighbor on first conflict at u, then flip u on any subsequent conflict at u.
    """
    color = {v: None for v in graph.nodes()}
    # track how many conflicts each vertex has seen
    conflict_count = {v: 0 for v in graph.nodes()}

    color[red_seed] = 'Red'
    queue = deque([red_seed])

    while queue:
        u = queue.popleft()
        for v in graph.neighbors(u):
            if color[v] is None:
                # alternate Red <-> X
                color[v] = 'X' if color[u]=='Red' else 'Red'
                queue.append(v)
            elif color[u]=='Red' and color[v]=='Red':
                # a conflict on edge (u,v)
                if conflict_count[u] == 0:
                    # first conflict at u: flip neighbor v
                    flip = v
                else:
                    # subsequent conflicts at u: flip u itself
                    flip = u
                conflict_count[flip] += 1
                color[flip] = 'X'
                queue.append(flip)

    # build X-subgraph and test bipartiteness
    x_nodes = [v for v,c in color.items() if c=='X']
    x_sub = graph.subgraph(x_nodes)
    bip, bc = is_bipartite_with_colors(x_sub)
    if not bip:
        return False, {}, None

    # finalize: assign Green/Blue to X-nodes
    for v, side in bc.items():
        color[v] = 'Green' if side==0 else 'Blue'

    return True, color, red_seed

def three_colorable(graph):
    # Greedy seed ordering: try highest-degree vertices first
    seeds = sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True)
    for s in seeds:
        ok, cmap, seed = try_coloring_adj_flip(graph, s)
        if ok:
            return True, cmap, seed
    return False, {}, None

def visualize_graph(graph, coloring, red_seed):
    pos = nx.spring_layout(graph, seed=42)
    node_colors = []
    labels = {}
    for v in graph.nodes():
        labels[v] = f"{v}*" if v==red_seed else v
        node_colors.append({
            'Red':'red','Green':'green','Blue':'blue'
        }.get(coloring.get(v),'gray'))
    plt.figure(figsize=(8,6))
    nx.draw(graph, pos, labels=labels, node_color=node_colors,
            edge_color="gray", node_size=1000, font_size=16)
    plt.title("3-Colorability Visualization")
    plt.show()

# --- Example Usage ---

if __name__=="__main__":
    n = 100
    extra_p = 0.05

    # 1) Plant random 3-coloring
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    if colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]] + 1) % 3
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

    # 4) SAT check
    if not is_3_colorable_sat_pycosat(G):
        print("❌ Generator bug: not 3-colorable!")
        exit(1)
    print("✅ SAT confirmed colorable.")

    # 5) Heuristic run
    ok, cmap, seed = three_colorable(G)
    print("Heuristic success:", ok, "seed:", seed)
    visualize_graph(G, cmap, seed)
