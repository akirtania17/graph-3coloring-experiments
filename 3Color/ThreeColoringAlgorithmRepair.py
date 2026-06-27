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


def find_odd_cycle(subgraph):
    """Return a list of nodes forming an odd cycle, or [] if none."""
    parent = {}
    color = {}
    for start in subgraph.nodes():
        if start in color:
            continue
        queue = deque([start])
        color[start] = 0
        parent[start] = None
        while queue:
            u = queue.popleft()
            for v in subgraph.neighbors(u):
                if v not in color:
                    color[v] = 1 - color[u]
                    parent[v] = u
                    queue.append(v)
                elif color[v] == color[u]:
                    # found odd cycle via edge u-v
                    cycle = [v, u]
                    pu, pv = parent[u], parent[v]
                    while pu is not None and pv is not None and pu != pv:
                        cycle.append(pu); cycle.append(pv)
                        pu, pv = parent[pu], parent[pv]
                    cycle.append(pu or pv)
                    return cycle
    return []


def try_coloring_repair(graph, red_seed, promo_cap=40):
    """
    BFS seed+flip, then repair X-subgraph by promoting vertices on odd cycles.
    """
    # Initial BFS with neighbor-only flips
    color = {v: None for v in graph.nodes()}
    color[red_seed] = 'Red'
    queue = deque([red_seed])
    while queue:
        u = queue.popleft()
        for v in graph.neighbors(u):
            if color[v] is None:
                color[v] = 'X' if color[u]=='Red' else 'Red'
                queue.append(v)
            elif color[u]=='Red' and color[v]=='Red':
                # flip neighbor
                color[v] = 'X'
                queue.append(v)

    # Repair phase: eliminate odd cycles in X-subgraph
    promotions = 0
    while promotions < promo_cap:
        X = [v for v,c in color.items() if c=='X']
        sub = graph.subgraph(X)
        bip, bc = is_bipartite_with_colors(sub)
        if bip:
            # finalize X->Green/Blue
            for v, side in bc.items():
                color[v] = 'Green' if side==0 else 'Blue'
            return True, color, red_seed

        cycle = find_odd_cycle(sub)
        if not cycle:
            break
        # promote highest-degree in cycle to Red
        pick = max(cycle, key=lambda v: graph.degree(v))
        color[pick] = 'Red'
        promotions += 1
        # ripple one pass from pick
        queue = deque([pick])
        while queue:
            u = queue.popleft()
            for v in graph.neighbors(u):
                if color[v] is None:
                    color[v] = 'X' if color[u]=='Red' else 'Red'
                    queue.append(v)
                elif color[u]=='Red' and color[v]=='Red':
                    color[v] = 'X'
                    queue.append(v)

    return False, {}, None


def three_colorable(graph):
    # Try seeds by descending degree
    for seed in sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True):
        ok, cmap, s = try_coloring_repair(graph, seed)
        if ok:
            return True, cmap, s
    return False, {}, None


def visualize_graph(graph, coloring, red_seed):
    if graph.number_of_nodes() > 500:
        print("Skipping visualization: graph too large.")
        return
    pos = nx.spring_layout(graph, seed=42)
    node_colors = []
    labels = {}
    for v in graph.nodes():
        labels[v] = f"{v}*" if v==red_seed else v
        node_colors.append({
            'Red':'red','Green':'green','Blue':'blue'
        }.get(coloring.get(v), 'black'))
    plt.figure(figsize=(8,6))
    nx.draw(graph, pos, labels=labels, node_color=node_colors,
            edge_color="gray", node_size=50)
    plt.title("3-Colorability Visualization", fontsize=16)
    plt.show()


# --- Main Routine ---

if __name__=="__main__":
    n = 80
    extra_p = 0.05

    # 1) Random planted coloring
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

    # 2) Sprinkle extra cross-color edges
    for u in range(n):
        for v in range(u+1,n):
            if colors[u]!=colors[v] and random.random()<extra_p:
                edges.add((u,v))

    # 3) Force an odd triangle
    C = {c:[v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    v0,v1,v2 = random.choice(C[0]),random.choice(C[1]),random.choice(C[2])
    for a,b in ((v0,v1),(v1,v2),(v2,v0)):
        edges.add((a,b))

    G = nx.Graph()
    G.add_edges_from(edges)

    # SAT confirmation
    if not is_3_colorable_sat_pycosat(G):
        print("❌ Generator bug: not 3-colorable!")
        exit(1)
    print("✅ SAT check passed.")

    # Heuristic with repair
    ok, cmap, seed = three_colorable(G)
    print("Heuristic success:", ok, "Seed:", seed)
    visualize_graph(G, cmap, seed)
