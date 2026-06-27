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
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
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

def try_coloring_branch(graph, red_seed, max_depth):
    """
    Try coloring with fixed-depth conflict branching.
    Returns (success, coloring_map).
    """
    # build initial color map
    init_color = {v: None for v in graph.nodes()}
    init_color[red_seed] = 'Red'

    def dfs(queue, color, depth):
        while queue:
            u = queue.popleft()
            for v in graph.neighbors(u):
                if color[v] is None:
                    color[v] = 'X' if color[u]=='Red' else 'Red'
                    queue.append(v)
                elif color[u]=='Red' and color[v]=='Red':
                    # conflict: branch if depth>0
                    if depth == 0:
                        return False
                    # Branch A: flip neighbor
                    colorA = color.copy()
                    queueA = deque(queue)
                    colorA[v] = 'X'
                    queueA.append(v)
                    if dfs(queueA, colorA, depth-1):
                        color.update(colorA)
                        return True
                    # Branch B: flip current
                    colorB = color.copy()
                    queueB = deque(queue)
                    colorB[u] = 'X'
                    queueB.append(u)
                    if dfs(queueB, colorB, depth-1):
                        color.update(colorB)
                        return True
                    return False
        # no conflicts: check bipartiteness
        X = [w for w,c in color.items() if c=='X']
        bip, bc = is_bipartite_with_colors(graph.subgraph(X))
        if not bip:
            return False
        # finalize coloring
        for w,side in bc.items():
            color[w] = 'Green' if side==0 else 'Blue'
        return True

    queue0 = deque([red_seed])
    color0 = init_color.copy()
    if dfs(queue0, color0, max_depth):
        return True, color0, red_seed
    return False, {}, None

def three_colorable(graph, branch_depth=2):
    # Try highest-degree seeds first
    seeds = sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True)
    for s in seeds:
        success, cmap, seed = try_coloring_branch(graph, s, branch_depth)
        if success:
            return True, cmap, seed
    return False, {}, None

def visualize_graph(graph, coloring, red_seed):
    pos = nx.spring_layout(graph, seed=42)
    node_colors = []
    labels = {}
    for node in graph.nodes():
        labels[node] = f"{node}*" if node==red_seed else node
        node_colors.append({
            'Red':'red','Green':'green','Blue':'blue'
        }.get(coloring.get(node),'gray'))
    plt.figure(figsize=(8,6))
    nx.draw(graph,pos,labels=labels,node_color=node_colors,
            edge_color="gray",node_size=1000,font_size=16)
    plt.title("3-Colorability Visualization",fontsize=18)
    plt.show()

# --- Example Run ---

if __name__=="__main__":
    n = 80
    extra_p = 0.2

    # 1) Plant random coloring
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    if colors[order[1]]==colors[order[0]]:
        colors[order[1]] = (colors[order[0]]+1)%3
    for i in range(1,n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]]!=colors[v]]
        w = random.choice(cands)
        edges.add((v,w))
    # 2) Sprinkle edges
    for u in range(n):
        for v in range(u+1,n):
            if colors[u]!=colors[v] and random.random()<extra_p:
                edges.add((u,v))
    # 3) Force triangle
    C = {c:[v for v in range(n) if colors[v]==c] for c in (0,1,2)}
    v0,v1,v2 = random.choice(C[0]),random.choice(C[1]),random.choice(C[2])
    for a,b in ((v0,v1),(v1,v2),(v2,v0)):
        edges.add((a,b))

    G = nx.Graph()
    G.add_edges_from(edges)

    # SAT check
    if not is_3_colorable_sat_pycosat(G):
        print("❌ Generator bug: not 3-colorable!")
        exit(1)
    print("✅ SAT confirmed colorable.")

    # Heuristic with fixed-depth branching
    ok, cmap, seed = three_colorable(G, branch_depth=2)
    if ok:
        print(f"✅ Heuristic succeeded (seed={seed}).")
        visualize_graph(G,cmap,seed)
    else:
        print("❌ Heuristic still failed; consider SAT fallback.")
