import random
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import pycosat

# SAT check via pycosat
def is_3_colorable_sat_pycosat(G):
    # Map (vertex, color) → unique var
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

def try_coloring(graph, red_seed):
    color = {node: None for node in graph.nodes()}
    color[red_seed] = 'Red'
    queue = deque([red_seed])

    while queue:
        current = queue.popleft()
        for neighbor in graph.neighbors(current):
            if color[neighbor] is None:
                if color[current] == 'Red':
                    color[neighbor] = 'X'
                    queue.append(neighbor)
                elif color[current] == 'X':
                    color[neighbor] = 'Red'
                    queue.append(neighbor)
            elif color[current] == 'Red' and color[neighbor] == 'Red':
                color[neighbor] = 'X'
                queue.append(neighbor)

    x_nodes = [node for node in graph.nodes() if color[node] == 'X']
    x_subgraph = graph.subgraph(x_nodes)
    bipartite, bipartite_colors = is_bipartite_with_colors(x_subgraph)

    if not bipartite:
        return False, {}, None

    for node in bipartite_colors:
        color[node] = 'Green' if bipartite_colors[node] == 0 else 'Blue'

    return True, color, red_seed

def three_colorable(graph):
    # Greedy seed ordering: try highest-degree vertices first
    seeds = sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True)
    for red_seed in seeds:
        success, coloring, seed = try_coloring(graph, red_seed)
        if success:
            return True, coloring, seed
    return False, {}, None

def visualize_graph(graph, coloring, red_seed):
    pos = nx.spring_layout(graph, seed=42)
    node_colors = []
    labels = {}

    for node in graph.nodes():
        if node == red_seed:
            labels[node] = f"{node}*"
        else:
            labels[node] = node

        if coloring.get(node) == 'Red':
            node_colors.append('red')
        elif coloring.get(node) == 'Green':
            node_colors.append('green')
        elif coloring.get(node) == 'Blue':
            node_colors.append('blue')
        else:
            node_colors.append('black')

    plt.figure(figsize=(8, 6))
    nx.draw(graph, pos, labels=labels, node_color=node_colors, edge_color="gray",
            node_size=30, font_size=1)
    plt.title("3-Colorability Visualization", fontsize=18)
    plt.show()

# --- Example Graph ---

n = 400
extra_p = 0.05

# 1. Randomly color vertices 0–49 with colors 0,1,2
colors = [random.randrange(3) for _ in range(n)]

edges = set()

# 2. Build a color-respecting spanning tree to ensure connectivity
order = list(range(n))
random.shuffle(order)

# Guarantee the second vertex differs from the first in color
if colors[order[1]] == colors[order[0]]:
    colors[order[1]] = random.choice([c for c in (0,1,2) if c != colors[order[0]]])

for i in range(1, n):
    v = order[i]
    candidates = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
    w = random.choice(candidates)
    edges.add((min(v, w), max(v, w)))

# 3. Sprinkle extra random cross-color edges
for u in range(n):
    for v in range(u+1, n):
        if colors[u] != colors[v] and random.random() < extra_p:
            edges.add((u, v))

# 4. Force at least one odd cycle (triangle) across all three colors
C = {c: [v for v in range(n) if colors[v] == c] for c in (0,1,2)}
v0 = random.choice(C[0])
v1 = random.choice(C[1])
v2 = random.choice(C[2])
for a, b in ((v0,v1), (v1,v2), (v2,v0)):
    edges.add((min(a, b), max(a, b)))




G = nx.Graph()
G.add_edges_from(edges)

# 2) SAT check
if not is_3_colorable_sat_pycosat(G):
    print("❌ Generator bug: not 3-colorable!")
    exit(1)
print("✅ SAT check passed.")

# Run the algorithm and visualize
is_colorable, color_map, red_seed = three_colorable(G)

if is_colorable:
    print(f"✅ The graph is 3-colorable according to your algorithm (starting from '{red_seed}').")
else:
    print("❌ The graph is NOT 3-colorable according to your algorithm.")

if n < 500:
    visualize_graph(G, color_map, red_seed)