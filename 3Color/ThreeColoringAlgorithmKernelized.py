import random
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import pycosat

# SAT check via pycosat
def is_3_colorable_sat_pycosat(G):
    """
    Checks if a graph is 3-colorable by reducing the problem to a
    Boolean satisfiability problem (SAT) and using the pycosat solver.
    This is guaranteed to be correct but can be slow for large graphs.
    """
    # Map (vertex, color) → unique integer variable
    var_map = {}
    counter = 1
    for v in G.nodes():
        for c in (1, 2, 3):
            var_map[(v, c)] = counter
            counter += 1

    clauses = []
    # Clause 1: Each vertex must be assigned at least one color.
    for v in G.nodes():
        clauses.append([var_map[(v, c)] for c in (1, 2, 3)])

    # Clause 2: No vertex can be assigned more than one color.
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1, 2, 3), 2):
            clauses.append([-var_map[(v, c1)], -var_map[(v, c2)]])

    # Clause 3: Adjacent vertices must have different colors.
    for u, v in G.edges():
        for c in (1, 2, 3):
            clauses.append([-var_map[(u, c)], -var_map[(v, c)]])

    sol = pycosat.solve(clauses)
    return sol != 'UNSAT'


def is_bipartite_with_colors(subgraph):
    """
    Checks if a subgraph is bipartite using a Breadth-First Search (BFS) approach.
    If it is bipartite, it returns a valid 2-coloring.
    """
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
    """
    The core heuristic attempt. Partitions the graph into 'Red' and 'X' sets
    and then checks if the 'X' set is bipartite.
    """
    color = {node: None for node in graph.nodes()}
    if red_seed not in graph: # Seed might have been removed if graph is empty
        return True, {}, None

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
            # This is the aggressive conflict resolution
            elif color[current] == 'Red' and color[neighbor] == 'Red':
                color[neighbor] = 'X'
                queue.append(neighbor)

    x_nodes = [node for node, c in color.items() if c == 'X']
    x_subgraph = graph.subgraph(x_nodes)
    bipartite, bipartite_colors = is_bipartite_with_colors(x_subgraph)

    if not bipartite:
        return False, {}, None

    # Finalize the coloring
    for node, c in bipartite_colors.items():
        color[node] = 'Green' if c == 0 else 'Blue'

    return True, color, red_seed

def _color_core_graph(graph):
    """
    The original coloring logic, now designated to run on the simplified "core" graph.
    """
    if not graph.nodes():
        return True, {}, None # An empty graph is successfully colored.

    # Greedy seed ordering: try highest-degree vertices first
    seeds = sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True)
    for red_seed in seeds:
        success, coloring, seed = try_coloring(graph, red_seed)
        if success:
            return True, coloring, seed
    return False, {}, None

def three_colorable(original_graph):
    """
    NEW: Main entry point for the 3-coloring algorithm.
    This function implements the simplification (kernelization) process.
    """
    # 1. SIMPLIFICATION PHASE
    # Create a copy to modify. The original graph is preserved.
    core_graph = original_graph.copy()
    removed_vertices_stack = [] # Use a list as a stack (LIFO)

    while True:
        # Find all vertices with degree 2 or less
        low_degree_nodes = [node for node, degree in core_graph.degree() if degree <= 2]

        if not low_degree_nodes:
            # No more nodes to simplify, the kernel is found.
            break

        # Remove the found nodes and push them onto the stack
        for node in low_degree_nodes:
            # We must check if the node still exists, as removing one node
            # might disconnect another, which is then removed in the same pass.
            if core_graph.has_node(node):
                neighbors = list(core_graph.neighbors(node))
                removed_vertices_stack.append((node, neighbors))
                core_graph.remove_node(node)

    # 2. CORE COLORING PHASE
    # Run the main heuristic on the smaller, simplified graph (the kernel)
    success, color_map, red_seed = _color_core_graph(core_graph)

    if not success:
        # If the core/kernel cannot be colored, the whole graph cannot.
        return False, {}, None

    # 3. RE-INSERTION AND COLORING PHASE
    # If the core was colored, add back the removed vertices and color them.
    # We pop from the stack, so we add them back in reverse order of removal.
    while removed_vertices_stack:
        node, neighbors = removed_vertices_stack.pop()
        
        neighbor_colors = set()
        for neighbor in neighbors:
            if neighbor in color_map: # Neighbor might be in the stack too
                neighbor_colors.add(color_map[neighbor])

        # Pick a valid color. Guaranteed to have at least one choice.
        available_colors = {'Red', 'Green', 'Blue'} - neighbor_colors
        color_map[node] = available_colors.pop()

    return True, color_map, red_seed


def visualize_graph(graph, coloring, red_seed):
    """
    Draws the graph with nodes colored according to the solution.
    The red_seed is marked with an asterisk.
    """
    pos = nx.spring_layout(graph, seed=42)
    node_colors = []
    labels = {}

    for node in graph.nodes():
        if node == red_seed:
            labels[node] = f"{node}*"
        else:
            labels[node] = str(node)

        color_name = coloring.get(node)
        if color_name == 'Red':
            node_colors.append('red')
        elif color_name == 'Green':
            node_colors.append('green')
        elif color_name == 'Blue':
            node_colors.append('blue')
        else:
            # For nodes that might not get colored in a failed attempt
            node_colors.append('black')

    plt.figure(figsize=(12, 10))
    nx.draw(graph, pos, labels=labels, with_labels=True, node_color=node_colors,
            edge_color="gray", node_size=200, font_size=8, font_color='white')
    plt.title("3-Colorability Visualization", fontsize=18)
    plt.show()

# --- Example Graph Generation ---

n = 40
# Set p to a value where the original algorithm often failed
extra_p = 0.1

# 1. Create a known 3-colorable graph structure
colors = [random.randrange(3) for _ in range(n)]
edges = set()

# 2. Build a color-respecting spanning tree to ensure connectivity
order = list(range(n))
random.shuffle(order)
if n > 1 and colors[order[1]] == colors[order[0]]:
    colors[order[1]] = (colors[order[0]] + 1) % 3
for i in range(1, n):
    v = order[i]
    candidates = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
    if candidates:
        w = random.choice(candidates)
        edges.add(tuple(sorted((v, w))))

# 3. Sprinkle extra random cross-color edges to add complexity
for u in range(n):
    for v in range(u + 1, n):
        if colors[u] != colors[v] and random.random() < extra_p:
            edges.add(tuple(sorted((u,v))))

# --- Graph Creation and Algorithm Execution ---

G = nx.Graph()
G.add_edges_from(list(edges))

print(f"Graph created with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

# 1) SAT check to confirm the generated graph is indeed 3-colorable
if not is_3_colorable_sat_pycosat(G):
    print("❌ Generator bug: Graph is not 3-colorable!")
    # In case of a bug, we might want to exit or handle it
    # exit(1) 
else:
    print("✅ SAT check passed: Graph is guaranteed to be 3-colorable.")

# 2) Run the improved algorithm with the simplification step
is_colorable, color_map, red_seed = three_colorable(G)

# 3) Report results and visualize
if is_colorable:
    print(f"✅ The graph IS 3-colorable according to the new algorithm (core seed: '{red_seed}').")
else:
    print("❌ The graph is NOT 3-colorable according to the new algorithm.")

# Visualize if the graph is not too large
if n < 500:
    visualize_graph(G, color_map, red_seed)