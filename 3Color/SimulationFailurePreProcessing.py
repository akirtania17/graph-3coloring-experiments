import random
import itertools
import networkx as nx
from collections import deque
import pycosat
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# --- Ground Truth SAT Check ---
def is_3_colorable_sat_pycosat(G):
    """Checks 3-colorability by reducing to a SAT problem. Guaranteed correct."""
    if not G.nodes():
        return True
    var_map, counter = {}, 1
    for v in G.nodes():
        for c in (1, 2, 3):
            var_map[(v, c)] = counter
            counter += 1
    clauses = []
    # Each vertex must have at least one color
    for v in G.nodes():
        clauses.append([var_map[(v, c)] for c in (1, 2, 3)])
    # No vertex can have more than one color
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1, 2, 3), 2):
            clauses.append([-var_map[(v, c1)], -var_map[(v, c2)]])
    # Adjacent vertices must have different colors
    for u, v in G.edges():
        for c in (1, 2, 3):
            clauses.append([-var_map[(u, c)], -var_map[(v, c)]])
    return pycosat.solve(clauses) != 'UNSAT'

# --- Bipartite Check Helper ---
def is_bipartite_with_colors(subgraph):
    """Checks if a subgraph is bipartite and returns a 2-coloring if so."""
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

# --- Core Coloring Heuristic (from the new algorithm) ---
def try_coloring(graph, red_seed):
    """Core heuristic: partition into 'Red'/'X', then check if 'X' is bipartite."""
    color = {node: None for node in graph.nodes()}
    if red_seed not in graph:
        return True, {}, None
    color[red_seed] = 'Red'
    queue = deque([red_seed])
    while queue:
        current = queue.popleft()
        for neighbor in graph.neighbors(current):
            if color[neighbor] is None:
                color[neighbor] = 'X' if color[current] == 'Red' else 'Red'
                queue.append(neighbor)
            elif color[current] == 'Red' and color[neighbor] == 'Red':
                color[neighbor] = 'X'
                queue.append(neighbor)
    x_nodes = [node for node, c in color.items() if c == 'X']
    x_subgraph = graph.subgraph(x_nodes)
    bipartite, _ = is_bipartite_with_colors(x_subgraph)
    return bipartite

# --- Main Pre-processing Algorithm ---
def three_colorable_preprocessed(original_graph):
    """
    The new algorithm with pre-processing (kernelization).
    It simplifies the graph before running the core heuristic.
    """
    core_graph = original_graph.copy()
    removed_vertices_stack = []
    while True:
        low_degree_nodes = [node for node, degree in core_graph.degree() if degree <= 2]
        if not low_degree_nodes:
            break
        for node in low_degree_nodes:
            if core_graph.has_node(node):
                removed_vertices_stack.append((node, list(core_graph.neighbors(node))))
                core_graph.remove_node(node)

    # If the simplified graph is empty, it's trivially colorable
    if not core_graph.nodes():
        return True

    # Run the core heuristic on the simplified graph (the kernel)
    # We try every possible seed for maximum chance of success.
    for red_seed in core_graph.nodes():
        if try_coloring(core_graph, red_seed):
            return True # If any seed works for the core, the whole graph is colorable.

    return False

# --- Graph Generator (from the original simulation) ---
def generate_planted_graph(n, p):
    """Generates a graph with a guaranteed 3-coloring."""
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n))
    random.shuffle(order)
    if n > 1 and colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]] + 1) % 3
    # Build a color-respecting spanning tree
    for i in range(1, n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
        if not cands: continue # Should not happen in a connected graph setup
        w = random.choice(cands)
        edges.add((min(v, w), max(v, w)))
    # Add extra cross-color edges
    for u in range(n):
        for v in range(u + 1, n):
            if colors[u] != colors[v] and random.random() < p:
                edges.add((u, v))
    G = nx.Graph()
    G.add_edges_from(list(edges))
    return G

# --- NEW SIMULATION AND PLOTTING FUNCTION ---
def run_simulation_with_preprocessing(ns, ps, trials=10):
    """
    Simulates the failure rate of the pre-processing algorithm and plots the results.
    """
    fail_mat = np.zeros((len(ns), len(ps)))
    for i, n in enumerate(ns):
        for j, p in enumerate(ps):
            fails = 0
            if n < 3: # Skip trivial cases
                fail_mat[i, j] = 0.0
                continue
            for _ in range(trials):
                G = generate_planted_graph(n, p)
                # A failure occurs if the graph is 3-colorable (per SAT) but our algorithm fails.
                is_colorable_truth = is_3_colorable_sat_pycosat(G)
                algo_succeeded = three_colorable_preprocessed(G)

                if is_colorable_truth and not algo_succeeded:
                    fails += 1

            fail_mat[i, j] = fails / trials
            print(f"n={n:3d}, p={p:.2f}, failure_rate={fail_mat[i,j]:.2f}", end='\r')
        print()

    # --- Plotting ---
    X, Y = np.meshgrid(ps, ns)
    Z = fail_mat
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='viridis', rstride=1, cstride=1, antialiased=False)
    ax.set_xlabel('Edge Probability (p)')
    ax.set_ylabel('Number of Nodes (n)')
    ax.set_zlabel('Failure Rate')
    ax.set_title('Pre-processing Algorithm Failure Rate vs. p and n')
    fig.colorbar(surf, shrink=0.5, aspect=10, label='Failure Rate')
    plt.show()

if __name__ == "__main__":
    # Define the parameter space for the simulation
    # Note: Using a smaller range for a quicker test run.
    # Original values were up to n=200, p=1.0
    node_counts = list(range(0, 201, 10))   # n values from 10 to 150
    probabilities = np.arange(0.0, 1.01, 0.05) # p values from 0.0 to 1.0
    num_trials = 10 # Increase trials for smoother results

    # Run the simulation for the new algorithm
    run_simulation_with_preprocessing(node_counts, probabilities, trials=num_trials)