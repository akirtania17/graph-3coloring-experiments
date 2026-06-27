import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import pycosat
import seaborn as sns

def verify_3_colorability_with_sat(G):
    """
    Uses the pycosat SAT solver to formally verify if a graph is 3-colorable.
    """
    var = lambda i, c: i * 3 + c + 1
    clauses = []
    for i in G.nodes():
        clauses.append([var(i, 0), var(i, 1), var(i, 2)])
        clauses.append([-var(i, 0), -var(i, 1)])
        clauses.append([-var(i, 0), -var(i, 2)])
        clauses.append([-var(i, 1), -var(i, 2)])
    for u, v in G.edges():
        clauses.append([-var(u, 0), -var(v, 0)])
        clauses.append([-var(u, 1), -var(v, 1)])
        clauses.append([-var(u, 2), -var(v, 2)])
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def generate_planted_3_colorable_graph(n, m):
    """
    Generates a random, CONNECTED, non-bipartite graph with a planted 
    3-coloring and a specific number of edges.
    """
    print(f"Attempting to generate a 3-colorable graph with n={n}, m={m}...")
    max_attempts = 1000
    for i in range(max_attempts):
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        partitions = [[] for _ in range(3)]
        for node_idx in range(n):
            partitions[random.randint(0, 2)].append(node_idx)

        if any(len(part) == 0 for part in partitions):
            continue
        
        possible_edges = []
        for u in range(n):
            for v in range(u + 1, n):
                color_u, color_v = -1, -1
                for color_index in range(3):
                    if u in partitions[color_index]: color_u = color_index
                    if v in partitions[color_index]: color_v = color_index
                
                if color_u != color_v:
                    possible_edges.append((u, v))
        
        if len(possible_edges) < m:
            continue

        random.shuffle(possible_edges)
        edges_to_add = possible_edges[:m]
        G.add_edges_from(edges_to_add)
        
        if nx.is_connected(G) and G.number_of_edges() == m and not nx.is_bipartite(G):
            if verify_3_colorability_with_sat(G):
                print(f"Success! Found a valid graph on attempt {i+1}.")
                return G
            
    return None

def run_rewiring_simulation_2D(G, num_steps):
    """
    Runs a simulation that randomly rewires the graph's edges and collects
    data on two metrics: number of triangles and number of frustrated edges.
    """
    G_copy = G.copy()
    
    # We will store pairs of (triangles, frustrated_edges)
    state_space_points = []
    
    total_edges = G_copy.number_of_edges()
    burn_in = num_steps // 10
    
    for i in tqdm(range(num_steps), desc="Rewiring Graph"):
        try:
            nx.double_edge_swap(G_copy, nswap=1, max_tries=100)
        except nx.NetworkXAlgorithmError:
            pass # Continue if a swap fails
        
        if i >= burn_in:
            # Metric 1: Number of triangles
            num_triangles = sum(nx.triangles(G_copy).values()) // 3
            
            # Metric 2: Number of frustrated edges
            cut_size, _ = nx.algorithms.approximation.one_exchange(G_copy)
            num_frustrated = total_edges - cut_size
            
            state_space_points.append((num_triangles, num_frustrated))
            
    return np.array(state_space_points)

def plot_state_space(points1, points2, label1, label2):
    """
    Plots the 2D state space explored by the two graphs during rewiring.
    """
    plt.figure(figsize=(12, 9))
    
    # Scatter plot for the first graph
    plt.scatter(points1[:, 0], points1[:, 1], 
                label=label1, color='royalblue', alpha=0.1, s=10)
                
    # Scatter plot for the second graph
    plt.scatter(points2[:, 0], points2[:, 1], 
                label=label2, color='firebrick', alpha=0.1, s=10)
    
    plt.title("2D State Space Explored During Graph Rewiring", fontsize=16)
    plt.xlabel("Number of Triangles", fontsize=12)
    plt.ylabel("Number of Frustrated Edges", fontsize=12)
    plt.grid(True)
    
    # Make legend markers opaque
    legend = plt.legend()
    # FIX: Corrected the attribute name from legendHandles to legend_handles
    for handle in legend.legend_handles:
        handle.set_alpha(1)
        
    plt.show()

def main():
    """
    Main function to run the 2D graph rewiring analysis.
    """
    # --- PARAMETERS ---
    SIMULATION_STEPS = 50000
    # ------------------

    print("--- Defining Graphs ---")
    g_grotzsch = nx.mycielski_graph(4)
    n_nodes = g_grotzsch.number_of_nodes()
    n_edges = g_grotzsch.number_of_edges()

    print(f"Benchmark Graph (Grötzsch): {n_nodes} nodes, {n_edges} edges.")
    print(f"  Is 3-Colorable (Known): False")

    g_3_colorable = generate_planted_3_colorable_graph(n_nodes, n_edges)

    if g_3_colorable is None:
        print("Failed to generate a matching 3-colorable graph. Try running again.")
        return
        
    print(f"Test Graph (Random Planted): {g_3_colorable.number_of_nodes()} nodes, {g_3_colorable.number_of_edges()} edges.")
    print(f"  Is 3-Colorable (Verified): {verify_3_colorability_with_sat(g_3_colorable)}")

    # --- Run Simulations ---
    print("\n--- Running Simulation for Planted 3-Colorable Graph ---")
    points1 = run_rewiring_simulation_2D(g_3_colorable, SIMULATION_STEPS)
    
    print("\n--- Running Simulation for Grötzsch Graph ---")
    points2 = run_rewiring_simulation_2D(g_grotzsch, SIMULATION_STEPS)

    # --- Plot Results ---
    print("\n--- Plotting Results ---")
    plot_state_space(points1, points2, 
                     'Planted 3-Colorable Graph', 
                     'Grötzsch Graph (4-Chromatic)')

if __name__ == '__main__':
    main()
