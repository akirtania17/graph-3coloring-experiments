import networkx as nx
import numpy as np
import random
from tqdm import tqdm
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh
import multiprocessing as mp
import time
import matplotlib.pyplot as plt

def create_base_graph(n, k):
    """Creates a base k-colorable graph with a planted K_k core."""
    if n < k: return None, None, None
    colors = [random.randint(0, k - 1) for _ in range(n)]
    if len(set(colors)) < k:
        return create_base_graph(n, k)

    G = nx.Graph()
    G.add_nodes_from(range(n))
    
    nodes_by_color = {c: [i for i, color in enumerate(colors) if color == c] for c in range(k)}
    core_nodes = [nodes_by_color[c][0] for c in range(k)]
    for i in range(k):
        for j in range(i + 1, k):
            G.add_edge(core_nodes[i], core_nodes[j])
            
    return G, colors

def calculate_failure_rate(params):
    """
    For a fixed n and a fixed number of extra edges m, calculates the failure rate.
    """
    n, m, k, trials = params
    failure_count = 0

    for _ in range(trials):
        G_base, colors = create_base_graph(n, k)
        if G_base is None: continue
        
        possible_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if colors[i] != colors[j] and not G_base.has_edge(i, j):
                    possible_edges.append((i, j))
        
        # Create a new graph for this trial to keep the base graph clean
        G = G_base.copy()
        
        # If m is more than what's possible, just add all of them
        edges_to_add = random.sample(possible_edges, min(m, len(possible_edges)))
        G.add_edges_from(edges_to_add)

        if not nx.is_connected(G): continue

        try:
            A_sparse = nx.adjacency_matrix(G)
            degrees = [val for (node, val) in G.degree()]
            D_sparse = diags(degrees)
            Q_sparse = D_sparse + A_sparse
            eigenvalues = eigsh(Q_sparse, k=k, which='SM', return_eigenvectors=False)
            
            if eigenvalues[k-1] > (k - 1.0):
                failure_count += 1
        except:
            continue
            
    return (m, (failure_count / trials) * 100)

def main():
    """Sets up and runs the edge-centric simulation."""
    # --- SIMULATION_PARAMETERS ---
    N_VAL = 20  # A single, fixed number of nodes to analyze
    K_VAL = 3   # Focusing on 3-coloring
    TRIALS = 10 # As requested
    # ---------------------------

    # Determine the max number of edges to test
    _G_temp, _colors_temp = create_base_graph(N_VAL, K_VAL)
    _counts = [_colors_temp.count(c) for c in range(K_VAL)]
    max_possible_inter_color_edges = sum(_counts[i] * _counts[j] for i in range(K_VAL) for j in range(i + 1, K_VAL))
    
    # Use a step to make the simulation runnable. For a full run, set EDGE_STEP to 1.
    EDGE_STEP = max(1, max_possible_inter_color_edges // 100) 
    
    params_list = [(N_VAL, m, K_VAL, TRIALS) for m in range(0, max_possible_inter_color_edges, EDGE_STEP)]
    
    num_cores = mp.cpu_count()
    print(f"Starting simulation for n={N_VAL} on {num_cores} CPU cores...")

    with mp.Pool(processes=num_cores) as pool:
        results = list(tqdm(pool.imap(calculate_failure_rate, params_list), total=len(params_list)))
    
    print("\n--- Simulation Complete ---")
    
    results.sort() # Sort results by number of added edges
    m_values = [r[0] for r in results]
    failure_rates = [r[1] for r in results]

    # --- Plotting ---
    plt.figure(figsize=(12, 8))
    plt.plot(m_values, failure_rates, marker='o', linestyle='-', markersize=4)
    plt.title(f'Failure Rate vs. Number of Added Edges for n={N_VAL}, k={K_VAL}', fontsize=16)
    plt.xlabel('Number of Random Edges Added', fontsize=12)
    plt.ylabel('Failure Rate (%)', fontsize=12)
    plt.grid(True)
    plt.ylim(-5, 105) # y-axis from -5% to 105%
    
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    plot_filename = f"failure_rate_curve_{N_VAL}_{timestamp}.png"
    plt.savefig(plot_filename, dpi=150)
    print(f"\n📈 Failure rate curve plot saved to: {plot_filename}")

if __name__ == '__main__':
    main()