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
    if n < k: return None, None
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

def calculate_failure_rates(params):
    """
    For a fixed n and m, calculates the failure rates for BOTH spectral tests.
    """
    n, m, k, trials = params
    failure_count_1_lap = 0
    failure_count_norm_lap = 0

    for _ in range(trials):
        G_base, colors = create_base_graph(n, k)
        if G_base is None: continue
        
        possible_edges = []
        for i in range(n):
            for j in range(i + 1, n):
                if colors[i] != colors[j] and not G_base.has_edge(i, j):
                    possible_edges.append((i, j))
        
        G = G_base.copy()
        edges_to_add = random.sample(possible_edges, min(m, len(possible_edges)))
        G.add_edges_from(edges_to_add)

        if not nx.is_connected(G): continue

        try:
            # --- Test 1: 1-Laplacian Condition ---
            A_sparse = nx.adjacency_matrix(G)
            degrees = [val for (node, val) in G.degree()]
            D_sparse = diags(degrees)
            Q_sparse = D_sparse + A_sparse
            
            # Use eigsh for efficiency as we only need the 3rd eigenvalue
            eigs_1_lap = eigsh(Q_sparse, k=k, which='SM', return_eigenvectors=False)
            if eigs_1_lap[k-1] > (k - 1.0):
                failure_count_1_lap += 1

            # --- Test 2: Normalized Laplacian Condition ---
            # Use the dense matrix method as we need the full spectrum
            L_norm = nx.normalized_laplacian_matrix(G).toarray()
            eigs_norm_lap = np.linalg.eigvalsh(L_norm)
            
            num_eigs_gt_1 = np.sum(eigs_norm_lap > 1.0 - 1e-9)
            if num_eigs_gt_1 > (k - 1):
                failure_count_norm_lap += 1
        except:
            continue
            
    rate_1_lap = (failure_count_1_lap / trials) * 100
    rate_norm_lap = (failure_count_norm_lap / trials) * 100
    
    return (m, rate_1_lap, rate_norm_lap)

def main():
    """Sets up and runs the comparative simulation."""
    # --- SIMULATION_PARAMETERS ---
    N_VAL = 100
    K_VAL = 3
    TRIALS = 100
    # ---------------------------

    _G_temp, _colors_temp = create_base_graph(N_VAL, K_VAL)
    _counts = [_colors_temp.count(c) for c in range(K_VAL)]
    max_possible_inter_color_edges = sum(_counts[i] * _counts[j] for i in range(K_VAL) for j in range(i + 1, K_VAL))
    
    EDGE_STEP = max(1, max_possible_inter_color_edges // 100)
    
    params_list = [(N_VAL, m, K_VAL, TRIALS) for m in range(0, max_possible_inter_color_edges, EDGE_STEP)]
    
    num_cores = mp.cpu_count()
    print(f"Starting comparative simulation for n={N_VAL} on {num_cores} CPU cores...")

    with mp.Pool(processes=num_cores) as pool:
        results = list(tqdm(pool.imap(calculate_failure_rates, params_list), total=len(params_list)))
    
    print("\n--- Simulation Complete ---")
    
    results.sort()
    m_values = [r[0] for r in results]
    failure_rates_1_lap = [r[1] for r in results]
    failure_rates_norm_lap = [r[2] for r in results]

    # --- Plotting ---
    plt.figure(figsize=(12, 8))
    
    plt.plot(m_values, failure_rates_1_lap, marker='o', linestyle='-', markersize=4, label='1-Laplacian Test (μ₃ > 2)')
    plt.plot(m_values, failure_rates_norm_lap, marker='x', linestyle='--', markersize=4, label='Normalized Laplacian Test (#eigs > 1 > 2)')
    
    plt.title(f'Comparison of Spectral Test Failure Rates for n={N_VAL}', fontsize=16)
    plt.xlabel('Number of Random Edges Added', fontsize=12)
    plt.ylabel('Failure Rate (%)', fontsize=12)
    plt.grid(True)
    plt.legend()
    plt.ylim(-5, 105)
    
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    plot_filename = f"failure_rate_comparison_{N_VAL}_{timestamp}.png"
    plt.savefig(plot_filename, dpi=150)
    print(f"\n📈 Comparison plot saved to: {plot_filename}")

if __name__ == '__main__':
    main()