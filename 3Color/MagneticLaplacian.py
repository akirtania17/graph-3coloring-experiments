import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import pycosat

def verify_k_colorability_with_sat(G, k):
    """
    Uses the pycosat SAT solver to formally verify if a graph is k-colorable.
    """
    # Create a mapping from (vertex, color) to a unique integer variable
    var = lambda i, c: i * k + c + 1
    
    clauses = []
    
    # --- Add clauses to the SAT solver ---
    for i in G.nodes():
        # 1. Each vertex must have at least one color from 0 to k-1.
        clauses.append([var(i, c) for c in range(k)])
        
        # 2. Each vertex cannot have more than one color.
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append([-var(i, c1), -var(i, c2)])

    for u, v in G.edges():
        # 3. For each edge, connected vertices cannot have the same color.
        for c in range(k):
            clauses.append([-var(u, c), -var(v, c)])
        
    # Solve the formula
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def generate_non_3_colorable_non_bipartite_graph(n, m):
    """
    Generates a random, CONNECTED, non-bipartite, and non-3-colorable graph
    with a specific number of edges.
    """
    max_attempts = 1000
    for _ in range(max_attempts):
        # Use gnm_random_graph to create a graph with exactly n nodes and m edges
        G = nx.gnm_random_graph(n, m)
        
        # --- Verification Checks ---
        if (nx.is_connected(G) and 
            not nx.is_bipartite(G) and
            not verify_k_colorability_with_sat(G, 3)):
            
            # If all conditions are met, the graph is valid
            return G
            
    return None

def calculate_magnetic_laplacian_spectrum_flow(G, alpha_range):
    """
    Calculates the smallest eigenvalue of the Magnetic Laplacian for a range of flux values.
    """
    n = G.number_of_nodes()
    oriented_G = G.to_directed()
    min_eigenvalues = []

    for alpha in tqdm(alpha_range, desc="Calculating Spectrum Flow"):
        D = np.diag([d for _, d in G.degree()])
        A_mag = np.zeros((n, n), dtype=complex)
        for u, v in oriented_G.edges():
            A_mag[u, v] = np.exp(1j * alpha)
            A_mag[v, u] = np.conj(A_mag[u, v])
        L_mag = D - A_mag
        eigenvalues = np.linalg.eigvalsh(L_mag)
        min_eigenvalues.append(np.min(eigenvalues))
        
    return np.array(min_eigenvalues)

def plot_graphs_and_spectra(g1, g2, alpha_range, flow1, flow2):
    """
    Plots the two graphs and their spectral flows for comparison.
    """
    fig = plt.figure(figsize=(18, 6))
    plt.style.use('seaborn-v0_8-whitegrid')

    # --- Plot Graph 1 ---
    ax1 = fig.add_subplot(1, 3, 1)
    pos1 = nx.spring_layout(g1, seed=42)
    nx.draw(g1, pos1, with_labels=True, node_color='skyblue', ax=ax1)
    ax1.set_title(f'Graph 1 (n={g1.number_of_nodes()}, m={g1.number_of_edges()})')

    # --- Plot Graph 2 ---
    ax2 = fig.add_subplot(1, 3, 2)
    pos2 = nx.spring_layout(g2, seed=43)
    nx.draw(g2, pos2, with_labels=True, node_color='skyblue', ax=ax2)
    ax2.set_title(f'Graph 2 (n={g2.number_of_nodes()}, m={g2.number_of_edges()})')

    # --- Plot Spectra ---
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.plot(alpha_range, flow1, label='Non-3-Colorable Graph 1', color='firebrick', linewidth=2)
    ax3.plot(alpha_range, flow2, label='Non-3-Colorable Graph 2', color='darkorange', linestyle='--', linewidth=2)
    ax3.set_title(r'Magnetic Laplacian: $\lambda_{min}$ vs. Flux $\alpha$')
    ax3.set_xlabel(r'Magnetic Flux ($\alpha$)')
    ax3.set_ylabel(r'Smallest Eigenvalue ($\lambda_{min}$)')
    ax3.legend()
    ax3.set_xticks(
        [0, np.pi/2, np.pi, 3*np.pi/2, 2*np.pi],
        ['0', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$']
    )
    ax3.set_xlim(0, 2 * np.pi)
    ax3.set_ylim(bottom=-0.1)

    plt.tight_layout()
    plt.show()

def main():
    """
    Main function to run the analysis.
    """
    # --- PARAMETERS ---
    N_VAL = 20
    M_VAL = 40 # Target number of edges
    ALPHA_STEPS = 200
    # ------------------

    print("--- Generating Graphs ---")
    g1 = generate_non_3_colorable_non_bipartite_graph(N_VAL, M_VAL)
    g2 = generate_non_3_colorable_non_bipartite_graph(N_VAL, M_VAL)

    if g1 is None or g2 is None:
        print("Failed to generate valid graphs with the specified parameters. Try increasing m or n.")
        return

    print("\n--- Formal Verification using SAT Solver ---")
    is_3_colorable_1 = verify_k_colorability_with_sat(g1, 3)
    print(f"  >> Graph 1 is 3-Colorable: {is_3_colorable_1}")
    
    is_3_colorable_2 = verify_k_colorability_with_sat(g2, 3)
    print(f"  >> Graph 2 is 3-Colorable: {is_3_colorable_2}")

    alpha_range = np.linspace(0, 2 * np.pi, ALPHA_STEPS)

    print("\n--- Analyzing Graph 1 ---")
    flow1 = calculate_magnetic_laplacian_spectrum_flow(g1, alpha_range)
    
    print("\n--- Analyzing Graph 2 ---")
    flow2 = calculate_magnetic_laplacian_spectrum_flow(g2, alpha_range)

    print("\n--- Plotting Results ---")
    plot_graphs_and_spectra(g1, g2, alpha_range, flow1, flow2)


if __name__ == '__main__':
    main()
