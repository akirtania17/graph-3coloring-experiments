import networkx as nx
import numpy as np
import random
from scipy.sparse import diags
import time
import matplotlib.pyplot as plt
import math

def generate_graph(n, p, k=3):
    """
    Generates a single random graph that is guaranteed to be connected,
    non-bipartite, and k-colorable.
    """
    print("Attempting to generate a valid graph...")
    attempts = 0
    while attempts < 100: # Add a limit to prevent infinite loops
        colors = [random.randint(0, k - 1) for _ in range(n)]
        if len(set(colors)) < k:
            attempts += 1
            continue

        G = nx.Graph()
        G.add_nodes_from(range(n))

        for i in range(n):
            for j in range(i + 1, n):
                if colors[i] != colors[j]:
                    if random.random() < p:
                        G.add_edge(i, j)
        
        if nx.is_connected(G) and not nx.is_bipartite(G):
            print("Successfully generated a valid graph.")
            return G
        attempts += 1
        
    print("Error: Could not generate a valid graph after 100 attempts. Try different n or p.")
    return None


def calculate_spectra_over_c(G, c_range):
    """
    Calculates the full spectrum of L(c) for each c in a given range.
    """
    n = G.number_of_nodes()
    all_spectra = []
    print("\nCalculating spectrum for each value of 'c'...")

    for c in c_range:
        try:
            A_sparse = nx.adjacency_matrix(G)
            degrees = np.array([val for (node, val) in G.degree()])
            degrees[degrees == 0] = 1
            
            D_inv_c = diags(np.power(degrees, -c))
            M_c = D_inv_c @ A_sparse @ D_inv_c
            
            I = diags(np.ones(n))
            L_c = I - M_c
            
            spectrum = np.linalg.eigvalsh(L_c.toarray())
            all_spectra.append(spectrum)

        except Exception as e:
            print(f"\nCould not analyze for c = {c}. Error: {e}")
            all_spectra.append([np.nan] * n) # Append NaNs on failure

    return np.array(all_spectra)


def plot_eigenvalue_flow(c_range, spectra):
    """
    Plots the change of every eigenvalue as a function of c.
    """
    print("\nGenerating plot...")
    plt.figure(figsize=(14, 9))
    
    # Transpose the spectra so each row corresponds to one eigenvalue's flow
    spectra_T = spectra.T
    
    # Plot the flow for every eigenvalue without individual labels
    for i in range(len(spectra_T)):
        plt.plot(c_range, spectra_T[i], alpha=0.7)

    plt.title('Full Eigenvalue Spectrum Flow vs. Normalization Parameter "c"', fontsize=16)
    plt.xlabel('Normalization Parameter (c)', fontsize=12)
    plt.ylabel('Eigenvalue Magnitude', fontsize=12)
    plt.grid(True)
    
    timestamp = time.strftime('%Y%m%d-%H%M%S')
    plot_filename = f"eigenvalue_flow_full_{timestamp}.png"
    plt.savefig(plot_filename, dpi=150)
    print(f"📈 Eigenvalue flow plot saved to: {plot_filename}")


def main():
    """
    Generates a single graph and plots its eigenvalue flow.
    """
    # --- SIMULATION_PARAMETERS ---
    N_VAL = 100
    P_VAL = 0.2
    # Use a fine-grained range for c
    C_RANGE = np.arange(0.0,1.01,0.01)
    # ---------------------------

    G = generate_graph(N_VAL, P_VAL)
    if G is None:
        return

    print("\n--- Graph Properties ---")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")

    # Calculate all spectra
    all_spectra = calculate_spectra_over_c(G, C_RANGE)
    
    # Plot the results
    plot_eigenvalue_flow(C_RANGE, all_spectra)


if __name__ == '__main__':
    main()
