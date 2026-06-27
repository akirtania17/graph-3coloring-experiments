import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import pycosat

def verify_3_colorability_with_sat(G):
    """
    Uses the pycosat SAT solver to formally verify if a graph is 3-colorable.
    """
    # Create a mapping from (vertex, color) to a unique integer variable
    var = lambda i, c: i * 3 + c + 1
    
    clauses = []
    
    # --- Add clauses to the SAT solver ---
    for i in G.nodes():
        # 1. Each vertex must have at least one color.
        clauses.append([var(i, 0), var(i, 1), var(i, 2)])
        
        # 2. Each vertex cannot have more than one color.
        clauses.append([-var(i, 0), -var(i, 1)])
        clauses.append([-var(i, 0), -var(i, 2)])
        clauses.append([-var(i, 1), -var(i, 2)])

    for u, v in G.edges():
        # 3. For each edge, connected vertices cannot have the same color.
        clauses.append([-var(u, 0), -var(v, 0)])
        clauses.append([-var(u, 1), -var(v, 1)])
        clauses.append([-var(u, 2), -var(v, 2)])
        
    # Solve the formula
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def generate_planted_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-bipartite graph by planting a
    guaranteed 3-coloring.
    """
    print(f"Attempting to generate a 3-colorable graph with n={n}, p={p}...")
    max_attempts = 1000
    for i in range(max_attempts):
        # 1. Pre-color the nodes by assigning them to one of three partitions.
        # This ensures the graph is guaranteed to be 3-colorable by construction.
        partitions = [[] for _ in range(3)]
        colors = {}
        for node_idx in range(n):
            color = random.randint(0, 2)
            partitions[color].append(node_idx)
            colors[node_idx] = color
            
        # Ensure all three color classes are used, otherwise it might be 2-colorable
        if any(len(part) == 0 for part in partitions):
            continue

        G = nx.Graph()
        G.add_nodes_from(range(n))

        # 2. Add edges that abide by the rules of 3-coloring.
        # An edge is only added between nodes of different colors.
        for u in range(n):
            for v in range(u + 1, n):
                if colors[u] != colors[v]:
                    if random.random() < p:
                        G.add_edge(u, v)
        
        # 3. Ensure the graph is connected and non-bipartite by regeneration.
        if nx.is_connected(G) and not nx.is_bipartite(G):
            print(f"Success! Found a valid graph on attempt {i+1}.")
            return G
            
    return None

def generate_non_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-3-colorable graph by using a
    SAT solver to verify its properties.
    """
    print(f"Attempting to generate a non-3-colorable graph with n={n}, p={p}...")
    max_attempts = 1000
    for i in range(max_attempts):
        # Generate a standard random graph
        G = nx.gnp_random_graph(n, p)
        
        # Check if it meets our criteria: connected and not 3-colorable
        if nx.is_connected(G) and not verify_3_colorability_with_sat(G):
            print(f"Success! Found a valid non-3-colorable graph on attempt {i+1}.")
            return G
            
    return None

def calculate_interpolation_spectra(G, t_range):
    """
    Calculates the full spectrum of the matrix M(t) that interpolates
    between the Normalized Laplacian and the Signless Laplacian.
    M(t) = (1-t) * L_norm + t * L_signless
    """
    print(f"Calculating interpolated spectra for graph with {G.number_of_nodes()} nodes...")
    n = G.number_of_nodes()
    A = nx.to_numpy_array(G)
    D = np.diag([d for _, d in G.degree()])
    
    # Handle division by zero for isolated nodes (though graphs are connected)
    D_inv_sqrt = np.diag([1/np.sqrt(d) if d > 0 else 0 for _, d in G.degree()])
    
    # Define the two endpoint matrices
    L_norm = np.identity(n) - D_inv_sqrt @ A @ D_inv_sqrt
    L_signless = D + A
    
    all_spectra = []
    for t in tqdm(t_range, desc="Calculating Spectra"):
        M_t = (1 - t) * L_norm + t * L_signless
        eigenvalues = np.linalg.eigvalsh(M_t)
        all_spectra.append(eigenvalues)
        
    return np.array(all_spectra)

def plot_eigenvalue_flow(t_range, spectra1, spectra2, label1, label2):
    """
    Plots the full eigenvalue flow for two different graphs.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7), sharey=True)
    
    # Plot for Graph 1
    spectra1_T = spectra1.T
    for i in range(len(spectra1_T)):
        ax1.plot(t_range, spectra1_T[i], color='royalblue', alpha=0.6)
    ax1.set_title(f"Eigenvalue Flow for {label1}", fontsize=14)
    ax1.set_xlabel("Interpolation Parameter (t)", fontsize=12)
    ax1.set_ylabel("Eigenvalue", fontsize=12)
    ax1.grid(True)
    ax1.axvline(x=0.5, color='gray', linestyle=':', label='t=0.5')
    ax1.legend()

    # Plot for Graph 2
    spectra2_T = spectra2.T
    for i in range(len(spectra2_T)):
        ax2.plot(t_range, spectra2_T[i], color='firebrick', alpha=0.6)
    ax2.set_title(f"Eigenvalue Flow for {label2}", fontsize=14)
    ax2.set_xlabel("Interpolation Parameter (t)", fontsize=12)
    ax2.grid(True)
    ax2.axvline(x=0.5, color='gray', linestyle=':', label='t=0.5')
    ax2.legend()
    
    fig.suptitle("Eigenvalue Flow from Normalized Laplacian (t=0) to Signless Laplacian (t=1)", fontsize=16)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

def main():
    """
    Main function to run the Laplacian interpolation analysis.
    """
    # --- PARAMETERS ---
    N_VAL = 10
    P_VAL = 0.5
    T_STEPS = 100
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable = generate_planted_3_colorable_graph(N_VAL, P_VAL)
    g_non_3_colorable = generate_non_3_colorable_graph(N_VAL, P_VAL)

    if g_3_colorable is None or g_non_3_colorable is None:
        print("Failed to generate valid graphs. Try different parameters.")
        return

    t_range = np.linspace(0, 1, T_STEPS)

    # --- Calculate Spectra ---
    spectra1 = calculate_interpolation_spectra(g_3_colorable, t_range)
    spectra2 = calculate_interpolation_spectra(g_non_3_colorable, t_range)

    # --- Plot Results ---
    print("\n--- Plotting Eigenvalue Flow ---")
    plot_eigenvalue_flow(t_range, spectra1, spectra2, 
                         "3-Colorable Graph", "Non-3-Colorable Graph")

if __name__ == '__main__':
    main()
