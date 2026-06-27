import networkx as nx
import numpy as np
import random
from scipy.sparse import diags, identity
import time
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

def generate_planted_3_colorable_graph(n, p, verbose=True):
    """
    Generates a random graph with a planted 3-coloring that is
    guaranteed to be connected.

    Args:
        n (int): The number of vertices.
        p (float): The probability of creating an edge between nodes of
                   different colors.
        verbose (bool): If True, prints status messages.

    Returns:
        networkx.Graph: A connected, 3-colorable graph, or None if generation fails.
    """
    if verbose:
        print(f"Attempting to generate a connected, planted 3-colorable graph (n={n}, p={p})...")
    
    max_attempts = 50 # Reduced attempts for faster simulation runs
    for attempt in range(max_attempts):
        partitions = [[] for _ in range(3)]
        for i in range(n):
            partitions[random.randint(0, 2)].append(i)

        if any(len(part) == 0 for part in partitions):
            continue

        G = nx.Graph()
        G.add_nodes_from(range(n))

        for i in range(n):
            for j in range(i + 1, n):
                color_i, color_j = -1, -1
                for color_index in range(3):
                    if i in partitions[color_index]: color_i = color_index
                    if j in partitions[color_index]: color_j = color_index
                
                if color_i != color_j and random.random() < p:
                    G.add_edge(i, j)

        if nx.is_connected(G):
            if verbose:
                print(f"Successfully generated a valid graph on attempt {attempt + 1}.")
            return G

    if verbose:
        print(f"Error: Could not generate a connected graph after {max_attempts} attempts.")
    return None


def calculate_spectral_entropy(G):
    """
    Calculates the Von Neumann (spectral) entropy of the graph from the
    eigenvalues of the normalized Laplacian (c=0.5).
    """
    n = G.number_of_nodes()
    try:
        A_sparse = nx.adjacency_matrix(G)
        degrees = np.array([val for (node, val) in G.degree()])
        degrees[degrees == 0] = 1

        D_inv_sqrt = diags(np.power(degrees, -0.5))
        L_norm = identity(n) - D_inv_sqrt @ A_sparse @ D_inv_sqrt
        eigenvalues = np.linalg.eigvalsh(L_norm.toarray())

        non_zero_eigenvalues = eigenvalues[eigenvalues > 1e-9]
        if len(non_zero_eigenvalues) == 0:
            return 0.0

        trace = np.sum(non_zero_eigenvalues)
        if trace == 0: return 0.0
        
        normalized_eigenvalues = non_zero_eigenvalues / trace
        entropy = -np.sum(normalized_eigenvalues * np.log(normalized_eigenvalues))
        return entropy

    except Exception:
        return np.nan


def plot_entropy_heatmap(results_df):
    """
    Plots a heatmap of spectral entropy vs. n and p.
    """
    print("\nGenerating heatmap...")
    if results_df.empty:
        print("No results to plot.")
        return

    try:
        heatmap_data = results_df.pivot(index='p', columns='n', values='entropy')
        
        fig, ax = plt.subplots(figsize=(18, 10))
        im = ax.imshow(heatmap_data, cmap='viridis', aspect='auto', origin='lower',
                       extent=[heatmap_data.columns.min(), heatmap_data.columns.max(),
                               heatmap_data.index.min(), heatmap_data.index.max()])

        # Create colorbar
        cbar = ax.figure.colorbar(im, ax=ax)
        cbar.ax.set_ylabel("Spectral Entropy", rotation=-90, va="bottom", fontsize=12)

        # Set labels and title
        ax.set_title("Spectral Entropy of 3-Colorable Graphs vs. Size and Density", fontsize=16)
        ax.set_xlabel("Number of Vertices (n)", fontsize=12)
        ax.set_ylabel("Edge Probability (p)", fontsize=12)

        timestamp = time.strftime('%Y%m%d-%H%M%S')
        plot_filename = f"entropy_heatmap_{timestamp}.png"
        plt.savefig(plot_filename, dpi=150)
        print(f"📊 Heatmap saved to: {plot_filename}")

    except Exception as e:
        print(f"Could not generate heatmap. Error: {e}")


def main():
    """
    Main function to run the simulation and generate a heatmap.
    """
    # --- SIMULATION PARAMETERS ---
    N_RANGE = range(3, 104, 1)
    P_RANGE = np.arange(0.0, 1.05, 0.05)
    # ---------------------------

    results = []
    total_iterations = len(N_RANGE) * len(P_RANGE)
    
    print("Starting simulation...")
    with tqdm(total=total_iterations, desc="Simulating Entropy") as pbar:
        for n in N_RANGE:
            for p in P_RANGE:
                G = generate_planted_3_colorable_graph(n, p, verbose=False)
                if G:
                    entropy = calculate_spectral_entropy(G)
                    results.append({'n': n, 'p': p, 'entropy': entropy})
                else:
                    results.append({'n': n, 'p': p, 'entropy': np.nan})
                pbar.update(1)

    # Convert results to a pandas DataFrame for easier plotting
    results_df = pd.DataFrame(results)
    
    # Plot the results as a heatmap
    plot_entropy_heatmap(results_df)


if __name__ == '__main__':
    main()
