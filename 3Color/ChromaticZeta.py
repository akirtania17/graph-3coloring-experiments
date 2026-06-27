import numpy as np

def analyze_graph_spectrum(num_vertices, edges):
    """
    Constructs the Laplacian matrix for a graph, calculates its eigenvalues,
    and formulates the corresponding spectral zeta function.
    """
    # 1. Construct the Laplacian Matrix
    laplacian = np.zeros((num_vertices, num_vertices))
    for u, v in edges:
        laplacian[u, v] = -1
        laplacian[v, u] = -1
        laplacian[u, u] += 1
        laplacian[v, v] += 1

    # 2. Calculate the Eigenvalues
    # Use eigvalsh for symmetric matrices; it's faster and more stable.
    eigenvalues = np.linalg.eigvalsh(laplacian)
    
    # 3. Formulate the Zeta Function
    # Filter out the zero eigenvalue and round for clean results
    non_zero_eigenvalues = np.round(eigenvalues[eigenvalues > 1e-9], 5)
    
    # Count the occurrences of each unique eigenvalue
    unique_vals, counts = np.unique(non_zero_eigenvalues, return_counts=True)
    
    zeta_terms = []
    for val, count in zip(unique_vals, counts):
        zeta_terms.append(f"({count} / {val}^s)")
    
    zeta_function_str = " + ".join(zeta_terms)
    
    print(f"Non-zero Laplacian Eigenvalues:\n{non_zero_eigenvalues}")
    print(f"\nSpectral Zeta Function, ζ_G(s):\n{zeta_function_str}")


# --- Main execution block to run the test ---
if __name__ == "__main__":
    
    # Define the Petersen Graph (10 vertices, 15 edges)
    petersen_graph_vertices = 10
    petersen_graph_edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (4, 0),  # Outer pentagon
        (5, 7), (7, 9), (9, 6), (6, 8), (8, 5),  # Inner star
        (0, 5), (1, 6), (2, 7), (3, 8), (4, 9)   # Spokes
    ]
    
    print("--- Analyzing the Spectrum of the Petersen Graph ---")
    analyze_graph_spectrum(petersen_graph_vertices, petersen_graph_edges)