import numpy as np
import networkx as nx

def get_eigenvalues(graph):
    """Calculates the eigenvalues of the graph's adjacency matrix."""
    matrix = np.array(nx.to_numpy_array(graph), dtype=np.float64)
    eigenvalues = np.linalg.eigvals(matrix)
    return eigenvalues

# --- Main Execution ---
if __name__ == "__main__":
    # Adjacency list for the counterexample graph:
    # A 4-clique (vertices 0-3) is connected to a 7-cycle (vertices 4-10)
    # by a single edge between vertex 3 and vertex 4.
    graph_adj_list = {
        0: [1, 2, 3],
        1: [0, 2, 3],
        2: [0, 1, 3],
        3: [0, 1, 2, 4],  # Bridge vertex from K4
        4: [3, 5, 10],   # Bridge vertex from C7
        5: [4, 6],
        6: [5, 7],
        7: [6, 8],
        8: [7, 9],
        9: [8, 10],
        10: [9, 4]
    }

    # Create the graph from the adjacency list
    G = nx.from_dict_of_lists(graph_adj_list)

    # Calculate the eigenvalues
    calculated_eigenvalues = get_eigenvalues(G)
    
    # Sort the results
    calculated_eigenvalues.sort()

    print("Numerically Calculated Eigenvalues (at high precision):")
    # The .real part is taken to discard negligible imaginary parts
    # The 'f' format prints the full floating point number
    for val in calculated_eigenvalues:
        print(f"{val.real: .16f}")