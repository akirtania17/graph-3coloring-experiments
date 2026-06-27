import networkx as nx
import numpy as np

def calculate_adjacency_eigenvalues(G):
    """
    Calculates and returns the eigenvalues of the adjacency matrix of a graph.

    Args:
        G (nx.Graph): A NetworkX graph object.

    Returns:
        np.ndarray: An array of the eigenvalues, sorted in descending order.
    """
    # Get the adjacency matrix as a SciPy sparse matrix
    A_sparse = nx.adjacency_matrix(G)
    
    # Convert the sparse matrix to a dense NumPy array for eigenvalue calculation
    A_dense = A_sparse.toarray()
    
    # Calculate the eigenvalues. Since the adjacency matrix of an undirected
    # graph is symmetric, we can use the more efficient eigvalsh function.
    eigenvalues = np.linalg.eigvalsh(A_dense)
    
    # Sort the eigenvalues in descending order for easier analysis
    return np.sort(eigenvalues)[::-1]

def main():
    """
    Main function to create the graph, calculate eigenvalues, and print the results.
    """
    # Create the Mycielski graph of order 7
    # Note: mycielski_graph(k) has chromatic number k. So mycielski_graph(7) has chi=7.
    # The number of vertices is 3 * 2^(k-2) - 1, which is 3 * 2^5 - 1 = 95 for k=7.
    G = nx.mycielski_graph(8)
    
    print(f"Analyzing nx.mycielski_graph(7)...")
    print(f"Number of vertices: {G.number_of_nodes()}")
    print(f"Number of edges: {G.number_of_edges()}")
    
    # Calculate the eigenvalues
    eigenvalues = calculate_adjacency_eigenvalues(G)
    
    print("\n--- Eigenvalues of the Adjacency Matrix ---")
    
    # Print the largest (spectral radius) and smallest eigenvalues
    print(f"\nLargest eigenvalue (λ_max): {eigenvalues[0]:.4f}")
    print(f"Smallest eigenvalue (λ_min): {eigenvalues[-1]:.4f}")
    
    # Print all eigenvalues, formatted for readability
    print("\nFull spectrum (rounded to 4 decimal places):")
    # Use np.printoptions for clean formatting of the array
    with np.printoptions(precision=4, suppress=True, linewidth=100):
        print(eigenvalues)

if __name__ == "__main__":
    main()
