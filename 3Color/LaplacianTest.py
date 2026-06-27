import networkx as nx
import numpy as np
import random

def generate_graph(n, p):
    """
    Constructs a connected, non-bipartite, 3-colorable graph.

    This function ensures the graph is non-bipartite by regenerating
    if a bipartite graph is accidentally created.

    Args:
        n (int): The number of vertices.
        p (float): The probability of an edge between valid nodes.

    Returns:
        A networkx Graph object with the desired properties.
    """
    while True:
        # Keep trying until a valid graph is made
        if n < 3: return None
        
        # 1. Assign a "hidden" color (0, 1, or 2) to each node.
        colors = [random.randint(0, 2) for _ in range(n)]
        G = nx.Graph()
        G.add_nodes_from(range(n))

        # 2. Add edges based on probability `p`, respecting the 3-coloring.
        for i in range(n):
            for j in range(i + 1, n):
                if colors[i] != colors[j]:
                    if random.random() < p:
                        G.add_edge(i, j)

        # 3. Ensure connectivity.
        if not nx.is_connected(G):
            components = list(nx.connected_components(G))
            # Connect the components
            for i in range(len(components) - 1):
                u = random.choice(list(components[i]))
                v = random.choice(list(components[i+1]))
                # Ensure the connecting edge also respects 3-coloring
                if colors[u] != colors[v]:
                    G.add_edge(u, v)
        
        # 4. Final check: ensure graph is connected and non-bipartite.
        # If it's bipartite (a rare but possible outcome), the loop will repeat.
        if nx.is_connected(G) and not nx.is_bipartite(G):
            return G

def find_first_spectral_k(G):
    """
    Calculates the 1-Laplacian spectrum and finds the first k >= 3
    such that eigenvalue_k <= k-1.

    Args:
        G (nx.Graph): The input graph.

    Returns:
        int or None: The first value k that satisfies the condition, or None.
    """
    n = G.number_of_nodes()
    if n < 3:
        return None
        
    # --- FIXED CODE ---
    # Manually calculate the 1-Laplacian (Q = D + A) for compatibility.
    A = nx.to_numpy_array(G)
    degrees = [val for (node, val) in G.degree()]
    D = np.diag(degrees)
    Q = D + A
    
    # Calculate the full spectrum and sort it
    spectrum = np.linalg.eigvalsh(Q)
    
    # Iterate from k=3 up to n
    # Note: The k-th eigenvalue corresponds to spectrum[k-1] due to 0-indexing
    for k in range(3, n + 1):
        eigenvalue_k = spectrum[k-1]
        
        print(f"Checking k={k}: Is eigenvalue_{k} ({eigenvalue_k:.2f}) <= {k-1}? ", end="")
        
        if eigenvalue_k <= (k - 1):
            print("Yes.")
            return k # Found the first k, return it
        else:
            print("No.")
            
    return None # No such k was found

def main():
    """
    Main function to generate a graph and find the spectral k.
    """
    # --- Parameters ---
    NUM_VERTICES = 100
    EDGE_PROBABILITY = 0.9

    print("Generating a random, connected, non-bipartite, 3-colorable graph...")
    G = generate_graph(NUM_VERTICES, EDGE_PROBABILITY)
    
    if G is None:
        print("Could not generate a valid graph.")
        return

    print("\n--- Graph Properties ---")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    
    # --- Analysis ---
    print("\n--- Iterative Spectral Test ---")
    first_k = find_first_spectral_k(G)
    
    print("\n--- Conclusion ---")
    if first_k is not None:
        print(f"✅ The first value `k` that satisfies the condition is: {first_k}")
        print(f"   (This suggests the graph is {first_k}-colorable, which is consistent since it was built to be 3-colorable)")
    else:
        print("❌ No `k` was found that satisfies the condition `eigenvalue_k <= k-1` in the range [3, n].")


if __name__ == '__main__':
    main()
