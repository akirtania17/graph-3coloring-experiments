import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
import gudhi as gd
from tqdm import tqdm

def generate_planted_3_colorable_graph(n, m):
    """
    Generates a random, CONNECTED, non-bipartite graph with a planted 
    3-coloring and a specific number of edges.
    """
    print(f"Attempting to generate a 3-colorable graph with n={n}, m={m}...")
    max_attempts = 1000
    for i in range(max_attempts):
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        partitions = [[] for _ in range(3)]
        for node_idx in range(n):
            partitions[random.randint(0, 2)].append(node_idx)

        if any(len(part) == 0 for part in partitions):
            continue
        
        possible_edges = []
        for u in range(n):
            for v in range(u + 1, n):
                color_u, color_v = -1, -1
                for color_index in range(3):
                    if u in partitions[color_index]: color_u = color_index
                    if v in partitions[color_index]: color_v = color_index
                
                if color_u != color_v:
                    possible_edges.append((u, v))
        
        if len(possible_edges) < m:
            continue

        random.shuffle(possible_edges)
        edges_to_add = possible_edges[:m]
        G.add_edges_from(edges_to_add)
        
        if nx.is_connected(G) and G.number_of_edges() == m and not nx.is_bipartite(G):
            print(f"Success! Found a valid graph on attempt {i+1}.")
            return G
            
    return None

def compute_persistence_barcode_weighted(G, title):
    """
    Computes and plots the persistence barcode for a graph's 1-dimensional
    topological features (cycles) using a more sensitive weight filtration.
    """
    print(f"Computing persistence for '{title}' using a weight filtration...")
    
    # 1. Create a Gudhi SimplexTree. This will be our filtration.
    st = gd.SimplexTree()

    # 2. Add all vertices (0-simplices) with filtration value 0.
    for i in G.nodes():
        st.insert([i], filtration=0.0)

    # 3. Add all edges (1-simplices) with a filtration value based on node degrees.
    # The filtration value determines the "time" at which a simplex appears.
    edge_weights = []
    for u, v in G.edges():
        # A common weight function is the sum of the degrees of the endpoints.
        weight = G.degree[u] + G.degree[v]
        edge_weights.append(((u, v), weight))
    
    # Sort edges by their weight to define the order of insertion.
    sorted_edges = sorted(edge_weights, key=lambda x: x[1])

    # Insert edges into the simplex tree with their weight as the filtration value.
    # The birth of a cycle is determined by the weight of its heaviest edge.
    for (u, v), weight in sorted_edges:
        st.insert([u, v], filtration=float(weight))
        
    # 4. Compute the persistent homology of the constructed filtration.
    persistence = st.persistence()

    # 5. Filter for 1-dimensional features (cycles).
    persistence_dim_1 = [p for p in persistence if p[0] == 1]
    
    # 6. Plot the resulting barcode.
    plt.figure(figsize=(10, 6))
    gd.plot_persistence_barcode(persistence_dim_1)
    plt.title(f"Persistence Barcode (Weight Filtration) for {title}", fontsize=16)
    plt.xlabel("Filtration Value (Sum of Node Degrees)")
    plt.ylabel("Topological Feature (Cycle)")
    plt.show()

def main():
    """
    Main function to test the Persistent Homology framework.
    """
    # --- PARAMETERS ---
    # The Grötzsch graph (Mycielski graph for k=4) has 11 nodes and 20 edges.
    N_VAL = 11
    M_VAL = 20
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable = generate_planted_3_colorable_graph(N_VAL, M_VAL)
    g_grotzsch = nx.mycielski_graph(4) # A known 4-chromatic graph

    if g_3_colorable is None:
        print(f"Failed to generate a 3-colorable graph with n={N_VAL}, m={M_VAL}. Try again.")
        return

    # --- Compute and Plot Barcodes using the new weighted method ---
    compute_persistence_barcode_weighted(g_3_colorable, 
                                         f'Planted 3-Colorable Graph (n={N_VAL}, m={M_VAL})')
    
    compute_persistence_barcode_weighted(g_grotzsch, 
                                         'Grötzsch Graph (4-Chromatic)')


if __name__ == '__main__':
    main()
