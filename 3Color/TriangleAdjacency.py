import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt

def generate_3colorable_nonbipartite_graph(num_nodes, edge_prob):
    """
    Generates a random graph that is 3-colorable, connected, and non-bipartite.
    It regenerates the graph until a non-bipartite one is formed.

    Returns:
        A networkx Graph object and its 3-coloring map.
    """
    if num_nodes < 3:
        raise ValueError("Number of nodes must be at least 3.")

    attempts = 0
    while True:
        attempts += 1
        # 1. Assign each node to one of three color partitions to ensure 3-colorability
        coloring = {node: random.randint(1, 3) for node in range(num_nodes)}
        
        # Ensure all three colors are used, which is necessary for non-trivial graphs
        if len(set(coloring.values())) < 3:
            continue # Restart if we don't have all 3 colors

        G = nx.Graph()
        G.add_nodes_from(range(num_nodes))

        # 2. Add random edges between nodes of different colors
        for i in range(num_nodes):
            for j in range(i + 1, num_nodes):
                if coloring[i] != coloring[j] and random.random() < edge_prob:
                    G.add_edge(i, j)

        # 3. Guarantee connectivity
        if not nx.is_connected(G):
            components = list(nx.connected_components(G))
            # Bridge the components while respecting the 3-coloring
            main_component = components.pop(0)
            while components:
                other_component = components.pop(0)
                u = random.choice(list(main_component))
                v = random.choice(list(other_component))
                # Only add edge if colors differ to maintain 3-colorability
                if coloring[u] != coloring[v]:
                    G.add_edge(u, v)
                main_component.update(other_component)
        
        # 4. Check for non-bipartite condition. If bipartite, loop again.
        if not nx.is_bipartite(G):
            print(f"Generated a valid graph after {attempts} attempt(s). ✅")
            return G, coloring
        else:
            if attempts == 1:
                print("Generated a bipartite graph, regenerating...", end="")
            else:
                print(".", end="")


def calculate_modified_adjacency(G, coloring):
    """
    Calculates the adjacency matrix where edges in a triangle are -1.
    It leverages the 3-coloring to find triangles.
    """
    num_nodes = G.number_of_nodes()
    mod_adj = np.zeros((num_nodes, num_nodes), dtype=int)
    
    # Separate nodes by color
    partitions = {1: [], 2: [], 3: []}
    for node, color in coloring.items():
        partitions[color].append(node)

    # Find triangles by checking triplets of nodes from different color partitions
    triangle_edges = set()
    for u in partitions[1]:
        for v in partitions[2]:
            for w in partitions[3]:
                # Check if u, v, w form a clique (a triangle)
                if G.has_edge(u, v) and G.has_edge(v, w) and G.has_edge(u, w):
                    edge1 = tuple(sorted((u, v)))
                    edge2 = tuple(sorted((v, w)))
                    edge3 = tuple(sorted((u, w)))
                    triangle_edges.update([edge1, edge2, edge3])

    # Populate the matrix based on the rules
    for u, v in G.edges():
        if tuple(sorted((u, v))) in triangle_edges:
            mod_adj[u, v] = mod_adj[v, u] = -1
        else:
            mod_adj[u, v] = mod_adj[v, u] = 1
            
    return mod_adj, triangle_edges

def plot_graph_and_spectrum(G, coloring, spectrum, triangle_edges, title_prefix=""):
    """Visualizes the graph and its spectrum, highlighting triangle edges."""
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Draw the graph
    node_colors = [coloring.get(node, 0) for node in G.nodes()]
    pos = nx.spring_layout(G, seed=42)
    
    # Draw all edges in a default style
    nx.draw_networkx_edges(G, pos, ax=ax1, alpha=0.3, edge_color='gray')
    
    # Highlight the triangle edges
    nx.draw_networkx_edges(G, pos, ax=ax1, edgelist=triangle_edges, width=2.0, edge_color='red')

    # Draw nodes and labels
    nx.draw_networkx_nodes(G, pos, ax=ax1, node_color=node_colors, cmap=plt.get_cmap('viridis'))
    nx.draw_networkx_labels(G, pos, ax=ax1, font_color='white')

    ax1.set_title(f"{title_prefix} Graph ({G.number_of_nodes()} nodes)")

    # Plot the spectrum
    ax2.plot(sorted(spectrum), 'o-', color='crimson')
    ax2.set_title("Spectrum of the Modified Adjacency Matrix")
    ax2.set_xlabel("Eigenvalue Index")
    ax2.set_ylabel("Eigenvalue")
    ax2.axhline(0, color='grey', linestyle='--', linewidth=0.8)
    
    plt.tight_layout()
    plt.show()


# --- Main Execution ---
if __name__ == "__main__":
    # Parameters
    NUM_NODES = 50
    EDGE_PROBABILITY = 0.35

    # Generate the graph
    graph, node_coloring = generate_3colorable_nonbipartite_graph(NUM_NODES, EDGE_PROBABILITY)

    # Calculate the modified adjacency matrix and get the triangle edges
    modified_adj_matrix, tri_edges = calculate_modified_adjacency(graph, node_coloring)
    print("\n## Modified Adjacency Matrix (M):")
    print(modified_adj_matrix)

    # Calculate the spectrum of the matrix
    spectrum_values = np.linalg.eigvalsh(modified_adj_matrix)
    print("\n## Spectrum of M (Eigenvalues):")
    print(np.sort(spectrum_values))

    # Visualize the results, highlighting the triangles
    plot_graph_and_spectrum(graph, node_coloring, spectrum_values, tri_edges, title_prefix="Random 3-Colorable")
