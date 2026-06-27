import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from itertools import product
import time

def create_radial_plot(n):
    """
    Generates and displays a 2D radial plot of the H(n, 4) state space graph.
    This version uses a concentric circle layout.
    
    Args:
        n (int): The number of vertices for the original graph.
    """
    start_time = time.time()
    
    # --- 1. Define Graph Parameters ---
    print(f"Generating graph for n={n}...")
    symbols = ['R', 'G', 'B', 'U']
    k = len(symbols)
    
    # --- 2. Create the Full Graph H(n, k) ---
    G = nx.Graph()
    all_states = [''.join(p) for p in product(symbols, repeat=n)]
    G.add_nodes_from(all_states)
    print(f"Generated {len(all_states)} nodes.")

    nodes_list = list(G.nodes())
    for i, state1 in enumerate(nodes_list):
        for j in range(i + 1, len(nodes_list)):
            state2 = nodes_list[j]
            if sum(1 for c1, c2 in zip(state1, state2) if c1 != c2) == 1:
                G.add_edge(state1, state2)
    print(f"Generated {G.number_of_edges()} edges.")

    # --- 3. Build the Radial Layout ---
    pos = {}
    layers = {}
    
    # Group nodes by layer based on the number of 'U's
    for node in G.nodes():
        # Layer 0 is the center, Layer n is the outermost ring
        layer_num = n - node.count('U') 
        if layer_num not in layers:
            layers[layer_num] = []
        layers[layer_num].append(node)

    # Define radii for the concentric circles
    radii = {i: i * (n / 1.5) for i in range(n + 1)}
    
    # Calculate coordinates for each node
    for layer_num, nodes_in_layer in layers.items():
        # Custom sorting for aesthetic node placement
        def custom_sort_key(node_str):
            color_order = {'R': 0, 'G': 1, 'B': 2}
            colored_parts = sorted([(color_order[char], index) for index, char in enumerate(node_str) if char != 'U'])
            return colored_parts
        
        nodes_in_layer.sort(key=custom_sort_key)
        
        num_nodes = len(nodes_in_layer)
        radius = radii.get(layer_num, 0)
        
        # Arrange nodes in a circle for the current layer
        stagger_angle = np.pi / num_nodes if num_nodes > 0 and num_nodes % 2 != 0 else 0
        for i, node in enumerate(nodes_in_layer):
            if num_nodes > 1:
                angle = (2 * np.pi * i / num_nodes) + stagger_angle
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
            else: # Center node case
                x, y = 0, 0
            pos[node] = (x, y)

    # --- 4. Prepare Colors and Sizes for Visualization ---
    color_map = plt.cm.plasma(np.linspace(0, 1, n + 1))
    node_colors = [color_map[n - node.count('U')] for node in G.nodes()]
    
    figsize = (max(12, 6 * n), max(12, 6 * n))
    node_sizes = 25
    font_size = max(4, 16 - (n * 2.5))
    edge_alpha = max(0.05, 0.6 - n * 0.1)
    edge_width = max(0.1, 1.2 - n * 0.2)

    # --- 5. Create the Visualization ---
    print("Rendering visualization...")
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=figsize)

    # Draw all edges with a single style
    nx.draw_networkx_edges(
        G, pos, ax=ax, alpha=edge_alpha, width=edge_width, edge_color="white", arrows=False
    )
    
    # Draw all nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=node_sizes, node_color=node_colors,
        edgecolors='white', linewidths=0.3
    )

    if n <= 2:
        print("Drawing node labels...")
        nx.draw_networkx_labels(
            G, pos, ax=ax, font_size=font_size, 
            font_color="white", font_weight="bold"
        )
    else:
        print("Skipping labels for n > 2 to improve readability.")
    
    # --- 6. Final Touches and Display ---
    ax.set_title(f"Radial Visualization of H({n}, {k}) State Space", fontsize=24, color='white', pad=20)
    ax.set_facecolor('black')
    fig.set_facecolor('black')
    plt.axis('equal')
    fig.tight_layout()
    end_time = time.time()
    print(f"Total time to generate and render: {end_time - start_time:.2f} seconds.")
    plt.show()


# --- USER CONFIGURATION ---
# Set the number of vertices for the original graph.
# n=3 or n=4 is recommended to see the pattern clearly.
N_VERTICES = 4
# --- END CONFIGURATION ---


if __name__ == "__main__":
    create_radial_plot(N_VERTICES)
