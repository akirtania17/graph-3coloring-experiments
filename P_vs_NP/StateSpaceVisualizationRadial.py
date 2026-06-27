import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from itertools import product
import time

def create_radial_state_space_plot(n):
    """
    Generates and displays a 2D radial plot of the H(n, 4) state space graph.
    Visualization parameters are dynamically adjusted based on n.
    
    Args:
        n (int): The number of vertices for the original graph.
    """
    start_time = time.time()
    
    # --- 1. Define Graph & Visualization Parameters (Dynamically) ---
    print(f"Generating graph for n={n}...")
    symbols = ['R', 'G', 'B', 'U']
    k = len(symbols)
    
    # Dynamic visualization settings based on n
    figsize = (max(10, 4 * n), max(10, 4 * n))
    radii = {i: i * (n / 2.0) for i in range(n + 1)} 
    node_size = max(10, 40000 / (k**n)) 
    font_size = max(2, 14 - (n * 1.8))
    # --- EDITED LINES ---
    edge_alpha = max(0.05, 0.6 - n * 0.08) # Increased base alpha for better visibility
    edge_width = max(0.1, 1.2 - n * 0.2)   # Increased base width for thicker lines
    # --- END EDITED LINES ---

    # --- 2. Create the Graph H(n, k) ---
    G = nx.Graph()
    states = [''.join(p) for p in product(symbols, repeat=n)]
    G.add_nodes_from(states)
    print(f"Generated {len(states)} nodes.")

    # Add edges based on Hamming distance of 1
    nodes_list = list(G.nodes())
    for i, state1 in enumerate(nodes_list):
        for j in range(i + 1, len(nodes_list)):
            state2 = nodes_list[j]
            if sum(1 for c1, c2 in zip(state1, state2) if c1 != c2) == 1:
                G.add_edge(state1, state2)
    print(f"Generated {G.number_of_edges()} edges.")

    # --- 3. Define the 2D Radial Layout ---
    pos = {}
    layers = {}
    
    for node in G.nodes():
        layer_num = n - node.count('U') 
        if layer_num not in layers:
            layers[layer_num] = []
        layers[layer_num].append(node)

    for layer_num, nodes_in_layer in layers.items():
        num_nodes = len(nodes_in_layer)
        radius = radii.get(layer_num, max(radii.values()) + 1)
        stagger_angle = np.pi / num_nodes if num_nodes > 0 and num_nodes % 2 != 0 else 0
        for i, node in enumerate(nodes_in_layer):
            if num_nodes > 1:
                angle = (2 * np.pi * i / num_nodes) + stagger_angle
                x = radius * np.cos(angle)
                y = radius * np.sin(angle)
            else:
                x, y = 0, 0
            pos[node] = (x, y)

    # --- 4. Prepare Colors for Visualization ---
    color_map = plt.cm.plasma(np.linspace(0, 1, n + 1))
    layer_colors = {i: color_map[i] for i in range(n + 1)}
    node_colors = [layer_colors[n - node.count('U')] for node in G.nodes()]
    
    # --- 5. Create the Visualization ---
    print("Rendering visualization... (this may take a moment for large n)")
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=figsize)

    nx.draw_networkx_edges(
        G, pos, ax=ax, alpha=edge_alpha, width=edge_width, edge_color="white"
    )
    nx.draw_networkx_nodes(
        G, pos, ax=ax, node_size=node_size, node_color=node_colors,
        edgecolors='white', linewidths=0.2
    )

    # --- NEW: Only draw labels for n <= 5 to avoid clutter ---
    if n <= 5:
        print("Drawing node labels...")
        nx.draw_networkx_labels(
            G, pos, ax=ax, font_size=font_size, font_color="white", font_weight="bold"
        )
    else:
        print("Skipping labels for n > 5 to improve readability.")
    
    # --- 6. Final Touches and Display ---
    ax.set_title(f"2D Radial Visualization of H({n}, {k}) State Space", fontsize=20, color='white', pad=20)
    plt.axis('equal')
    fig.tight_layout()
    end_time = time.time()
    print(f"Total time to generate and render: {end_time - start_time:.2f} seconds.")
    plt.show()


# --- USER CONFIGURATION ---
# Set the number of vertices for the original graph.
# Note: For n > 5, node labels will not be drawn to improve clarity.
# n=4: (256 nodes, 3072 edges) - Renders clearly.
# n=5: (1024 nodes, 15360 edges) - May be slow.
# n=6: (4096 nodes, 36864 edges) - Very slow, recommended to run without labels.
N_VERTICES = 5
# --- END CONFIGURATION ---


if __name__ == "__main__":
    create_radial_state_space_plot(N_VERTICES)
