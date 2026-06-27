import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from itertools import product
import time

def create_fractal_radial_plot(n):
    """
    Generates and displays a "fractal of radials" plot of the H(n, 4) state space.
    This version includes zero-cost edges (green dashed lines) connecting duplicate states.
    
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

    # --- 3. Build the Symmetrical Fractal Layout ---
    fractal_tree = nx.DiGraph()
    pos = {}
    state_to_all_nodes = {state: [] for state in all_states}
    
    node_counter = 0

    def build_layout_recursively(parent_state, parent_id, parent_pos, parent_angle, radius):
        nonlocal node_counter
        
        children_states = sorted([
            neighbor for neighbor in G.neighbors(parent_state) 
            if neighbor.count('U') < parent_state.count('U')
        ])
        
        if not children_states:
            return

        arc_width = 2 * np.pi
        
        if len(children_states) > 0:
            angle_step = arc_width / len(children_states)
        else:
            angle_step = 0
        
        start_angle = parent_angle - (np.pi / 2)
        
        if parent_state.count('U') == n:
            start_angle = -(np.pi / 2)
            
        for i, child_state in enumerate(children_states):
            node_counter += 1
            child_id = node_counter
            
            fractal_tree.add_node(child_id, state=child_state)
            fractal_tree.add_edge(parent_id, child_id)
            
            state_to_all_nodes[child_state].append(child_id)

            angle = start_angle + i * angle_step
            child_pos = (parent_pos[0] + radius * np.cos(angle),
                         parent_pos[1] + radius * np.sin(angle))
            pos[child_id] = child_pos
            
            # --- EDITED: The radius for the next layer is now 1/4 of the current layer's radius ---
            build_layout_recursively(
                child_state, child_id, child_pos, angle, radius * 0.25
            )
            # --- END EDITED SECTION ---

    root_state = 'U' * n
    root_id = 0
    fractal_tree.add_node(root_id, state=root_state)
    pos[root_id] = (0, 0)
    state_to_all_nodes[root_state].append(root_id)
    build_layout_recursively(root_state, root_id, (0, 0), -(np.pi/2), radius=n*2.5)
    
    # --- 4. Prepare Colors and Sizes for Visualization ---
    color_map = plt.cm.plasma(np.linspace(0, 1, n + 1))
    node_colors = [color_map[n - data['state'].count('U')] for node, data in fractal_tree.nodes(data=True)]
    
    figsize = (max(12, 6 * n), max(12, 6 * n))
    
    node_sizes = 25
    
    font_size = max(4, 16 - (n * 2.5))
    edge_alpha = max(0.05, 0.6 - n * 0.1)
    edge_width = max(0.1, 1.2 - n * 0.2)

    # --- 5. Create the Visualization ---
    print("Rendering visualization...")
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=figsize)

    # Draw the main fractal tree structure (Cost 1).
    nx.draw_networkx_edges(
        fractal_tree, pos, ax=ax, alpha=edge_alpha, width=edge_width, edge_color="#cccccc", arrows=False
    )
    
    # Draw the zero-cost edges between duplicate states.
    zero_cost_edges = []
    for state, node_ids in state_to_all_nodes.items():
        if len(node_ids) > 1:
            from itertools import combinations
            for u, v in combinations(node_ids, 2):
                zero_cost_edges.append((u,v))

    nx.draw_networkx_edges(
        fractal_tree, pos, ax=ax, edgelist=zero_cost_edges,
        width=edge_width * 0.75, alpha=edge_alpha * 0.8, style='dashed', edge_color='green', arrows=False
    )

    # Draw the same-layer connector edges (Cost 1).
    connector_edges = []
    for u, v in G.edges():
        if u.count('U') == v.count('U'):
             node_u = state_to_all_nodes[u][0] if state_to_all_nodes[u] else None
             node_v = state_to_all_nodes[v][0] if state_to_all_nodes[v] else None
             if node_u is not None and node_v is not None:
                 connector_edges.append((node_u, node_v))
    
    nx.draw_networkx_edges(
        fractal_tree, pos, ax=ax, edgelist=connector_edges,
        width=edge_width * 0.5, alpha=edge_alpha * 0.4, edge_color='white', arrows=False
    )

    # Draw all the nodes of the fractal.
    nx.draw_networkx_nodes(
        fractal_tree, pos, ax=ax, node_size=node_sizes, node_color=node_colors,
        edgecolors='white', linewidths=0.3
    )

    if n <= 2:
        print("Drawing node labels...")
        labels = {node_id: data['state'] for node_id, data in fractal_tree.nodes(data=True)}
        nx.draw_networkx_labels(
            fractal_tree, pos, labels=labels, ax=ax, font_size=font_size, 
            font_color="white", font_weight="bold"
        )
    else:
        print("Skipping labels for n > 2 to improve readability.")
    
    # --- 6. Final Touches and Display ---
    ax.set_title(f"Symmetrical Fractal Visualization of H({n}, {k}) State Space", fontsize=24, color='white', pad=20)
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
# n=5 will be very dense and slow.
N_VERTICES = 3
# --- END CONFIGURATION ---


if __name__ == "__main__":
    create_fractal_radial_plot(N_VERTICES)
