import networkx as nx
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import random

def generate_3_colorable_graph(num_nodes, edge_density):
    """
    Generates a random, connected, 3-colorable, non-bipartite graph.
    """
    G = nx.Graph()
    nodes_with_color = [(i, {'color': random.randint(0, 2)}) for i in range(num_nodes)]
    G.add_nodes_from(nodes_with_color)

    # Add edges based on density, respecting color constraints
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if G.nodes[i]['color'] != G.nodes[j]['color'] and random.random() < edge_density:
                G.add_edge(i, j)

    # Ensure non-bipartite by adding a random odd cycle (3 or 5)
    nodes_by_color = [
        [n for n, data in G.nodes(data=True) if data['color'] == 0],
        [n for n, data in G.nodes(data=True) if data['color'] == 1],
        [n for n, data in G.nodes(data=True) if data['color'] == 2]
    ]

    # Decide to add a 3-cycle or 5-cycle
    # Color mapping: 0=Red, 1=Green, 2=Blue
    can_add_5_cycle = len(nodes_by_color[0]) >= 2 and len(nodes_by_color[1]) >= 2 and len(nodes_by_color[2]) >= 1
    add_5_cycle = can_add_5_cycle and random.random() > 0.5

    if add_5_cycle:
        # Add a 5-cycle: C0-C1-C0-C2-C1-C0 (e.g. Red-Green-Red-Blue-Green-Red)
        c0_nodes = list(nodes_by_color[0])
        c1_nodes = list(nodes_by_color[1])
        c2_nodes = list(nodes_by_color[2])
        
        random.shuffle(c0_nodes)
        random.shuffle(c1_nodes)
        random.shuffle(c2_nodes)

        nodeA, nodeC = c0_nodes[0], c0_nodes[1] # Red
        nodeB, nodeE = c1_nodes[0], c1_nodes[1] # Green
        nodeD = c2_nodes[0] # Blue

        G.add_edge(nodeA, nodeB)
        G.add_edge(nodeB, nodeC)
        G.add_edge(nodeC, nodeD)
        G.add_edge(nodeD, nodeE)
        G.add_edge(nodeE, nodeA)
        print("INFO: Ensured non-bipartite by adding a 5-cycle.")
    else:
        # Add a 3-cycle if possible
        if all(len(c) > 0 for c in nodes_by_color):
            nodeA = random.choice(nodes_by_color[0])
            nodeB = random.choice(nodes_by_color[1])
            nodeC = random.choice(nodes_by_color[2])
            G.add_edge(nodeA, nodeB)
            G.add_edge(nodeB, nodeC)
            G.add_edge(nodeC, nodeA)
            print("INFO: Ensured non-bipartite by adding a 3-cycle.")
        else:
            print("WARN: Could not create an odd cycle: not enough nodes of different colors.")

    # Handle isolated nodes first to ensure every node has at least one connection attempt
    isolated_nodes = [n for n, deg in G.degree() if deg == 0]
    all_nodes = list(G.nodes())
    for iso_node in isolated_nodes:
        # Find a random node with a different color to connect to
        random.shuffle(all_nodes)
        for other_node in all_nodes:
            if iso_node != other_node and G.nodes[iso_node]['color'] != G.nodes[other_node]['color']:
                G.add_edge(iso_node, other_node)
                break # Move to the next isolated node

    # Ensure connectivity by linking all components to the largest one
    if not nx.is_connected(G):
        components = sorted(list(nx.connected_components(G)), key=len, reverse=True)
        largest_comp = components[0]
        
        for i in range(1, len(components)):
            small_comp = components[i]
            connection_made = False
            # Exhaustively search for a valid connection between the two components
            for node1 in small_comp:
                for node2 in largest_comp:
                    if G.nodes[node1]['color'] != G.nodes[node2]['color']:
                        G.add_edge(node1, node2)
                        connection_made = True
                        break
                if connection_made:
                    break
            
            if not connection_made:
                # This fallback should almost never be needed with the above logic
                print(f"WARN: Could not connect component {i} to the largest component. Graph may be disconnected.")

    return G

def kernelize_graph(G):
    """
    Iteratively removes nodes with degree 1 or 2 from the graph.
    """
    K = G.copy()
    removed_log = []
    
    while True:
        degrees = dict(K.degree())
        nodes_to_remove = [node for node, deg in degrees.items() if deg <= 2]
        
        if not nodes_to_remove:
            break
            
        removed_log.append(f"Removed nodes with degree <= 2: {', '.join(map(str, nodes_to_remove))}")
        K.remove_nodes_from(nodes_to_remove)
        
    return K, removed_log

def solve_sdp_with_advanced_logic(G):
    """
    Solves the 3-coloring SDP with advanced symmetry-breaking logic.
    """
    if G.number_of_nodes() == 0:
        return None, 0, "Empty Graph", {}, []

    n = G.number_of_nodes()
    node_list = list(G.nodes())
    node_index_map = {node: i for i, node in enumerate(node_list)}
    
    W = cp.Variable((n, n), PSD=True)
    constraints = [cp.diag(W) == 1]
    
    colored_nodes = {} # node_id -> 'red', 'green', 'blue'
    logic_path = ""
    degrees = dict(G.degree())

    # Find all triangles
    triangles = [c for c in nx.enumerate_all_cliques(G) if len(c) == 3]

    # --- PHASE 1 & 2: Constraint Setup ---
    if triangles:
        logic_path = "Triangle Propagation"
        
        # Score and select the best triangle
        best_triangle = max(triangles, key=lambda tri: sum(degrees[n] for n in tri))
        
        # Color the seed triangle
        best_triangle.sort(key=lambda n: degrees[n], reverse=True)
        red, green, blue = best_triangle
        colored_nodes[red] = 'red'
        colored_nodes[green] = 'green'
        colored_nodes[blue] = 'blue'
        
        # Propagate coloring
        queue = list(colored_nodes.keys())
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            # Iterate through neighbors of u to find triangles for propagation
            for v in G.neighbors(u):
                # If v is already colored, we can potentially color a common neighbor
                if v in colored_nodes:
                    # Find a common neighbor w to form a triangle (u,v,w)
                    for w in nx.common_neighbors(G, u, v):
                        # If w is uncolored, we can determine its color
                        if w not in colored_nodes:
                            u_color = colored_nodes[u]
                            v_color = colored_nodes[v]
                            # Ensure the two known nodes have different colors before proceeding
                            if u_color != v_color:
                                # The third node's color is the one not used by u and v
                                new_color = ({'red', 'green', 'blue'} - {u_color, v_color}).pop()
                                colored_nodes[w] = new_color
                                queue.append(w) # Add to queue to continue propagation
    else:
        logic_path = "Triangle-Free Fallback"
        if n > 0:
            sorted_nodes = sorted(G.nodes(), key=lambda n: degrees[n], reverse=True)
            red = sorted_nodes[0]
            colored_nodes[red] = 'red'
            
            # Find best neighbor
            red_neighbors = sorted(list(G.neighbors(red)), key=lambda neighbor: degrees[neighbor], reverse=True)
            if red_neighbors:
                green = red_neighbors[0]
                colored_nodes[green] = 'green'

    # --- PHASE 3: Build CVXPY Constraints ---
    color_map = {'red': 0, 'green': 1, 'blue': 2}
    dot_products = np.array([[1.0, -0.5, -0.5], [-0.5, 1.0, -0.5], [-0.5, -0.5, 1.0]])
    
    # A map to prevent adding duplicate constraints
    constraint_map = {}

    for id1, color1 in colored_nodes.items():
        idx1 = node_index_map[id1]
        
        # Constraints with other colored nodes
        for id2, color2 in colored_nodes.items():
            if id1 < id2:
                idx2 = node_index_map[id2]
                val = dot_products[color_map[color1], color_map[color2]]
                constraints.append(W[idx1, idx2] == val)
                constraint_map[(idx1, idx2)] = True

        # Constraints with uncolored neighbors (two-state)
        for neighbor_id in G.neighbors(id1):
            if neighbor_id not in colored_nodes:
                idx2 = node_index_map[neighbor_id]
                key = tuple(sorted((idx1, idx2)))
                if key not in constraint_map:
                    constraints.append(W[idx1, idx2] == 0)
                    constraint_map[key] = True

    # General adjacency constraint for all other edges
    for u, v in G.edges():
        idx1, idx2 = node_index_map[u], node_index_map[v]
        key = tuple(sorted((idx1, idx2)))
        if key not in constraint_map:
            constraints.append(W[idx1, idx2] == -0.5)

    # Solve the problem
    problem = cp.Problem(cp.Minimize(0), constraints) # Feasibility problem
    problem.solve(solver=cp.SCS)

    if W.value is None:
        print("ERROR: Solver failed to find a solution.")
        return None, 'N/A', logic_path, colored_nodes, []

    W_val = W.value
    eigenvalues = np.linalg.eigvalsh(W_val)
    rank = np.sum(eigenvalues > 1e-6)
    
    return W_val, rank, logic_path, colored_nodes, eigenvalues

def visualize_graph(G, title):
    """
    Draws the graph using matplotlib.
    """
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    
    colors = [data['color'] for _, data in G.nodes(data=True)]
    color_map = {0: '#ef4444', 1: '#22c55e', 2: '#3b82f6'}
    node_colors = [color_map[c] for c in colors]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500)
    nx.draw_networkx_edges(G, pos, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_color='white', font_weight='bold')
    
    plt.title(title, fontsize=16)
    plt.show()

def main():
    # --- User Inputs ---
    NUM_NODES =40
    EDGE_DENSITY = 0.3

    # --- Step 1: Generate Graph ---
    print("--- Step 1: Generating Original Graph ---")
    original_graph = generate_3_colorable_graph(NUM_NODES, EDGE_DENSITY)
    print(f"Generated a graph with {original_graph.number_of_nodes()} nodes and {original_graph.number_of_edges()} edges.\n")
    visualize_graph(original_graph, "Original Graph")

    # --- Step 2: Kernelize ---
    print("--- Step 2: Kernelizing Graph ---")
    kernel_graph, log = kernelize_graph(original_graph)
    for entry in log:
        print(entry)
    print(f"Number of nodes in kernelized graph: {kernel_graph.number_of_nodes()}\n")
    if kernel_graph.number_of_nodes() > 0:
        visualize_graph(kernel_graph, "Kernelized Graph")

    # --- Step 3: Solve SDP ---
    print("--- Step 3: Solving SDP ---")
    W_matrix, rank, logic_path, colored_nodes, eigenvalues = solve_sdp_with_advanced_logic(kernel_graph)
    
    print(f"Logic Path Taken: {logic_path}")
    print("Pre-colored Nodes:")
    if colored_nodes:
        for node, color in colored_nodes.items():
            print(f"  - Node {node}: {color.capitalize()}")
    else:
        print("  - None")
    
    print(f"\nRank of Gram Matrix W: {rank}")
    
    if eigenvalues is not None and len(eigenvalues) > 0:
        print("Eigenvalues of W:")
        print([f"{val:.4f}" for val in eigenvalues])

    if W_matrix is not None:
        print("\nGram Matrix W:")
        with np.printoptions(precision=3, suppress=True):
            print(W_matrix)

if __name__ == "__main__":
    main()
