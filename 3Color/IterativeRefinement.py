import networkx as nx
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import random
try:
    import pycosat
except ImportError:
    pycosat = None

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

    # Add a 3-cycle to guarantee non-bipartite property
    if all(len(c) > 0 for c in nodes_by_color):
        nodeA = random.choice(nodes_by_color[0])
        nodeB = random.choice(nodes_by_color[1])
        nodeC = random.choice(nodes_by_color[2])
        G.add_edges_from([(nodeA, nodeB), (nodeB, nodeC), (nodeC, nodeA)])
        print("INFO: Ensured non-bipartite by adding a 3-cycle.")
    else:
        print("WARN: Could not create a 3-cycle; graph might be bipartite.")

    # Handle isolated nodes first
    isolated_nodes = [n for n, deg in G.degree() if deg == 0]
    all_nodes = list(G.nodes())
    for iso_node in isolated_nodes:
        random.shuffle(all_nodes)
        for other_node in all_nodes:
            if iso_node != other_node and G.nodes[iso_node]['color'] != G.nodes[other_node]['color']:
                G.add_edge(iso_node, other_node)
                break

    # Ensure connectivity by linking all components to the largest one
    if not nx.is_connected(G):
        components = sorted(list(nx.connected_components(G)), key=len, reverse=True)
        largest_comp = components[0]
        for i in range(1, len(components)):
            small_comp = components[i]
            connection_made = False
            for node1 in small_comp:
                for node2 in largest_comp:
                    if G.nodes[node1]['color'] != G.nodes[node2]['color']:
                        G.add_edge(node1, node2)
                        connection_made = True
                        break
                if connection_made:
                    break
    return G

def kernelize_graph(G):
    """
    Iteratively removes nodes with degree 1 or 2 from the graph.
    """
    K = G.copy()
    removed_log = []
    
    while True:
        if K.number_of_nodes() == 0:
            break
        degrees = dict(K.degree())
        nodes_to_remove = [node for node, deg in degrees.items() if deg <= 2]
        if not nodes_to_remove:
            break
        removed_log.append(f"Removed nodes with degree <= 2: {', '.join(map(str, nodes_to_remove))}")
        K.remove_nodes_from(nodes_to_remove)
        
    return K, removed_log

def is_k_colorable_sat(G, k):
    """
    Checks if a graph is k-colorable using a SAT solver (pycosat).
    """
    if G.number_of_nodes() == 0:
        return True
    
    node_list = list(G.nodes())
    node_map = {node: i for i, node in enumerate(node_list)}
    
    def var(node_idx, color_idx):
        return k * node_idx + color_idx + 1

    clauses = []
    
    for i in range(len(node_list)):
        clauses.append([var(i, c) for c in range(k)])
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append([-var(i, c1), -var(i, c2)])

    for u, v in G.edges():
        u_idx, v_idx = node_map[u], node_map[v]
        for c in range(k):
            clauses.append([-var(u_idx, c), -var(v_idx, c)])

    return pycosat.solve(clauses) != "UNSAT"


def solve_initial_sdp(G):
    """
    Solves the initial 3-coloring SDP using the rigid framework.
    """
    if G.number_of_nodes() == 0:
        return None, 0, []

    n = G.number_of_nodes()
    node_list = list(G.nodes())
    node_index_map = {node: i for i, node in enumerate(node_list)}
    
    W = cp.Variable((n, n), PSD=True)
    
    # Use the rigid constraint diag(W) == 1
    constraints = [cp.diag(W) == 1]
    
    # Apply general adjacency constraint for all edges
    for u, v in G.edges():
        idx_u, idx_v = node_index_map[u], node_index_map[v]
        constraints.append(W[idx_u, idx_v] == -0.5)

    # Use a feasibility objective, as trace is now fixed.
    objective = cp.Minimize(0)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, verbose=True)

    if W.value is None:
        return None, 'N/A', []

    W_val = W.value
    eigenvalues = np.linalg.eigvalsh(W_val)
    rank = np.sum(eigenvalues > 1e-6)
    
    return W_val, rank, eigenvalues

def refine_projection_sdp(G, target_vectors):
    """
    The "magic step": Refines a set of vectors by finding the closest valid
    geometric arrangement using the rigid constraints.
    """
    n, k = target_vectors.shape
    node_list = list(G.nodes())
    node_index_map = {node: i for i, node in enumerate(node_list)}

    # The variable is the new, refined Gram matrix
    W_refined = cp.Variable((n, n), PSD=True)
    
    # The target Gram matrix from the projection
    W_target = target_vectors @ target_vectors.T

    # Objective: Find a W_refined that is as close as possible to W_target
    objective = cp.Minimize(cp.sum_squares(W_refined - W_target))

    # Constraints: Re-impose the rigid 3-coloring rules
    constraints = [
        cp.diag(W_refined) == 1,
    ]
    for u, v in G.edges():
        idx_u, idx_v = node_index_map[u], node_index_map[v]
        constraints.append(W_refined[idx_u, idx_v] == -0.5)

    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS)

    if W_refined.value is None:
        print(f"WARN: Refinement SDP failed at dimension {k}.")
        return None
    
    return W_refined.value


def multistart_deterministic_rounding(G, W_matrix):
    """
    Deterministically rounds the final 3D solution.
    """
    if W_matrix is None: return None
    node_list = list(G.nodes())
    
    try:
        U, S, Vh = np.linalg.svd(W_matrix)
        rank = np.sum(S > 1e-6)
        # We expect a 3D or 2D vector set at the end of refinement
        dim = min(rank, 3)
        node_vectors = U[:, :dim] @ np.sqrt(np.diag(S[:dim]))
    except np.linalg.LinAlgError:
        print("ERROR: SVD failed during rounding.")
        return None

    # Try using each edge as a basis for the orientation
    edges = list(G.edges())
    print(f"INFO: Starting multistart rounding. Will try {len(edges)} different perspectives.")
    for i, (u, v) in enumerate(edges):
        v_u = node_vectors[node_list.index(u)]
        v_v = node_vectors[node_list.index(v)]
        
        norm_u = np.linalg.norm(v_u)
        if norm_u < 1e-9: continue
        b1 = v_u / norm_u
        
        b2_prime = v_v - np.dot(v_v, b1) * b1
        norm_b2_prime = np.linalg.norm(b2_prime)
        if norm_b2_prime < 1e-9: continue
        b2 = b2_prime / norm_b2_prime
        
        V_2d = np.array([[np.dot(vec, b1), np.dot(vec, b2)] for vec in node_vectors])
        
        color_vectors = np.array([[1, 0], [-0.5, np.sqrt(3)/2], [-0.5, -np.sqrt(3)/2]])
        dot_products = V_2d @ color_vectors.T
        coloring_indices = np.argmax(dot_products, axis=1)
        
        is_valid = all(coloring_indices[node_list.index(n1)] != coloring_indices[node_list.index(n2)] for n1, n2 in G.edges())
        
        if is_valid:
            print(f"INFO: Found a valid 3-coloring on rounding attempt {i+1}/{len(edges)}.")
            return {node_list[j]: coloring_indices[j] for j in range(len(node_list))}

    return None


def visualize_graph(G, title, coloring_dict=None):
    """
    Draws the graph using matplotlib.
    """
    if G.number_of_nodes() == 0: return
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    
    if coloring_dict:
        colors_list = [coloring_dict.get(n, 0) for n in G.nodes()]
    else:
        colors_list = list(nx.greedy_color(G, strategy="largest_first").values())

    color_palette = ['#ef4444', '#22c55e', '#3b82f6', '#f97316', '#8b5cf6', '#ec4899']
    node_colors = [color_palette[c % len(color_palette)] for c in colors_list]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500)
    nx.draw_networkx_edges(G, pos, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_color='white', font_weight='bold')
    plt.title(title, fontsize=16)
    plt.show()

def main():
    # --- Configuration ---
    USE_PLANTED_GRAPH = False # Set to True to generate a random graph, False to use a specific one.

    if USE_PLANTED_GRAPH:
        print("--- Step 1: Generating Planted Graph ---")
        NUM_NODES = 50
        EDGE_DENSITY = 0.13
        original_graph = generate_3_colorable_graph(NUM_NODES, EDGE_DENSITY)
    else:
        print("--- Step 1: Defining Test Graph ---")
        original_graph = nx.diamond_graph()

    print(f"Testing a graph with {original_graph.number_of_nodes()} nodes and {original_graph.number_of_edges()} edges.\n")
    visualize_graph(original_graph, "Original Graph")

    print("--- Diagnostic: SAT Solver Check ---")
    if pycosat:
        is_3_colorable = is_k_colorable_sat(original_graph, 3)
        print(f"SAT Solver Result (3-coloring): The graph is {'3-colorable' if is_3_colorable else 'NOT 3-colorable'}.")
    else:
        print("INFO: `pycosat` not found. Skipping SAT solver check.\n")

    print("--- Step 2: Kernelizing Graph ---")
    kernel_graph, log = kernelize_graph(original_graph)
    for entry in log: print(entry)
    print(f"Number of nodes in kernelized graph: {kernel_graph.number_of_nodes()}\n")
    
    print("--- Step 3: Initial SDP Solve (Rigid Model) ---")
    W_initial, initial_rank, _ = solve_initial_sdp(kernel_graph)
    
    if W_initial is None:
        print("Initial SDP solve failed. Exiting.")
        return
        
    print(f"Initial solution found with rank {initial_rank}.")

    # --- Step 4: Iterative Projection and Refinement ---
    print("\n--- Step 4: Starting Iterative Refinement ---")
    
    current_W = W_initial
    current_rank = initial_rank

    for k in range(current_rank, 2, -1):
        print(f"Refining from dimension {k} down to {k-1}...")
        
        # Project down
        U, S, Vh = np.linalg.svd(current_W)
        target_dim = k - 1
        vectors_k_minus_1_prime = U[:, :target_dim] @ np.sqrt(np.diag(S[:target_dim]))
        
        # Refine with a new SDP
        refined_W = refine_projection_sdp(kernel_graph, vectors_k_minus_1_prime)
        
        if refined_W is None:
            print("Refinement failed. Aborting iterative process.")
            current_W = None
            break
        
        current_W = refined_W
        new_rank = np.sum(np.linalg.eigvalsh(current_W) > 1e-6)
        print(f"Refinement complete. New rank is {new_rank}.")

    # --- Step 5: Final Rounding ---
    print("\n--- Step 5: Final Rounding ---")
    if current_W is not None:
        final_coloring = multistart_deterministic_rounding(kernel_graph, current_W)
        
        print("\n--- Final Result ---")
        if final_coloring:
            print("SUCCESS: A valid 3-coloring was found.")
            print(final_coloring)
            visualize_graph(kernel_graph, "Final Coloring Found", coloring_dict=final_coloring)
        else:
            print("FAILURE: No valid 3-coloring was found by the rounding procedure.")
    else:
        print("\n--- Final Result ---")
        print("FAILURE: The iterative refinement process failed.")

if __name__ == "__main__":
    main()
