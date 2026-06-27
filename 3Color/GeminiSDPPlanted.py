import networkx as nx
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import random
try:
    import pycosat
except ImportError:
    pycosat = None

# --- Graph Generation & Manipulation ---

def generate_planted_graph(num_nodes, edge_density):
    """
    Generates a random, connected, 3-colorable, non-bipartite graph.
    This is a "planted" solution graph where the coloring is known beforehand.
    """
    G = nx.Graph()
    # Step 1: Assign a random color (0, 1, or 2) to each node
    nodes_with_color = [(i, {'color': random.randint(0, 2)}) for i in range(num_nodes)]
    G.add_nodes_from(nodes_with_color)

    # Step 2: Add edges based on density, only between nodes of different colors
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            if G.nodes[i]['color'] != G.nodes[j]['color'] and random.random() < edge_density:
                G.add_edge(i, j)

    # Step 3: Ensure the graph is non-bipartite by adding a 3-cycle (triangle)
    nodes_by_color = [
        [n for n, data in G.nodes(data=True) if data['color'] == 0],
        [n for n, data in G.nodes(data=True) if data['color'] == 1],
        [n for n, data in G.nodes(data=True) if data['color'] == 2]
    ]
    if all(len(c) > 0 for c in nodes_by_color):
        nodeA = random.choice(nodes_by_color[0])
        nodeB = random.choice(nodes_by_color[1])
        nodeC = random.choice(nodes_by_color[2])
        G.add_edge(nodeA, nodeB)
        G.add_edge(nodeB, nodeC)
        G.add_edge(nodeC, nodeA)
        print("INFO: Ensured non-bipartite by adding a 3-cycle.")
    else:
        print("WARN: Could not create a 3-cycle; graph might be bipartite.")

    # Step 4: Ensure connectivity
    if not nx.is_connected(G):
        components = list(nx.connected_components(G))
        for i in range(len(components) - 1):
            comp1 = list(components[i])
            comp2 = list(components[i+1])
            # Try to find a valid edge to connect the components
            connection_made = False
            for node1 in comp1:
                for node2 in comp2:
                    if G.nodes[node1]['color'] != G.nodes[node2]['color']:
                        G.add_edge(node1, node2)
                        connection_made = True
                        break
                if connection_made:
                    break
    
    # Remove the ground-truth color attribute before solving
    for i in G.nodes():
        del G.nodes[i]['color']
        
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

# --- Solver and Algorithm Logic ---

def is_k_colorable_sat(G, k):
    """
    Checks if a graph is k-colorable using a SAT solver (pycosat).
    """
    if not pycosat:
        print("INFO: `pycosat` not found. Skipping SAT solver check.")
        return None # Return None to indicate solver is not available
        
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


def solve_sdp_vector_energy(G):
    """
    Solves the 3-coloring SDP using the Vector Energy framework with Minimal Seeding.
    """
    if G.number_of_nodes() == 0:
        return None, 0, "Empty Graph", {}, []

    n = G.number_of_nodes()
    node_list = list(G.nodes())
    node_index_map = {node: i for i, node in enumerate(node_list)}
    
    W = cp.Variable((n, n), PSD=True)
    
    constraints = []
    
    # --- Minimal Seeding Logic ---
    colored_nodes = {}
    logic_path = ""
    degrees = dict(G.degree())
    triangles = [c for c in nx.enumerate_all_cliques(G) if len(c) == 3]

    if triangles:
        logic_path = "Triangle Seed"
        best_triangle = max(triangles, key=lambda tri: sum(degrees[n] for n in tri))
        best_triangle.sort(key=lambda n: degrees[n], reverse=True)
        red, green, blue = best_triangle
        colored_nodes.update({red: 'red', green: 'green', blue: 'blue'})
        
    else:
        logic_path = "Edge Seed"
        if n > 0:
            sorted_nodes = sorted(G.nodes(), key=lambda n: degrees[n], reverse=True)
            u = sorted_nodes[0]
            
            best_neighbor = -1
            max_neighbor_degree = -1
            for v_neighbor in G.neighbors(u):
                if degrees.get(v_neighbor, 0) > max_neighbor_degree:
                    max_neighbor_degree = degrees.get(v_neighbor, 0)
                    best_neighbor = v_neighbor
            
            if best_neighbor != -1:
                v = best_neighbor
                colored_nodes.update({u: 'red', v: 'green'})

    # Apply pre-coloring constraints if they exist
    constraint_map = {}
    if colored_nodes:
        color_map = {'red': 0, 'green': 1, 'blue': 2}
        dot_products = np.array([[1.0, -0.5, -0.5], [-0.5, 1.0, -0.5], [-0.5, -0.5, 1.0]])
        for id1, color1 in colored_nodes.items():
            idx1 = node_index_map[id1]
            constraints.append(W[idx1, idx1] == 1)
            for id2, color2 in colored_nodes.items():
                if id1 < id2:
                    idx2 = node_index_map[id2]
                    constraints.append(W[idx1, idx2] == dot_products[color_map[color1], color_map[color2]])
                    constraint_map[tuple(sorted((idx1, idx2)))] = True

    # --- Apply Global Rules to Everything Else ---
    for i, node in enumerate(node_list):
        if node not in colored_nodes:
            constraints.append(W[i, i] == 1)

    for u, v in G.edges():
        if tuple(sorted((u,v))) not in constraint_map:
            idx_u, idx_v = node_index_map[u], node_index_map[v]
            constraints.append(W[idx_u, idx_v] == -0.5)

    # --- Objective Function ---
    objective = cp.Minimize(cp.trace(W))

    # --- Solve ---
    problem = cp.Problem(objective, constraints)
    
    # NOTE: Using SCS for broader compatibility. For higher accuracy and speed on smaller
    # problems (if you have it installed), change the solver to cp.MOSEK.
    try:
        problem.solve(solver=cp.SCS, verbose=False)
    except cp.error.SolverError:
        print("ERROR: Solver failed. This may be due to memory issues or problem infeasibility.")
        return None, 'N/A', logic_path, colored_nodes, []

    if W.value is None:
        print("ERROR: Solver failed to find a solution. The problem may be infeasible.")
        return None, 'N/A', logic_path, colored_nodes, []

    W_val = W.value
    eigenvalues = np.linalg.eigvalsh(W_val)
    rank = np.sum(eigenvalues > 1e-6)
    
    return W_val, rank, logic_path, colored_nodes, eigenvalues

def intelligent_denoising(W):
    """
    Takes a noisy Gram matrix W and returns its best low-rank approximation
    based on the insight that eigenvalues < 1 are likely numerical noise.
    """
    if W is None:
        return None, 0
    
    # Use eigh for symmetric matrices; it's faster and more stable.
    eigvals, eigvecs = np.linalg.eigh(W)
    
    # Sort eigenvalues in descending order
    sorted_indices = np.argsort(eigvals)[::-1]
    sorted_eigvals = eigvals[sorted_indices]
    sorted_eigvecs = eigvecs[:, sorted_indices]
    
    # --- Intelligent Rank Selection based on Threshold ---
    # Based on the user's insight: count eigenvalues >= 1.0 as significant.
    # We use a slightly lower threshold to be robust to minor solver inaccuracies.
    threshold = 1
    best_rank = np.sum(sorted_eigvals >= threshold)
    
    # Ensure rank is at least 2 for 3-coloring geometry
    best_rank = max(2, best_rank)

    # Keep only the top 'best_rank' eigenvalues
    new_eigvals = np.zeros_like(sorted_eigvals)
    new_eigvals[:best_rank] = sorted_eigvals[:best_rank]
    
    # Reconstruct the matrix
    W_approx = sorted_eigvecs @ np.diag(new_eigvals) @ sorted_eigvecs.T
    
    return W_approx, best_rank

def seed_based_rounding(G, W_matrix, seed_nodes):
    """
    Attempts to find a valid 3-coloring by projecting onto a stable plane
    defined by the vectors of the seed nodes.
    """
    if W_matrix is None or len(seed_nodes) < 2:
        return None
        
    node_list = list(G.nodes())
    
    try:
        U, S, Vh = np.linalg.svd(W_matrix)
        rank = np.sum(S > 1e-6)
        node_vectors = U[:, :rank] @ np.sqrt(np.diag(S[:rank]))
    except np.linalg.LinAlgError:
        print("ERROR: SVD failed during rounding.")
        return None

    # Use the first two seed nodes to define a stable projection plane
    seed_node_list = list(seed_nodes.keys())
    u, v = seed_node_list[0], seed_node_list[1]
    
    v_u = node_vectors[node_list.index(u)]
    v_v = node_vectors[node_list.index(v)]
    
    norm_u = np.linalg.norm(v_u)
    if norm_u < 1e-9: return None
    b1 = v_u / norm_u
    
    b2_prime = v_v - np.dot(v_v, b1) * b1
    norm_b2_prime = np.linalg.norm(b2_prime)
    if norm_b2_prime < 1e-9: return None
    b2 = b2_prime / norm_b2_prime
    
    V_2d = np.array([[np.dot(vec, b1), np.dot(vec, b2)] for vec in node_vectors])
    
    color_vectors = np.array([[1, 0], [-0.5, np.sqrt(3)/2], [-0.5, -np.sqrt(3)/2]])
    dot_products = V_2d @ color_vectors.T
    coloring_indices = np.argmax(dot_products, axis=1)
    
    is_valid = all(coloring_indices[node_list.index(n1)] != coloring_indices[node_list.index(n2)] for n1, n2 in G.edges())
    
    if is_valid:
        return {node_list[j]: coloring_indices[j] for j in range(len(node_list))}

    return None

def multistart_deterministic_rounding(G, W_matrix):
    """
    Deterministically tries to find a valid 3-coloring by attempting to round
    from multiple starting orientations based on the graph's edges.
    """
    if W_matrix is None: return None
    node_list = list(G.nodes())
    
    try:
        U, S, Vh = np.linalg.svd(W_matrix)
        rank = np.sum(S > 1e-6)
        # Reconstruct the node vectors from the SVD components
        node_vectors = U[:, :rank] @ np.sqrt(np.diag(S[:rank]))
    except np.linalg.LinAlgError:
        print("ERROR: SVD failed during rounding.")
        return None

    edges = list(G.edges())
    if not edges: # Handle case with no edges
        return {node: 0 for node in node_list}

    for i, (u, v) in enumerate(edges):
        # Use the node vectors corresponding to an edge to define the projection plane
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
            return {node_list[j]: coloring_indices[j] for j in range(len(node_list))}

    return None

def visualize_graph(G, title, coloring_dict=None):
    """
    Draws the graph using matplotlib.
    """
    if G.number_of_nodes() == 0: return
    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42)
    
    if coloring_dict:
        colors_list = [coloring_dict.get(n, 0) for n in G.nodes()]
    else:
        # Fallback to a greedy coloring for visualization if no solution is found
        colors_list = list(nx.greedy_color(G, strategy="largest_first").values())

    color_palette = ['#ef4444', '#22c55e', '#3b82f6', '#f97316', '#8b5cf6', '#ec4899']
    node_colors = [color_palette[c % len(color_palette)] for c in colors_list]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500, edgecolors='black')
    nx.draw_networkx_edges(G, pos, alpha=0.7)
    nx.draw_networkx_labels(G, pos, font_color='white', font_weight='bold')
    plt.title(title, fontsize=16)
    plt.show()

# --- Main Execution ---

def main():
    """
    Main function to run the graph coloring algorithm.
    Allows user to choose between testing a random graph or a custom graph.
    """
    print("--- Graph 3-Coloring Algorithm ---")
    print("Select a mode:")
    print("1. Test a randomly generated, guaranteed 3-colorable graph.")
    print("2. Test a specific, custom-defined graph.")
    
    choice = input("Enter your choice (1 or 2): ")
    
    original_graph = None
    
    if choice == '1':
        print("\n--- Mode: Random Planted Graph ---")
        try:
            num_nodes = int(input("Enter number of nodes (e.g., 50): "))
            edge_density = float(input("Enter edge density (e.g., 0.2): "))
            original_graph = generate_planted_graph(num_nodes, edge_density)
        except ValueError:
            print("Invalid input. Exiting.")
            return

    elif choice == '2':
        print("\n--- Mode: Custom Graph ---")
        # --- EDIT THIS SECTION TO CHOOSE YOUR CUSTOM GRAPH ---
        # Comment out the graphs you don't want to use.
        
        # Example 1: Kneser Graph K(8, 3) - 3-colorable
        original_graph = nx.kneser_graph(5,2)
        
        # Example 2: Petersen Graph - 3-colorable
        # original_graph = nx.petersen_graph()
        
        # Example 3: A larger Rook's Graph - 3-colorable
        # original_graph = nx.rook_graph((3, 50))
        
        # Example 4: A non-3-colorable graph
        # original_graph = nx.petersen_graph().to_complement()

        print(f"Using custom graph: {original_graph.name}")
        # ----------------------------------------------------

    else:
        print("Invalid choice. Exiting.")
        return

    print(f"\n--- Step 1: Analyzing Graph ---")
    print(f"Graph has {original_graph.number_of_nodes()} nodes and {original_graph.number_of_edges()} edges.")
    
    print("\n--- Diagnostic: SAT Solver Check ---")
    is_3_colorable = is_k_colorable_sat(original_graph, 3)
    if is_3_colorable is not None:
        print(f"SAT Solver Result: The graph is {'3-colorable' if is_3_colorable else 'NOT 3-colorable'}.")

    print("\n--- Step 2: Kernelizing Graph ---")
    kernel_graph, log = kernelize_graph(original_graph)
    for entry in log: print(entry)
    print(f"Number of nodes in kernelized graph: {kernel_graph.number_of_nodes()}")
    
    print("\n--- Step 3: Solving SDP ---")
    W_matrix, rank, logic_path, seed_nodes, eigenvalues = solve_sdp_vector_energy(kernel_graph)
    
    if W_matrix is None:
        print("\n--- Final Result ---")
        print("FAILURE: SDP solver did not return a valid matrix. Cannot proceed to rounding.")
        return

    print(f"\nLogic Path Taken: {logic_path}")
    print("Seed Nodes with Rigid Constraints:")
    if seed_nodes:
        print(f"  - {', '.join(map(str, seed_nodes.keys()))}")
    else:
        print("  - None")
    
    total_vector_energy = np.trace(W_matrix)
    max_possible_energy = kernel_graph.number_of_nodes()
    print(f"\nTotal Vector Energy (trace(W)): {total_vector_energy:.4f} (out of a possible {max_possible_energy})")
    print(f"Original Rank of Gram Matrix W: {rank}")
    
    if eigenvalues is not None and len(eigenvalues) > 0:
        sorted_eigenvalues = sorted(eigenvalues, reverse=True)
        print("Original Eigenvalues of W (sorted descending):")
        print([f"{val:.4f}" for val in sorted_eigenvalues if abs(val) > 1e-5])

    # --- NEW STEP: Denoise the solution to its best low-rank approximation ---
    print("\n--- Step 3.5: Denoising and Low-Rank Approximation ---")
    W_approx, new_rank = intelligent_denoising(W_matrix)
    print(f"Approximated Gram matrix to Rank: {new_rank}")
    
    print("\n--- Step 4: Hybrid Deterministic Rounding (using approximated matrix) ---")
    
    # Stage 1: Attempt rounding using the most stable perspective (from seed nodes)
    print("INFO: Attempting robust rounding with seed-based projection...")
    final_coloring = seed_based_rounding(kernel_graph, W_approx, seed_nodes)

    # Stage 2: If seed-based rounding fails, fall back to the exhaustive multistart method
    if not final_coloring:
        print("INFO: Seed-based rounding failed. Falling back to multistart edge-based rounding...")
        final_coloring = multistart_deterministic_rounding(kernel_graph, W_approx)
    
    print("\n--- Final Result ---")
    if final_coloring:
        print("SUCCESS: A valid 3-coloring was found.")
        visualize_graph(kernel_graph, "Final Coloring Found", coloring_dict=final_coloring)
    else:
        print("FAILURE: No valid 3-coloring was found by the rounding procedure.")
        visualize_graph(kernel_graph, "Kernel Graph (No Coloring Found)")


if __name__ == "__main__":
    main()
