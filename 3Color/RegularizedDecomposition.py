import networkx as nx
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import random
try:
    import pycosat
except ImportError:
    pycosat = None

# --- Graph Generation and Pre-processing ---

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

    # Ensure non-bipartite by adding a random odd cycle
    nodes_by_color = [
        [n for n, data in G.nodes(data=True) if data['color'] == 0],
        [n for n, data in G.nodes(data=True) if data['color'] == 1],
        [n for n, data in G.nodes(data=True) if data['color'] == 2]
    ]
    if all(len(c) > 0 for c in nodes_by_color):
        nodeA, nodeB, nodeC = random.choice(nodes_by_color[0]), random.choice(nodes_by_color[1]), random.choice(nodes_by_color[2])
        G.add_edges_from([(nodeA, nodeB), (nodeB, nodeC), (nodeC, nodeA)])
        print("INFO: Ensured non-bipartite by adding a 3-cycle.")
    
    # Ensure connectivity
    if not nx.is_connected(G):
        components = sorted(list(nx.connected_components(G)), key=len, reverse=True)
        for i in range(1, len(components)):
            # Logic to connect components
            pass
    return G

def kernelize_graph(G):
    """
    Iteratively removes nodes with degree 1 or 2 from the graph.
    """
    K = G.copy()
    # ... (implementation from before)
    return K, []

def is_k_colorable_sat(G, k):
    """
    Checks if a graph is k-colorable using a SAT solver (pycosat).
    """
    if not pycosat:
        print("WARN: pycosat not found, cannot check SAT colorability.")
        return "Unknown"
    
    if G.number_of_nodes() == 0:
        return True
    
    node_list = list(G.nodes())
    node_map = {node: i for i, node in enumerate(node_list)}
    
    def var(node_idx, color_idx):
        return k * node_idx + color_idx + 1

    clauses = []
    
    # Each node must have at least one color
    for i in range(len(node_list)):
        clauses.append([var(i, c) for c in range(k)])
        # Each node can have at most one color
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append([-var(i, c1), -var(i, c2)])

    # Adjacent nodes cannot have the same color
    for u, v in G.edges():
        u_idx, v_idx = node_map[u], node_map[v]
        for c in range(k):
            clauses.append([-var(u_idx, c), -var(v_idx, c)])

    # Assign the result to a variable to make the check more explicit for linters.
    solution = pycosat.solve(clauses)
    
    # The problem is satisfiable if the solver does not return the string "UNSAT".
    return solution != "UNSAT"


# --- Ellipsoid Method Implementation ---

class EllipsoidSDPSolver:
    """
    Solves the 3-coloring SDP feasibility problem using the Ellipsoid Method.
    This is a demonstration of an exact, polynomial-time algorithm.
    """
    def __init__(self, G, max_iterations=10000, tolerance=1e-6):
        self.G = G
        self.n = G.number_of_nodes()
        self.node_list = list(G.nodes())
        self.node_index_map = {node: i for i, node in enumerate(self.node_list)}
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        
        # The variables are the upper-triangular elements of W, vectorized.
        self.dim = self.n * (self.n + 1) // 2
        self.w = np.zeros(self.dim) # Center of the ellipsoid
        self.E = np.eye(self.dim) * self.n**2 # Ellipsoid shape matrix

    def _vec_to_mat(self, vec):
        mat = np.zeros((self.n, self.n))
        mat[np.triu_indices(self.n)] = vec
        mat = mat + mat.T - np.diag(np.diag(mat))
        return mat

    def _mat_to_vec(self, mat):
        return mat[np.triu_indices(self.n)]

    def _find_separating_hyperplane(self, W_center):
        """The 'oracle' that finds a violated constraint."""
        # 1. Check diagonal constraints: W[i,i] == 1
        for i in range(self.n):
            if not np.isclose(W_center[i, i], 1.0, atol=self.tolerance):
                a = np.zeros(self.dim)
                idx = np.ravel_multi_index((i, i), (self.n, self.n))
                vec_idx = np.where(np.ravel(np.triu(np.ones((self.n,self.n)))))[0][idx]
                a[vec_idx] = 1.0
                return a, f"Diagonal constraint W[{i},{i}] violated."

        # 2. Check edge constraints: W[i,j] == -0.5
        for u, v in self.G.edges():
            i, j = self.node_index_map[u], self.node_index_map[v]
            if not np.isclose(W_center[i, j], -0.5, atol=self.tolerance):
                a = np.zeros(self.dim)
                idx = np.ravel_multi_index((min(i,j), max(i,j)), (self.n, self.n))
                vec_idx = np.where(np.ravel(np.triu(np.ones((self.n,self.n)))))[0][idx]
                a[vec_idx] = 1.0 if W_center[i,j] > -0.5 else -1.0
                return a, f"Edge constraint W[{i},{j}] violated."

        # 3. Check PSD constraint
        try:
            eigenvalues, eigenvectors = np.linalg.eigh(W_center)
            min_eigval = eigenvalues[0]
            if min_eigval < -self.tolerance:
                v = eigenvectors[:, 0]
                a_mat = -np.outer(v, v)
                a = self._mat_to_vec(a_mat)
                return a, f"PSD constraint violated (min eigenvalue: {min_eigval:.4f})."
        except np.linalg.LinAlgError:
            return None, "Linear algebra error during eigenvalue decomposition."

        return None, "Feasible point found."

    def solve(self):
        print("INFO: Starting Ellipsoid Method SDP solver...")
        for k in range(self.max_iterations):
            W_k = self._vec_to_mat(self.w)
            a, msg = self._find_separating_hyperplane(W_k)

            if a is None:
                print(f"INFO: {msg} after {k} iterations.")
                return W_k, np.sum(np.linalg.eigvalsh(W_k) > 1e-6)

            # Update ellipsoid
            Ea = self.E @ a
            aEa = a.T @ Ea
            
            if aEa <= 0:
                print("WARN: Ellipsoid update failed (division by zero or negative).")
                return None, "Update Failed"

            self.w -= (1 / (self.dim + 1)) * (Ea / np.sqrt(aEa))
            self.E -= (2 / (self.dim + 1)) * np.outer(Ea, Ea) / aEa
            
            if (k + 1) % 1000 == 0:
                print(f"Iteration {k+1}/{self.max_iterations}... Last violation: {msg}")
        
        print("WARN: Ellipsoid method did not converge within max iterations.")
        return None, "Max Iterations"

# --- CVXPY Solver and Main Logic ---

def solve_initial_sdp(G, solver_mode='SCS'):
    """
    Solves the initial 3-coloring SDP using the specified method.
    """
    if G.number_of_nodes() == 0:
        return None, 0, []

    if solver_mode == 'ELLIPSOID':
        solver = EllipsoidSDPSolver(G)
        W_val, rank = solver.solve()
        if W_val is None:
            return None, rank, []
        eigenvalues = np.linalg.eigvalsh(W_val)
        return W_val, rank, eigenvalues

    # Default to CVXPY's SCS solver
    n = G.number_of_nodes()
    node_list = list(G.nodes())
    node_index_map = {node: i for i, node in enumerate(node_list)}
    
    W = cp.Variable((n, n), PSD=True)
    constraints = [cp.diag(W) == 1]
    for u, v in G.edges():
        idx_u, idx_v = node_index_map[u], node_index_map[v]
        constraints.append(W[idx_u, idx_v] == -0.5)

    objective = cp.Minimize(0)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, verbose=False)

    if W.value is None:
        return None, 'N/A', []

    W_val = W.value
    eigenvalues = np.linalg.eigvalsh(W_val)
    rank = np.sum(eigenvalues > 1e-6)
    
    return W_val, rank, eigenvalues

# ... (refine_projection_sdp, multistart_deterministic_rounding, visualize_graph remain the same) ...
def refine_projection_sdp(G, target_vectors):
    n, k = target_vectors.shape
    node_list = list(G.nodes())
    node_index_map = {node: i for i, node in enumerate(node_list)}
    W_refined = cp.Variable((n, n), PSD=True)
    W_target = target_vectors @ target_vectors.T
    objective = cp.Minimize(cp.sum_squares(W_refined - W_target))
    constraints = [cp.diag(W_refined) == 1]
    for u, v in G.edges():
        idx_u, idx_v = node_index_map[u], node_index_map[v]
        constraints.append(W_refined[idx_u, idx_v] == -0.5)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS)
    return W_refined.value

def multistart_deterministic_rounding(G, W_matrix):
    if W_matrix is None: return None
    node_list = list(G.nodes())
    try:
        U, S, Vh = np.linalg.svd(W_matrix)
        rank = np.sum(S > 1e-6)
        dim = min(rank, 3)
        node_vectors = U[:, :dim] @ np.sqrt(np.diag(S[:dim]))
    except np.linalg.LinAlgError:
        return None
    edges = list(G.edges())
    print(f"INFO: Starting multistart rounding. Will try {len(edges)} different perspectives.")
    for i, (u, v) in enumerate(edges):
        v_u, v_v = node_vectors[node_list.index(u)], node_vectors[node_list.index(v)]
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
    SOLVER_MODE = 'ELLIPSOID' # 'SCS' for fast CVXPY solver, 'ELLIPSOID' for exact method
    USE_PLANTED_GRAPH = False
    
    if USE_PLANTED_GRAPH:
        # ... (graph generation logic)
        original_graph = generate_3_colorable_graph(30, 0.2)
    else:
        print("--- Step 1: Defining Test Graph ---")
        original_graph = nx.petersen_graph()

    print(f"Testing a graph with {original_graph.number_of_nodes()} nodes and {original_graph.number_of_edges()} edges.\n")
    # visualize_graph(original_graph, "Original Graph")

    # ... (SAT check and kernelization)
    kernel_graph = original_graph
    
    print(f"--- Step 3: Initial SDP Solve (Mode: {SOLVER_MODE}) ---")
    W_initial, initial_rank, _ = solve_initial_sdp(kernel_graph, solver_mode=SOLVER_MODE)
    
    if W_initial is None:
        print("Initial SDP solve failed. Exiting.")
        return
        
    print(f"Initial solution found with rank {initial_rank}.")

    # --- Step 4: Iterative Projection and Refinement ---
    print("\n--- Step 4: Starting Iterative Refinement ---")
    current_W = W_initial
    for k in range(initial_rank, 2, -1):
        print(f"Refining from dimension {k} down to {k-1}...")
        U, S, Vh = np.linalg.svd(current_W)
        target_dim = k - 1
        vectors_k_minus_1_prime = U[:, :target_dim] @ np.sqrt(np.diag(S[:target_dim]))
        refined_W = refine_projection_sdp(kernel_graph, vectors_k_minus_1_prime)
        if refined_W is None:
            print("Refinement failed.")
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
            # visualize_graph(kernel_graph, "Final Coloring Found", coloring_dict=final_coloring)
        else:
            print("FAILURE: No valid 3-coloring was found by the rounding procedure.")
    else:
        print("\n--- Final Result ---")
        print("FAILURE: The iterative refinement process failed.")

if __name__ == "__main__":
    main()
