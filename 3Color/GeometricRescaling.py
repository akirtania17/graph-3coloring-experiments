import networkx as nx
import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
import random
from sympy import Matrix, Rational
from fractions import Fraction

try:
    import pycosat
except ImportError:
    pycosat = None

# [existing functions omitted for brevity — unchanged code above remains intact]


def solve_geometric_rescaling_sdp(G, max_iter=500):
    n = G.number_of_nodes()
    if n == 0:
        return None

    node_list = list(G.nodes())
    index_map = {node: i for i, node in enumerate(node_list)}

    W = Matrix.eye(n)
    constraints = []
    for i in range(n):
        constraints.append((i, i, Rational(1)))
    for u, v in G.edges():
        i, j = index_map[u], index_map[v]
        constraints.append((i, j, Rational(-1, 2)))

    def is_feasible(W):
        for i, j, val in constraints:
            if W[i, j] != val:
                return False, (i, j, val)
        try:
            eigs = W.eigenvals()
            return all(eig >= 0 for eig in eigs.keys()), None
        except:
            return False, ('eigen', None, None)

    def separating_hyperplane(W, violation):
        i, j, val = violation
        n = W.shape[0]
        A = Matrix.zeros(n, n)
        A[i, j] = Rational(1)
        A[j, i] = Rational(1) if i != j else A[j, i]
        b = val * 2
        return A, b

    radius = Rational(2)
    for iter_num in range(max_iter):
        feasible, violation = is_feasible(W)
        if feasible:
            print(f"[GR] Found feasible solution in {iter_num} iterations.")
            W_numeric = np.array(W).astype(np.float64)
            return W_numeric

        A, b = separating_hyperplane(W, violation)
        eta = Rational(1, max_iter)
        W = W - eta * A
        W = (W + W.T) / 2

        if iter_num % 50 == 0:
            print(f"[GR] Iter {iter_num}: violated constraint {violation}.")

    print("[GR] Failed to find feasible SDP solution via geometric rescaling.")
    return None


def main():
    USE_PLANTED_GRAPH = True
    USE_GEOMETRIC_RESCALING = False  # NEW FLAG

    if USE_PLANTED_GRAPH:
        print("--- Step 1: Generating Planted Graph ---")
        NUM_NODES = 30
        EDGE_DENSITY = 0.2
        original_graph = generate_3_colorable_graph(NUM_NODES, EDGE_DENSITY)
    else:
        print("--- Step 1: Defining Test Graph ---")
        original_graph = nx.petersen_graph()

    print(f"Testing a graph with {original_graph.number_of_nodes()} nodes and {original_graph.number_of_edges()} edges.\n")
    visualize_graph(original_graph, "Original Graph")

    print("--- Diagnostic: SAT Solver Check ---")
    if pycosat:
        is_3_colorable = is_k_colorable_sat(original_graph, 3)
        print(f"SAT Solver Result (3-coloring): The graph is {'3-colorable' if is_3_colorable else 'NOT 3-colorable' }.")
    else:
        print("INFO: `pycosat` not found. Skipping SAT solver check.\n")

    print("--- Step 2: Kernelizing Graph ---")
    kernel_graph, log = kernelize_graph(original_graph)
    for entry in log:
        print(entry)
    print(f"Number of nodes in kernelized graph: {kernel_graph.number_of_nodes()}\n")

    if USE_GEOMETRIC_RESCALING:
        print("--- Step 3: Geometric Rescaling SDP Solve ---")
        W_gr = solve_geometric_rescaling_sdp(kernel_graph)
        if W_gr is not None:
            print("--- Step 4: Final Rounding ---")
            final_coloring = multistart_deterministic_rounding(kernel_graph, W_gr)
            if final_coloring:
                print("SUCCESS: A valid 3-coloring was found.")
                visualize_graph(kernel_graph, "Final Coloring Found", coloring_dict=final_coloring)
            else:
                print("FAILURE: Rounding failed to find a valid coloring.")
        else:
            print("FAILURE: Geometric rescaling did not find a feasible solution.")
        return

    print("--- Step 3: Initial SDP Solve (Rigid Model) ---")
    W_initial, initial_rank, _ = solve_initial_sdp(kernel_graph)

    if W_initial is None:
        print("Initial SDP solve failed. Exiting.")
        return

    print(f"Initial solution found with rank {initial_rank}.")
    print("\n--- Step 4: Starting Iterative Refinement ---")

    current_W = W_initial
    current_rank = initial_rank

    for k in range(current_rank, 2, -1):
        print(f"Refining from dimension {k} down to {k-1}...")
        U, S, Vh = np.linalg.svd(current_W)
        target_dim = k - 1
        vectors_k_minus_1_prime = U[:, :target_dim] @ np.sqrt(np.diag(S[:target_dim]))
        refined_W = refine_projection_sdp(kernel_graph, vectors_k_minus_1_prime)

        if refined_W is None:
            print("Refinement failed. Aborting iterative process.")
            current_W = None
            break

        current_W = refined_W
        new_rank = np.sum(np.linalg.eigvalsh(current_W) > 1e-6)
        print(f"Refinement complete. New rank is {new_rank}.")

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