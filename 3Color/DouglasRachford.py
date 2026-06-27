import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import cvxpy as cp
import pycosat

def verify_3_colorability_with_sat(G):
    """
    Uses the pycosat SAT solver to formally verify if a graph is 3-colorable.
    """
    var = lambda i, c: i * 3 + c + 1
    clauses = []
    for i in G.nodes():
        clauses.append([var(i, 0), var(i, 1), var(i, 2)])
        clauses.append([-var(i, 0), -var(i, 1)])
        clauses.append([-var(i, 0), -var(i, 2)])
        clauses.append([-var(i, 1), -var(i, 2)])
    for u, v in G.edges():
        clauses.append([-var(u, 0), -var(v, 0)])
        clauses.append([-var(u, 1), -var(v, 1)])
        clauses.append([-var(u, 2), -var(v, 2)])
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def generate_planted_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-bipartite graph by planting a
    guaranteed 3-coloring.
    """
    max_attempts = 1000
    for _ in range(max_attempts):
        partitions = [[] for _ in range(3)]
        colors = {}
        for node_idx in range(n):
            color = random.randint(0, 2)
            partitions[color].append(node_idx)
            colors[node_idx] = color
        if any(len(part) == 0 for part in partitions):
            continue
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for u in range(n):
            for v in range(u + 1, n):
                if colors[u] != colors[v] and random.random() < p:
                    G.add_edge(u, v)
        if nx.is_connected(G) and not nx.is_bipartite(G):
            return G
    return None

def generate_non_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-3-colorable graph by using a
    SAT solver to verify its properties.
    """
    max_attempts = 1000
    for _ in range(max_attempts):
        G = nx.gnp_random_graph(n, p)
        if nx.is_connected(G) and not verify_3_colorability_with_sat(G):
            return G
    return None

def project_onto_graph_constraints(G, Z_k):
    """
    Finds the matrix X in the set of graph constraints that is closest
    to the given matrix Z_k. This is a convex optimization problem.
    """
    n = G.number_of_nodes()
    X = cp.Variable((n, n), symmetric=True)
    
    # Objective: Minimize the Frobenius norm of the difference ||X - Z_k||
    objective = cp.Minimize(cp.sum_squares(X - Z_k))
    
    # Constraints for a valid Gram matrix for 3-coloring
    constraints = [
        cp.diag(X) == 1,
    ]
    for i, j in G.edges():
        constraints.append(X[i, j] == -0.5)
        
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, verbose=False)
    
    if X.value is None:
        return None # Infeasible
        
    return X.value

def project_onto_rank2(Y_k):
    """
    Finds the best rank-2 approximation of the matrix Y_k using SVD.
    """
    U, S, Vt = np.linalg.svd(Y_k)
    
    # Keep the top 2 singular values and set the rest to zero
    S_approx = np.zeros_like(S)
    S_approx[:2] = S[:2]
    
    # Reconstruct the rank-2 matrix
    X_k_plus_1 = U @ np.diag(S_approx) @ Vt
    return X_k_plus_1

def run_douglas_rachford(G, num_iterations):
    """
    Runs the Douglas-Rachford splitting algorithm to find a rank-2 solution.
    """
    n = G.number_of_nodes()
    
    # 1. Start with an arbitrary matrix z_0
    z_k = np.random.randn(n, n)
    z_k = (z_k + z_k.T) / 2 # Symmetrize
    
    step_sizes = []
    x_k = np.zeros((n, n)) # Initialize x_k

    for k in tqdm(range(num_iterations), desc="Douglas-Rachford"):
        # Store the previous projection
        x_prev = x_k
        
        # Step A: Project z_k onto the graph constraints to get x_k
        x_k = project_onto_graph_constraints(G, z_k)
        
        if x_k is None:
            print("Projection onto graph constraints failed (infeasible).")
            step_sizes.extend([np.nan] * (num_iterations - len(step_sizes)))
            break
            
        # Step B: Reflect z_k through x_k
        z_prime_k = 2 * x_k - z_k
        
        # Step C: Project the reflection onto the rank-2 constraint
        y_k = project_onto_rank2(z_prime_k)
        
        # Step D: Reflect z'_k through y_k
        z_double_prime_k = 2 * y_k - z_prime_k
        
        # Step E: Average to get the next z
        z_k = (z_k + z_double_prime_k) / 2
        
        # The sequence of interest is x_k. Measure the step size.
        if k > 0: # We need a previous step to measure the size
            step_size = np.linalg.norm(x_k - x_prev, 'fro')
            step_sizes.append(step_size)
        
    return step_sizes

def main():
    """
    Main function to run the Douglas-Rachford splitting analysis on random graphs.
    """
    # --- PARAMETERS ---
    NUM_ITERATIONS = 1000
    N_VAL = 100
    P_VAL = 0.12
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable = generate_planted_3_colorable_graph(N_VAL, P_VAL)
    g_non_3_colorable = generate_non_3_colorable_graph(N_VAL, P_VAL)

    if g_3_colorable is None or g_non_3_colorable is None:
        print("Failed to generate valid graphs. Try different parameters.")
        return

    print(f"Graph 1: Random 3-Colorable (Nodes: {g_3_colorable.number_of_nodes()}, Edges: {g_3_colorable.number_of_edges()})")
    print(f"Graph 2: Random Non-3-Colorable (Nodes: {g_non_3_colorable.number_of_nodes()}, Edges: {g_non_3_colorable.number_of_edges()})")

    # --- Run Simulations ---
    print("\n--- Running Simulation for Random 3-Colorable Graph ---")
    steps1 = run_douglas_rachford(g_3_colorable, NUM_ITERATIONS)
    
    print("\n--- Running Simulation for Random Non-3-Colorable Graph ---")
    steps2 = run_douglas_rachford(g_non_3_colorable, NUM_ITERATIONS)

    # --- Plot Results ---
    print("\n--- Plotting Results ---")
    plt.figure(figsize=(10, 7))
    # We plot from iteration 1 onwards, as step size is measured between steps
    plt.plot(range(1, len(steps1) + 1), steps1, label='Random 3-Colorable Graph', color='royalblue', marker='o')
    plt.plot(range(1, len(steps2) + 1), steps2, label='Random Non-3-Colorable Graph', color='firebrick', marker='x')
    
    plt.yscale('log') # Use a log scale to see convergence to zero
    plt.title("Convergence of Douglas-Rachford Splitting", fontsize=16)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Step Size ||x_k+1 - x_k|| (log scale)", fontsize=12)
    plt.grid(True, which="both")
    plt.legend()
    plt.show()

if __name__ == '__main__':
    main()
