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

def project_onto_graph_constraints(G, X_k):
    """
    Finds the matrix Y in the set of graph constraints that is closest
    to the given matrix X_k.
    """
    n = G.number_of_nodes()
    Y = cp.Variable((n, n), symmetric=True)
    objective = cp.Minimize(cp.sum_squares(Y - X_k))
    constraints = [cp.diag(Y) == 1]
    for i, j in G.edges():
        constraints.append(Y[i, j] == -0.5)
    problem = cp.Problem(objective, constraints)
    problem.solve(solver=cp.SCS, verbose=False)
    return Y.value

def project_onto_rank2(Y_k):
    """
    Finds the best rank-2 approximation of the matrix Y_k using SVD.
    """
    U, S, Vt = np.linalg.svd(Y_k)
    S_approx = np.zeros_like(S)
    S_approx[:2] = S[:2]
    return U @ np.diag(S_approx) @ Vt

def run_alternating_projections(G, num_iterations):
    """
    Runs the alternating projections algorithm and returns the history of
    distances between projections.
    """
    n = G.number_of_nodes()
    V = np.random.randn(n, 2)
    X_k = V @ V.T
    diag_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(X_k) + 1e-9))
    X_k = diag_inv_sqrt @ X_k @ diag_inv_sqrt
    
    distances = []
    
    for _ in tqdm(range(num_iterations), desc="Alternating Projections"):
        Y_k = project_onto_graph_constraints(G, X_k)
        if Y_k is None:
            distances.extend([np.nan] * (num_iterations - len(distances)))
            break
        distance = np.linalg.norm(X_k - Y_k, 'fro')
        distances.append(distance)
        X_k = project_onto_rank2(Y_k)
        
    return distances

def main():
    """
    Main function to analyze the convergence rate of the alternating
    projections algorithm.
    """
    # --- PARAMETERS ---
    NUM_ITERATIONS = 100
    N_VAL = 50
    P_VAL = 0.14
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable = generate_planted_3_colorable_graph(N_VAL, P_VAL)
    g_non_3_colorable = generate_non_3_colorable_graph(N_VAL, P_VAL)

    if g_3_colorable is None or g_non_3_colorable is None:
        print("Failed to generate valid graphs. Try different parameters.")
        return

    # --- Run Simulations ---
    print("\n--- Running Simulation for Random 3-Colorable Graph ---")
    distances1 = run_alternating_projections(g_3_colorable, NUM_ITERATIONS)
    
    print("\n--- Running Simulation for Random Non-3-Colorable Graph ---")
    distances2 = run_alternating_projections(g_non_3_colorable, NUM_ITERATIONS)

    # --- Calculate Convergence Ratios ---
    # Ratio = Φ(k+1) / Φ(k)
    # We ignore the first few steps as they can be noisy.
    ratio1 = np.array(distances1[11:]) / np.array(distances1[10:-1])
    ratio2 = np.array(distances2[11:]) / np.array(distances2[10:-1])

    # --- Plot Results ---
    print("\n--- Plotting Results ---")
    plt.figure(figsize=(10, 7))
    plt.plot(range(10, len(ratio1) + 10), ratio1, label='Random 3-Colorable Graph', color='royalblue', marker='o')
    plt.plot(range(10, len(ratio2) + 10), ratio2, label='Random Non-3-Colorable Graph', color='firebrick', marker='x')
    
    plt.axhline(y=1.0, color='gray', linestyle='--', label='Stalled (Ratio = 1.0)')
    plt.title("Convergence Rate of Alternating Projections", fontsize=16)
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel("Convergence Ratio (Φ(k+1) / Φ(k))", fontsize=12)
    plt.grid(True)
    plt.legend()
    plt.ylim(top=1.05) # Set y-limit to focus on the interesting region near 1.0
    plt.show()

if __name__ == '__main__':
    main()
