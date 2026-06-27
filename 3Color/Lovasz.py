import networkx as nx
import numpy as np
import random
import cvxpy as cp
import pycosat

def verify_k_colorability_with_sat(G, k):
    """
    Uses the pycosat SAT solver to formally verify if a graph is k-colorable.
    """
    var = lambda i, c: i * k + c + 1
    clauses = []
    for i in G.nodes():
        clauses.append([var(i, c) for c in range(k)])
        for c1 in range(k):
            for c2 in range(c1 + 1, k):
                clauses.append([-var(i, c1), -var(i, c2)])
    for u, v in G.edges():
        for c in range(k):
            clauses.append([-var(u, c), -var(v, c)])
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def generate_planted_3_colorable_graph(n, m):
    """
    Generates a random, CONNECTED, non-bipartite graph with a planted 
    3-coloring and a specific number of edges.
    """
    print(f"Attempting to generate a 3-colorable graph with n={n}, m={m}...")
    max_attempts = 1000
    for i in range(max_attempts):
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        partitions = [[] for _ in range(3)]
        for node_idx in range(n):
            partitions[random.randint(0, 2)].append(node_idx)

        if any(len(part) == 0 for part in partitions):
            continue
        
        possible_edges = []
        for u in range(n):
            for v in range(u + 1, n):
                color_u, color_v = -1, -1
                for color_index in range(3):
                    if u in partitions[color_index]: color_u = color_index
                    if v in partitions[color_index]: color_v = color_index
                
                if color_u != color_v:
                    possible_edges.append((u, v))
        
        if len(possible_edges) < m:
            continue

        random.shuffle(possible_edges)
        edges_to_add = possible_edges[:m]
        G.add_edges_from(edges_to_add)
        
        if nx.is_connected(G) and G.number_of_edges() == m and not nx.is_bipartite(G):
             if verify_k_colorability_with_sat(G, 3):
                print(f"Success! Found a valid graph on attempt {i+1}.")
                return G
            
    return None

def calculate_lovasz_theta(G):
    """
    Calculates the Lovász number ϑ(G) by solving a semidefinite program.
    """
    n = G.number_of_nodes()
    print(f"Calculating Lovász Theta for graph with {n} nodes and {G.number_of_edges()} edges...")
    
    # Create a symmetric matrix variable of size n x n.
    X = cp.Variable((n, n), symmetric=True)
    
    # Define the objective function: maximize the sum of all entries.
    objective = cp.Maximize(cp.sum(X))
    
    # Define the constraints
    constraints = [
        # The matrix X must be positive semidefinite.
        X >> 0,
        
        # The diagonal entries must all be 1.
        cp.diag(X) == 1,
        
        # For every pair of non-adjacent vertices (i, j), the corresponding
        # entry in X must be 0.
        # Note: This is applied to the original graph G, not its complement.
    ]
    
    # Get the adjacency matrix of the original graph to find non-edges
    A = nx.to_numpy_array(G)
    for i in range(n):
        for j in range(i + 1, n):
            # If there is NOT an edge between i and j in G, and i!=j
            if A[i, j] == 0:
                constraints.append(X[i, j] == 0)

    # Formulate and solve the problem
    problem = cp.Problem(objective, constraints)
    # Using the SCS solver is recommended for this type of problem
    problem.solve(solver=cp.SCS)
    
    return problem.value

def main():
    """
    Main function to test the Lovász Theta bound on colorability.
    """
    # --- PARAMETERS ---
    N_VAL = 11
    M_VAL = 20
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable = generate_planted_3_colorable_graph(N_VAL, M_VAL)
    g_grotzsch = nx.mycielski_graph(4) # A known 4-chromatic graph

    if g_3_colorable is None:
        print(f"Failed to generate a 3-colorable graph with n={N_VAL}, m={M_VAL}. Try again.")
        return

    # --- Calculate Complements ---
    g_3_colorable_complement = nx.complement(g_3_colorable)
    g_grotzsch_complement = nx.complement(g_grotzsch)

    # --- Calculate Lovász Theta for the Complements ---
    print("\n--- Analyzing 3-Colorable Graph ---")
    theta1 = calculate_lovasz_theta(g_3_colorable_complement)
    
    print("\n--- Analyzing Grötzsch Graph (4-Chromatic) ---")
    theta2 = calculate_lovasz_theta(g_grotzsch_complement)

    # --- Print Results and Test Hypothesis ---
    print("\n" + "="*40)
    print("--- Lovász Theta Function Results ---")
    print("="*40)
    
    print(f"\nFor Planted 3-Colorable Graph (χ(G) = 3):")
    print(f"  Lovász Theta of Complement, ϑ(G_bar) = {theta1:.4f}")
    if theta1 < 4:
        print("  Result: ϑ(G_bar) < 4. The bound is consistent with the graph being 3-colorable.")
    else:
        print("  Result: ϑ(G_bar) >= 4. The bound is too loose to certify 3-colorability.")

    print(f"\nFor Grötzsch Graph (χ(G) = 4):")
    print(f"  Lovász Theta of Complement, ϑ(G_bar) = {theta2:.4f}")
    if theta2 >= 4:
        print("  Result: ϑ(G_bar) >= 4. The bound is consistent with the graph being non-3-colorable.")
    else:
        print("  Result: ϑ(G_bar) < 4. The bound is too loose to rule out 3-colorability.")


if __name__ == '__main__':
    main()
