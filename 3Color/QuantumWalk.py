import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from scipy.linalg import block_diag
import seaborn as sns
import pycosat

def verify_k_colorability_with_sat(G, k):
    """
    Uses the pycosat SAT solver to formally verify if a graph is k-colorable.
    """
    var = lambda i, c: i * k + c + 1
    clauses = get_sat_clauses(G, k)
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def get_coloring_from_sat(G, k):
    """
    Uses the pycosat SAT solver to find a valid k-coloring.
    """
    var = lambda i, c: i * k + c + 1
    clauses = get_sat_clauses(G, k)
    solution = pycosat.solve(clauses)
    coloring = {}
    if solution != "UNSAT":
        for literal in solution:
            if literal > 0:
                node = (literal - 1) // k
                color = (literal - 1) % k
                coloring[node] = color
    return coloring

def generate_planted_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-bipartite graph with a planted 
    3-coloring using an edge probability p.
    """
    print(f"Attempting to generate a 3-colorable graph with n={n}, p={p}...")
    max_attempts = 1000
    for i in range(max_attempts):
        G = nx.Graph()
        G.add_nodes_from(range(n))
        
        partitions = [[] for _ in range(3)]
        for node_idx in range(n):
            partitions[random.randint(0, 2)].append(node_idx)

        if any(len(part) == 0 for part in partitions):
            continue
        
        for u in range(n):
            for v in range(u + 1, n):
                color_u, color_v = -1, -1
                for color_index in range(3):
                    if u in partitions[color_index]: color_u = color_index
                    if v in partitions[color_index]: color_v = color_index
                
                if color_u != color_v and random.random() < p:
                    G.add_edge(u, v)
        
        if nx.is_connected(G) and not nx.is_bipartite(G):
            print(f"Success! Found a valid graph on attempt {i+1}.")
            coloring = {node: color for color, part in enumerate(partitions) for node in part}
            return G, coloring
            
    return None, None

def generate_non_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-3-colorable graph by planting a K4.
    """
    print(f"Attempting to generate a non-3-colorable graph with n={n}, p={p}...")
    max_attempts = 1000
    for _ in range(max_attempts):
        G = nx.gnp_random_graph(n, p)
        if n < 4:
            print("Warning: n < 4, creating a K4 which will have more than n nodes.")
        for i in range(4):
            for j in range(i + 1, 4):
                if not G.has_edge(i, j):
                    G.add_edge(i, j)
        
        if nx.is_connected(G) and not verify_k_colorability_with_sat(G, 3):
            return G, {i: i % 4 for i in G.nodes()} # Return a placeholder coloring
            
    return None, None


def get_sat_clauses(G, k):
    """Helper function to generate SAT clauses for k-coloring."""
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
    return clauses

def construct_grover_quantum_walk_operator(G):
    """
    Constructs the Unitary Evolution Operator (U) for a Coined Quantum Walk
    on a graph using a Grover diffusion coin. Handles non-regular graphs.
    """
    print(f"Constructing Grover Quantum Walk Operator for graph with {G.number_of_nodes()} nodes...")
    
    directed_edges = []
    for u, v in G.edges():
        directed_edges.extend([(u, v), (v, u)])
    
    edge_to_idx = {edge: i for i, edge in enumerate(directed_edges)}
    dim = len(directed_edges)

    coin_blocks = []
    for node in sorted(G.nodes()):
        degree = G.degree[node]
        if degree > 0:
            J = np.full((degree, degree), 1/degree)
            grover_coin = 2 * J - np.identity(degree)
            coin_blocks.append(grover_coin)
    
    C_prime = block_diag(*coin_blocks)
    
    C = np.zeros((dim, dim), dtype=complex)
    node_edge_map = {node: [] for node in G.nodes()}
    for i, (u,v) in enumerate(directed_edges):
        node_edge_map[v].append(i)
        
    perm_indices = []
    for node in sorted(G.nodes()):
        perm_indices.extend(node_edge_map[node])
        
    P = np.eye(dim)[perm_indices]
    C = P.T @ C_prime @ P

    S = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        u, v = directed_edges[i]
        target_idx = edge_to_idx[(v, u)]
        S[target_idx, i] = 1

    U = S @ C
    return U, directed_edges

def plot_nodal_distribution(G, coloring, directed_edges, eigenvector, ax, title):
    """
    Calculates and plots the probability distribution over the nodes for a
    given eigenvector (stationary state).
    """
    node_probabilities = {node: 0.0 for node in G.nodes()}
    
    for i, (u, v) in enumerate(directed_edges):
        prob = np.abs(eigenvector[i])**2
        node_probabilities[u] += prob
        
    nodes = list(node_probabilities.keys())
    probabilities = list(node_probabilities.values())
    
    # Normalize probabilities to sum to 1
    total_prob = sum(probabilities)
    if total_prob > 0:
        probabilities = [p / total_prob for p in probabilities]
        
    bar_colors = [plt.cm.viridis(coloring.get(node, 0) / 3.0) for node in nodes]
    
    ax.bar(nodes, probabilities, color=bar_colors)
    ax.set_title(title, fontsize=14)
    ax.set_xlabel("Node ID")
    ax.set_ylabel("Probability")
    ax.set_xticks(nodes)
    ax.grid(True, axis='y')

def main():
    """
    Main function to run the quantum walk with Grover coin analysis.
    """
    # --- PARAMETERS ---
    N_VAL = 100
    P_VAL = 0.2
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable, c_3_colorable = generate_planted_3_colorable_graph(N_VAL, P_VAL)
    g_non_3_colorable, c_non_3_colorable = generate_non_3_colorable_graph(N_VAL, P_VAL)

    if g_3_colorable is None or g_non_3_colorable is None:
        print(f"Failed to generate valid graphs with n={N_VAL}, p={P_VAL}. Try again.")
        return

    # --- Construct Operators and Find Eigenvectors ---
    U1, directed_edges1 = construct_grover_quantum_walk_operator(g_3_colorable)
    eigvals1, eigvecs1 = np.linalg.eig(U1)

    U2, directed_edges2 = construct_grover_quantum_walk_operator(g_non_3_colorable)
    eigvals2, eigvecs2 = np.linalg.eig(U2)
    
    # --- Select an eigenvector to analyze for each graph ---
    idx1 = (np.abs(eigvals1 - (-1.0))).argmin()
    selected_eigenvector1 = eigvecs1[:, idx1]

    idx2 = (np.abs(eigvals2 - (-1.0))).argmin()
    selected_eigenvector2 = eigvecs2[:, idx2]

    # --- Plot Results ---
    print("\n--- Plotting Nodal Probability Distributions ---")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    
    plot_nodal_distribution(g_3_colorable, c_3_colorable, directed_edges1, selected_eigenvector1, ax1,
                           "Planted 3-Colorable Graph: Nodal Distribution")
                           
    plot_nodal_distribution(g_non_3_colorable, c_non_3_colorable, directed_edges2, selected_eigenvector2, ax2,
                           "Non-3-Colorable Graph (with K4): Nodal Distribution")

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
