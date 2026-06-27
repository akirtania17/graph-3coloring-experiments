import networkx as nx
import numpy as np
import pycosat
import random

def is_3_colorable(G):
    """
    Checks if a graph is 3-colorable using a SAT solver.

    This function translates the 3-coloring problem into a boolean
    satisfiability (SAT) problem and uses pycosat to solve it.

    Args:
        G: A networkx Graph object.

    Returns:
        True if the graph is 3-colorable, False otherwise.
    """
    if not G.nodes:
        return True

    nodes = list(G.nodes())
    node_map = {node: i for i, node in enumerate(nodes)}
    num_vars_per_node = 3
    clauses = []

    for i in range(len(nodes)):
        # Variable for node i having color c is: i * num_vars_per_node + c + 1
        v = lambda c: i * num_vars_per_node + c + 1
        
        # Clause 1: Each node must have at least one color.
        clauses.append([v(0), v(1), v(2)])

        # Clause 2: Each node cannot have more than one color.
        clauses.append([-v(0), -v(1)])
        clauses.append([-v(0), -v(2)])
        clauses.append([-v(1), -v(2)])

    # Clause 3: Adjacent nodes must have different colors.
    for u_node, v_node in G.edges():
        u = node_map[u_node]
        v = node_map[v_node]
        u_var = lambda c: u * num_vars_per_node + c + 1
        v_var = lambda c: v * num_vars_per_node + c + 1

        for c in range(num_vars_per_node):
            clauses.append([-u_var(c), -v_var(c)])

    # Solve the SAT problem
    solution = pycosat.solve(clauses)
    return solution != 'UNSAT'


def plant_graph(num_nodes: int, p_edge: float):
    """
    Generates a random graph that is confirmed to be connected, 
    non-bipartite, and 3-colorable using a SAT solver.

    Args:
        num_nodes: The number of vertices in the graph.
        p_edge: The probability of an edge between any two nodes.

    Returns:
        A networkx Graph object with the desired properties.
    """
    print("Searching for a suitable graph...")
    while True:
        # Generate a random graph
        G = nx.gnp_random_graph(num_nodes, p_edge)
        
        # Check properties. The SAT check is the most expensive, so do it last.
        if nx.is_connected(G) and not nx.is_bipartite(G):
            if is_3_colorable(G):
                print("Found a graph that meets all criteria!")
                return G


def main():
    """
    Main function to generate a graph and compute its spectral properties.
    """
    # --- Parameters ---
    NUM_VERTICES = 20
    # Probability of an edge. Higher p makes finding a 3-colorable graph harder.
    EDGE_PROBABILITY = 0.9

    # --- Generate Graph ---
    G = plant_graph(NUM_VERTICES, EDGE_PROBABILITY)
    if G is None:
        return

    print("\n--- Graph Properties ---")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    print(f"Connected: {nx.is_connected(G)}")
    print(f"Bipartite: {nx.is_bipartite(G)}")
    print(f"3-Colorable (verified by SAT): True")
    
    # --- Calculations ---
    A = nx.to_numpy_array(G)
    degrees = [val for (node, val) in G.degree()]
    D = np.diag(degrees)
    Q = D + A
    spectrum = np.linalg.eigvalsh(Q)
    
    # --- Output ---
    np.set_printoptions(precision=3, suppress=True)
    
    print("\n--- 1-Laplacian Matrix (Q) ---")
    print(Q)
    
    print("\n--- Spectrum of 1-Laplacian (Sorted Eigenvalues) ---")
    print(spectrum)


if __name__ == "__main__":
    main()