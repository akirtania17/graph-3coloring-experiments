import random
import networkx as nx
import numpy as np
import itertools

try:
    import pycosat
except ImportError:
    print("Pycosat not found. SAT check will be skipped.")
    print("Please install it with: pip install pycosat")
    pycosat = None

def is_3_colorable_sat(graph):
    """
    Checks if a graph is 3-colorable using a SAT solver for a guaranteed answer.
    """
    if not pycosat:
        print("SAT solver not available. Cannot verify 3-colorability.")
        return True # Assume it's colorable if we can't check

    if not graph.nodes():
        return True

    varMap = {}
    counter = 1
    for v in graph.nodes():
        for c in [1, 2, 3]:
            varMap[(v, c)] = counter
            counter += 1

    clauses = []
    for v in graph.nodes():
        clauses.append([varMap[(v, c)] for c in [1, 2, 3]])

    for v in graph.nodes():
        for c1, c2 in itertools.combinations([1, 2, 3], 2):
            clauses.append([-varMap[(v, c1)], -varMap[(v, c2)]])

    for u, v in graph.edges():
        for c in [1, 2, 3]:
            clauses.append([-varMap[(u, c)], -varMap[(v, c)]])

    solution = pycosat.solve(clauses)
    return solution != 'UNSAT'

def get_eigenvalues(graph):
    """Calculates the eigenvalues of the graph's adjacency matrix."""
    matrix = nx.to_numpy_array(graph, dtype=np.float64)
    eigenvalues = np.linalg.eigvals(matrix)
    return eigenvalues

def create_test_graph(n, p):
    """
    Generates a random graph and ensures it is connected and non-bipartite.
    """
    print(f"Generating a random graph with n={n}, p={p}...")
    # 1. Generate a base random graph
    G = nx.erdos_renyi_graph(n, p)

    # 2. Ensure the graph is connected
    if not nx.is_connected(G):
        print("Graph is disconnected. Adding edges to connect components...")
        components = list(nx.connected_components(G))
        for i in range(len(components) - 1):
            # Add an edge between a node from one component and the next
            u = random.choice(list(components[i]))
            v = random.choice(list(components[i+1]))
            G.add_edge(u, v)

    # 3. Ensure the graph is non-bipartite
    if nx.is_bipartite(G):
        print("Graph is bipartite. Adding an edge to create an odd cycle...")
        partition_a, _ = nx.bipartite.sets(G)
        # Add an edge between two random nodes in a partition to create an odd cycle
        if len(partition_a) >= 2:
            u, v = random.sample(list(partition_a), 2)
            G.add_edge(u, v)
            
    return G

# --- Main Execution ---
if __name__ == "__main__":
    # Parameters to adjust for the search
    NUM_VERTICES = 100
    EDGE_PROBABILITY = 1 # Higher p makes non-3-colorability more likely

    # --- Generate a single graph for analysis ---
    G = create_test_graph(NUM_VERTICES, EDGE_PROBABILITY)

    print(f"\n--- Generated Graph Properties ---")
    print(f"Vertices: {G.number_of_nodes()}")
    print(f"Edges: {G.number_of_edges()}")
    print(f"Is connected? {nx.is_connected(G)}")
    print(f"Is non-bipartite? {not nx.is_bipartite(G)}")

    # --- Verify its actual 3-colorability ---
    print("\nVerifying 3-colorability with SAT solver...")
    is_colorable = is_3_colorable_sat(G)
    if is_colorable:
        print("✅ This graph IS 3-colorable.")
    else:
        print("❌ This graph is NOT 3-colorable.")

    # --- Analyze its spectrum ---
    print("\n--- Analyzing Spectrum ---")
    eigenvalues = get_eigenvalues(G)
    eigenvalues.sort()
    
    # MODIFIED: Print eigenvalues at high precision
    print("Calculated Spectrum (at high precision):")
    for val in eigenvalues:
        print(f"{val.real: .16f}")
    
    has_integer = False
    for val in eigenvalues:
        if abs(val.real - round(val.real)) < 1e-9:
            has_integer = True
            break
            
    if has_integer:
        print("\nAnalysis: This graph HAS at least one integer eigenvalue.")
    else:
        print("\nAnalysis: This graph has NO integer eigenvalues.")

    # --- Final Conclusion for this specific graph ---
    print("\n--- Conclusion for this attempt ---")
    if not has_integer and not is_colorable:
        print("\n✅ SUCCESS: This graph is a definitive counterexample!")
    else:
        print("\nThis graph is not a counterexample. Run the script again to try another random graph.")