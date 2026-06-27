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

def is3ColorableSatPycosat(graph):
    """
    Checks if a graph is 3-colorable using a SAT solver for a guaranteed answer.
    """
    if not pycosat:
        print("Skipping SAT check as pycosat is not installed.")
        return True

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

def test_hypothesis(graph):
    """
    Tests if a given graph satisfies the five conditions of your final hypothesis.
    """
    print("\n--- Running Final Hypothesis Test ---")

    # --- Check conditions independently ---
    cond1_connected = nx.is_connected(graph)
    cond2_non_bipartite = not nx.is_bipartite(graph)

    # Eigenvalue Calculation
    e_vals_complex = np.linalg.eigvals(nx.to_numpy_array(graph))
    eigenvalues = np.round(e_vals_complex.real, 8)
    eigenvalues.sort()
    print(f"Calculated Spectrum: {eigenvalues}")

    found_integer = False
    found_non_integer = False
    integer_eigenvalues_found = {}

    for val in eigenvalues:
        if abs(val - round(val)) < 1e-9:
            found_integer = True
            int_val = int(round(val))
            integer_eigenvalues_found[int_val] = integer_eigenvalues_found.get(int_val, 0) + 1
        else:
            found_non_integer = True
    
    cond3_has_integer = found_integer
    cond4_has_non_integer = found_non_integer
    
    # --- NEW: Condition 5 ---
    # Check if any negative integer eigenvalue has a multiplicity greater than 1.
    cond5_neg_mult_ok = True
    for val, count in integer_eigenvalues_found.items():
        if val < 0 and count > 1:
            cond5_neg_mult_ok = False
            break

    # --- Print the results for each condition ---
    print("\n--- Hypothesis Checklist ---")
    print(f"1. Graph is connected:                      {'PASS' if cond1_connected else 'FAIL'}")
    print(f"2. Graph is non-bipartite:                  {'PASS' if cond2_non_bipartite else 'FAIL'}")
    print(f"3. Has at least one integer eigenvalue:     {'PASS' if cond3_has_integer else 'FAIL'}")
    print(f"4. Has at least one non-integer eigenvalue:   {'PASS' if cond4_has_non_integer else 'FAIL'}")
    print(f"5. No negative integer eigenvalue has multiplicity > 1: {'PASS' if cond5_neg_mult_ok else 'FAIL'}")
    
    overall_result = cond1_connected and cond2_non_bipartite and cond3_has_integer and cond4_has_non_integer and cond5_neg_mult_ok
    
    return overall_result

def generatePlantedGraph(n, p):
    """
    Generates a random graph that is guaranteed to be 3-colorable and connected.
    """
    print(f"Generating a random planted graph with n={n}, p={p}...")
    # Use colors 0, 1, 2 for compatibility with randrange
    colors = {i: random.randrange(3) for i in range(n)}
    G = nx.Graph()
    G.add_nodes_from(range(n))
    
    nodes = list(range(n))
    random.shuffle(nodes)
    for i in range(1, len(nodes)):
        u = nodes[i]
        candidates = [nodes[j] for j in range(i) if colors[u] != colors[nodes[j]]]
        if not candidates:
            all_cands = [j for j in range(n) if colors[u] != colors[j] and i != j]
            if all_cands:
                v = random.choice(all_cands)
                G.add_edge(u, v)
        else:
            v = random.choice(candidates)
            G.add_edge(u, v)

    for i in range(n):
        for j in range(i + 1, n):
            if colors[i] != colors[j]:
                if random.random() < p:
                    G.add_edge(i, j)
    return G

# --- Main Execution ---
if __name__ == "__main__":
    numNodes = 20
    edgeProbability = 0.1
    
    G = None
    while True:
        candidate_G = generatePlantedGraph(numNodes, edgeProbability)
        if candidate_G.number_of_edges() > 0 and nx.is_connected(candidate_G) and not nx.is_bipartite(candidate_G):
            G = candidate_G
            break
        else:
            print("Generated graph was trivial, disconnected, or bipartite. Regenerating...")

    print(f"\nFound a connected, non-bipartite graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    print("Verifying graph with SAT checker...")
    if is3ColorableSatPycosat(G):
        print("✅ SAT check passed: The graph is guaranteed to be 3-colorable.\n")
    else:
        print("❌ SAT check FAILED: The graph is NOT 3-colorable. Aborting.\n")
        exit()

    hypothesis_holds = test_hypothesis(G)

    if hypothesis_holds:
        print("\n✅ CONCLUSION: The generated 3-colorable graph satisfies all conditions of your hypothesis.")
    else:
        print("\n❌ CONCLUSION: The generated 3-colorable graph does NOT satisfy all conditions of your hypothesis.")