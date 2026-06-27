import networkx as nx
import matplotlib.pyplot as plt
from collections import deque, defaultdict
import random
import itertools
import pycosat
import numpy as np

# --- Ground Truth SAT Checker ---

def is_3_colorable_sat(graph):
    """
    Uses a SAT solver to definitively check if a graph is 3-colorable.
    This serves as our ground truth.
    """
    num_nodes = len(graph.nodes())
    if num_nodes == 0: return True
    node_list = list(graph.nodes())
    node_map = {node: i for i, node in enumerate(node_list)}

    def var(i, c):
        return 3 * i + c + 1

    clauses = []
    for i in range(num_nodes):
        clauses.append([var(i, 0), var(i, 1), var(i, 2)])
        clauses.append([-var(i, 0), -var(i, 1)])
        clauses.append([-var(i, 0), -var(i, 2)])
        clauses.append([-var(i, 1), -var(i, 2)])

    for u, v in graph.edges():
        i, j = node_map[u], node_map[v]
        for c in range(3):
            clauses.append([-var(i, c), -var(j, c)])
            
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

# --- Helper Functions ---

def find_triangles(graph):
    """Finds all 3-cycles (triangles) in the graph, returned as sorted tuples."""
    triangles = []
    nodes = list(graph.nodes())
    for i, u in enumerate(nodes):
        for v in graph.neighbors(u):
            if v > u:
                for w in nx.common_neighbors(graph, u, v):
                    if w > v:
                        triangles.append(tuple(sorted((u, v, w))))
    return list(set(triangles))

def build_triangle_graph(graph, triangles):
    """Builds a graph where nodes are triangles and edges connect adjacent triangles."""
    triangle_graph = nx.Graph()
    triangle_to_idx = {tri: i for i, tri in enumerate(triangles)}
    idx_to_triangle = {i: tri for i, tri in enumerate(triangles)}
    triangle_graph.add_nodes_from(triangle_to_idx.values())
    edge_to_triangles = defaultdict(list)
    for i, tri in enumerate(triangles):
        for j in range(3):
            edge = tuple(sorted((tri[j], tri[(j + 1) % 3])))
            edge_to_triangles[edge].append(i)
    for edge, tri_indices in edge_to_triangles.items():
        if len(tri_indices) == 2:
            triangle_graph.add_edge(tri_indices[0], tri_indices[1])
    return triangle_graph, idx_to_triangle

# --- Main Algorithm: Linear Algebra Approach ---

def solve_chirality_system(triangle_graph):
    """
    Solves the system of linear equations for triangle chiralities over GF(2).
    Returns True if a consistent solution exists, False otherwise.
    """
    num_vars = len(triangle_graph.nodes())
    if num_vars == 0:
        return True

    # The system is Ax = b, where x are the chiralities {0, 1}.
    # Each row in A represents an equation xi + xj = 1.
    equations = []
    for component in nx.connected_components(triangle_graph):
        if len(component) == 1:
            continue # An isolated triangle has no constraints on it.
        
        # We can use a spanning tree to set up the equations for a component
        component_subgraph = triangle_graph.subgraph(component)
        
        # For each component, we can set one variable arbitrarily (e.g., x_root = 0)
        # and solve for the rest.
        q = deque()
        
        root = list(component)[0]
        
        # This is equivalent to a 2-coloring check on the triangle graph
        # We can use networkx's bipartite check for this.
        # If a component is bipartite, a consistent 2-coloring (chirality assignment) exists.
        # If it's not bipartite, it has an odd cycle, which is a frustration loop.
        if not nx.is_bipartite(component_subgraph):
            return False # Frustration loop detected!
            
    return True # All components are bipartite, so a consistent solution exists.


def run_chirality_check(graph):
    """
    The main algorithm. Decides 3-colorability by solving the chirality system.
    """
    triangles = find_triangles(graph)
    if not triangles:
        print("Algorithm Result: Vacuously Consistent (Triangle-Free)")
        # A triangle-free graph is not necessarily 3-colorable,
        # so this framework cannot decide for it. We assume it might be.
        return True

    triangle_graph, _ = build_triangle_graph(graph, triangles)
    
    is_consistent = solve_chirality_system(triangle_graph)
    
    if is_consistent:
        print("Algorithm Result: Success (Consistent Chirality System)")
        return True
    else:
        print("Algorithm Result: Failure (Inconsistent Chirality System / Frustration Loop)")
        return False

# --- Graph Generator ---

def create_random_non_3_colorable_graph(num_nodes=25, p=0.22, max_tries=200):
    """
    Creates a random graph that is verified by a SAT solver to be non-3-colorable.
    """
    print(f"Searching for a non-3-colorable random graph (n={num_nodes}, p={p})...")
    for i in range(max_tries):
        G = nx.gnp_random_graph(num_nodes, p)
        if not nx.is_connected(G) or not find_triangles(G):
            continue
        if not is_3_colorable_sat(G):
            print(f"Found a non-3-colorable graph after {i+1} tries.")
            return G
    
    print(f"Warning: Could not find a non-3-colorable graph after {max_tries} tries.")
    return None

# --- Main Execution ---
if __name__ == "__main__":
    # Test Case 1: Soifer Graph (3-colorable, with triangles)
    print("--- Testing on Soifer Graph ---")
    G1 = nx.Graph()
    G1.add_edges_from([(0,1),(0,2),(0,3),(1,4),(1,5),(2,6),(2,7),(3,8),(4,5),(4,6),(5,7),(6,8),(7,8)])
    is_colorable_truth1 = is_3_colorable_sat(G1)
    print(f"Ground Truth (from SAT solver): Is 3-colorable? {is_colorable_truth1}")
    algo_says_consistent1 = run_chirality_check(G1)
    
    if algo_says_consistent1 == is_colorable_truth1:
        print("Verdict: CORRECT")
    else:
        print("Verdict: INCORRECT")

    print("\n" + "="*50 + "\n")

    # Test Case 2: A randomly generated non-3-colorable graph
    print("--- Testing on Random Non-3-Colorable Graph ---")
    G2 = create_random_non_3_colorable_graph()
    
    if G2:
        is_colorable_truth2 = is_3_colorable_sat(G2)
        print(f"Ground Truth (from SAT solver): Is 3-colorable? {is_colorable_truth2}")
        algo_says_consistent2 = run_chirality_check(G2)

        if algo_says_consistent2 == is_colorable_truth2:
            print("Verdict: CORRECT")
        else:
            print("Verdict: INCORRECT")
    else:
        print("Could not generate a suitable test graph.")
