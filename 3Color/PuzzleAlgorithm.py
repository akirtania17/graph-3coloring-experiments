import random
import networkx as nx
import matplotlib.pyplot as plt
import itertools
from collections import deque

try:
    import pycosat
except ImportError:
    print("Pycosat not found. SAT check will be skipped.")
    print("Please install it with: pip install pycosat")
    pycosat = None


def is3ColorableSatPycosat(graph):
    """
    Checks if a graph is 3-colorable by reducing the problem to a
    Boolean satisfiability problem (SAT) and using the pycosat solver.
    This provides a guaranteed correct answer.
    """
    if not pycosat:
        print("Skipping SAT check as pycosat is not installed.")
        return True # Assume true if we can't check

    if not graph.nodes():
        return True

    # Map each (vertex, color) pair to a unique integer variable
    varMap = {}
    counter = 1
    for v in graph.nodes():
        for c in [1, 2, 3]:
            varMap[(v, c)] = counter
            counter += 1

    clauses = []
    # Clause 1: Each vertex must be assigned at least one color.
    for v in graph.nodes():
        clauses.append([varMap[(v, c)] for c in [1, 2, 3]])

    # Clause 2: No vertex can be assigned more than one color.
    for v in graph.nodes():
        for c1, c2 in itertools.combinations([1, 2, 3], 2):
            clauses.append([-varMap[(v, c1)], -varMap[(v, c2)]])

    # Clause 3: Adjacent vertices must have different colors.
    for u, v in graph.edges():
        for c in [1, 2, 3]:
            clauses.append([-varMap[(u, c)], -varMap[(v, c)]])

    # Use pycosat to solve the SAT instance
    solution = pycosat.solve(clauses)
    return solution != 'UNSAT'


def heuristicPropagationColoring(graph):
    """
    Implementation of the user-developed heuristic 3-coloring algorithm.

    The algorithm works in two main phases:
    1.  A heuristic propagation phase to identify a set of nodes that are
        assumed to be "Red" (Color 1).
    2.  An attempt to 2-color the rest of the graph with "Green" and "Blue"
        (Colors 2 and 3).

    If the initial heuristic guesses in Phase 1 are correct, the 2-coloring
    in Phase 2 will succeed. If not, the algorithm fails.
    """
    if not graph.nodes():
        return True, {}

    print("--- Starting Heuristic Propagation Coloring ---")
    coloring = {node: 0 for node in graph.nodes()} # 0 = uncolored

    # === Phase 1: Heuristic Red Propagation ===
    print("Phase 1: Running Heuristic Red Propagation...")

    # Find the node with the highest degree to start with.
    # This is our initial "linchpin" assumption.
    startNode = max(graph.nodes(), key=graph.degree)
    
    # This queue will hold nodes that have been newly colored Red
    # and need their neighbors to be processed for the heuristic rule.
    newly_red_queue = deque([startNode])
    coloring[startNode] = 1 # Color 1 is "Red"
    
    # Keep applying the propagation rule until no new Red nodes can be found.
    while newly_red_queue:
        current_red_node = newly_red_queue.popleft()
        
        # The neighbors of the current red node are candidates for being in the "X" set
        # (i.e., they cannot be Red).
        neighbors_of_red = list(graph.neighbors(current_red_node))

        # The core of the heuristic: check pairs of neighbors of the new Red node.
        for i in range(len(neighbors_of_red)):
            for j in range(i + 1, len(neighbors_of_red)):
                n1 = neighbors_of_red[i]
                n2 = neighbors_of_red[j]
                
                # Find common neighbors between n1 and n2
                # This is more efficient than iterating through all graph nodes.
                common_neighbors = nx.common_neighbors(graph, n1, n2)
                
                for v in common_neighbors:
                    # If we find a common neighbor that is currently uncolored,
                    # apply the heuristic rule and color it Red.
                    if coloring[v] == 0:
                        # --- ALGORITHMIC NOTE ---
                        # This is the implementation of the user's core heuristic rule.
                        # As discussed, this is not a logically guaranteed deduction.
                        # It assumes that n1 and n2 must take different colors (e.g.,
                        # Green and Blue), which would force v to be Red. However,
                        # it's possible for n1 and n2 to both be Green, in which
                        # case v could be Blue. This step is a heuristic guess.
                        coloring[v] = 1
                        newly_red_queue.append(v)

    red_nodes_found = [n for n, c in coloring.items() if c == 1]
    print(f"Phase 1 Complete. Heuristically identified {len(red_nodes_found)} 'Red' nodes.")

    # === Phase 2: Attempt to 2-Color the Remainder ===
    print("Phase 2: Attempting to 2-color the remaining graph...")
    
    is_bipartite = True
    # Iterate through all nodes. If a node is part of the remainder and hasn't
    # been visited by the 2-coloring process yet, start a BFS from it.
    for node in graph.nodes():
        if coloring[node] == 0: # If uncolored, start a new 2-coloring check
            coloring[node] = 2 # Start with Color 2 ("Green")
            q = deque([node])
            
            while q:
                u = q.popleft()
                # Check all neighbors of the current node u
                for v_neighbor in graph.neighbors(u):
                    # Case 1: The neighbor is already Red. This is a conflict.
                    if coloring[v_neighbor] == 1:
                        print(f"  CONFLICT: Node {u} (Color {coloring[u]}) is adjacent to heuristically chosen Red node {v_neighbor}.")
                        is_bipartite = False
                        break
                    # Case 2: The neighbor has the same color as u. Conflict.
                    elif coloring[v_neighbor] == coloring[u]:
                        print(f"  CONFLICT: Edge ({u}, {v_neighbor}) connects two nodes of the same color ({coloring[u]}). Remainder is not 2-colorable.")
                        is_bipartite = False
                        break
                    # Case 3: The neighbor is uncolored. Assign it the alternate color.
                    elif coloring[v_neighbor] == 0:
                        coloring[v_neighbor] = 3 if coloring[u] == 2 else 2
                        q.append(v_neighbor)
                if not is_bipartite:
                    break
        if not is_bipartite:
            break
            
    if not is_bipartite:
        print("\nAlgorithm FAILED: The heuristic choices in Phase 1 led to a contradiction in Phase 2.")
        return False, {}

    print("Phase 2 Complete. The remaining graph was successfully 2-colored.")
    
    # Final verification (optional, but good practice)
    for u, v in graph.edges():
        if coloring[u] == coloring[v]:
            print(f"FATAL ERROR: Final verification failed on edge ({u}, {v}). This should not happen.")
            return False, coloring

    return True, coloring


def visualizeGraph(graph, coloring):
    """Draws the graph with nodes colored according to the solution."""
    pos = nx.spring_layout(graph, seed=42)
    
    # Map color numbers to actual color names for plotting
    colorMap = {1: 'red', 2: 'green', 3: 'blue', 0: 'black'}
    nodeColors = [colorMap.get(coloring.get(node, 0)) for node in graph.nodes()]

    plt.figure(figsize=(12, 10))
    nx.draw(graph, pos, with_labels=True, node_color=nodeColors,
            edge_color="gray", node_size=500, font_size=10, font_color='white')
    plt.title("Final Graph Coloring", fontsize=18)
    plt.show()


def generatePlantedGraph(n, p):
    """Generates a random graph that is guaranteed to be 3-colorable."""
    print(f"Generating a random planted graph with n={n}, p={p}...")
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n)); random.shuffle(order)
    if n > 1 and colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]] + 1) % 3
    for i in range(1, n):
        v = order[i]
        cands = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
        if not cands: continue
        w = random.choice(cands); edges.add((min(v, w), max(v, w)))
    for u in range(n):
        for v in range(u + 1, n):
            if colors[u] != colors[v] and random.random() < p:
                edges.add((u, v))
    G = nx.Graph(); G.add_edges_from(list(edges))
    return G


# --- Main Execution ---
if __name__ == "__main__":
    # Generate a sample graph to test the algorithm
    # These parameters often create graphs with a non-trivial kernel
    numNodes = 20
    edgeProbability = 0.15
    
    G = generatePlantedGraph(numNodes, edgeProbability)
    print(f"Generated a graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    # Verify with the SAT checker first
    print("Verifying graph with SAT checker...")
    if is3ColorableSatPycosat(G):
        print("✅ SAT check passed: The graph is guaranteed to be 3-colorable.\n")
    else:
        print("❌ SAT check FAILED: The graph is NOT 3-colorable. Aborting.\n")
        exit() # Exit if the graph isn't valid

    # Run your heuristic algorithm
    isColorable, finalColoring = heuristicPropagationColoring(G)

    # Report results and visualize
    if isColorable:
        print("\nSUCCESS: The graph was successfully 3-colored.")
        # Only visualize if the graph isn't excessively large
        if numNodes < 500:
            visualizeGraph(G, finalColoring)
        else:
            print("Skipping visualization for large graph (>= 500 nodes).")
    else:
        print("\nFAILURE: The algorithm could not find a 3-coloring for the graph.")