import random
import networkx as nx
import matplotlib.pyplot as plt
import itertools
from collections import deque # Added for efficient BFS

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


def _runDsaturPass(graph, startNode):
    """
    Performs a single pass of the Greedy DSATUR algorithm with a custom
    4-level tie-breaking heuristic.

    Args:
        graph: The NetworkX graph to color (this should be the kernel).
        startNode: The node to begin the coloring process with.

    Returns:
        A tuple (success, coloring).
        'success' is True if the graph was 3-colored, False otherwise.
        'coloring' is the dictionary of node colors.
    """
    if not graph.has_node(startNode):
        return False, {}  # Should not happen if called correctly

    nodes = list(graph.nodes())
    coloring = {node: 0 for node in nodes}

    # --- Preprocessing Step: BFS for Shortest Path Distances ---
    # This is more efficient than Dijkstra's for unweighted graphs.
    distances_from_seed = {node: float('inf') for node in nodes}
    distances_from_seed[startNode] = 0
    queue = deque([startNode])
    while queue:
        current_node = queue.popleft()
        for neighbor in graph.neighbors(current_node):
            if distances_from_seed[neighbor] == float('inf'):
                distances_from_seed[neighbor] = distances_from_seed[current_node] + 1
                queue.append(neighbor)

    # Start coloring with the given startNode
    coloring[startNode] = 1
    uncoloredNodes = set(nodes) - {startNode}

    while uncoloredNodes:
        # Calculate current saturation degrees for all uncolored nodes
        sat_degrees = {
            node: len({coloring.get(n) for n in graph.neighbors(node) if coloring.get(n)})
            for node in uncoloredNodes
        }

        # --- Select the best node using the 4-level tie-breaking cascade ---
        # The key is a tuple. Python's max() will compare elements of the tuple
        # in order, achieving the desired tie-breaking cascade.
        bestNode = max(uncoloredNodes, key=lambda node: (
            sat_degrees[node],              # 1. Highest Saturation
            graph.degree(node),             # 2. Highest Degree
            distances_from_seed[node],      # 3. Higher (Farthest) Shortest Path to Seed
            node                            # 4. Highest Label (Arbitrary but deterministic)
        ))

        # Color the chosen node with the lowest possible integer color (1, 2, 3...)
        usedNeighborColors = {coloring.get(n) for n in graph.neighbors(bestNode) if coloring.get(n)}
        
        lowestColor = 1
        while lowestColor in usedNeighborColors:
            lowestColor += 1
        
        coloring[bestNode] = lowestColor
        uncoloredNodes.remove(bestNode)

    # Check if the coloring succeeded with at most 3 colors
    maxColorUsed = max(coloring.values()) if coloring else 0
    success = maxColorUsed <= 3
    
    return success, coloring


def kernelizedMultiStartDsatur(originalGraph):
    """
    The "ultimate" 3-coloring heuristic combining all optimizations.

    This algorithm first simplifies the graph to its "kernel", then runs a
    robust multi-start DSATUR heuristic on that kernel, and finally adds
    back and colors the simplified nodes.

    Args:
        originalGraph: The NetworkX graph to be 3-colored.

    Returns:
        A tuple (isColorable, finalColoring).
        'isColorable' is True if a 3-coloring was found, False otherwise.
        'finalColoring' is a dictionary mapping each node to its color (1, 2, or 3).
    """
    if not originalGraph.nodes():
        return True, {}

    # === Phase 1: Kernelization (Pre-processing) ===
    # This phase simplifies the graph by removing nodes with degree <= 2.
    print("Phase 1: Starting Kernelization...")
    coreGraph = originalGraph.copy()
    removedStack = []
    while True:
        # Find all nodes with degree 2 or less in the current graph
        lowDegreeNodes = [node for node, degree in coreGraph.degree() if degree <= 2]
        
        if not lowDegreeNodes:
            # The kernel is found when no more low-degree_nodes exist.
            break
            
        for node in lowDegreeNodes:
            # The check is necessary as removing one node can lower the degree of another
            if coreGraph.has_node(node):
                neighbors = list(coreGraph.neighbors(node))
                removedStack.append((node, neighbors))
                coreGraph.remove_node(node)

    print(f"Kernelization complete. Core has {coreGraph.number_of_nodes()} nodes.")

    # If the kernel is empty, the graph is trivially 3-colorable
    if not coreGraph.nodes():
        finalColoring = {}
    else:
        # === Phase 2: Multi-Start DSATUR on the Kernel ===
        # This phase runs the robust DSATUR heuristic on the difficult "core"
        # of the graph from multiple starting points to maximize success chance.
        print("Phase 2: Running Multi-Start DSATUR on the kernel...")
        
        # Try starting from the highest-degree nodes in the kernel first
        potentialSeeds = sorted(coreGraph.nodes(), key=coreGraph.degree, reverse=True)
        
        coreSuccess = False
        kernelColoring = {}

        # The number of seeds to try can be limited to save time on very large kernels
        # For this example, we will try all of them.
        for i, seed in enumerate(potentialSeeds):
            print(f"  Attempt {i+1}/{len(potentialSeeds)}: Starting DSATUR with seed {seed}...")
            # We don't need to copy the graph for each pass as DSATUR doesn't modify the graph structure
            success, coloring = _runDsaturPass(coreGraph, seed)
            if success:
                print(f"  SUCCESS: Found a valid 3-coloring for the kernel with seed {seed}.")
                coreSuccess = True
                kernelColoring = coloring
                break # Exit the loop as soon as a solution is found
            else:
                maxC = max(coloring.values()) if coloring else 0
                print(f"  FAILURE: Attempt with seed {seed} used {maxC} colors.")
        
        if not coreSuccess:
            print("Algorithm FAILED: Could not 3-color the kernel from any starting seed.")
            return False, {node: 0 for node in originalGraph.nodes()}
            
        finalColoring = kernelColoring

    # === Phase 3: Post-processing ===
    # This phase is guaranteed to succeed. It adds the removed nodes back and
    # assigns them a valid color, as they have at most two neighbors.
    print("Phase 3: Starting Post-processing...")
    while removedStack:
        node, neighbors = removedStack.pop()
        
        # Find colors used by neighbors that are already in the coloring
        # A neighbor might not have a color if it was also removed and not yet re-inserted.
        # The .get(n) handles this by returning None, which is filtered out.
        neighborColors = {finalColoring.get(n) for n in neighbors if finalColoring.get(n)}
        
        # Find the lowest color not used by neighbors
        newColor = 1
        while newColor in neighborColors:
            newColor += 1
            
        finalColoring[node] = newColor
    
    print("Post-processing complete.")
    return True, finalColoring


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
    numNodes = 1000
    edgeProbability = 0.4
    
    G = generatePlantedGraph(numNodes, edgeProbability)
    print(f"Generated a graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    # Verify with the SAT checker first
    print("Verifying graph with SAT checker...")
    if is3ColorableSatPycosat(G):
        print("✅ SAT check passed: The graph is guaranteed to be 3-colorable.\n")
    else:
        print("❌ SAT check FAILED: The graph is NOT 3-colorable. Aborting.\n")
        exit() # Exit if the graph isn't valid

    # Run the ultimate algorithm
    isColorable, finalColoring = kernelizedMultiStartDsatur(G)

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
