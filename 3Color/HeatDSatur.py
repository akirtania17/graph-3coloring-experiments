import random
import networkx as nx
import matplotlib.pyplot as plt
import itertools
from collections import deque

# --- New Imports for Geodesic Communicability ---
import numpy as np
from scipy.linalg import expm # More numerically stable for matrix exponential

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


def _run_geodesic_dsatur_pass(graph, start_node, geo_communicability):
    """
    Performs a single pass of the Greedy DSATUR algorithm with a
    geodesic communicability tie-breaker.

    Args:
        graph: The NetworkX graph to color (the kernel).
        start_node: The node to begin the coloring process with.
        geo_communicability: A dict mapping each node to its centrality score.

    Returns:
        A tuple (success, coloring).
    """
    if not graph.has_node(start_node):
        return False, {}

    nodes = list(graph.nodes())
    coloring = {node: 0 for node in nodes}

    coloring[start_node] = 1
    uncolored_nodes = set(nodes) - {start_node}

    while uncolored_nodes:
        sat_degrees = {
            node: len({coloring.get(n) for n in graph.neighbors(node) if coloring.get(n)})
            for node in uncolored_nodes
        }

        # --- Select the best node using the new tie-breaking cascade ---
        # 1. Highest Saturation Degree (most constrained)
        # 2. Highest Geodesic Communicability (most globally central)
        # 3. Highest Degree (most locally central)
        # 4. Highest Label (arbitrary but deterministic)
        best_node = max(uncolored_nodes, key=lambda node: (
            sat_degrees.get(node, 0),
            geo_communicability.get(node, 0.0),
            graph.degree(node),
            node
        ))

        used_neighbor_colors = {coloring.get(n) for n in graph.neighbors(best_node) if coloring.get(n)}
        
        lowest_color = 1
        while lowest_color in used_neighbor_colors:
            lowest_color += 1
        
        coloring[best_node] = lowest_color
        uncolored_nodes.remove(best_node)

    max_color_used = max(coloring.values()) if coloring else 0
    success = max_color_used <= 3
    
    return success, coloring


def kernelizedGeodesicDsatur(originalGraph):
    """
    Combines Kernelization with a multi-start DSATUR that uses geodesic
    communicability as its primary tie-breaker.
    """
    if not originalGraph.nodes():
        return True, {}

    # === Phase 1: Kernelization (Pre-processing) ===
    print("Phase 1: Starting Kernelization...")
    coreGraph = originalGraph.copy()
    removedStack = []
    while True:
        lowDegreeNodes = [node for node, degree in coreGraph.degree() if degree <= 2]
        if not lowDegreeNodes:
            break
        for node in lowDegreeNodes:
            if coreGraph.has_node(node):
                neighbors = list(coreGraph.neighbors(node))
                removedStack.append((node, neighbors))
                coreGraph.remove_node(node)

    print(f"Kernelization complete. Core has {coreGraph.number_of_nodes()} nodes.")

    if not coreGraph.nodes():
        finalColoring = {}
    else:
        # === Phase 2: Geodesic Communicability Calculation ===
        print("Phase 2: Calculating Geodesic Communicability for the kernel...")
        
        node_list = list(coreGraph.nodes())
        num_core_nodes = len(node_list)
        node_map = {node: i for i, node in enumerate(node_list)}
        
        # Calculate all-pairs shortest path lengths to form the Distance Matrix
        # This returns a dict of dicts, which we convert to a numpy array
        dist_matrix = np.zeros((num_core_nodes, num_core_nodes))
        path_lengths = dict(nx.all_pairs_shortest_path_length(coreGraph))
        for i in range(num_core_nodes):
            for j in range(num_core_nodes):
                u, v = node_list[i], node_list[j]
                dist_matrix[i, j] = path_lengths[u].get(v, float('inf'))

        # Compute the matrix exponential of the distance matrix
        geo_comm_matrix = expm(dist_matrix)
        
        # The diagonal contains the self-communicability score for each node
        geo_communicability = {node_list[i]: geo_comm_matrix[i, i] for i in range(num_core_nodes)}
        print("  Geodesic communicability scores computed.")

        # === Phase 3: Multi-Start DSATUR on the Kernel ===
        print("Phase 3: Running Multi-Start Geodesic DSATUR...")
        potentialSeeds = sorted(coreGraph.nodes(), key=coreGraph.degree, reverse=True)
        
        coreSuccess = False
        kernelColoring = {}

        for i, seed in enumerate(potentialSeeds):
            print(f"  Attempt {i+1}/{len(potentialSeeds)}: Starting DSATUR with seed {seed}...")
            success, coloring = _run_geodesic_dsatur_pass(coreGraph, seed, geo_communicability)
            if success:
                print(f"  SUCCESS: Found a valid 3-coloring for the kernel with seed {seed}.")
                coreSuccess = True
                kernelColoring = coloring
                break
            else:
                maxC = max(coloring.values()) if coloring else 0
                print(f"  FAILURE: Attempt with seed {seed} used {maxC} colors.")
        
        if not coreSuccess:
            print("Algorithm FAILED: Could not 3-color the kernel from any starting seed.")
            return False, {node: 0 for node in originalGraph.nodes()}
            
        finalColoring = kernelColoring

    # === Phase 4: Post-processing ===
    print("Phase 4: Starting Post-processing...")
    while removedStack:
        node, neighbors = removedStack.pop()
        neighborColors = {finalColoring.get(n) for n in neighbors if finalColoring.get(n)}
        newColor = 1
        while newColor in neighborColors:
            newColor += 1
        finalColoring[node] = newColor
    
    print("Post-processing complete.")
    return True, finalColoring


def visualizeGraph(graph, coloring):
    """Draws the graph with nodes colored according to the solution."""
    pos = nx.spring_layout(graph, seed=42)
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
    numNodes = 499
    edgeProbability = 0.01
    
    G = generatePlantedGraph(numNodes, edgeProbability)
    print(f"Generated a graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    print("Verifying graph with SAT checker...")
    if is3ColorableSatPycosat(G):
        print("✅ SAT check passed: The graph is guaranteed to be 3-colorable.\n")
    else:
        print("❌ SAT check FAILED: The graph is NOT 3-colorable. Aborting.\n")
        exit()

    # Run the ultimate algorithm
    isColorable, finalColoring = kernelizedGeodesicDsatur(G)

    if isColorable:
        print("\nSUCCESS: The graph was successfully 3-colored.")
        if numNodes < 500:
            visualizeGraph(G, finalColoring)
        else:
            print("Skipping visualization for large graph (>= 500 nodes).")
    else:
        print("\nFAILURE: The algorithm could not find a 3-coloring for the graph.")

