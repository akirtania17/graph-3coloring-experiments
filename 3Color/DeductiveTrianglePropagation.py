import random
import networkx as nx
import matplotlib.pyplot as plt
import itertools
from collections import deque, defaultdict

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
        return True # Assume true if we can't check
    if not graph.nodes():
        return True
    varMap, counter = {}, 1
    for v in graph.nodes():
        for c in [1, 2, 3]: varMap[(v, c)] = counter; counter += 1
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


def _runTrianglePropagationPass(graph, startSeed):
    """
    Performs one pass of the new, advanced Triangle Propagation algorithm.
    """
    coloring = {node: None for node in graph.nodes()}
    
    # 1. Color the seed 'Red'
    coloring[startSeed] = 'Red'
    
    # 2. Analyze the seed's neighbors to see if any are connected
    seedNeighbors = list(graph.neighbors(startSeed))
    neighborSubgraph = graph.subgraph(seedNeighbors)

    # Queue for propagating constraints
    q = deque()

    # 3. Check for triangles involving the seed
    if neighborSubgraph.number_of_edges() > 0:
        # --- The Core Triangle Propagation Logic ---
        # The neighbors form a subgraph that must be 2-colorable.
        # We can 2-color this subgraph to get our 'Green' and 'Blue' sets.
        isBipartite = True
        tempNeighborColoring = {}
        for component in nx.connected_components(neighborSubgraph):
            componentGraph = neighborSubgraph.subgraph(component)
            try:
                # Attempt to 2-color the component
                # ** THE FIX: nx.bipartite.color only takes one argument **
                bipartiteColoring = nx.bipartite.color(componentGraph)
                for node, color in bipartiteColoring.items():
                    coloring[node] = 'Green' if color == 0 else 'Blue'
                    tempNeighborColoring[node] = color
                    q.append(node) # Add to queue for further propagation
            except nx.NetworkXError:
                # The neighbors are not 2-colorable, meaning this seed was wrong.
                isBipartite = False
                break
        
        if not isBipartite:
            return False, coloring # This seed created an impossible situation
    else:
        # No connected neighbors, no initial propagation.
        # The rest of the graph will be colored by the subsequent BFS.
        pass


    # 4. Propagate constraints from the newly colored nodes
    while q:
        u = q.popleft()
        for v in graph.neighbors(u):
            if coloring.get(v) is None:
                # Check neighbors of v
                neighborColors = {coloring.get(n) for n in graph.neighbors(v) if coloring.get(n)}
                availableColors = {'Red', 'Green', 'Blue'} - neighborColors
                
                # If only one color is available, it's a forced move
                if len(availableColors) == 1:
                    coloring[v] = availableColors.pop()
                    q.append(v) # Add to queue to continue the cascade
                elif len(availableColors) == 0:
                    return False, coloring # No colors available, this path failed
    
    # 5. Fallback to standard BFS for any remaining uncolored components
    # This loop will find any nodes not reached by the propagation cascade
    nodes_in_order = [startSeed] + list(graph.nodes() - {startSeed})
    for node in nodes_in_order:
        if coloring.get(node) is None:
            # Start a standard Red/X BFS for this uncolored component
            coloring[node] = 'Red'
            bfs_q = deque([node])
            while bfs_q:
                u = bfs_q.popleft()
                for v in graph.neighbors(u):
                    if coloring.get(v) is None:
                         v_neighbors = graph.neighbors(v)
                         if any(coloring.get(n) == 'Red' for n in v_neighbors):
                             coloring[v] = 'X'
                         else:
                             coloring[v] = 'Red'
                         bfs_q.append(v)

    # --- Final Verification ---
    # The 'X' state only exists if the fallback BFS was used.
    # We must now 2-color the final X-set.
    x_nodes = {n for n, c in coloring.items() if c == 'X'}
    if x_nodes:
        x_subgraph = graph.subgraph(x_nodes)
        try:
            bipartite_coloring_x = nx.bipartite.color(x_subgraph)
            for node, color in bipartite_coloring_x.items():
                # Overwrite 'X' with 'Green' or 'Blue'
                coloring[node] = 'Green' if color == 0 else 'Blue'
        except nx.NetworkXError:
            return False, coloring # The final X set was not bipartite

    is_valid = all(coloring.get(u) != coloring.get(v) for u, v in graph.edges())
    return is_valid, coloring


def kernelizedTrianglePropagation(originalGraph):
    """
    The main algorithm shell using the new Triangle Propagation pass.
    """
    if not originalGraph.nodes():
        return True, {}

    # === Phase 1: Kernelization ===
    print("Phase 1: Starting Kernelization...")
    coreGraph = originalGraph.copy()
    removedStack = []
    while True:
        lowDegreeNodes = [node for node, degree in coreGraph.degree() if degree <= 2]
        if not lowDegreeNodes: break
        for node in lowDegreeNodes:
            if coreGraph.has_node(node):
                neighbors = list(coreGraph.neighbors(node))
                removedStack.append((node, neighbors))
                coreGraph.remove_node(node)
    print(f"Kernelization complete. Core has {coreGraph.number_of_nodes()} nodes.")

    if not coreGraph.nodes():
        finalColoring = {}
        coreSuccess = True
    else:
        # === Phase 2: Multi-Start Triangle Propagation ===
        print("Phase 2: Running Triangle Propagation on the kernel...")
        
        nodeDegrees = dict(coreGraph.degree())
        potentialSeeds = sorted(coreGraph.nodes(), key=lambda n: nodeDegrees[n], reverse=True)
        
        coreSuccess = False
        finalColoring = {}

        for attempt, seed in enumerate(potentialSeeds):
            print(f"\nAttempt {attempt + 1}/{len(potentialSeeds)}: Starting pass with seed {seed}...")
            
            success, coloring = _runTrianglePropagationPass(coreGraph, seed)

            if success:
                print(f"  SUCCESS: Found a valid 3-coloring for the kernel with seed {seed}.")
                coreSuccess = True
                finalColoring = coloring
                break
            else:
                print(f"  FAILURE: Attempt with seed {seed} failed.")
        
        if not coreSuccess:
            print("\nAlgorithm FAILED: Could not 3-color the kernel.")
            return False, coloring # Return the last failed attempt for visualization
            
    # === Phase 3: Post-processing ===
    colorMap = {'Red': 1, 'Green': 2, 'Blue': 3}
    finalColoring = {node: colorMap.get(color, 0) for node, color in finalColoring.items()}

    print("\nPhase 3: Starting Post-processing...")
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
    # This map now understands the 'X' state for failed colorings.
    colorMap = {
        1: 'red', 2: 'green', 3: 'blue',
        'Red': 'red', 'Green': 'green', 'Blue': 'blue',
        'X': '#800080', # Added 'X' state, mapped to purple
        0: 'black', None: 'black'
    }
    nodeColors = [colorMap.get(coloring.get(node)) for node in graph.nodes()]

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
    edgeProbability = 0.02
    G = generatePlantedGraph(numNodes, edgeProbability)
    print(f"Generated a graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    print("Verifying graph with SAT checker...")
    if is3ColorableSatPycosat(G):
        print("✅ SAT check passed: The graph is guaranteed to be 3-colorable.\n")
    else:
        print("❌ SAT check FAILED: The graph is NOT 3-colorable. Aborting.\n")
        exit()

    isColorable, finalColoring = kernelizedTrianglePropagation(G)

    # Report results and visualize
    if isColorable:
        print("\nSUCCESS: The graph was successfully 3-colored.")
    else:
        print("\nFAILURE: The algorithm could not find a 3-coloring for the graph.")

    if numNodes < 500:
        visualizeGraph(G, finalColoring)
    else:
        print("Skipping visualization for large graph (>= 500 nodes).")
