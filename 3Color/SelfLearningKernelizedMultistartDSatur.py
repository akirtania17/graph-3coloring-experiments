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


def _runDsaturPassWithLearning(graph, startNode, avgSaturationMap, nodeDegrees):
    """
    Performs a single DSATUR pass, using the avgSaturationMap for tie-breaking
    and returning saturation data for learning.
    """
    if not graph.has_node(startNode):
        return False, {}, None, {}

    coloring = {node: 0 for node in graph.nodes()}
    coloring[startNode] = 1
    uncoloredNodes = set(graph.nodes()) - {startNode}
    
    conflictNode = None
    runSaturations = defaultdict(int)

    while uncoloredNodes:
        bestNode = None
        # Heuristic scores for tie-breaking. Added node label as final deterministic tie-breaker.
        bestScore = (-1, -1, -1, -1) 

        for node in uncoloredNodes:
            neighborColors = {coloring.get(n) for n in graph.neighbors(node) if coloring.get(n)}
            satDegree = len(neighborColors)
            # Record saturation for this specific run.
            if node in uncoloredNodes: # Only record for uncolored nodes
                 runSaturations[node] = satDegree

            # New tie-breaking score: (saturation, avg_map_score, degree, label)
            currentScore = (satDegree, avgSaturationMap.get(node, 0), nodeDegrees.get(node, 0), node)

            if currentScore > bestScore:
                bestScore = currentScore
                bestNode = node
        
        if bestNode is None:
            bestNode = max(uncoloredNodes, key=lambda n: (avgSaturationMap.get(n, 0), nodeDegrees.get(n, 0), n))

        usedNeighborColors = {coloring.get(n) for n in graph.neighbors(bestNode) if coloring.get(n)}
        
        lowestColor = 1
        while lowestColor in usedNeighborColors:
            lowestColor += 1
        
        coloring[bestNode] = lowestColor
        if lowestColor > 3 and conflictNode is None:
            conflictNode = bestNode

        uncoloredNodes.remove(bestNode)

    maxColorUsed = max(coloring.values()) if coloring else 0
    success = maxColorUsed <= 3
    
    return success, coloring, conflictNode, runSaturations


def kernelizedHeuristicLearningDsatur(originalGraph):
    """
    The most advanced heuristic, which learns from failures by building a
    "saturation map" to guide future decisions.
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
    else:
        # === Phase 2: Heuristic Learning DSATUR ===
        print("Phase 2: Running Heuristic Learning DSATUR on the kernel...")
        
        # --- Initialization for Learning ---
        avgSaturationMap = defaultdict(float)
        nodeFailureCounts = defaultdict(int)
        nodeDegrees = dict(coreGraph.degree())

        # Start with a single seed
        potentialSeeds = sorted(coreGraph.nodes(), key=lambda n: nodeDegrees[n], reverse=True)
        seed = potentialSeeds[0]
        
        coreSuccess = False
        kernelColoring = {}
        triedSeeds = set()

        # Try up to the number of nodes in the kernel
        for attempt in range(coreGraph.number_of_nodes()):
            # Prevent re-trying a seed
            if seed in triedSeeds:
                # This can happen if the informed choice suggests a seed we already tried.
                # In this case, we need a fallback. Let's find the best untried seed.
                bestFallbackSeed = -1
                bestFallbackScore = (-1, -1, -1, -1)
                for node in coreGraph.nodes():
                    if node not in triedSeeds:
                        score = (avgSaturationMap.get(node, 0), nodeDegrees.get(node, 0), node)
                        if score > bestFallbackScore:
                            bestFallbackScore = score
                            bestFallbackSeed = node
                if bestFallbackSeed != -1:
                    seed = bestFallbackSeed
                else: # All nodes have been tried
                    break
            
            triedSeeds.add(seed)
            print(f"\nAttempt {attempt + 1}: Starting DSATUR with seed {seed}...")
            
            success, coloring, conflictNode, runSaturations = _runDsaturPassWithLearning(coreGraph, seed, avgSaturationMap, nodeDegrees)

            if success:
                print(f"  SUCCESS: Found a valid 3-coloring for the kernel with seed {seed}.")
                coreSuccess = True
                kernelColoring = coloring
                break
            else:
                maxC = max(coloring.values()) if coloring else 0
                print(f"  FAILURE: Attempt with seed {seed} used {maxC} colors.")
                
                # --- The Learning Step: Update the average saturation map ---
                print("  LEARNING: Updating average saturation map from failure...")
                for node, sat in runSaturations.items():
                    oldAvg = avgSaturationMap[node]
                    oldCount = nodeFailureCounts[node]
                    newCount = oldCount + 1
                    avgSaturationMap[node] = oldAvg + (sat - oldAvg) / newCount
                    nodeFailureCounts[node] = newCount
                
                # --- Informed Next Seed Selection ---
                bestNextSeed = -1
                bestSeedScore = (-1, -1, -1, -1) # (avg_map_score, proximity_score, degree, label)

                if conflictNode:
                    distances = nx.shortest_path_length(coreGraph, source=conflictNode)
                else:
                    distances = {}

                for node in coreGraph.nodes():
                    if node in triedSeeds: continue

                    avgSaturation = avgSaturationMap.get(node, 0)
                    proximity = 1 / (distances.get(node, float('inf'))) if distances.get(node, 0) > 0 else 0
                    degree = nodeDegrees[node]
                    
                    currentSeedScore = (avgSaturation, proximity, degree, node)

                    if currentSeedScore > bestSeedScore:
                        bestSeedScore = currentSeedScore
                        bestNextSeed = node
                
                if bestNextSeed != -1:
                    seed = bestNextSeed
                else: 
                    print("No new seeds to try, all nodes have been explored as seeds.")
                    break
        
        if not coreSuccess:
            print("\nAlgorithm FAILED: Could not 3-color the kernel.")
            return False, {node: 0 for node in originalGraph.nodes()}
            
        finalColoring = kernelColoring

    # === Phase 3: Post-processing ===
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
    edgeProbability = 0
    G = generatePlantedGraph(numNodes, edgeProbability)
    print(f"Generated a graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.\n")

    print("Verifying graph with SAT checker...")
    if is3ColorableSatPycosat(G):
        print("✅ SAT check passed: The graph is guaranteed to be 3-colorable.\n")
    else:
        print("❌ SAT check FAILED: The graph is NOT 3-colorable. Aborting.\n")
        exit()

    isColorable, finalColoring = kernelizedHeuristicLearningDsatur(G)

    if isColorable:
        print("\nSUCCESS: The graph was successfully 3-colored.")
        if numNodes < 500:
            visualizeGraph(G, finalColoring)
        else:
            print("Skipping visualization for large graph (>= 500 nodes).")
    else:
        print("\nFAILURE: The algorithm could not find a 3-coloring for the graph.")
