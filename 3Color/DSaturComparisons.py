import random
import networkx as nx
import matplotlib.pyplot as plt
import itertools
from collections import deque, defaultdict
import numpy as np # <-- ADDED THIS LINE TO FIX THE ERROR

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

# --- Algorithm Implementations ---

def _dsaturPass(graph, startNode):
    """A single, standard DSATUR pass. Returns success and coloring."""
    if not graph.has_node(startNode): return False, {}
    coloring = {node: 0 for node in graph.nodes()}
    coloring[startNode] = 1
    uncoloredNodes = set(graph.nodes()) - {startNode}
    while uncoloredNodes:
        bestNode, bestScore = None, (-1, -1, -1)
        for node in uncoloredNodes:
            neighborColors = {coloring.get(n) for n in graph.neighbors(node) if coloring.get(n)}
            satDegree = len(neighborColors)
            degree = graph.degree(node)
            currentScore = (satDegree, degree, node)
            if currentScore > bestScore:
                bestScore = currentScore
                bestNode = node
        if bestNode is None: bestNode = max(uncoloredNodes, key=graph.degree)
        usedNeighborColors = {coloring.get(n) for n in graph.neighbors(bestNode) if coloring.get(n)}
        lowestColor = 1
        while lowestColor in usedNeighborColors: lowestColor += 1
        coloring[bestNode] = lowestColor
        uncoloredNodes.remove(bestNode)
    return max(coloring.values()) <= 3, coloring

def _runDsaturPassWithLearning(graph, startNode, avgSaturationMap, nodeDegrees):
    """DSATUR pass that uses the learning map for tie-breaking."""
    if not graph.has_node(startNode): return False, {}, None, {}
    coloring, uncoloredNodes = {node: 0 for node in graph.nodes()}, set(graph.nodes()) - {startNode}
    coloring[startNode] = 1
    conflictNode, runSaturations = None, defaultdict(int)
    while uncoloredNodes:
        bestNode, bestScore = None, (-1, -1, -1, -1)
        for node in uncoloredNodes:
            neighborColors = {coloring.get(n) for n in graph.neighbors(node) if coloring.get(n)}
            satDegree = len(neighborColors)
            if node in uncoloredNodes: runSaturations[node] = satDegree
            currentScore = (satDegree, avgSaturationMap.get(node, 0), nodeDegrees.get(node, 0), node)
            if currentScore > bestScore: bestScore, bestNode = currentScore, node
        if bestNode is None: bestNode = max(uncoloredNodes, key=lambda n: (avgSaturationMap.get(n, 0), nodeDegrees.get(n, 0), n))
        usedNeighborColors = {coloring.get(n) for n in graph.neighbors(bestNode) if coloring.get(n)}
        lowestColor = 1
        while lowestColor in usedNeighborColors: lowestColor += 1
        coloring[bestNode] = lowestColor
        if lowestColor > 3 and conflictNode is None: conflictNode = bestNode
        uncoloredNodes.remove(bestNode)
    return max(coloring.values()) <= 3, coloring, conflictNode, runSaturations

def kernelizedMultiStartDsatur(coreGraph):
    """The simpler multi-start strategy."""
    potentialSeeds = sorted(coreGraph.nodes(), key=coreGraph.degree, reverse=True)
    for seed in potentialSeeds:
        success, _ = _dsaturPass(coreGraph, seed)
        if success: return True
    return False

def kernelizedHeuristicLearningDsatur(coreGraph):
    """The advanced self-learning strategy."""
    avgSaturationMap, nodeFailureCounts, nodeDegrees = defaultdict(float), defaultdict(int), dict(coreGraph.degree())
    seed = max(coreGraph.nodes(), key=lambda n: nodeDegrees[n])
    triedSeeds = set()
    for _ in range(coreGraph.number_of_nodes()):
        if seed in triedSeeds:
            bestFallbackSeed, bestFallbackScore = -1, (-1, -1, -1)
            for node in coreGraph.nodes():
                if node not in triedSeeds:
                    score = (avgSaturationMap.get(node, 0), nodeDegrees.get(node, 0), node)
                    if score > bestFallbackScore: bestFallbackScore, bestFallbackSeed = score, node
            if bestFallbackSeed != -1: seed = bestFallbackSeed
            else: break
        triedSeeds.add(seed)
        success, _, conflictNode, runSaturations = _runDsaturPassWithLearning(coreGraph, seed, avgSaturationMap, nodeDegrees)
        if success: return True
        for node, sat in runSaturations.items():
            oldAvg, oldCount = avgSaturationMap[node], nodeFailureCounts[node]
            newCount = oldCount + 1
            avgSaturationMap[node] = oldAvg + (sat - oldAvg) / newCount
            nodeFailureCounts[node] = newCount
        bestNextSeed, bestSeedScore = -1, (-1, -1, -1, -1)
        distances = nx.shortest_path_length(coreGraph, source=conflictNode) if conflictNode else {}
        for node in coreGraph.nodes():
            if node in triedSeeds: continue
            avgSaturation = avgSaturationMap.get(node, 0)
            proximity = 1 / (distances.get(node, float('inf'))) if distances.get(node, 0) > 0 else 0
            degree = nodeDegrees[node]
            currentSeedScore = (avgSaturation, proximity, degree, node)
            if currentSeedScore > bestSeedScore: bestSeedScore, bestNextSeed = currentSeedScore, node
        if bestNextSeed != -1: seed = bestNextSeed
        else: break
    return False

# --- Main Simulation Framework ---
def runComparisonSimulation(n, p, trials):
    """Runs a head-to-head comparison of the two final algorithms."""
    multiStartFails, learningFails = 0, 0
    for i in range(trials):
        print(f"  Trial {i+1}/{trials}...", end='\r')
        # --- Graph Generation & Kernelization ---
        originalGraph = generatePlantedGraph(n, p, verbose=False)
        if not is3ColorableSatPycosat(originalGraph): continue
        
        coreGraph = originalGraph.copy()
        removedStack = []
        while True:
            lowDegreeNodes = [node for node, degree in coreGraph.degree() if degree <= 2]
            if not lowDegreeNodes: break
            for node in lowDegreeNodes:
                if coreGraph.has_node(node): removedStack.append((node, list(coreGraph.neighbors(node)))); coreGraph.remove_node(node)
        
        if not coreGraph.nodes(): continue

        # --- Run and Record ---
        if not kernelizedMultiStartDsatur(coreGraph.copy()):
            multiStartFails += 1
        if not kernelizedHeuristicLearningDsatur(coreGraph.copy()):
            learningFails += 1
            
    return multiStartFails / trials, learningFails / trials

def visualizeGraph(graph, coloring):
    pos, colorMap = nx.spring_layout(graph, seed=42), {1: 'red', 2: 'green', 3: 'blue', 0: 'black'}
    nodeColors = [colorMap.get(coloring.get(node, 0)) for node in graph.nodes()]
    plt.figure(figsize=(12, 10)); nx.draw(graph, pos, with_labels=True, node_color=nodeColors, edge_color="gray", node_size=500, font_size=10, font_color='white')
    plt.title("Final Graph Coloring", fontsize=18); plt.show()

def generatePlantedGraph(n, p, verbose=True):
    if verbose: print(f"Generating a random planted graph with n={n}, p={p}...")
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()
    order = list(range(n)); random.shuffle(order)
    if n > 1 and colors[order[1]] == colors[order[0]]: colors[order[1]] = (colors[order[0]] + 1) % 3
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
    # --- Simulation Parameters ---
    nodeCounts = list(range(50, 401, 50))
    p_values = np.arange(0.01, 0.06, 0.01)
    numTrials = 25 # Increase for more accurate results
    
    improvementMatrix = np.zeros((len(nodeCounts), len(p_values)))

    print("--- Starting Comparison Simulation ---")
    for i, n in enumerate(nodeCounts):
        for j, p in enumerate(p_values):
            print(f"\nRunning test for n={n}, p={p:.2f}...")
            multiStartFailureRate, learningFailureRate = runComparisonSimulation(n, p, numTrials)
            
            improvement = multiStartFailureRate - learningFailureRate
            improvementMatrix[i, j] = improvement
            print(f"\n  Done. Multi-Start Failure Rate: {multiStartFailureRate:.2f}, Learning Failure Rate: {learningFailureRate:.2f}")
            print(f"  IMPROVEMENT from Learning Algorithm: {improvement:.2f}")

    # --- Plotting the Results ---
    X, Y = np.meshgrid(p_values, nodeCounts)
    Z = improvementMatrix

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    surf = ax.plot_surface(X, Y, Z, cmap='coolwarm', rstride=1, cstride=1, antialiased=False)
    
    ax.set_xlabel('Edge Probability (p)')
    ax.set_ylabel('Number of Nodes (n)')
    ax.set_zlabel('Performance Improvement')
    ax.set_title('Improvement of Learning Heuristic vs. Multi-Start')
    fig.colorbar(surf, shrink=0.5, aspect=10, label='Failure Rate Reduction')
    
    print("\nSimulation complete. Displaying improvement plot.")
    plt.show()