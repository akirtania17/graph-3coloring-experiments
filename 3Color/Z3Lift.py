import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from collections import Counter

def initialize_signatures(graph):
    """
    Initializes the signature for each node in the graph.
    The signature is a vector containing the node's ID, its degree, and a
    sorted list of its neighbors' degrees, padded to a fixed length.
    
    V2 Change: Added the node's ID to the signature to break symmetry.
    """
    signatures = {}
    # Determine the maximum degree to pad all neighbor lists to the same size
    max_degree = 0
    if len(graph.nodes) > 0:
        max_degree = max(dict(graph.degree()).values())

    for node in graph.nodes():
        neighbors = list(graph.neighbors(node))
        degree = len(neighbors)
        
        # Get degrees of neighbors
        neighbor_degrees = sorted([graph.degree(n) for n in neighbors])
        
        # Pad the neighbor_degrees list with zeros to ensure all vectors are the same length
        padded_neighbor_degrees = np.zeros(max_degree)
        padded_neighbor_degrees[:len(neighbor_degrees)] = neighbor_degrees
        
        # The initial signature is [node_id, degree, neighbor_degree_1, ...]
        # The node ID is the crucial addition to break symmetry.
        signatures[node] = np.concatenate(([node], [degree], padded_neighbor_degrees))
        
    return signatures

def refine_signatures(graph, initial_signatures, iterations=5):
    """
    Iteratively refines the signature of each node by aggregating neighbor signatures.
    """
    signatures = initial_signatures.copy()
    
    for i in range(iterations):
        # Create a new dictionary to hold the updated signatures for this iteration
        new_signatures = {}
        for node in graph.nodes():
            neighbors = list(graph.neighbors(node))
            
            # Aggregate neighbor signatures by taking the mean
            if len(neighbors) > 0:
                neighbor_signatures = np.array([signatures[n] for n in neighbors])
                aggregated_signature = np.mean(neighbor_signatures, axis=0)
            else:
                # Handle nodes with no neighbors (degree 0)
                aggregated_signature = np.zeros_like(signatures[node])
            
            # Update rule: new signature is the sum of the old and the aggregated neighbor info
            new_signatures[node] = signatures[node] + aggregated_signature
            
        signatures = new_signatures
        
    return signatures

def analyze_and_color(graph_name, graph, final_signatures):
    """
    Attempts to 3-color the graph by clustering the final signatures using k-Means.
    It then verifies if the resulting coloring is valid.
    """
    print(f"--- Analyzing: {graph_name} ---")
    
    if len(graph.nodes) < 3:
        print("Graph has fewer than 3 nodes, trivially 3-colorable.\n")
        return

    # Convert signatures dictionary to a list of vectors for clustering
    node_list = list(graph.nodes())
    signature_vectors = np.array([final_signatures[n] for n in node_list])

    # Use k-Means to find 3 clusters
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    kmeans.fit(signature_vectors)
    labels = kmeans.labels_

    # Create a color mapping from nodes to their cluster label (0, 1, or 2)
    coloring = {node: label for node, label in zip(node_list, labels)}

    # --- Interpretation and Verification ---
    print("Final Signatures (rounded to 2 decimal places):")
    for node in sorted(node_list):
        sig_str = ", ".join([f"{x:.2f}" for x in final_signatures[node]])
        print(f"  Node {node}: [{sig_str}] -> Assigned Color {coloring[node]}")
    
    print("\nColoring Result:")
    conflicts = []
    for u, v in graph.edges():
        if coloring[u] == coloring[v]:
            conflicts.append((u, v))

    if not conflicts:
        print("✅ SUCCESS: A valid 3-coloring was found.")
        color_counts = Counter(coloring.values())
        print(f"   Color distribution: C0={color_counts.get(0,0)}, C1={color_counts.get(1,0)}, C2={color_counts.get(2,0)}")
    else:
        print("❌ FAILURE: The clustering produced an invalid coloring.")
        print(f"   Found {len(conflicts)} conflicting edge(s):")
        for u, v in conflicts:
            print(f"     - Edge ({u}, {v}) has both nodes assigned to Color {coloring[u]}.")
    print("-" * (len(graph_name) + 20) + "\n")


if __name__ == '__main__':
    # --- Graph Definitions ---

    # 1. A simple cycle graph (C6) - Clearly 3-colorable (and 2-colorable)
    G1 = nx.cycle_graph(6)
    G1_name = "6-Cycle Graph (3-Colorable)"

    # 2. A "lollipop" graph - A complete graph K3 with a path attached. 3-colorable.
    G2 = nx.lollipop_graph(3, 3)
    G2_name = "Lollipop Graph (3-Colorable)"

    # 3. A complete graph (K4) - The classic non-3-colorable graph.
    G3 = nx.complete_graph(4)
    G3_name = "Complete Graph K4 (Not 3-Colorable)"

    # 4. The Petersen Graph - Famously non-3-colorable.
    G4 = nx.petersen_graph()
    G4_name = "Petersen Graph (Not 3-Colorable)"
    
    # 5. A more complex, but 3-colorable graph (the wheel graph minus the center)
    G5 = nx.wheel_graph(8)
    G5.remove_node(0) # Removing the central hub
    G5_name = "Outer Ring of Wheel Graph W8 (3-Colorable)"


    test_graphs = [(G1_name, G1), (G2_name, G2), (G3_name, G3), (G4_name, G4), (G5_name, G5)]

    for name, graph in test_graphs:
        # Phase 1: Initialization
        initial_sigs = initialize_signatures(graph)
        
        # Phase 2: Refinement
        final_sigs = refine_signatures(graph, initial_sigs, iterations=5)
        
        # Phase 3: Analysis and Coloring
        analyze_and_color(name, graph, final_sigs)
