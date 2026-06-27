import random
import networkx as nx
import matplotlib.pyplot as plt
import itertools
from collections import deque

# --- Configuration ---
# Note: Backtracking is slow. Keep N_VERTICES small for this exact algorithm.
N_VERTICES = 100
P_EDGE = 0.1 # A denser graph makes the kernel problem harder

# --- Graph Generation ---
def generate_guaranteed_3colorable_graph(n, p):
    """Generates a random graph that is guaranteed to be 3-colorable."""
    print(f"Generating a random planted graph with n={n}, p={p}...")
    true_colors = {i: random.randrange(3) for i in range(n)}
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u in range(n):
        for v in range(u + 1, n):
            if true_colors[u] != true_colors[v]:
                if random.random() < p:
                    G.add_edge(u, v)
    if not nx.is_connected(G) and n > 1:
        print("Graph not connected, regenerating...")
        return generate_guaranteed_3colorable_graph(n, p)
    return G

# --- Hybrid Algorithm: Kernelization + Backtracking ---

def solve_with_kernelization_and_backtracking(original_graph):
    """
    An exact algorithm that combines Kernelization with a guaranteed
    Backtracking solver to find a 3-coloring.
    """
    if not original_graph.nodes():
        return True, {}

    # === Phase 1: Kernelization ===
    print("Phase 1: Starting Kernelization...")
    core_graph = original_graph.copy()
    removed_stack = []
    while True:
        # Find nodes with degree 2 or less
        low_degree_nodes = [node for node, degree in core_graph.degree() if degree <= 2]
        if not low_degree_nodes:
            break
        for node in low_degree_nodes:
            if core_graph.has_node(node):
                neighbors = list(core_graph.neighbors(node))
                removed_stack.append((node, neighbors))
                core_graph.remove_node(node)
    print(f"Kernelization complete. Core has {core_graph.number_of_nodes()} nodes.")

    # === Phase 2: Solve the Kernel with Exact Backtracking ===
    kernel_coloring = {}
    if core_graph.number_of_nodes() > 0:
        print("\nPhase 2: Solving kernel with exact Backtracking solver...")
        # Prepare for backtracking
        nodes_to_color = list(core_graph.nodes())
        coloring = {node: 0 for node in nodes_to_color} # 0 means uncolored

        is_kernel_colorable = backtrack_on_kernel(core_graph, coloring, nodes_to_color, 0)
        
        if not is_kernel_colorable:
            print("❌ Algorithm FAILED: The graph's kernel is not 3-colorable.")
            return False, {}
        
        kernel_coloring = coloring
        print("✅ SUCCESS: Found a valid 3-coloring for the kernel.")

    # === Phase 3: Post-processing ===
    print("\nPhase 3: Re-coloring simplified nodes...")
    final_coloring = kernel_coloring.copy()
    while removed_stack:
        node, neighbors = removed_stack.pop()
        neighbor_colors = {final_coloring.get(n) for n in neighbors if final_coloring.get(n)}
        new_color = 1
        while new_color in neighbor_colors:
            new_color += 1
        final_coloring[node] = new_color
    print("Post-processing complete.")
    
    return True, final_coloring

def backtrack_on_kernel(graph, coloring, nodes_to_color, node_index):
    """
    A recursive backtracking function to find a valid 3-coloring.
    This is an exact, brute-force search on the decision tree.
    """
    # Base case: If all vertices are colored, we found a solution.
    if node_index == len(nodes_to_color):
        return True

    current_node = nodes_to_color[node_index]
    
    # Try assigning each color (1, 2, 3) to the current node
    for color in [1, 2, 3]:
        # Check if this color assignment is valid
        is_safe = True
        for neighbor in graph.neighbors(current_node):
            if coloring.get(neighbor) == color:
                is_safe = False
                break
        
        # If the color is safe, make the assignment and recurse
        if is_safe:
            coloring[current_node] = color
            
            # Recurse to color the next vertex
            if backtrack_on_kernel(graph, coloring, nodes_to_color, node_index + 1):
                return True # If the recursive call found a solution, propagate success
            
            # If the recursive call failed, backtrack: undo the assignment
            coloring[current_node] = 0
            
    # If no color worked for this node, return False to trigger backtracking in the parent call
    return False


# --- Verification and Visualization ---
def check_coloring(graph, coloring):
    """Checks if a given coloring is valid for the graph."""
    if len(coloring) != graph.number_of_nodes():
        print(f"Coloring is incomplete! Colored {len(coloring)} of {graph.number_of_nodes()} nodes.")
        return False
    for u, v in graph.edges():
        if coloring.get(u) == coloring.get(v):
            print(f"Conflict found: Edge ({u}-{v}) has same color {coloring.get(u)}")
            return False
    return True

def visualize_graph(graph, coloring, title):
    pos = nx.spring_layout(graph, seed=42)
    color_map = {1: 'red', 2: 'green', 3: 'blue', 0: 'black'}
    node_colors = [color_map.get(coloring.get(node, 0)) for node in graph.nodes()]
    plt.figure(figsize=(12, 10))
    nx.draw(graph, pos, with_labels=True, node_color=node_colors,
            edge_color="gray", node_size=500, font_size=10, font_color='white')
    plt.title(title, fontsize=18)
    plt.show()

# --- Main Execution ---
if __name__ == "__main__":
    print("Algorithm: Kernelization + Exact Backtracking")
    print("Worst-Case Time Complexity: O(3^k * poly(k)) on the kernel of size k")
    print("This is an exact algorithm, guaranteed to find a solution if one exists.")
    print("-" * 50)
    
    G = generate_guaranteed_3colorable_graph(N_VERTICES, P_EDGE)
    
    is_colorable, final_coloring = solve_with_kernelization_and_backtracking(G)
    
    if is_colorable:
        print("\nSUCCESS: The hybrid algorithm found a valid 3-coloring.")
        if check_coloring(G, final_coloring):
            print("Verification successful: The coloring has no conflicts.")
            visualize_graph(G, final_coloring, "Final Graph Coloring (Kernelization + Backtracking)")
        else:
            print("Verification FAILED: The final coloring contains conflicts.")
    else:
        print("\nFAILURE: The algorithm determined the graph is not 3-colorable.")
