import random
import itertools
import networkx as nx
import matplotlib.pyplot as plt
from collections import deque
import imageio
import os
import shutil

# --- Bipartite Check Helper (Unchanged) ---
def is_bipartite_with_colors(subgraph):
    color = {}
    for node in subgraph.nodes():
        if node not in color:
            queue = deque([node])
            color[node] = 0
            while queue:
                u = queue.popleft()
                for v in subgraph.neighbors(u):
                    if v not in color:
                        color[v] = 1 - color[u]
                        queue.append(v)
                    elif color[v] == color[u]:
                        return False, {}
    return True, color

# --- Instrumented Core Heuristic ---
def try_coloring_visualized(graph, red_seed):
    """
    A generator version of the core heuristic that yields each step for visualization.
    """
    color = {node: None for node in graph.nodes()}
    if red_seed not in graph:
        yield True, color, "Seed node not in graph, trivially successful."
        return

    color[red_seed] = 'Red'
    queue = deque([red_seed])
    
    yield None, color, f"Starting core coloring. Seed is {red_seed}.", None

    while queue:
        current = queue.popleft()
        
        yield None, color, f"Processing node {current} from queue.", current

        for neighbor in graph.neighbors(current):
            # Standard coloring logic
            if color[neighbor] is None:
                if color[current] == 'Red':
                    color[neighbor] = 'X'
                else: # color[current] == 'X'
                    color[neighbor] = 'Red'
                queue.append(neighbor)
                yield None, color, f"Node {current} colors neighbor {neighbor}.", neighbor

            # Conflict resolution
            elif color[current] == 'Red' and color[neighbor] == 'Red':
                color[neighbor] = 'X'
                queue.append(neighbor)
                yield None, color, f"CONFLICT: Node {current} forces neighbor {neighbor} to 'X'.", neighbor

    x_nodes = [node for node, c in color.items() if c == 'X']
    x_subgraph = graph.subgraph(x_nodes)
    is_bip, bip_colors = is_bipartite_with_colors(x_subgraph)
    
    yield None, color, f"Core coloring finished. Checking if X-nodes are bipartite.", None

    if not is_bip:
        yield False, color, "X-nodes are NOT bipartite. This seed fails.", None
        return

    # Finalize the coloring of the core graph
    for node, c in bip_colors.items():
        color[node] = 'Green' if c == 0 else 'Blue'
        
    yield True, color, "X-nodes are bipartite. Core successfully colored.", None


# --- Instrumented Main Algorithm ---
def three_colorable_visualized(original_graph):
    """
    A generator that yields each step of the full algorithm for visualization.
    """
    core_graph = original_graph.copy()
    color_map = {node: None for node in original_graph.nodes()}
    removed_stack = []
    
    # === Phase 1: Pre-processing (Kernelization) ===
    yield color_map, f"Starting Phase 1: Pre-processing", None, []

    while True:
        low_degree_nodes = [node for node, degree in core_graph.degree() if degree <= 2 and core_graph.has_node(node)]
        if not low_degree_nodes:
            break
        
        yield color_map, f"Identified {len(low_degree_nodes)} nodes with degree <= 2.", None, low_degree_nodes

        for node in low_degree_nodes:
            if core_graph.has_node(node):
                neighbors = list(core_graph.neighbors(node))
                removed_stack.append((node, neighbors))
                core_graph.remove_node(node)
    
    # Show the final kernel
    removed_nodes_so_far = [item[0] for item in removed_stack]
    yield color_map, f"Kernel found. {len(removed_nodes_so_far)} nodes removed.", None, removed_nodes_so_far


    # === Phase 2: Core Coloring ===
    if not core_graph.nodes():
        yield color_map, "Core is empty. Trivial success.", None, removed_nodes_so_far
    else:
        # Try seeds in order (e.g., by degree)
        seeds = sorted(core_graph.nodes(), key=lambda v: core_graph.degree(v), reverse=True)
        core_success = False
        for red_seed in seeds:
            # Create a combined color map for visualization
            viz_color_map = {**color_map, **{node:None for node in core_graph.nodes()}}
            
            core_solver = try_coloring_visualized(core_graph, red_seed)
            for success, core_colors, message, current_node in core_solver:
                # Update the viz_color_map with the state from the core solver
                viz_color_map.update(core_colors)
                yield viz_color_map, f"Phase 2: {message}", current_node, removed_nodes_so_far
            
            if success:
                color_map.update(core_colors)
                core_success = True
                break # Found a working seed
        
        if not core_success:
            yield color_map, "Algorithm FAILED: No seed produced a valid core coloring.", None, removed_nodes_so_far
            return
            
    # === Phase 3: Post-processing (Re-insertion) ===
    yield color_map, "Starting Phase 3: Post-processing", None, removed_nodes_so_far
    
    while removed_stack:
        node, neighbors = removed_stack.pop()
        # The node is being added back, so it's no longer "removed"
        removed_nodes_so_far.remove(node)
        
        neighbor_colors = {color_map.get(n) for n in neighbors}
        available_colors = {'Red', 'Green', 'Blue'} - neighbor_colors
        
        chosen_color = available_colors.pop()
        color_map[node] = chosen_color
        yield color_map, f"Re-inserting node {node}. Coloring it {chosen_color}.", node, removed_nodes_so_far

    yield color_map, "Algorithm Finished Successfully!", None, []


# --- Visualization Engine ---
def visualize_algorithm_steps(graph, filename="algorithm_traversal.gif"):
    """
    Runs the visualized algorithm and generates an animated GIF of the process.
    """
    frames_dir = "temp_frames"
    if os.path.exists(frames_dir):
        shutil.rmtree(frames_dir)
    os.makedirs(frames_dir)

    print("Starting visualization... This may take a moment.")
    
    # Use a fixed layout for consistency across frames
    pos = nx.spring_layout(graph, seed=42)
    frame_files = []

    # Get the visual traversal iterator
    traversal_generator = three_colorable_visualized(graph)

    for i, (colors, message, current_node, removed_nodes) in enumerate(traversal_generator):
        plt.figure(figsize=(12, 10))
        
        # Define colors for plotting
        node_colors = []
        color_map = {'Red': 'red', 'Green': 'green', 'Blue': 'blue', 'X': '#800080'} # Purple for X
        
        for node in graph.nodes():
            if node in removed_nodes:
                node_colors.append('#d3d3d3') # Light gray for removed
            else:
                node_colors.append(color_map.get(colors.get(node), 'black')) # Black for None

        # Draw the graph
        nx.draw(graph, pos, with_labels=True, node_color=node_colors, edge_color='gray',
                node_size=500, font_size=10, font_color='white')

        # Highlight the current node with a yellow halo
        if current_node is not None:
            nx.draw_networkx_nodes(graph, pos, nodelist=[current_node], node_size=500,
                                   edgecolors='yellow', linewidths=4.0)
                                   
        # Highlight nodes identified for removal
        if "Identified" in message and removed_nodes:
             nx.draw_networkx_nodes(graph, pos, nodelist=removed_nodes, node_size=500,
                                   edgecolors='cyan', linewidths=4.0)

        plt.title(message, fontsize=14)
        
        # Save frame
        frame_filename = os.path.join(frames_dir, f"frame_{i:04d}.png")
        plt.savefig(frame_filename)
        plt.close()
        frame_files.append(frame_filename)
        print(f"Generated frame {i}: {message}", end='\r')

    # Create GIF
    print(f"\nStitching {len(frame_files)} frames into {filename}...")
    with imageio.get_writer(filename, mode='I', duration=0.8) as writer:
        for frame_file in frame_files:
            image = imageio.imread(frame_file)
            writer.append_data(image)
    
    # Cleanup
    shutil.rmtree(frames_dir)
    print("Done! GIF created successfully.")


# --- Main Execution ---
if __name__ == "__main__":
    # Generate a sample graph that is challenging but solvable
    # You can replace this with any graph you want to test
    n = 40
    extra_p = 0.05
    
    # Create a known 3-colorable graph structure
    colors = [random.randrange(3) for _ in range(n)]
    edges = set()

    order = list(range(n))
    random.shuffle(order)
    if n > 1 and colors[order[1]] == colors[order[0]]:
        colors[order[1]] = (colors[order[0]] + 1) % 3
    for i in range(1, n):
        v = order[i]
        candidates = [order[j] for j in range(i) if colors[order[j]] != colors[v]]
        if candidates:
            w = random.choice(candidates)
            edges.add(tuple(sorted((v, w))))

    for u in range(n):
        for v in range(u + 1, n):
            if colors[u] != colors[v] and random.random() < extra_p:
                edges.add(tuple(sorted((u,v))))

    G = nx.Graph()
    G.add_edges_from(list(edges))

    print(f"Created a graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges.")

    # Run the visualization
    visualize_algorithm_steps(G)