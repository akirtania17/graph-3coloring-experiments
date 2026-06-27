import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import cmath

# --- Core Framework Components ---

# The three "colors" are represented as the cube roots of unity on the complex plane.
COLORS = {
    'red': cmath.exp(0), # 1
    'green': cmath.exp(1j * 2 * np.pi / 3), # -0.5 + 0.866j
    'blue': cmath.exp(1j * 4 * np.pi / 3)  # -0.5 - 0.866j
}
COLOR_VECTORS = list(COLORS.values())
UNCOLORED = 0 + 0j

def calculate_next_state(G, current_coloring):
    """
    Calculates the next complete coloring of the graph based on the signal propagation rule.
    
    Returns:
        A new coloring dictionary, or the string "CONTRADICTION" if a null signal is detected.
    """
    next_coloring = {}
    
    for node in G.nodes():
        # Each node sums the signals from its neighbors in the current state
        neighbor_sum = sum(current_coloring.get(neighbor, UNCOLORED) for neighbor in G.neighbors(node))
        
        # Calculate the score for each possible color. The best color is the one that
        # makes the new local sum closest to zero.
        scores = [abs(neighbor_sum + color_vec) for color_vec in COLOR_VECTORS]
        
        min_score = min(scores)
        
        # Check for the "Null Signal" contradiction: if multiple colors are equally good.
        # We use a tolerance for floating point comparisons.
        if sum(1 for s in scores if np.isclose(s, min_score)) > 1:
            print(f"INFO: Contradiction (Null Signal) detected at Node {node}.")
            return "CONTRADICTION"
            
        # The new state is the color that uniquely minimizes the score.
        best_color_index = np.argmin(scores)
        next_coloring[node] = COLOR_VECTORS[best_color_index]
        
    return next_coloring

def is_valid_3_coloring(G, coloring):
    """
    Checks if a given coloring is a valid 3-coloring for the graph G.
    """
    for u, v in G.edges():
        # Using np.isclose for robust comparison of complex numbers
        if np.isclose(coloring[u], coloring[v]):
            return False
    return True

def visualize_coloring(G, title, coloring_dict):
    """
    Draws the graph with nodes colored according to the found solution.
    """
    if not coloring_dict:
        print("Cannot visualize empty coloring.")
        return
        
    plt.figure(figsize=(10, 8))
    pos = nx.spring_layout(G, seed=42)
    
    # Map the complex color vectors back to a simple index for plotting
    color_map = {vec: i for i, vec in enumerate(COLOR_VECTORS)}
    colors_list = [color_map.get(coloring_dict.get(n), 0) for n in G.nodes()]

    color_palette = ['#ef4444', '#22c55e', '#3b82f6']
    node_colors = [color_palette[c % len(color_palette)] for c in colors_list]

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=500)
    nx.draw_networkx_edges(G, pos, alpha=0.6)
    nx.draw_networkx_labels(G, pos, font_color='white', font_weight='bold')
    
    plt.title(title, fontsize=16)
    plt.show()

def main():
    # --- Step 1: Define the Graph to Test ---
    print("--- Step 1: Defining Test Graph ---")
    
    # --- Example 1: Petersen Graph (famously 3-colorable but hard for some algorithms) ---
    original_graph = nx.petersen_graph()

    # --- Example 2: 5-Cycle Graph (3-colorable) ---
    # original_graph = nx.cycle_graph(5)

    # --- Example 3: Complete Graph K4 (NOT 3-colorable) ---
    # original_graph = nx.complete_graph(4)

    print(f"Testing a graph with {original_graph.number_of_nodes()} nodes and {original_graph.number_of_edges()} edges.\n")
    visualize_coloring(original_graph, "Original Test Graph (Greedy Coloring)", nx.greedy_color(original_graph))

    # --- Step 2: The Discrete State-Space Traversal Algorithm ---
    print("--- Step 2: Running the Signal Propagation Framework ---")

    # Initialization for Floyd's Tortoise and Hare Algorithm
    # The state is a tuple of complex numbers, which is hashable for comparison.
    initial_coloring = {node: UNCOLORED for node in original_graph.nodes()}
    # Set a starting seed node
    start_node = max(original_graph.nodes(), key=lambda n: original_graph.degree[n])
    initial_coloring[start_node] = COLORS['red']

    tortoise_state = initial_coloring
    hare_state = initial_coloring
    
    max_steps = original_graph.number_of_nodes()**3 # A generous polynomial safety break
    
    for step in range(1, max_steps + 1):
        # Move Tortoise one step
        tortoise_state = calculate_next_state(original_graph, tortoise_state)
        if tortoise_state == "CONTRADICTION":
            print("\nRESULT: NOT 3-COLORABLE (Contradiction detected during simulation)")
            return

        # Move Hare two steps
        hare_state = calculate_next_state(original_graph, hare_state)
        if hare_state == "CONTRADICTION":
            print("\nRESULT: NOT 3-COLORABLE (Contradiction detected during simulation)")
            return
        hare_state = calculate_next_state(original_graph, hare_state)
        if hare_state == "CONTRADICTION":
            print("\nRESULT: NOT 3-COLORABLE (Contradiction detected during simulation)")
            return
        
        print(f"Step {step}: Tortoise and Hare are at different states.")

        # Check for collision
        # We convert dicts to sorted tuples of items to make them comparable
        tortoise_tuple = tuple(sorted(tortoise_state.items()))
        hare_tuple = tuple(sorted(hare_state.items()))

        if tortoise_tuple == hare_tuple:
            print(f"\nINFO: Cycle detected after {step} steps. Analyzing cycle...")
            
            # --- Step 3: Cycle Analysis ---
            cycle_states = [tortoise_state]
            current_state_in_cycle = calculate_next_state(original_graph, tortoise_state)
            
            # Re-create the cycle
            while tuple(sorted(current_state_in_cycle.items())) != tortoise_tuple:
                cycle_states.append(current_state_in_cycle)
                current_state_in_cycle = calculate_next_state(original_graph, current_state_in_cycle)
                if current_state_in_cycle == "CONTRADICTION":
                     print("\nRESULT: NOT 3-COLORABLE (Contradiction detected during cycle analysis)")
                     return

            print(f"INFO: Cycle has a length of {len(cycle_states)}.")

            # Check if every state in the cycle is a valid coloring
            for i, state in enumerate(cycle_states):
                if not is_valid_3_coloring(original_graph, state):
                    print(f"INFO: State {i} in the cycle is NOT a valid coloring.")
                    print("\nRESULT: NOT 3-COLORABLE (System is trapped in an invalid oscillation)")
                    visualize_coloring(original_graph, "Invalid Oscillating State", state)
                    return
            
            # If we get here, all states in the cycle are valid
            print("INFO: All states in the detected cycle are valid 3-colorings.")
            print("\nRESULT: 3-COLORABLE")
            visualize_coloring(original_graph, "A Valid 3-Coloring Found", cycle_states[0])
            return

    print(f"\nRESULT: UNDETERMINED (Max steps {max_steps} reached without detecting a cycle)")

if __name__ == "__main__":
    main()
