import numpy as np
import networkx as nx
from sklearn.cluster import KMeans

def create_graphs():
    """Creates and returns a dictionary of NetworkX graphs."""
    graphs = {}

    # Petersen Graph
    petersen = nx.petersen_graph()
    graphs["petersen"] = petersen

    # Complete Graph K4
    k4 = nx.complete_graph(4)
    graphs["k4"] = k4

    # 5-Cycle Graph
    cycle5 = nx.cycle_graph(5)
    graphs["cycle5"] = cycle5
    
    # 7-Cycle Graph
    cycle7 = nx.cycle_graph(7)
    graphs["cycle7"] = cycle7
    
    return graphs

def run_spectral_diffusion(graph_name, graph, max_steps=500, dt=0.05, convergence_threshold=1e-5):
    """
    Runs an improved spectral diffusion simulation to find a 3-coloring.

    This method uses two key improvements:
    1.  Spectral Initialization: Uses the eigenvectors of the Laplacian to
        create a high-quality initial state, rather than random seeding.
    2.  Simulated Annealing: The "snapping" force that pushes colors to
        pure states starts weak and increases over time, preventing the
        simulation from getting stuck in a local minimum too early.

    Args:
        graph_name (str): The name of the graph for printing purposes.
        graph (nx.Graph): The NetworkX graph object to run the simulation on.
        max_steps (int): The maximum number of iterations to run.
        dt (float): The time step for the diffusion process.
        convergence_threshold (float): The threshold for change below which the simulation is considered converged.
    """
    print(f"--- Starting Spectral Diffusion for '{graph_name}' Graph ---")
    n = graph.number_of_nodes()

    if n < 3:
        print("Graph is too small to require 3 colors.")
        return

    # --- 1. Smart Initialization using Spectral Clustering ---
    laplacian = nx.normalized_laplacian_matrix(graph).toarray()
    eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
    
    # Use a 3D embedding for better initial clustering
    embedding = eigenvectors[:, 1:4]
    
    # Get initial cluster assignments from K-Means
    kmeans = KMeans(n_clusters=3, random_state=42, n_init='auto')
    initial_coloring = kmeans.fit_predict(embedding)
    
    # Create the initial color state matrix based on the clustering
    color_states = np.zeros((n, 3))
    for i, color_index in enumerate(initial_coloring):
        color_states[i, color_index] = 1.0
        
    print("Initialized states using spectral clustering.")

    # --- 2. Run Diffusion Loop with Annealing ---
    PURE_COLORS = np.identity(3)

    for step in range(max_steps):
        old_color_states = np.copy(color_states)

        # a. Diffusion Step (C' = C - dt * L * C)
        laplacian_effect = laplacian @ color_states
        color_states = color_states - dt * laplacian_effect

        # b. Annealing: Snapping strength increases over time
        # Starts weak, gets stronger as the simulation "cools"
        snap_strength = 0.01 + (0.5 - 0.01) * (step / max_steps)

        # c. Discretization ("Snapping") Step
        for i in range(n):
            current_state = color_states[i]
            
            distances = np.sum((PURE_COLORS - current_state)**2, axis=1)
            closest_color_index = np.argmin(distances)
            closest_pure_color = PURE_COLORS[closest_color_index]
            
            snap_force = (closest_pure_color - current_state) * snap_strength
            updated_state = current_state + snap_force
            
            row_sum = np.sum(updated_state)
            color_states[i] = updated_state / row_sum if row_sum > 1e-6 else [1/3, 1/3, 1/3]

        # Check for convergence
        total_change = np.sum(np.abs(color_states - old_color_states))
        if total_change < convergence_threshold:
            print(f"\nSystem converged after {step + 1} steps.")
            break
    else:
        print(f"\nMax steps ({max_steps}) reached.")

    # --- 3. Verify Final Result ---
    final_coloring = np.argmax(color_states, axis=1)
    is_valid = is_valid_3_coloring(graph, final_coloring)

    print("\n--- Final Result ---")
    if is_valid:
        print("SUCCESS: A valid 3-coloring was found!")
    else:
        print("FAILURE: The final state is not a valid 3-coloring.")
    
    print("\nFinal Coloring (Node -> Color Index [0, 1, 2]):")
    for i, node in enumerate(sorted(graph.nodes())):
        print(f"  Node {node:2d}: {final_coloring[i]}")


def is_valid_3_coloring(graph, coloring):
    """Checks if a given coloring is a valid 3-coloring for the graph."""
    node_list = sorted(list(graph.nodes()))
    node_map = {node: i for i, node in enumerate(node_list)}

    for u, v in graph.edges():
        idx_u = node_map[u]
        idx_v = node_map[v]
        if coloring[idx_u] == coloring[idx_v]:
            print(f"Conflict found: Edge ({u}, {v}) has same color {coloring[idx_u]}.")
            return False
    return True


if __name__ == "__main__":
    # Create graphs using NetworkX
    all_graphs = create_graphs()
    
    # --- Select which graph to run ---
    selected_graph_name = "petersen"
    selected_graph = all_graphs[selected_graph_name]
    run_spectral_diffusion(selected_graph_name, selected_graph)
    
    print("\n" + "="*40 + "\n")

    selected_graph_name = "k4"
    selected_graph = all_graphs[selected_graph_name]
    run_spectral_diffusion(selected_graph_name, selected_graph)
