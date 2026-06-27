import networkx as nx
import numpy as np
import random
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib import cm
from tqdm import tqdm
import pycosat

def verify_3_colorability_with_sat(G):
    """
    Uses the pycosat SAT solver to formally verify if a graph is 3-colorable.
    """
    var = lambda i, c: i * 3 + c + 1
    clauses = []
    for i in G.nodes():
        clauses.append([var(i, 0), var(i, 1), var(i, 2)])
        clauses.append([-var(i, 0), -var(i, 1)])
        clauses.append([-var(i, 0), -var(i, 2)])
        clauses.append([-var(i, 1), -var(i, 2)])
    for u, v in G.edges():
        clauses.append([-var(u, 0), -var(v, 0)])
        clauses.append([-var(u, 1), -var(v, 1)])
        clauses.append([-var(u, 2), -var(v, 2)])
    solution = pycosat.solve(clauses)
    return solution != "UNSAT"

def generate_planted_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-bipartite graph by planting a
    guaranteed 3-coloring.
    """
    max_attempts = 1000
    for _ in range(max_attempts):
        partitions = [[] for _ in range(3)]
        colors = {}
        for node_idx in range(n):
            color = random.randint(0, 2)
            partitions[color].append(node_idx)
            colors[node_idx] = color
        if any(len(part) == 0 for part in partitions):
            continue
        G = nx.Graph()
        G.add_nodes_from(range(n))
        for u in range(n):
            for v in range(u + 1, n):
                if colors[u] != colors[v] and random.random() < p:
                    G.add_edge(u, v)
        if nx.is_connected(G) and not nx.is_bipartite(G):
            return G
    return None

def generate_non_3_colorable_graph(n, p):
    """
    Generates a random, connected, non-3-colorable graph by using a
    SAT solver to verify its properties.
    """
    max_attempts = 1000
    for _ in range(max_attempts):
        G = nx.gnp_random_graph(n, p)
        if nx.is_connected(G) and not verify_3_colorability_with_sat(G):
            return G
    return None

def run_combined_belief_propagation(G, beta, gamma, num_iterations=20):
    """
    Runs belief propagation with both an external bias (beta) and an
    internal inertia (gamma). Returns the final magnetization.
    """
    n = G.number_of_nodes()
    beliefs = np.full((n, 3), 1.0 / 3.0)
    bias_vector = np.array([1.0, 0.0, 0.0])
    adj = [list(G.neighbors(i)) for i in range(n)]

    for _ in range(num_iterations):
        new_beliefs = np.zeros_like(beliefs)
        for i in range(n):
            # 1. Calculate pressure from neighbors
            if not adj[i]:
                pressure = np.zeros(3)
            else:
                neighbor_beliefs = beliefs[adj[i]]
                pressure = np.sum(neighbor_beliefs, axis=0)
            
            # 2. Calculate belief based on structure
            structural_belief = 1.0 / (1.0 + pressure)
            structural_belief /= np.sum(structural_belief)
            
            # 3. Mix structural belief with external bias
            biased_belief = (1 - beta) * structural_belief + beta * bias_vector
            biased_belief /= np.sum(biased_belief)
            
            # 4. Mix this new information with the old belief (inertia)
            final_belief = (1 - gamma) * biased_belief + gamma * beliefs[i]
            final_belief /= np.sum(final_belief)
            
            new_beliefs[i] = final_belief
            
        if np.allclose(beliefs, new_beliefs, atol=1e-5):
            break
        beliefs = new_beliefs
        
    magnetization = np.mean(beliefs[:, 0])
    return magnetization

def plot_3d_surfaces(beta_range, gamma_range, mag_grid1, mag_grid2):
    """
    Plots the magnetization response surfaces for two graphs.
    """
    fig = plt.figure(figsize=(18, 8))
    
    X, Y = np.meshgrid(beta_range, gamma_range)

    # --- Plot for 3-Colorable Graph ---
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    surf1 = ax1.plot_surface(X, Y, mag_grid1, cmap=cm.viridis,
                           linewidth=0, antialiased=False)
    ax1.set_title("3-Colorable Graph Response Surface", fontsize=14)
    ax1.set_xlabel("Bias (β)")
    ax1.set_ylabel("Inertia (γ)")
    ax1.set_zlabel("Magnetization")
    ax1.set_zlim(0, 1)
    fig.colorbar(surf1, shrink=0.5, aspect=5, ax=ax1)

    # --- Plot for Non-3-Colorable Graph ---
    ax2 = fig.add_subplot(1, 2, 2, projection='3d')
    surf2 = ax2.plot_surface(X, Y, mag_grid2, cmap=cm.inferno,
                           linewidth=0, antialiased=False)
    ax2.set_title("Non-3-Colorable Graph Response Surface", fontsize=14)
    ax2.set_xlabel("Bias (β)")
    ax2.set_ylabel("Inertia (γ)")
    ax2.set_zlabel("Magnetization")
    ax2.set_zlim(0, 1)
    fig.colorbar(surf2, shrink=0.5, aspect=5, ax=ax2)

    plt.show()

def main():
    """
    Main function to run the 2D parameter sweep analysis.
    """
    # --- PARAMETERS ---
    N_VAL = 50
    P_VAL = 0.15
    PARAM_STEPS = 20 # Number of steps for both beta and gamma
    # ------------------

    print("--- Generating Graphs ---")
    g_3_colorable = generate_planted_3_colorable_graph(N_VAL, P_VAL)
    g_non_3_colorable = generate_non_3_colorable_graph(N_VAL, P_VAL)

    if g_3_colorable is None or g_non_3_colorable is None:
        print("Failed to generate valid graphs. Try different parameters.")
        return

    beta_range = np.linspace(0, 1, PARAM_STEPS)
    gamma_range = np.linspace(0, 1, PARAM_STEPS)
    
    mag_grid1 = np.zeros((PARAM_STEPS, PARAM_STEPS))
    mag_grid2 = np.zeros((PARAM_STEPS, PARAM_STEPS))

    print(f"\n--- Running 2D Parameter Sweep ---")
    for i, gamma in enumerate(tqdm(gamma_range, desc="Inertia (γ)")):
        for j, beta in enumerate(beta_range):
            mag1 = run_combined_belief_propagation(g_3_colorable, beta, gamma)
            mag_grid1[i, j] = mag1
            
            mag2 = run_combined_belief_propagation(g_non_3_colorable, beta, gamma)
            mag_grid2[i, j] = mag2

    # --- Plot Results ---
    print("\n--- Plotting 3D Surfaces ---")
    plot_3d_surfaces(beta_range, gamma_range, mag_grid1, mag_grid2)

if __name__ == '__main__':
    main()
