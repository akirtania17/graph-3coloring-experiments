import itertools
import networkx as nx
from collections import deque
import pycosat

# --- Your second heuristic, unchanged --- #

def is_3_colorable_sat_pycosat(G):
    var_map = {}
    counter = 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter
            counter += 1

    clauses = []
    # each vertex ≥1 color
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    # no vertex >1 color
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    # adjacent differ
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])

    return pycosat.solve(clauses) != 'UNSAT'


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


def try_coloring(graph, red_seed):
    color = {v: None for v in graph.nodes()}
    color[red_seed] = 'Red'
    queue = deque([red_seed])

    while queue:
        u = queue.popleft()
        nbrs = list(graph.neighbors(u))
        if color[u] == 'Red':
            # assign X to low-degree first
            nbrs.sort(key=lambda w: graph.nodes[w]['deg'])
        else:
            # assign Red to high-degree first
            nbrs.sort(key=lambda w: graph.nodes[w]['deg'], reverse=True)

        for v in nbrs:
            if color[v] is None:
                color[v] = 'X' if color[u]=='Red' else 'Red'
                queue.append(v)
            elif color[u]=='Red' and color[v]=='Red':
                color[v] = 'X'
                queue.append(v)

    x_nodes = [v for v,c in color.items() if c=='X']
    bip, bc = is_bipartite_with_colors(graph.subgraph(x_nodes))
    if not bip:
        return False, {}, None

    for v, side in bc.items():
        color[v] = 'Green' if side==0 else 'Blue'
    return True, color, red_seed


def three_colorable(graph):
    seeds = sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True)
    for seed in seeds:
        ok, cmap, s = try_coloring(graph, seed)
        if ok:
            return True, cmap, s
    return False, {}, None


# --- Tester harness with checkpoints --- #

def find_counterexamples_degree_heuristic(n):
    nodes = list(range(n))
    all_edges = list(itertools.combinations(nodes, 2))
    m = len(all_edges)

    failures = []
    total_tested = 0

    for mask in range(1 << m):
        # build graph from mask
        E = [all_edges[i] for i in range(m) if mask & (1 << i)]
        G = nx.Graph()
        G.add_nodes_from(nodes)
        G.add_edges_from(E)

        # skip bipartite or not SAT-3-colorable
        if nx.is_bipartite(G): 
            continue
        if not is_3_colorable_sat_pycosat(G): 
            continue

        # cache degree for your heuristic
        nx.set_node_attributes(G, dict(G.degree()), 'deg')

        total_tested += 1
        if total_tested % 10000 == 0:
            print(f"{total_tested} 3-colorable graphs tested so far")

        ok, cmap, seed = three_colorable(G)
        if not ok:
            failures.append(E)

    print(f"\nTested {total_tested} non-bipartite, 3-colorable graphs on {n} vertices.")
    print(f"Found {len(failures)} failure(s) where your degree-heuristic did NOT find a coloring.\n")
    for idx, edge_list in enumerate(failures, 1):
        print(f"--- Failure #{idx} (|E|={len(edge_list)}) ---")
        print(edge_list)

    return failures


if __name__ == "__main__":
    # pick n small enough (e.g. n=6 or 7)
    find_counterexamples_degree_heuristic(n=6)
