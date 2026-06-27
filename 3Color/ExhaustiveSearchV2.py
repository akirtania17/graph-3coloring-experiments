import itertools
import networkx as nx
from collections import deque
import pycosat

# --- Your existing routines, unmodified --- #

def is_3_colorable_sat_pycosat(G):
    var_map = {}
    counter = 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter
            counter += 1

    clauses = []
    # each vertex has at least one color
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    # no vertex has two colors
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    # adjacent vertices differ
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])

    sol = pycosat.solve(clauses)
    return sol != 'UNSAT'

def is_bipartite_with_colors(subgraph):
    color = {}
    for node in subgraph.nodes():
        if node not in color:
            q = deque([node])
            color[node] = 0
            while q:
                u = q.popleft()
                for w in subgraph.neighbors(u):
                    if w not in color:
                        color[w] = 1 - color[u]
                        q.append(w)
                    elif color[w] == color[u]:
                        return False, {}
    return True, color

def try_coloring(graph, red_seed):
    color = {v: None for v in graph.nodes()}
    color[red_seed] = 'Red'
    q = deque([red_seed])

    while q:
        u = q.popleft()
        for w in graph.neighbors(u):
            if color[w] is None:
                color[w] = 'X' if color[u]=='Red' else 'Red'
                q.append(w)
            elif color[u]=='Red' and color[w]=='Red':
                color[w] = 'X'
                q.append(w)

    x_nodes = [v for v,c in color.items() if c=='X']
    bip, bip_col = is_bipartite_with_colors(graph.subgraph(x_nodes))
    if not bip:
        return False, {}
    for v,bc in bip_col.items():
        color[v] = 'Green' if bc==0 else 'Blue'
    return True, color

def three_colorable(graph):
    seeds = sorted(graph.nodes(), key=lambda v: graph.degree(v), reverse=True)
    for s in seeds:
        ok, coloring = try_coloring(graph, s)
        if ok:
            return True, s, coloring
    return False, None, {}

# --- Enumeration + Testing harness with checkpoints --- #

def find_counterexamples(n):
    nodes = list(range(n))
    all_edges = list(itertools.combinations(nodes, 2))
    m = len(all_edges)

    failures = []
    total_tested = 0

    for mask in range(1 << m):
        E = [all_edges[i] for i in range(m) if (mask & (1 << i))]
        G = nx.Graph()
        G.add_nodes_from(nodes)
        G.add_edges_from(E)

        # skip bipartite or non-3-colorable
        if nx.is_bipartite(G): continue
        if not is_3_colorable_sat_pycosat(G): continue

        total_tested += 1
        # checkpoint every 10000
        if total_tested % 10000 == 0:
            print(f"{total_tested} 3-colorable graphs tested so far")

        alg_ok, seed, coloring = three_colorable(G)
        if not alg_ok:
            failures.append(E)

    print(f"Tested {total_tested} non-bipartite, 3-colorable graphs on {n} vertices.")
    print(f"Found {len(failures)} failure(s) where your heuristic did NOT find a coloring.\n")
    for idx, edge_list in enumerate(failures, 1):
        print(f"--- Failure #{idx} (|E|={len(edge_list)}) ---")
        print(edge_list)

    return failures

if __name__ == "__main__":
    # for n=6, this will report every 10000 graphs
    failures = find_counterexamples(n=7)
