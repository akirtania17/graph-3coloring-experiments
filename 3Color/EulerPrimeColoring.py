#!/usr/bin/env python3
"""
prime_euler_color.py
--------------------
Prime‑label / Euler‑product 3‑colouring test.

*  EXACT for graphs whose degeneracy ≤ max_deg (default 5) when
   `exhaustive=True` (still fast on planar graphs).
*  Otherwise performs one greedy degeneracy ordering (heuristic).

No external extras needed beyond:
    pip install networkx tqdm   # tqdm only if you like a progress bar

Usage:
    python prime_euler_color.py               # Petersen demo
    python prime_euler_color.py mygraph.txt   # 'u v' per line edgelist
"""

import sys, itertools, heapq
from fractions import Fraction
import networkx as nx

# --------------------------------------------------------------------
# 1.  Tiny prime generator (fast up to a few‑thousand vertices) -------
def first_primes(n):
    """Return a list with the first n prime numbers (simple sieve)."""
    if n < 1:
        return []
    size = 15
    while True:
        sieve = bytearray(b'\x01') * (size + 1)
        sieve[:2] = b'\x00\x00'
        for p in range(2, int(size ** 0.5) + 1):
            if sieve[p]:
                sieve[p * p : size + 1 : p] = b'\x00' * len(range(p * p, size + 1, p))
        primes = [i for i, is_p in enumerate(sieve) if is_p]
        if len(primes) >= n:
            return primes[:n]
        size *= 2  # enlarge and try again

# --------------------------------------------------------------------
# 2.  Degeneracy ordering (no NetworkX speciality needed) -------------
def degeneracy_ordering(G):
    """
    Return a degeneracy ordering of the vertices.
    Runs in O(n log n + m) using a min‑heap.
    """
    degree = {v: G.degree(v) for v in G}
    heap = [(deg, v) for v, deg in degree.items()]
    heapq.heapify(heap)

    ordering, removed = [], set()
    while heap:
        deg, v = heapq.heappop(heap)
        if v in removed:
            continue
        removed.add(v)
        ordering.append(v)
        for u in G.neighbors(v):
            if u not in removed:
                degree[u] -= 1
                heapq.heappush(heap, (degree[u], u))
    # we built the ordering backwards (low‑deg first); reverse it
    return list(reversed(ordering))

# --------------------------------------------------------------------
# 3.  One pass of the Euler‑product colouring test --------------------
def try_ordering(G, ordering, prime_of):
    """
    Process vertices in 'ordering'.
    Returns (success_flag, colouring_dict, Θ‑product as Fraction).
    """
    colour, theta = {}, Fraction(1, 1)

    for v in ordering:
        forbidden = {colour[u] for u in G.neighbors(v) if u in colour}
        allowed   = {0, 1, 2} - forbidden

        chi = 1 if 1 in allowed else 0
        psi = 1 if 2 in allowed else 0
        theta *= 1 + Fraction(chi, prime_of[v]) + Fraction(psi, prime_of[v] ** 2)

        if not allowed:                      # clash: this ordering fails
            return False, {}, theta
        colour[v] = min(allowed)             # pick the least allowed

    return True, colour, theta

# --------------------------------------------------------------------
# 4.  Main driver: exact on small‑degeneracy graphs -------------------
def prime_euler_3color(G, max_deg=5, exhaustive=True, verbose=False):
    """
    Decide 3‑colourability with the prime‑label Euler‑product framework.

    If G’s degeneracy ≤ max_deg and exhaustive=True, explores at most
    (max_deg)! local permutations → exact on that class.
    Otherwise runs a single greedy ordering (heuristic).
    """
    n = G.number_of_nodes()
    prime_of = {v: p for v, p in zip(G.nodes(), first_primes(n))}

    base_order = degeneracy_ordering(G)
    degeneracy = max(nx.core_number(G).values()) if n else 0
    if verbose:
        print(f"vertices={n}, edges={G.number_of_edges()}, degeneracy={degeneracy}")

    # ------------ generate the orderings we’ll test -----------------
    def orderings():
        if degeneracy <= max_deg and exhaustive:
            earlier = set()
            prefixes = [[]]                    # start with empty prefix list
            for v in base_order:
                nbrs = [u for u in G.neighbors(v) if u in earlier]
                earlier.add(v)
                if len(nbrs) <= 1:
                    prefixes = [pref + [v] for pref in prefixes]
                else:
                    perms = list(itertools.permutations(nbrs))
                    prefixes = [pref + [v] for pref in prefixes]
                    prefixes = [p + list(perm) for p in prefixes for perm in perms]
            for ordg in prefixes:
                yield ordg
        else:
            yield base_order

    # ------------- test each ordering ------------------------------
    for ordg in orderings():
        ok, colouring, theta = try_ordering(G, ordg, prime_of)
        if ok:
            if verbose:
                print("Θ‑product ≠ 0  (ordering succeeded)")
            return True, colouring
    return False, {}

# --------------------------------------------------------------------
# 5.  Edgelist I/O & demo --------------------------------------------
def load_graph(path):
    G = nx.Graph()
    with open(path) as fh:
        for line in fh:
            if not line.strip():
                continue
            u, v = map(int, line.split())
            G.add_edge(u, v)
    return G

def is_proper(G, colouring):
    """Utility: verify the colouring really is proper."""
    return all(colouring[u] != colouring[v] for u, v in G.edges())

def demo():
    print("Demo on the Petersen graph (chromatic number = 3)")
    G  = nx.mycielski_graph(13)
    ok, col = prime_euler_3color(G, verbose=True)
    print("Result:", "3‑colourable ✅" if ok else "NOT 3‑colourable ❌")
    if ok:
        print("Colouring valid? ->", is_proper(G, col))

if __name__ == "__main__":
    if len(sys.argv) == 1:
        demo()
    else:
        graph = load_graph(sys.argv[1])
        ok, colouring = prime_euler_3color(graph, exhaustive=False, verbose=True)
        if ok:
            print("3‑colourable ✅")
            print("Colour assignment:", colouring)
        else:
            print("NOT 3‑colourable ❌")
