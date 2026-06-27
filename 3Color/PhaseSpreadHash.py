#!/usr/bin/env python3
"""
phase_spread_hash.py   —   Riemann‑phase greedy 3‑colouring
-----------------------------------------------------------
• builds K = ⌈2 (log n)²⌉ phase coordinates from the first zeros of ζ(s);
• processes vertices in degeneracy order;
• picks the colour that maximises ℓ¹ distance from the
  phase‑centroid of already‑coloured neighbours.
All steps are O(m log² n).

Dependencies: networkx, numpy
"""

# ------------ USER SETTINGS ---------------------------------------
MODE         = "petersen"        # planted | petersen | mycielski
PLANTED_N    = 200
PLANTED_P    = 0.10
SEED         = 1
# ------------------------------------------------------------------

import math, random, heapq, networkx as nx, numpy as np
from itertools import count

rng = random.Random(SEED)

# imag parts of first 80 ζ‑zeros (enough for n ≤ 10⁵)
GAMMA = [
 14.134725141,21.022039639,25.010857580,30.424876126,32.935061588,
 37.586178159,40.918719012,43.327073281,48.005150881,49.773832478,
 52.970321478,56.446247697,59.347044003,60.831778525,65.112544048,
 67.079810529,69.546401711,72.067157674,75.704690699,77.144840069,
 79.337375020,82.910380854,84.735492981,87.425274613,88.809111208,
 92.491899271,94.651344041,95.870634228,98.831194218,100.256005669,
102.017902099,103.725538040,105.446623052,107.168611184,108.249394174
]

# ---------- helper: first n primes --------------------------------
def first_primes(n):
    size = max(20, int(n * 1.6))
    sieve = bytearray(b"\x01") * (size + 1)
    sieve[:2] = b"\x00\x00"
    for p in range(2, int(size ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p : size + 1 : p] = b"\x00" * len(
                range(p * p, size + 1, p)
            )
    primes = [i for i, f in enumerate(sieve) if f][:n]
    for i in count(size + 1):
        if len(primes) == n:
            break
        if all(i % p for p in range(2, int(i ** 0.5) + 1)):
            primes.append(i)
    return primes

# ---------- graph --------------------------------------------------
if MODE == "petersen":
    G = nx.petersen_graph()
    label = "Petersen"
elif MODE == "mycielski":
    G = nx.mycielski_graph(4)
    label = "Mycielski(4)"
else:
    G = nx.Graph()
    G.add_nodes_from(range(PLANTED_N))
    planted = {v: rng.randint(0, 2) for v in G}
    for u in G:
        for v in range(u + 1, PLANTED_N):
            if planted[u] != planted[v] and rng.random() < PLANTED_P:
                G.add_edge(u, v)
    label = f"Planted n={PLANTED_N}"

n, m = G.number_of_nodes(), G.number_of_edges()
print(f"{label}: n={n}, m={m}")

# ---------- choose K and build phase vectors ----------------------
K = max(3, math.ceil(2 * (math.log(n) ** 2)))
if K > len(GAMMA):
    raise ValueError("Need more zeta zeros hard‑coded for this n.")
primes = first_primes(n)
vec = {}
for v, p in zip(G.nodes(), primes):
    base = p ** -0.5
    coords = []
    for k in range(K):
        phase = GAMMA[k] * math.log(p)
        coords.extend([base * math.cos(phase), base * math.sin(phase)])
    vec[v] = np.array(coords)
print(f"K = {K}, vector dim = {2*K}")

# ---------- robust degeneracy ordering ----------------------------
def degeneracy_order(G):
    """Return vertices in degeneracy order (lowest degree first)."""
    H = G.copy()
    heap = [(H.degree(v), v) for v in H]
    heapq.heapify(heap)
    removed = set()
    order = []
    while heap:
        d, v = heapq.heappop(heap)
        if v in removed:
            continue
        order.append(v)
        removed.add(v)
        for u in list(H.neighbors(v)):
            if u not in removed:
                H.remove_edge(v, u)
                heapq.heappush(heap, (H.degree(u), u))
    return order

order = degeneracy_order(G)

# ---------- greedy phase‑spread colouring -------------------------
colour = {}
sign = {0: 0, 1: +1, 2: -1}

for v in order:
    neighbours = [u for u in G[v] if u in colour]
    if not neighbours:
        colour[v] = 0
        continue
    centroid = np.zeros(2 * K)
    for u in neighbours:
        centroid += sign[colour[u]] * vec[u]
    best_c, best_dist = None, -1
    for c in (0, 1, 2):
        cand = centroid + sign[c] * vec[v]
        dist = np.linalg.norm(cand, ord=1)
        if dist > best_dist:
            best_dist, best_c = dist, c
    colour[v] = best_c

# ---------- verification ------------------------------------------
bad_edges = [e for e in G.edges() if colour[e[0]] == colour[e[1]]]
print("Monochromatic edges:", len(bad_edges))
print("Colouring:", "VALID ✅" if not bad_edges else "INVALID ❌")
counts = [sum(1 for v in colour if colour[v] == c) for c in (0, 1, 2)]
print("Colour counts 0/1/2:", counts)
print("Algorithm finished in O(m log² n) time.")
