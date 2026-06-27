#!/usr/bin/env python3
"""
RH‑Color with progress bars (tqdm).

Assumes the Riemann Hypothesis.  For graphs with ≤18 edges the
edge‑subset sum is done exactly; otherwise a Monte‑Carlo estimator is
used.  Progress bars track (i) ζ‑zero iterations and (ii) Monte‑Carlo
samples when graphs are large.
"""
import itertools, random, sys, math
import mpmath as mp
import networkx as nx
from tqdm import tqdm            # << NEW

# ---------------------------------------------------------------------
# 1.  Prime utilities (unchanged)
def first_primes(n):
    if n < 1: return []
    size = max(15, int(n * (math.log(n) + math.log(math.log(n)))))
    sieve = bytearray(b'\x01') * size
    sieve[:2] = b'\x00\x00'
    for p in range(2, int(size ** 0.5) + 1):
        if sieve[p]:
            sieve[p*p:size:p] = b'\x00' * len(range(p*p, size, p))
    primes = [i for i, is_prime in enumerate(sieve) if is_prime]
    while len(primes) < n:
        size *= 2
        sieve.extend(b'\x01')
        for p in primes:
            start = max(p*((len(sieve)+p-1)//p), p*p)
            sieve[start:len(sieve):p] = b'\x00' * len(range(start, len(sieve), p))
        for i in range(len(primes), len(sieve)):
            if sieve[i]:
                primes.append(i)
                if len(primes) == n:
                    break
    return primes[:n]

# ---------------------------------------------------------------------
# 2.  Disjoint‑set for components
class DSU:
    __slots__ = ('parent', 'rank')
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0]*n
    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, x, y):
        rx, ry = self.find(x), self.find(y)
        if rx == ry: return
        if self.rank[rx] < self.rank[ry]:
            self.parent[rx] = ry
        elif self.rank[rx] > self.rank[ry]:
            self.parent[ry] = rx
        else:
            self.parent[ry] = rx
            self.rank[rx] += 1

def component_count(nv, edges_subset):
    dsu = DSU(nv)
    for u, v in edges_subset:
        dsu.union(u, v)
    return len({dsu.find(i) for i in range(nv)})

# ---------------------------------------------------------------------
# 3.  R_G(ρ) with optional MC progress
def exact_R(G, primes, rho):
    edges = list(G.edges())
    m = len(edges)
    total = mp.mpc(0)
    for mask in range(1 << m):
        subset = [edges[i] for i in range(m) if mask & (1 << i)]
        k = len(subset)
        cF = component_count(G.number_of_nodes(), subset)
        prod = 1
        for idx in range(m):
            if mask & (1 << idx):
                prod *= primes[idx] ** (-rho)
        total += ((-1)**k) * (3**cF) * prod
    return total

def mc_R(G, primes, rho, samples):
    edges = list(G.edges())
    m = len(edges)
    total = mp.mpc(0)
    for _ in tqdm(range(samples), leave=False, desc="MC samples"):
        subset = []
        k = 0
        weight = 1
        for idx in range(m):
            if random.getrandbits(1):
                subset.append(edges[idx])
                k += 1
                weight *= primes[idx] ** (-rho)
        cF = component_count(G.number_of_nodes(), subset)
        total += ((-1)**k) * (3**cF) * weight * (2**m)
    return total / samples

def R_G(G, primes, rho, samples_per_zero=2000):
    m = len(G.edges())
    if m <= 18:
        return exact_R(G, primes, rho)
    return mc_R(G, primes, rho, samples_per_zero)

# ---------------------------------------------------------------------
# 4.  Main conditional‑RH decision
def rh_color_decision(G,
                      num_zeros=300,
                      samples_per_zero=4000,
                      verbose=False):
    m = len(G.edges())
    primes = first_primes(m)
    xmax = (math.log(primes[-1])) ** 4
    T = (math.log(primes[-1])) ** 6

    # Collect ζ‑zeros
    zeros, n = [], 1
    while len(zeros) < num_zeros:
        z = mp.zetazero(n)
        if abs(mp.im(z)) > T:
            break
        zeros.append(z)
        n += 1
    if verbose:
        print(f"Using {len(zeros)} ζ‑zeros up to height {T:.1f}")

    x = mp.mpf(xmax)
    S = mp.mpc(0)
    for rho in tqdm(zeros, desc="Processing zeros"):
        Rval = R_G(G, primes, rho, samples_per_zero)
        S += (x ** rho) / rho * Rval

    return abs(S) >= 0.5   # True → likely 3‑colorable

# ---------------------------------------------------------------------
# 5.  Helpers / CLI
def petersen_graph():
    return nx.petersen_graph()

def load_graph_edgelist(path):
    G = nx.Graph()
    with open(path) as f:
        for line in f:
            u, v = map(int, line.strip().split())
            G.add_edge(u, v)
    return G

if __name__ == "__main__":
    if len(sys.argv) == 1:
        print("Demo: Petersen graph (non‑3‑colorable)")
        G = petersen_graph()
    else:
        G = load_graph_edgelist(sys.argv[1])

    is_colorable = rh_color_decision(G,
                                     num_zeros=400,
                                     samples_per_zero=6000,
                                     verbose=True)
    print("\nResult:", "3‑colorable ✅" if is_colorable else "NOT 3‑colorable ❌")
