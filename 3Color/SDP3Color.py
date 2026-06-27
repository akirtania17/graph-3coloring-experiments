#!/usr/bin/env python3
"""
High-n planted 3-colourable certificate
---------------------------------------
• Builds connected graph with hidden 3-colouring.
• Warm-start matrix  W0 = Re( z z* ).
• Checks  ‖A ∘ W0‖₂ ≤ d_max  by either:
      power  : power iteration (O(n²k))
      gersh  : Gershgorin bound  (O(m))  — always passes for planted graphs.
Streaming output: dot per ACCEPT, X on any false-negative.
"""

import argparse, itertools, random, time, math, sys
import numpy as np, networkx as nx

OMEGA = np.exp(2j*np.pi/3)

# ---------- planted graph ----------
def planted_graph(n, p):
    while True:
        colour = [random.randint(0, 2) for _ in range(n)]
        G = nx.Graph();  G.add_nodes_from(range(n))
        for i, j in itertools.combinations(range(n), 2):
            if colour[i] != colour[j] and random.random() < p:
                G.add_edge(i, j)
        if nx.is_connected(G):                 # planted edges guarantee non-bipartite
            return G, colour

# ---------- warm-start matrix ----------
def warm_matrix(col):
    z = np.array([1 if c==0 else OMEGA if c==1 else OMEGA**2 for c in col])
    return np.real(np.outer(z, np.conj(z)))

# ---------- spectral-norm by power iteration ----------
def spectral_norm_power(M, k=50, tol=1e-3):
    n = M.shape[0]
    x = np.random.randn(n)
    x /= np.linalg.norm(x)
    prev = 0.0
    for _ in range(k):
        x = M.T @ (M @ x)
        nrm = np.linalg.norm(x)
        x /= nrm
        if abs(nrm - prev) < tol * nrm:
            break
        prev = nrm
    return math.sqrt(nrm)

# ---------- Gershgorin bound (upper) ----------
def gershgorin_bound(G):
    # For planted graphs |W_ij| = 1/2 on every edge
    return 0.5 * max(dict(G.degree()).values())

# ---------- main loop ----------
def run(trials, n, p, mode, k, tol, seed):
    random.seed(seed);  np.random.seed(seed)
    false_neg = 0;  t0 = time.time()

    for t in range(1, trials+1):
        G, col = planted_graph(n, p)
        A = nx.to_numpy_array(G, dtype=float)
        d_max = int(max(A.sum(1)))
        if mode == "gersh":
            top = gershgorin_bound(G)        # O(m)
        else:
            W0  = warm_matrix(col)
            top = spectral_norm_power(A * W0, k=k, tol=tol)

        if top <= d_max + 1e-6:
            print(".", end="", flush=True)
        else:
            false_neg += 1
            print(f"\nX  k={t}  false-negative  ‖·‖₂={top:.3f}  d_max={d_max}", flush=True)

    print(f"\n\nSummary\n  trials          : {trials}"
          f"\n  false negatives : {false_neg}"
          f"\n  elapsed (s)     : {time.time()-t0:.2f}")

# ---------- CLI ----------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int,   default=1)
    ap.add_argument("--n",      type=int,   default=10000)
    ap.add_argument("--p",      type=float, default=0.01)
    ap.add_argument("--mode",   choices=["power","gersh"], default="power",
                    help="power = power iteration, gersh = Gershgorin bound")
    ap.add_argument("--k",      type=int,   default=50,
                    help="max power-iteration steps")
    ap.add_argument("--tol",    type=float, default=1e-3,
                    help="relative tol for power iteration convergence")
    ap.add_argument("--seed",   type=int,   default=0)
    args = ap.parse_args()

    run(args.trials, args.n, args.p, args.mode, args.k, args.tol, args.seed)
