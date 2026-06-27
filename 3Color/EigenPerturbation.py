#!/usr/bin/env python3
# ------------------------------------------------------------
#  Improved 3‑coloring via spectral orthant rounding + rotations
#  – multiple embeddings
#  – multi‑scale angle search
#  – optional random jitter
# ------------------------------------------------------------
import math, random, itertools
from typing import Dict, Tuple

import numpy as np
import networkx as nx
from scipy.linalg import eigh, svd

# ========= helpers ==========================================================
def adjacency_matrix(G):               # dense → fine up to ≈3k vertices
    return nx.to_numpy_array(G, dtype=float)

def laplacian_matrix(G):
    return nx.linalg.laplacianmatrix.laplacian_matrix(G).todense().A

def two_extreme_eigvecs(M):
    vals, vecs = eigh(M)
    return np.column_stack((vecs[:, np.argmax(vals)], vecs[:, np.argmin(vals)]))

def two_top_positive(M):
    vals, vecs = eigh(M)
    ids = np.argsort(vals)[-2:]
    return vecs[:, ids]

def two_smallest_nonzero(L):
    vals, vecs = eigh(L)
    ids = np.argsort(vals)
    return vecs[:, ids[1:3]]            # skip zero eigenvalue

def two_svd_incidence(G):
    B = nx.incidence_matrix(G, oriented=True).todense().A
    _, _, vh = svd(B, full_matrices=False)
    return vh.T[:, :2]

def orthant_colors(X):
    x, y = X[:, 0], X[:, 1]
    return np.where((x >= 0) & (y <  0), 0,
           np.where((x <  0) & (y <  0), 1, 2))

def rotate(X, theta):
    c, s = math.cos(theta), math.sin(theta)
    R = np.array([[c, -s],
                  [s,  c]])
    return X @ R

def conflicts(G, colors):
    e = np.array(G.edges())
    return e[colors[e[:,0]] == colors[e[:,1]]]

# ========= core routine =====================================================
def spectral_3color(
        G: nx.Graph,
        max_outer      = 5,    # embeddings to try
        max_inner      = None, # n*n per embedding by default
        scales         = 5,    # how many halving steps of theta
        jitter_trials  = 20,
        verbose        = False
    ) -> Tuple[bool, Dict[int,int]]:

    n = G.number_of_nodes()
    max_inner = max_inner or n*n
    embeddings = [
        lambda: two_extreme_eigvecs(adjacency_matrix(G)),
        lambda: two_top_positive(adjacency_matrix(G)),
        lambda: two_smallest_nonzero(laplacian_matrix(G)),
        lambda: two_svd_incidence(G),
    ]
    tried = 0

    for build in embeddings:
        tried += 1
        if tried > max_outer: break
        try:
            X = np.asarray(build(), dtype=float)
        except Exception:
            continue                                   # numerical failure, skip
        if X.shape[1] < 2: continue

        colors = orthant_colors(X)
        bad = conflicts(G, colors)
        if verbose:
            print(f"[embed {tried}] initial conflicts = {len(bad)}")

        tiny = 1.0 / (8*n)
        for inner in range(max_inner):
            if not len(bad):
                return True, {v:int(c) for v,c in zip(G, colors)}
            progress = False

            for u, v in bad:
                # explore a ladder of step sizes ± tiny / 2^k
                for k in range(scales):
                    step = tiny / (2**k)
                    for sgn in (+1, -1):
                        theta = sgn * step * math.copysign(1.0, X[u,1]-X[v,1])
                        X_try = rotate(X, theta)
                        col_try = orthant_colors(X_try)
                        bad_try = conflicts(G, col_try)
                        if len(bad_try) < len(bad):
                            X, colors, bad = X_try, col_try, bad_try
                            progress = True
                            if verbose:
                                print(f"  iter {inner}: "
                                      f"edges ↓ {len(bad):3d}, "
                                      f"θ={theta:+.4g}")
                            break
                    if progress: break
                if progress: break

            if progress: continue

            # --- random jitter fallback -------------------------------------
            ok_rand = False
            for _ in range(jitter_trials):
                theta = random.uniform(-tiny, tiny)
                X_try = rotate(X, theta)
                col_try = orthant_colors(X_try)
                if len(conflicts(G, col_try)) < len(bad):
                    X, colors, bad = X_try, col_try, conflicts(G, col_try)
                    ok_rand = True
                    break
            if ok_rand:
                if verbose: print("  random jitter improved!")
                continue

            if verbose: print("  stuck on this embedding.")
            break   # move to next embedding

    if verbose:
        print("✘   All embeddings exhausted without success.")
    return False, {}
# ========= demo =============================================================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Improved spectral 3‑coloring")
    parser.add_argument("--n", type=int, default=60)
    parser.add_argument("--d", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed); np.random.seed(args.seed)
    G = nx.random_regular_graph(d=args.d, n=args.n, seed=args.seed)
    ok, color = spectral_3color(G, verbose=True)
    print("SUCCESS" if ok else "FAIL")
