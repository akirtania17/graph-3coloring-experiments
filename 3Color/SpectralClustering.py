#!/usr/bin/env python3
import sys, os, warnings

# Silence MKL threading warnings
os.environ["OMP_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore", message=".*memory leak on Windows with MKL.*")

import numpy as np
import networkx as nx
import cvxpy as cp
import pycosat

# ANSI color helpers
def GREEN(s): return f"\033[92m{s}\033[0m"
def RED(s):   return f"\033[91m{s}\033[0m"

def is_3colorable_pycosat(G):
    """Diagnostic SAT‐solver check."""
    var, cnt = {}, 1
    for v in G.nodes():
        for c in (1,2,3):
            var[(v,c)], cnt = cnt, cnt+1
    clauses = []
    for v in G.nodes():
        clauses.append([var[(v,c)] for c in (1,2,3)])
        for a,b in ((1,2),(1,3),(2,3)):
            clauses.append([-var[(v,a)], -var[(v,b)]])
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var[(u,c)], -var[(v,c)]])
    return pycosat.solve(clauses) != 'UNSAT'

def kernelize(G):
    """Remove degree‐1 & 2 vertices until ≤3 remain."""
    Gk = G.copy()
    while Gk.number_of_nodes() > 3:
        low = [v for v,d in Gk.degree() if d in (1,2)]
        if not low:
            break
        Gk.remove_nodes_from(low)
    return Gk

def compile_sdp(n):
    """Build the standard 3‐coloring SDP relaxation."""
    W = cp.Variable((n,n), PSD=True)
    t = cp.Variable()
    Amsk = cp.Parameter((n,n), boolean=True)
    dmax = cp.Parameter(nonneg=True)
    cons = [
        cp.diag(W) == 1,
        cp.multiply(Amsk, W) == -0.5 * Amsk,
        cp.norm(cp.multiply(Amsk, W), 2) <= t,
        t >= 0, t <= dmax,
    ]
    return cp.Problem(cp.Minimize(t), cons), W, Amsk, dmax, t

def angle_clustering(X, r):
    """
    X: n×r matrix of embedded points (X = V * sqrt(lambda))
    r: embedding dimension (2 or 3)
    Returns list of labels in {0,1,2} by fixed 120° wedges.
    """
    # normalize rows to unit length
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Y = X / norms

    # compute azimuthal angle in [0,2π)
    theta = np.arctan2(Y[:,1], Y[:,0])
    theta = (theta + 2*np.pi) % (2*np.pi)

    # partition into 3 equal 120° arcs
    return np.floor(theta / (2*np.pi/3)).astype(int).tolist()


def main():
    if 'MOSEK' not in cp.installed_solvers():
        print(RED("ERROR: MOSEK not available"), file=sys.stderr)
        sys.exit(1)

    # ─── Choose your graph here ─────────────────────────
    G = nx.kneser_graph(5,2)
    # G = nx.complete_multipartite_graph(3,3,3)
    # G = nx.cycle_graph(11)
    # ────────────────────────────────────────────────────

    print(f"\nOriginal graph: |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}")

    # 1) Kernelize
    Gk = kernelize(G)
    print(f"After kernelization: |V|={Gk.number_of_nodes()}, |E|={Gk.number_of_edges()}")

    # 2) Diagnostic SAT check
    sat_ok = is_3colorable_pycosat(Gk)
    print("pycosat:", GREEN("SAT") if sat_ok else RED("UNSAT"))

    if Gk.number_of_nodes() <= 3:
        print(GREEN("Trivial kernel → 3-colorable"))
        return

    # 3) Build and solve SDP
    nodes = list(Gk.nodes())
    idx   = {v:i for i,v in enumerate(nodes)}
    A     = nx.to_numpy_array(Gk, nodelist=nodes, dtype=float)
    n     = len(nodes)
    dmax  = max(d for _,d in Gk.degree())

    prob, Wvar, Amsk, dmax_p, tvar = compile_sdp(n)
    Amsk.value, dmax_p.value = (A>0), dmax
    prob.solve(solver=cp.MOSEK, verbose=False)
    W = Wvar.value
    if W is None:
        print(RED("SDP failed → NOT 3-colorable"))
        return

    # 4) Eigen-decompose
    eigs, vecs = np.linalg.eigh(W)
    print("\nAll eigenvalues of W:")
    for ev in eigs:
        print(f"  {ev:.6f}")

    tol = 1e-8
    pos = eigs[eigs > tol]
    vals, cnts = np.unique(np.round(pos,10), return_counts=True)
    repeats = [(v,c) for v,c in zip(vals,cnts) if c>1]
    print("Positive bands:", list(vals))
    print("Repeats:", repeats if repeats else "None")

    distinct = np.unique(np.round(pos,6))
    rankW = len(pos)

    # Decide embedding dimension r
    if len(distinct) == 1:
        r = 2
    else:
        r = min(3, rankW)
    print(f"\nUsing embedding dimension r={r}")

    # 5) Build embedding X = V_take * sqrt(lambda_take)
    if len(distinct) == 1:
        # single band → take first two vectors
        lam = distinct[0]
        idxs = np.where(np.isclose(eigs, lam, atol=1e-6))[0]
        take = idxs[:2] if len(idxs)>=2 else np.where(eigs>tol)[0][:2]
    else:
        # take the top-r distinct eigenvalues
        chosen = sorted(distinct)[-r:]
        take = []
        for lam in chosen:
            i0 = np.where(np.isclose(eigs, lam, atol=1e-6))[0][0]
            take.append(i0)

    Vmat = vecs[:, take]                   # n×r
    Lamb = eigs[take]                      # length r
    X = Vmat * np.sqrt(Lamb)[None,:]       # n×r

    # 6) Angle‐clustering on the sphere/circle
    labels = angle_clustering(X, r)
    bad = [(u,v) for u,v in Gk.edges() if labels[idx[u]] == labels[idx[v]]]
    if not bad:
        print(GREEN(f"\n✅ Angle‐clustering (r={r}) succeeded"))
        print("Labels:", labels)
        print(GREEN("\nFINAL: 3-COLORABLE"))
        return
    else:
        print(RED(f"\n⚠️ Angle‐clustering (r={r}) conflict; falling back"))

    # 7) Simplex‐argmax fallback
    print(f"\nFallback simplex‐rounding with r={r}")
    basis = None
    if r == 2:
        basis = np.array([
            [1,0],
            [-0.5, np.sqrt(3)/2],
            [-0.5,-np.sqrt(3)/2]
        ])
    else:
        basis = np.array([
            [1,0,0],
            [-0.5, np.sqrt(3)/2,0],
            [-0.5,-np.sqrt(3)/2,0]
        ])
    labels = np.argmax(X.dot(basis.T), axis=1).tolist()
    bad = [(u,v) for u,v in Gk.edges() if labels[idx[u]] == labels[idx[v]]]
    if not bad:
        print(GREEN("\n✅ Simplex‐rounding succeeded"))
        print("Labels:", labels)
        print(GREEN("\nFINAL: 3-COLORABLE"))
    else:
        print(RED(f"\n❌ Simplex‐rounding failed on edge {bad[0]}"))
        print(RED("\nFINAL: NOT 3-COLORABLE"))

if __name__ == "__main__":
    main()
