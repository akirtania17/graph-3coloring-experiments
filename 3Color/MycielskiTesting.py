#!/usr/bin/env python3
import numpy as np
import networkx as nx
import cvxpy as cp
import pycosat
import itertools
import sys

# ANSI colours & helper functions
def GREEN(text): return f'\033[92m{text}\033[0m'
def RED(text):   return f'\033[91m{text}\033[0m'
CHECK, CROSS = '✓', '✗'

# === SAT-based 3-colorability check via pycosat ===
def is_3colorable_pycosat(G):
    var_map = {};
    counter = 1
    for v in G.nodes():
        for c in (1,2,3):
            var_map[(v,c)] = counter; counter += 1
    clauses = []
    for v in G.nodes():
        clauses.append([var_map[(v,c)] for c in (1,2,3)])
    for v in G.nodes():
        for c1,c2 in itertools.combinations((1,2,3),2):
            clauses.append([-var_map[(v,c1)], -var_map[(v,c2)]])
    for u,v in G.edges():
        for c in (1,2,3):
            clauses.append([-var_map[(u,c)], -var_map[(v,c)]])
    return pycosat.solve(clauses) != 'UNSAT'

# === SDP-based helpers ===
def is_psd(M):
    try:
        return np.linalg.eigvalsh(M, UPLO='L')[0] >= -1e-12
    except:
        return False

def cert_ok(A, W, tv, dmax):
    if W is None or not is_psd(W):
        return False
    # edge inner-products = -1/2 (skip if no edges)
    mask = (A > 0)
    if mask.any():
        # flatten masked entries
        diffs = W[mask] + 0.5
        if diffs.size > 0 and np.max(np.abs(diffs)) > 1e-8:
            return False
    # spectral norm check
    lam = np.linalg.svd(A * W, compute_uv=False)
    if lam.size == 0:
        return False
    spec = lam[0]
    return spec <= dmax + 1e-8 and abs(tv - spec) <= 1e-8

def compile_sdp(n):
    W = cp.Variable((n,n), PSD=True)
    Amsk = cp.Parameter((n,n), boolean=True)
    dmax = cp.Parameter(nonneg=True)
    t = cp.Variable()
    cons = [cp.diag(W)==1,
            cp.multiply(Amsk,W)==-0.5*Amsk,
            cp.norm(cp.multiply(Amsk,W),2)<=t,
            t>=0, t<=dmax]
    return cp.Problem(cp.Minimize(t), cons), W, Amsk, dmax, t

# === Main test: Mycielski-5 graph ===
def main():
    if 'MOSEK' not in cp.installed_solvers():
        print(RED('ERROR: MOSEK not available')); sys.exit(1)

    # Build Mycielski-5: iterated Mycielskian starting from C5
    G = nx.mycielski_graph(7)
    name = f"Mycielski-5 graph ({G.number_of_nodes()} vertices, chromatic ≥6)"
    print(f"=== Testing {name} ===")
    print('Nodes:', G.number_of_nodes(), 'Edges:', G.number_of_edges())

    # SAT check
    print('pycosat:', GREEN(CHECK) if is_3colorable_pycosat(G) else RED(CROSS))

    # SDP solve
    A = nx.to_numpy_array(G, dtype=float)
    n = G.number_of_nodes()
    dmax = max(dict(G.degree()).values())
    prob, W, Amsk, dmax_par, t = compile_sdp(n)
    Amsk.value, dmax_par.value = (A>0), dmax
    prob.solve(solver=cp.MOSEK, verbose=False, ignore_dpp=True)

    # Eigenvalues
    Wm = W.value
    if Wm is not None:
        eigs = np.linalg.eigvalsh(Wm)
        print('Eigenvalues of W:')
        for val in eigs:
            print(f'  {val:.6f}')
        nonz = eigs[eigs>1e-8]
        vals, cnts = np.unique(np.round(nonz,6), return_counts=True)
        reps = [(v,c) for v,c in zip(vals,cnts) if c>1]
        print('Repeated nonzero eigenvalues:', reps)
    else:
        print(RED('No W returned'))

    # Rank & status
    rk = np.linalg.matrix_rank(Wm) if Wm is not None else 0
    print('Rank of W:', GREEN(rk) if rk==5 else RED(rk))
    tv = float(t.value) if t.value is not None else float('inf')
    ok = (prob.status==cp.OPTIMAL and tv<=dmax+1e-8)
    print('SDP:', GREEN(CHECK) if ok else RED(CROSS), 'status=',prob.status,f', t={tv:.6f}')
    print('Cert:', GREEN(CHECK) if cert_ok(A,Wm,tv,dmax) else RED(CROSS))

if __name__=='__main__':
    main()
