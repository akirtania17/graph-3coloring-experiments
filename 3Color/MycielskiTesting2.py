#!/usr/bin/env python3
import argparse
import numpy as np
import networkx as nx
import cvxpy as cp
import pycosat
import itertools
import sys
import math

# ANSI colours & helper functions
def GREEN(text): return f'\033[92m{text}\033[0m'
def RED(text):   return f'\033[91m{text}\033[0m'
CHECK = '✓'
CROSS = '✗'

# === SAT-based 3-colorability check via pycosat ===
def is_3colorable_pycosat(G):
    var_map = {}
    counter = 1
    for v in G.nodes():
        for c in (1, 2, 3):
            var_map[(v, c)] = counter
            counter += 1

    clauses = []
    for v in G.nodes():
        clauses.append([var_map[(v, c)] for c in (1, 2, 3)])
    for v in G.nodes():
        for c1, c2 in itertools.combinations((1, 2, 3), 2):
            clauses.append([-var_map[(v, c1)], -var_map[(v, c2)]])
    for u, v in G.edges():
        for c in (1, 2, 3):
            clauses.append([-var_map[(u, c)], -var_map[(v, c)]])

    return pycosat.solve(clauses) != 'UNSAT'

# === SDP-based helpers ===
def is_psd(M):
    if M is None:
        return False
    try:
        return np.linalg.eigvalsh(M, UPLO='L')[0] >= -1e-12
    except:
        return False

def cert_ok(A, W, tv, dmax):
    if W is None or not is_psd(W):
        return False
    if np.max(np.abs(W[A>0] + 0.5)) > 1e-8:
        return False
    spec = np.linalg.svd(A * W, compute_uv=False)[0]
    return spec <= dmax + 1e-8 and abs(tv - spec) <= 1e-8

def compile_sdp(n):
    W = cp.Variable((n, n), PSD=True)
    Amsk = cp.Parameter((n, n), boolean=True)
    dmax = cp.Parameter(nonneg=True)
    t = cp.Variable()
    cons = [
        cp.diag(W) == 1,
        cp.multiply(Amsk, W) == -0.5 * Amsk,
        cp.norm(cp.multiply(Amsk, W), 2) <= t,
        t >= 0,
        t <= dmax
    ]
    return cp.Problem(cp.Minimize(t), cons), W, Amsk, dmax, t

def main():
    if 'MOSEK' not in cp.installed_solvers():
        print(RED('ERROR: MOSEK solver not available'))
        sys.exit(1)

    # --- Adjustable parameters ---
    parser = argparse.ArgumentParser(description='Test random 3-colorable graphs with SDP')
    parser.add_argument('--n', type=int, default=25, help='number of vertices')
    parser.add_argument('--p', type=float, default=0.1, help='cross-color edge probability')
    args = parser.parse_args()
    n, p = args.n, args.p
    # -----------------------------

    # Plant random 3-colorable graph
    colors = {i: np.random.randint(0,3) for i in range(n)}
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in itertools.combinations(range(n), 2):
        if colors[u] != colors[v] and np.random.rand() < p:
            G.add_edge(u, v)
    if not nx.is_connected(G):
        comps = list(nx.connected_components(G))
        for c1, c2 in zip(comps, comps[1:]):
            u = next(iter(c1))
            v = next((w for w in c2 if colors[w]!=colors[u]), next(iter(c2)))
            G.add_edge(u, v)

    print(f'=== Testing random planted 3-colorable (n={n}, p={p}) ===')
    print('Connected:', nx.is_connected(G))
    print('Nodes:', n, 'Edges:', G.number_of_edges())

    # SAT check
    print('pycosat:', GREEN(CHECK) if is_3colorable_pycosat(G) else RED(CROSS))

    # SDP solve
    A = nx.to_numpy_array(G, dtype=float)
    dmax = max(dict(G.degree()).values())
    prob, W, Amsk, dmax_par, t = compile_sdp(n)
    Amsk.value, dmax_par.value = (A>0), dmax
    prob.solve(solver=cp.MOSEK, verbose=False, ignore_dpp=True)

    # Eigenvalues of W
    Wmat = W.value
    if Wmat is not None:
        eigs = np.linalg.eigvalsh(Wmat)
        print('Eigenvalues of W (smallest→largest):')
        for val in eigs:
            print(f'  {val:.6f}')
        # Check for repeated nonzero eigenvalues
        nonz = eigs[eigs > 1e-8]
        vals, counts = np.unique(np.round(nonz,6), return_counts=True)
        repeated = [(float(v), int(c)) for v,c in zip(vals, counts) if c>1]
        if repeated:
            for v,c in repeated:
                print(RED(f'Warning: eigenvalue {v:.6f} has multiplicity {c}'))
        else:
            print('Repeated nonzero eigenvalues:', [])
    else:
        print(RED('No W matrix returned'))

    # Rank & status
    rk = np.linalg.matrix_rank(Wmat) if Wmat is not None else 0
    print('Rank of W:', GREEN(rk) if rk==2 else RED(rk))
    tv = float(t.value) if t.value is not None else math.inf
    ok = (prob.status==cp.OPTIMAL and tv <= dmax+1e-8)
    print('SDP:', GREEN(CHECK) if ok else RED(CROSS), 'status=', prob.status, f', t={tv:.6f}')
    print('Cert:', GREEN(CHECK) if cert_ok(A,Wmat,tv,dmax) else RED(CROSS))

if __name__=='__main__':
    main()
