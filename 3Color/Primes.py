#!/usr/bin/env python3
import numpy as np
import networkx as nx
import cvxpy as cp

def solve_W_sdp(G):
    # build adjacency mask
    nodes = list(G.nodes())
    idx   = {v:i for i,v in enumerate(nodes)}
    A     = nx.to_numpy_array(G, nodelist=nodes)
    n     = len(nodes)
    dmax  = max(dict(G.degree()).values())

    # SDP variables
    W = cp.Variable((n,n), PSD=True)
    t = cp.Variable()
    Amsk = cp.Parameter((n,n), boolean=True)
    dmax_p = cp.Parameter(nonneg=True)

    # constraints
    cons = [
        cp.diag(W) == 1,
        cp.multiply(Amsk, W) == -0.5*Amsk,
        cp.norm(cp.multiply(Amsk, W), 2) <= t,
        t >= 0, t <= dmax_p
    ]

    # assign params
    Amsk.value  = (A > 0)
    dmax_p.value = dmax

    # solve
    prob = cp.Problem(cp.Minimize(t), cons)
    prob.solve(solver=cp.MOSEK, verbose=False)

    if W.value is None:
        raise RuntimeError("SDP failed to return W")
    return np.linalg.eigvalsh(W.value)

if __name__ == "__main__":
    # choose the values of n you want to test
    for n in [1,3,5,7,9,11,13,15,17,19,21,23,25,27,29]:
        G = nx.complete_multipartite_graph(n, n, n)
        eigs = solve_W_sdp(G)
        # count zeros up to tolerance
        tol = 1e-6
        zero_count = np.sum(np.isclose(eigs, 0, atol=tol))
        print(f"K_{n,n,n}: |V|={3*n}, zeros={zero_count}, "
              f"positive_bands={np.unique(np.round(eigs[eigs>tol],6))}")
