#!/usr/bin/env python3
import argparse, os, warnings, random, time, math
from multiprocessing import Pool, cpu_count
import numpy as np, networkx as nx, cvxpy as cp, pycosat

OMEGA = np.exp(2j*np.pi/3)

# ---------- SAT oracle -----------------------------------------------
def is_3colourable(G, prop_limit=200_000):
    n=len(G); v=lambda i,c:3*i+c+1
    cls=[]
    for i in G:
        cls.append([v(i,0),v(i,1),v(i,2)])
        for c1 in range(3):
            for c2 in range(c1+1,3):
                cls.append([-v(i,c1),-v(i,c2)])
    for u,w in G.edges():
        for c in range(3):
            cls.append([-v(u,c),-v(w,c)])
    res=pycosat.solve(cls,verbose=0,prop_limit=prop_limit)
    return res!="UNSAT"

# ---------- quick rejects --------------------------------------------
def warm_rank1(n):
    z=np.array([1,OMEGA,OMEGA**2]*(n//3+1))[:n]
    return np.real(np.outer(z,np.conj(z)))

def gersh_bound(G): return 0.5*max(dict(G.degree()).values())

def power_norm(M,k=25,tol=1e-3):
    x=np.random.randn(len(M)); x/=np.linalg.norm(x)
    lam_prev=0
    for _ in range(k):
        x=M.T@(M@x); lam=np.linalg.norm(x); x/=lam
        if abs(lam-lam_prev)<tol*lam: break
        lam_prev=lam
    return math.sqrt(lam)

# ---------- SDP compile ----------------------------------------------
def compile_sdp(n):
    W=cp.Variable((n,n),PSD=True)
    Amsk=cp.Parameter((n,n),boolean=True)
    dmax=cp.Parameter(nonneg=True)
    t=cp.Variable()
    cons=[cp.diag(W)==1,
          cp.multiply(Amsk,W)==-0.5*Amsk,
          cp.norm(cp.multiply(Amsk,W),2)<=t,
          t>=0,t<=dmax]
    return cp.Problem(cp.Minimize(t),cons),W,Amsk,dmax,t

def is_psd(M,eps=1e-8):
    return np.linalg.eigvalsh(M,UPLO='L')[0]>=-eps

def cert_ok(A,W,tv,dmax):
    if not is_psd(W): return False
    if np.max(np.abs(np.real(W)[A>0]+0.5))>1e-7: return False
    spec=np.linalg.svd(A*W,compute_uv=False)[0]
    return spec<=dmax+1e-6 and abs(tv-spec)<=1e-5

# ---------- worker init ----------------------------------------------
def w_init(n, quota):
    warnings.filterwarnings("ignore",category=UserWarning)
    os.environ["OMP_NUM_THREADS"]="1"
    global CACHE,WARM_R1,WARM_PREV,QUOTA,REF_COUNT,HAVE_MOSEK
    CACHE=compile_sdp(n)
    WARM_R1=warm_rank1(n)
    WARM_PREV=None
    QUOTA=quota
    REF_COUNT=0
    HAVE_MOSEK=("MOSEK" in cp.installed_solvers())

# ---------- worker ----------------------------------------------------
def worker(cfg):
    global WARM_PREV, REF_COUNT, HAVE_MOSEK
    n,p=cfg
    m=max(n,int(round(p*n*(n-1)/2)))
    while True:
        G=nx.gnm_random_graph(n,m)
        if nx.is_connected(G) and not nx.is_bipartite(G) and not is_3colourable(G):
            break
    dmax=int(max(dict(G.degree()).values()))
    if gersh_bound(G)>dmax: return "."
    A=nx.to_numpy_array(G,dtype=float)
    if power_norm(A*WARM_R1)>dmax: return "."
    prob,W,Amsk,dmax_par,t=CACHE
    Amsk.value=(A>0); dmax_par.value=dmax
    if WARM_PREV is not None and is_psd(WARM_PREV): W.value=WARM_PREV
    prob.solve(solver="SCS",use_indirect=True,
               eps=7e-5,max_iters=8000,
               warm_start=True,ignore_dpp=True,verbose=False)
    tv=math.inf if t.value is None else float(t.value)
    accept=(prob.status=="optimal" and tv<=dmax+1e-4)

    # ---------- TRY MOSEK / fallback ---------------------------------
    if accept and REF_COUNT<QUOTA:
        REF_COUNT+=1
        refined=False
        if HAVE_MOSEK:
            try:
                prob.solve(solver="MOSEK",verbose=False)
                refined=True
            except (cp.error.SolverError, Exception):
                HAVE_MOSEK=False          # disable for future calls
        if not refined:
            if "CVXOPT" in cp.installed_solvers():
                prob.solve(solver="CVXOPT",feastol=1e-9,abstol=1e-9,
                           reltol=1e-9,verbose=False)
            elif "ECOS_BB" in cp.installed_solvers():
                prob.solve(solver="ECOS_BB",mi_max_iters=1e6,verbose=False)
            else:
                prob.solve(solver="SCS",use_indirect=True,
                           eps=1e-6,max_iters=16000,
                           warm_start=True,ignore_dpp=True,verbose=False)
        tv=math.inf if t.value is None else float(t.value)
        accept=(prob.status=="optimal" and tv<=dmax+1e-6)

    badge="."
    if accept:
        ok=cert_ok(A,W.value,tv,dmax)
        badge="\033[91mX\033[0m" if ok else "R"
    WARM_PREV=W.value.copy() if W.value is not None else None
    return badge

# ---------- main ------------------------------------------------------
def main(trials,n,p,procs,quota,seed):
    random.seed(seed); np.random.seed(seed)
    with Pool(processes=procs,initializer=w_init,initargs=(n,quota)) as pool:
        start=time.time(); fp=0
        for b in pool.imap_unordered(worker,[(n,p)]*trials):
            if b.startswith("\033"): fp+=1
            print(b,end="",flush=True)
        print(f"\n\nSummary\n  graphs tested   : {trials}"
              f"\n  false positives : {fp}"
              f"\n  elapsed (s)     : {time.time()-start:.1f}")

# ---------- CLI -------------------------------------------------------
if __name__=="__main__":
    warnings.filterwarnings("ignore",category=UserWarning)
    pa=argparse.ArgumentParser()
    pa.add_argument("--trials",type=int,default=1)
    pa.add_argument("--n",type=int,default=90)
    pa.add_argument("--p",type=float,default=0.1)
    pa.add_argument("--procs",type=int,default=min(8,cpu_count()))
    pa.add_argument("--quota",type=int,default=0)
    pa.add_argument("--seed",type=int,default=0)
    args=pa.parse_args()
    main(args.trials,args.n,args.p,args.procs,args.quota,args.seed)
