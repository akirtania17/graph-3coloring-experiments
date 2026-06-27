#!/usr/bin/env python3
import argparse, warnings, time, random, math, sys
import numpy as np, networkx as nx, cvxpy as cp, pycosat

# ---------- SAT filter ------------------------------------------
def is_3colourable(G, timeout):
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
    res = pycosat.solve(cls, verbose=0)
    return None if res=="UNKNOWN" else res!="UNSAT"

# ---------- SDP model -------------------------------------------
def compile_sdp(n):
    Wr   = cp.Variable((n,n), PSD=True)
    Amsk = cp.Parameter((n,n), boolean=True)
    dmax = cp.Parameter(nonneg=True)
    t    = cp.Variable()
    cons=[cp.diag(Wr)==1,
          cp.multiply(Amsk,Wr)==-0.5*Amsk,
          cp.norm(cp.multiply(Amsk,Wr),2)<=t,
          t>=0,t<=dmax]
    return cp.Problem(cp.Minimize(t),cons),Wr,Amsk,dmax,t

def is_psd(M,eps=1e-8):
    if M is None: return False
    try: return np.linalg.eigvalsh(M,UPLO='L')[0] >= -eps
    except: return False

def sdp_scs(G, cache, warm, tol=1e-4):
    prob,Wr,Amsk,dmax,t = cache
    A = nx.to_numpy_array(G, dtype=float)          # <-- fixed
    Amsk.value=(A>0)
    dmax.value=int(max(A.sum(1)))
    if is_psd(warm): Wr.value=warm
    prob.solve(solver="SCS",use_indirect=True,
               eps=1e-4,max_iters=4000,
               acceleration_lookback=0,warm_start=True,
               ignore_dpp=True,verbose=False)
    tval=math.inf if t.value is None else float(t.value)
    accept=(prob.status=="optimal" and tval<=dmax.value+tol)
    return accept,prob.status,tval,dmax.value,A,(Wr.value.copy() if Wr.value is not None else None)

def refine(prob,t,dmax):
    if "CVXOPT" in cp.installed_solvers():
        prob.solve(solver="CVXOPT",feastol=1e-9,abstol=1e-9,reltol=1e-9,verbose=False)
    elif "ECOS_BB" in cp.installed_solvers():
        prob.solve(solver="ECOS_BB",mi_max_iters=1e6,verbose=False)
    else:
        prob.solve(solver="SCS",use_indirect=True,eps=1e-6,max_iters=8000,
                   warm_start=True,ignore_dpp=True,verbose=False)
    tval=math.inf if t.value is None else float(t.value)
    accept=(prob.status=="optimal" and tval<=dmax+1e-6)
    return accept,tval

def verify_certificate(A,W,tval,dmax,rtol=1e-6):
    if not is_psd(W): return False
    resid = np.max(np.abs(np.real(W)[A>0]+0.5))
    if resid > 1e-7: return False
    spec  = np.linalg.svd(A*W,compute_uv=False)[0]
    return spec <= dmax + 1e-6 and abs(tval-spec)/dmax < rtol

# ---------- random ≥4-colourable generator ----------------------
def random_ge4(n,p,timeout):
    while True:
        G=nx.erdos_renyi_graph(n,p)
        if not nx.is_connected(G): continue
        sat=is_3colourable(G,timeout)
        if sat is False: return G

# ---------- main ------------------------------------------------
def main(trials,n,p,timeout,seed):
    random.seed(seed); np.random.seed(seed)
    cache=compile_sdp(n)
    warm=None
    fp=0; start=time.time()

    for k in range(1,trials+1):
        G=random_ge4(n,p,timeout)
        acc,st,tv,dmx,A,warm=sdp_scs(G,cache,warm)

        if not acc:                        # correct reject
            print(".",end="",flush=True); continue

        # refine with high-accuracy
        prob,_,_,dmax_par,t_var = cache
        accR,tvR=refine(prob,t_var,dmx)

        if not accR:                       # numerical FP resolved
            print("R",end="",flush=True); warm=None; continue

        # certificate check
        ok=verify_certificate(A,cache[1].value,tvR,dmx)
        if ok:                             # real structural FP
            fp+=1
            print("\033[91mX\033[0m",end="",flush=True)
        else:                              # fell outside tolerance
            print("R",end="",flush=True)
            warm=None

    print(f"\n\nSummary\n  graphs tested   : {trials}"
          f"\n  false positives : {fp}"
          f"\n  elapsed (s)     : {time.time()-start:.1f}")

# ---------- CLI -------------------------------------------------
if __name__=="__main__":
    warnings.filterwarnings("ignore",category=UserWarning)
    pa=argparse.ArgumentParser()
    pa.add_argument("--trials",type=int,default=50)
    pa.add_argument("--n",type=int,default= 70)
    pa.add_argument("--p",type=float,default=0.05)
    pa.add_argument("--sat_timeout",type=float,default=10)
    pa.add_argument("--seed",type=int,default=0)
    args=pa.parse_args()
    main(args.trials,args.n,args.p,args.sat_timeout,args.seed)
