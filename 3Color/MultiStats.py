#!/usr/bin/env python3
"""
three_color_fourier_optimal_modes.py
------------------------------------
• Select a test graph via MODE.
• Computes K = min{k : γ_k > (log n)^2}.
• MILP minimises the cube‑radius r* exactly (no heuristic factors).
• Reports: n, m, K, r*, #clashes.
• Works with PuLP + bundled CBC (pure‑Python).

Dependencies: networkx  ≥ 2.6
              pulp      ≥ 2.7
              numpy
              pycosat   (for optional SAT truth)
"""

# ============ USER  SETTINGS =====================================
MODE          = "planted"       # planted | petersen | mycielski | kneser
SEED          = 1               # RNG for planted graphs
PLANTED_N     = 50
PLANTED_P     = 0.2
KNESER_N, KNESER_K = 12,5
# =================================================================

import math, random, time, networkx as nx, numpy as np, pulp, pycosat
from itertools import combinations

# ζ‑zeros imag parts (first 80)
GAMMA = [
 14.134725141,21.022039639,25.010857580,30.424876126,32.935061588,
 37.586178159,40.918719012,43.327073281,48.005150881,49.773832478,
 52.970321478,56.446247697,59.347044003,60.831778525,65.112544048,
 67.079810529,69.546401711,72.067157674,75.704690699,77.144840069,
 79.337375020,82.910380854,84.735492981,87.425274613,88.809111208,
 92.491899271,94.651344041,95.870634228,98.831194218,100.256005669,
102.017902099,103.725538040,105.446623052,107.168611184,108.249394174
]

# ---------- helper: first k primes --------------------------------
def first_primes(k:int):
    size=max(20,int(k*1.6))
    sieve=bytearray(b'\x01')*(size+1); sieve[:2]=b'\x00\x00'
    for p in range(2,int(size**.5)+1):
        if sieve[p]:
            sieve[p*p:size+1:p]=b'\x00'*len(range(p*p,size+1,p))
    primes=[i for i,f in enumerate(sieve) if f][:k]
    i=size+1
    while len(primes)<k:
        if all(i%p for p in range(2,int(i**.5)+1)): primes.append(i)
        i+=1
    return primes

# ---------- build graph -------------------------------------------
rng=random.Random(SEED)
if MODE=="petersen":
    G=nx.petersen_graph();  label="Petersen"
elif MODE=="mycielski":
    G=nx.mycielski_graph(4); label="Mycielski(4)"
elif MODE=="kneser":
    G=nx.kneser_graph(KNESER_N, KNESER_K); label=f"KG({KNESER_N},{KNESER_K})"
else:
    G=nx.Graph(); G.add_nodes_from(range(PLANTED_N))
    planted={v:rng.randint(0,2) for v in G}
    for u in G:
        for v in range(u+1,PLANTED_N):
            if planted[u]!=planted[v] and rng.random()<PLANTED_P:
                G.add_edge(u,v)
    label=f"Planted n={PLANTED_N} p={PLANTED_P}"

n=len(G); m=G.number_of_edges()
nodes=list(G)
print(f"{label}:  n={n},  m={m}")

# ---------- choose K and vectors ----------------------------------
target=(math.log(n))**2
K=min(k for k,g in enumerate(GAMMA,1) if g>target)
print(f"K = {K}   (γ_K = {GAMMA[K-1]:.3f})")

primes=first_primes(n)
vec={}
for v,p in zip(nodes,primes):
    root=p**-0.5; coords=[]
    for k in range(K):
        phase=GAMMA[k]*math.log(p)
        coords.extend([root*math.cos(phase), root*math.sin(phase)])
    vec[v]=np.array(coords)

# ---------- MILP build --------------------------------------------
prob=pulp.LpProblem("Fourier3Exact", pulp.LpMinimize)
sp={v:pulp.LpVariable(f"sp_{v}",0,1,cat="Binary") for v in nodes}
sm={v:pulp.LpVariable(f"sm_{v}",0,1,cat="Binary") for v in nodes}
radius=pulp.LpVariable("r", lowBound=0)
prob += radius

for v in nodes:
    prob += sp[v]+sm[v] <= 1

for u,v in G.edges():
    vu,vv=vec[u],vec[v]
    for j in range(2*K):
        S = vu[j]*sp[u] - vu[j]*sm[u] + vv[j]*sp[v] - vv[j]*sm[v]
        prob +=  S <= radius
        prob += -S <= radius
    prob += sp[u]+sm[u]+sp[v]+sm[v] >= 1
    prob += sp[u]+sp[v] <= 1
    prob += sm[u]+sm[v] <= 1

print("Solving MILP ...")
t0=time.time()
prob.solve(pulp.PULP_CBC_CMD(msg=False))
elapsed=time.time()-t0

# ---------- output ------------------------------------------------
status=pulp.LpStatus[prob.status]
if status=="Optimal":
    r_star=radius.value()
    colour={v: 1 if sp[v].value()>0.5 else (2 if sm[v].value()>0.5 else 0)
            for v in nodes}
    clashes=[e for e in G.edges() if colour[e[0]]==colour[e[1]]]
    print(f"Optimal radius r* = {r_star:.4f}")
    print(f"Clashes: {len(clashes)}")
    print("Colouring:", "VALID ✅" if not clashes else "INVALID ❌")
else:
    print("MILP status:", status)
    print("Conclusion: χ ≥ 4  ❌ (no feasible radius)")

print(f"Solve time: {elapsed:.2f} s")

# ---------- optional SAT truth ------------------------------------
def sat_truth(H):
    idm={v:i for i,v in enumerate(H)}
    var=lambda v,c:3*idm[v]+c+1
    cnf=[]
    for v in H:
        cnf.append([var(v,0),var(v,1),var(v,2)])
        for a,b in combinations(range(3),2):
            cnf.append([-var(v,a),-var(v,b)])
    for u,v in H.edges():
        for c in range(3): cnf.append([-var(u,c),-var(v,c)])
    return pycosat.solve(cnf)!="UNSAT"

try:
    truth = sat_truth(G)
    print("SAT truth:", "3‑colourable" if truth else "NOT 3‑colourable")
except Exception:
    print("pycosat not available — skipped SAT truth check")
