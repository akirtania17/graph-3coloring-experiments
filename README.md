# 3Coloringgg

Exploratory experiments in graph 3-colorability and structural heuristics.

## Overview

This repository is a research workbench for poking at the 3-coloring decision problem
(is a given graph colorable with three colors so that no edge joins two vertices of the
same color) and its relationship to the broader question of P vs NP. The work is
exploratory and empirical. It collects many independent attempts at predicting,
relaxing, or shortcutting 3-colorability on small random graphs, and it records where
those attempts succeed and where they break down.

To be explicit up front: nothing here solves P vs NP and nothing here 3-colors graphs in
polynomial time. The scripts are experiments. The CSV and image outputs are the record
of what was observed when those experiments were run on small graphs. Read the "Status
and honest limitations" section before drawing any conclusion from this code.

The motivating question driving the experiments is narrow and concrete: are there
cheap-to-compute structural signals (spectral, geometric, number-theoretic, learned)
that track whether a small graph is 3-colorable, and do any of them stay reliable as the
graph gets denser and the problem gets hard?

## How it works / what was tried

The bulk of the code lives in `3Color/`, with roughly 75 standalone Python scripts. They
fall into a handful of families, each attacking colorability from a different angle.

- **Spectral / Laplacian methods.** Scripts such as `1Laplacian.py`,
  `NormLaplacian.py`, `MagneticLaplacian.py`, `LaplacianInterpolation.py`,
  `SpectralClustering.py`, `SpectralDiffusion.py`, `SpectralEntropy.py`,
  `EigenPerturbation.py`, and `AdjacencyEigenvalueCalculator.py` compute eigenvalues and
  eigenvectors of the adjacency and (various) Laplacian matrices, then look for spectral
  features that correlate with colorability. The magnetic Laplacian encodes the three
  colors as cube roots of unity (a complex phase per vertex) and studies the perturbation
  of the spectrum.

- **SDP relaxations.** `SDP3Color.py`, `SDP4Color.py`,
  `SDP4ColorParallelProcessing.py`, `Lovasz.py`, `GeminiSDPPlanted.py`, and
  `GeminiSDPRandom.py` set up semidefinite-programming relaxations (Lovasz-theta style
  vector colorings) using `cvxpy`. Several build a warm-start matrix from a planted
  coloring and check spectral bounds (power iteration or a Gershgorin bound) as a
  certificate test.

- **Heuristic / DSatur colorers.** `DSaturComparisons.py`, `HeatDSatur.py`,
  `FlipDSaturAlgorithm.py`, `KernelizedMultistartDSatur.py`,
  `SelfLearningKernelizedMultistartDSatur.py`, and the `ThreeColoringAlgorithm*.py`
  family implement greedy and DSatur (degree-of-saturation) colorings plus repair, flip,
  multistart, and layer-aware variants. These are fast but incomplete: they find a
  coloring when they can, and the diagnostics measure how often they fail.

- **Exhaustive search + SAT verification.** `ExhaustiveSearchV1.py`,
  `ExhaustiveSearchV2.py`, `ExhaustiveSearchV2.1.py`, `ExhaustiveBailOut.py`, and
  `ThreeColoringFixedDepthBranchingAlgorithm.py` provide brute-force / branching
  baselines. Many scripts also encode 3-coloring as a Boolean satisfiability instance and
  call `pycosat` to get a guaranteed correct yes/no answer. That SAT check is the ground
  truth the heuristics are scored against.

- **Belief propagation.** `BeliefPropagation.py` runs a message-passing / BP style
  solver over the coloring constraints and visualizes its behavior.

- **Number-theory colorings.** `EulerPrimeColoring.py` (prime-label / Euler-product
  test), `Primes.py`, `PythagoreanBalance.py`, and `ChromaticZeta.py` explore whether
  arithmetic structure (prime labels, Pythagorean relations, zeta-like products) can be
  bent into a colorability signal.

- **GNN heuristic.** `GNN3Coloring.py` trains a graph neural network (using `torch` and
  `torch_geometric`, with `GraphConv` / `GINConv` / `TransformerConv` layers) to classify
  graphs as colorable or not, and uses `GNNExplainer` to probe what the network keyed on.

- **Other structural probes.** `PersistentHomology.py`, `QuantumWalk.py`,
  `PhaseState.py`, `PhaseSpreadHash.py`, `OddCycle.py`, `MycielskiTesting*.py`,
  `GraphRewiring.py`, `GeometricRescaling.py`, and the alternating-projection /
  Douglas-Rachford scripts (`AternatingProjections.py`, `DouglasRachford.py`) each test a
  different invariant or iterative scheme.

### How the diagnostics measure failure

The `Diagnostics*.py` and `SimulationFailure*.py` scripts are the measurement harness.
They generate random graphs across a grid of parameters (number of vertices `n` and edge
probability `p`), plant a known 3-coloring where needed, confirm colorability with the
`pycosat` SAT check, then run a heuristic from every possible seed and log whether it
succeeded, how many color flips it needed, and the maximum queue size. The structural
diagnostics additionally log per-graph features (a parameter named `kappa`, an
`epsilon_lambda` margin, component structure of a derived hypergraph `H`, slack counts,
and the exact number of colorings) so that failure can be regressed against structure.
Those sweeps are what produce the result CSVs described below.

## What was observed

These statements come from the committed result CSVs, not from theory.

- **A colorability phase transition is visible in `3Color/results.csv`** (small graphs,
  `n` from 5 to 8, `p` swept from 0.0 to 1.0, 20 trials per `p`). The fraction of random
  graphs that are 3-colorable stays at 1.0 for all `p` up to about 0.30, then decays
  through an intermediate regime, and collapses toward 0 at high density:
  - `p` <= 0.30: fraction colorable = 1.00
  - `p` = 0.50: fraction colorable = 0.65
  - `p` = 0.56: fraction colorable = 0.50 (roughly the crossover)
  - `p` = 0.70: fraction colorable = 0.20
  - `p` >= 0.92: fraction colorable at or near 0.00
  This is the classic easy / hard / easy shape: almost-always-colorable at low density,
  almost-never-colorable at high density, and a mixed, genuinely uncertain band in
  between.

- **No method tested resolves the hard middle regime cheaply.** The heuristic colorers
  (DSatur and its variants) and the structural predictors are reliable in the
  almost-always-colorable low-density region but degrade exactly where the SAT-verified
  answer becomes uncertain. The `fails/`, `inconclusive_cases/`, `high_kappa_cases/`,
  `fragmented_cases/`, and `np10_p034_fails/` directories are accumulated counterexamples
  and edge cases where the heuristics gave the wrong or uncertain answer and only the
  exhaustive / SAT baseline was trustworthy.

- **No universal structural predictor was found.** The per-graph features logged in
  `3Color/diagnostics_results.csv` (small graphs, `n` from 6 to 9, `p` in
  {0.15, 0.20, 0.25, 0.30}) do not cleanly separate the cases. The `kappa` feature, for
  example, drifts upward with `n` (mean ~1.38 at `n`=6,`p`=0.15 up to ~1.82 at
  `n`=9,`p`=0.30, range 1.0 to 2.5 overall) but does not by itself predict heuristic
  success. The supporting sweeps (`kappa_results.csv`, `kappa_coverage_lambda35.csv`,
  `lambda_sweep.csv`) explore how the `epsilon_lambda` margin and a `lambda` parameter
  affect coverage; the empirical takeaway across them is that the signals are
  graph-family-sensitive rather than universal.

In short: the phase transition is real and reproducible on small graphs, but none of the
cheap heuristics or structural signals tested here stays correct across the hard regime.

## Tech stack

- `networkx` (graph construction and manipulation)
- `numpy`, `scipy` (linear algebra, eigen-decompositions)
- `cvxpy` (SDP / Lovasz-theta relaxations)
- `pycosat` (SAT solver, ground-truth 3-colorability check)
- `matplotlib`, `seaborn` (plots, heatmaps)
- `pandas` (CSV aggregation)
- `torch`, `torch_geometric`, `scikit-learn` (the GNN heuristic only)
- assorted extras used by individual scripts: `tqdm`, `sympy`, `mpmath`, `gudhi`
  (persistent homology), `moviepy` / `imageio` / `Pillow` (animation export)

## Setup

```
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

`torch` and `torch_geometric` are only needed for `GNN3Coloring.py`. If you do not plan
to run the GNN experiment you can skip them; install the rest from `requirements.txt`.

## Running a representative diagnostic

`3Color/DiagnosticsStandard.py` is self-contained and has a `__main__` block. It plants a
3-colorable graph, verifies it with the `pycosat` SAT check, then runs the standard
heuristic from every seed and prints per-seed diagnostics.

```
cd 3Color
python DiagnosticsStandard.py
```

Other directly runnable variants: `DiagnosticsWithPlanting.py` and
`DiagnosticsLayerAware.py` (same shape, different heuristic / generation), and the
`SimulationFailure*.py` scripts for the failure sweeps.

## Project structure

```
3Coloringgg/
  3Color/                  main workbench (~75 scripts) + result CSVs, PNGs, HTML
    Diagnostics*.py        measurement harness (runnable; generates per-seed logs)
    SimulationFailure*.py  failure-rate sweeps across graph parameters
    SDP*.py, Lovasz.py     semidefinite-programming relaxations (cvxpy)
    *Laplacian*.py,        spectral / eigenvalue methods
      Spectral*.py, Eigen*
    DSatur*.py,            greedy / DSatur heuristic colorers and variants
      ThreeColoringAlgo*
    ExhaustiveSearch*.py   brute-force / branching baselines (+ pycosat SAT check)
    BeliefPropagation.py   message-passing solver
    GNN3Coloring.py        graph-neural-network heuristic (torch_geometric)
    EulerPrimeColoring.py, number-theory colorings
      Primes.py, ChromaticZeta.py
    results.csv,           committed experimental results
      diagnostics_results.csv, kappa_*.csv, lambda_sweep.csv
    fails/, inconclusive_cases/, high_kappa_cases/, fragmented_cases/,
      gadget_witnesses/, np10_p034_fails/   saved edge-case graphs (edgelists)
    Images/, plots/        generated visualizations
  P_vs_NP/                 state-space visualization of 3-coloring decision hardness
    StateSpaceVisualization*.py, RadialV2.py
  UnitCircle3Coloring/     a perturbation / kernelization variant
    PerturbationMethod.py
```

## Status and honest limitations

- This is exploratory research, not a finished result. Most experiments are undocumented
  beyond their source, were run ad hoc, and were kept for the record rather than packaged.
- There is no breakthrough here. No method in this repository 3-colors graphs in
  polynomial time, and nothing here resolves P vs NP. The repository does not even attempt
  a proof; it gathers empirical observations.
- All findings are empirical observations on small random graphs (single- and
  low-double-digit vertex counts). The phase transition and the failure patterns are what
  was measured on those instances. They are not claims about asymptotic behavior or about
  graphs in general.
- The ground truth for colorability is the `pycosat` SAT check. The heuristics and
  structural predictors are interesting only to the extent they agree with it, and the
  saved edge-case directories exist precisely because they sometimes do not.
- Code quality is research-grade: scripts are standalone, parameters are often hard-coded,
  and there is overlap and dead ends between the various attempts.
