<p align="center">
  <img src="assets/logo.svg" width="140" height="140" alt="CRNToolkit logo: an interaction network with activations and an inhibition">
</p>

<h1 align="center">CRNToolkit</h1>

<p align="center">A Python toolkit for the analysis and simulation of chemical reaction networks: stochastic, deterministic and structural.</p>

<p align="center">
  <a href="https://ko-fi.com/cbriat"><img alt="Support me on Ko-fi" src="https://img.shields.io/badge/support%20me-Ko--fi-ff5e5b?style=for-the-badge&logo=ko-fi&logoColor=white"></a>
</p>

<p align="center">
  <a href="https://github.com/cbriat/CRNToolkit/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/cbriat/CRNToolkit"></a>
  <a href="https://github.com/cbriat/CRNToolkit/actions/workflows/tests.yml"><img alt="tests" src="https://github.com/cbriat/CRNToolkit/actions/workflows/tests.yml/badge.svg"></a>
  <a href="https://github.com/cbriat/CRNToolkit/actions/workflows/build-manual.yml"><img alt="manual" src="https://github.com/cbriat/CRNToolkit/actions/workflows/build-manual.yml/badge.svg"></a>
  <a href="https://www.python.org/downloads/"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10+-blue.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-green.svg"></a>
</p>

CRNToolkit (Python package `crn_toolkit`) analyses and simulates
(bio)chemical reaction networks from several complementary points of view:
the stochastic Chemical Master Equation (CME), sample-path simulation, the
deterministic reaction-rate equation, and the purely structural (topology-
and kinetics-independent) theory of the network. These are distinct pillars
rather than a single CME pipeline: the stochastic and CME-based methods are
one part of the package, alongside deterministic dynamical-systems analysis
and structural chemical-reaction-network theory.

A user manual covering theory, API and worked examples is in
[`docs/manual.pdf`](docs/manual.pdf). If you use the toolkit in published
work, please cite it (see [Citing](#citing)).

## What it does

Given a reaction network, `crn_toolkit` provides the following pillars.

### Stochastic / CME analysis

Direct numerical solution of the CME by Finite State Projection
(`crn_toolkit.fsp`, `sfsp`, `tensor`):

* `solve_fsp` integrates `dp/dt = A p` to a given target time with the
  Munsky-Khammash error bound certified by the absorbing-state mass.
* `solve_sfsp` computes the stationary distribution as the right nullspace
  of the stabilised (sFSP) generator, with the Foster-Lyapunov convergence
  criterion of Gupta-Mikelson-Khammash.
* `solve_fsp_tensor` stores the same operator as a Kronecker sum and
  contracts directly, avoiding the full sparse matrix.

### Stochastic simulation (SSA)

Sample-path simulation via the Gillespie family (`crn_toolkit.ssa`):

* `direct_method`, `first_reaction_method`, and the Gibson-Bruck
  `next_reaction_method` for time-homogeneous networks.
* `modified_next_reaction` (Anderson 2007) for time-varying propensities
  via internal-time Poisson clocks.
* `tau_leap` with optional Cao-Gillespie-Petzold adaptive step.
* `delay_ssa` (Bratsun et al. 2005; Cai 2007) for reactions with arbitrary
  delay distributions, including phase-type.

### Moment closure and phase-type delays

* **Moment closure** (`crn_toolkit.moments`): symbolic derivation (via
  `sympy`) of the raw-moment ODE hierarchy up to a chosen order, closed
  with `mean_field`, `normal`, `lognormal`, `poisson`, or
  `derivative_matching`, and integrated with `scipy.integrate.solve_ivp`.
* **Phase-type distributions** (`crn_toolkit.phasetype`): the `PhaseType`
  class with named constructors (`exponential`, `erlang`,
  `hyperexponential`, `hyper_erlang`, `coxian`), `from_moments` for
  two-moment matching, and `fit_em` for EM-based hyper-Erlang fitting from
  samples. `augment_with_phase_delays(network)` performs the Briat-Khammash
  (2018) exact augmentation: each PH-distributed delay is replaced by a
  finite-dimensional unimolecular sub-network of phase species, producing a
  delay-free network whose joint distribution over the original species
  matches the delayed network exactly.

### Deterministic analysis

`crn_toolkit.deterministic` operates on the **reaction-rate equation
(RRE) / mean-field description** of the network and is **independent of the
CME**: it never builds or solves the master equation. It provides
reaction-rate-equation integration (`simulate_deterministic`), multistart
steady-state finding on the stoichiometric compatibility class
(`steady_states`), and equilibrium stability classification via the
Jacobian spectrum (`local_stability`) and a quadratic Lyapunov function
from the Lyapunov equation (`lyapunov_stability`). It recovers, for
instance, Schlogl bistability.

### Structural CRN theory

Topology- and (mostly) kinetics-independent structural properties:

* **CRN structure** (`crn_toolkit.crn_structure`): complexes, linkage
  classes, strong-linkage classes, deficiency, and the Feinberg Deficiency
  Zero / One Theorem verdicts.
* **Structural and algebraic predicates** (`crn_toolkit.crn_properties`):
  `is_weakly_reversible`, `is_reversible`, `is_consistent`,
  `is_complex_balanced` (Horn-Jackson + algebraic), `is_detailed_balanced`
  (Wegscheider conditions on each fundamental cycle, with violation
  reporting), and `is_endotactic` / `is_strongly_endotactic`
  (Gopalkrishnan-Miller-Shiu 2014), plus the unified `deficiency_report`
  audit and a `plot_reaction_graph` visualization.
* **Adaptation, ACR and RPA** (`crn_toolkit.acr`, `rpa`, `adaptation`,
  `araujo_liotta`, `buffering`): ACR detection via the Shinar-Feinberg
  (2010) theorem and a Karp-Millan-Salaria-Shiu structural extension, with
  the Cappelletti-Gupta-Khammash (2020) linear integrator construction;
  maxRPA detection via the Gupta-Khammash (2022) characterization
  (deterministic and stochastic) with integrator extraction; the
  Araujo-Liotta (2023) Gröbner-basis method extracting the RPA polynomial
  and symbolic setpoint in mass-action networks of arbitrary deficiency;
  and the Hirono-Gupta-Khammash (2025) topological buffering framework plus
  Hong-Moon-Hirono-Kim (2025) strong buffering structures, which identify
  RPA properties from the network topology alone (no kinetic assumption) in
  polynomial time. The `analyze_adaptation` entry point reports the
  strongest established property.

### Stability and ergodicity certificates

Certificates for the long-term behaviour of the network:

* **Foster-Lyapunov ergodicity** (`crn_toolkit.foster_lyapunov`): the
  Gupta-Briat-Khammash (2014) linear-Lyapunov tests with LP (`A v < 0` and
  the `N_q` cone), SDP (`M(v) <= 0`), and copositive (SDP + nonnegative)
  certificates, plus interval / robust / sign / structural variants from
  Briat-Khammash (2021). Reports the first-moment bound `c1/c2` and the
  ergodicity decay rate.
* **Robust Lyapunov Functions** (`crn_toolkit.rlf`): the
  Al-Radhawi-Angeli-Sontag (2020) LEARN framework certifying structural
  attractivity via rank-one extremals, the iterative convex
  piecewise-linear RLF construction (Theorem 3), the LP-based construction
  (Method #3, `ConstructL1`), the graphical Max-Min / M-network test
  (Theorem 4), strict and structural verification (`verify_rlf`,
  `verify_rlf_structural`), and the P-matrix necessary condition via
  symbolic principal-minor expansion.
* **BDC structural stability and dual networks** (`crn_toolkit.bdc`): the
  Blanchini-Giordano (Automatica 2014, 2017) structural Jacobian
  factorisation `J(x) = B D(x) C` and structural Hurwitz test, plus the
  dual-network construction of Blanchini-Giordano (IEEE L-CSS 2022). The
  test is kinetics-independent: it applies to mass-action,
  Michaelis-Menten, Hill, and any monotone propensities.
* **Irreducibility** (`crn_toolkit.irreducibility`): the Gupta-Khammash
  (2018) test for whether the non-negative orthant is the unique
  irreducible state space, via absorbing-state detection, birth/death
  cascades, the Hermite-normal-form lattice condition (Theorem 4.6), and
  conservation-law / bounded-species analysis.

### Supporting tools

* **Visualization** (`crn_toolkit.visualization`): a 3D waterfall plot for
  distributions over time `p(x; t)` (paired with `solve_fsp_timeseries`,
  which evaluates the CME at every requested time point exactly), and a 2D
  heatmap of a joint distribution with the two marginals drawn on the top
  and right.
* **SBML I/O** (`crn_toolkit.sbml`): read and write SBML Level 3 documents
  via libsbml. Mass-action kinetic laws are detected and round-tripped
  exactly; other rate laws (Hill, Michaelis-Menten, arbitrary MathML) are
  imported as custom propensities. Optional extra `[sbml]`.

A user manual covering theory, API, and worked examples is in
[`docs/manual.pdf`](docs/manual.pdf). Executable scripts are under
[`examples/`](examples/) and matching Jupyter notebooks under
[`notebooks/`](notebooks/).

## Installation

```bash
git clone https://github.com/cbriat/CRNToolkit.git
cd CRNToolkit
pip install -e .
```

Runtime dependencies are NumPy, SciPy, and SymPy (the last only needed by
the moments module). The structural-analysis tools work out of the box with
SciPy alone, but the semidefinite and copositive ergodicity certificates
and the graphical RLF test gain `cvxpy` and `networkx` from the optional
`analysis` extra (they degrade gracefully when absent). To also build the
notebooks, install the relevant extras:

```bash
pip install -e ".[analysis]"        # cvxpy + networkx for SDP / graph tests
pip install -e ".[sbml]"            # python-libsbml for SBML I/O
pip install -e ".[notebook]"        # jupyter stack
```

Importing the package is cheap: `import crn_toolkit` loads lazily (PEP 562),
so the heavy optional dependencies (`cvxpy`, `libsbml`) and even `sympy` are
pulled in only the first time you use a tool that needs them, not at import
time.

## 60-second tour

A birth-death process `0 -> X -> 0` with birth rate 8 and death rate 1:

```python
from crn_toolkit import ReactionNetwork, solve_sfsp
import numpy as np

net = ReactionNetwork(species=["X"])
net.add_mass_action(products={"X": 1}, rate=8.0, name="birth")
net.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")

result = solve_sfsp(
    net,
    designated_state=[0],
    tolerance=1e-8,
    initial_shape=(20,),
    expansion_step=4,
)
mean = np.arange(len(result.p)) @ result.p
print(f"Stationary mean = {mean:.4f}   (Poisson(8) gives 8.0)")
```

The stationary distribution matches Poisson(8) within machine precision.

### SSA, moments, and phase-type delays

The same network with each of the sample-path and approximation toolchains:

```python
from crn_toolkit import (
    PhaseType, augment_with_phase_delays,
    direct_method, delay_ssa, modified_next_reaction,
    solve_moments,
)
import numpy as np

# 1. Sample paths with Gillespie's direct method (Gillespie 1977).
ens = direct_method(net, initial_state=[0], t_final=15.0,
                    n_trajectories=1000,
                    t_grid=np.linspace(0, 15, 31), seed=2025)
print(f"SSA mean = {ens.mean()[-1, 0]:.3f} (expect 8)")

# 2. Moments via normal closure (exact for linear networks).
res = solve_moments(net, [0], t_final=15.0, max_order=2, closure="normal")
print(f"Moment mean = {res.means()[-1, 0]:.6f}, "
      f"variance = {res.variance()[-1, 0]:.6f}")

# 3. PH-distributed delay: A -> B with Erlang(3, 2) delay.
ph = PhaseType.erlang(shape=3, rate=2.0)
delayed = ReactionNetwork(species=["A", "B"])
delayed.add_delayed_reaction(reactants={"A": 1}, products={"B": 1},
                              rate=1.0, delay=ph, kind="consuming")

# Native delay SSA (Bratsun et al. 2005):
ens = delay_ssa(delayed, [1, 0], t_final=10.0,
                n_trajectories=500, seed=0)

# Or equivalently augment to a delay-free network (Briat-Khammash 2018):
augmented = augment_with_phase_delays(delayed)
# `augmented` is delay-free unimolecular; any FSP / SSA / moments
# solver applies. The joint distribution over A and B matches.

# 4. Time-varying birth rate via Anderson's modified NRM.
tv_net = ReactionNetwork(species=["X"])
tv_net.add_time_varying_reaction(
    stoich={"X": 1},
    propensity=lambda x, t: 5.0 + 3.0 * np.cos(0.5 * t),
)
tv_net.add_mass_action(reactants={"X": 1}, rate=1.0)
ens = modified_next_reaction(tv_net, [0], t_final=30.0,
                              n_trajectories=400, seed=1)
```

### Deterministic and structural analysis (no CME)

The deterministic and structural pillars do not touch the master equation.
The first block solves the reaction-rate equation and certifies stability
of its equilibrium; the second asks a purely structural (topology-only)
question:

```python
from crn_toolkit import (
    ReactionNetwork, steady_states, lyapunov_stability,
    crn_structure, check_acr,
)

# Deterministic analysis (RRE / mean-field -- independent of the CME).
# Reversible dimerisation 2X <-> Y with linear turnover of X.
net = ReactionNetwork(species=["X", "Y"])
net.add_mass_action(reactants={"X": 2}, products={"Y": 1}, rate=0.01)
net.add_mass_action(reactants={"Y": 1}, products={"X": 2}, rate=0.5)
net.add_mass_action(products={"X": 1}, rate=10.0)
net.add_mass_action(reactants={"X": 1}, rate=1.0)

x_eq = steady_states(net, n_random=30, seed=0)[0].x
stab = lyapunov_stability(net, x_eq)
print(f"RRE equilibrium X,Y = {x_eq.round(3)}; stable = {stab.stable}")

# Structural CRN theory (topology only -- no rates, no CME).
# Canonical Shinar-Feinberg ACR network: A + B -> 2B, B -> A.
acr_net = ReactionNetwork(species=["A", "B"])
acr_net.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2}, rate=1.0)
acr_net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)

s = crn_structure(acr_net)
print(f"complexes n = {s.n}, linkage classes ell = {s.ell}, "
      f"deficiency delta = {s.deficiency}")

acr = check_acr(acr_net)
print(f"ACR species = {acr.acr_species} (via {acr.method})")
```

This prints a stable RRE equilibrium at `X, Y = [10. 2.]`, a deficiency-one
structure, and ACR in species `A`.

## Defining a network

```python
net = ReactionNetwork(species=["M", "P"])

# Mass-action reactions: stoichiometry as dictionaries.
net.add_mass_action(products={"M": 1}, rate=50.0)
net.add_mass_action(reactants={"M": 1}, rate=0.5)
net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
net.add_mass_action(reactants={"P": 1}, rate=0.2)

# Custom propensities work too (must accept a state vector).
# Here P represses transcription of M with a Hill-type rate; `x` is the
# state vector ordered as `species`, so `x[1]` is the P count.
net.add_reaction(
    stoich={"M": 1},
    propensity=lambda x: 200.0 / (1.0 + x[1] ** 1.5),
    name="repressed transcription",
)
```

Mass-action reactions automatically expose *separable factors*, which the
tensor operator uses to express the propensity as a rank-one product.
Custom propensities work with the sparse solvers but cannot be used with
the tensor operator.

## State spaces

Two truncation shapes are available for the CME solvers:

* `RectangularStateSpace((n_1, ..., n_d))`: the hyperrectangle
  `{0, ..., n_1 - 1} x ... x {0, ..., n_d - 1}`. Required for the tensor
  operator.
* `TrapezoidalStateSpace(dim, sum_low, sum_high)`: the set
  `{x : sum_low <= sum(x) <= sum_high}`. Useful when a conservation law
  bounds the total molecule count.

## CME solvers

These three solvers integrate or stationary-solve the CME; they are the
stochastic/CME pillar and do not cover the deterministic or structural
tools above.

### `solve_fsp(network, initial_state, t_final, ...)`

Transient FSP integration via `scipy.sparse.linalg.expm_multiply`. Returns
an `FSPResult` containing the final probability vector, the final state
space, and the certified leaked mass.

### `solve_sfsp(network, designated_state, ...)`

Stationary FSP. Iteratively expands the truncation until the Foster-Lyapunov
convergence factor `gamma = c_n^T pi * beta_n` falls below the tolerance.

### `solve_fsp_tensor(network, initial_state, t_final, ...)`

Transient FSP using the tensor-structured operator (`TensorOperator`).
Matvec costs scale as `O(R d N)` instead of `O(N^2)` and the full sparse
matrix is never materialised.

## Error handling

Every exception the toolkit raises derives from a single catchable base,
`CRNToolkitError`, so an entire computation can be guarded with one
`except` clause:

```python
from crn_toolkit import ReactionNetwork, solve_fsp, CRNToolkitError
import numpy as np

net = ReactionNetwork(species=["X"])
net.add_mass_action(products={"X": 1}, rate=50.0)
net.add_mass_action(reactants={"X": 1}, rate=1.0)

try:
    solve_fsp(net, initial_state=np.array([0]), t_final=5.0,
              tolerance=1e-12, initial_shape=(3,), max_shape=(4,),
              max_iterations=1)
except CRNToolkitError as exc:
    print("solver failed:", exc)
```

The subclasses are:

* `NetworkError` -- invalid network, reaction, species, or rate;
* `StateSpaceError` -- invalid truncation or indexing;
* `TruncationError` -- an FSP / sFSP truncation was exhausted before the
  tolerance was met (as in the example above, whose `max_shape` is
  deliberately too small);
* `ConvergenceError` -- an iterative solver failed to converge;
* `DependencyError` -- a required optional dependency is missing
  (`SBMLNotInstalled` and `BackendUnavailable` are subclasses of this).

The hierarchy is backward compatible: each exception is *also* the builtin
type it used to be, so pre-existing `except` clauses keep working.
`NetworkError` and `StateSpaceError` are also `ValueError`s,
`TruncationError` and `ConvergenceError` are also `RuntimeError`s, and
`DependencyError` is also an `ImportError`. The truncation failure above can
therefore be caught as `TruncationError`, as `CRNToolkitError`, or as
`RuntimeError`.

## Design notes

The public analysis entry points were renamed from `test_*` to `check_*`
(`check_ergodicity`, `check_acr`, `check_rpa`, `check_shinar_feinberg_acr`,
`check_sign_ergodicity`, and so on): they are analysis routines, not tests,
and the `test_` prefix caused `pytest` to collect them as test functions in
any project that imported them. The former `test_*` names remain available
as deprecated aliases that emit a `DeprecationWarning` and will be removed
in a future release; new code should use the `check_*` names.

## Repository layout

```
CRNToolkit/
  crn_toolkit/        package source
    network.py        reaction network and propensity factorisation
    statespace.py     rectangular and trapezoidal truncations
    operator.py       sparse generator construction
    fsp.py            transient FSP solver
    sfsp.py           stationary FSP solver
    tensor.py         tensor-structured operator and transient solver
    ssa.py            stochastic simulation algorithms
    moments.py        moment-closure solvers
    phasetype.py      phase-type delays and Briat-Khammash augmentation
    deterministic.py  RRE simulation, steady states, stability (non-CME)
    crn_structure.py  complexes, linkage classes, deficiency (Feinberg)
    crn_properties.py structural / algebraic predicates and report
    acr.py            Absolute Concentration Robustness (Shinar-Feinberg,
                      Cappelletti-Gupta-Khammash integrator)
    rpa.py            maximal Robust Perfect Adaptation (Gupta-Khammash)
    adaptation.py     analyze_adaptation cascade
    araujo_liotta.py  Grobner-basis RPA polynomial extraction (any deficiency)
    buffering.py      Hirono topological buffering + Hong-Moon-Hirono-Kim flux RPA
    foster_lyapunov.py  ergodicity tests (Gupta-Briat-Khammash et al.)
    rlf.py            Robust Lyapunov Functions (Al-Radhawi et al.)
    bdc.py            BDC decomposition, structural stability, dual networks
    irreducibility.py irreducible state-space analysis (Gupta-Khammash)
    visualization.py  3D waterfall + joint heatmap with marginals
    sbml.py           SBML Level 3 import / export (libsbml)
    exceptions.py     catchable CRNToolkitError exception hierarchy
    _convex.py        LP / SDP / copositive backend abstraction
  assets/             logo
  docs/
    manual.tex        LaTeX user manual
    manual.pdf        compiled PDF
    refs.bib          bibliography
  examples/           runnable .py example scripts
  notebooks/          Jupyter notebooks with figures
  tests/
    test_all.py       core FSP/operator unit tests
    test_new_modules.py  SSA / moments / phase-type tests
    test_analysis.py  irreducibility / ergodicity / deterministic / RLF
    test_visualization.py  FSP timeseries + plotting helpers
    test_sbml.py      SBML import / export (skipped without libsbml)
    test_adaptation.py  CRN structure, ACR, maxRPA
    test_crn_properties.py  WR / reversibility / balance / endotactic
    test_araujo_liotta.py  Grobner-basis RPA polynomial extraction
    test_buffering.py  Hirono buffering and Hong-Moon-Hirono-Kim flux RPA
    test_rlf_lp.py    LP-based RLF construction (LEARN Method #3)
    test_ergodicity_hierarchy.py  LP / nq / SDP / copositive certificates
    test_robust_structural.py  Briat-Khammash robustness, BDC, dual networks
    test_exceptions.py  the CRNToolkitError hierarchy
  .github/workflows/  CI configuration
```

## Running the tests

The suite is run with `pytest`. Several test modules need the optional
extras, so install those alongside `test`:

```bash
pip install -e ".[test,plot,analysis,sbml]"
pytest tests/
```

To reproduce the coverage report that CI publishes:

```bash
pytest tests/ --cov=crn_toolkit --cov-report=term-missing
```

Every test module is also runnable on its own as a script (each has a
`main()` that prints one line per check and exits non-zero on failure),
which is convenient when iterating on a single area:

```bash
python3 tests/test_all.py
```

The full suite runs in roughly a minute.

## References

The toolkit implements algorithms from the following primary sources.

1. Munsky, B. and Khammash, M.,
   *The finite state projection algorithm for the solution of the chemical master equation*,
   J. Chem. Phys. **124**, 044104 (2006).
2. Gupta, A., Mikelson, J. and Khammash, M.,
   *A finite state projection algorithm for the stationary solution of the chemical master equation*,
   J. Chem. Phys. **147**, 154101 (2017).
3. Kazeev, V., Khammash, M., Nip, M. and Schwab, C.,
   *Direct solution of the chemical master equation using quantized tensor trains*,
   PLoS Comput. Biol. **10**, e1003359 (2014).

The structural and stability analysis tools implement:

4. Gupta, A., Briat, C. and Khammash, M.,
   *A Scalable Computational Framework for Establishing Long-Term Behavior of Stochastic Reaction Networks*,
   PLoS Comput. Biol. **10**, e1003669 (2014).
5. Gupta, A. and Khammash, M.,
   *Computational Identification of Irreducible State-Spaces for Stochastic Reaction Networks*,
   SIAM J. Appl. Dyn. Syst. **17**, 1213-1266 (2018).
6. Briat, C. and Khammash, M.,
   *Ergodicity, Output-Controllability, and Antithetic Integral Control of Uncertain Stochastic Reaction Networks*,
   IEEE Trans. Automat. Contr. **66**, 2087-2098 (2021).
7. Al-Radhawi, M. A., Angeli, D. and Sontag, E. D.,
   *A computational framework for a Lyapunov-enabled analysis of biochemical reaction networks*,
   PLoS Comput. Biol. **16**, e1007681 (2020).
8. Blanchini, F. and Giordano, G.,
   *Piecewise-linear Lyapunov functions for structural stability of biochemical networks*,
   Automatica **50**, 2482-2493 (2014).
9. Shinar, G. and Feinberg, M.,
   *Structural sources of robustness in biochemical reaction networks*,
   Science **327**, 1389-1391 (2010).
10. Cappelletti, D., Gupta, A. and Khammash, M.,
    *A hidden integral structure endows absolute concentration robust systems with resilience to dynamical concentration disturbances*,
    J. R. Soc. Interface **17**, 20200437 (2020).
11. Gupta, A. and Khammash, M.,
    *Universal structural requirements for maximal robust perfect adaptation in biomolecular networks*,
    PNAS **119**, e2207802119 (2022).
12. Feinberg, M.,
    *Foundations of Chemical Reaction Network Theory*,
    Springer (2019).
13. Horn, F.,
    *Necessary and sufficient conditions for complex balancing in chemical kinetics*,
    Arch. Rational Mech. Anal. **49**, 172-186 (1972).
14. Horn, F. and Jackson, R.,
    *General mass action kinetics*,
    Arch. Rational Mech. Anal. **47**, 81-116 (1972).
15. Gopalkrishnan, M., Miller, E. and Shiu, A.,
    *A geometric approach to the global attractor conjecture*,
    SIAM J. Appl. Dyn. Syst. **13**, 758-797 (2014).
16. Araujo, R. P. and Liotta, L. A.,
    *Universal structures for adaptation in biochemical reaction networks*,
    Nat. Commun. **14**, 2251 (2023).
17. Briat, C., Gupta, A. and Khammash, M.,
    *Antithetic integral feedback ensures robust perfect adaptation in noisy biomolecular networks*,
    Cell Systems **2**, 15-26 (2016).
18. Hirono, Y., Gupta, A. and Khammash, M.,
    *Rethinking Robust Adaptation: Characterization of Structural Mechanisms for Biochemical Network Robustness through Topological Invariants*,
    PRX Life **3**, 013017 (2025).
19. Hong, H., Moon, S., Hirono, Y. and Kim, J. K.,
    *Topological criterion for robust perfect adaptation of reaction fluxes in biological networks*,
    iScience **28**, 112394 (2025).

Full citations are in [`docs/refs.bib`](docs/refs.bib).

## Citing

If you use CRNToolkit in published work, please cite it, together with the
papers of the methods you use (see References):

```bibtex
@misc{Briat:CRNToolkit,
  author       = {Corentin Briat},
  title        = {{CRNToolkit}: analysis and simulation tools for chemical reaction networks},
  year         = {2026},
  version      = {0.11.0},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/cbriat/CRNToolkit}}
}
```

GitHub also offers this reference in other formats through the "Cite this
repository" button, from [`CITATION.cff`](CITATION.cff). Changes between
versions are listed in the [changelog](CHANGELOG.md).

## License and credits

<a href="https://github.com/cbriat"><img src="https://raw.githubusercontent.com/cbriat/cbriat/HEAD/logos/svg/t1e-seal-indigo.svg" width="64" height="64" align="right" alt="CB seal"></a>

MIT, see [`LICENSE`](LICENSE). Copyright (c) 2026 Corentin Briat. The methods follow the works listed under References.

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).
