# cme_toolkit

[![tests](https://github.com/your-org/cme_toolkit/actions/workflows/tests.yml/badge.svg)](https://github.com/your-org/cme_toolkit/actions/workflows/tests.yml)
[![manual](https://github.com/your-org/cme_toolkit/actions/workflows/build-manual.yml/badge.svg)](https://github.com/your-org/cme_toolkit/actions/workflows/build-manual.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A Python toolkit for the analysis and simulation of the Chemical Master
Equation (CME) of a stochastic reaction network. Covers direct numerical
solution via finite state projection, sample-path simulation via the
Gillespie family of algorithms (including delays and time-varying
propensities), moment-closure approximations, and phase-type approximation
of delays with the exact Briat-Khammash reaction-network augmentation.

## What it does

Given a reaction network, `cme_toolkit` provides four complementary
toolchains for analyzing its stochastic dynamics:

* **Finite State Projection** for direct numerical solution of the CME.
  * `solve_fsp` integrates `dp/dt = A p` to a given target time with the
    Munsky-Khammash error bound certified by the absorbing-state mass.
  * `solve_sfsp` computes the stationary distribution as the right
    nullspace of the stabilised (sFSP) generator, with the
    Foster-Lyapunov convergence criterion of Gupta-Mikelson-Khammash.
  * `solve_fsp_tensor` stores the same operator as a Kronecker sum and
    contracts directly, avoiding the full sparse matrix.
* **Stochastic Simulation Algorithms** (`cme_toolkit.ssa`):
  * `direct_method`, `first_reaction_method`, and the Gibson-Bruck
    `next_reaction_method` for time-homogeneous networks.
  * `modified_next_reaction` (Anderson 2007) for time-varying
    propensities via internal-time Poisson clocks.
  * `tau_leap` with optional Cao-Gillespie-Petzold adaptive step.
  * `delay_ssa` (Bratsun et al. 2005; Cai 2007) for reactions with
    arbitrary delay distributions, including phase-type.
* **Moment closure** (`cme_toolkit.moments`):
  * Symbolic derivation (via `sympy`) of the raw-moment ODE hierarchy up
    to a chosen order, closed with `mean_field`, `normal`, `lognormal`,
    `poisson`, or `derivative_matching`. Integrated with
    `scipy.integrate.solve_ivp`.
* **Phase-type distributions** (`cme_toolkit.phasetype`):
  * `PhaseType` class with named constructors (`exponential`, `erlang`,
    `hyperexponential`, `hyper_erlang`, `coxian`), `from_moments` for
    two-moment matching, and `fit_em` for EM-based hyper-Erlang
    fitting from samples.
  * `augment_with_phase_delays(network)` performs the
    Briat-Khammash 2018 exact augmentation: each PH-distributed delay
    is replaced by a finite-dimensional unimolecular sub-network of
    phase species, producing a delay-free network whose joint
    distribution over original species matches the delayed network
    exactly.

A user manual covering theory, API, and worked examples is in
[`docs/manual.pdf`](docs/manual.pdf). Executable scripts are under
[`examples/`](examples/) and matching Jupyter notebooks under
[`notebooks/`](notebooks/).

## Installation

```bash
git clone https://github.com/your-org/cme_toolkit.git
cd cme_toolkit
pip install -e .
```

Runtime dependencies are NumPy, SciPy, and SymPy (the last only needed
by the moments module). To also build the notebooks, install the
optional extras:

```bash
pip install -e ".[notebook]"
```

## 60-second tour

A birth-death process `0 -> X -> 0` with birth rate 8 and death rate 1:

```python
from cme_toolkit import ReactionNetwork, solve_sfsp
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

The same network with each of the new toolchains:

```python
from cme_toolkit import (
    PhaseType, augment_with_phase_delays,
    direct_method, delay_ssa, modified_next_reaction,
    solve_moments,
)
import numpy as np

# 1. Sample paths with the next-reaction method (Gibson-Bruck 2000).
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

## Defining a network

```python
net = ReactionNetwork(species=["M", "P"])

# Mass-action reactions: stoichiometry as dictionaries.
net.add_mass_action(products={"M": 1}, rate=50.0)
net.add_mass_action(reactants={"M": 1}, rate=0.5)
net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
net.add_mass_action(reactants={"P": 1}, rate=0.2)

# Custom propensities work too (must accept a state vector).
net.add_reaction(
    stoich={"U": 1},
    propensity=lambda x: 200.0 / (1.0 + x[1] ** 1.5),
    name="produce U",
)
```

Mass-action reactions automatically expose *separable factors*, which the
tensor operator uses to express the propensity as a rank-one product.
Custom propensities work with the sparse solvers but cannot be used with
the tensor operator.

## State spaces

Two truncation shapes are available:

* `RectangularStateSpace((n_1, ..., n_d))`: the hyperrectangle
  `{0, ..., n_1 - 1} x ... x {0, ..., n_d - 1}`. Required for the
  tensor operator.
* `TrapezoidalStateSpace(dim, sum_low, sum_high)`: the set
  `{x : sum_low <= sum(x) <= sum_high}`. Useful when a conservation law
  bounds the total molecule count.

## Solvers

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

## Repository layout

```
cme_toolkit/
  cme_toolkit/        package source
    network.py        reaction network and propensity factorisation
    statespace.py     rectangular and trapezoidal truncations
    operator.py       sparse generator construction
    fsp.py            transient FSP solver
    sfsp.py           stationary FSP solver
    tensor.py         tensor-structured operator and transient solver
  docs/
    manual.tex        LaTeX user manual
    manual.pdf        compiled PDF
    refs.bib          bibliography
  examples/           runnable .py example scripts
  notebooks/          Jupyter notebooks with figures
  tests/
    test_all.py       unit tests
  .github/workflows/  CI configuration
```

## Running the tests

```bash
python3 tests/test_all.py
```

The full suite runs in roughly ten seconds.

## References

The toolkit implements algorithms from three primary sources:

1. Munsky, B. and Khammash, M.,
   *The finite state projection algorithm for the solution of the chemical master equation*,
   J. Chem. Phys. **124**, 044104 (2006).
2. Gupta, A., Mikelson, J. and Khammash, M.,
   *A finite state projection algorithm for the stationary solution of the chemical master equation*,
   J. Chem. Phys. **147**, 154101 (2017).
3. Kazeev, V., Khammash, M., Nip, M. and Schwab, C.,
   *Direct solution of the chemical master equation using quantized tensor trains*,
   PLoS Comput. Biol. **10**, e1003359 (2014).

Full citations are in [`docs/refs.bib`](docs/refs.bib).

## License

MIT, see [`LICENSE`](LICENSE).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md).
