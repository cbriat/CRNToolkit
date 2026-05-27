# Changelog

All notable changes to `cme_toolkit` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.2.0] - 2026-05-27

### Added

- `cme_toolkit.ssa` module with six stochastic simulation algorithms:
  Gillespie's `direct_method`, `first_reaction_method`, the Gibson-Bruck
  `next_reaction_method` with indexed dependency graph, Anderson's
  `modified_next_reaction` for time-varying propensities (internal-time
  Poisson clocks with bisection root-finding), `tau_leap` with optional
  Cao-Gillespie-Petzold adaptive step, and `delay_ssa`
  (Bratsun et al. 2005; Cai 2007) supporting both consuming and
  non-consuming delays.
- `Trajectory` and `TrajectoryEnsemble` result containers with mean,
  variance, std and quantile reductions, plus left-continuous resampling
  to a fixed time grid.
- `cme_toolkit.moments` module with symbolic derivation (via `sympy`) of
  the truncated raw-moment ODE system and five closure rules:
  `mean_field`, `normal`, `lognormal`, `poisson`, and
  `derivative_matching` (Singh-Hespanha 2007). Integrated with
  `scipy.integrate.solve_ivp`.
- `cme_toolkit.phasetype` module with a `PhaseType` class
  (PDF, CDF, raw moments via `(-H)^{-k}`, CTMC-based sampling),
  named constructors (`exponential`, `erlang`, `hyperexponential`,
  `hyper_erlang`, `coxian`), `PhaseType.from_moments` for two-moment
  matching (Bobbio-Horvath-Telek 2005), and `PhaseType.fit_em` for
  hyper-Erlang EM fitting (Thummler-Buchholz-Telek 2006).
- `augment_with_phase_delays(network)`: the Briat-Khammash (2018)
  exact augmentation that converts every PH-distributed delayed
  reaction into a delay-free unimolecular sub-network of phase species,
  preserving the joint distribution of the original species.
- `Reaction` gained `time_varying`, `delay`, `delayed_stoich`, and
  `delay_consuming` fields. `ReactionNetwork` gained
  `add_time_varying_reaction`, `add_delayed_reaction`,
  `is_time_varying`, `has_delays`, and `delayed_reaction_indices`.
  `ReactionNetwork.propensities(x, t)` now accepts an optional time.
- New examples under `examples/`: `ssa_methods.py`,
  `ssa_time_varying_and_delays.py`, `moment_closure.py`,
  `phasetype.py`, each producing diagnostic figures.
- New tests under `tests/test_new_modules.py` (31 assertions covering
  empirical Poisson statistics from each SSA variant, time-varying
  forcing, PH-delayed reactions, linear-network closure exactness,
  PH moments and sampling, EM fitting, and Briat-Khammash
  augmentation).
- LaTeX manual gains three new sections: *Stochastic Simulation
  Algorithms*, *Moment-Closure Approximations*, and *Phase-Type
  Approximation of Delays* (the last including a table for the
  Briat-Khammash augmentation). Bibliography extended with eleven
  new entries (Gibson-Bruck, Anderson, Bratsun, Cai,
  Cao-Gillespie-Petzold, Singh-Hespanha, Engblom, Briat-Khammash,
  Bobbio-Horvath-Telek, Thummler-Buchholz-Telek, Asmussen-Nerman-Olsson).

### Changed

- `cme_toolkit.__version__` bumped to `0.2.0`.
- Manual `\date` bumped to `Version 0.2.0`; abstract and introduction
  updated to reflect the new modules.

### Notes

- Existing FSP, sFSP, and tensor solvers are unchanged. All seven
  pre-existing unit tests pass without modification.
- `sympy` is added as a runtime dependency for the moments module.

## [0.1.0] - 2026-05-27

### Added

- `ReactionNetwork` and `Reaction` for incrementally defining stochastic reaction networks.
  Mass-action reactions added via `add_mass_action` automatically derive rank-one separable
  propensity factors.
- `RectangularStateSpace` and `TrapezoidalStateSpace` truncations with C-order enumeration,
  inverse indexing, and batched index lookup.
- `build_generator` constructs the sparse CME generator with three boundary modes:
  absorbing (FSP), stabilised (sFSP), and reflective.
- `solve_fsp`, the transient Finite State Projection solver of Munsky and Khammash (2006),
  with iterative truncation expansion and certified FSP leak.
- `solve_sfsp`, the stationary FSP solver of Gupta, Mikelson and Khammash (2017), with
  Foster-Lyapunov convergence factor reporting.
- `TensorOperator` and `solve_fsp_tensor`, the tensor-structured Kronecker-sum
  representation of Kazeev, Khammash, Nip and Schwab (2014) for mass-action networks on
  rectangular truncations.
- Postprocessing helpers `marginals` and `expected_value`.
- Unit tests covering all solvers and state-space utilities.
- Four executable examples and matching Jupyter notebooks (birth-death, two-stage gene
  expression, Hill-regulated toggle switch, enzymatic futile cycle).
- LaTeX user manual covering theory, API, and worked examples.
