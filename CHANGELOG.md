# Changelog

All notable changes to `crn_toolkit` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- Continuous integration tests macOS on Python 3.10 and 3.13 only (Linux
  still covers 3.10 to 3.13), as GitHub's macOS runners are often unavailable.

## [0.11.0] - 2026-12-28

A maintenance release: no change to the analysis code.

### Removed

- Support for Python 3.9, which reached its end of life in October 2025.
  CRNToolkit now requires Python 3.10 or newer; users on Python 3.9 keep
  getting 0.10.0 from pip.

### Changed

- README: logo, Ko-fi support link, release badge and a Citing section with a
  BibTeX entry; the obsolete note about the former package name is removed.
- Package metadata: a description and keywords that cover the whole toolkit
  (not only the Chemical Master Equation), and Changelog and Funding links.
- License metadata in the current format (`license = "MIT"` with
  `license-files`), which needs setuptools 77 or newer to build. The former
  format stops being supported by setuptools in February 2027.
- Continuous integration: the workflows use the current major versions of the
  GitHub actions (checkout, setup-python, upload-artifact, codecov, LaTeX).
- The manual's title page shows the version and date of this release.
- A Sponsor button on the repository (`.github/FUNDING.yml`).

## [0.10.0] - 2026-08-04

The first public release. It combines the analysis features developed
through the 0.1--0.9 series (documented in the sections below) with a
release-readiness pass that corrected soundness issues in the analysis
modules and hardened the packaging and documentation. Individual module
changes are described at the level of categories here; see the commit
history for specifics.

### Fixed

- **Unsound "not ergodic" verdicts.** The ergodicity certificates now
  distinguish *"this certificate is inconclusive"* (`ergodic is None`)
  from *"the network is provably not ergodic"* (`ergodic is False`).
  Previously a certificate that simply failed to find a Lyapunov vector
  reported `False`, which asserts a strictly stronger (and unjustified)
  result. Callers that tested `if not result.ergodic` should now test
  `if result.ergodic is False`.
- **Unsound structural-stability certificates.** `is_structurally_stable_bdc`
  no longer reports `True` for networks whose Jacobian is singular on the
  full state space because of conserved moieties (e.g. `A + B <-> AB`,
  the enzymatic loop). Such networks now report "undetermined"; structural
  asymptotic stability is only claimed where it can actually be certified.
- **Withdrawn ACR criterion.** `check_kms_structural_acr` (formerly
  `test_kms_structural_acr`) was based on an unsound criterion
  (non-terminal complex pair plus a conserved species -- a conserved
  species is not ACR) and was additionally misattributed. It now always
  returns `is_acr=None` and emits a `DeprecationWarning`; use
  `check_shinar_feinberg_acr` instead.
- Additional correctness fixes across the Foster-Lyapunov, RLF, BDC,
  buffering, CRN and FSP modules, each covered by new regression tests
  under `tests/`.
- Compatibility with matplotlib >= 3.9, which removed `cm.get_cmap`.
- The "Defining a network" example in the README referenced an undeclared
  species and raised `KeyError`; all three README examples now run.

### Changed

- **Public analysis entry points renamed `test_*` -> `check_*`.** The nine
  routines `test_ergodicity`, `test_interval_ergodicity`,
  `test_robust_ergodicity`, `test_sign_ergodicity`,
  `test_structural_ergodicity`, `test_rpa`, `test_shinar_feinberg_acr`,
  `test_kms_structural_acr` and `test_acr` are now
  `check_ergodicity`, `check_interval_ergodicity`, `check_robust_ergodicity`,
  `check_sign_ergodicity`, `check_structural_ergodicity`, `check_rpa`,
  `check_shinar_feinberg_acr`, `check_kms_structural_acr` and `check_acr`.
  They are analysis routines, not tests; the old `test_` prefix caused
  pytest to collect them as test functions in any project importing them.
  The former names remain available as deprecated aliases that emit a
  `DeprecationWarning` and will be removed in a future release.
- **Lazy top-level import.** `import crn_toolkit` is now near-instant: the
  package exposes its public API lazily (PEP 562) instead of eagerly
  importing every submodule, so heavy optional dependencies (`cvxpy`,
  `libsbml`) and `sympy` are pulled in only on first use of the tool that
  needs them.
- `SBMLNotInstalled` and `BackendUnavailable` now subclass the new
  `DependencyError` (and so remain `ImportError`s).
- Test suite is now run with `pytest tests/` rather than a single script.
  Three test modules (`test_rlf_lp.py`, `test_ergodicity_hierarchy.py`,
  `test_robust_structural.py`) defined a `check()` helper that recorded
  and printed results but never raised, so under pytest their assertions
  always passed regardless of outcome. `check()` now raises
  `AssertionError`, matching the other test modules.
- CI runs the full suite across Python 3.9-3.13 on Linux and macOS and
  reports coverage, instead of running a single test file on 3.10-3.12.
  This raises measured coverage from 24% to 85%.
- `matplotlib` floor raised to `>=3.5` in the `plot` and `notebook` extras.
- Corrected bibliography entries in `docs/refs.bib`: `blanchini2022dual`
  (wrong author list and venue -- it is Blanchini & Giordano, *IEEE L-CSS*
  **6**:488-493, not a five-author *IEEE TAC* paper), `briat2021ergodicity`
  (non-resolving DOI), `oseledets2011tt` (typed `@book` with the journal
  as publisher), and `gupta2015scalable` (superseded arXiv title; now the
  *SIAM J. Appl. Dyn. Syst.* **17**:1213-1266, 2018 version).
- **Documentation reframed** beyond the Chemical Master Equation: the
  README and manual now present the toolkit by its full scope (stochastic
  and deterministic analysis, structural CRN theory, and stability
  certificates), with the deterministic reaction-rate-equation tools
  called out as independent of the CME. The manual was expanded into a
  standalone, arXiv-style reference document with Corentin Briat as
  author. Repository URLs corrected to `github.com/cbriat/CRNToolkit`.

### Added: packaging and infrastructure

- **Catchable exception hierarchy** (`crn_toolkit.exceptions`). A single
  base class `CRNToolkitError` with the subclasses `NetworkError`
  (invalid network / reaction / species / rate), `StateSpaceError`
  (invalid truncation or indexing), `TruncationError` (an FSP / sFSP
  truncation was exhausted before the tolerance was met),
  `ConvergenceError` (an iterative solver failed to converge), and
  `DependencyError` (a missing optional dependency). The whole hierarchy
  is re-exported from the top-level package. It is backward compatible:
  each subclass *also* derives from the builtin exception the code used to
  raise, so existing `except` clauses keep working while new code can
  guard an entire computation with a single `except CRNToolkitError`.
  `NetworkError` and `StateSpaceError` are also `ValueError`s,
  `TruncationError` and `ConvergenceError` are also `RuntimeError`s, and
  `DependencyError` is also an `ImportError`.
- `CITATION.cff`.
- `tests/conftest.py`, which stops pytest from collecting any deprecated
  `test_*` API alias imported into a test module as if it were a test.

### Added: structural stability and dual networks (BDC)

- **BDC decomposition** module (`crn_toolkit.bdc`) implementing the
  Blanchini-Giordano structural Jacobian factorisation
  $J(x) = B D(x) C$ where $B = \Gamma$ is the stoichiometry matrix,
  $C = \nu_{in}^T$ is the reactant matrix transposed, and
  $D(x) = \mathrm{diag}(d_l(x))$ collects the positive reaction-rate
  partial-derivatives. The factorisation isolates the structural part
  ($B$, $C$) from the kinetic part ($D$), so the structural stability
  test applies to **any monotone kinetics** (mass-action,
  Michaelis-Menten, Hill, sigmoidal) without modification.
  - `bdc_decomposition(network)` returns $B$, $C$, the reactant pairs
    list, and a `jacobian(d)` evaluator for any positive $d$.
  - `structural_non_singularity(network)` implements the
    Blanchini-Giordano (*Automatica* 2017) P-matrix sign-pattern
    test: every principal minor of $-BDC$, expanded as a polynomial
    in $d > 0$, must have only non-negative coefficients. Uses
    symbolic algebra (sympy).
  - `is_structurally_stable_bdc(network, sample_n_vertices=...)`
    runs the symbolic non-singularity test and optionally a
    numerical sampling check that draws random positive $D$
    vertices and verifies Hurwitz stability of $BDC$ on the
    stoichiometric subspace.
- **Dual reaction networks** (Blanchini & Giordano, *IEEE L-CSS*
  **6**:488--493, 2022).
  - `dual_network(network)` builds the dual network whose Jacobian
    is $J^* = C^T D B^T$ (the dual swaps the roles of $B$ and $C$).
  - `dual_is_structurally_stable(network)` runs the structural test
    on the dual matrices and confirms preservation of stability
    under duality.
- `tests/test_robust_structural.py`: 37 checks covering
  (i) sign-, interval-, robust-, and structural-ergodicity per
  Briat-Khammash 2021 with concrete failure cases (e.g., interval
  ergodicity fails when no species degradation), (ii) BDC
  factorisation matrix shapes and identities, (iii) structural
  non-singularity passing on enzymatic loop and binding networks,
  (iv) refusing autocatalytic networks, (v) dual network
  construction and Jacobian identities, (vi) the primal and dual
  structural-stability verdicts.
- Notebook 27 (BDC, dual networks, and structural stability)
  walking through the BDC factorisation on binding and enzymatic
  loops, the symbolic P-matrix test on Schlogl-like autocatalytic
  networks (correctly refused), a 1000-sample Monte Carlo of the
  Jacobian eigenvalues confirming structural stability, and the
  primal/dual stability invariance.
- Notebook 28 (`28_briat_khammash_uncertainty.ipynb`): robust and
  structural ergodicity under rate uncertainty -- sign-pattern
  matrices, interval matrices, parameter-dependent matrices, and
  guidance on choosing the appropriate test.

### Notes

- The BDC framework is **kinetics-independent**. Michaelis-Menten
  networks fall out of the same `bdc_decomposition` and
  `is_structurally_stable_bdc` because the rate derivative
  $\partial R / \partial S = V_{\max} K_M / (K_M + S)^2$ is strictly
  positive, exactly the condition needed for the BDC analysis. The
  *Automatica* 2022 result on MM networks specialises this to MM
  kinetics; the present implementation handles MM as one instance
  of the broader monotone-kinetics class.

## [0.9.0] - 2026-06-14

### Added

- **LP-based RLF construction** (Method #3 in Al-Radhawi-Angeli-Sontag
  2020, *PLoS Comput. Biol.* 16(1):e1007681; LEARN
  `ConstructL1.m`). The `construct_pwl_rlf_lp` function builds a
  piecewise-linear-in-rates Robust Lyapunov Function $V(x) =
  \|C R(x)\|_\infty$ by solving a Sum-of-Currents linear program
  with a structural sign-pattern mask, a shared non-negative
  multiplier, and kernel constraints from $\ker \Gamma$. Mirrors the
  reference MATLAB implementation line-for-line and recovers the
  same RLFs as LEARN on the paper's worked biological examples.
- **Structural RLF verification** (`verify_rlf_structural`, port of
  LEARN's `checkRLF.m`). Implements the sign-pattern test from
  Al-Radhawi-Sontag that establishes the LP method's correctness.
  Complements the stricter max-piece decay test in `verify_rlf`.
- **P-matrix necessary condition** (`p_matrix_necessary_condition`,
  Al-Radhawi-Sontag SI Theorem 6 / LEARN `checkPmatrix.m`). Uses
  symbolic algebra (sympy) to expand each principal minor of
  $-\Gamma\,\mathrm{diag}(\rho)\,\nu_{in}^T$ as a polynomial in the
  rate-derivatives $\rho$ and checks that all coefficients are
  non-negative. Correctly rules out a PWL RLF for the distributive
  PTM cycle (paper Fig. 9-d).
- `RLFAnalysis` now carries `lp` (the LP method's
  `RLFResult`) and `p_matrix_necessary` fields; `analyze_rlf`
  automatically invokes the LP method when the iterative one fails,
  bounded by `lp_partition_max_p` (default 8 species, i.e. up to
  $2^8 = 256$ sign-pattern regions).
- `tests/test_rlf_lp.py`: 25 checks validating all three RLF
  construction methods on the four canonical biological examples
  from the LEARN paper (simple binding, enzymatic loop, McKeithan
  kinetic proofreading, double processive PTM cycle), plus the
  distributive PTM negative case.
- `tests/test_ergodicity_hierarchy.py`: 12 checks demonstrating the
  LP $\subseteq$ nq $\subseteq$ SDP $\subseteq$ copositive
  hierarchy of Gupta-Briat-Khammash 2014 + Briat-Khammash 2021 on a
  bimolecular network where LP, nq, and SDP all fail but the
  copositive SDP+NN relaxation certifies ergodicity.
- Notebook 25 (`25_robust_lyapunov.ipynb`): the LEARN framework
  end to end -- reversible binding, the enzymatic loop, McKeithan
  kinetic proofreading (the LP method's headline example), the
  double processive PTM cycle, and the P-matrix necessary condition
  ruling out the distributive PTM cycle.
- Notebook 26 (`26_ergodicity_hierarchy.ipynb`): the LP test on a
  unimolecular birth-death network, the full hierarchy on the
  bimolecular network $X + Y \to \emptyset$, and the uncertain-rate
  variants of Briat-Khammash 2021.

### Changed

- The LP RLF method now returns the *undoubled* $m/2 \times \nu$
  matrix $C$ encoding $V(x) = \|C R(x)\|_\infty$, matching LEARN's
  output. Callers wanting the toolkit's $V(x) = \max_k c_k^T R(x)$
  semantics should append $-C$ as additional rows
  (`np.vstack([C, -C])`).

## [0.8.0] - 2026-06-14

### Added

- `crn_toolkit.buffering` module implementing the kinetics-independent
  topological RPA tests of Hirono, Gupta and Khammash (2025, *PRX
  Life* 3:013017) and Hong, Moon, Hirono and Kim (2025, *iScience*
  28:112394). These methods identify subnetworks where parameter
  perturbations leave invariant either (i) concentrations and fluxes
  outside the subnetwork (buffering structure) or (ii) ALL reaction
  fluxes globally (strong buffering structure). They are purely
  linear-algebraic, polynomial-time, and work for any choice of
  kinetics, not just mass-action.
  - `compute_influence_index(network, V_gamma, E_gamma)`: the
    Hirono-Gupta-Khammash influence index $\lambda(\gamma) =
    -|V_\gamma| + |E_\gamma| - \dim(\ker S)_{\mathrm{supp}\,\gamma}
    + \dim P^0_\gamma(\mathrm{coker}\,S)$.
  - `compute_flux_influence_index(network, V_gamma, E_gamma)`: the
    Hong-Moon-Hirono-Kim flux influence index $\lambda_f(\gamma)$,
    related by $\lambda_f = \lambda + \dim(\ker S)_{\mathrm{supp}\,\gamma}$.
  - `is_output_complete`, `is_buffering_structure`,
    `is_strong_buffering_structure`: structural predicates.
  - `find_buffering_structure_for_reaction(network, reaction)`:
    builds the smallest output-complete subnetwork containing a
    given reaction by iterative output-completeness closure. Per
    Theorem 5 of Hirono-Gupta-Khammash, this is always a buffering
    structure.
  - `enumerate_buffering_structures(network)`: returns all
    per-reaction generators plus the maximal union. Since buffering
    structures are closed under union and intersection, the lattice
    of all buffering structures is determined by these generators.
  - `enumerate_strong_buffering_structures(network)`: subset
    restricted to $\lambda_f = 0$.
  - `minimal_form(network)`: network reduction via the generalized
    Schur complement $S' = S_{22} - S_{21} S_{11}^+ S_{12}$ of the
    maximal strong buffering structure (Hong-Moon-Hirono-Kim
    Theorem 2).
  - `reconstruct_fluxes(reduced, r2)`: exact reconstruction of
    original-network steady-state fluxes from those of the minimal
    form via the isomorphism $\ker S' \to \ker S$.
- `tests/test_buffering.py` with 23 checks covering: output
  completeness structural test; influence index and flux influence
  index recovering paper values exactly on Example 1 of
  Hong-Moon-Hirono-Kim (4-species cycle); Example 3 with conserved
  charge $\ell = x_{v_3} - x_{v_4}$; enumeration recovering paper's
  generators $(\{v_1\}, \{e_2\})$, $(\{v_2\}, \{e_3\})$,
  $(\{v_4\}, \{e_5\})$ and maximal $\gamma_7^*$; numerical flux RPA
  validation via deterministic simulation (perturbation of $k_2$
  inside $\gamma_7^*$ leaves all fluxes invariant to $10^{-10}$;
  perturbation of $k_1$ outside changes fluxes proportionally);
  Schur-complement minimal form $S' = [1, 0, -1]$ matching paper Eq.
  15; full-network flux reconstruction from minimal form to
  $5 \times 10^{-15}$.
- New notebook `23_buffering.ipynb`: introduction to the
  Hirono-Gupta-Khammash framework with the law of localization, the
  output-completeness algorithm, enumeration on the 4-species cycle,
  numerical validation of concentration RPA, comparison with the
  Araujo-Liotta Gröbner method (Hirono is polynomial-time;
  Araujo-Liotta is NP-hard worst case), and the conserved-charge
  example.
- New notebook `24_strong_buffering.ipynb`: the Hong-Moon-Hirono-Kim
  flux influence index, numerical verification of global flux RPA
  on the 4-species cycle (perturbing $k_2$ inside the maximal strong
  buffering structure leaves all 6 fluxes invariant), the minimal
  form via Schur complement (4 species, 6 reactions → 1 species, 3
  reactions, S' = [1, 0, -1] matching paper Eq. 15), exact
  reconstruction via the $\ker S' \to \ker S$ isomorphism to
  $10^{-15}$, and a time-series demonstration showing flux
  invariance during $k_2$ perturbation phase and flux change during
  $k_1$ perturbation phase.
- New manual section "Topological Buffering Structures" covering
  definitions, theorems (Law of localization, Global flux RPA,
  Reconstruction), the algorithm, validation results, and the
  comparison table with Araujo-Liotta and Shinar-Feinberg.
- Two new bibliography entries: Hirono-Gupta-Khammash (2025),
  Hong-Moon-Hirono-Kim (2025).

### Note on method choice

The Hirono buffering test is now the recommended first-pass RPA test
for most practical applications: it covers everything
Shinar-Feinberg and Gupta-Khammash do, plus arbitrary deficiency, at
linear-algebra cost, with no kinetic assumption. The Araujo-Liotta
Gröbner method (introduced in v0.7.0) remains useful when the
symbolic setpoint expression $c$ in terms of rate constants is
needed; the topological methods identify *which* parameters are
buffered but do not yield setpoint formulas.

## [0.7.0] - 2026-06-13

### Added

- `crn_toolkit.araujo_liotta` module implementing the Grobner-basis
  RPA polynomial extraction of Araujo and Liotta (2023,
  *Nat. Commun.* 14:2251). This is the most general algorithmic RPA
  test currently known: it handles mass-action networks of arbitrary
  deficiency and arbitrary topology, going beyond both the
  Shinar-Feinberg theorem (restricted to deficiency 1) and the
  Gupta-Khammash maxRPA test (restricted to a specific
  reaction-pair structure).
  - `rre_symbolic(network)`: build the symbolic mass-action rate
    polynomials $f_1, \ldots, f_n$ from a `ReactionNetwork`, using
    reaction names as rate-constant symbols.
  - `compute_rpa_polynomial(network, rpa_candidate, aux_species)`:
    run the elimination via SymPy. Computes the Grobner basis of the
    ideal under a lex ordering placing all variables except
    `{rpa_candidate, aux_species}` first. Inspects each basis
    element in $\mathbb{R}[x_i, x_j]$ for a factorisation as
    $g(x_i, x_j) (x_i - c)$; returns the RPA polynomial, the
    setpoint $c$, the pairing function $g$, and a verdict.
  - `extract_setpoint(poly, rpa_var, aux_var)`: low-level factoring
    routine that handles the linear-in-rpa_var case directly and
    recurses on monomial-factored polynomials. Rejects the trivial
    $c = 0$ factorisation that arises from common-monomial extraction.
  - `scan_rpa_species(network)`: try every species as the RPA
    candidate, every other as auxiliary; return the best verdict per
    candidate.
- `tests/test_araujo_liotta.py` with 18 checks covering: the
  symbolic rate-equation builder; the Shinar-Feinberg canonical
  (recovers $k_2/k_1$); the AIF controller (recovers $t_1/t_2$,
  matching Gupta-Khammash); a deficiency-2 antithetic controller
  where Shinar-Feinberg cannot apply (recovers $\mu/\theta$);
  simulation-based validation that the extracted setpoint matches
  the actual deterministic steady state ($X^* = 2.0$ to $10^{-4}$);
  the Karp-Miller-Shiu deficiency-1 scan (finds RPA in B with
  setpoint $k_2/k_1$, correctly fails on A and C); error handling.
- New notebook `22_araujo_liotta.ipynb` with five sections:
  1. Sanity check on Shinar-Feinberg canonical.
  2. The deficiency-2 antithetic feedback controller of Briat,
     Gupta and Khammash (2016). Shinar-Feinberg cannot apply
     (deficiency != 1); Araujo-Liotta recovers $\rho = \theta(X -
     \mu/\theta)$ and a $5 \times 5$ perturbation grid validates
     that $X^*$ is locked at the predicted setpoint to 6 digits.
  3. The Karp-Miller-Shiu deficiency-1 ACR example; scan correctly
     identifies B as the only ACR species.
  4. Three-method comparison table on AIF (all three tests agree)
     and the deficiency-2 antithetic (only Araujo-Liotta applies).
  5. Limitations: Grobner-basis complexity, choice of auxiliary
     species, screening with deficiency analysis.
- New manual section "Araujo-Liotta Grobner-basis RPA Detection" with
  the precise theorem statement, the algorithm, the validation on
  the deficiency-2 example, and the comparison table.
- Two new bibliography entries: Araujo-Liotta (2023),
  Briat-Gupta-Khammash (2016).

## [0.6.0] - 2026-06-13

### Added

- `crn_toolkit.crn_properties` module surfacing the standard CRNT
  predicates as individual callable tests plus a unified
  `deficiency_report` audit:
  - `is_weakly_reversible(net)`: every linkage class is a single SCC.
  - `is_reversible(net)`: every reaction has its exact reverse as
    another reaction (strictly stronger than weak reversibility).
  - `is_consistent(net)`: positive flux `v > 0` with `S v = 0`, by
    `scipy.optimize.linprog` feasibility.
  - `linkage_class_deficiencies(net)`: per-LC deficiency
    `delta_l = n_l - 1 - rank(S_l)`.
  - `is_complex_balanced(net, structural_only=False)`: Horn-Jackson
    sufficient condition (deficiency 0 + WR -> True without rates),
    otherwise an LP feasibility test for `psi > 0` in `ker(A_kappa)`
    (necessary and sufficient at given rates).
  - `complex_balance_certificate(net)`: returns the positive
    null-space vector when one exists.
  - `is_detailed_balanced(net)`: returns `(verdict, violations)`.
    Requires reversibility, then checks Wegscheider products around
    each fundamental cycle of a spanning tree of the reaction graph.
    Violation messages identify the offending cycle and the
    rate-constant ratio.
  - `is_endotactic(net)` and `is_strongly_endotactic(net)`
    (Gopalkrishnan-Miller-Shiu 2014): per-reaction LP search for a
    direction `w` violating the endotactic condition.
  - `deficiency_report(net)`: a `DeficiencyReport` dataclass with a
    `.summary()` method that prints the full audit: structure
    quantities, per-LC deficiencies, every predicate above, the
    complex- and detailed-balance details, the endotactic
    classification, and the DZT / DOT verdicts.
  - `plot_reaction_graph(net, colour_by="scc" | "linkage")`: directed
    reaction-graph plot with vertices coloured by strong-linkage class
    or linkage class. Uses networkx for layout when available, falls
    back to a circular layout otherwise.
- Example `crn_properties.py` walking through four contrasting cases:
  birth-death (reversible, complex- and detailed-balanced), 3-cycle
  (WR but not reversible, complex-balanced via HJ, not detailed-
  balanced), Shinar-Feinberg canonical (not WR, deficiency 1, ACR but
  not complex-balanced), and a reversible 4-cycle whose Wegscheider
  product is `0.4 != 1` (still complex-balanced via Horn-Jackson, but
  NOT detailed-balanced -- the canonical illustration of the
  rate-independent vs rate-dependent distinction).
- `tests/test_crn_properties.py` with 51 checks covering each
  predicate on multiple fixtures, the Wegscheider cycle extraction,
  the structural-vs-algebraic complex-balance distinction, the
  reaction-graph plot, and the unified report.
- New manual section "Structural and Algebraic Predicates" with the
  precise definitions and the Horn-Jackson vs Wegscheider distinction
  worked out on the 4-cycle example.
- Three new bibliography entries: Gopalkrishnan-Miller-Shiu (2014),
  Horn (1972), Horn-Jackson (1972).
- Five new Jupyter notebooks under `notebooks/` covering the features
  added since v0.3.1: `13_fsp_timeseries.ipynb` (transient FSP and the
  3D waterfall plot), `14_joint_heatmap.ipynb` (2D joint distribution
  with side marginals on gene expression and a toggle switch),
  `15_sbml.ipynb` (SBML round-trip and Hill-kinetics import),
  `16_adaptation.ipynb` (the ACR + RPA cascade on the Shinar-Feinberg
  canonical and the antithetic integral feedback controller),
  `17_crn_properties.ipynb` (the structural and algebraic predicates,
  including the Horn-Jackson vs Wegscheider distinction on a
  reversible 4-cycle).
- Four further focused notebooks going deeper on the structural-
  analysis topics:
  - `18_deficiency.ipynb`: Feinberg's deficiency
    $\delta = n - \ell - s$ across five examples (birth-death,
    3-cycle, irreversible birth, Shinar-Feinberg canonical, two
    disjoint SF copies for deficiency 2), with the DZT and DOT
    verdicts and simulation-based confirmations of unique-equilibrium
    convergence at $\delta = 0$.
  - `19_shinar_feinberg.ipynb`: ACR detection on the canonical
    $A+B \to 2B$, $B \to A$ network AND the textbook EnvZ-OmpR
    osmoregulation pathway. Validation by simulating from many
    different conserved-total initial conditions; Yp* is locked
    invariant under variations in both total EnvZ and total OmpR.
  - `20_cappelletti.ipynb`: the linear constrained integrator
    construction. Symbolic validation that
    $\dot\phi(t) = L(\mathbf{x}(t))(q^p - x_S^p(t))$ pointwise along
    the trajectory (max error $3.55 \times 10^{-15}$ at machine
    precision); convergence to the ACR value on EnvZ-OmpR from
    multiple initial conditions; disturbance-rejection experiment
    showing the integrator returns the system to $q$ after a
    transient impulse on the ACR species.
  - `21_rpa.ipynb`: Gupta-Khammash maxRPA on the antithetic integral
    feedback controller. Setpoint persistence experiment: the
    deterministic AIF locks $X_1^* = \theta_1/\theta_2 = 0.5$ to
    machine precision across a $6 \times 6$ grid spanning a factor
    of 32 in two susceptible rates; a broken-topology variant
    correctly fails the maxRPA test and varies over its full range
    under the same perturbations.

## [0.5.0] - 2026-06-13

### Added

- `crn_toolkit.crn_structure` module implementing the standard chemical
  reaction network structure analysis (Feinberg 2019, *Foundations of
  Chemical Reaction Network Theory*): complex enumeration, linkage
  classes via weakly connected components, strong-linkage classes via
  Tarjan's SCC algorithm, terminal-SLC detection, deficiency
  `delta = n - ell - s`, and the Deficiency Zero / One Theorem
  verdicts on positive-equilibrium existence and uniqueness. Returns a
  `CRNStructure` dataclass with a self-explanatory `.summary()`.
- `crn_toolkit.acr` module implementing Absolute Concentration
  Robustness (ACR) detection:
  - `test_shinar_feinberg_acr` (Shinar & Feinberg 2010, Science 327):
    for deficiency-1 networks admitting a positive steady state,
    enumerates non-terminal complex pairs differing in exactly one
    species. Returns the ACR species and the certifying complex pairs.
  - `test_kms_structural_acr`: a conservative extension based on
    Karp-Millan-Salaria-Shiu-style criteria that catches ACR in some
    deficiency-2+ networks where the species lies in a conservation
    relation. Strictly weaker than the full KMS rank-test on
    `Y * A_kappa` (which depends on rate constants), so no false
    positives.
  - `test_acr` combines both and returns the strongest verdict.
  - `construct_acr_integrator` (Cappelletti-Gupta-Khammash 2020,
    J. R. Soc. Interface 17): builds the linear constrained integrator
    `phi(x) = <b, x>` for an ACR species, where `b` is the preimage of
    `e_j - e_i` under the kinetic matrix `Y A_kappa`. Reports the ACR
    value `q` symbolically in terms of the rate constants.
- `crn_toolkit.rpa` module implementing maximal Robust Perfect
  Adaptation (Gupta-Khammash 2022, PNAS 119(43)):
  - `test_rpa` with `setting="deterministic"` or `"stochastic"` applies
    conditions (7) or (12) of the paper together with the universal
    algebraic condition (8) `q^T S = (kappa, -1, 0, ..., 0)`. Searches
    over all ordered reaction pairs and species permutations. Reports
    `q`, `kappa`, the antithetic vs. homothetic classification, the
    positive/negative charge sets `C+/C-`, the set-point formula, and
    the sensing / set-point-encoding reaction indices.
  - Trivial maxRPA detection via condition (15): if the output species
    is not in the column span of the susceptible-reaction
    stoichiometric vectors, the property is vacuous and flagged via
    `RPAResult.trivial`.
  - `construct_rpa_integrator` returns the integrator function: in the
    stochastic case `F(x) = (1/theta_2) * <q, x>`, in the deterministic
    case the monomial-weighted generalisation
    `F(x) = (1/theta_2) sum_i q_i integral 1/m_1(x) dx_i`.
- `crn_toolkit.adaptation.analyze_adaptation` unified entry point:
  runs the deficiency -> ACR -> RPA cascade and returns the strongest
  non-trivial property with the appropriate integrator. Demotes
  trivial maxRPA below ACR so vacuous properties do not crowd out
  genuine ones.
- Example `adaptation_analysis.py` walking through birth-death (no
  adaptation property), the canonical Shinar-Feinberg `A+B -> 2B,
  B -> A` (ACR in A with `q = k2/k1`), and the antithetic integral
  feedback controller of Gupta-Khammash 2022 Fig 1A (stochastic
  maxRPA with `F(x) = (X2 - X3)/theta_2`).
- `tests/test_adaptation.py` with 51 checks covering all three modules:
  CRN structure on birth-death, the Shinar-Feinberg canonical, a
  3-cycle, and the AIF controller; Shinar-Feinberg ACR detection;
  conservative KMS test (no false positives on birth-death); the
  Cappelletti integrator with the analytic ACR value `q = 1.5`;
  stochastic and deterministic maxRPA on AIF reproducing
  `q = (0, 1, -1, 0)`, `kappa = 1`, and the antithetic classification;
  trivial-maxRPA flagging for birth-death; and the unified pipeline
  verdicts.
- New manual section "CRN Structure, ACR, and Robust Perfect
  Adaptation" with the precise theorem statements, four new
  bibliography entries (Shinar-Feinberg 2010, Cappelletti et al.
  2020, Gupta-Khammash 2022, Feinberg 2019).

## [0.4.0] - 2026-06-12

### Added

- `crn_toolkit.sbml` module providing SBML Level 3 import and export
  via the reference `libsbml` library (optional dependency, install
  with `pip install crn_toolkit[sbml]`):
  - `read_sbml(path)` / `from_sbml_string(xml)`: parse an SBML
    document into a `ReactionNetwork`. Mass-action kinetic laws of the
    form `c * prod_i X_i^{nu_i}` are detected automatically by SymPy
    pattern matching and round-trip with full `reactants` / `products`
    / `rate_constant` / `kind` fidelity. Non-mass-action rate laws
    (Hill, Michaelis-Menten, arbitrary MathML) are imported as custom
    propensities: the MathML is parsed to a SymPy expression, global
    parameters and local `<kineticLaw>` parameters are substituted in,
    and the expression is lambdified into a NumPy callable. The
    original L3 formula is stashed on the `Reaction` so a subsequent
    export reproduces the original kinetic law verbatim. Time-dependent
    rate laws (containing the SBML `time` symbol) become
    `time_varying` reactions.
  - `write_sbml(network, path)` / `to_sbml_string(network)`: emit SBML
    L3v2 from a `ReactionNetwork`. Mass-action rates are emitted as
    explicit `<parameter>` entries with kinetic laws `k * X^nu`;
    networks originally imported from SBML reuse their source
    parameter names and formulas. Custom-propensity reactions built
    from a Python callable (no SBML formula on record) raise a clear
    `ValueError` -- they have no symbolic representation to export.
  - `SBMLNotInstalled` exception with an actionable install hint,
    raised when SBML functions are called without `libsbml` present.
  - SBML metadata (model id / name, compartment volumes, original
    species amounts and substance-units flags, global parameters) is
    captured on import and preserved on export via the
    `network._sbml_meta` attribute.
- Optional dependency extra `sbml` (`python-libsbml`).
- Example `sbml_io.py` demonstrating round-tripping of a mass-action
  gene expression model and importing a Hill-repression toggle switch
  with non-mass-action kinetics.
- `tests/test_sbml.py` with 105 checks covering mass-action round-trip
  for unimolecular and bimolecular networks, file-based I/O, Hill
  kinetics import (values verified against the analytic form) and
  round-trip, refusal of Python-only custom propensities on export,
  malformed SBML rejection, and metadata preservation. Skips
  gracefully if libsbml is not installed.

### Changed

- Version bumped from 0.3.1 to 0.4.0.

## [0.3.1] - 2026-05-28

### Added

- `solve_fsp_timeseries`: a sibling of `solve_fsp` that returns the
  truncated CME solution at every requested time point. Implemented by
  piecewise `expm_multiply` between consecutive requested times, so the
  distribution at each `t_k` is exact (no grid snapping). Returns a new
  `FSPTimeseriesResult` dataclass with `times`, `P` of shape
  `(n_times, N)`, per-time `leaked` mass, and the truncation metadata.
- `crn_toolkit.visualization` module with two reusable plotters:
  - `plot_distribution_waterfall`: a 3D waterfall plot of 1D
    distributions over time on `(x, t, p)` axes. Accepts either
    pre-marginalised arrays or full FSP joint vectors plus a
    state-space (in which case it marginalises onto a chosen species).
    Auto-clips the probability axis so a delta-like initial condition
    does not dominate the scale; configurable via `zlim`.
  - `plot_joint_heatmap`: a 2D heatmap of a joint distribution with
    bar-plot marginals on the top (x-axis variable) and right
    (y-axis variable). Auto-crops to the smallest interval covering
    99.9% of each marginal's mass; `log_color` switches to a log scale
    for long-tailed or strongly bimodal joints.
- Examples: `fsp_birth_death.py` (transient FSP plus waterfall plot on
  the Poisson(b/d) birth-death process; reproduces the analytic mean
  to machine precision), `fsp_gene_expression.py` (joint p(M, P) at
  t=30 visualised as a heatmap with marginals; hits both analytic
  means exactly), and `sfsp_toggle_switch.py` (Gupta-Mikelson-Khammash
  stationary FSP on a Hill-repression toggle switch; the bimodality
  shows up cleanly as two basins on the heatmap with bimodal marginal
  bars).
- `tests/test_visualization.py`: 17 checks covering exactness of
  `solve_fsp_timeseries` against the analytic birth-death mean,
  input-validation, and the two plot functions on both
  pre-marginalised arrays and FSP joint vectors.
- New manual section (Visualization) describing the API and conventions.

## [0.3.0] - 2026-05-28

### Added

- `crn_toolkit.irreducibility` module implementing the Gupta-Khammash
  (2015) framework for finding irreducible state-spaces:
  `find_absorbing_states`, `is_birth_exhaustive`, `is_death_exhaustive`,
  `conservation_laws`, `bounded_species`, and the top-level
  `analyze_irreducibility` which applies Theorem 4.6 (birth/death
  exhaustivity plus the Hermite-normal-form lattice condition) and
  reports whether the non-negative orthant is the unique irreducible
  state-space.
- `crn_toolkit.foster_lyapunov` module implementing the Gupta-Briat-
  Khammash (2014) linear Foster-Lyapunov ergodicity tests:
  `characteristic_matrix` (the affine/quadratic decomposition
  `A V(x) = x^T A v + b^T v` for unimolecular networks, with the
  `M(v)` basis and `N_q` cone for bimolecular networks), and
  `test_ergodicity` with selectable certificates (`lp`/`nq` for the
  `N_q` linear program, `sdp` for `M(v) <= 0`, and `copositive` for the
  copositivity relaxation via the SDP-plus-nonnegative decomposition).
  Returns the asymptotic first-moment bound `c1/c2` and the ergodicity
  decay rate.
- Uncertainty-aware ergodicity variants from Briat-Khammash (2021):
  `test_interval_ergodicity` (Hurwitz `A^+`), `test_robust_ergodicity`
  (worst-vertex over a parameter box), `test_sign_ergodicity`, and
  `test_structural_ergodicity`, plus `sign_pattern_matrix`.
- `crn_toolkit.deterministic` module for deterministic reaction networks:
  `simulate_deterministic` (reaction-rate-equation integration with
  continuous mass-action kinetics), `steady_states` (stoichiometry-
  projected damped Newton from multiple starts), analytic `jacobian`,
  `local_stability` (Jacobian spectrum on the stoichiometric subspace),
  and `lyapunov_stability` (quadratic certificate via the continuous
  Lyapunov equation). Recovers Schlogl bistability.
- `crn_toolkit.rlf` module implementing the Al-Radhawi-Angeli-Sontag
  (2020) Robust Lyapunov Function framework: `rank_one_extremals`
  (the `Q_l = e_j gamma_i^T` reaction-reactant extremals),
  `construct_pwl_rlf_iterative` (the Theorem 3 iterative convex
  piecewise-linear RLF construction), `verify_rlf` (Lyapunov-decrease
  LP/sampling check), `is_M_network`/`maxmin_rlf` (Theorem 4 graphical
  Max-Min characterisation), and `analyze_rlf` reporting structural
  attractivity.
- `crn_toolkit._convex` internal convex-optimization backend with three
  tiers: cvxpy (true SDP and copositive programs), a scipy eigenvalue
  cutting-plane SDP fallback, and an LP-only tier
  (`scipy.optimize.linprog`). Selected automatically and degrades
  gracefully when cvxpy is absent.
- `Reaction` now records `reactants`, `products`, `rate_constant`, and
  `kind` (and exposes `order`); `ReactionNetwork` gains
  `reactant_matrix`, `product_matrix`, `is_mass_action`, and `max_order`
  to support the analysis tools.
- Example scripts `irreducibility_analysis.py`, `ergodicity_tests.py`,
  `deterministic_stability.py` (with a Schlogl phase-line plot), and
  `rlf_construction.py`.
- New manual sections (Irreducibility Analysis, Foster-Lyapunov
  Ergodicity, Deterministic Analysis, Robust Lyapunov Functions) and
  bibliography entries.
- Optional dependency extra `analysis` (`cvxpy`, `networkx`).

### Fixed

- The Foster-Lyapunov characteristic matrix is assembled with the
  order-one drift contribution placed in row `j` (not column `j`), so
  that the drift coefficient of `x_j` is `(A v)_j` as required by
  Gupta-Briat-Khammash equation (16); this makes the reported
  first-moment bound a valid upper bound.

## [0.2.0] - 2026-05-27

### Added

- `crn_toolkit.ssa` module with six stochastic simulation algorithms:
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
- `crn_toolkit.moments` module with symbolic derivation (via `sympy`) of
  the truncated raw-moment ODE system and five closure rules:
  `mean_field`, `normal`, `lognormal`, `poisson`, and
  `derivative_matching` (Singh-Hespanha 2007). Integrated with
  `scipy.integrate.solve_ivp`.
- `crn_toolkit.phasetype` module with a `PhaseType` class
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

- `crn_toolkit.__version__` bumped to `0.2.0`.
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
