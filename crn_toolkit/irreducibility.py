"""
Irreducibility analysis of stochastic reaction networks.

Implements the scalable linear-algebra and linear-programming framework
of Gupta and Khammash (2018), "Computational Identification of Irreducible
State-Spaces for Stochastic Reaction Networks", *SIAM Journal on Applied
Dynamical Systems* 17(2):1213--1266 (preprint arXiv:1505.06594), for
determining whether the non-negative orthant (or
a conservation class within it) is an irreducible state-space for the
continuous-time Markov chain induced by a mass-action reaction network.

The key pieces, following the paper:

* **Absorbing states** (Sec 4.1): a state ``x`` is absorbing iff every
  reaction is disabled, i.e. for each reaction ``k`` there is a species
  ``i`` with ``x_i < nu_ik``. The set of absorbing states is described by
  a union of "boxes" and :func:`find_absorbing_states` enumerates the
  small ones and reports whether the set is empty, finite, or infinite.

* **Birth / death cascades** (Sec 4.2): the network is *birth-exhaustive*
  if all species can be reached by a cascade of reactions starting from
  the empty state, and *death-exhaustive* if the inverse network is
  birth-exhaustive. Together with the lattice-generation condition these
  certify that arbitrarily large and small copy numbers are reachable.

* **Lattice condition** (eqs 4.40-4.43): ``N_0^d`` is irreducible only if
  the columns of the stoichiometry matrix generate the full integer
  lattice ``Z^d`` under non-negative *integer* combinations. This is
  checked exactly, in two stages: the Hermite normal form of ``S`` over
  ``Z`` decides whether ``Colspan_Z(S) = Z^d``, and a bounded MILP then
  decides non-negativity. The condition may come back as ``None``
  (undetermined) but never as a false positive.

* **Theorem 4.6**: if the network has no conservation relations, is both
  birth- and death-exhaustive, and satisfies the lattice condition, then
  ``N_0^d`` is the unique irreducible state-space.

* **Bounded species** (Sec 5.1): species that appear in a non-negative
  conservation relation are bounded; :func:`bounded_species` finds the
  sharp upper bound for each via the linear program (5.47).

The top-level entry point is :func:`analyze_irreducibility`.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import ReactionNetwork
from ._convex import solve_lp


# ---------------------------------------------------------------------------
# Integer linear algebra helpers
# ---------------------------------------------------------------------------


def _integer_lattice_spans_orthant(S: np.ndarray) -> bool:
    """Exact test: does the **integer** column span of ``S`` contain
    every ``-e_i``, i.e. is ``Colspan_Z(S) = Z^d``?

    This is the lattice part of Gupta-Khammash eq. (4.42) and is a
    necessary condition for the non-negative integer span to contain
    ``-N_0^d``. It is decided exactly with the Hermite normal form of
    ``S`` over the integers: ``Colspan_Z(S) = Z^d`` iff the HNF of ``S``
    is the ``d x d`` identity, equivalently iff ``S`` has rank ``d`` and
    the gcd of its ``d x d`` minors is 1.

    Example of a network this rejects and the LP relaxation does not:
    ``0 -> 2X``, ``2X -> 0`` has ``S = [[2, -2]]`` whose integer span is
    ``2Z``, so ``-1`` is unreachable and the parity of ``x`` is
    conserved.
    """
    import sympy as sp
    from sympy.matrices.normalforms import hermite_normal_form

    d = S.shape[0]
    M = sp.Matrix(np.rint(S).astype(int).tolist())
    if M.cols == 0:
        return False
    if M.rank() < d:
        return False
    try:
        H = hermite_normal_form(M)
    except Exception:
        # Fall back on the determinantal-divisor characterisation.
        from itertools import combinations as _comb
        from math import gcd
        g = 0
        for cols in _comb(range(M.cols), d):
            g = gcd(g, int(M[:, list(cols)].det()))
            if g == 1:
                return True
        return g == 1
    return H.shape == (d, d) and H == sp.eye(d)


def _nonneg_integer_combination_exists(
    S: np.ndarray, target: np.ndarray, bound: int = 64,
) -> bool | None:
    """Is ``target`` a non-negative *integer* combination of the columns
    of ``S``?

    Solves the integer feasibility problem ``S y = target``,
    ``y in {0, ..., bound}^K`` with a MILP. Returns ``True`` on a
    certified solution, ``False`` if the *continuous* relaxation is
    already infeasible (which rules out integer solutions of any size),
    and ``None`` if only the bounded integer problem is infeasible --
    a larger multiplier might still work, so no conclusion is drawn.
    """
    S = S.astype(float)
    K = S.shape[1]
    if K == 0:
        return False
    lp = solve_lp(c=None, A_eq=S, b_eq=target,
                  bounds=[(0, None)] * K, backend="lp")
    if not lp.feasible:
        return False
    try:
        from scipy.optimize import milp, LinearConstraint, Bounds
    except ImportError:
        return None
    res = milp(
        c=np.zeros(K),
        constraints=LinearConstraint(S, target, target),
        integrality=np.ones(K),
        bounds=Bounds(np.zeros(K), np.full(K, float(bound))),
    )
    if res.success:
        return True
    return None


def _hermite_generates_orthant(S: np.ndarray) -> bool | None:
    """Check whether ``-N_0^d subset Colspan_{N_0}(S)`` (Gupta-Khammash
    eq. 4.42): for every species ``i``, is ``-e_i`` a **non-negative
    integer** combination of the columns of the stoichiometry matrix?

    The check has two exact stages.

    1. *Lattice stage.* ``-e_i in Colspan_Z(S)`` for all ``i`` iff the
       Hermite normal form of ``S`` is the identity
       (:func:`_integer_lattice_spans_orthant`). Failure here is a
       definite ``False``: no integer combination of any sign works, so
       neither does a non-negative one.
    2. *Conic stage.* For each ``i`` solve the bounded integer program
       ``S y = -e_i``, ``y >= 0`` integer. Continuous infeasibility
       gives ``False``; a certified integer solution gives ``True``.

    Returns ``True`` when every species passes both stages, ``False`` on
    a definite refutation, and ``None`` when the integer programs were
    inconclusive within the multiplier bound. The integrality of the
    solution is now verified rather than assumed: the LP relaxation
    alone accepts fractional vertices and would, for example, wrongly
    certify ``0 -> 2X, 2X -> 0`` via ``y = (0, 0.5)``.
    """
    d = S.shape[0]
    if not _integer_lattice_spans_orthant(S):
        return False
    undetermined = False
    for i in range(d):
        target = -np.eye(d)[i]
        ok = _nonneg_integer_combination_exists(S, target)
        if ok is False:
            return False
        if ok is None:
            undetermined = True
    return None if undetermined else True


def left_nullspace_basis(S: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Return a basis (as rows) for the left null space ``{g : g^T S = 0}``."""
    if S.size == 0:
        return np.eye(S.shape[0])
    u, s, vh = np.linalg.svd(S.T)  # null space of S^T columns = left null of S
    # left null space of S = null space of S^T (acting on the left)
    # i.e. vectors g with S^T g = 0; null space of S^T.
    ns = _null_space(S.T, tol)
    return ns.T  # rows are basis vectors


def _null_space(A: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    """Columns form an orthonormal basis of the null space of ``A``."""
    if A.size == 0:
        return np.zeros((A.shape[1], 0))
    u, s, vh = np.linalg.svd(A)
    rank = int((s > tol).sum())
    return vh[rank:].conj().T


# ---------------------------------------------------------------------------
# Absorbing states
# ---------------------------------------------------------------------------


@dataclass
class AbsorbingStates:
    """Description of the absorbing-state set of a network.

    ``is_empty`` is ``None`` when the search was truncated and hence
    inconclusive; callers must not read ``None`` as "no absorbing
    states".
    """
    is_empty: bool | None
    is_finite: bool | None
    states: list[tuple[int, ...]] = field(default_factory=list)
    note: str = ""
    truncated: bool = False

    def __repr__(self) -> str:
        if self.is_empty is None:
            return "AbsorbingStates(undetermined, enumeration truncated)"
        if self.is_empty:
            return "AbsorbingStates(none)"
        if self.is_finite:
            return f"AbsorbingStates(finite, {len(self.states)} states)"
        return "AbsorbingStates(infinite)"


def find_absorbing_states(
    network: ReactionNetwork, enumerate_bound: int = 20,
) -> AbsorbingStates:
    """Find absorbing states (Gupta-Khammash Sec 4.1).

    A state ``x`` is absorbing iff every reaction is disabled at ``x``:
    for each reaction ``k`` there is a species ``i`` with ``x_i < nu_ik``.

    The set of such states is a finite union of axis-aligned boxes. We
    enumerate candidate absorbing states within
    ``{0, ..., enumerate_bound}^d`` and also detect when the absorbing set
    is unbounded (infinite). For a network where every species is consumed
    by some reaction the absorbing set is finite.

    If the candidate box exceeds 200000 states the enumeration is
    abandoned and the result carries ``is_empty=None`` and
    ``truncated=True``. An abandoned search says nothing about
    emptiness and must not be read as "no absorbing states".
    """
    d = network.num_species
    nu_in = network.reactant_matrix  # (d, K)
    K = nu_in.shape[1]
    if K == 0:
        return AbsorbingStates(False, False, note="no reactions; all states absorbing")

    # The maximum consumption of species i across reactions.
    max_consume = nu_in.max(axis=1) if K > 0 else np.zeros(d, dtype=int)

    # A species i is "capping" if some reaction needs it (nu_ik > 0). If a
    # species is never consumed, its copy number is unconstrained in an
    # absorbing state, so the absorbing set is infinite if it is nonempty.
    never_consumed = max_consume == 0

    def is_absorbing(x: np.ndarray) -> bool:
        for k in range(K):
            # reaction k disabled if some species i has x_i < nu_ik
            if np.all(x >= nu_in[:, k]):
                return False  # reaction k is enabled
        return True

    # Enumerate within a bounded box on the *consumed* species; free
    # (never-consumed) species are fixed to 0 for enumeration but flagged.
    from itertools import product as iproduct
    ranges = []
    for i in range(d):
        hi = int(max_consume[i])  # beyond max consumption never changes status
        ranges.append(range(0, hi + 1))
    states = []
    # Cap enumeration size.
    total = 1
    for r in ranges:
        total *= len(r)
        if total > 200000:
            break
    truncated = total > 200000
    if truncated:
        # The candidate box is too large to enumerate. We cannot claim
        # the absorbing set is empty -- for instance a network of eight
        # species whose only reactions are ``6 S_i -> 0`` has a box of
        # 7^8 = 5.7M candidates and x = 0 is absorbing.
        return AbsorbingStates(
            None, None, truncated=True,
            note=(f"absorbing-state enumeration truncated: the candidate "
                  f"box has more than 200000 states ({d} species, "
                  f"bounds {[len(r) - 1 for r in ranges]}). Emptiness of "
                  "the absorbing set is UNDETERMINED."))

    for combo in iproduct(*ranges):
        x = np.array(combo, dtype=int)
        if is_absorbing(x):
            states.append(tuple(int(v) for v in x))

    if not states:
        return AbsorbingStates(True, True, note="no absorbing states")

    # If a never-consumed species exists and there is an absorbing state,
    # that state can have arbitrary counts in the free species -> infinite.
    if never_consumed.any():
        return AbsorbingStates(
            False, False, states=states,
            note=("absorbing set is unbounded: species "
                  f"{[network.species[i] for i in np.where(never_consumed)[0]]} "
                  "are never consumed"),
        )
    return AbsorbingStates(False, True, states=states)


# ---------------------------------------------------------------------------
# Cascades and exhaustivity
# ---------------------------------------------------------------------------


def _cascade_species(reactant_mat: np.ndarray, product_mat: np.ndarray) -> set[int]:
    """Return the set of species reachable by birth cascades from nothing.

    Birth cascade B_l (Gupta-Khammash Sec 4.2): species not yet reached,
    produced by a reaction whose reactants are all within the
    already-reached set H_l. Iterates until no new species are added.
    """
    d = reactant_mat.shape[0]
    K = reactant_mat.shape[1]
    reached: set[int] = set()
    changed = True
    while changed:
        changed = False
        for k in range(K):
            reactant_support = set(np.where(reactant_mat[:, k] > 0)[0])
            if reactant_support <= reached:  # subset
                product_support = set(np.where(product_mat[:, k] > 0)[0])
                new = product_support - reached
                if new:
                    reached |= new
                    changed = True
    return reached


def is_birth_exhaustive(network: ReactionNetwork) -> bool:
    """True if all species can be arranged into birth cascades (eq 4.37)."""
    reached = _cascade_species(network.reactant_matrix,
                               network.product_matrix)
    return len(reached) == network.num_species


def is_death_exhaustive(network: ReactionNetwork) -> bool:
    """True if the inverse network is birth-exhaustive.

    The inverse network swaps reactants and products of every reaction.
    """
    reached = _cascade_species(network.product_matrix,
                               network.reactant_matrix)
    return len(reached) == network.num_species


# ---------------------------------------------------------------------------
# Bounded species via LP (5.47)
# ---------------------------------------------------------------------------


@dataclass
class ConservationAnalysis:
    n_conservations: int
    conservation_matrix: np.ndarray         # (d, n)
    bounded_species: list[str]
    upper_bounds: dict                       # species name -> bound (or inf)


def conservation_laws(network: ReactionNetwork, tol: float = 1e-9) -> np.ndarray:
    """Return the conservation matrix ``Gamma`` whose columns are a basis
    for the left null space of the stoichiometry matrix (``g^T S = 0``)."""
    S = network.stoichiometry_matrix.astype(float)
    basis = _null_space(S.T, tol)  # columns span {g : S^T g = 0}
    return basis  # (d, n)


def bounded_species(network: ReactionNetwork) -> ConservationAnalysis:
    """Identify bounded species and their sharp upper bounds.

    For each species ``i`` the sharp bound is the optimum of the LP (5.47)
    in Gupta-Khammash:

        b_i = min_{alpha} <c, alpha>   s.t.  Gamma alpha >= 0,  e_i^T Gamma alpha = 1,

    where ``Gamma`` is the conservation matrix and ``c`` the conservation
    vector. Because the package's networks are specified structurally (no
    fixed conservation vector ``c``), we instead detect boundedness
    *structurally*: species ``i`` is bounded iff it lies in the support of
    some non-negative conservation relation, i.e. there exists ``g`` in the
    left null space of ``S`` with ``g >= 0`` and ``g_i > 0``. The actual
    numeric bound then depends on the initial condition and is reported as
    the conservation relations that bound it.
    """
    d = network.num_species
    Gamma = conservation_laws(network)        # (d, n)
    n = Gamma.shape[1]
    bounded = []
    bounds: dict = {}
    if n == 0:
        return ConservationAnalysis(0, Gamma, [], {sp: np.inf
                                                   for sp in network.species})
    # For each species, test feasibility of: exists g in colspan(Gamma),
    # g >= 0, g_i >= 1. Parametrise g = Gamma alpha.
    for i in range(d):
        # variables: alpha (n). constraints: Gamma alpha >= 0 (d rows),
        # (Gamma alpha)_i >= 1.
        A_ub = []
        b_ub = []
        # Gamma alpha >= 0  ->  -Gamma alpha <= 0
        for r in range(d):
            A_ub.append(-Gamma[r])
            b_ub.append(0.0)
        # (Gamma alpha)_i >= 1  ->  -(Gamma alpha)_i <= -1
        A_ub.append(-Gamma[i])
        b_ub.append(-1.0)
        res = solve_lp(
            c=None, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
            bounds=[(None, None)] * n, backend="lp",
        )
        if res.feasible:
            bounded.append(network.species[i])
            bounds[network.species[i]] = "bounded (depends on initial counts)"
        else:
            bounds[network.species[i]] = np.inf
    return ConservationAnalysis(n, Gamma, bounded, bounds)


# ---------------------------------------------------------------------------
# Top-level analysis
# ---------------------------------------------------------------------------


@dataclass
class IrreducibilityResult:
    """Outcome of :func:`analyze_irreducibility`."""
    orthant_irreducible: bool | None
    absorbing: AbsorbingStates
    birth_exhaustive: bool
    death_exhaustive: bool
    lattice_condition: bool | None
    has_conservation_laws: bool
    conservation: ConservationAnalysis
    verdict: str

    def __repr__(self) -> str:
        return (f"IrreducibilityResult(orthant_irreducible="
                f"{self.orthant_irreducible}, verdict={self.verdict!r})")

    def summary(self) -> str:
        lines = ["Irreducibility analysis (Gupta-Khammash 2018)",
                 "=" * 46,
                 f"  absorbing states     : {self.absorbing}",
                 f"  birth-exhaustive     : {self.birth_exhaustive}",
                 f"  death-exhaustive     : {self.death_exhaustive}",
                 f"  lattice condition    : {self.lattice_condition}",
                 f"  conservation laws    : {self.conservation.n_conservations}"]
        if self.conservation.bounded_species:
            lines.append(f"  bounded species      : "
                         f"{self.conservation.bounded_species}")
        lines.append(f"  N_0^d irreducible    : {self.orthant_irreducible}")
        lines.append(f"  verdict: {self.verdict}")
        return "\n".join(lines)


def analyze_irreducibility(
    network: ReactionNetwork,
) -> IrreducibilityResult:
    """Run the Gupta-Khammash irreducibility analysis on ``network``.

    Determines whether the full non-negative orthant ``N_0^d`` is the
    unique irreducible state-space (the conservation-free case of
    Theorem 4.6), and otherwise reports the structural obstructions
    (absorbing states, conservation laws, failed cascades).

    Requires a mass-action network (every reaction must record its
    reactant and product pattern, which ``add_mass_action`` does).
    """
    if not network.is_mass_action:
        raise ValueError(
            "Irreducibility analysis requires a mass-action network "
            "(use add_mass_action so reactant/product patterns are known)."
        )

    absorbing = find_absorbing_states(network)
    birth = is_birth_exhaustive(network)
    death = is_death_exhaustive(network)
    S = network.stoichiometry_matrix.astype(float)
    cons = bounded_species(network)
    has_cons = cons.n_conservations > 0
    lattice = _hermite_generates_orthant(S)

    orthant_irreducible: bool | None
    if absorbing.is_empty is None and not has_cons:
        # The absorbing-state obstruction could not be evaluated, so no
        # positive verdict is available regardless of the other tests.
        orthant_irreducible = None
        verdict = (
            "Undetermined: the absorbing-state search was truncated, so "
            "the absorbing-state obstruction of Theorem 4.6 could not be "
            "checked. " + absorbing.note)
    elif has_cons:
        orthant_irreducible = False
        if cons.bounded_species:
            verdict = (
                "Network has conservation laws; N_0^d is not irreducible. "
                "Irreducible state-spaces are conservation classes "
                f"(bounded species: {cons.bounded_species}). Fix the "
                "conserved totals from the initial condition to obtain a "
                "finite irreducible class.")
        else:
            verdict = (
                "Network has conservation laws (with mixed-sign support); "
                "N_0^d is not irreducible. Restrict to a conservation "
                "class.")
    elif absorbing.is_empty is False:
        orthant_irreducible = False
        verdict = (
            "Network has absorbing states; N_0^d is not irreducible. "
            "Each absorbing state is its own irreducible singleton class.")
    elif birth and death and lattice is True:
        orthant_irreducible = True
        verdict = ("N_0^d is the unique irreducible state-space "
                   "(Theorem 4.6: birth- and death-exhaustive, lattice "
                   "condition holds, no conservation laws).")
    else:
        orthant_irreducible = None
        missing = []
        if not birth:
            missing.append("not birth-exhaustive")
        if not death:
            missing.append("not death-exhaustive")
        if lattice is False:
            missing.append("lattice condition fails")
        elif lattice is None:
            missing.append("lattice condition undetermined")
        verdict = ("Inconclusive by Theorem 4.6 (" + ", ".join(missing)
                   + "). The orthant may still be reducible; inspect the "
                   "cascade structure.")

    return IrreducibilityResult(
        orthant_irreducible=orthant_irreducible,
        absorbing=absorbing,
        birth_exhaustive=birth,
        death_exhaustive=death,
        lattice_condition=lattice,
        has_conservation_laws=has_cons,
        conservation=cons,
        verdict=verdict,
    )
