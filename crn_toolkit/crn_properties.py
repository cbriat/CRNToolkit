"""
Structural and algebraic predicates for chemical reaction networks.

This module surfaces the standard properties beyond deficiency:

* **Weak reversibility** (every linkage class is a single SCC).
* **Reversibility** (every reaction has its exact reverse as another
  reaction in the network).
* **Consistency** (existence of a positive flux ``v > 0`` with
  ``S v = 0``; equivalently the network can be at a steady state with
  every reaction firing).
* **Complex balance** (Horn 1972, Feinberg 1972): at a positive
  equilibrium, each complex is balanced. Structurally guaranteed for
  deficiency-0 weakly reversible networks (Horn-Jackson Deficiency
  Zero Theorem); for general networks, requires an algebraic check on
  the kinetic matrix.
* **Detailed balance** (Wegscheider, Lewis): a stronger form of complex
  balance requiring reversibility and that each reaction pair is at
  equilibrium individually. The Wegscheider rate-constant conditions
  around each "fundamental cycle" must hold.
* **Endotactic / strongly endotactic** (Gopalkrishnan-Miller-Shiu
  2014): a structural condition implying persistence and (under
  additional hypotheses) permanence of the dynamics.

The :func:`deficiency_report` function returns a full audit. Predicates
are individually callable as ``is_weakly_reversible``, ``is_reversible``,
``is_consistent``, ``is_complex_balanced``, ``is_detailed_balanced``,
``is_endotactic``, ``is_strongly_endotactic``.

References
----------
* Horn (1972), Necessary and sufficient conditions for complex balancing
  in chemical kinetics, Arch. Rational Mech. Anal. 49.
* Horn and Jackson (1972), General mass action kinetics, Arch. Rational
  Mech. Anal. 47.
* Feinberg (1972), Complex balancing in general kinetic systems, Arch.
  Rational Mech. Anal. 49.
* Wegscheider (1901); Lewis (1925) -- detailed balance and the
  thermodynamic cycle conditions.
* Gopalkrishnan, Miller and Shiu (2014), A geometric approach to the
  global attractor conjecture, SIAM J. Appl. Dyn. Syst. 13.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .network import ReactionNetwork
from .crn_structure import (CRNStructure, crn_structure,
                            _linkage_class_deficiencies)


# ===========================================================================
# Result container for the full report
# ===========================================================================


@dataclass
class DeficiencyReport:
    """Full structural audit of a reaction network.

    All boolean fields use ``None`` to indicate "inconclusive" (e.g.
    when a sufficient-only check fails to certify a property).
    """
    structure: CRNStructure

    # Basic structural predicates.
    weakly_reversible: bool
    reversible: bool
    consistent: bool | None

    # Complex balance.
    structurally_complex_balanced: bool

    # Per-linkage-class deficiencies.
    linkage_class_deficiencies: list = field(default_factory=list)

    algebraically_complex_balanced: bool | None = None
    complex_balance_certificate: np.ndarray | None = None
    complex_balance_detail: str = ""

    # Detailed balance.
    detailed_balanced: bool | None = None
    detailed_balance_detail: str = ""
    wegscheider_violations: list = field(default_factory=list)

    # Endotactic / strongly endotactic.
    endotactic: bool | None = None
    strongly_endotactic: bool | None = None

    # Theorem verdicts (from CRNStructure).
    deficiency_zero_verdict: str = ""
    deficiency_one_verdict: str = ""

    def summary(self) -> str:
        s = self.structure
        lines = ["Deficiency / structural report",
                 "=" * 32,
                 f"  species              : {s._species_count}",
                 f"  complexes (n)        : {s.n}",
                 f"  linkage classes (ell): {s.ell}",
                 f"  rank (s)             : {s.s}",
                 f"  deficiency (delta)   : {s.deficiency}",
                 f"  terminal SLCs (t)    : {s.t}",
                 ""]
        if self.linkage_class_deficiencies:
            lines.append("  per-linkage-class deficiencies:")
            for i, dk in enumerate(self.linkage_class_deficiencies):
                lines.append(f"    LC[{i}] (complexes "
                             f"{[s.complex_labels[j] for j in s.linkage_classes[i]]}):"
                             f" delta_{i} = {dk}")
            lines.append("")
        lines.extend([
            f"  weakly reversible    : {self.weakly_reversible}",
            f"  reversible           : {self.reversible}",
            f"  consistent           : {self.consistent}",
            f"  complex-balanced     :",
            f"    structurally       : {self.structurally_complex_balanced}",
            f"    algebraically      : {self.algebraically_complex_balanced}",
        ])
        if self.complex_balance_detail:
            lines.append(f"    {self.complex_balance_detail}")
        lines.append(f"  detailed-balanced    : {self.detailed_balanced}")
        if self.detailed_balance_detail:
            lines.append(f"    {self.detailed_balance_detail}")
        if self.wegscheider_violations:
            lines.append("    Wegscheider violations:")
            for v in self.wegscheider_violations:
                lines.append(f"      {v}")
        lines.append(f"  endotactic           : {self.endotactic}")
        lines.append(f"  strongly endotactic  : {self.strongly_endotactic}")
        if self.deficiency_zero_verdict:
            lines.append("")
            lines.append(f"  DZT: {self.deficiency_zero_verdict}")
        if self.deficiency_one_verdict:
            lines.append(f"  DOT: {self.deficiency_one_verdict}")
        return "\n".join(lines)


# ===========================================================================
# Structural predicates
# ===========================================================================


def is_weakly_reversible(network: ReactionNetwork) -> bool:
    """True iff every linkage class is a single strong-linkage class.

    Equivalently, every reaction lies on a directed cycle in the
    reaction graph; or every complex can be reached from every other
    complex in the same linkage class via a directed path.
    """
    return crn_structure(network).weakly_reversible


def is_reversible(network: ReactionNetwork) -> bool:
    """True iff for every reaction ``y -> y'`` the network also contains
    the exact reverse reaction ``y' -> y``.

    A reversible network is automatically weakly reversible, but not
    conversely (e.g. a 3-cycle ``X -> Y -> Z -> X`` is weakly reversible
    but not reversible).
    """
    struct = crn_structure(network)
    pairs = set(struct.reactions_as_complex_pairs)
    for (a, b) in pairs:
        if (b, a) not in pairs:
            return False
    return True


def is_consistent(network: ReactionNetwork, tol: float = 1e-9) -> bool | None:
    """True iff there exists a positive flux ``v > 0`` with ``S v = 0``.

    Tested by solving the linear program:
        find v in R^K  with  S v = 0,  v >= 1,
    via ``scipy.optimize.linprog``. Returns ``True`` if feasible,
    ``False`` if not, or ``None`` if the LP fails to converge.
    """
    from scipy.optimize import linprog
    S = network.stoichiometry_matrix.astype(float)
    K = S.shape[1]
    if K == 0:
        return False
    c = np.zeros(K)
    res = linprog(c=c, A_eq=S, b_eq=np.zeros(S.shape[0]),
                  bounds=[(1.0, None)] * K, method="highs")
    if res.status == 0:
        return True
    if res.status == 2:    # infeasible
        return False
    return None


# ===========================================================================
# Per-linkage-class deficiency
# ===========================================================================


def linkage_class_deficiencies(network: ReactionNetwork) -> list:
    """Per-linkage-class deficiencies ``delta_l = n_l - 1 - s_l``,
    where ``n_l`` is the number of complexes in linkage class ``l`` and
    ``s_l`` is the rank of the stoichiometric subspace restricted to
    reactions inside ``l``.
    """
    struct = crn_structure(network)
    S = network.stoichiometry_matrix.astype(float)
    return _linkage_class_deficiencies(struct.linkage_classes,
                                       struct.reactions_as_complex_pairs, S)


# ===========================================================================
# Complex balance
# ===========================================================================


def _kinetic_matrix(network: ReactionNetwork, struct: CRNStructure) -> np.ndarray:
    """Build the kinetic Laplacian A_kappa: ``A_kappa[a, b]`` is the
    rate constant of reaction ``y_b -> y_a`` for ``a != b``, and the
    diagonal is minus the sum of out-rates from complex ``b``.

    Uses each reaction's recorded ``rate_constant``; reactions without
    one contribute rate 1.
    """
    n = struct.n
    A = np.zeros((n, n))
    for k, (a, b) in enumerate(struct.reactions_as_complex_pairs):
        kappa = network.reactions[k].rate_constant
        kappa = 1.0 if kappa is None else float(kappa)
        # reaction y_a -> y_b at rate kappa: A[b, a] += kappa, A[a, a] -= kappa
        A[b, a] += kappa
        A[a, a] -= kappa
    return A


def _positive_kernel_by_linkage_class(A_k: np.ndarray, linkage_classes,
                                      tol: float):
    """Return the per-linkage-class "tree constant" vectors spanning the
    positive part of ``ker(A_kappa)``.

    For a weakly reversible network, ``ker(A_kappa)`` has dimension
    ``ell`` and is spanned by vectors ``K^(l)`` supported on linkage
    class ``l`` and strictly positive there (Feinberg 2019, Prop. 16.5.3
    / the Matrix-Tree theorem). Returns a list of length-``n`` arrays,
    or ``None`` if the structure is not as expected (which should not
    happen for a weakly reversible network, but we do not want to return
    a wrong answer if it does).
    """
    from scipy.linalg import null_space
    n = A_k.shape[0]
    basis = []
    for lc in linkage_classes:
        idx = np.asarray(sorted(lc), dtype=int)
        ns = null_space(A_k[np.ix_(idx, idx)])
        if ns.shape[1] != 1:
            return None
        v = ns[:, 0]
        if v[np.argmax(np.abs(v))] < 0:
            v = -v
        if np.min(v) <= tol * np.max(np.abs(v)):
            return None                  # not strictly positive
        full = np.zeros(n)
        full[idx] = v
        basis.append(full)
    return basis


def _complex_balance_solve(network: ReactionNetwork, struct: CRNStructure,
                           tol: float = 1e-7):
    """Decide complex balance and, if it holds, return a witness.

    Returns ``(verdict, c, psi, detail)`` where ``verdict`` is
    ``True`` / ``False`` / ``None`` (undetermined), ``c`` is a positive
    concentration vector at which every complex is balanced, and
    ``psi = Psi(c)`` is the corresponding monomial vector.

    Method. Complex balance at rate vector ``kappa`` means there is a
    concentration ``c > 0`` with ``A_kappa Psi(c) = 0``, where
    ``Psi(c)_a = c^{y_a}``. Two exact reductions make this decidable by
    linear algebra:

    1. ``ker(A_kappa)`` contains a strictly positive vector iff the
       network is weakly reversible, and in that case the positive
       kernel vectors are exactly ``psi = sum_l lambda_l K^(l)`` with
       ``lambda_l > 0``, where ``K^(l)`` is the (strictly positive)
       tree-constant vector of linkage class ``l``.
    2. Taking logarithms, ``psi = Psi(c)`` for some ``c > 0`` iff there
       are ``u = log c in R^d`` and ``mu_l = log lambda_l in R`` with

           <y_a, u> - mu_{l(a)} = log K^(l(a))_a      for every complex a.

    That is a *linear* system in ``(u, mu)``, so complex balance is
    decided exactly by testing its consistency. This is a complete
    decision procedure, not a surrogate.
    """
    if not struct.weakly_reversible:
        return (False, None, None,
                "network is not weakly reversible, which is necessary for "
                "complex balance (Horn 1972).")
    A_k = _kinetic_matrix(network, struct)
    basis = _positive_kernel_by_linkage_class(A_k, struct.linkage_classes, tol)
    if basis is None:
        return (None, None, None,
                "could not compute a strictly positive tree-constant basis "
                "of ker(A_kappa); complex balance undetermined.")

    n, ell = struct.n, struct.ell
    d = network.num_species
    Y = np.array(struct.complexes, dtype=float).T        # (d, n)

    # Row a of the linear system:  <y_a, u> - mu_{l(a)} = log K_a.
    M = np.zeros((n, d + ell))
    rhs = np.zeros(n)
    for l, lc in enumerate(struct.linkage_classes):
        for a in lc:
            M[a, :d] = Y[:, a]
            M[a, d + l] = -1.0
            rhs[a] = np.log(basis[l][a])
    sol, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    resid = np.max(np.abs(M @ sol - rhs)) if n else 0.0
    scale = max(1.0, float(np.max(np.abs(rhs))) if n else 1.0)
    if resid > tol * scale:
        return (False, None, None,
                "ker(A_kappa) contains strictly positive vectors, but none "
                "of them is of the form Psi(c) for a positive concentration "
                f"c (log-linear system inconsistent, residual {resid:.3g}); "
                "the network is weakly reversible but not complex balanced "
                "at these rate constants.")

    u = sol[:d]
    c = np.exp(u)
    psi = np.exp(Y.T @ u)
    # Independent numerical confirmation that the witness really balances.
    if np.max(np.abs(A_k @ psi)) > 1e-6 * max(1.0, float(np.max(np.abs(psi)))):
        return (None, None, None,
                "log-linear system solved but the reconstructed Psi(c) does "
                "not numerically satisfy A_kappa Psi(c) = 0; undetermined.")
    return (True, c, psi,
            "complex balanced: found c > 0 with A_kappa Psi(c) = 0.")


def is_complex_balanced(
    network: ReactionNetwork,
    structural_only: bool = False,
    tol: float = 1e-7,
) -> bool | None:
    """Test whether the network is complex balanced at its rate constants.

    Horn-Jackson Deficiency Zero Theorem: every deficiency-0 weakly
    reversible mass-action network is complex balanced *at every*
    positive rate vector. This is the *structural* sufficient condition
    and is checked first; with ``structural_only=True`` the function
    returns ``None`` when it does not apply.

    Otherwise the algebraic test of :func:`_complex_balance_solve` runs.
    Complex balance requires a positive concentration ``c`` with
    ``A_kappa Psi(c) = 0`` -- *not* merely a positive vector in
    ``ker(A_kappa)``, which is equivalent to weak reversibility alone
    and would certify many non-complex-balanced networks. The test
    reduces the question to the consistency of a linear system in
    ``log c`` and is a complete decision procedure.

    Returns ``True`` if complex balance is established by an explicit
    witness ``c > 0``, ``False`` if it is refuted, or ``None`` if the
    numerical linear algebra could not decide.
    """
    struct = crn_structure(network)
    # Horn-Jackson sufficient condition.
    if struct.deficiency == 0 and struct.weakly_reversible:
        return True
    if structural_only:
        return None
    verdict, _c, _psi, _detail = _complex_balance_solve(network, struct, tol)
    return verdict


def complex_balance_certificate(network: ReactionNetwork,
                                tol: float = 1e-7) -> np.ndarray | None:
    """Return the monomial vector ``psi = Psi(c)`` of a complex-balanced
    positive equilibrium ``c``, or ``None`` if the network is not
    complex balanced (or the test is undetermined).

    The returned ``psi`` satisfies both ``psi > 0``, ``A_kappa psi = 0``
    *and* ``psi_a = c^{y_a}`` for the witness concentration ``c``
    returned by :func:`complex_balance_equilibrium`.
    """
    struct = crn_structure(network)
    _verdict, _c, psi, _detail = _complex_balance_solve(network, struct, tol)
    return psi


def complex_balance_equilibrium(network: ReactionNetwork,
                                tol: float = 1e-7) -> np.ndarray | None:
    """Return a positive concentration vector ``c`` at which every
    complex is balanced, or ``None`` if none exists / the test is
    undetermined."""
    struct = crn_structure(network)
    _verdict, c, _psi, _detail = _complex_balance_solve(network, struct, tol)
    return c


# ===========================================================================
# Detailed balance
# ===========================================================================


def is_detailed_balanced(
    network: ReactionNetwork, tol: float = 1e-7,
) -> tuple:
    """Test detailed balance and return ``(verdict, violations)``.

    Detailed balance requires:

    1. The network is *reversible* (every reaction has its reverse).
    2. The **generalised Wegscheider conditions** hold on the rate
       constants: for every ``g`` in ``ker(S)``, expressed in the
       forward/reverse-paired reaction coordinates,

           prod_r (k+_r / k-_r)^{g_r} = 1.

    Note the condition ranges over ``ker(S)``, of dimension
    ``|E| - s``, and *not* over a cycle basis of the complex graph,
    which has dimension ``|E| - n + ell``. The two differ by exactly the
    deficiency ``delta = n - ell - s``: a cycle basis misses ``delta``
    independent relations, so testing only cycles gives false positives
    on every network of nonzero deficiency (e.g. ``0 <-> A``,
    ``2A <-> 3A``, whose complex graph is acyclic yet which requires
    ``k1/k2 == k3/k4``).

    The kernel basis is computed exactly over the rationals with sympy
    and rescaled to integers, so the exponents ``g_r`` are exact.

    Returns the boolean verdict and a list of human-readable violation
    strings (empty if detailed balanced).
    """
    if not is_reversible(network):
        return False, ["network is not reversible (a necessary condition)"]
    struct = crn_structure(network)
    pairs = struct.reactions_as_complex_pairs
    # Total rate of each ordered complex pair (parallel reactions between
    # the same two complexes are kinetically one reaction; add rates).
    rate_of_pair: dict = {}
    for k, (a, b) in enumerate(pairs):
        kappa = network.reactions[k].rate_constant
        kappa = 1.0 if kappa is None else float(kappa)
        rate_of_pair[(a, b)] = rate_of_pair.get((a, b), 0.0) + kappa

    # Collapse to reversible pairs, one column each, oriented a -> b with
    # a < b. Self-loops carry zeta = 0 and no Wegscheider content.
    fwd_edges = sorted({(a, b) if a < b else (b, a)
                        for (a, b) in pairs if a != b})
    if not fwd_edges:
        return True, []
    complexes = np.array(struct.complexes, dtype=float)
    S_pair = np.array([complexes[b] - complexes[a] for (a, b) in fwd_edges],
                      dtype=float).T                       # (d, |E|)

    # Exact rational basis of ker(S_pair), rescaled to integer vectors.
    import sympy as sp
    from sympy import Rational
    M = sp.Matrix(S_pair.round().astype(int).tolist()) \
        if np.allclose(S_pair, np.round(S_pair)) else sp.Matrix(S_pair.tolist())
    kernel = M.nullspace()
    integer_basis = []
    for vec in kernel:
        denoms = [Rational(x).q for x in vec]
        mult = sp.ilcm(*denoms) if len(denoms) > 1 else denoms[0]
        integer_basis.append([int(Rational(x) * mult) for x in vec])

    violations = []
    for g in integer_basis:
        # Work in logs: sum_r g_r * (log k+_r - log k-_r) must vanish.
        log_ratio = 0.0
        terms = []
        for r, (a, b) in enumerate(fwd_edges):
            if g[r] == 0:
                continue
            kp = rate_of_pair.get((a, b))
            km = rate_of_pair.get((b, a))
            if not kp or not km:
                terms = None
                break
            log_ratio += g[r] * (np.log(kp) - np.log(km))
            terms.append(f"({struct.complex_labels[a]} <-> "
                         f"{struct.complex_labels[b]})^{g[r]}")
        if terms is None:
            continue
        if abs(log_ratio) > tol:
            violations.append(
                f"Wegscheider relation {' * '.join(terms)}: "
                f"prod(k+/k-)^g = {np.exp(log_ratio):.6g}, should be 1.0 "
                f"(g = {g} in ker(S)).")
    return (len(violations) == 0), violations


# ===========================================================================
# Endotactic / strongly endotactic
# ===========================================================================


#: Maximum number of linear programs any single endotactic query may
#: solve before it gives up and reports ``None`` (undetermined).
_ENDOTACTIC_LP_BUDGET = 20000


def _endotactic_data(network: ReactionNetwork):
    """Return ``(zetas, reactant_keys, reactant_of)`` for the GMS tests.

    ``zetas[k]`` is the reaction vector of reaction ``k``,
    ``reactant_keys`` lists the *distinct* reactant complexes, and
    ``reactant_of[k]`` indexes into it.
    """
    nu_in = network.reactant_matrix.astype(float)
    S = network.stoichiometry_matrix.astype(float)
    d, K = nu_in.shape
    zetas = [S[:, k] for k in range(K)]
    keys: list = []
    index: dict = {}
    reactant_of = []
    for k in range(K):
        key = tuple(int(x) for x in nu_in[:, k])
        if key not in index:
            index[key] = len(keys)
            keys.append(np.array(key, dtype=float))
        reactant_of.append(index[key])
    return d, K, zetas, keys, reactant_of


def _orthonormal_basis(vectors, d, tol):
    """Orthonormal basis (as a ``(d, r)`` array) of ``span(vectors)``."""
    if not vectors:
        return np.zeros((d, 0))
    A = np.array(vectors, dtype=float).T
    u, sv, _ = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(sv > tol * max(1.0, sv[0] if sv.size else 1.0)))
    return u[:, :r]


def _zero_set_flats(zetas, d, tol, max_flats=4000):
    """Enumerate the *flats* of the vector arrangement ``{zeta_k}``.

    A flat is a set ``Z`` that arises as ``{k : <w, zeta_k> = 0}`` for
    some ``w``; equivalently ``Z`` is the set of reactions whose vector
    lies in ``span{zeta_j : j in Z}``. Enumerating flats (rather than
    all ``2^K`` subsets) is what makes the exact endotactic test
    tractable, because whether a reaction is *w-essential* depends on
    ``w`` only through this zero set.

    Returns a list of ``(frozenset(Z), basis)`` pairs, or ``None`` if
    the enumeration exceeds ``max_flats``.
    """
    def closure(basis):
        idx = []
        for i, z in enumerate(zetas):
            nz = np.linalg.norm(z)
            if nz <= tol:
                idx.append(i)
                continue
            r = z - basis @ (basis.T @ z) if basis.shape[1] else z
            if np.linalg.norm(r) <= tol * nz:
                idx.append(i)
        return frozenset(idx)

    start_basis = np.zeros((d, 0))
    start = closure(start_basis)
    flats = {start: start_basis}
    frontier = [start]
    while frontier:
        Z = frontier.pop()
        basis = flats[Z]
        if basis.shape[1] >= d:
            continue
        for j in range(len(zetas)):
            if j in Z:
                continue
            new_basis = _orthonormal_basis(
                [zetas[i] for i in Z if np.linalg.norm(zetas[i]) > tol]
                + [zetas[j]], d, tol)
            Z2 = closure(new_basis)
            if Z2 not in flats:
                if len(flats) >= max_flats:
                    return None
                flats[Z2] = new_basis
                frontier.append(Z2)
    return list(flats.items())


def is_endotactic(network: ReactionNetwork, tol: float = 1e-9) -> bool | None:
    """Test the endotactic property (Gopalkrishnan-Miller-Shiu 2014).

    A reaction ``y -> y'`` is **w-essential** when ``<w, y' - y> != 0``.
    The network is *endotactic* iff for every ``w in R^d`` and every
    w-essential reaction ``y -> y'`` whose reactant ``y`` maximises
    ``<w, .>`` **over the reactant complexes of the w-essential
    reactions only**, one has ``<w, y' - y> < 0``.

    Two points are easy to get wrong and are handled explicitly here:

    * the maximum is taken over *w-essential* reactant complexes, not
      over all reactant complexes -- maximising over the larger set adds
      constraints, finds fewer violating ``w``, and yields false
      ``True`` verdicts;
    * a network with a single reactant complex is **not** automatically
      endotactic (``0 -> A`` and ``A -> 2A`` are both non-endotactic).

    The test is exact. Whether a reaction is w-essential depends on
    ``w`` only through the zero set ``Z = {k : <w, zeta_k> = 0}``, and
    the realisable zero sets are the flats of the arrangement
    ``{zeta_k}``. For each flat ``Z`` and each reaction ``k`` outside
    it we solve the linear feasibility problem

        <w, zeta_j> = 0   (j in Z),
        <w, zeta_k> >= 1,
        <w, y_j - y_k> <= 0   (j not in Z),

    whose solutions are exactly the violating directions. Feasibility
    for any ``(Z, k)`` refutes endotacticity; infeasibility for all of
    them certifies it.

    Returns ``True``, ``False``, or ``None`` when the enumeration budget
    is exhausted or the LP solver fails (never a false ``True``).
    """
    if not network.is_mass_action:
        return None
    d, K, zetas, keys, reactant_of = _endotactic_data(network)
    if K == 0:
        return True
    flats = _zero_set_flats(zetas, d, tol)
    if flats is None:
        return None

    from scipy.optimize import linprog
    budget = _ENDOTACTIC_LP_BUDGET
    for Z, _basis in flats:
        outside = [k for k in range(K) if k not in Z]
        if not outside:
            continue
        A_eq = np.array([zetas[j] for j in sorted(Z)]) if Z else None
        b_eq = np.zeros(len(Z)) if Z else None
        for k in outside:
            y_k = keys[reactant_of[k]]
            rows = [-zetas[k]]                    # <w, zeta_k> >= 1
            b_ub = [-1.0]
            for j in outside:
                diff = keys[reactant_of[j]] - y_k
                if np.any(diff):
                    rows.append(diff)             # <w, y_j - y_k> <= 0
                    b_ub.append(0.0)
            budget -= 1
            if budget < 0:
                return None
            res = linprog(c=np.zeros(d), A_ub=np.array(rows),
                          b_ub=np.array(b_ub), A_eq=A_eq, b_eq=b_eq,
                          bounds=[(None, None)] * d, method="highs")
            if res.status == 0:
                return False                      # violating w exists
            if res.status not in (0, 2):
                return None
    return True


def is_strongly_endotactic(network: ReactionNetwork,
                           tol: float = 1e-7) -> bool | None:
    """Strongly endotactic (Gopalkrishnan-Miller-Shiu 2014).

    The network is *strongly endotactic* iff it is endotactic and, for
    every ``w`` that is **not orthogonal to the stoichiometric
    subspace** (equivalently, for which at least one reaction is
    w-essential), there is a reaction ``y -> y'`` with

    * ``<w, y' - y> < 0``, and
    * ``<w, y> >= <w, y~>`` for **every** reactant complex ``y~`` of the
      network, essential or not.

    Note the asymmetry with :func:`is_endotactic`: here the maximum runs
    over *all* reactant complexes, and ties at the maximum are allowed.

    The test is exact for networks small enough to enumerate the faces
    of the reactant polytope. Negating the definition, the network fails
    to be strongly endotactic iff there is a ``w`` with some essential
    reaction such that every reaction whose reactant attains the maximum
    has ``<w, y' - y> >= 0``. The set of maximisers is a face ``F`` of
    the convex hull of the reactant complexes, so we enumerate candidate
    ``F`` and solve, for each, a linear program that maximises the
    strictness margin ``t``:

        <w, y_b - y_a> = 0        (b in F),
        <w, y_b - y_a> <= -t      (b not in F),
        <w, zeta_k> >= 0          (reactant of k in F),
        s * <w, zeta_{k0}> >= t   (k0 essential, s = +-1),
        -1 <= w <= 1,  t >= 0.

    A solution with ``t > 0`` is a genuine witness. If the enumeration
    would exceed the LP budget the function returns ``None`` rather than
    guessing.

    Returns ``True``, ``False``, or ``None`` (never a false ``True``).
    """
    endo = is_endotactic(network, tol=1e-9)
    if endo is not True:
        return endo                    # False stays False, None stays None
    d, K, zetas, keys, reactant_of = _endotactic_data(network)
    if K == 0:
        return True
    m = len(keys)
    rxns_of_complex = [[k for k in range(K) if reactant_of[k] == a]
                       for a in range(m)]
    if (2 ** m) * 2 * K > _ENDOTACTIC_LP_BUDGET:
        return None                    # enumeration too large; undetermined

    from scipy.optimize import linprog
    # Variables: w (d), then t. Maximise t  ->  minimise -t.
    c = np.zeros(d + 1)
    c[d] = -1.0
    bounds = [(-1.0, 1.0)] * d + [(0.0, 1.0)]
    for mask in range(1, 2 ** m):
        F = [a for a in range(m) if mask >> a & 1]
        a0 = F[0]
        y_a = keys[a0]
        A_eq = [np.concatenate([keys[b] - y_a, [0.0]]) for b in F[1:]]
        rows = [np.concatenate([keys[b] - y_a, [1.0]])   # <= -t  ->  +t <= 0
                for b in range(m) if b not in F]
        b_ub = [0.0] * len(rows)
        for a in F:
            for k in rxns_of_complex[a]:
                rows.append(np.concatenate([-zetas[k], [0.0]]))
                b_ub.append(0.0)
        base_rows, base_b = list(rows), list(b_ub)
        for k0 in range(K):
            for s in (+1.0, -1.0):
                # s * <w, zeta_k0> >= t   ->   -s*zeta_k0 . w + t <= 0
                r = np.concatenate([-s * zetas[k0], [1.0]])
                res = linprog(
                    c=c, A_ub=np.array(base_rows + [r]),
                    b_ub=np.array(base_b + [0.0]),
                    A_eq=np.array(A_eq) if A_eq else None,
                    b_eq=np.zeros(len(A_eq)) if A_eq else None,
                    bounds=bounds, method="highs")
                if res.status == 0 and res.x[d] > tol:
                    return False       # genuine witness w
                if res.status not in (0, 2, 3):
                    return None
    return True


# ===========================================================================
# Full report
# ===========================================================================


def deficiency_report(network: ReactionNetwork) -> DeficiencyReport:
    """Compute the full structural / deficiency report.

    Returns a :class:`DeficiencyReport` with predicates, per-linkage-
    class deficiencies, complex- and detailed-balance verdicts,
    endotactic classification, and the DZT / DOT verdicts.
    """
    struct = crn_structure(network)
    wr = struct.weakly_reversible
    rev = is_reversible(network)
    cons = is_consistent(network)
    lc_def = linkage_class_deficiencies(network)

    # Complex balance.
    structural_cb = struct.deficiency == 0 and wr
    algebraic_cb = None
    cert = None
    detail = ""
    if structural_cb:
        algebraic_cb = True
        cert = complex_balance_certificate(network)
        detail = "guaranteed by Horn-Jackson DZT (delta=0 and WR)."
    else:
        algebraic_cb, _c, cert, detail = _complex_balance_solve(
            network, struct)

    # Detailed balance.
    db_ok = None
    db_detail = ""
    violations = []
    if not rev:
        db_ok = False
        db_detail = "network is not reversible; detailed balance is impossible."
    else:
        db_ok, violations = is_detailed_balanced(network)
        db_detail = ("Wegscheider conditions hold around every cycle."
                     if db_ok else
                     "Wegscheider conditions fail on one or more cycles.")

    # Endotactic.
    endo = is_endotactic(network)
    if endo is True:
        strong_endo = is_strongly_endotactic(network)
    elif endo is False:
        strong_endo = False
    else:
        strong_endo = None        # inconclusive endotactic -> inconclusive

    return DeficiencyReport(
        structure=struct,
        weakly_reversible=wr,
        reversible=rev,
        consistent=cons,
        linkage_class_deficiencies=lc_def,
        structurally_complex_balanced=structural_cb,
        algebraically_complex_balanced=algebraic_cb,
        complex_balance_certificate=cert,
        complex_balance_detail=detail,
        detailed_balanced=db_ok,
        detailed_balance_detail=db_detail,
        wegscheider_violations=violations,
        endotactic=endo,
        strongly_endotactic=strong_endo,
        deficiency_zero_verdict=struct.deficiency_zero_verdict,
        deficiency_one_verdict=struct.deficiency_one_verdict,
    )


# ===========================================================================
# Reaction-graph plot
# ===========================================================================


def plot_reaction_graph(
    network: ReactionNetwork,
    ax=None,
    figsize=(8, 6),
    colour_by: str = "scc",
    title: str | None = None,
    layout: str = "spring",
    seed: int = 0,
):
    """Plot the reaction graph: vertices = complexes, edges = reactions.

    Vertices are coloured by strong linkage class (``"scc"``) or
    linkage class (``"linkage"``). Edges are coloured by reaction
    index. Returns the matplotlib ``Axes``.

    Requires matplotlib; networkx is used when available for prettier
    layouts but is not required (a circular layout is the fallback).
    """
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except Exception as e:                               # pragma: no cover
        raise ImportError(
            "plot_reaction_graph requires matplotlib. Install with "
            "`pip install matplotlib`.") from e

    struct = crn_structure(network)
    n = struct.n
    labels = struct.complex_labels
    pairs = struct.reactions_as_complex_pairs

    # Choose vertex colours.
    if colour_by == "scc":
        groups = struct.strong_linkage_classes
    elif colour_by == "linkage":
        groups = struct.linkage_classes
    else:
        raise ValueError(f"colour_by must be 'scc' or 'linkage'.")
    group_of = [0] * n
    for gi, g in enumerate(groups):
        for v in g:
            group_of[v] = gi
    # ``matplotlib.cm.get_cmap`` was removed in Matplotlib 3.9.
    colours = matplotlib.colormaps["tab10"](
        np.linspace(0, 1, max(10, len(groups))))

    # Layout: try networkx spring; fall back to circular.
    pos = None
    try:
        import networkx as nx
        G = nx.DiGraph()
        for v in range(n):
            G.add_node(v)
        for (a, b) in pairs:
            G.add_edge(a, b)
        if layout == "spring":
            pos = nx.spring_layout(G, seed=seed)
        elif layout == "circular":
            pos = nx.circular_layout(G)
        elif layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        else:
            pos = nx.spring_layout(G, seed=seed)
    except Exception:
        # Circular fallback.
        theta = 2 * np.pi * np.arange(n) / max(n, 1)
        pos = {v: (np.cos(theta[v]), np.sin(theta[v])) for v in range(n)}

    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure

    # Draw edges. We bundle parallel edges by offsetting them slightly,
    # and use arrows.
    pair_count: dict = {}
    for (a, b) in pairs:
        pair_count[(a, b)] = pair_count.get((a, b), 0) + 1
    drawn_edges: dict = {}
    for k, (a, b) in enumerate(pairs):
        xa, ya = pos[a]
        xb, yb = pos[b]
        # Bend by amount depending on whether the reverse edge exists.
        rad = 0.15 if (b, a) in pair_count and a != b else 0.0
        # Self-loops:
        if a == b:
            ax.annotate("", xy=(xa, ya + 0.06), xytext=(xa + 0.08, ya + 0.04),
                        arrowprops=dict(arrowstyle="->", color="0.4",
                                        connectionstyle="arc3,rad=0.6"))
            continue
        ax.annotate(
            "", xy=(xb, yb), xytext=(xa, ya),
            arrowprops=dict(arrowstyle="-|>", color="0.4",
                            connectionstyle=f"arc3,rad={rad}",
                            lw=1.4, shrinkA=12, shrinkB=12),
        )

    # Draw vertices.
    for v in range(n):
        x, y = pos[v]
        c = colours[group_of[v] % len(colours)]
        ax.scatter([x], [y], s=520, color=c, edgecolor="black",
                   linewidth=1.0, zorder=3)
        ax.text(x, y, labels[v], ha="center", va="center", fontsize=9,
                fontweight="bold", zorder=4)

    ax.set_aspect("equal")
    ax.set_axis_off()
    if title is None:
        title = (f"Reaction graph (n={n}, ell={struct.ell}, "
                 f"s={struct.s}, delta={struct.deficiency})")
    ax.set_title(title)
    fig.tight_layout()
    return ax
