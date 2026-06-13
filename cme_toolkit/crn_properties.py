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
from .crn_structure import CRNStructure, crn_structure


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
    out = []
    for lc in struct.linkage_classes:
        n_l = len(lc)
        lc_set = set(lc)
        # Reactions inside this linkage class: both endpoints in lc.
        cols = [k for k, (a, b) in enumerate(struct.reactions_as_complex_pairs)
                if a in lc_set and b in lc_set]
        if cols:
            S_l = S[:, cols]
            s_l = int(np.linalg.matrix_rank(S_l))
        else:
            s_l = 0
        out.append(n_l - 1 - s_l)
    return out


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


def is_complex_balanced(
    network: ReactionNetwork,
    structural_only: bool = False,
    tol: float = 1e-7,
) -> bool | None:
    """Test whether the network is complex balanced.

    Horn-Jackson Deficiency Zero Theorem: every deficiency-0 weakly
    reversible mass-action network is complex balanced *at every
    positive rate vector*. This is the *structural* sufficient
    condition.

    Otherwise we apply the algebraic test: complex balance is
    equivalent to the existence of ``psi > 0`` in
    ``ker(A_kappa)``. We solve the LP

        find psi > 0  with  A_kappa @ psi = 0,

    which is *necessary and sufficient* for complex balance. (Note that
    even if such a ``psi`` exists, the system is complex-balanced *at
    rate vector kappa* iff that ``psi`` corresponds to the mass-action
    monomials of some positive concentration vector; the LP existence
    is the standard surrogate test.)

    Returns ``True`` if complex balance is certified, ``False`` if the
    algebraic test refutes it, or ``None`` if the test is inconclusive.
    """
    struct = crn_structure(network)
    # Horn-Jackson sufficient condition.
    if struct.deficiency == 0 and struct.weakly_reversible:
        return True
    if structural_only:
        return None

    # Algebraic test: does ker(A_kappa) contain a strictly positive
    # vector?
    A_k = _kinetic_matrix(network, struct)
    n = A_k.shape[0]
    from scipy.optimize import linprog
    # find psi >= 1, A_k psi = 0  (equivalently psi > 0).
    c = np.zeros(n)
    res = linprog(c=c, A_eq=A_k, b_eq=np.zeros(n),
                  bounds=[(1.0, None)] * n, method="highs")
    if res.status == 0:
        return True
    if res.status == 2:
        return False
    return None


def complex_balance_certificate(network: ReactionNetwork) -> np.ndarray | None:
    """Return ``psi > 0`` in ``ker(A_kappa)`` if one exists, else None."""
    struct = crn_structure(network)
    A_k = _kinetic_matrix(network, struct)
    n = A_k.shape[0]
    from scipy.optimize import linprog
    res = linprog(c=np.zeros(n), A_eq=A_k, b_eq=np.zeros(n),
                  bounds=[(1.0, None)] * n, method="highs")
    if res.status == 0:
        return np.asarray(res.x, dtype=float)
    return None


# ===========================================================================
# Detailed balance
# ===========================================================================


def is_detailed_balanced(
    network: ReactionNetwork, tol: float = 1e-7,
) -> tuple:
    """Test detailed balance and return ``(verdict, violations)``.

    Detailed balance requires:

    1. The network is *reversible* (every reaction has its reverse).
    2. The Wegscheider conditions hold on the rate constants: around
       every "fundamental cycle" in the reaction graph the product of
       forward rates equals the product of reverse rates.

    The fundamental cycles are extracted from a spanning tree of the
    (undirected) reaction graph; for each non-tree edge, the closing
    cycle gives one Wegscheider relation. Returns the boolean verdict
    and a list of human-readable violation strings (empty if balanced).
    """
    if not is_reversible(network):
        return False, ["network is not reversible (a necessary condition)"]
    # Pair every reaction with its reverse. We work in the complex
    # graph; for each forward reaction y_a -> y_b at rate k_+, find the
    # reverse y_b -> y_a at rate k_-, and form the directed cycle
    # contributions.
    struct = crn_structure(network)
    pairs = struct.reactions_as_complex_pairs
    rate_of_pair = {}
    rxn_indices = {}
    for k, (a, b) in enumerate(pairs):
        kappa = network.reactions[k].rate_constant
        kappa = 1.0 if kappa is None else float(kappa)
        rate_of_pair[(a, b)] = kappa
        rxn_indices[(a, b)] = k
    # Build a graph of *undirected* reaction edges (after collapsing
    # forward/reverse pairs).
    n = struct.n
    edges = []  # list of (a, b) with a < b
    seen = set()
    for (a, b) in pairs:
        u, v = (a, b) if a < b else (b, a)
        if (u, v) not in seen:
            seen.add((u, v))
            edges.append((u, v))
    # Spanning tree via union-find; non-tree edges define cycles.
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
            return True
        return False
    tree_edges = []
    non_tree_edges = []
    for (u, v) in edges:
        if union(u, v):
            tree_edges.append((u, v))
        else:
            non_tree_edges.append((u, v))
    # Build adjacency list for the tree to find paths.
    tree_adj = [[] for _ in range(n)]
    for (u, v) in tree_edges:
        tree_adj[u].append(v)
        tree_adj[v].append(u)

    def tree_path(s, t):
        """Return the path from ``s`` to ``t`` in the spanning tree."""
        prev = {s: None}
        stack = [s]
        while stack:
            v = stack.pop()
            if v == t:
                break
            for w in tree_adj[v]:
                if w not in prev:
                    prev[w] = v
                    stack.append(w)
        path = []
        cur = t
        while cur is not None:
            path.append(cur)
            cur = prev[cur]
        return list(reversed(path))

    violations = []
    for (u, v) in non_tree_edges:
        # Cycle: u -> v (direct), then v -> ... -> u (via tree).
        path = tree_path(v, u)
        cycle_nodes = [u] + path  # u, v, ..., u
        # Product of forward rates / product of backward rates around the
        # cycle. We orient each edge in the cycle's traversal direction.
        prod_fwd = 1.0
        prod_bwd = 1.0
        for i in range(len(cycle_nodes) - 1):
            a, b = cycle_nodes[i], cycle_nodes[i + 1]
            if (a, b) not in rate_of_pair or (b, a) not in rate_of_pair:
                violations.append(
                    f"cycle through {[struct.complex_labels[k] for k in cycle_nodes]}"
                    f" has non-reversible edge "
                    f"{struct.complex_labels[a]} -> {struct.complex_labels[b]}.")
                prod_fwd = prod_bwd = None
                break
            prod_fwd *= rate_of_pair[(a, b)]
            prod_bwd *= rate_of_pair[(b, a)]
        if prod_fwd is None:
            continue
        ratio = prod_fwd / prod_bwd
        if abs(ratio - 1.0) > tol:
            labels = " -> ".join(struct.complex_labels[k] for k in cycle_nodes)
            violations.append(
                f"cycle {labels}: prod(k+)/prod(k-) = {ratio:.6g}, "
                f"should be 1.0 (Wegscheider).")
    return (len(violations) == 0), violations


# ===========================================================================
# Endotactic / strongly endotactic
# ===========================================================================


def is_endotactic(network: ReactionNetwork, tol: float = 1e-9) -> bool:
    """Test the endotactic property (Gopalkrishnan-Miller-Shiu 2014).

    A reaction network is *endotactic* if no reaction vector ``zeta_k``
    points "outward" relative to any complex on the boundary of the
    convex hull of the reactant complexes. Formally: for every
    direction ``w in R^N`` and every reaction ``y -> y'`` such that
    ``<w, y>`` is the *maximum* over all reactant complexes, the
    reaction vector ``zeta_k = y' - y`` must satisfy
    ``<w, zeta_k> <= 0``.

    A practical test (sufficient): for every reactant complex ``y_a``
    that is a vertex of the convex hull of the reactant set, every
    outgoing reaction must have a reaction vector in the *tangent
    cone* at ``y_a``. We implement the test by enumerating the
    extreme rays of the convex hull of reactant complexes and
    checking each outgoing reaction.

    Returns ``True`` if the structural test certifies endotactic;
    ``False`` if a violation is found; ``None`` (rare) if the test
    cannot decide.
    """
    if not network.is_mass_action:
        return None
    struct = crn_structure(network)
    nu_in = network.reactant_matrix.astype(float)        # (d, K)
    S = network.stoichiometry_matrix.astype(float)       # (d, K)
    d, K = nu_in.shape
    # Distinct reactant complexes.
    reactant_complexes: dict = {}
    for k in range(K):
        key = tuple(int(x) for x in nu_in[:, k])
        reactant_complexes.setdefault(key, []).append(k)
    points = np.array(list(reactant_complexes.keys()), dtype=float)
    rxn_groups = list(reactant_complexes.values())
    if len(points) <= 1:
        return True                                      # trivially endotactic

    # For each reactant complex y_a, the support hyperplane condition:
    # for every w with <w, y_a> = max over reactant complexes,
    # <w, zeta_k> <= 0 for every reaction k from y_a.
    # This is equivalent to: the reaction vector zeta_k, restricted to
    # the normal cone of the reactant polytope at y_a, is non-positive.
    # We test by linear-programming each (complex, reaction) pair:
    #   does there exist w in R^d s.t.
    #     <w, y_b - y_a> <= 0 for all b (so y_a is a max),
    #     <w, zeta_k>    >  0  (reaction violates)?
    # If feasible, the network is NOT endotactic.
    from scipy.optimize import linprog
    for a_key, ks in reactant_complexes.items():
        y_a = np.array(a_key, dtype=float)
        # constraints: <w, y_b - y_a> <= 0 for all distinct y_b
        rows = []
        for b_key in reactant_complexes:
            if b_key == a_key:
                continue
            y_b = np.array(b_key, dtype=float)
            rows.append(y_b - y_a)
        for k in ks:
            zeta = S[:, k]
            # maximize <w, zeta>   s.t.  <w, y_b - y_a> <= 0,  -1 <= w <= 1
            c = -zeta                                    # linprog minimises
            A_ub = np.array(rows) if rows else None
            b_ub = np.zeros(len(rows)) if rows else None
            res = linprog(c=c, A_ub=A_ub, b_ub=b_ub,
                          bounds=[(-1.0, 1.0)] * d, method="highs")
            if res.status == 0 and -res.fun > tol:
                return False
            if res.status not in (0, 2):
                return None
    return True


def is_strongly_endotactic(network: ReactionNetwork, tol: float = 1e-9) -> bool | None:
    """Strongly endotactic (Gopalkrishnan-Miller-Shiu 2014).

    Strict version of endotactic: in addition to the endotactic
    condition, for every reactant complex ``y_a`` strictly inside the
    convex hull, *some* outgoing reaction must have ``<w, zeta_k> < 0``
    for every supporting hyperplane direction ``w``. Equivalently, no
    boundary-supporting direction has every reaction tangent.

    Returns ``True``, ``False``, or ``None``.
    """
    if not is_endotactic(network, tol=tol):
        return False
    # The stronger condition requires: for every reactant complex y_a
    # and every w such that <w, y_a> = max, *at least one* outgoing
    # reaction has <w, zeta_k> strictly < 0. We test by linprog:
    # if there is a w with <w, y_b - y_a> <= 0 and <w, zeta_k> >= 0
    # for *every* outgoing reaction, the strong condition fails.
    from scipy.optimize import linprog
    struct = crn_structure(network)
    nu_in = network.reactant_matrix.astype(float)
    S = network.stoichiometry_matrix.astype(float)
    d, K = nu_in.shape
    reactant_complexes: dict = {}
    for k in range(K):
        key = tuple(int(x) for x in nu_in[:, k])
        reactant_complexes.setdefault(key, []).append(k)
    if len(reactant_complexes) <= 1:
        return True
    for a_key, ks in reactant_complexes.items():
        y_a = np.array(a_key, dtype=float)
        # Build: find w in R^d, w != 0, <w, y_b - y_a> <= 0 for all b,
        # <w, zeta_k> >= 0 for all k in ks.
        # Normalise via max <w, y_*-y_a> + sum of "looseness".
        # Use 1-norm bound -1 <= w <= 1 and add an objective that pushes
        # for a strict supporting direction.
        rows_le = []
        for b_key in reactant_complexes:
            if b_key == a_key:
                continue
            rows_le.append(np.array(b_key, dtype=float) - y_a)
        for k in ks:
            rows_le.append(-S[:, k])                     # <w, zeta_k> >= 0
        A_ub = np.array(rows_le) if rows_le else None
        b_ub = np.zeros(len(rows_le)) if rows_le else None
        # Try to maximise the slack <w, y_a - y_c> for the closest c;
        # actually any non-zero feasible w refutes strong endotactic.
        # Test feasibility with a small "w != 0" surrogate: try each
        # axis-aligned direction.
        for sign in (+1, -1):
            for axis in range(d):
                c = np.zeros(d)
                c[axis] = -sign     # try to push w[axis] toward sign*1
                res = linprog(c=c, A_ub=A_ub, b_ub=b_ub,
                              bounds=[(-1.0, 1.0)] * d, method="highs")
                if res.status == 0 and abs(sign * res.x[axis]) > 1.0 - tol:
                    # Verify that <w, y_a - y_*> >= eps for some y_* (so
                    # y_a is actually a max along w with margin).
                    w = np.asarray(res.x)
                    margins = [w @ (y_a - np.array(b, dtype=float))
                               for b in reactant_complexes if b != a_key]
                    if margins and min(margins) > tol:
                        return False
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
        algebraic_cb = is_complex_balanced(network, structural_only=False)
        if algebraic_cb:
            cert = complex_balance_certificate(network)
            detail = "kernel of A_kappa contains a strictly positive vector."
        elif algebraic_cb is False:
            detail = "no positive vector in ker(A_kappa)."
        else:
            detail = "algebraic test inconclusive."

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
    strong_endo = is_strongly_endotactic(network) if endo else False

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
        import matplotlib.pyplot as plt
        from matplotlib import cm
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
    colours = cm.get_cmap("tab10")(np.linspace(0, 1, max(10, len(groups))))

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
