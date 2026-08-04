"""
Absolute Concentration Robustness (ACR) detection and integrator
construction.

A mass-action system has *absolute concentration robustness* (ACR) in
species ``S`` if it admits a positive steady state and the
concentration of ``S`` is the same at every positive steady state.

This module implements:

* The Shinar-Feinberg test (2010): for a deficiency-1 network admitting
  a positive steady state, if two non-terminal complexes differ only in
  species ``S``, then ``S`` is ACR. All three hypotheses are checked --
  in particular the existence of a positive steady state is verified
  numerically rather than assumed.
* The Cappelletti-Gupta-Khammash (2020) integrator construction: for an
  ACR system satisfying the deficiency-1 hypothesis, an explicit linear
  *constrained integrator* ``phi(x) = <b, x>`` whose time derivative is
  proportional to ``x_S^p - q^p`` (the ACR deviation), recovered by
  solving a small linear system over the complex/Laplacian matrices.

``check_kms_structural_acr`` is retained as an inert, deprecated stub:
the "graph + conservation" criterion it used to implement was unsound
(a conserved species is the *opposite* of an ACR species) and was
misattributed. See its docstring.

References
----------
* Shinar and Feinberg (2010), Structural sources of robustness in
  biochemical reaction networks, Science 327:1389-1391.
* Cappelletti, Gupta and Khammash (2020), A hidden integral structure
  endows ACR systems with resilience to dynamical concentration
  disturbances, J. R. Soc. Interface 17:20200437.
* Karp, Perez Millan, Dasgupta, Dickenstein and Shiu (2012),
  Complex-linear invariants of biochemical networks, J. Theor. Biol.
  311:130-138.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .network import ReactionNetwork
from .crn_structure import CRNStructure, crn_structure


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class ACRResult:
    """Outcome of an ACR analysis.

    Attributes
    ----------
    is_acr : bool or None
        True if ACR is certified by the sufficient test; None if
        inconclusive.
    acr_species : list of str
        Species certified to have ACR.
    method : str
        Which test established the result.
    differing_complex_pairs : list of (int, int, int)
        For each ACR species, the pair of non-terminal complexes
        ``(i, j, species_index)`` that establishes ACR via the
        Shinar-Feinberg theorem.
    structure : CRNStructure
        The computed CRN structure (always provided).
    detail : str
        Human-readable explanation.
    conditional_on : str
        Non-empty when the verdict rests on a hypothesis that was *not*
        verified. In that case ``is_acr`` is ``None``, never ``True``.
    steady_state : ndarray or None
        The positive steady state used to discharge the Shinar-Feinberg
        existence hypothesis, when one was found.
    """
    is_acr: bool | None
    acr_species: list = field(default_factory=list)
    method: str = ""
    differing_complex_pairs: list = field(default_factory=list)
    structure: CRNStructure | None = None
    detail: str = ""
    conditional_on: str = ""
    steady_state: np.ndarray | None = None

    def summary(self) -> str:
        lines = ["ACR analysis",
                 "=" * 16,
                 f"  ACR certified : {self.is_acr}"]
        if self.acr_species:
            lines.append(f"  ACR species   : {self.acr_species}")
        if self.method:
            lines.append(f"  method        : {self.method}")
        if self.conditional_on:
            lines.append(f"  conditional on: {self.conditional_on}")
        if self.differing_complex_pairs and self.structure is not None:
            pairs = []
            for (i, j, _) in self.differing_complex_pairs:
                pairs.append(f"({self.structure.complex_labels[i]}, "
                             f"{self.structure.complex_labels[j]})")
            lines.append(f"  complex pairs : {pairs}")
        if self.detail:
            lines.append(f"  {self.detail}")
        return "\n".join(lines)


@dataclass
class ACRIntegrator:
    """Linear constrained integrator for an ACR species
    (Cappelletti-Gupta-Khammash 2020).

    Attributes
    ----------
    species : str
        The ACR species.
    species_index : int
    coefficients : ndarray (d,)
        The vector ``b`` such that ``phi(x) = <b, x>`` and
        ``d/dt phi(x(t)) = L(x(t)) * (x_S(t)^p - q^p)``,
        where ``p = (y_j - y_i)_S`` is the integer difference between
        the two non-terminal complexes that establish ACR.
    acr_value_expression : str
        Symbolic expression for the ACR value ``q`` in terms of the
        rate constants.
    complex_i_index : int
    complex_j_index : int
    detail : str
    """
    species: str
    species_index: int
    coefficients: np.ndarray
    acr_value_expression: str = ""
    complex_i_index: int = -1
    complex_j_index: int = -1
    detail: str = ""

    def summary(self) -> str:
        cs = ", ".join(f"{c:+.3g}" for c in self.coefficients)
        return ("\n".join([
            "Constrained integrator (Cappelletti-Gupta-Khammash 2020)",
            "=" * 56,
            f"  ACR species   : {self.species}",
            f"  phi(x)        : <b, x> with b = [{cs}]",
            f"  ACR value q   : {self.acr_value_expression or '(symbolic)'}",
            f"  {self.detail}",
        ]))


# ---------------------------------------------------------------------------
# Shinar-Feinberg test
# ---------------------------------------------------------------------------


def _nonterminal_pairs_differing_in_one_species(struct: CRNStructure):
    """Find all pairs of non-terminal complexes that differ in exactly
    one species, and report the index of that species for each pair.

    Returns a list of ``(i, j, species_index)`` triples with ``i < j``.
    """
    nonterm = sorted(struct.nonterminal_complex_indices)
    out = []
    for i, j in combinations(nonterm, 2):
        diff = np.array(struct.complexes[j]) - np.array(struct.complexes[i])
        nz = np.nonzero(diff)[0]
        if len(nz) == 1:
            out.append((i, j, int(nz[0])))
    return out


def _mass_action_flux(network: ReactionNetwork):
    """Return ``v(x)``, the deterministic mass-action flux vector."""
    nu_in = network.reactant_matrix.astype(float)          # (d, K)
    rates = np.array([1.0 if r.rate_constant is None else float(r.rate_constant)
                      for r in network.reactions], dtype=float)

    def flux(x):
        return rates * np.prod(np.power(x[:, None], nu_in), axis=0)
    return flux


def find_positive_steady_state(
    network: ReactionNetwork,
    n_starts: int = 40,
    seed: int = 0,
    tol: float = 1e-8,
) -> np.ndarray | None:
    """Search for a positive steady state ``x > 0`` with ``S v(x) = 0``.

    The Shinar-Feinberg theorem assumes the mass-action system admits a
    positive steady state; the conclusion is false without it. This
    routine discharges that hypothesis numerically by minimising
    ``||S v(x)||`` over ``x = exp(z)`` from many random starts.

    Acceptance uses the *relative* residual ``||S v(x)|| / max_k v_k(x)``
    so that the trivial degeneration ``x -> 0`` (where every flux, and
    hence the residual, vanishes) is not mistaken for a steady state.

    Returns the witness ``x`` or ``None`` if no positive steady state was
    found. A ``None`` result is numerical evidence of non-existence, not
    a proof, so callers must treat it as "not certified" rather than as
    "no ACR".
    """
    if not network.is_mass_action:
        return None
    from scipy.optimize import least_squares
    S = network.stoichiometry_matrix.astype(float)
    d = network.num_species
    flux = _mass_action_flux(network)
    if S.size == 0:
        return None

    def resid(z):
        return S @ flux(np.exp(z))

    rng = np.random.default_rng(seed)
    for trial in range(n_starts):
        z0 = np.zeros(d) if trial == 0 else rng.uniform(-4.0, 4.0, size=d)
        try:
            sol = least_squares(resid, z0, bounds=(-9.0, 9.0), xtol=1e-14,
                                ftol=1e-14, gtol=1e-14)
        except Exception:                                  # pragma: no cover
            continue
        x = np.exp(sol.x)
        v = flux(x)
        scale = float(np.max(np.abs(v)))
        if scale <= 0:
            continue
        if float(np.max(np.abs(S @ v))) / scale <= tol:
            return x
    return None


def check_shinar_feinberg_acr(network: ReactionNetwork) -> ACRResult:
    """Test ACR via the Shinar-Feinberg theorem (deficiency 1).

    The theorem (Shinar and Feinberg 2010) has **three** hypotheses: the
    network has deficiency 1, it *admits a positive steady state*, and
    two non-terminal complexes differ in exactly one species ``S``. All
    three are checked here. The existence hypothesis is genuinely load
    bearing, not a formality: for ``A + B -> 2B``, ``B -> A``,
    ``B -> 0`` the graph condition holds and the deficiency is 1, yet
    the outflow ``B -> 0`` prevents any positive steady state and
    ``A(inf)`` depends on the initial condition, so ACR fails.

    Existence is discharged numerically by
    :func:`find_positive_steady_state`. When no positive steady state is
    found the result is ``is_acr=None`` with ``conditional_on`` set --
    the theorem is simply not applicable, and no positive certificate is
    issued on an unverified hypothesis.
    """
    struct = crn_structure(network)
    if struct.deficiency != 1:
        return ACRResult(
            is_acr=None, structure=struct,
            method="Shinar-Feinberg (2010)",
            detail=f"deficiency is {struct.deficiency}, not 1; "
                   "Shinar-Feinberg theorem does not apply.")
    pairs = _nonterminal_pairs_differing_in_one_species(struct)
    if not pairs:
        return ACRResult(
            is_acr=None, structure=struct,
            method="Shinar-Feinberg (2010)",
            detail="no non-terminal complex pair differs in exactly one "
                   "species; Shinar-Feinberg theorem does not certify ACR.")
    species_indices = sorted({k for (_, _, k) in pairs})
    acr_species = [network.species[k] for k in species_indices]

    x_ss = find_positive_steady_state(network)
    if x_ss is None:
        return ACRResult(
            is_acr=None, acr_species=[],
            method="Shinar-Feinberg (2010), deficiency 1 theorem",
            differing_complex_pairs=pairs, structure=struct,
            conditional_on="existence of a positive steady state",
            detail="deficiency 1 and the non-terminal complex pair "
                   f"condition hold for {acr_species}, but no positive "
                   "steady state was found, so the Shinar-Feinberg "
                   "hypothesis is unmet and ACR is NOT certified.")
    return ACRResult(
        is_acr=True, acr_species=acr_species,
        method="Shinar-Feinberg (2010), deficiency 1 theorem",
        differing_complex_pairs=pairs, structure=struct,
        steady_state=x_ss,
        detail="deficiency 1, a positive steady state exists (witness "
               f"x = {np.array2string(x_ss, precision=4)}), and a "
               "non-terminal complex pair differs in exactly one species.")


def test_shinar_feinberg_acr(*args, **kwargs):
    """Deprecated alias for :func:`check_shinar_feinberg_acr`. Will be removed in a future release."""
    warnings.warn(
        "test_shinar_feinberg_acr is deprecated and will be removed in a "
        "future release; use check_shinar_feinberg_acr instead. (It was "
        "renamed because the test_ prefix makes pytest collect it as a "
        "test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_shinar_feinberg_acr(*args, **kwargs)


# ---------------------------------------------------------------------------
# Withdrawn "graph + conservation" ACR criterion
# ---------------------------------------------------------------------------


def check_kms_structural_acr(network: ReactionNetwork) -> ACRResult:
    """**Withdrawn.** Always returns ``is_acr=None``; do not use.

    This function previously certified species ``S`` as ACR when (i) two
    non-terminal complexes differed only in ``S`` and (ii) ``e_S^T S = 0``
    (``S`` is conserved). That rule is **unsound, and in fact backwards**:
    a conserved species takes a *different* value in every stoichiometric
    compatibility class, which is precisely the negation of absolute
    concentration robustness. For ``A + B -> A + C``, ``2A + B -> 2A + D``
    the criterion certified the catalyst ``A``, whereas ``A(t) = A(0)``
    is arbitrary.

    The criterion was also misattributed. Karp, Perez Millan, Dasgupta,
    Dickenstein and Shiu (2012) concerns *complex-linear invariants* of
    steady-state ideals and contains no such graph-plus-conservation
    rule; the criterion was not taken from that paper or any other.

    The name is retained (it is re-exported from ``cme_toolkit``) so that
    existing imports keep working, but the test is now inert: it emits a
    ``DeprecationWarning`` and never certifies ACR. Use
    :func:`check_shinar_feinberg_acr` instead.

    References
    ----------
    * Karp, Perez Millan, Dasgupta, Dickenstein and Shiu (2012),
      Complex-linear invariants of biochemical networks, J. Theor. Biol.
      311:130-138.
    """
    warnings.warn(
        "check_kms_structural_acr has been withdrawn: its criterion "
        "(non-terminal complex pair + conserved species) is unsound -- a "
        "conserved species is *not* ACR -- and was misattributed to Karp "
        "et al. (2012). It now always returns is_acr=None. Use "
        "check_shinar_feinberg_acr instead.",
        DeprecationWarning, stacklevel=2)
    return ACRResult(
        is_acr=None, structure=crn_structure(network),
        method="withdrawn (unsound criterion; see docstring)",
        detail="this test has been withdrawn because a conserved species "
               "is the opposite of an ACR species; no ACR verdict is "
               "issued. Use check_shinar_feinberg_acr.")


def test_kms_structural_acr(*args, **kwargs):
    """Deprecated alias for :func:`check_kms_structural_acr`. Will be removed in a future release."""
    warnings.warn(
        "test_kms_structural_acr is deprecated and will be removed in a "
        "future release; use check_kms_structural_acr instead. (It was "
        "renamed because the test_ prefix makes pytest collect it as a "
        "test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_kms_structural_acr(*args, **kwargs)


# ---------------------------------------------------------------------------
# Cappelletti integrator construction
# ---------------------------------------------------------------------------


def construct_acr_integrator(
    network: ReactionNetwork,
    acr_species: str | None = None,
    complex_pair: tuple | None = None,
) -> ACRIntegrator | None:
    """Construct a linear constrained integrator for an ACR species
    (Cappelletti-Gupta-Khammash 2020, Theorem 4.1).

    Given two non-terminal complexes ``y_i`` and ``y_j`` differing only
    in species ``S``, the linear integrator is ``phi(x) = <b, x>`` for
    a vector ``b`` in the preimage of the row-span direction
    ``e_j - p e_i`` under the kinetic matrix ``Y A``, where
    ``p = (y_j - y_i)_S``. Equivalently, ``b`` solves a small linear
    system involving the complex matrix and the Laplacian.

    Parameters
    ----------
    network : ReactionNetwork
    acr_species : str, optional
        Restrict to one particular ACR species.
    complex_pair : (int, int), optional
        Force the use of a specific non-terminal complex pair (indices
        into ``CRNStructure.complexes``).

    Returns
    -------
    ACRIntegrator if the integrator exists, otherwise None.
    """
    sf = check_shinar_feinberg_acr(network)
    if sf.is_acr is not True:
        return None
    struct = sf.structure
    # Pick a (i, j, species_index) triple.
    triples = sf.differing_complex_pairs
    if complex_pair is not None:
        ci, cj = complex_pair
        triples = [t for t in triples if (t[0], t[1]) == (ci, cj)
                   or (t[1], t[0]) == (ci, cj)]
        if not triples:
            return None
    if acr_species is not None:
        sp_idx = network.species.index(acr_species)
        triples = [t for t in triples if t[2] == sp_idx]
        if not triples:
            return None
    i, j, sp_idx = triples[0]
    y_i = np.array(struct.complexes[i], dtype=float)
    y_j = np.array(struct.complexes[j], dtype=float)
    p = int(y_j[sp_idx] - y_i[sp_idx])  # the integer power difference

    # Build the complex matrix Y (d x n) and the reaction Laplacian
    # A_kappa (n x n) at unit rates.
    # Y columns are complexes; A_kappa[a, b] = sum of rates of reactions
    # b -> a, minus the diagonal (sum of outgoing rates) on b.
    # For the *structural* construction we use rates = 1 (the algebraic
    # form of the integrator depends on the rates symbolically but the
    # support of b does not).
    d = network.num_species
    n = struct.n
    Y = np.array(struct.complexes, dtype=float).T  # (d, n)
    A_k = np.zeros((n, n))
    pair_list = struct.reactions_as_complex_pairs
    rate_consts = [
        r.rate_constant if r.rate_constant is not None else 1.0
        for r in network.reactions
    ]
    for (a, b), kappa in zip(pair_list, rate_consts):
        # reaction y_a -> y_b at rate kappa
        A_k[b, a] += kappa
        A_k[a, a] -= kappa
    K = Y @ A_k  # (d, n); column a is the net stoichiometric flux per
    # unit concentration on complex y_a.

    if p == 0:
        return None

    # Cappelletti-Gupta-Khammash Theorem 4.1. We need b in R^d such that
    # the row vector b^T K is supported on the two witness complexes
    # {i, j} only, i.e.
    #
    #     (b^T K)_a = 0   for every complex a not in {i, j}.
    #
    # Then, writing alpha = (b^T K)_i and beta = (b^T K)_j and using
    # y_j = y_i + p * e_S,
    #
    #     d/dt <b, x> = b^T K Psi(x) = alpha x^{y_i} + beta x^{y_j}
    #                 = beta * x^{y_i} * (x_S^p - q^p),
    #
    # so the integrator zero and the ACR value are the *same* number,
    #
    #     q = (-alpha / beta)^{1/p},
    #
    # read directly off the steady-state relation between the two
    # witness complexes' reactions. This replaces the earlier
    # q = (out_i / out_j)^{1/p} formula built from the total outflows
    # -A_k[i, i], -A_k[j, j], which is correct only when each witness
    # complex has exactly one outgoing reaction and is otherwise wrong
    # (e.g. it reports 4 instead of 3/2 when a second reaction leaves
    # the complex).
    others = [a for a in range(n) if a not in (i, j)]
    if others:
        from scipy.linalg import null_space
        basis = null_space(K[:, others].T)      # b with (b^T K)_a = 0
    else:
        basis = np.eye(d)
    if basis.shape[1] == 0:
        return None
    # Pick the b in that space with the largest response on complex j.
    responses = basis.T @ K[:, j]
    pick = int(np.argmax(np.abs(responses)))
    if abs(responses[pick]) <= 1e-12:
        return None                             # no usable integrator
    b = basis[:, pick]
    b = b / np.max(np.abs(b))                   # scale-free normalisation

    row = b @ K
    alpha, beta = float(row[i]), float(row[j])
    # Verify the support condition exactly rather than falling back to
    # b = e_S (which would give an integrator whose zero matches neither
    # the ACR value nor the dynamics).
    check = np.zeros(n)
    check[i], check[j] = alpha, beta
    scale = max(1.0, float(np.max(np.abs(row))))
    if not np.allclose(row, check, atol=1e-7 * scale):
        return None
    if beta == 0.0 or -alpha / beta <= 0.0:
        return None

    q_val = (-alpha / beta) ** (1.0 / p)
    q_expr = (f"{q_val:.6g}  (= (-alpha/beta)^(1/{p}) with alpha={alpha:.6g}, "
              f"beta={beta:.6g} the coefficients of b^T Y A_kappa on "
              f"complexes {struct.complex_labels[i]} and "
              f"{struct.complex_labels[j]})")
    sp = network.species[sp_idx]
    return ACRIntegrator(
        species=sp,
        species_index=sp_idx,
        coefficients=b,
        acr_value_expression=q_expr,
        complex_i_index=i,
        complex_j_index=j,
        detail=(f"phi(x) = <b, x> with d/dt phi(x) = {beta:.6g} * "
                f"x^({struct.complex_labels[i]}) * (x_{sp}^{p} - q^{p}); "
                f"verified b^T Y A_kappa is supported on "
                f"{{{struct.complex_labels[i]}, {struct.complex_labels[j]}}}."),
    )


# ---------------------------------------------------------------------------
# Combined ACR check
# ---------------------------------------------------------------------------


def check_acr(network: ReactionNetwork) -> ACRResult:
    """Return the ACR verdict for ``network``.

    Only the Shinar-Feinberg deficiency-1 theorem is applied, with all
    of its hypotheses checked (see :func:`check_shinar_feinberg_acr`).
    The former "graph + conservation" fallback is no longer consulted
    because its criterion was unsound; see
    :func:`check_kms_structural_acr`.

    A ``None`` verdict means "not certified by this test", not "no ACR".
    """
    return check_shinar_feinberg_acr(network)


def test_acr(*args, **kwargs):
    """Deprecated alias for :func:`check_acr`. Will be removed in a future release."""
    warnings.warn(
        "test_acr is deprecated and will be removed in a future release; "
        "use check_acr instead. (It was renamed because the test_ prefix "
        "makes pytest collect it as a test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_acr(*args, **kwargs)
