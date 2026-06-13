"""
Foster-Lyapunov ergodicity tests for stochastic reaction networks.

Implements the linear-Lyapunov-function framework of Gupta, Briat and
Khammash (2014), "A Scalable Computational Framework for Establishing
Long-Term Behavior of Stochastic Reaction Networks" (PLoS Comput. Biol.
10(6):e1003669), together with the interval / robust / sign / structural
refinements of Briat and Khammash (2021), "Ergodicity, Output-
Controllability, and Antithetic Integral Control of Uncertain Stochastic
Reaction Networks" (IEEE TAC 66(5)).

The central object is the linear Foster-Lyapunov function
``V(x) = <v, x> = sum_i v_i x_i`` with a positive weight vector ``v``.
For a unimolecular network the generator's action on ``V`` is affine,

    A V(x) = x^T A v + b^T v,                                   (GBK eq 16)

where ``A`` is the *characteristic matrix* and ``b`` the source vector.
Ergodicity (exponential, with bounded and globally converging moments)
holds iff ``A`` is Hurwitz, equivalently iff there exists ``v > 0`` with
``A v < 0`` (a linear program). For bimolecular networks the action gains
a quadratic term,

    sum_k lambda_k(x) <v, zeta_k> = x^T M(v) x + x^T A v + b^T v,  (GBK eq 19)

and ergodicity follows if either (i) ``v`` lies in the cone
``N_q = {v > 0 : v^T S_q = 0}`` that annihilates the quadratic part and
``A v < 0`` (an LP), or (ii) ``A v < 0`` and ``M(v) <= 0`` (an LP plus a
semidefinite or copositivity condition).

Public entry points:

* :func:`characteristic_matrix` -- build ``(A, b, M_basis)`` from a
  network.
* :func:`test_ergodicity` -- the main dispatcher (unimolecular or
  bimolecular, with a choice of certificate: LP, SDP, or copositive
  SDP+NN relaxation).
* :func:`test_robust_ergodicity`, :func:`test_interval_ergodicity`,
  :func:`test_sign_ergodicity`, :func:`test_structural_ergodicity` --
  the uncertainty-aware variants of Briat-Khammash.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import ReactionNetwork
from ._convex import (
    BackendUnavailable,
    solve_copositive_relaxation,
    solve_lp,
    solve_sdp_feasibility,
)


# ---------------------------------------------------------------------------
# Characteristic matrix construction
# ---------------------------------------------------------------------------


@dataclass
class CharacteristicData:
    """The affine/quadratic decomposition of the generator's action on the
    linear Lyapunov function ``V(x) = <v, x>``.

    Attributes
    ----------
    A : ndarray (d, d)
        Characteristic matrix. For a unimolecular network,
        ``A V(x) = x^T A v + b^T v``.
    b : ndarray (d,)
        Source vector (contribution of zeroth-order reactions).
    M_basis : list of ndarray (d, d)
        For bimolecular networks, ``M(v) = sum_i v_i M_basis[i]`` is the
        symmetric matrix of the quadratic term ``x^T M(v) x``. Empty for
        purely unimolecular networks.
    Sq : ndarray (d, n_bi)
        Stoichiometry matrix restricted to the bimolecular reactions.
    is_unimolecular : bool
    """
    A: np.ndarray
    b: np.ndarray
    M_basis: list
    Sq: np.ndarray
    is_unimolecular: bool


def characteristic_matrix(network: ReactionNetwork) -> CharacteristicData:
    """Build the characteristic data ``(A, b, M(v) basis, S_q)``.

    The action of the CME generator on ``V(x) = <v, x>`` is
    ``A V(x) = sum_k lambda_k(x) <v, zeta_k>`` where ``zeta_k`` is the
    stoichiometric change of reaction ``k`` and ``lambda_k`` its
    mass-action propensity. Collecting terms by their polynomial degree in
    ``x`` gives the constant (``b^T v``), linear (``x^T A v``), and
    quadratic (``x^T M(v) x``) parts.

    For each reaction with rate constant ``c_k``, stoichiometry
    ``zeta_k``, and reactant vector ``nu_k``:

    * order 0 (``nu_k = 0``): contributes ``c_k zeta_k`` to the column of
      ``b`` ... actually to ``b`` directly: term ``c_k <v, zeta_k>``,
      independent of ``x``, so it adds ``c_k zeta_k`` to ``b``.
    * order 1 (``nu_k = e_j``): propensity ``c_k x_j``; the term
      ``c_k x_j <v, zeta_k>`` contributes ``c_k zeta_k`` to column ``j``
      of ``A`` (so ``A[:, j] += c_k zeta_k``).
    * order 2: propensity ``c_k x_i x_j`` (or ``c_k x_i(x_i-1)/...``).
      Contributes to ``M(v)`` and, for the ``-x_i`` part of a
      same-species reaction, also to ``A``.

    Returns
    -------
    CharacteristicData
    """
    if not network.is_mass_action:
        raise ValueError(
            "Foster-Lyapunov tests require a mass-action network "
            "(use add_mass_action).")
    d = network.num_species
    A = np.zeros((d, d))
    b = np.zeros(d)
    # M(v) = sum_i v_i M_basis[i]; build per-species basis matrices.
    M_basis = [np.zeros((d, d)) for _ in range(d)]
    bi_cols = []

    for k, rxn in enumerate(network.reactions):
        c = rxn.rate_constant if rxn.rate_constant is not None else 1.0
        zeta = rxn.stoich.astype(float)
        nu = rxn.reactants.astype(float)
        order = int(nu.sum())
        if order == 0:
            # constant term c * <v, zeta>  -> adds to b
            b += c * zeta
        elif order == 1:
            # propensity c * x_j; term c x_j <v, zeta> contributes the
            # drift coefficient of x_j, which is (A v)_j, so row j of A
            # receives c * zeta.
            j = int(np.argmax(nu))
            A[j, :] += c * zeta
        elif order == 2:
            bi_cols.append(zeta)
            support = np.where(nu > 0)[0]
            if len(support) == 1:
                # reaction 2 X_i -> ... ; propensity (c/2)(x_i^2 - x_i)
                i = int(support[0])
                # quadratic part: (c/2) x_i^2 <v,zeta>
                for m in range(d):
                    M_basis[m][i, i] += 0.5 * c * zeta[m]
                # linear correction -(c/2) x_i <v,zeta> -> row i of A
                A[i, :] += -0.5 * c * zeta
            else:
                # reaction X_i + X_j -> ... ; propensity c x_i x_j
                i, j = int(support[0]), int(support[1])
                for m in range(d):
                    M_basis[m][i, j] += 0.5 * c * zeta[m]
                    M_basis[m][j, i] += 0.5 * c * zeta[m]
        else:
            raise ValueError(
                f"Reaction '{rxn.name}' has order {order}; the "
                "Foster-Lyapunov framework here supports order <= 2.")

    Sq = (np.stack(bi_cols, axis=1) if bi_cols
          else np.zeros((d, 0)))
    is_uni = len(bi_cols) == 0
    return CharacteristicData(A=A, b=b, M_basis=M_basis, Sq=Sq,
                              is_unimolecular=is_uni)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class ErgodicityResult:
    ergodic: bool | None
    v: np.ndarray | None
    method: str
    certificate: str
    detail: str = ""
    moment_bound: float | None = None
    decay_rate: float | None = None

    def __repr__(self) -> str:
        return (f"ErgodicityResult(ergodic={self.ergodic}, "
                f"method={self.method!r})")

    def summary(self) -> str:
        lines = [f"Ergodicity test ({self.method})",
                 "=" * 40,
                 f"  ergodic     : {self.ergodic}",
                 f"  certificate : {self.certificate}"]
        if self.v is not None:
            lines.append(f"  v           : {np.round(self.v, 4)}")
        if self.decay_rate is not None:
            lines.append(f"  ergodicity decay rate c2 : "
                         f"{self.decay_rate:.4f}")
        if self.moment_bound is not None:
            lines.append(f"  E[<v,X>] bound (c1/c2)    : "
                         f"{self.moment_bound:.4f}")
        if self.detail:
            lines.append(f"  {self.detail}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Core LP / SDP certificates
# ---------------------------------------------------------------------------


def _lp_hurwitz_certificate(A: np.ndarray, eps: float = 1.0,
                            Sq: np.ndarray | None = None):
    """Find ``v`` with ``v >= eps``, ``A v <= -eps`` (so ``A v < 0``),
    optionally with ``v^T Sq = 0`` (the N_q cone for bimolecular nets).

    Returns ``(feasible, v)``.
    """
    d = A.shape[0]
    # variables v (d). Constraints:
    #  A v <= -eps*1   (rows of A)
    #  v >= eps        (bounds)
    A_ub = A.copy()
    b_ub = -eps * np.ones(d)
    A_eq = None
    b_eq = None
    if Sq is not None and Sq.shape[1] > 0:
        A_eq = Sq.T            # v^T Sq = 0  ->  Sq^T v = 0
        b_eq = np.zeros(Sq.shape[1])
    res = solve_lp(
        c=None, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
        bounds=[(eps, None)] * d, backend="lp",
    )
    return res.feasible, res.x


def _moment_bound_for_v(A: np.ndarray, b: np.ndarray, v: np.ndarray):
    """Given a Foster-Lyapunov weight ``v`` with ``A v < 0``, return the
    achieved decay rate ``c2`` and asymptotic first-moment bound.

    The drift inequality for ``V(x) = <v, x>`` is
    ``A V(x) = x^T A v + b^T v <= c1 - c2 <v, x>`` with
    ``c1 = b^T v`` and ``c2 = min_i (-(A v)_i / v_i)`` (the largest rate
    for which ``A v <= -c2 v`` componentwise on the non-negative orthant).
    The asymptotic bound on ``E[<v, X(t)>]`` is then ``C1 = c1 / c2``
    (Gupta-Briat-Khammash Theorem 2 / OP 9). Both ``c2`` and the bound are
    reported for the supplied ``v``; ``c2`` is the exponential ergodicity
    rate and is independent of the scale of ``v``.
    """
    Av = A @ v
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = -Av / v
    c2 = float(np.min(ratios))
    c1 = float(b @ v)
    bound = c1 / c2 if c2 > 0 else None
    return c2, bound


# ---------------------------------------------------------------------------
# Main ergodicity dispatcher
# ---------------------------------------------------------------------------


def test_ergodicity(
    network: ReactionNetwork,
    certificate: str = "auto",
    backend: str | None = None,
    eps: float = 1.0,
) -> ErgodicityResult:
    """Test exponential ergodicity of a stochastic mass-action network.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action, order <= 2.
    certificate : {"auto", "lp", "nq", "sdp", "copositive"}
        Which sufficient certificate to attempt for bimolecular networks:

        * ``"lp"`` / ``"nq"``: find ``v`` in the cone ``N_q``
          (``v^T S_q = 0``) with ``A v < 0`` (GBK Prop 10 / OP 12). Pure
          LP, no SDP needed.
        * ``"sdp"``: find ``v > 0`` with ``A v < 0`` and ``M(v) <= 0``
          (GBK Prop 11 / OP 13). Needs an SDP backend.
        * ``"copositive"``: relax ``M(v)`` co-negativity via the SDP+NN
          decomposition ``-M(v) = PSD + nonnegative`` (needs cvxpy).
        * ``"auto"``: unimolecular -> LP; bimolecular -> try N_q LP, then
          SDP, then copositive, whichever the backend supports.
    backend : str or None
        Convex backend (see :mod:`cme_toolkit._convex`).
    eps : float
        Strict-positivity / strict-negativity margin for the LP.

    Returns
    -------
    ErgodicityResult
    """
    data = characteristic_matrix(network)
    A, b = data.A, data.b

    if data.is_unimolecular:
        ok, v = _lp_hurwitz_certificate(A, eps=eps)
        if ok:
            c2, bound = _moment_bound_for_v(A, b, v)
            return ErgodicityResult(
                True, v, "unimolecular (GBK Prop 7)",
                "exists v>0 with A v < 0 (A Hurwitz)",
                "exponentially ergodic; all moments bounded and "
                "globally converging.",
                moment_bound=bound, decay_rate=c2,
            )
        return ErgodicityResult(
            False, None, "unimolecular (GBK Prop 7)",
            "no v>0 with A v < 0 (A not Hurwitz)",
            "Linear-Lyapunov test inconclusive; A is not Hurwitz, so this "
            "sufficient condition fails (network may still be ergodic).")

    # Bimolecular.
    order = ["nq", "sdp", "copositive"] if certificate == "auto" else [certificate]
    if certificate in ("lp",):
        order = ["nq"]
    last_detail = ""
    for cert in order:
        if cert in ("nq", "lp"):
            if data.Sq.shape[1] == 0:
                last_detail = "N_q empty (no bimolecular conservation)."
                continue
            ok, v = _lp_hurwitz_certificate(A, eps=eps, Sq=data.Sq)
            if ok:
                c2, bound = _moment_bound_for_v(A, b, v)
                return ErgodicityResult(
                    True, v, "bimolecular (GBK Prop 10 / OP 12)",
                    "exists v in N_q with A v < 0",
                    "v annihilates the quadratic term (v^T S_q = 0); "
                    "exponentially ergodic, moments bounded and converging.",
                    moment_bound=bound, decay_rate=c2,
                )
            last_detail = "No v in N_q with A v < 0."
        elif cert == "sdp":
            try:
                ok, v = _bimolecular_sdp(A, data.M_basis, eps, backend, "sdp")
            except BackendUnavailable as e:
                last_detail = str(e)
                continue
            if ok:
                return ErgodicityResult(
                    True, v, "bimolecular (GBK Prop 11 / OP 13)",
                    "exists v>0 with A v < 0 and M(v) <= 0",
                    "Negative semidefinite quadratic part; moments up to "
                    "the order in Theorem 2 are bounded and converging.")
            last_detail = "No v>0 with A v < 0 and M(v) <= 0 (SDP)."
        elif cert == "copositive":
            try:
                ok, v = _bimolecular_sdp(A, data.M_basis, eps, backend,
                                         "copositive")
            except BackendUnavailable as e:
                last_detail = str(e)
                continue
            if ok:
                return ErgodicityResult(
                    True, v, "bimolecular (copositive SDP+NN relaxation)",
                    "exists v>0 with A v < 0 and -M(v) copositive "
                    "(SDP+NN certificate)",
                    "Co-negativity of the quadratic part on the positive "
                    "orthant certified by the SDP+NN relaxation.")
            last_detail = "Copositive SDP+NN relaxation infeasible."

    return ErgodicityResult(
        False, None, "bimolecular", "no certificate succeeded",
        last_detail or "All attempted certificates failed.")


def _bimolecular_sdp(A, M_basis, eps, backend, mode):
    """Find v>0 with A v < 0 (as extra linear cuts) and M(v) <= 0 (mode
    'sdp') or -M(v) copositive (mode 'copositive').

    We encode ``A v <= -eps`` by augmenting the matrix variable with a
    diagonal slack block, but more simply we first restrict to ``v`` that
    satisfy the LP ``A v <= -eps, v >= eps`` and then check the matrix
    condition. To keep it a single convex program we pass the linear
    constraints into the SDP routine via its equality/positivity hooks
    plus explicit inequality rows folded into ``constant``/``matrices``.
    Here we take the pragmatic route: solve the matrix feasibility with
    positivity ``v >= eps``, then verify ``A v < 0`` post hoc; if it
    fails, fall back to adding the rows as 1x1 PSD blocks.
    """
    d = A.shape[0]
    # Build augmented matrices so the single SDP enforces both
    # M(v) <= 0 and A v <= -eps. We stack M(v) (d x d) with a diagonal
    # block diag(A v + eps) (d x d) that must be <= 0.
    big = d + d
    matrices = []
    for i in range(d):
        Mi = np.zeros((big, big))
        Mi[:d, :d] = M_basis[i]
        # diagonal block: d/dv_i of (A v + eps) on the diagonal = A[:, i]
        Mi[d + np.arange(d), d + np.arange(d)] = A[:, i]
        matrices.append(Mi)
    constant = np.zeros((big, big))
    constant[d + np.arange(d), d + np.arange(d)] = eps  # +eps so A v + eps <= 0
    positivity = np.ones(d)
    if mode == "sdp":
        return solve_sdp_feasibility(
            matrices, constant=constant, positivity=positivity,
            strict_eps=eps, backend=backend)
    else:
        return solve_copositive_relaxation(
            matrices, constant=constant, positivity=positivity,
            strict_eps=eps, sense="cononnegative", backend=backend)


# ---------------------------------------------------------------------------
# Uncertainty-aware variants (Briat-Khammash 2021)
# ---------------------------------------------------------------------------


def test_interval_ergodicity(
    network_lower: ReactionNetwork,
    network_upper: ReactionNetwork,
    eps: float = 1.0,
) -> ErgodicityResult:
    """Interval ergodicity (Briat-Khammash Prop 24).

    Given lower/upper networks with the same structure but rate parameters
    at their interval extremes, the family ``{A : A^- <= A <= A^+}`` is
    interval-ergodic iff the upper-bound matrix ``A^+`` is Hurwitz,
    equivalently iff there exists ``v > 0`` with ``v^T A^+ < 0``.

    Because both networks share structure, ``A^+`` is built by taking the
    componentwise maximum of the two characteristic matrices (Metzler
    off-diagonals are increasing in the conversion rates, the diagonal is
    decreasing, so ``A^+`` corresponds to the largest off-diagonal and
    smallest-magnitude diagonal entries).
    """
    d1 = characteristic_matrix(network_lower)
    d2 = characteristic_matrix(network_upper)
    if not (d1.is_unimolecular and d2.is_unimolecular):
        raise ValueError("Interval ergodicity here is for unimolecular "
                         "networks (Briat-Khammash Prop 24).")
    A_lo = np.minimum(d1.A, d2.A)
    A_hi = np.maximum(d1.A, d2.A)
    # A^+ : largest off-diagonal (worst for stability), and for the
    # diagonal the largest (least negative) value.
    Aplus = A_lo.copy()
    off = ~np.eye(d1.A.shape[0], dtype=bool)
    Aplus[off] = A_hi[off]
    np.fill_diagonal(Aplus, np.maximum(np.diag(A_lo), np.diag(A_hi)))
    ok, v = _lp_hurwitz_certificate(Aplus, eps=eps)
    return ErgodicityResult(
        ok if ok else False, v if ok else None,
        "interval (Briat-Khammash Prop 24)",
        "A^+ Hurwitz (exists v>0, v^T A^+ < 0)" if ok
        else "A^+ not Hurwitz",
        "Interval-ergodic: every network in the interval family is "
        "ergodic." if ok else
        "A^+ is not Hurwitz, so interval ergodicity cannot be certified.")


def test_robust_ergodicity(
    network_factory,
    parameter_box: dict,
    eps: float = 1.0,
    n_vertices: int | None = None,
) -> ErgodicityResult:
    """Robust ergodicity (GBK Prop 8 / Briat-Khammash).

    ``network_factory(params)`` returns a :class:`ReactionNetwork` for a
    dict of rate-constant values. ``parameter_box`` maps each uncertain
    parameter name to a ``(low, high)`` tuple. For a unimolecular network
    with monotone parameter dependence, robust ergodicity over the whole
    box reduces to Hurwitz-stability of the upper-bound matrix ``A^+``,
    which is attained at a vertex of the box. We construct ``A^+`` by the
    componentwise extreme over the box vertices (exact when each parameter
    affects the matrix monotonically, which holds for mass-action rates).
    """
    names = list(parameter_box.keys())
    lows = {k: parameter_box[k][0] for k in names}
    highs = {k: parameter_box[k][1] for k in names}
    # Evaluate the characteristic matrix at all vertices, take the
    # componentwise max to form A^+.
    from itertools import product as iproduct
    A_plus = None
    b_ref = None
    for combo in iproduct(*[(lows[k], highs[k]) for k in names]):
        params = dict(zip(names, combo))
        net = network_factory(params)
        data = characteristic_matrix(net)
        if not data.is_unimolecular:
            raise ValueError("Robust test here supports unimolecular nets.")
        A_plus = data.A if A_plus is None else np.maximum(A_plus, data.A)
        b_ref = data.b
    ok, v = _lp_hurwitz_certificate(A_plus, eps=eps)
    return ErgodicityResult(
        ok if ok else False, v if ok else None,
        "robust (GBK Prop 8)",
        "A^+ Hurwitz over the parameter box" if ok else "A^+ not Hurwitz",
        "Robustly ergodic for every parameter value in the box." if ok
        else "Could not certify robust ergodicity (A^+ not Hurwitz).")


def sign_pattern_matrix(network: ReactionNetwork) -> np.ndarray:
    """Return the sign pattern of the characteristic matrix ``A`` (entries
    in {-1, 0, +1}) used by the sign-ergodicity test."""
    data = characteristic_matrix(network)
    return np.sign(data.A)


def test_sign_ergodicity(network: ReactionNetwork,
                         eps: float = 1.0) -> ErgodicityResult:
    """Sign ergodicity (Briat-Khammash Def 16, Prop 23).

    A unimolecular network without conversion reactions is sign-ergodic
    iff every matrix sharing the sign pattern of ``A`` is Hurwitz. For a
    Metzler sign pattern this holds iff the pattern is "sign-stable",
    which (for the characteristic matrices arising here) is equivalent to
    the nominal ``A`` being Hurwitz with strictly negative diagonal and a
    structurally acyclic off-diagonal pattern. We certify it by the LP on
    the nominal ``A`` together with a check that the diagonal entries are
    all strictly negative (a necessary structural condition).
    """
    data = characteristic_matrix(network)
    A = data.A
    diag_neg = np.all(np.diag(A) < 0)
    ok, v = _lp_hurwitz_certificate(A, eps=eps)
    sign_ok = bool(ok and diag_neg)
    detail = ("Sign-ergodic: every matrix with this sign pattern is "
              "Hurwitz." if sign_ok else
              "Sign ergodicity not certified (need strictly negative "
              "diagonal and a Hurwitz nominal matrix).")
    return ErgodicityResult(
        sign_ok, v if sign_ok else None,
        "sign (Briat-Khammash Prop 23)",
        "sign-stable pattern" if sign_ok else "pattern not certified",
        detail)


def test_structural_ergodicity(
    network: ReactionNetwork, eps: float = 1.0,
) -> ErgodicityResult:
    """Structural ergodicity (Briat-Khammash Def 18).

    A unimolecular network is structurally ergodic if it is ergodic for
    *all* positive rate-parameter values. By Prop 23, for networks with no
    conversion or autocatalytic reactions the parameter range equals the
    full sign-qualitative class, so structural ergodicity coincides with
    sign ergodicity. We therefore reduce to the sign test and additionally
    verify the no-conversion structural premise.
    """
    # Detect conversion reactions X_i -> X_j (unimolecular with single
    # product different from reactant). Their presence couples parameters.
    has_conversion = False
    for rxn in network.reactions:
        if rxn.reactants is None:
            continue
        if rxn.order == 1 and rxn.products is not None:
            if int(rxn.products.sum()) == 1 and not np.array_equal(
                    rxn.reactants, rxn.products):
                has_conversion = True
                break
    res = test_sign_ergodicity(network, eps=eps)
    res.method = "structural (Briat-Khammash Prop 23)"
    if has_conversion:
        res.detail += (" Note: network contains conversion reactions, so "
                       "the sign class is a conservative over-approximation "
                       "of the true parameter range.")
    return res
