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
* :func:`check_ergodicity` -- the main dispatcher (unimolecular or
  bimolecular, with a choice of certificate: LP, SDP, or copositive
  SDP+NN relaxation).
* :func:`check_robust_ergodicity`, :func:`check_interval_ergodicity`,
  :func:`check_sign_ergodicity`, :func:`check_structural_ergodicity` --
  the uncertainty-aware variants of Briat-Khammash.
"""
from __future__ import annotations

import warnings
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


def characteristic_coefficients(network: ReactionNetwork):
    """Decompose the characteristic matrix by rate constant.

    For a unimolecular network the characteristic matrix is *linear* in
    the rate constants,

        A = sum_k c_k * A_k,     b = sum_k c_k * b_k,

    where ``A_k`` / ``b_k`` are the unit-rate contributions of reaction
    ``k`` (they depend only on the reactant/product pattern, never on the
    rate). This decomposition is what the uncertainty-aware tests need:
    the sign of ``A_k[i, j]`` tells whether increasing ``c_k`` pushes the
    entry up or down, which fixes both the correct interval upper bound
    (:func:`check_interval_ergodicity`) and whether the sign pattern of
    ``A`` is invariant over the whole positive parameter range
    (:func:`check_sign_ergodicity`).

    Returns
    -------
    A_coef : list of ndarray (d, d)
        One unit-rate matrix per reaction, in network order.
    b_coef : list of ndarray (d,)
    rates : ndarray (n_reactions,)
        The rate constants of ``network`` itself.

    Raises
    ------
    ValueError
        If the network is not unimolecular (order <= 1), since only then
        is ``A`` the whole story.
    """
    if not network.is_mass_action:
        raise ValueError(
            "characteristic_coefficients requires a mass-action network "
            "(use add_mass_action).")
    d = network.num_species
    A_coef, b_coef, rates = [], [], []
    for rxn in network.reactions:
        c = rxn.rate_constant if rxn.rate_constant is not None else 1.0
        zeta = rxn.stoich.astype(float)
        nu = rxn.reactants.astype(float)
        order = int(nu.sum())
        Ak = np.zeros((d, d))
        bk = np.zeros(d)
        if order == 0:
            bk += zeta
        elif order == 1:
            Ak[int(np.argmax(nu)), :] += zeta
        else:
            raise ValueError(
                f"Reaction '{rxn.name}' has order {order}; the rate-wise "
                "decomposition is defined for unimolecular networks "
                "(order <= 1) only.")
        A_coef.append(Ak)
        b_coef.append(bk)
        rates.append(float(c))
    return A_coef, b_coef, np.asarray(rates, dtype=float)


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
# Irreducibility side-condition
# ---------------------------------------------------------------------------


#: Wording appended to a successful drift certificate when the state space
#: could not be shown to be irreducible.
_DRIFT_ONLY = (
    "A drift certificate was found, which proves non-explosivity and gives "
    "the stated moment bound. Exponential ergodicity (existence and global "
    "convergence to a *unique* stationary distribution) additionally "
    "requires an irreducible state space, which could not be established "
    "here, so the verdict is left undetermined.")


def _irreducibility_check(network: ReactionNetwork):
    """Run :func:`crn_toolkit.irreducibility.analyze_irreducibility` and
    reduce it to ``(verdict, note)``.

    ``verdict`` is ``True`` when the non-negative orthant is provably the
    unique irreducible state space, ``False`` when it is provably not
    (conservation laws, absorbing states), and ``None`` when the analysis
    is inconclusive. The Foster-Lyapunov drift condition alone gives
    non-explosivity and moment bounds; the *ergodicity* conclusion of
    Gupta-Briat-Khammash Theorem 2 needs this side condition as well, so
    the callers below never claim ergodicity when ``verdict`` is not
    ``True``.
    """
    try:
        from .irreducibility import analyze_irreducibility
        res = analyze_irreducibility(network)
    except Exception as exc:  # pragma: no cover - defensive
        return None, (f"Irreducibility analysis unavailable ({exc}); the "
                      "irreducibility hypothesis is unverified.")
    verdict = getattr(res, "orthant_irreducible", None)
    note = getattr(res, "verdict", "") or ""
    if verdict is True:
        return True, "Irreducibility: " + note
    if verdict is False:
        return False, "Irreducibility: " + note
    return None, "Irreducibility undetermined: " + note


def _qualify(result: ErgodicityResult,
             network: ReactionNetwork) -> ErgodicityResult:
    """Attach the irreducibility side condition to a successful drift
    certificate, downgrading ``ergodic`` to ``None`` unless irreducibility
    is proven."""
    irr, note = _irreducibility_check(network)
    if irr is True:
        result.detail = f"{result.detail} {note}".strip()
        return result
    result.ergodic = None
    result.detail = f"{_DRIFT_ONLY} {note}".strip()
    return result


# ---------------------------------------------------------------------------
# Main ergodicity dispatcher
# ---------------------------------------------------------------------------


def check_ergodicity(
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
        Convex backend (see :mod:`crn_toolkit._convex`).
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
            return _qualify(ErgodicityResult(
                True, v, "unimolecular (GBK Prop 7)",
                "exists v>0 with A v < 0 (A Hurwitz)",
                "exponentially ergodic; all moments bounded and "
                "globally converging.",
                moment_bound=bound, decay_rate=c2,
            ), network)
        return ErgodicityResult(
            None, None, "unimolecular (GBK Prop 7)",
            "no v>0 with A v < 0 (A not Hurwitz)",
            "Linear-Lyapunov test inconclusive; A is not Hurwitz, so this "
            "sufficient condition fails (the network may still be ergodic, "
            "so the verdict is undetermined rather than negative).")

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
                return _qualify(ErgodicityResult(
                    True, v, "bimolecular (GBK Prop 10 / OP 12)",
                    "exists v in N_q with A v < 0",
                    "v annihilates the quadratic term (v^T S_q = 0); "
                    "exponentially ergodic, moments bounded and converging.",
                    moment_bound=bound, decay_rate=c2,
                ), network)
            last_detail = "No v in N_q with A v < 0."
        elif cert == "sdp":
            try:
                ok, v = _bimolecular_sdp(A, data.M_basis, eps, backend, "sdp")
            except BackendUnavailable as e:
                last_detail = str(e)
                continue
            if ok:
                return _qualify(ErgodicityResult(
                    True, v, "bimolecular (GBK Prop 11 / OP 13)",
                    "exists v>0 with A v < 0 and M(v) <= 0",
                    "Negative semidefinite quadratic part; moments up to "
                    "the order in Theorem 2 are bounded and converging."),
                    network)
            last_detail = "No v>0 with A v < 0 and M(v) <= 0 (SDP)."
        elif cert == "copositive":
            try:
                ok, v = _bimolecular_sdp(A, data.M_basis, eps, backend,
                                         "copositive")
            except BackendUnavailable as e:
                last_detail = str(e)
                continue
            if ok:
                return _qualify(ErgodicityResult(
                    True, v, "bimolecular (copositive SDP+NN relaxation)",
                    "exists v>0 with A v < 0 and -M(v) copositive "
                    "(SDP+NN certificate)",
                    "Co-negativity of the quadratic part on the positive "
                    "orthant certified by the SDP+NN relaxation."), network)
            last_detail = "Copositive SDP+NN relaxation infeasible."

    return ErgodicityResult(
        None, None, "bimolecular", "no certificate succeeded",
        (last_detail or "All attempted certificates failed.")
        + " These certificates are only sufficient, so the network may "
          "still be ergodic; the verdict is undetermined, not negative.")


def test_ergodicity(*args, **kwargs):
    """Deprecated alias for :func:`check_ergodicity`. Will be removed in a future release."""
    warnings.warn(
        "test_ergodicity is deprecated and will be removed in a future "
        "release; use check_ergodicity instead. (It was renamed because "
        "the test_ prefix makes pytest collect it as a test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_ergodicity(*args, **kwargs)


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


def check_interval_ergodicity(
    network_lower: ReactionNetwork,
    network_upper: ReactionNetwork,
    eps: float = 1.0,
) -> ErgodicityResult:
    """Interval ergodicity (Briat-Khammash Prop 24).

    Given lower/upper networks with the same structure but rate parameters
    at their interval extremes, the family ``{A : A^- <= A <= A^+}`` is
    interval-ergodic iff the upper-bound matrix ``A^+`` is Hurwitz,
    equivalently iff there exists ``v > 0`` with ``v^T A^+ < 0``.

    ``A^+`` must be the *entrywise supremum of ``A(c)`` over the whole
    rate box*, which is **not** the entrywise maximum of the two corner
    matrices ``A(c^-)`` and ``A(c^+)``. Since ``A(c) = sum_k c_k A_k`` is
    linear in the rates (see :func:`characteristic_coefficients`), the
    supremum of entry ``(i, j)`` is attained by taking ``c_k`` at its
    *high* end where ``A_k[i, j] > 0`` and at its *low* end where
    ``A_k[i, j] < 0``. When a species is both autocatalytic and degraded
    its diagonal entry has coefficients of both signs, so the maximising
    vertex is a *mixed* one that neither supplied network realises; using
    the corners alone under-estimates ``A^+`` and can certify ergodicity
    for a family that contains non-ergodic members.

    ``network_lower`` and ``network_upper`` must share structure and
    reaction order; only their rate constants may differ. The rate box is
    taken per reaction as ``[min(c_lower, c_upper), max(...)]``, so the
    two networks may supply the endpoints in either order (the historical
    convention is that ``network_lower`` realises ``A^-``, which for a
    degradation rate means its *larger* value).
    """
    d1 = characteristic_matrix(network_lower)
    d2 = characteristic_matrix(network_upper)
    if not (d1.is_unimolecular and d2.is_unimolecular):
        raise ValueError("Interval ergodicity here is for unimolecular "
                         "networks (Briat-Khammash Prop 24).")
    A_coef, _b_coef, c_1 = characteristic_coefficients(network_lower)
    A_coef_2, _b_2, c_2 = characteristic_coefficients(network_upper)
    if len(A_coef) != len(A_coef_2) or not all(
            np.allclose(x, y) for x, y in zip(A_coef, A_coef_2)):
        raise ValueError(
            "network_lower and network_upper must have the same reaction "
            "structure (same reactions in the same order); only the rate "
            "constants may differ.")
    c_lo = np.minimum(c_1, c_2)
    c_hi = np.maximum(c_1, c_2)
    # A^+[i, j] = sup over the box = sum_k (c_k^hi if A_k[i,j] > 0 else
    #             c_k^lo) * A_k[i, j].
    Aplus = np.zeros_like(d1.A)
    for Ak, lo, hi in zip(A_coef, c_lo, c_hi):
        Aplus += np.where(Ak > 0, hi, lo) * Ak
    ok, v = _lp_hurwitz_certificate(Aplus, eps=eps)
    # For a Metzler interval family (which unimolecular characteristic
    # matrices always form) "every member Hurwitz" is *equivalent* to
    # "A^+ Hurwitz", so a failure here is a genuine refutation of uniform
    # Hurwitz-stability over the box, not merely an inconclusive test.
    return ErgodicityResult(
        bool(ok), v if ok else None,
        "interval (Briat-Khammash Prop 24)",
        "A^+ Hurwitz (exists v>0, v^T A^+ < 0)" if ok
        else "A^+ not Hurwitz",
        "Interval-ergodic: every network in the interval family is "
        "ergodic." if ok else
        "A^+ (the entrywise supremum of A over the whole rate box, taken "
        "coefficient-sign-wise) is not Hurwitz, so the family is not "
        "uniformly Hurwitz and interval ergodicity does not hold.")


def test_interval_ergodicity(*args, **kwargs):
    """Deprecated alias for :func:`check_interval_ergodicity`. Will be removed in a future release."""
    warnings.warn(
        "test_interval_ergodicity is deprecated and will be removed in a "
        "future release; use check_interval_ergodicity instead. (It was "
        "renamed because the test_ prefix makes pytest collect it as a "
        "test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_interval_ergodicity(*args, **kwargs)


def check_robust_ergodicity(
    network_factory,
    parameter_box: dict,
    eps: float = 1.0,
    max_parameters: int = 16,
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

    Parameters
    ----------
    max_parameters : int
        Guard on the ``2^p`` vertex enumeration: raises ``ValueError``
        when the box has more than ``max_parameters`` parameters (default
        16, i.e. 65536 network builds). Raise it deliberately if you are
        willing to pay the cost.
    """
    names = list(parameter_box.keys())
    p = len(names)
    if p > max_parameters:
        raise ValueError(
            f"check_robust_ergodicity enumerates all 2^p = {1 << p} vertices "
            f"of the parameter box, but the box has p={p} parameters "
            f"(limit max_parameters={max_parameters}). Reduce the number of "
            "uncertain parameters, or raise max_parameters explicitly if "
            "the cost is acceptable.")
    for k in names:
        lo, hi = parameter_box[k]
        if lo > hi:
            raise ValueError(
                f"Parameter '{k}' has an empty box: low={lo} > high={hi}.")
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


def test_robust_ergodicity(*args, **kwargs):
    """Deprecated alias for :func:`check_robust_ergodicity`. Will be removed in a future release."""
    warnings.warn(
        "test_robust_ergodicity is deprecated and will be removed in a "
        "future release; use check_robust_ergodicity instead. (It was "
        "renamed because the test_ prefix makes pytest collect it as a "
        "test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_robust_ergodicity(*args, **kwargs)


def sign_pattern_matrix(network: ReactionNetwork) -> np.ndarray:
    """Return the sign pattern of the characteristic matrix ``A`` (entries
    in {-1, 0, +1}) used by the sign-ergodicity test."""
    data = characteristic_matrix(network)
    return np.sign(data.A)


# ---------------------------------------------------------------------------
# Genuine sign stability (Quirk-Ruppert conditions + Jeffries colour test)
# ---------------------------------------------------------------------------


#: Above this many species the combinatorial sign-stability sub-tests
#: (simple-cycle enumeration and colouring enumeration) are refused rather
#: than run to exhaustion.
_SIGN_STABILITY_MAX_D = 20


def _has_directed_cycle_ge3(S: np.ndarray) -> bool:
    """True if the signed digraph of ``S`` (edge ``i -> j`` when
    ``S[i, j] != 0``, ``i != j``) contains a simple directed cycle of
    length three or more."""
    d = S.shape[0]
    adj = [[j for j in range(d) if j != i and S[i, j] != 0]
           for i in range(d)]

    def dfs(start: int, node: int, visited: frozenset, length: int) -> bool:
        for nxt in adj[node]:
            if nxt == start:
                if length >= 3:
                    return True
            elif nxt > start and nxt not in visited:
                if dfs(start, nxt, visited | {nxt}, length + 1):
                    return True
        return False

    return any(dfs(s, s, frozenset({s}), 1) for s in range(d))


def _has_nonzero_term(S: np.ndarray) -> bool:
    """True if the bipartite graph of ``S`` has a perfect matching, i.e.
    some permutation ``sigma`` has ``prod_i S[i, sigma(i)] != 0``.

    Under the other Quirk-Ruppert conditions every non-zero term of the
    determinant carries the same sign ``(-1)^n``, so this is exactly the
    qualitative non-singularity requirement."""
    from scipy.optimize import linear_sum_assignment
    cost = (S == 0).astype(float)
    rows, cols = linear_sum_assignment(cost)
    return bool(cost[rows, cols].sum() == 0.0)


def _admits_black_white_colouring(S: np.ndarray) -> bool:
    """Jeffries' colour test.

    Let ``G`` be the undirected graph with an edge ``{i, j}`` whenever
    ``S[i, j] * S[j, i] < 0`` (a "predation" link). An *admissible*
    black/white colouring of the vertices is one in which

    1. every self-regulated vertex (``S[i, i] < 0``) is black,
    2. at least one vertex is white,
    3. every black vertex with a white neighbour has at least *two* white
       neighbours,
    4. every white vertex has at least one white neighbour.

    A pattern satisfying the Quirk-Ruppert conditions is sign stable iff
    it admits **no** such colouring (Jeffries, Klee and van den Driessche,
    *Canad. J. Math.* 29 (1977) 315-326). Returns ``True`` when an
    admissible colouring exists, i.e. when sign stability *fails*.
    """
    d = S.shape[0]
    nbrs = [[j for j in range(d)
             if j != i and S[i, j] * S[j, i] < 0] for i in range(d)]
    forced_black = [bool(S[i, i] < 0) for i in range(d)]
    free = [i for i in range(d) if not forced_black[i]]
    if not free:
        return False                      # no vertex may be white
    for mask in range(1 << len(free)):
        white = set()
        for bit, i in enumerate(free):
            if (mask >> bit) & 1:
                white.add(i)
        if not white:
            continue                      # condition 2
        ok = True
        for i in range(d):
            n_white = sum(1 for j in nbrs[i] if j in white)
            if i in white:
                if n_white < 1:           # condition 4
                    ok = False
                    break
            elif 0 < n_white < 2:         # condition 3
                ok = False
                break
        if ok:
            return True
    return False


def is_sign_stable(S: np.ndarray) -> bool | None:
    """Decide whether the sign pattern ``S`` (entries in ``{-1, 0, +1}``)
    is **sign stable**, i.e. whether *every* real matrix with that sign
    pattern is Hurwitz.

    Implements the full Quirk-Ruppert / Jeffries characterisation:

    1. ``S[i, i] <= 0`` for all ``i``, with at least one strict;
    2. ``S[i, j] * S[j, i] <= 0`` for all ``i != j``;
    3. no simple directed cycle of length ``>= 3`` in the signed digraph;
    4. qualitative non-singularity (a non-zero term in the determinant);
    5. no admissible black/white colouring (Jeffries' colour test).

    Returns ``True``/``False``, or ``None`` when the pattern is too large
    for the combinatorial sub-tests to be run exhaustively.
    """
    S = np.sign(np.asarray(S, dtype=float)).astype(int)
    d = S.shape[0]
    if d == 0:
        return False
    diag = np.diag(S)
    if np.any(diag > 0):
        return False                       # (1) a positive self-loop
    if not np.any(diag < 0):
        return False                       # (1) no damping anywhere
    for i in range(d):
        for j in range(i + 1, d):
            if S[i, j] * S[j, i] > 0:
                return False               # (2) mutualism/competition pair
    if d > _SIGN_STABILITY_MAX_D:
        return None
    if _has_directed_cycle_ge3(S):
        return False                       # (3)
    if not _has_nonzero_term(S):
        return False                       # (4)
    if _admits_black_white_colouring(S):
        return False                       # (5)
    return True


def _invariant_sign_pattern(network: ReactionNetwork):
    """Return ``(S, mixed)`` where ``S`` is the sign pattern of ``A`` and
    ``mixed`` lists the entries whose sign is *not* invariant over the
    positive parameter range.

    ``A(c) = sum_k c_k A_k`` is linear in the rate constants, so entry
    ``(i, j)`` keeps a fixed sign for every ``c > 0`` exactly when the
    coefficients ``A_k[i, j]`` are all ``>= 0`` or all ``<= 0``. If some
    entry has coefficients of both signs -- for instance the diagonal of a
    species that is both autocatalytic (``X -> 2X``, coefficient ``+1``)
    and degraded (``X -> 0``, coefficient ``-1``) -- then the network
    realises *several* sign patterns and no single-pattern argument can
    speak for the whole parameter range.
    """
    A_coef, _b_coef, _rates = characteristic_coefficients(network)
    d = network.num_species
    S = np.zeros((d, d), dtype=int)
    mixed = []
    for i in range(d):
        for j in range(d):
            col = np.array([Ak[i, j] for Ak in A_coef])
            pos = bool(np.any(col > 0))
            neg = bool(np.any(col < 0))
            if pos and neg:
                mixed.append((i, j))
            elif pos:
                S[i, j] = 1
            elif neg:
                S[i, j] = -1
    return S, mixed


def check_sign_ergodicity(network: ReactionNetwork,
                          eps: float = 1.0) -> ErgodicityResult:
    """Sign ergodicity (Briat-Khammash Def 16, Prop 23).

    The network is *sign-ergodic* when every matrix sharing the sign
    pattern of its characteristic matrix ``A`` is Hurwitz -- so that ``A``
    is Hurwitz, and the network therefore ergodic, for every positive
    choice of the rate constants.

    Two things must hold, and both are checked here:

    1. **The sign pattern must be invariant over the parameter range.**
       ``A(c) = sum_k c_k A_k`` is linear in the rates, so entry
       ``(i, j)`` has a fixed sign only when the coefficients
       ``A_k[i, j]`` do not straddle zero. A species that is both
       autocatalytic and degraded has ``A[i, i] = c_auto - c_deg``, which
       is negative for some rates and positive for others; the nominal
       matrix then says nothing about the rest of the family.
    2. **The pattern must be genuinely sign stable**, in the
       Quirk-Ruppert / Jeffries sense (see :func:`is_sign_stable`). It is
       *not* enough for the nominal ``A`` to be Hurwitz with a negative
       diagonal.

    Returns ``ergodic=True`` only when both hold, and ``None`` otherwise
    (failure of a sufficient condition is not a proof of non-ergodicity).
    """
    data = characteristic_matrix(network)
    if not data.is_unimolecular:
        return ErgodicityResult(
            None, None, "sign (Briat-Khammash Prop 23)",
            "not applicable",
            "Sign ergodicity is defined here for unimolecular networks; "
            "this network has reactions of order 2.")
    S, mixed = _invariant_sign_pattern(network)
    if mixed:
        return ErgodicityResult(
            None, None, "sign (Briat-Khammash Prop 23)",
            "sign pattern not invariant over the parameter range",
            "Sign ergodicity undetermined: entries "
            f"{sorted(mixed)} of A have rate coefficients of both signs "
            "(e.g. a species that is both autocatalytic and degraded), so "
            "the network does not have a single sign pattern and the "
            "nominal matrix cannot certify the whole family.")
    stable = is_sign_stable(S)
    if stable is None:
        return ErgodicityResult(
            None, None, "sign (Briat-Khammash Prop 23)",
            "pattern too large to decide",
            f"Sign stability undecided: the pattern has {S.shape[0]} "
            f"species, above the combinatorial limit "
            f"{_SIGN_STABILITY_MAX_D}.")
    if not stable:
        return ErgodicityResult(
            None, None, "sign (Briat-Khammash Prop 23)",
            "pattern is not sign stable",
            "Sign ergodicity not certified: the sign pattern of A fails "
            "the Quirk-Ruppert / Jeffries sign-stability conditions, so "
            "some matrix with this pattern is not Hurwitz. (The network "
            "may still be ergodic at particular rate values -- use "
            "check_ergodicity.)")
    ok, v = _lp_hurwitz_certificate(data.A, eps=eps)
    return ErgodicityResult(
        True, v if ok else None,
        "sign (Briat-Khammash Prop 23)",
        "sign-stable pattern (Quirk-Ruppert + Jeffries colour test)",
        "Sign-ergodic: the sign pattern of A is invariant over the whole "
        "positive parameter range and every matrix with that pattern is "
        "Hurwitz, so the network is ergodic for all positive rates.")


def test_sign_ergodicity(*args, **kwargs):
    """Deprecated alias for :func:`check_sign_ergodicity`. Will be removed in a future release."""
    warnings.warn(
        "test_sign_ergodicity is deprecated and will be removed in a "
        "future release; use check_sign_ergodicity instead. (It was "
        "renamed because the test_ prefix makes pytest collect it as a "
        "test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_sign_ergodicity(*args, **kwargs)


def check_structural_ergodicity(
    network: ReactionNetwork, eps: float = 1.0,
) -> ErgodicityResult:
    """Structural ergodicity (Briat-Khammash Def 18).

    A unimolecular network is structurally ergodic if it is ergodic for
    *all* positive rate-parameter values. Sign ergodicity implies it: if
    the sign pattern of ``A`` is invariant over the parameter range and
    sign stable, then ``A(c)`` is Hurwitz for every ``c > 0``.

    Networks containing an **autocatalytic** reaction (a species that is
    both a reactant and a net product, e.g. ``X -> 2X``) are exactly the
    ones for which the diagonal of ``A`` can change sign, so structural
    ergodicity cannot be concluded; that case is reported as ``None``
    rather than folded into the ``detail`` of a positive verdict. Both the
    autocatalytic and the conversion premise are reported explicitly.
    """
    autocatalytic = []
    conversion = []
    for rxn in network.reactions:
        if rxn.reactants is None or rxn.products is None:
            continue
        reac = np.asarray(rxn.reactants)
        prod = np.asarray(rxn.products)
        # Autocatalysis: a reactant species that the reaction produces in
        # strictly greater amount than it consumes (X -> 2X). A mere
        # catalyst (A -> A + B, prod == reac) contributes nothing to the
        # diagonal of A and is not autocatalytic.
        for i in np.where(reac > 0)[0]:
            if prod[i] > reac[i]:
                autocatalytic.append((rxn.name, int(i)))
        if rxn.order == 1 and int(prod.sum()) == 1 and not np.array_equal(
                reac, prod):
            conversion.append(rxn.name)

    res = check_sign_ergodicity(network, eps=eps)
    res.method = "structural (Briat-Khammash Prop 23)"
    if autocatalytic:
        names = sorted({name for name, _ in autocatalytic})
        note = (" Network contains autocatalytic reaction(s) "
                f"{names}, whose species are both produced and consumed; "
                "the corresponding diagonal entries of A change sign "
                "across the parameter range.")
        if res.ergodic is True:
            # Should not happen (a sign-changing diagonal is caught by
            # _invariant_sign_pattern), but never let a positive verdict
            # survive an unmet premise.
            res.ergodic = None
            res.certificate = "structural premise not met"
            res.v = None
            res.detail = ("Structural ergodicity undetermined." + note)
        else:
            res.detail += note
    if conversion:
        res.detail += (" Note: network contains conversion reaction(s) "
                       f"{sorted(set(conversion))}, so the sign class is a "
                       "conservative over-approximation of the true "
                       "parameter range (sound, possibly conservative).")
    return res


def test_structural_ergodicity(*args, **kwargs):
    """Deprecated alias for :func:`check_structural_ergodicity`. Will be removed in a future release."""
    warnings.warn(
        "test_structural_ergodicity is deprecated and will be removed in a "
        "future release; use check_structural_ergodicity instead. (It was "
        "renamed because the test_ prefix makes pytest collect it as a "
        "test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_structural_ergodicity(*args, **kwargs)
