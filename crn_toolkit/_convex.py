"""
Convex-optimization backends for the analysis tools.

The Foster-Lyapunov and RLF tests reduce to linear programs (LP),
semidefinite programs (SDP), or copositive programs relaxed to SDP.
Different deployments have different solver stacks available, so this
module provides a thin abstraction with three tiers, selected
automatically (or forced by the caller):

* ``"cvxpy"``  -- uses cvxpy with whatever conic solver is installed
  (CLARABEL, SCS, MOSEK, ...). Required for genuine SDP and copositive
  programs. Detected at import.
* ``"scipy"``  -- a dependency-light fallback. LPs go through
  ``scipy.optimize.linprog``. SDP feasibility ``M(v) <= 0`` with ``M``
  affine in ``v`` is handled by an eigenvalue cutting-plane method
  (outer approximation): repeatedly solve an LP, find the most-violated
  eigenvector of the incumbent, and add the linear cut
  ``u^T M(v) u <= 0`` until the minimum eigenvalue is non-negative or a
  step budget is exhausted. This converges for the small dense matrices
  that arise from species-indexed M(v).
* ``"lp"``     -- LP-only. SDP/copositive requests raise
  ``BackendUnavailable``.

The copositivity relaxation (a matrix is copositive if
``y^T M y >= 0`` for all ``y >= 0``) is relaxed, following the standard
Parrilo/de-Klerk-Pasechnik zero-order relaxation, to: ``M = P + N`` with
``P`` positive semidefinite and ``N`` entrywise non-negative. This
``SDP + NN`` (nonnegative) relaxation is exactly the "relaxing
copositivity by SDP + NN" requested, and is sufficient (not necessary)
for copositivity. It needs the cvxpy backend.

All routines return plain NumPy arrays and Python floats so the callers
never see cvxpy objects.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .exceptions import DependencyError

try:  # optional, enables SDP and copositive programs
    import cvxpy as cp
    _HAVE_CVXPY = True
except Exception:  # pragma: no cover - exercised only without cvxpy
    _HAVE_CVXPY = False

from scipy.optimize import linprog


class BackendUnavailable(DependencyError, RuntimeError):
    """Raised when a requested program type is not supported by the
    selected backend (e.g. an SDP requested with the LP-only backend).

    Inherits from both :class:`~crn_toolkit.exceptions.DependencyError`
    (hence :class:`ImportError`) and :class:`RuntimeError`, so it is
    catchable as any of those and as
    :class:`~crn_toolkit.exceptions.CRNToolkitError`."""


def available_backends() -> list[str]:
    """Return the list of usable backend names, best first."""
    backends = []
    if _HAVE_CVXPY:
        backends.append("cvxpy")
    backends.append("scipy")
    backends.append("lp")
    return backends


def resolve_backend(backend: str | None) -> str:
    """Resolve ``backend`` (possibly ``None`` or ``"auto"``) to a concrete
    backend name, validating availability."""
    if backend in (None, "auto"):
        return available_backends()[0]
    if backend == "cvxpy" and not _HAVE_CVXPY:
        raise BackendUnavailable(
            "cvxpy backend requested but cvxpy is not installed. "
            "Install with `pip install cvxpy`, or use backend='scipy'."
        )
    if backend not in ("cvxpy", "scipy", "lp"):
        raise ValueError(f"Unknown backend '{backend}'.")
    return backend


@dataclass
class LPResult:
    feasible: bool
    x: np.ndarray | None
    objective: float | None
    message: str = ""


# ---------------------------------------------------------------------------
# Linear programs
# ---------------------------------------------------------------------------


def solve_lp(
    c: np.ndarray | None,
    A_ub: np.ndarray | None = None,
    b_ub: np.ndarray | None = None,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
    bounds=None,
    backend: str | None = None,
) -> LPResult:
    """Solve ``min c^T x  s.t. A_ub x <= b_ub, A_eq x = b_eq, bounds``.

    A pure feasibility problem is requested by passing ``c=None`` (an
    all-zero objective is used). Uses ``scipy.optimize.linprog`` with the
    HiGHS solver for every backend (LPs do not need cvxpy).
    """
    n = _infer_n(c, A_ub, A_eq, bounds)
    if c is None:
        c = np.zeros(n)
    res = linprog(
        c=np.asarray(c, dtype=float),
        A_ub=_as2d(A_ub), b_ub=_as1d(b_ub),
        A_eq=_as2d(A_eq), b_eq=_as1d(b_eq),
        bounds=bounds, method="highs",
    )
    if res.success:
        return LPResult(True, np.asarray(res.x, dtype=float),
                        float(res.fun), res.message)
    return LPResult(False, None, None, res.message)


def _infer_n(c, A_ub, A_eq, bounds) -> int:
    if c is not None:
        return len(np.atleast_1d(c))
    for A in (A_ub, A_eq):
        if A is not None:
            return np.asarray(A).shape[1]
    if bounds is not None:
        return len(bounds)
    raise ValueError("Cannot infer the number of LP variables.")


def _as2d(A):
    return None if A is None else np.atleast_2d(np.asarray(A, dtype=float))


def _as1d(b):
    return None if b is None else np.atleast_1d(np.asarray(b, dtype=float))


# ---------------------------------------------------------------------------
# SDP feasibility:  find v > 0 (or in a cone) with sum_i v_i M_i  <= 0
# ---------------------------------------------------------------------------


def solve_sdp_feasibility(
    matrices: list[np.ndarray],
    constant: np.ndarray | None = None,
    positivity: np.ndarray | None = None,
    eq_A: np.ndarray | None = None,
    eq_b: np.ndarray | None = None,
    strict_eps: float = 1.0,
    backend: str | None = None,
    psd_tol: float = 1e-7,
    max_cuts: int = 200,
):
    """Find a vector ``v`` such that

        M(v) := constant + sum_i v_i * matrices[i]   is negative semidefinite,

    subject to ``v >= positivity * strict_eps`` (componentwise; pass a
    boolean/0-1 mask in ``positivity`` to force some entries strictly
    positive) and optional linear equalities ``eq_A v = eq_b``.

    Returns ``(feasible: bool, v: ndarray | None)``.

    With the cvxpy backend this is a true SDP. With the scipy backend it
    uses an eigenvalue cutting-plane outer approximation. The LP backend
    raises :class:`BackendUnavailable`.

    Notes
    -----
    ``psd_tol`` is a *numerical* acceptance tolerance, not a margin. The
    scipy cutting-plane path accepts ``v`` once the smallest eigenvalue of
    the symmetrised ``-M(v)`` is ``>= -psd_tol``, so a returned ``v`` may
    leave ``M(v)`` indefinite by up to ``psd_tol`` in absolute terms
    (default ``1e-7``, unscaled -- for matrices of large norm this is a
    proportionally weaker guarantee). The check is performed on the true
    ``eigh`` of the assembled matrix, never on the LP's outer
    approximation, so the failure mode is a slightly-indefinite accept
    rather than an unverified one. Callers needing a strict certificate
    should pass ``psd_tol=0.0`` (which may prevent termination within
    ``max_cuts``) or re-verify the returned ``v`` at their own tolerance.
    """
    backend = resolve_backend(backend)
    p = len(matrices)
    dim = matrices[0].shape[0]
    if constant is None:
        constant = np.zeros((dim, dim))

    if backend == "cvxpy":
        v = cp.Variable(p)
        M = constant + sum(v[i] * matrices[i] for i in range(p))
        constraints = [M << 0]
        if positivity is not None:
            mask = np.asarray(positivity, dtype=float)
            constraints.append(v >= mask * strict_eps)
        if eq_A is not None:
            constraints.append(np.asarray(eq_A, dtype=float) @ v
                               == np.asarray(eq_b, dtype=float))
        prob = cp.Problem(cp.Minimize(0), constraints)
        prob.solve()
        if prob.status in ("optimal", "optimal_inaccurate"):
            return True, np.asarray(v.value, dtype=float).ravel()
        return False, None

    if backend == "scipy":
        return _sdp_cutting_plane(
            matrices, constant, positivity, eq_A, eq_b,
            strict_eps, psd_tol, max_cuts,
        )

    raise BackendUnavailable(
        "SDP feasibility requires the 'cvxpy' or 'scipy' backend; "
        "the 'lp' backend cannot handle semidefinite constraints."
    )


def _sdp_cutting_plane(matrices, constant, positivity, eq_A, eq_b,
                       strict_eps, psd_tol, max_cuts):
    """Eigenvalue cutting-plane outer approximation for ``M(v) <= 0``.

    We seek ``v`` with ``-M(v)`` PSD. Maintain a set of linear cuts
    ``u_t^T M(v) u_t <= 0`` (each PSD violation gives one), and an LP that
    finds a ``v`` satisfying the cuts plus the sign/equality constraints.
    Iterate until the smallest eigenvalue of ``-M(v)`` is ``>= -psd_tol``.
    """
    p = len(matrices)
    dim = matrices[0].shape[0]
    # Bound the box to keep the LP bounded; v lives in a normalised range.
    lo = np.where(np.asarray(positivity, dtype=float) > 0, strict_eps, -1e3) \
        if positivity is not None else np.full(p, -1e3)
    hi = np.full(p, 1e3)
    bounds = list(zip(lo, hi))

    cut_rows: list[np.ndarray] = []
    cut_rhs: list[float] = []
    # Objective: push v into the interior by maximising the margin t where
    # u^T M(v) u <= -t for all current cuts. We fold t in as an extra var.
    for _ in range(max_cuts):
        # Variables [v (p), t (1)]; maximise t  => minimise -t.
        c = np.zeros(p + 1)
        c[-1] = -1.0
        A_ub = []
        b_ub = []
        for row, rhs in zip(cut_rows, cut_rhs):
            # row . v + t <= rhs   (t tightens the cut)
            A_ub.append(np.concatenate([row, [1.0]]))
            b_ub.append(rhs)
        A_eq = None
        b_eq = None
        if eq_A is not None:
            eq_A2 = np.hstack([np.asarray(eq_A, dtype=float),
                               np.zeros((np.asarray(eq_A).shape[0], 1))])
            A_eq = eq_A2
            b_eq = np.asarray(eq_b, dtype=float)
        vbounds = bounds + [(None, 10.0)]  # cap t
        res = linprog(
            c=c,
            A_ub=np.array(A_ub) if A_ub else None,
            b_ub=np.array(b_ub) if b_ub else None,
            A_eq=A_eq, b_eq=b_eq, bounds=vbounds, method="highs",
        )
        if not res.success:
            return False, None
        v = res.x[:p]
        M = constant + sum(v[i] * matrices[i] for i in range(p))
        # We want M <= 0, i.e. -M PSD. Check smallest eigenvalue of -M.
        w, V = np.linalg.eigh(-(M + M.T) / 2.0)
        if w[0] >= -psd_tol:
            return True, np.asarray(v, dtype=float)
        # Most violated direction: eigenvector of the smallest eigenvalue.
        u = V[:, 0]
        # Cut: u^T M(v) u <= 0  =>  sum_i v_i (u^T M_i u) <= -(u^T C u)
        row = np.array([u @ matrices[i] @ u for i in range(p)])
        rhs = -(u @ constant @ u)
        cut_rows.append(row)
        cut_rhs.append(rhs)
    return False, None


# ---------------------------------------------------------------------------
# Copositive relaxation:  M(v) copositive  <-  M(v) = PSD + nonnegative
# ---------------------------------------------------------------------------


def solve_copositive_relaxation(
    matrices: list[np.ndarray],
    constant: np.ndarray | None = None,
    positivity: np.ndarray | None = None,
    eq_A: np.ndarray | None = None,
    eq_b: np.ndarray | None = None,
    strict_eps: float = 1.0,
    sense: str = "copositive",
    backend: str | None = None,
):
    """Certify ``M(v)`` (co/negative-)positive via the SDP+NN relaxation.

    ``sense="copositive"`` searches for ``v`` such that ``M(v)`` is
    copositive, certified by a decomposition ``M(v) = P + N`` with
    ``P >= 0`` (PSD) and ``N`` entrywise ``>= 0`` (the zero-order
    Parrilo / de Klerk-Pasechnik relaxation). ``sense="cononnegative"``
    (the relevant one for drift conditions) searches for ``-M(v)``
    copositive, i.e. ``M(v)`` "co-negative": ``y^T M(v) y <= 0`` for all
    ``y >= 0``, by decomposing ``-M(v) = P + N``.

    This is a sufficient condition: SDP+NN copositive certificates exist
    for all copositive matrices of size <= 4 (Diananda), and form an
    inner approximation of the copositive cone in general.

    Requires the cvxpy backend; raises :class:`BackendUnavailable`
    otherwise. Returns ``(feasible, v)``.
    """
    backend = resolve_backend(backend)
    if backend != "cvxpy":
        raise BackendUnavailable(
            "Copositive SDP+NN relaxation requires the 'cvxpy' backend."
        )
    p = len(matrices)
    dim = matrices[0].shape[0]
    if constant is None:
        constant = np.zeros((dim, dim))

    v = cp.Variable(p)
    P = cp.Variable((dim, dim), PSD=True)
    N = cp.Variable((dim, dim), nonneg=True)
    M = constant + sum(v[i] * matrices[i] for i in range(p))
    target = M if sense == "copositive" else -M
    # Symmetrise: decomposition applies to the symmetric part.
    constraints = [target == P + N]
    if positivity is not None:
        mask = np.asarray(positivity, dtype=float)
        constraints.append(v >= mask * strict_eps)
    if eq_A is not None:
        constraints.append(np.asarray(eq_A, dtype=float) @ v
                           == np.asarray(eq_b, dtype=float))
    prob = cp.Problem(cp.Minimize(0), constraints)
    prob.solve()
    if prob.status in ("optimal", "optimal_inaccurate"):
        return True, np.asarray(v.value, dtype=float).ravel()
    return False, None


# ---------------------------------------------------------------------------
# Common-Lyapunov LP feasibility for the RLF analysis
# ---------------------------------------------------------------------------


def solve_lp_feasibility(
    A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=None,
    backend: str | None = None,
) -> LPResult:
    """Convenience wrapper: pure LP feasibility (zero objective)."""
    return solve_lp(None, A_ub, b_ub, A_eq, b_eq, bounds, backend)
