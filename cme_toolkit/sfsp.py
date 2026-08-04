"""
Stationary Finite State Projection (sFSP) algorithm of Gupta, Mikelson &
Khammash (2017, arXiv:1704.07259).

Where standard FSP routes outgoing transitions to an absorbing state and is
therefore useless in the t -> infinity limit, sFSP redirects outgoing
transitions to a designated state inside the truncation. The resulting
projected CTMC is a finite irreducible chain whose unique stationary
distribution approximates the true stationary distribution arbitrarily well
as the truncation expands.

The convergence diagnostic is
    gamma_n = r_out * beta_n,
where ``r_out`` is the total outgoing rate evaluated at the projected
stationary distribution and ``beta_n`` is a scaling that grows with the
truncation (the paper recommends a bound on a Foster-Lyapunov function).

Note that ``gamma_n`` is a *heuristic* stopping criterion with the default
``beta_fn`` of this module, NOT a certified error bound of the kind that
``FSPResult.leaked`` provides for transient FSP. It becomes a genuine bound
only when ``beta_fn`` is derived from an actual Foster-Lyapunov drift
condition for the network; see :mod:`cme_toolkit.foster_lyapunov`.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .exceptions import ConvergenceError, StateSpaceError, TruncationError
from .network import ReactionNetwork
from .operator import Boundary, build_generator, outflow_rate
from .statespace import (
    RectangularStateSpace,
    StateSpace,
    TrapezoidalStateSpace,
)


@dataclass
class SFSPResult:
    """Output of an sFSP run.

    Attributes
    ----------
    p : ndarray
        Stationary distribution over the truncated state space.
    state_space : StateSpace
        Truncation used.
    gamma : float
        Convergence factor ``r_out * beta_n`` at termination.

        .. warning::
           Unlike :attr:`cme_toolkit.fsp.FSPResult.leaked`, which is a
           certified upper bound on the FSP error, ``gamma`` is a **heuristic
           convergence diagnostic and not an error bound** whenever
           ``certified`` is False. With the default ``beta_fn`` the factor
           ``beta_n`` is ``max_x sum_k x_k`` over the truncation, which uses
           none of the actual Foster-Lyapunov drift constants of the network.
           It is a useful stopping criterion, but it certifies nothing. To
           obtain the genuine bound of Gupta et al. (2017), supply
           ``beta_fn`` derived from a real Foster-Lyapunov drift condition
           (see :mod:`cme_toolkit.foster_lyapunov`).
    outflow_rate : float
        Total redirected-mass rate ``r_out`` at the projected stationary.
        This quantity *is* computed exactly.
    iterations : int
        Number of truncation expansions performed.
    certified : bool
        True only if the user supplied a ``beta_fn``, i.e. ``gamma`` may be
        a genuine error bound. False when the heuristic default was used.
    """

    p: np.ndarray
    state_space: StateSpace
    gamma: float
    outflow_rate: float
    iterations: int
    certified: bool = False


# ---------------------------------------------------------------------------
# Stationary distribution of a single (already-built) generator


_SINGULAR_MSG = (
    "The generator is singular beyond the single redundancy expected of a "
    "CTMC: the truncation is not irreducible under the sFSP redirection, so "
    "the stationary distribution is not unique. Check that every state in "
    "the truncation can reach the designated state (conservation laws such "
    "as A <-> B split a rectangular truncation into disconnected level "
    "sets; try truncation='trapezoidal', or pick a truncation compatible "
    "with the network's conservation laws)."
)


def stationary_distribution(
    A: sp.spmatrix,
    initial_guess: np.ndarray | None = None,
    method: str = "solve",
    tol: float = 1e-12,
    check_convention: bool = True,
    residual_tol: float = 1e-6,
) -> np.ndarray:
    """Solve ``A pi = 0`` with ``1^T pi = 1`` for a finite-state CTMC.

    Convention: ``A[i, j]`` is the rate from state ``j`` to state ``i``, so
    **column** sums of ``A`` are zero and the stationary distribution lies
    in the *right* nullspace of ``A`` (equivalently, the left nullspace of
    ``A^T``). Much of the CTMC literature uses the transposed (row-source)
    convention; passing a transposed generator here would return a
    normalized, plausible-looking but entirely wrong vector, so the column
    sums are checked on entry unless ``check_convention`` is False.

    Parameters
    ----------
    A : sparse matrix, shape (N, N)
    initial_guess : ndarray, optional
        Starting vector for the iterative solver.
    method : {'solve', 'eigs'}
        ``'solve'`` replaces one row of A with the normalization constraint
        and solves the resulting square sparse system directly. Robust and
        usually fastest for moderate N.
        ``'eigs'`` uses ARPACK shift-invert to find the eigenvector of A
        with eigenvalue closest to zero.
    tol : float
        Tolerance for the iterative solver.
    check_convention : bool
        Verify that the column sums of ``A`` vanish, catching a generator
        supplied in the row-source convention.
    residual_tol : float
        The solution is rejected if the scaled residual
        ``||A pi||_inf / ||A||_inf`` exceeds this value.

    Returns
    -------
    pi : ndarray, shape (N,)
        Non-negative entries summing to 1.

    Raises
    ------
    RuntimeError
        If ``A`` is singular beyond the single expected redundancy (the
        truncation is not irreducible), or if the computed vector fails the
        residual check.
    ValueError
        If ``A`` is not square, or its column sums are not zero.
    """
    A = A.tocsr()
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square; got shape {A.shape}.")
    n = A.shape[0]

    scale = float(abs(A).sum(axis=0).max()) if A.nnz else 0.0
    if check_convention and scale > 0:
        col_defect = float(np.abs(np.asarray(A.sum(axis=0)).ravel()).max())
        if col_defect > 1e-8 * scale:
            raise ValueError(
                f"The columns of A do not sum to zero (max |column sum| = "
                f"{col_defect:g}, matrix scale {scale:g}). This function "
                "uses the column-source convention A[i, j] = rate j -> i, as "
                "produced by build_generator. If your generator uses the "
                "row-source convention, pass A.T (or set "
                "check_convention=False if the defect is intentional)."
            )

    if method == "solve":
        # Replace one row of A by 1^T (normalization), set RHS entry to 1.
        # The remaining N-1 rows of A enforce A pi = 0; since column sums
        # of A are zero, exactly one equation is redundant.
        A_aug = A.tolil()
        # Pick the row whose corresponding state has the largest expected
        # probability if a guess is provided; otherwise just use row 0.
        replace_row = 0
        if initial_guess is not None:
            replace_row = int(np.argmax(np.asarray(initial_guess)))
        A_aug[replace_row, :] = 1.0
        rhs = np.zeros(n)
        rhs[replace_row] = 1.0
        # A rank-deficient system makes spsolve emit a MatrixRankWarning and
        # return an all-NaN vector. Left unchecked the NaNs propagate through
        # the normalization below (``nan <= 0`` is False, and np.clip keeps
        # NaN), so the caller receives a silent all-NaN "distribution".
        with warnings.catch_warnings():
            warnings.simplefilter("error", spla.MatrixRankWarning)
            try:
                pi = spla.spsolve(A_aug.tocsr(), rhs)
            except spla.MatrixRankWarning:
                raise TruncationError(_SINGULAR_MSG) from None
        if not np.all(np.isfinite(pi)):
            raise TruncationError(_SINGULAR_MSG)
    elif method == "eigs":
        try:
            v0 = initial_guess
            if v0 is None:
                v0 = np.ones(n) / n
            else:
                v0 = np.asarray(v0).astype(float)
                v0 = v0 / max(np.linalg.norm(v0), 1e-300)
            # Find eigenvector of A with smallest-magnitude eigenvalue.
            # A is singular, so shift-invert with sigma=0 fails; use a tiny
            # shift.
            with warnings.catch_warnings():
                # For tiny N, ARPACK warns and then refuses (k >= N - 1);
                # the fallback below handles it, so don't alarm the user.
                warnings.simplefilter("ignore", RuntimeWarning)
                vals, vecs = spla.eigs(
                    A,
                    k=1,
                    sigma=1e-10,
                    v0=v0,
                    tol=tol,
                    maxiter=10 * n,
                )
            # The eigenvalue must be the zero one; anything else means we
            # converged to the wrong end of the spectrum.
            if abs(vals[0]) > 1e-6 * max(scale, 1.0):
                raise ConvergenceError(
                    f"eigs converged to eigenvalue {vals[0]:g}, which is not "
                    f"zero relative to ||A||_1 = {scale:g}."
                )
            pi = np.real(vecs[:, 0])
        except (spla.ArpackNoConvergence, RuntimeError, TypeError,
                ValueError):
            # ARPACK also refuses k >= N - 1 outright (TypeError) for very
            # small N, and rejects some shapes with ValueError; the direct
            # solve handles all of these.
            return stationary_distribution(
                A, initial_guess, method="solve", tol=tol,
                check_convention=False, residual_tol=residual_tol,
            )
    else:
        raise ValueError(f"Unknown method '{method}'.")

    if not np.all(np.isfinite(pi)):
        raise TruncationError(_SINGULAR_MSG)

    # Normalize and clip tiny negative numerical noise. Anything more than
    # numerical noise indicates a bad solve, so check before clipping.
    if pi.sum() < 0:
        pi = -pi
    neg = -min(float(pi.min()), 0.0)
    if neg > 1e-8 * max(float(np.abs(pi).max()), 1e-300):
        raise TruncationError(
            f"Stationary solver returned a vector with a significantly "
            f"negative entry ({-neg:g}); the generator is likely not a valid "
            "irreducible CTMC generator on this truncation."
        )
    pi = np.clip(pi, 0, None)
    total = pi.sum()
    if total <= 0:
        raise ConvergenceError("Stationary solver returned a zero vector.")
    pi = pi / total

    # Residual check: pi must actually lie in the nullspace of A.
    if scale > 0:
        resid = float(np.abs(A @ pi).max()) / scale
        if resid > residual_tol:
            raise ConvergenceError(
                f"Stationary solve failed the residual check: "
                f"||A pi||_inf / ||A||_inf = {resid:g} > {residual_tol:g}."
            )
    return pi


# ---------------------------------------------------------------------------
# Adaptive sFSP loop


def solve_sfsp(
    network: ReactionNetwork,
    designated_state: np.ndarray,
    tolerance: float = 1e-6,
    truncation: str = "rectangular",
    initial_shape: tuple | None = None,
    max_shape: tuple | None = None,
    expansion_step: int = 4,
    initial_sum_high: int | None = None,
    max_sum_high: int | None = None,
    sum_low: int = 0,
    beta_fn: Callable[[StateSpace], float] | None = None,
    max_iterations: int = 30,
    verbose: bool = False,
) -> SFSPResult:
    """Compute an approximate stationary distribution.

    Parameters
    ----------
    network : ReactionNetwork
    designated_state : array-like
        State to which all outgoing transitions are redirected.
    tolerance : float
        Stop when the convergence factor ``gamma`` falls below this value.

        .. warning::
           Despite the name, this is **not** a certified error tolerance
           unless ``beta_fn`` is supplied (see below). With the default
           ``beta_fn`` the returned ``gamma`` is a heuristic convergence
           diagnostic only; the true L1 error may be larger. Contrast
           :func:`cme_toolkit.fsp.solve_fsp`, whose ``leaked`` is a genuine
           certified bound.
    truncation : {'rectangular', 'trapezoidal'}
        Family of truncations to expand through.
    initial_shape, max_shape, expansion_step : tuple, tuple, int
        Used by the rectangular family. ``shape`` grows by ``expansion_step``
        along every axis (saturating at ``max_shape`` if supplied).
    initial_sum_high, max_sum_high, sum_low : int
        Used by the trapezoidal family. The upper sum bound starts at
        ``initial_sum_high`` and grows by ``expansion_step`` each iteration.
    beta_fn : callable, optional
        Function ``state_space -> float`` defining the scaling that appears
        in the convergence factor ``gamma = r_out * beta``. The default is
        ``max_x sum_k x_k`` over the truncation: a heuristic stand-in that
        merely *mimics* the shape of the linear Foster-Lyapunov bound of
        Gupta et al., using none of the network's actual drift constants
        ``(c, b)``. Supplying a ``beta_fn`` computed from a genuine
        Foster-Lyapunov drift condition (see
        :mod:`cme_toolkit.foster_lyapunov`) is what turns ``gamma`` into a
        real bound; doing so sets ``SFSPResult.certified`` to True.
    max_iterations : int
        Hard cap on the number of expansions. Must be >= 1.
    verbose : bool
        Print progress.

    Returns
    -------
    SFSPResult

    Notes
    -----
    ``SFSPResult.gamma`` is a convergence diagnostic, not a certified error
    bound, unless ``beta_fn`` comes from a genuine Foster-Lyapunov bound.
    See the warning on ``tolerance`` above.
    """
    d = network.num_species
    designated_state = np.asarray(designated_state, dtype=np.int64)
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1.")

    if truncation == "rectangular":
        if initial_shape is None:
            initial_shape = tuple(
                max(int(2 * x) + 1, 8) for x in designated_state
            )
        shape = list(initial_shape)
        for k in range(d):
            shape[k] = max(shape[k], int(designated_state[k]) + 1)
        space_iter = _rectangular_iter(shape, expansion_step, max_shape,
                                       max_iterations)
    elif truncation == "trapezoidal":
        if initial_sum_high is None:
            initial_sum_high = int(designated_state.sum()) + 8
        space_iter = _trapezoidal_iter(
            d=d,
            sum_low=sum_low,
            sum_high0=initial_sum_high,
            step=expansion_step,
            max_sum_high=max_sum_high,
            max_iterations=max_iterations,
        )
    else:
        raise ValueError(f"Unknown truncation '{truncation}'.")

    certified = beta_fn is not None
    if beta_fn is None:
        beta_fn = _default_beta

    prev_pi: np.ndarray | None = None
    prev_states: np.ndarray | None = None
    gamma = float("nan")

    for it, state_space in enumerate(space_iter):
        if state_space.index(designated_state) < 0:
            raise StateSpaceError(
                "designated_state lies outside the current truncation."
            )

        A = build_generator(
            network, state_space,
            boundary=Boundary.SFSP,
            designated_state=designated_state,
        )

        # Use the previous distribution as a starting vector, projected onto
        # the new state space (Algorithm warm-start, p. 19 of arXiv:1704.07259).
        v0 = _project_initial(prev_pi, prev_states, state_space)
        pi = stationary_distribution(A, initial_guess=v0)

        r_out = outflow_rate(
            A, pi, state_space,
            boundary=Boundary.SFSP,
            network=network,
        )
        beta = beta_fn(state_space)
        gamma = r_out * beta

        if verbose:
            print(
                f"[sFSP] iter {it:>2}: N={state_space.size:>8}, "
                f"r_out={r_out:.3e}, beta={beta:.3e}, gamma={gamma:.3e}"
            )

        if gamma < tolerance:
            return SFSPResult(
                p=pi,
                state_space=state_space,
                gamma=gamma,
                outflow_rate=r_out,
                iterations=it,
                certified=certified,
            )

        prev_pi = pi
        prev_states = state_space.all_states()

    raise ConvergenceError(
        f"sFSP did not converge after {max_iterations} expansions; "
        f"last gamma = {gamma:g}."
    )


# ---------------------------------------------------------------------------
# Iterators producing successively larger state spaces


def _rectangular_iter(
    shape: list,
    step: int,
    max_shape: tuple | None,
    max_iter: int,
) -> Iterable[StateSpace]:
    cur = list(shape)
    for _ in range(max_iter):
        yield RectangularStateSpace(cur)
        new = []
        for k, n in enumerate(cur):
            m = n + step
            if max_shape is not None:
                m = min(m, max_shape[k])
            new.append(m)
        if new == cur:
            return
        cur = new


def _trapezoidal_iter(
    d: int,
    sum_low: int,
    sum_high0: int,
    step: int,
    max_sum_high: int | None,
    max_iterations: int,
) -> Iterable[StateSpace]:
    sh = sum_high0
    for _ in range(max_iterations):
        yield TrapezoidalStateSpace(d, sum_low, sh)
        if max_sum_high is not None and sh >= max_sum_high:
            return
        new_sh = sh + step
        if max_sum_high is not None:
            new_sh = min(new_sh, max_sum_high)
        if new_sh == sh:
            return
        sh = new_sh


# ---------------------------------------------------------------------------
# Helpers


def _default_beta(state_space: StateSpace) -> float:
    """Default ``beta_n``: the maximum component sum reachable in the
    truncation, mimicking ``|<v, x>|`` for the linear Foster-Lyapunov
    function with v = 1. See Remark 3.3 in Gupta et al. (2017).

    This is a heuristic: it uses only the geometry of the truncation and
    none of the network's Foster-Lyapunov drift constants ``(c, b)``, so
    ``gamma = r_out * beta`` computed from it carries no guarantee. Pass an
    explicit ``beta_fn`` to :func:`solve_sfsp` for a certified factor.
    """
    states = state_space.all_states()
    if states.size == 0:
        return 1.0
    return float(states.sum(axis=1).max())


def _project_initial(
    prev_pi: np.ndarray | None,
    prev_states: np.ndarray | None,
    new_space: StateSpace,
) -> np.ndarray | None:
    if prev_pi is None or prev_states is None:
        return None
    out = np.zeros(new_space.size)
    idxs = new_space.index_batch(prev_states)
    mask = idxs >= 0
    if not np.any(mask):
        return None
    out[idxs[mask]] = prev_pi[mask]
    total = out.sum()
    if total > 0:
        out /= total
    else:
        return None
    return out
