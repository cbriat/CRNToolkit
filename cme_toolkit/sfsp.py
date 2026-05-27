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
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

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
    outflow_rate : float
        Total redirected-mass rate ``r_out`` at the projected stationary.
    iterations : int
        Number of truncation expansions performed.
    """

    p: np.ndarray
    state_space: StateSpace
    gamma: float
    outflow_rate: float
    iterations: int


# ---------------------------------------------------------------------------
# Stationary distribution of a single (already-built) generator


def stationary_distribution(
    A: sp.spmatrix,
    initial_guess: np.ndarray | None = None,
    method: str = "solve",
    tol: float = 1e-12,
) -> np.ndarray:
    """Solve ``A pi = 0`` with ``1^T pi = 1`` for a finite-state CTMC.

    Convention: ``A[i, j]`` is the rate from state ``j`` to state ``i``, so
    column sums of ``A`` are zero and the stationary distribution lies in
    the *right* nullspace of ``A`` (equivalently, the left nullspace of
    ``A^T``).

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

    Returns
    -------
    pi : ndarray, shape (N,)
        Non-negative entries summing to 1.
    """
    A = A.tocsr()
    n = A.shape[0]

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
        pi = spla.spsolve(A_aug.tocsr(), rhs)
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
            vals, vecs = spla.eigs(
                A,
                k=1,
                sigma=1e-10,
                v0=v0,
                tol=tol,
                maxiter=10 * n,
            )
            pi = np.real(vecs[:, 0])
        except (spla.ArpackNoConvergence, RuntimeError):
            return stationary_distribution(A, initial_guess, method="solve",
                                           tol=tol)
    else:
        raise ValueError(f"Unknown method '{method}'.")

    # Normalize and clip tiny negative numerical noise.
    if pi.sum() < 0:
        pi = -pi
    pi = np.clip(pi, 0, None)
    total = pi.sum()
    if total <= 0:
        raise RuntimeError("Stationary solver returned a zero vector.")
    return pi / total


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
        in the convergence factor ``gamma = r_out * beta``. The default
        is ``max_k max{x_k}`` over states in the truncation, which mimics
        the linear Foster-Lyapunov bound recommended by Gupta et al.
    max_iterations : int
        Hard cap on the number of expansions.
    verbose : bool
        Print progress.

    Returns
    -------
    SFSPResult
    """
    d = network.num_species
    designated_state = np.asarray(designated_state, dtype=np.int64)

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

    if beta_fn is None:
        beta_fn = _default_beta

    prev_pi: np.ndarray | None = None
    prev_states: np.ndarray | None = None

    for it, state_space in enumerate(space_iter):
        if state_space.index(designated_state) < 0:
            raise ValueError(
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
            )

        prev_pi = pi
        prev_states = state_space.all_states()

    raise RuntimeError(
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
