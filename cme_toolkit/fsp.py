"""
Finite State Projection algorithm for transient CME solutions.

This implements the original algorithm of Munsky & Khammash (2006). Given a
reaction network, an initial distribution, a final time ``t_f`` and a
tolerance ``epsilon``, the algorithm expands the truncation until the
probability mass leaked to the absorbing state is below ``epsilon``.

The implementation uses ``scipy.sparse.linalg.expm_multiply`` to compute
exp(A t) p_0 without forming the matrix exponential explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .exceptions import NetworkError, StateSpaceError, TruncationError
from .network import ReactionNetwork
from .operator import Boundary, build_generator
from .statespace import RectangularStateSpace, StateSpace


@dataclass
class FSPResult:
    """Result of a transient FSP solve.

    Attributes
    ----------
    p : ndarray
        Probability distribution over the truncated states (length N).
    state_space : StateSpace
        The truncation used. ``state_space.all_states()`` is the same shape
        as ``p`` and gives the state corresponding to each entry.
    leaked : float
        Probability mass absorbed by the FSP sink state. This is the
        certified upper bound on the FSP error.
    expansions : int
        Number of state-space expansions performed.
    final_shape : tuple
        Truncation shape (for rectangular truncations).
    """

    p: np.ndarray
    state_space: StateSpace
    leaked: float
    expansions: int
    final_shape: tuple


def solve_fsp(
    network: ReactionNetwork,
    initial_state: np.ndarray,
    t_final: float,
    tolerance: float = 1e-6,
    initial_shape: tuple | None = None,
    max_shape: tuple | None = None,
    expansion_factor: float = 1.5,
    expansion_step: int | None = None,
    max_iterations: int = 20,
    verbose: bool = False,
) -> FSPResult:
    """Solve the CME on a rectangular truncation until the FSP error is below
    ``tolerance``.

    Parameters
    ----------
    network : ReactionNetwork
    initial_state : array-like
        The deterministic initial state (treated as a unit point mass).
    t_final : float
        Time at which the distribution is required.
    tolerance : float
        Acceptable upper bound on the FSP error (probability of leaving the
        truncation by ``t_final``).
    initial_shape : tuple of ints, optional
        Shape of the initial rectangular truncation. If ``None``, a small
        default is chosen based on the initial state.
    max_shape : tuple of ints, optional
        Maximum truncation shape; the algorithm raises ``RuntimeError`` if
        the tolerance has not been met by then.
    expansion_factor : float
        Each axis grows by this multiplicative factor on every expansion.
    expansion_step : int, optional
        Alternatively, expand by adding this many indices to each axis.
        Overrides ``expansion_factor`` if given.
    max_iterations : int
        Hard cap on the number of expansions. Without it an unattainable
        tolerance (e.g. an explosive network, or ``tolerance=0``) would
        grow the truncation until memory is exhausted.
    verbose : bool
        Print progress information.

    Returns
    -------
    FSPResult
    """
    d = network.num_species
    initial_state = np.asarray(initial_state, dtype=np.int64)
    if initial_state.shape != (d,):
        raise NetworkError(
            f"initial_state has shape {initial_state.shape}, expected ({d},)."
        )
    if np.any(initial_state < 0):
        raise StateSpaceError(
            f"initial_state must have non-negative entries; got "
            f"{initial_state.tolist()}."
        )
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1.")

    shape = list(initial_shape) if initial_shape is not None else [
        max(int(2 * x), 4) for x in initial_state
    ]
    # Ensure the initial state fits.
    for k in range(d):
        shape[k] = max(shape[k], int(initial_state[k]) + 1)

    if max_shape is not None and len(max_shape) != d:
        raise StateSpaceError("max_shape must have length equal to num_species.")

    expansions = 0
    for _ in range(max_iterations):
        state_space = RectangularStateSpace(shape)
        A = build_generator(network, state_space, boundary=Boundary.FSP)

        p0 = _point_mass(state_space, initial_state)

        p_final = spla.expm_multiply(A * t_final, p0)
        leaked = float(p_final[-1])

        if verbose:
            print(
                f"[FSP] expansion {expansions:>2}: shape={tuple(shape)}, "
                f"N={state_space.size}, leaked={leaked:.3e}"
            )

        if leaked < tolerance:
            return FSPResult(
                p=p_final[:-1],
                state_space=state_space,
                leaked=leaked,
                expansions=expansions,
                final_shape=tuple(shape),
            )

        expansions += 1
        shape = _expand_shape(shape, expansion_factor, expansion_step,
                              max_shape)
        if max_shape is not None and tuple(shape) == tuple(max_shape):
            # If we've hit the cap, do one more solve and either succeed or
            # raise.
            state_space = RectangularStateSpace(shape)
            A = build_generator(network, state_space, boundary=Boundary.FSP)
            p0 = _point_mass(state_space, initial_state)
            p_final = spla.expm_multiply(A * t_final, p0)
            leaked = float(p_final[-1])
            if leaked < tolerance:
                return FSPResult(
                    p=p_final[:-1],
                    state_space=state_space,
                    leaked=leaked,
                    expansions=expansions + 1,
                    final_shape=tuple(shape),
                )
            raise TruncationError(
                f"FSP tolerance {tolerance:g} not met at max_shape={max_shape};"
                f" current leaked mass is {leaked:g}."
            )

    raise TruncationError(
        f"FSP tolerance {tolerance:g} not met after {max_iterations} "
        f"expansions (last shape {tuple(shape)}, leaked mass {leaked:g}). "
        "Increase max_iterations, or check that the network does not "
        "explode over the requested time horizon."
    )


def solve_fsp_timeseries(
    network: ReactionNetwork,
    initial_state: np.ndarray,
    times: np.ndarray,
    tolerance: float = 1e-6,
    initial_shape: tuple | None = None,
    max_shape: tuple | None = None,
    expansion_factor: float = 1.5,
    expansion_step: int | None = None,
    max_iterations: int = 20,
    verbose: bool = False,
) -> "FSPTimeseriesResult":
    """Solve the CME on a rectangular truncation and return the
    distribution at every requested time point.

    Behaviour matches :func:`solve_fsp`, but the certified error bound is
    enforced at the *last* time point in ``times`` (the bound at earlier
    times is no larger since the absorbing leak is monotone increasing).
    Each requested time is hit exactly: the state is propagated
    segment-by-segment with ``expm_multiply`` over the successive gaps
    ``t_k - t_{k-1}``, so no interpolation onto a uniform grid is involved.

    Parameters
    ----------
    times : array-like
        Strictly increasing time points at which to record the
        distribution. ``times[0]`` may be ``0.0`` (delta on
        ``initial_state``) or positive.
    max_iterations : int
        Hard cap on the number of expansions (see :func:`solve_fsp`).

    Returns
    -------
    FSPTimeseriesResult with ``P`` of shape ``(len(times), N)``.
    """
    initial_state = np.asarray(initial_state, dtype=np.int64)
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or len(times) < 2:
        raise ValueError("times must be a 1-D array with >= 2 entries.")
    if np.any(np.diff(times) <= 0):
        raise ValueError("times must be strictly increasing.")
    if times[0] < 0:
        raise ValueError("times[0] must be >= 0.")
    d = network.num_species
    if initial_state.shape != (d,):
        raise NetworkError(
            f"initial_state must have length {d}; got {initial_state.shape}.")
    if np.any(initial_state < 0):
        raise StateSpaceError(
            f"initial_state must have non-negative entries; got "
            f"{initial_state.tolist()}.")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1.")

    shape = list(initial_shape) if initial_shape is not None else [
        max(int(2 * x), 4) for x in initial_state
    ]
    for k in range(d):
        shape[k] = max(shape[k], int(initial_state[k]) + 1)
    if max_shape is not None and len(max_shape) != d:
        raise StateSpaceError("max_shape must have length equal to num_species.")

    t_final = float(times[-1])
    expansions = 0
    for _ in range(max_iterations):
        state_space = RectangularStateSpace(shape)
        A = build_generator(network, state_space, boundary=Boundary.FSP)
        p0 = _point_mass(state_space, initial_state)

        # Evaluate the distribution exactly at each requested time by
        # walking the state with expm_multiply over the prefix gaps. The
        # state at time t_k is exp(A * (t_k - t_{k-1})) applied to the
        # state at t_{k-1}; with t_0 either 0 (delta_init) or t_0 > 0
        # (apply expm_multiply once for the leading segment).
        P_rows = np.empty((len(times), state_space.size + 1))
        cur = p0.copy()
        cur_t = 0.0
        for k, t_k in enumerate(times):
            dt = float(t_k - cur_t)
            if dt > 0:
                cur = spla.expm_multiply(A * dt, cur)
                cur_t = float(t_k)
            P_rows[k] = cur
        leaked_final = float(P_rows[-1, -1])

        if verbose:
            print(f"[FSP-ts] expansion {expansions:>2}: shape={tuple(shape)}, "
                  f"N={state_space.size}, leaked@t_final={leaked_final:.3e}")

        if leaked_final < tolerance:
            P = P_rows[:, :-1]                       # drop sink column
            leaked = P_rows[:, -1].copy()
            return FSPTimeseriesResult(
                times=times, P=P, state_space=state_space,
                leaked=leaked, expansions=expansions,
                final_shape=tuple(shape),
            )

        expansions += 1
        shape = _expand_shape(shape, expansion_factor, expansion_step,
                              max_shape)
        if max_shape is not None and tuple(shape) == tuple(max_shape):
            state_space = RectangularStateSpace(shape)
            A = build_generator(network, state_space, boundary=Boundary.FSP)
            p0 = _point_mass(state_space, initial_state)
            P_rows = np.empty((len(times), state_space.size + 1))
            cur = p0.copy()
            cur_t = 0.0
            for k, t_k in enumerate(times):
                dt = float(t_k - cur_t)
                if dt > 0:
                    cur = spla.expm_multiply(A * dt, cur)
                    cur_t = float(t_k)
                P_rows[k] = cur
            leaked_final = float(P_rows[-1, -1])
            if leaked_final < tolerance:
                P = P_rows[:, :-1]
                leaked = P_rows[:, -1].copy()
                return FSPTimeseriesResult(
                    times=times, P=P, state_space=state_space,
                    leaked=leaked, expansions=expansions + 1,
                    final_shape=tuple(shape),
                )
            raise TruncationError(
                f"FSP tolerance {tolerance:g} not met at max_shape={max_shape};"
                f" current leaked mass is {leaked_final:g}.")

    raise TruncationError(
        f"FSP tolerance {tolerance:g} not met after {max_iterations} "
        f"expansions (last shape {tuple(shape)}, leaked mass "
        f"{leaked_final:g}). Increase max_iterations, or check that the "
        "network does not explode over the requested time horizon."
    )


@dataclass
class FSPTimeseriesResult:
    """Result of :func:`solve_fsp_timeseries`.

    Attributes
    ----------
    times : ndarray (n_times,)
    P : ndarray (n_times, N)
        Probability distribution over the truncated state-space at each
        time. Each row sums to (close to) ``1 - leaked[t]``.
    state_space : StateSpace
    leaked : ndarray (n_times,)
        FSP-sink mass at each time (certified error upper bound).
    expansions : int
    final_shape : tuple
    """
    times: np.ndarray
    P: np.ndarray
    state_space: StateSpace
    leaked: np.ndarray
    expansions: int
    final_shape: tuple


def _point_mass(
    state_space: StateSpace,
    initial_state: np.ndarray,
) -> np.ndarray:
    """Unit point mass on ``initial_state``, sized for the FSP sink.

    Returns a length ``state_space.size + 1`` vector whose last entry is the
    absorbing state. Raising here is essential: ``state_space.index``
    returns ``-1`` for a state outside the truncation, and ``p0[-1] = 1.0``
    would silently put all the mass on the FSP sink, so every solve would
    report ``leaked == 1`` and the truncation would be expanded forever.
    """
    p0 = np.zeros(state_space.size + 1)
    idx0 = state_space.index(initial_state)
    if idx0 < 0:
        raise StateSpaceError(
            f"initial_state {np.asarray(initial_state).tolist()} is not in "
            "the truncation."
        )
    p0[idx0] = 1.0
    return p0


def _expand_shape(
    shape: list,
    factor: float,
    step: int | None,
    max_shape: tuple | None,
) -> list:
    new_shape = []
    for k, n in enumerate(shape):
        if step is not None:
            m = n + step
        else:
            m = max(int(np.ceil(n * factor)), n + 1)
        if max_shape is not None:
            m = min(m, max_shape[k])
        new_shape.append(int(m))
    return new_shape


def marginals(p: np.ndarray, state_space: StateSpace) -> list[np.ndarray]:
    """Return the per-species marginal distributions.

    Parameters
    ----------
    p : ndarray
        Probability vector on the truncated state space.
    state_space : StateSpace

    Returns
    -------
    list of 1-D ndarrays, one per species.
    """
    states = state_space.all_states()
    out = []
    for k in range(state_space.dim):
        xk = states[:, k]
        max_k = int(xk.max())
        m = np.bincount(xk, weights=p, minlength=max_k + 1)
        out.append(m)
    return out


def expected_value(p: np.ndarray, state_space: StateSpace) -> np.ndarray:
    """Return ``E[X]`` for each species under distribution ``p``."""
    states = state_space.all_states()
    return states.T @ p
