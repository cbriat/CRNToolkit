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
    verbose : bool
        Print progress information.

    Returns
    -------
    FSPResult
    """
    d = network.num_species
    initial_state = np.asarray(initial_state, dtype=np.int64)
    if initial_state.shape != (d,):
        raise ValueError(
            f"initial_state has shape {initial_state.shape}, expected ({d},)."
        )

    shape = list(initial_shape) if initial_shape is not None else [
        max(int(2 * x), 4) for x in initial_state
    ]
    # Ensure the initial state fits.
    for k in range(d):
        shape[k] = max(shape[k], int(initial_state[k]) + 1)

    if max_shape is not None and len(max_shape) != d:
        raise ValueError("max_shape must have length equal to num_species.")

    expansions = 0
    while True:
        state_space = RectangularStateSpace(shape)
        A = build_generator(network, state_space, boundary=Boundary.FSP)

        p0 = np.zeros(state_space.size + 1)
        idx0 = state_space.index(initial_state)
        p0[idx0] = 1.0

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
            p0 = np.zeros(state_space.size + 1)
            p0[state_space.index(initial_state)] = 1.0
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
            raise RuntimeError(
                f"FSP tolerance {tolerance:g} not met at max_shape={max_shape};"
                f" current leaked mass is {leaked:g}."
            )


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
