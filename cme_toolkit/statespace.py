"""
State-space enumeration and truncation.

The CME lives on a (possibly infinite) subset of N_0^d. To solve it numerically
we must restrict to a finite truncation. Two common choices are supported:

* **Rectangular** truncation
      E = { x in N_0^d : 0 <= x_k < n_k }
  used by Munsky & Khammash (2006) and Kazeev et al. (2014).

* **Trapezoidal** truncation
      E = { x : C_l <= sum_k x_k <= C_r }
  used by Gupta, Mikelson & Khammash (2017). Better when the total molecular
  count is more tightly bounded than any individual species count (e.g.,
  toggle switches with mutual repression).

Both classes expose the same interface:
    ``size``                    number of states
    ``state(idx)``              -> length-d state vector
    ``index(state)``            -> int or -1 if not in the set
    ``boundary_states(stoich)`` indices in the truncation whose firing of a
                                given reaction leaves the truncation.

References
----------
Munsky & Khammash, J. Chem. Phys. 124, 044104 (2006).
Gupta, Mikelson, Khammash, arXiv:1704.07259 (2017).
"""
from __future__ import annotations

from typing import Iterable

import numpy as np

from .exceptions import StateSpaceError


class StateSpace:
    """Base class for finite state-space truncations."""

    size: int
    dim: int

    def state(self, idx: int) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def index(self, state: np.ndarray) -> int:  # pragma: no cover - abstract
        raise NotImplementedError

    def all_states(self) -> np.ndarray:
        """Return an (size, dim) array listing every enumerated state."""
        out = np.empty((self.size, self.dim), dtype=np.int64)
        for i in range(self.size):
            out[i] = self.state(i)
        return out

    def contains(self, state: np.ndarray) -> bool:
        return self.index(state) >= 0


class RectangularStateSpace(StateSpace):
    """Hyper-rectangular state-space {0, ..., n_k - 1}^d.

    Parameters
    ----------
    shape : sequence of ints
        ``shape[k]`` is one more than the maximum copy number of species k.

    Notes
    -----
    States are enumerated in C order (last index changes fastest), matching
    ``numpy.ravel_multi_index`` with ``order='C'``.
    """

    def __init__(self, shape: Iterable[int]) -> None:
        self.shape = tuple(int(n) for n in shape)
        if any(n < 1 for n in self.shape):
            raise StateSpaceError("All shape entries must be >= 1.")
        self.dim = len(self.shape)
        self.size = int(np.prod(self.shape))
        self._strides = self._compute_strides()

    def _compute_strides(self) -> np.ndarray:
        strides = np.ones(self.dim, dtype=np.int64)
        for k in range(self.dim - 2, -1, -1):
            strides[k] = strides[k + 1] * self.shape[k + 1]
        return strides

    def state(self, idx: int) -> np.ndarray:
        if not 0 <= idx < self.size:
            raise IndexError(idx)
        out = np.empty(self.dim, dtype=np.int64)
        r = idx
        for k in range(self.dim):
            out[k], r = divmod(r, int(self._strides[k]))
        return out

    def states_batch(self, idxs: np.ndarray) -> np.ndarray:
        """Vectorized version of ``state`` for many indices at once."""
        idxs = np.asarray(idxs, dtype=np.int64)
        out = np.empty((idxs.size, self.dim), dtype=np.int64)
        r = idxs.copy()
        for k in range(self.dim):
            out[:, k], r = np.divmod(r, int(self._strides[k]))
        return out

    def index(self, state: np.ndarray) -> int:
        state = np.asarray(state, dtype=np.int64)
        if state.shape != (self.dim,):
            raise StateSpaceError(f"State has wrong shape {state.shape}.")
        if np.any(state < 0) or np.any(state >= np.array(self.shape)):
            return -1
        return int(np.dot(state, self._strides))

    def index_batch(self, states: np.ndarray) -> np.ndarray:
        """Vectorized ``index``. Returns -1 for out-of-bounds states."""
        states = np.asarray(states, dtype=np.int64)
        if states.ndim != 2 or states.shape[1] != self.dim:
            raise StateSpaceError("Expected (N, d) array of states.")
        shape = np.array(self.shape, dtype=np.int64)
        in_bounds = np.all((states >= 0) & (states < shape), axis=1)
        idxs = states @ self._strides
        idxs[~in_bounds] = -1
        return idxs


class TrapezoidalStateSpace(StateSpace):
    """Trapezoidal truncation {x : C_l <= sum_k x_k <= C_r, 0 <= x_k}.

    Provided as in Gupta, Mikelson & Khammash (2017) for reaction networks
    in which the total molecular count is conserved or tightly bounded.

    Parameters
    ----------
    dim : int
        Number of species.
    sum_low : int
        Lower bound on the component sum.
    sum_high : int
        Upper bound on the component sum.
    """

    def __init__(self, dim: int, sum_low: int, sum_high: int) -> None:
        if dim < 1:
            raise StateSpaceError("dim must be >= 1.")
        if sum_low < 0 or sum_high < sum_low:
            raise StateSpaceError("Require 0 <= sum_low <= sum_high.")
        self.dim = int(dim)
        self.sum_low = int(sum_low)
        self.sum_high = int(sum_high)

        states = []
        for s in range(self.sum_low, self.sum_high + 1):
            states.extend(_compositions(s, self.dim))
        self._states = np.array(states, dtype=np.int64) if states else \
            np.zeros((0, self.dim), dtype=np.int64)
        self.size = len(self._states)
        # Build a hash map for inverse lookup (state tuple -> index).
        self._index_map = {
            tuple(int(v) for v in row): i for i, row in enumerate(self._states)
        }

    def state(self, idx: int) -> np.ndarray:
        return self._states[idx].copy()

    def states_batch(self, idxs: np.ndarray) -> np.ndarray:
        return self._states[np.asarray(idxs, dtype=np.int64)].copy()

    def index(self, state: np.ndarray) -> int:
        key = tuple(int(v) for v in np.asarray(state, dtype=np.int64))
        return self._index_map.get(key, -1)

    def index_batch(self, states: np.ndarray) -> np.ndarray:
        states = np.asarray(states, dtype=np.int64)
        out = np.empty(states.shape[0], dtype=np.int64)
        for i, row in enumerate(states):
            out[i] = self._index_map.get(tuple(int(v) for v in row), -1)
        return out


# ---------------------------------------------------------------------------
# Helpers


def _compositions(total: int, dim: int) -> list[tuple[int, ...]]:
    """Return all non-negative integer compositions of ``total`` of length ``dim``."""
    if dim == 1:
        return [(total,)]
    out = []
    for first in range(total + 1):
        for rest in _compositions(total - first, dim - 1):
            out.append((first,) + rest)
    return out
