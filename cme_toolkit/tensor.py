"""
Tensor-structured CME operator (Kazeev, Khammash, Nip, Schwab 2014).

For a rectangular FSP truncation ``E = {0,...,n_1-1} x ... x {0,...,n_d-1}``
the CME generator decomposes as
    A = sum_s (S_{g_s} - I) diag(w_s),                       (Kazeev eq. 3)
where ``S_g`` is the shift operator and ``w_s`` is the propensity of
reaction ``s``. If the propensity is rank-one separable,
    w_s(x) = prod_k w_s,k(x_k),                              (Kazeev eq. 4)
then both ``S_{g_s}`` and ``diag(w_s)`` factor as Kronecker products of d
single-mode matrices, so each summand is a single Kronecker product. The
``TensorOperator`` below stores the operator in exactly this form and
implements matrix-vector products by tensor contractions, never materializing
the full ``prod_k n_k`` x ``prod_k n_k`` matrix.

This representation is the natural pre-QTT form: a full QTT decomposition
would further compress each single-mode factor and each Kronecker summand,
but the present Kronecker-sum form already lifts the curse of
dimensionality for matrix-vector products: matvec costs
``O(R * d * N)`` instead of ``O(N^2)``.

Boundary handling
-----------------
Outgoing transitions are dealt with by zeroing the relevant *source*
entries of the shift operator. With ``Boundary.FSP`` mode an auxiliary
absorbing state is *not* explicitly added (this would break the Kronecker
structure); instead we expose the leaked mass via
``leaked_mass(p)`` so the same FSP error bound applies. With
``Boundary.SFSP`` mode we add a separate sparse rank-one correction routing
the leaked mass to a designated state.

References
----------
Kazeev, Khammash, Nip, Schwab, PLoS Comput Biol 10(3), e1003359 (2014).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .exceptions import NetworkError, StateSpaceError, TruncationError
from .network import ReactionNetwork
from .operator import Boundary
from .statespace import RectangularStateSpace


@dataclass
class _RxnFactors:
    """Per-reaction storage of single-mode shift and propensity factors."""

    # For mode k, a length-n_k vector w_k(0..n_k - 1).
    w_factors: list[np.ndarray]
    # Stoichiometric shift (d ints). Positive = produce, negative = consume.
    stoich: np.ndarray
    # Mask of which source states would land outside the truncation; used to
    # zero the corresponding column of (S_g - I).
    keep_mask_per_mode: list[np.ndarray]
    # The valid-source mask as a 1-D vector over the full state space, built
    # lazily on first use.
    _full_keep_mask: np.ndarray | None = None


class TensorOperator:
    """Tensor-structured representation of the CME generator on a
    rectangular truncation.

    Behaves as a ``scipy.sparse.linalg.LinearOperator`` so it can be passed
    to ``expm_multiply``, ``gmres``, ``eigs``, etc.

    Parameters
    ----------
    network : ReactionNetwork
        Every reaction must have ``separable_factors`` set. Mass-action
        reactions built with ``ReactionNetwork.add_mass_action`` satisfy
        this automatically.
    shape : tuple of ints
        Mode sizes ``(n_1, ..., n_d)``.
    boundary : Boundary
        How to treat outgoing transitions. ``FSP`` (default) drops them
        from the generator and exposes the lost mass as ``leaked_mass``.
        ``SFSP`` redirects them to ``designated_state``.
    designated_state : array-like, optional
        Required for ``SFSP`` mode.
    """

    def __init__(
        self,
        network: ReactionNetwork,
        shape: tuple,
        boundary: Boundary = Boundary.FSP,
        designated_state: np.ndarray | None = None,
    ) -> None:
        self.network = network
        self.shape = tuple(int(n) for n in shape)
        self.dim = len(self.shape)
        self.size = int(np.prod(self.shape))
        self.boundary = boundary

        if network.num_species != self.dim:
            raise NetworkError(
                f"Network has {network.num_species} species but shape has "
                f"{self.dim} entries."
            )

        if boundary == Boundary.SFSP:
            if designated_state is None:
                raise StateSpaceError("SFSP boundary requires designated_state.")
            self._designated_state = np.asarray(designated_state, dtype=np.int64)
            if self._designated_state.shape != (self.dim,):
                raise StateSpaceError(
                    f"designated_state has shape "
                    f"{self._designated_state.shape}, expected ({self.dim},)."
                )
            if np.any(self._designated_state < 0) or np.any(
                self._designated_state >= np.array(self.shape)
            ):
                raise StateSpaceError("designated_state is not in the truncation.")
            self._designated_idx = int(np.ravel_multi_index(
                self._designated_state, self.shape
            ))
        else:
            self._designated_state = None
            self._designated_idx = None

        self._rxns = self._build_reaction_factors()

        # scipy LinearOperator façade. ``matvec`` and ``rmatvec`` are
        # implemented as actual tensor contractions.
        self.linop = spla.LinearOperator(
            shape=(self.size, self.size),
            matvec=self.matvec,
            rmatvec=self.rmatvec,
            dtype=np.float64,
        )

    # ------------------------------------------------------------------
    # Construction

    def _build_reaction_factors(self) -> list[_RxnFactors]:
        d = self.dim
        out: list[_RxnFactors] = []
        for rxn in self.network.reactions:
            if rxn.separable_factors is None:
                raise NetworkError(
                    f"Reaction '{rxn.name}' has no separable_factors. The "
                    "tensor operator requires every reaction's propensity to "
                    "be rank-one separable. Use add_mass_action or supply "
                    "separable_factors explicitly."
                )
            if len(rxn.separable_factors) != d:
                raise NetworkError(
                    f"Reaction '{rxn.name}' has "
                    f"{len(rxn.separable_factors)} separable factors but the "
                    f"network has {d} species."
                )

            w_factors = []
            for k, f in enumerate(rxn.separable_factors):
                vec = np.array([f(j) for j in range(self.shape[k])],
                               dtype=np.float64)
                w_factors.append(vec)

            # Compute, for each mode, which source indices stay in range
            # after the shift.  source index j is valid iff
            # 0 <= j + g_k <= n_k - 1, i.e. j in [max(0,-g), n_k-1-max(0,g)].
            keep_masks = []
            for k in range(d):
                g = int(rxn.stoich[k])
                n = self.shape[k]
                mask = np.ones(n, dtype=bool)
                # ``max(..., 0)`` matters when |g| >= n: a bare ``n - g``
                # would be negative and the slice would wrap around, leaving
                # in-range flags on sources whose shift is outside the box.
                if g > 0:
                    mask[max(n - g, 0):] = False
                elif g < 0:
                    mask[: min(-g, n)] = False
                keep_masks.append(mask)

            out.append(
                _RxnFactors(
                    w_factors=w_factors,
                    stoich=rxn.stoich.astype(np.int64),
                    keep_mask_per_mode=keep_masks,
                )
            )
        return out

    # ------------------------------------------------------------------
    # Tensor operations

    def matvec(self, p: np.ndarray) -> np.ndarray:
        """Compute ``A p`` using tensor contractions.

        Convention: ``A[i, j]`` is the rate from source state ``j`` to
        target state ``i``. In ``Boundary.FSP`` mode the operator is the
        same as the standard FSP generator restricted to the truncation
        (no absorbing state); the full propensity is subtracted from the
        diagonal but mass that would have left the truncation is simply
        dropped, so ``sum(exp(A t) p_0)`` decreases over time at the FSP
        leak rate. In ``Boundary.SFSP`` mode the leaked mass is redirected
        to the designated state, keeping the total mass equal to 1.
        """
        p = np.asarray(p, dtype=np.float64).reshape(self.shape)
        out = np.zeros_like(p)

        for rxn in self._rxns:
            # diag(w) * p, mode by mode.
            wp = p.copy()
            for k, w in enumerate(rxn.w_factors):
                wp = wp * _broadcast_mode(w, self.dim, k)

            # Mask of source states whose forward shift stays in range.
            mask_total = self._full_source_mask(rxn)
            wp_in = wp * mask_total
            wp_out = wp - wp_in  # = wp * (~mask_total)

            if self.boundary == Boundary.REFLECT:
                # Block out-of-range reactions entirely: don't touch the
                # diagonal contribution for out-of-range sources either.
                out -= wp_in
                out += _shift(wp_in, rxn.stoich)
            else:
                # FSP and SFSP: subtract full propensity from the diagonal
                # (source state loses all the firing rate, even if the
                # target is out of range).
                out -= wp
                out += _shift(wp_in, rxn.stoich)
                if self.boundary == Boundary.SFSP and wp_out.any():
                    redirect = wp_out.sum()
                    out_flat = out.reshape(-1)
                    out_flat[self._designated_idx] += redirect
                # FSP: wp_out is simply dropped (mass leaks).

        return out.reshape(-1)

    def rmatvec(self, q: np.ndarray) -> np.ndarray:
        """Compute ``A^T q`` using tensor contractions.

        The transpose acts on column-source operators as follows: the
        adjoint of ``S_g`` is ``S_{-g}``; the adjoint of ``diag(w)`` is
        itself. So for each reaction we compute
            (S_g - I)^T diag(w) q = (S_{-g} - I) diag(w) q,
        masked appropriately to match the matvec semantics.
        """
        q = np.asarray(q, dtype=np.float64).reshape(self.shape)
        out = np.zeros_like(q)

        for rxn in self._rxns:
            mask = self._full_source_mask(rxn)
            # Backward shift of q.
            q_back = _shift(q, -rxn.stoich)

            if self.boundary == Boundary.REFLECT:
                contribution = (q_back - q) * mask
            else:
                # In matvec, FSP/SFSP subtract diag(w) p for ALL sources but
                # only add shifted mass for in-range sources. The transpose
                # of that operator therefore needs (q_back - q) * mask for
                # the off-diagonal contribution, plus a full -q on the
                # remaining out-of-range sources. Concretely we want, for
                # each source j: diag(w(j)) * [ (q_back - q)(j) if j in-range,
                # -q(j) if j out-of-range ].
                contribution = (q_back - q) * mask + (-q) * (~mask)
                if self.boundary == Boundary.SFSP:
                    # SFSP additionally redirects to designated index. In the
                    # column for source j, this adds w(j) to row designated;
                    # in the transpose, the row j picks up q[designated].
                    out_of_range_source = (~mask).astype(np.float64)
                    out_of_range_source *= q.reshape(-1)[
                        self._designated_idx
                    ]
                    contribution = contribution + out_of_range_source

            for k, w in enumerate(rxn.w_factors):
                contribution = contribution * _broadcast_mode(w, self.dim, k)
            out += contribution

        return out.reshape(-1)

    # ------------------------------------------------------------------
    # FSP diagnostics

    def leaked_mass_rate(self, p: np.ndarray) -> float:
        """Instantaneous rate at which probability would leave the truncation.

        Independent of the boundary mode: this is ``sum_s w_s(j) p(j)``
        summed over source states ``j`` whose forward shift under reaction
        ``s`` lands outside the box. In ``Boundary.FSP`` mode this is the
        rate of mass loss; in ``Boundary.SFSP`` it is the rate of redirect
        into the designated state.
        """
        p = np.asarray(p, dtype=np.float64).reshape(self.shape)
        total = 0.0
        for rxn in self._rxns:
            wp = p.copy()
            for k, w in enumerate(rxn.w_factors):
                wp = wp * _broadcast_mode(w, self.dim, k)
            mask = self._full_source_mask(rxn)
            total += float(wp[~mask].sum())
        return total

    # ------------------------------------------------------------------
    # Cache helpers

    def _full_source_mask(self, rxn: _RxnFactors) -> np.ndarray:
        if rxn._full_keep_mask is None:
            # Build the tensor product of per-mode masks.
            mask = rxn.keep_mask_per_mode[0]
            for k in range(1, self.dim):
                mask = np.multiply.outer(mask, rxn.keep_mask_per_mode[k])
            rxn._full_keep_mask = mask
        return rxn._full_keep_mask

    # ------------------------------------------------------------------
    # Convenience

    def to_sparse(self) -> sp.csr_matrix:
        """Materialize the operator as a sparse matrix (debugging only)."""
        from .operator import build_generator
        space = RectangularStateSpace(self.shape)
        if self.boundary == Boundary.FSP:
            A = build_generator(self.network, space, boundary=Boundary.FSP)
            return A[: self.size, : self.size]
        return build_generator(
            self.network, space,
            boundary=self.boundary,
            designated_state=self._designated_state,
        )


# ---------------------------------------------------------------------------
# Tensor algebra helpers


def _broadcast_mode(vec: np.ndarray, dim: int, mode: int) -> np.ndarray:
    """Reshape ``vec`` so that broadcasting multiplies along axis ``mode``."""
    shape = [1] * dim
    shape[mode] = vec.shape[0]
    return vec.reshape(shape)


def _shift(p: np.ndarray, stoich: np.ndarray) -> np.ndarray:
    """Apply the spatial shift ``(S_g p)(x) = p(x - g)``.

    Values that would come from outside the rectangular truncation are
    filled with zero. The function never changes the array shape.
    """
    out = np.zeros_like(p)
    src_slices = []
    dst_slices = []
    for k, g in enumerate(stoich):
        n = p.shape[k]
        g = int(g)
        if g >= 0:
            dst_slices.append(slice(g, n))
            src_slices.append(slice(0, n - g))
        else:
            dst_slices.append(slice(0, n + g))
            src_slices.append(slice(-g, n))
        if dst_slices[-1].start >= dst_slices[-1].stop:
            return out  # entire shift goes out of range
    out[tuple(dst_slices)] = p[tuple(src_slices)]
    return out


# ---------------------------------------------------------------------------
# Solvers built on top of the tensor operator


def solve_fsp_tensor(
    network: ReactionNetwork,
    initial_state: np.ndarray,
    t_final: float,
    tolerance: float = 1e-6,
    initial_shape: tuple | None = None,
    max_shape: tuple | None = None,
    expansion_step: int = 4,
    max_iterations: int = 20,
    verbose: bool = False,
):
    """Tensor-operator analogue of :func:`cme_toolkit.fsp.solve_fsp`.

    Uses :class:`TensorOperator` (Kronecker-sum representation) and Krylov
    matrix-exponential action. Memory cost scales as ``prod n_k`` for the
    state vector itself, but the *operator* is never materialized.
    """
    from .fsp import FSPResult  # local import to avoid circularity

    d = network.num_species
    x0 = np.asarray(initial_state, dtype=np.int64)
    if x0.shape != (d,):
        raise NetworkError(
            f"initial_state has shape {x0.shape}, expected ({d},)."
        )
    if np.any(x0 < 0):
        raise StateSpaceError(
            f"initial_state must have non-negative entries; got "
            f"{x0.tolist()}."
        )
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1.")
    shape = list(initial_shape) if initial_shape is not None else [
        max(int(2 * v), 4) for v in x0
    ]
    for k in range(d):
        shape[k] = max(shape[k], int(x0[k]) + 1)

    for it in range(max_iterations):
        op = TensorOperator(network, tuple(shape), boundary=Boundary.FSP)
        p0 = np.zeros(op.size)
        p0[int(np.ravel_multi_index(x0, op.shape))] = 1.0

        # Cheap trace estimate: sum of diagonal entries of A.
        # For each reaction, the contribution to A[j,j] is -w_s(j) summed
        # over reactions; we accumulate trace via the sum of w-factors.
        trace_A = 0.0
        for rxn in op._rxns:
            # tr(diag(w)) = sum over the full grid of w(x). For a separable
            # propensity w(x) = prod_k w_k(x_k) this is prod_k sum_j w_k(j).
            prod_sums = 1.0
            for w in rxn.w_factors:
                prod_sums *= float(w.sum())
            trace_A -= prod_sums

        p_final = spla.expm_multiply(
            op.linop * t_final, p0, traceA=trace_A * t_final,
        )
        leaked = max(0.0, 1.0 - float(p_final.sum()))

        if verbose:
            print(
                f"[tensor FSP] iter {it:>2}: shape={tuple(shape)}, "
                f"N={op.size}, leaked={leaked:.3e}"
            )

        if leaked < tolerance:
            space = RectangularStateSpace(tuple(shape))
            return FSPResult(
                p=p_final,
                state_space=space,
                leaked=leaked,
                expansions=it,
                final_shape=tuple(shape),
            )

        new_shape = []
        for k, n in enumerate(shape):
            m = n + expansion_step
            if max_shape is not None:
                m = min(m, max_shape[k])
            new_shape.append(m)
        if new_shape == shape and max_shape is not None:
            raise TruncationError(
                f"Tensor FSP: tolerance {tolerance} not met at max_shape; "
                f"leaked = {leaked:g}."
            )
        shape = new_shape

    raise TruncationError(
        f"Tensor FSP did not converge in {max_iterations} expansions."
    )
