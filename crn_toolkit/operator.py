"""
Construct the (sparse) CME generator on a truncated state space.

The CME reads
    dp/dt = A p,
where the generator is
    A = sum_s (S_{gs} - I) o M_{w_s}    (eq. 3 of Kazeev et al. 2014)
with ``S_g`` the spatial shift by stoichiometric vector ``g_s`` and
``M_w`` multiplication by the propensity ``w_s``.

Three truncation conventions are provided:

* ``FSP`` (Munsky & Khammash 2006): outgoing transitions are routed to a
  single auxiliary absorbing state. Probability mass leaking into this
  state is the certified bound on the FSP error.
* ``SFSP`` (Gupta et al. 2017): outgoing transitions are redirected to a
  designated state within the truncation. The resulting projected CTMC
  has a non-trivial stationary distribution that approximates the true
  one as the truncation grows.
* ``REFLECT``: outgoing transitions are dropped (zero rate). Useful for
  quick comparisons; lacks rigorous error guarantees in general.
"""
from __future__ import annotations

from enum import Enum
from typing import Tuple

import numpy as np
import scipy.sparse as sp

from .exceptions import NetworkError, StateSpaceError
from .network import ReactionNetwork
from .statespace import StateSpace


class Boundary(str, Enum):
    """How to treat transitions leaving the truncated state space."""

    FSP = "fsp"            # Munsky & Khammash: route to an absorbing state.
    SFSP = "sfsp"          # Gupta et al.: redirect to a designated state.
    REFLECT = "reflect"    # Drop the transition entirely.


def build_generator(
    network: ReactionNetwork,
    state_space: StateSpace,
    boundary: Boundary = Boundary.FSP,
    designated_state: np.ndarray | None = None,
) -> sp.csr_matrix:
    """Assemble the sparse CME generator matrix.

    Parameters
    ----------
    network : ReactionNetwork
    state_space : StateSpace
    boundary : Boundary
        How to treat reactions whose target falls outside the truncation.
    designated_state : array-like, optional
        Required when ``boundary == Boundary.SFSP``. Length-d state vector
        in ``state_space`` to which all outgoing transitions are redirected.

    Returns
    -------
    A : scipy.sparse.csr_matrix
        For ``FSP`` mode the matrix has shape ``(N+1, N+1)`` with the
        absorbing state at index ``N`` (= ``state_space.size``).
        For ``SFSP`` and ``REFLECT`` the shape is ``(N, N)``.

    Raises
    ------
    ValueError
        If ``boundary`` is not a valid :class:`Boundary` value, or if the
        network contains a time-varying or delayed reaction (see Notes).

    Notes
    -----
    The generator is only defined for reactions whose propensity depends on
    the state alone. Time-varying propensities would give a time-dependent
    ``A(t)``, and for delayed reactions the CME is not Markov on ``x``
    alone (the deferred effect requires tracking pending completions), so
    both are rejected rather than silently mis-assembled.
    """
    # ``Boundary`` is a str-Enum, so an unrecognized string would otherwise
    # compare unequal to every member and fall through to the REFLECT-like
    # branch, producing a non-conservative generator.
    try:
        boundary = Boundary(boundary)
    except ValueError:
        valid = ", ".join(repr(b.value) for b in Boundary)
        raise NetworkError(
            f"Unknown boundary {boundary!r}; expected one of {valid}."
        ) from None

    if network.num_species != state_space.dim:
        raise NetworkError(
            f"Network has {network.num_species} species but the state space "
            f"is {state_space.dim}-dimensional."
        )

    for rxn in network.reactions:
        if rxn.time_varying:
            raise NetworkError(
                f"Reaction '{rxn.name}' is time-varying, but build_generator "
                "assembles a single time-independent generator A. Evaluate "
                "the propensities at a fixed time and build a network of "
                "time-independent reactions, or use an SSA solver."
            )
        if rxn.is_delayed:
            raise NetworkError(
                f"Reaction '{rxn.name}' has a delay. The CME is not Markov "
                "on the species counts alone for delayed reactions (the "
                "deferred effect 'delayed_stoich' depends on pending "
                "completions), so no generator on this state space exists. "
                "Use a delay-SSA solver, or model the delay explicitly with "
                "a PhaseType chain of auxiliary species."
            )

    n = state_space.size
    states = state_space.all_states()
    propensities = _eval_all_propensities(network, states)  # (n, R)
    stoich = network.stoichiometry_matrix  # (d, R)

    rows: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    data: list[np.ndarray] = []

    use_absorb = boundary == Boundary.FSP
    if boundary == Boundary.SFSP:
        if designated_state is None:
            raise StateSpaceError("sFSP requires a designated_state.")
        l = state_space.index(np.asarray(designated_state, dtype=np.int64))
        if l < 0:
            raise StateSpaceError("designated_state is not in the truncation.")
    else:
        l = -1

    src = np.arange(n)
    for r in range(network.num_reactions):
        w = propensities[:, r]
        active = w > 0
        if not np.any(active):
            continue

        src_active = src[active]
        w_active = w[active]
        targets = states[active] + stoich[:, r]
        tgt_idx = state_space.index_batch(targets)

        in_set = tgt_idx >= 0
        out = ~in_set

        # Internal transitions: row=target, col=source.
        if np.any(in_set):
            rows.append(tgt_idx[in_set])
            cols.append(src_active[in_set])
            data.append(w_active[in_set])

        # Outgoing transitions per the boundary policy.
        if np.any(out):
            src_out = src_active[out]
            w_out = w_active[out]
            if use_absorb:
                # FSP: route to absorbing state, also subtract from diagonal
                rows.append(np.full(src_out.size, n, dtype=np.int64))
                cols.append(src_out)
                data.append(w_out)
            elif boundary == Boundary.SFSP:
                # sFSP: redirect to designated state in-place
                rows.append(np.full(src_out.size, l, dtype=np.int64))
                cols.append(src_out)
                data.append(w_out)
            # REFLECT: drop the contribution entirely (block the reaction).

        # Diagonal: subtract propensity for source states whose reaction
        # actually fires. For REFLECT we treat out-of-range reactions as
        # if they didn't happen, so they don't contribute to the diagonal.
        if boundary == Boundary.REFLECT:
            if np.any(in_set):
                rows.append(src_active[in_set])
                cols.append(src_active[in_set])
                data.append(-w_active[in_set])
        else:
            rows.append(src_active)
            cols.append(src_active)
            data.append(-w_active)

    total = n + 1 if use_absorb else n
    if rows:
        A = sp.csr_matrix(
            (np.concatenate(data),
             (np.concatenate(rows), np.concatenate(cols))),
            shape=(total, total),
        )
    else:
        A = sp.csr_matrix((total, total))

    # Sum duplicates (multiple reactions can land on the same (i, j) entry).
    A.sum_duplicates()
    return A


def _eval_all_propensities(
    network: ReactionNetwork, states: np.ndarray
) -> np.ndarray:
    """Return an ``(n_states, n_reactions)`` array of propensity values.

    For reactions with rank-one separable propensities (the usual mass-action
    case), the per-mode factor functions are evaluated once at every unique
    value along each axis and combined via vectorized multiplication. For
    reactions with only the opaque ``propensity`` callable, we fall back to
    a Python loop.
    """
    n = states.shape[0]
    d = states.shape[1]
    out = np.zeros((n, network.num_reactions))
    for r, rxn in enumerate(network.reactions):
        if rxn.separable_factors is not None \
                and len(rxn.separable_factors) == d:
            vec = np.ones(n)
            for k, f in enumerate(rxn.separable_factors):
                xs = states[:, k]
                max_x = int(xs.max()) + 1 if xs.size else 0
                table = np.fromiter(
                    (f(j) for j in range(max_x)),
                    dtype=np.float64,
                    count=max_x,
                )
                vec *= table[xs]
            out[:, r] = vec
        else:
            for i in range(n):
                out[i, r] = rxn.evaluate(states[i])
    return out


def outflow_vector(
    network: ReactionNetwork,
    state_space: StateSpace,
) -> np.ndarray:
    """Return the per-source rate of out-of-range transitions.

    Element ``j`` is the sum over reactions whose target falls outside the
    truncation of the propensity evaluated at state ``j``. This is the
    natural sFSP diagnostic vector ``c_n`` of Gupta et al. (2017), and the
    convergence factor is ``c_n^T pi``.
    """
    n = state_space.size
    states = state_space.all_states()
    stoich = network.stoichiometry_matrix
    propensities = _eval_all_propensities(network, states)
    out = np.zeros(n)
    for r in range(network.num_reactions):
        targets = states + stoich[:, r]
        tgt_idx = state_space.index_batch(targets)
        out_of_range = tgt_idx < 0
        out += propensities[:, r] * out_of_range
    return out


def outflow_rate(
    A: sp.spmatrix,
    p: np.ndarray,
    state_space: StateSpace,
    boundary: Boundary,
    network: ReactionNetwork | None = None,
) -> float:
    """Total instantaneous rate of probability leaving the truncation.

    Parameters
    ----------
    A : sparse matrix
        The generator returned by :func:`build_generator`.
    p : ndarray
        A probability vector on the truncation. For ``FSP`` mode this is
        the length-(N+1) vector (including the absorbing state); for the
        other boundaries it is length N.
    state_space : StateSpace
    boundary : Boundary
    network : ReactionNetwork, optional
        Required for ``SFSP`` and ``REFLECT`` modes: the outflow vector is
        recomputed from the reactions.
    """
    p = np.asarray(p)
    if boundary == Boundary.FSP:
        # For FSP the absorbing-state row of A gives, when multiplied by the
        # inside-truncation part of p, the instantaneous leak rate.
        n = state_space.size
        absorb_row = A.getrow(n).toarray().ravel()
        return float(absorb_row[:n] @ p[:n])
    if network is None:
        raise ValueError(
            "outflow_rate for SFSP/REFLECT requires the network argument."
        )
    c = outflow_vector(network, state_space)
    return float(c @ p)
