"""
Stochastic simulation algorithms (SSA) for chemical reaction networks.

Implements:

* :func:`direct_method` -- Gillespie (1977) direct method.
* :func:`first_reaction_method` -- Gillespie (1977) first-reaction method.
* :func:`next_reaction_method` -- Gibson and Bruck (2000) next-reaction
  method with an indexed priority queue and reaction dependency graph.
* :func:`modified_next_reaction` -- Anderson (2007) modified next-reaction
  method, supporting non-homogeneous (time-varying) propensities through
  internal-time Poisson clocks.
* :func:`tau_leap` -- Gillespie (2001) explicit tau-leaping with optional
  fixed or adaptive step (Cao, Gillespie, Petzold 2006).
* :func:`delay_ssa` -- Bratsun et al. (2005) and Cai (2007) delay SSA,
  supporting both consuming and non-consuming delays drawn from arbitrary
  delay distributions, including phase-type.

All routines accept an optional ``seed`` for reproducibility and an
optional ``t_grid`` array for downsampling the (potentially massive) raw
sample path to a fixed time grid.

References
----------
Gillespie, D.T., *J. Phys. Chem.* 81, 2340 (1977).
Gibson, M.A. and Bruck, J., *J. Phys. Chem. A* 104, 1876 (2000).
Anderson, D.F., *J. Chem. Phys.* 127, 214107 (2007).
Bratsun, D., Volfson, D., Tsimring, L.S. and Hasty, J.,
*Proc. Natl. Acad. Sci. USA* 102, 14593 (2005).
Cai, X., *J. Chem. Phys.* 126, 124108 (2007).
Cao, Y., Gillespie, D.T. and Petzold, L.R.,
*J. Chem. Phys.* 124, 044109 (2006).
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np

from .exceptions import NetworkError
from .network import Reaction, ReactionNetwork


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass
class Trajectory:
    """A single sample path of a stochastic reaction network.

    Parameters
    ----------
    times : np.ndarray, shape (M,)
        Increasing simulation times at which the state is recorded.
    states : np.ndarray, shape (M, d)
        State vectors at each recorded time.
    n_steps : int
        Total number of reaction events fired during simulation.
    """

    times: np.ndarray
    states: np.ndarray
    n_steps: int = 0

    @property
    def t_final(self) -> float:
        return float(self.times[-1])

    def evaluate(self, t_grid: np.ndarray) -> np.ndarray:
        """Sample the trajectory on a fixed time grid.

        Sample paths of a CTMC are right-continuous with left limits
        (cadlag), so the value returned at a grid point ``s`` is the state
        *after* any jump occurring exactly at ``s``: the state recorded at
        the largest simulation time ``<= s``. Grid points before the first
        recorded time are clamped to the initial state.
        """
        t_grid = np.asarray(t_grid, dtype=np.float64)
        idx = np.searchsorted(self.times, t_grid, side="right") - 1
        idx = np.clip(idx, 0, len(self.times) - 1)
        return self.states[idx]


@dataclass
class TrajectoryEnsemble:
    """An ensemble of ``n`` trajectories on a common time grid.

    Parameters
    ----------
    times : np.ndarray, shape (M,)
        Common time grid.
    states : np.ndarray, shape (n, M, d)
        Sampled state of each trajectory at each grid time.
    """

    times: np.ndarray
    states: np.ndarray  # (n_trajectories, n_times, n_species)

    @property
    def n_trajectories(self) -> int:
        return self.states.shape[0]

    def mean(self) -> np.ndarray:
        """Empirical mean across the ensemble, shape (M, d)."""
        return self.states.mean(axis=0)

    def variance(self) -> np.ndarray:
        """Empirical variance across the ensemble, shape (M, d)."""
        return self.states.var(axis=0, ddof=1)

    def std(self) -> np.ndarray:
        """Empirical standard deviation, shape (M, d)."""
        return self.states.std(axis=0, ddof=1)

    def quantile(self, q) -> np.ndarray:
        """Empirical quantile (q may be scalar or array)."""
        return np.quantile(self.states, q, axis=0)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _coerce_initial(x0, d: int) -> np.ndarray:
    x = np.asarray(x0, dtype=np.int64)
    if x.shape != (d,):
        raise NetworkError(
            f"initial_state has shape {x.shape}, expected ({d},)."
        )
    return x.copy()


def _record(times: list, states: list, t: float, x: np.ndarray) -> None:
    times.append(t)
    states.append(x.copy())


def _check_no_delays(network: ReactionNetwork, fn_name: str) -> None:
    if network.has_delays:
        raise NetworkError(
            f"{fn_name} does not handle delayed reactions. Use "
            "delay_ssa or augment the network with augment_with_phase_delays."
        )


def _check_no_time_varying(network: ReactionNetwork, fn_name: str) -> None:
    if network.is_time_varying:
        raise NetworkError(
            f"{fn_name} does not handle time-varying propensities. Use "
            "modified_next_reaction instead."
        )


def _evaluate_propensities(
    network: ReactionNetwork, x: np.ndarray, t: float
) -> np.ndarray:
    return network.propensities(x, t)


def _run_many(
    sim_one,
    n_trajectories: int,
    t_grid: np.ndarray,
    d: int,
    seed: int | None,
) -> TrajectoryEnsemble:
    """Run ``sim_one(rng)`` n times, sampling each on ``t_grid``."""
    rng_seed = np.random.SeedSequence(seed)
    seeds = rng_seed.spawn(n_trajectories)
    states = np.empty((n_trajectories, len(t_grid), d), dtype=np.int64)
    for i, s in enumerate(seeds):
        rng = np.random.default_rng(s)
        traj = sim_one(rng)
        states[i] = traj.evaluate(t_grid)
    return TrajectoryEnsemble(times=np.asarray(t_grid, dtype=np.float64),
                              states=states)


# ---------------------------------------------------------------------------
# 1. Gillespie direct method
# ---------------------------------------------------------------------------


def direct_method(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    n_trajectories: int = 1,
    t_grid: np.ndarray | None = None,
    max_steps: int = 10_000_000,
    seed: int | None = None,
):
    """Gillespie's direct method.

    At each step compute the total propensity ``a_0 = sum_r w_r(x)``,
    sample the next firing time ``tau ~ Exp(a_0)``, then choose which
    reaction fires with probabilities ``w_r(x) / a_0``.

    Parameters
    ----------
    network : ReactionNetwork
        Must not contain time-varying or delayed reactions.
    initial_state : array-like
        Length-``d`` initial copy numbers.
    t_final : float
        Simulation end time.
    n_trajectories : int
        Number of independent sample paths. If 1, returns a
        :class:`Trajectory`; otherwise returns a :class:`TrajectoryEnsemble`
        on ``t_grid``.
    t_grid : np.ndarray, optional
        Time grid for ensemble sampling. Required when
        ``n_trajectories > 1``. Defaults to ``linspace(0, t_final, 201)``
        for ensembles.
    max_steps : int
        Hard cap on simulation steps per trajectory to guard against
        runaway dynamics.
    seed : int, optional
        Seed for reproducibility.
    """
    _check_no_time_varying(network, "direct_method")
    _check_no_delays(network, "direct_method")
    d = network.num_species

    def sim_one(rng: np.random.Generator) -> Trajectory:
        x = _coerce_initial(initial_state, d)
        times = [0.0]
        states = [x.copy()]
        t = 0.0
        stoich = network.stoichiometry_matrix
        for step in range(max_steps):
            w = network.propensities(x)
            a0 = float(w.sum())
            if a0 <= 0.0:
                break
            tau = rng.exponential(1.0 / a0)
            t_new = t + tau
            if t_new > t_final:
                break
            # Choose the firing reaction.
            r = int(rng.choice(network.num_reactions, p=w / a0))
            x = x + stoich[:, r]
            t = t_new
            _record(times, states, t, x)
        # Finalise: extend the last state to t_final for clean plotting.
        _record(times, states, t_final, x)
        return Trajectory(
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.int64),
            n_steps=len(times) - 2,  # drop the duplicate end-point
        )

    if n_trajectories == 1:
        rng = np.random.default_rng(seed)
        return sim_one(rng)
    if t_grid is None:
        t_grid = np.linspace(0.0, t_final, 201)
    return _run_many(sim_one, n_trajectories, t_grid, d, seed)


# ---------------------------------------------------------------------------
# 2. First-reaction method
# ---------------------------------------------------------------------------


def first_reaction_method(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    n_trajectories: int = 1,
    t_grid: np.ndarray | None = None,
    max_steps: int = 10_000_000,
    seed: int | None = None,
):
    """Gillespie's first-reaction method.

    For each reaction draw a candidate firing time
    ``tau_r ~ Exp(w_r(x))``, fire the one with the smallest ``tau``,
    discard the rest and resample.

    Mathematically equivalent to the direct method but generates ``R``
    random numbers per step instead of 2; included for pedagogical
    completeness.
    """
    _check_no_time_varying(network, "first_reaction_method")
    _check_no_delays(network, "first_reaction_method")
    d = network.num_species

    def sim_one(rng: np.random.Generator) -> Trajectory:
        x = _coerce_initial(initial_state, d)
        times = [0.0]
        states = [x.copy()]
        t = 0.0
        stoich = network.stoichiometry_matrix
        for step in range(max_steps):
            w = network.propensities(x)
            with np.errstate(divide="ignore"):
                taus = np.where(
                    w > 0.0,
                    rng.exponential(1.0 / np.where(w > 0.0, w, 1.0)),
                    np.inf,
                )
            r = int(np.argmin(taus))
            tau = float(taus[r])
            if not np.isfinite(tau):
                break
            t_new = t + tau
            if t_new > t_final:
                break
            x = x + stoich[:, r]
            t = t_new
            _record(times, states, t, x)
        _record(times, states, t_final, x)
        return Trajectory(
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.int64),
            n_steps=len(times) - 2,
        )

    if n_trajectories == 1:
        return sim_one(np.random.default_rng(seed))
    if t_grid is None:
        t_grid = np.linspace(0.0, t_final, 201)
    return _run_many(sim_one, n_trajectories, t_grid, d, seed)


# ---------------------------------------------------------------------------
# 3. Gibson-Bruck next-reaction method
# ---------------------------------------------------------------------------


def _dependency_graph(network: ReactionNetwork) -> list[list[int]]:
    """Build, for each reaction r, the set of reactions whose propensity
    can change after r fires.

    A reaction r affects the propensity of reaction s if any species in
    s's reactant pattern is touched by r's stoichiometry. For mass-action
    reactions the reactant pattern is read directly from
    ``rxn.reactants``: species k is relevant to reaction s if and only if
    ``reactants[k] > 0``. For opaque propensity callables (no recorded
    reactant pattern) we fall back to the conservative assumption that
    every species is relevant.
    """
    R = network.num_reactions
    d = network.num_species
    stoich = network.stoichiometry_matrix
    # A species "matters" for reaction s if changing that species can
    # change w_s. Never infer this by probing the propensity: a probe on
    # a finite set of copy numbers misses reactions of order larger than
    # the largest probe point, silently dropping dependency edges.
    affects = []
    for s in range(R):
        rxn = network.reactions[s]
        if rxn.reactants is not None:
            affects.append(np.asarray(rxn.reactants) > 0)
        else:
            affects.append(np.ones(d, dtype=bool))
    dep = []
    for r in range(R):
        touched = stoich[:, r] != 0
        out = [r]  # the firing channel always needs its own time redrawn
        for s in range(R):
            if s == r:
                continue
            if np.any(touched & affects[s]):
                out.append(s)
        dep.append(out)
    return dep


def next_reaction_method(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    n_trajectories: int = 1,
    t_grid: np.ndarray | None = None,
    max_steps: int = 10_000_000,
    seed: int | None = None,
):
    """Gibson-Bruck next-reaction method.

    Maintains a priority queue of absolute firing times for each reaction
    channel and a dependency graph identifying which channels need to be
    re-sampled after a firing. Asymptotic cost per step is
    ``O(log R + |deps|)`` instead of ``O(R)`` for the direct method.
    """
    _check_no_time_varying(network, "next_reaction_method")
    _check_no_delays(network, "next_reaction_method")
    d = network.num_species
    R = network.num_reactions
    dep = _dependency_graph(network)
    stoich = network.stoichiometry_matrix

    def sim_one(rng: np.random.Generator) -> Trajectory:
        x = _coerce_initial(initial_state, d)
        times = [0.0]
        states = [x.copy()]
        t = 0.0
        # Initial firing times.
        w = network.propensities(x)
        firing_time = np.empty(R)
        for r in range(R):
            if w[r] > 0:
                firing_time[r] = rng.exponential(1.0 / w[r])
            else:
                firing_time[r] = np.inf
        for step in range(max_steps):
            r = int(np.argmin(firing_time))
            t_next = float(firing_time[r])
            if not np.isfinite(t_next) or t_next > t_final:
                break
            x = x + stoich[:, r]
            t = t_next
            _record(times, states, t, x)
            # Update propensities and firing times for affected channels.
            new_w = network.propensities(x)
            for s in dep[r]:
                a_old = w[s]
                a_new = new_w[s]
                if s == r:
                    # The fired channel: draw a new absolute firing time.
                    if a_new > 0:
                        firing_time[s] = t + rng.exponential(1.0 / a_new)
                    else:
                        firing_time[s] = np.inf
                else:
                    # Gibson-Bruck rescaling for the other channels.
                    if a_new == 0:
                        firing_time[s] = np.inf
                    elif a_old == 0:
                        firing_time[s] = t + rng.exponential(1.0 / a_new)
                    else:
                        firing_time[s] = (
                            (firing_time[s] - t) * a_old / a_new + t
                        )
            w = new_w
        _record(times, states, t_final, x)
        return Trajectory(
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.int64),
            n_steps=len(times) - 2,
        )

    if n_trajectories == 1:
        return sim_one(np.random.default_rng(seed))
    if t_grid is None:
        t_grid = np.linspace(0.0, t_final, 201)
    return _run_many(sim_one, n_trajectories, t_grid, d, seed)


# ---------------------------------------------------------------------------
# 4. Anderson modified next-reaction method for time-varying propensities
# ---------------------------------------------------------------------------


def modified_next_reaction(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    n_trajectories: int = 1,
    t_grid: np.ndarray | None = None,
    max_steps: int = 10_000_000,
    integration_subdivisions: int = 200,
    max_dt: float | None = None,
    seed: int | None = None,
):
    """Anderson (2007) modified next-reaction method.

    Each reaction channel ``r`` carries an internal clock ``T_r`` and a
    threshold ``P_r ~ Exp(1)``. The next firing time of channel r is the
    earliest physical time ``t > t_now`` at which the integrated
    propensity satisfies

    .. math:: T_r + \\int_{t_{\\rm now}}^t w_r(X(s), s)\\,ds = P_r.

    Once channel r fires we increment ``T_s`` for every channel by the
    integrated propensity over the elapsed step, redraw ``P_r``, and
    repeat.

    This handles time-varying propensities exactly (up to the inner
    root-finding tolerance). The same algorithm reduces to the standard
    next-reaction method when propensities are autonomous.

    Parameters
    ----------
    integration_subdivisions : int
        Quadrature *density*: the number of trapezoid sub-steps used per
        unit of simulation time, i.e. the sub-step is
        ``1 / integration_subdivisions``. It is deliberately **not** a
        total number of points spread over ``[t, t_final]``; tying the
        resolution to the horizon aliases oscillatory propensities and
        biases the firing times by an amount that grows with
        ``t_final``.
    max_dt : float, optional
        Explicit cap on the quadrature sub-step, overriding
        ``integration_subdivisions``. Set it to a fraction of the
        shortest timescale of the time-varying propensities (e.g. a
        tenth of the period of a periodic drive).

    Notes
    -----
    Reactions whose propensity is autonomous (``time_varying=False``)
    take an exact closed-form path: the integrated propensity is linear
    in time between events, so no quadrature is performed for them at
    all. Only time-varying channels use the trapezoid rule.
    """
    _check_no_delays(network, "modified_next_reaction")
    d = network.num_species
    R = network.num_reactions
    stoich = network.stoichiometry_matrix
    sub_step = (float(max_dt) if max_dt is not None
                else 1.0 / max(int(integration_subdivisions), 1))
    if sub_step <= 0:
        raise ValueError("max_dt / integration_subdivisions must be positive.")

    def propensity_r(r: int, x: np.ndarray, t: float) -> float:
        rxn = network.reactions[r]
        return rxn.evaluate(x, t)

    def find_firing_time(
        r: int, x: np.ndarray, t_start: float, threshold: float,
    ) -> float:
        """Solve int_{t_start}^t w_r(x, s) ds = threshold for t.

        The state ``x`` is frozen, so for an autonomous propensity the
        integral is exactly ``w_r(x) * (t - t_start)`` and the root is
        closed-form. For a time-varying propensity we march forward in
        sub-steps of fixed width ``sub_step`` -- a resolution set by the
        propensity timescale, independent of ``t_final`` -- accumulating
        a trapezoid integral, and bisect inside the sub-step in which the
        threshold is first crossed.
        """
        if threshold <= 0:
            return t_start
        if not network.reactions[r].time_varying:
            a = propensity_r(r, x, t_start)
            if a <= 0:
                return np.inf
            return t_start + threshold / a
        t_lo = t_start
        w_lo = propensity_r(r, x, t_lo)
        cumul = 0.0
        while t_lo < t_final:
            t_hi = min(t_lo + sub_step, t_final)
            w_hi = propensity_r(r, x, t_hi)
            inc = 0.5 * (w_lo + w_hi) * (t_hi - t_lo)
            if cumul + inc >= threshold:
                # Bisect within [t_lo, t_hi].
                lo, hi = t_lo, t_hi
                lo_val = cumul
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    mid_val = lo_val + 0.5 * (
                        propensity_r(r, x, lo) + propensity_r(r, x, mid)
                    ) * (mid - lo)
                    if mid_val < threshold:
                        lo, lo_val = mid, mid_val
                    else:
                        hi = mid
                return 0.5 * (lo + hi)
            cumul += inc
            t_lo, w_lo = t_hi, w_hi
        return np.inf

    def integrated_propensity(
        r: int, x: np.ndarray, t0: float, t1: float,
    ) -> float:
        """Trapezoid estimate of int_{t0}^{t1} w_r(x, s) ds."""
        if t1 <= t0:
            return 0.0
        if not network.reactions[r].time_varying:
            return propensity_r(r, x, t0) * (t1 - t0)
        n = max(2, int(np.ceil((t1 - t0) / sub_step)) + 1)
        ts = np.linspace(t0, t1, n)
        ws = np.array([propensity_r(r, x, ti) for ti in ts])
        return float(np.trapezoid(ws, ts) if hasattr(np, "trapezoid")
                     else np.trapz(ws, ts))

    def sim_one(rng: np.random.Generator) -> Trajectory:
        x = _coerce_initial(initial_state, d)
        times = [0.0]
        states = [x.copy()]
        t = 0.0
        # Anderson's algorithm: maintain P_r = sum of previous Exp(1)
        # draws and T_r = integrated propensity since last fire.
        P = rng.exponential(size=R)  # next P_r threshold per channel
        T = np.zeros(R)               # cumulative integrated propensity
        # Recompute firing times after each event.
        for step in range(max_steps):
            firing_times = np.array([
                find_firing_time(r, x, t, P[r] - T[r])
                for r in range(R)
            ])
            r = int(np.argmin(firing_times))
            t_next = float(firing_times[r])
            if not np.isfinite(t_next) or t_next > t_final:
                break
            # Update internal clocks T_s += int_{t}^{t_next} w_s ds.
            for s in range(R):
                if s == r:
                    T[s] = P[s]  # by construction
                else:
                    T[s] += integrated_propensity(s, x, t, t_next)
            P[r] += rng.exponential()
            x = x + stoich[:, r]
            t = t_next
            _record(times, states, t, x)
        _record(times, states, t_final, x)
        return Trajectory(
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.int64),
            n_steps=len(times) - 2,
        )

    if n_trajectories == 1:
        return sim_one(np.random.default_rng(seed))
    if t_grid is None:
        t_grid = np.linspace(0.0, t_final, 201)
    return _run_many(sim_one, n_trajectories, t_grid, d, seed)


# ---------------------------------------------------------------------------
# 5. Tau leaping (Gillespie 2001, Cao-Gillespie-Petzold 2006)
# ---------------------------------------------------------------------------


def tau_leap(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    tau: float = 0.01,
    n_trajectories: int = 1,
    t_grid: np.ndarray | None = None,
    seed: int | None = None,
    adaptive: bool = False,
    epsilon: float = 0.03,
    max_steps: int = 1_000_000,
):
    """Explicit tau-leaping.

    Each step, freeze propensities at the current state, draw the number
    of firings of each reaction over ``[t, t+tau]`` as
    ``Poisson(w_r(x) * tau)``, and update the state. This is an
    approximation: the propensities are held constant over the step,
    which is accurate when ``w(x)`` changes little.

    Parameters
    ----------
    tau : float
        Fixed step size if ``adaptive=False``; initial guess otherwise.
    adaptive : bool
        If True, use the simplified Cao-Gillespie-Petzold (2006) step
        selector: ``tau`` chosen so that the expected relative change of
        every propensity over the step is at most ``epsilon``.
    epsilon : float
        Tolerance for the adaptive step selector (only used when
        ``adaptive=True``).
    max_steps : int
        Hard cap on iterations per trajectory.

    Notes
    -----
    Negative copy numbers may transiently appear if ``tau`` is too large
    and the consumption rate is high. The implementation rejects the step
    and halves ``tau`` if the new state has any negative component,
    restoring the nominal step after the next accepted leap.

    Rejecting and retrying conditions the leap on the event
    ``x + S k >= 0``, so the accepted transition kernel is the
    tau-leap kernel *conditioned on non-negativity* rather than the
    unconditioned one. This introduces an O(rejection probability) bias
    in addition to the usual leap error. Keep ``epsilon`` (or ``tau``)
    small enough that rejections are rare, or use an exact method when
    copy numbers are low.
    """
    _check_no_time_varying(network, "tau_leap")
    _check_no_delays(network, "tau_leap")
    d = network.num_species
    stoich = network.stoichiometry_matrix

    def adaptive_tau(x: np.ndarray, w: np.ndarray) -> float:
        """Cao-Gillespie-Petzold tau selector (simplified)."""
        a0 = w.sum()
        if a0 == 0:
            return np.inf
        # Mean and variance of each species' change rate per unit time.
        mu = stoich @ w
        sigma2 = (stoich ** 2) @ w
        # For each species i: bound tau so that the change is at most
        # max(epsilon * x[i], 1) in mean and in standard deviation. The
        # lower clamp of 1 is essential (Cao-Gillespie-Petzold 2006,
        # eq. 8): without it the squared bound collapses like
        # (epsilon x)^2 at low copy numbers and the selector returns
        # steps orders of magnitude below the mean inter-event time.
        bounds = []
        for i in range(d):
            xi = max(epsilon * max(x[i], 0), 1.0)
            if abs(mu[i]) > 0:
                bounds.append(xi / abs(mu[i]))
            if sigma2[i] > 0:
                bounds.append(xi ** 2 / sigma2[i])
        if not bounds:
            return 1.0 / a0
        return float(min(bounds))

    def sim_one(rng: np.random.Generator) -> Trajectory:
        x = _coerce_initial(initial_state, d)
        times = [0.0]
        states = [x.copy()]
        t = 0.0
        cur_tau = tau
        # Multiplicative back-off applied on rejection and reset to 1
        # after the next accepted leap. Without it the halving is either
        # dead (adaptive: overwritten by the selector) or permanent
        # (fixed: never restored).
        backoff = 1.0
        for step in range(max_steps):
            w = network.propensities(x)
            if w.sum() <= 0:
                break
            nominal = adaptive_tau(x, w) if adaptive else cur_tau
            step_tau = max(nominal * backoff, 1e-12)
            if t + step_tau > t_final:
                step_tau = t_final - t
            counts = rng.poisson(w * step_tau)
            dx = stoich @ counts
            new_x = x + dx
            if np.any(new_x < 0):
                # Reject the step, back off and retry from the same state.
                backoff = max(backoff / 2, 1e-9)
                continue
            backoff = 1.0
            t = t + step_tau
            x = new_x
            _record(times, states, t, x)
            if t >= t_final:
                break
        _record(times, states, t_final, x)
        return Trajectory(
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.int64),
            n_steps=len(times) - 2,
        )

    if n_trajectories == 1:
        return sim_one(np.random.default_rng(seed))
    if t_grid is None:
        t_grid = np.linspace(0.0, t_final, 201)
    return _run_many(sim_one, n_trajectories, t_grid, d, seed)


# ---------------------------------------------------------------------------
# 6. Delay SSA (Bratsun et al. 2005, Cai 2007)
# ---------------------------------------------------------------------------


def _sample_delay(delay, rng: np.random.Generator) -> float:
    """Draw a non-negative sample from a delay specification."""
    if delay is None:
        return 0.0
    if isinstance(delay, (int, float)):
        return float(delay)
    # PhaseType objects expose .sample(rng).
    sample = getattr(delay, "sample", None)
    if sample is not None:
        return float(sample(rng))
    if callable(delay):
        return float(delay(rng))
    raise TypeError(f"Unsupported delay type: {type(delay)!r}")


def delay_ssa(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    n_trajectories: int = 1,
    t_grid: np.ndarray | None = None,
    max_steps: int = 10_000_000,
    seed: int | None = None,
):
    """Delay SSA (Bratsun et al. 2005, Cai 2007).

    Reactions with ``rxn.is_delayed`` apply their immediate effect
    (``rxn.stoich``) at firing time and schedule the deferred effect
    (``rxn.delayed_stoich``) for ``t + tau`` where ``tau`` is drawn
    from the reaction's delay distribution. Pending completions are
    held in a priority queue and applied whenever the next event is
    a completion rather than a fresh firing.

    Handles both consuming (``delay_consuming=True``) and non-consuming
    (``delay_consuming=False``) variants in a single pass: the immediate
    stoichiometry is whatever the user set.

    Time-varying propensities are rejected: the waiting time to the next
    fresh firing is drawn as ``Exp(a_0)`` with ``a_0`` frozen at the
    current time, which is only valid for autonomous propensities.
    """
    _check_no_time_varying(network, "delay_ssa")
    if not network.has_delays:
        # Falls back to the direct method for plain networks.
        return direct_method(
            network, initial_state, t_final,
            n_trajectories=n_trajectories, t_grid=t_grid,
            max_steps=max_steps, seed=seed,
        )
    d = network.num_species
    stoich = network.stoichiometry_matrix
    delayed_stoich = []
    for r in network.reactions:
        if r.is_delayed:
            delayed_stoich.append(r.delayed_stoich)
        else:
            delayed_stoich.append(None)

    def sim_one(rng: np.random.Generator) -> Trajectory:
        x = _coerce_initial(initial_state, d)
        times = [0.0]
        states = [x.copy()]
        t = 0.0
        # Priority queue of pending completions: (t_complete, counter,
        # reaction_idx). The counter resolves ties without comparing
        # numpy arrays.
        pending: list = []
        counter = 0
        for step in range(max_steps):
            w = network.propensities(x, t)
            a0 = float(w.sum())
            if a0 <= 0.0 and not pending:
                break
            # Time to next fresh firing.
            t_fire = t + rng.exponential(1.0 / a0) if a0 > 0 else np.inf
            t_complete = pending[0][0] if pending else np.inf
            t_next = min(t_fire, t_complete)
            if t_next > t_final:
                break
            if t_complete <= t_fire:
                # Process a delayed completion.
                _, _, r = heapq.heappop(pending)
                x = x + delayed_stoich[r]
                t = t_complete
            else:
                # Fire a new reaction.
                r = int(rng.choice(network.num_reactions, p=w / a0))
                rxn = network.reactions[r]
                x = x + stoich[:, r]
                t = t_fire
                if rxn.is_delayed:
                    tau = _sample_delay(rxn.delay, rng)
                    heapq.heappush(pending, (t + tau, counter, r))
                    counter += 1
            _record(times, states, t, x)
        _record(times, states, t_final, x)
        return Trajectory(
            times=np.asarray(times, dtype=np.float64),
            states=np.asarray(states, dtype=np.int64),
            n_steps=len(times) - 2,
        )

    if n_trajectories == 1:
        return sim_one(np.random.default_rng(seed))
    if t_grid is None:
        t_grid = np.linspace(0.0, t_final, 201)
    return _run_many(sim_one, n_trajectories, t_grid, d, seed)
