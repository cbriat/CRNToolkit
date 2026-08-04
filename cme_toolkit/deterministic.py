"""
Deterministic analysis of reaction networks.

For a mass-action reaction network the deterministic reaction-rate
equation (RRE) is the ODE

    dx/dt = S r(x),

where ``S`` is the stoichiometry matrix and ``r(x)`` the vector of
deterministic mass-action rates ``r_k(x) = c_k prod_i x_i^{nu_ik}``
(note: deterministic mass-action uses plain powers ``x_i^{nu_ik}``, not
the stochastic falling factorials). This module provides:

* :func:`rre_rates` / :func:`rre_rhs` -- the deterministic rate vector
  and ODE right-hand side.
* :func:`simulate_deterministic` -- integrate the RRE with
  ``scipy.integrate.solve_ivp``.
* :func:`steady_states` -- find equilibria by damped Newton iteration
  from multiple starts (respecting conservation laws).
* :func:`jacobian` -- the Jacobian of the RRE.
* :func:`local_stability` -- classify an equilibrium by the eigenvalues
  of the Jacobian (restricted to the stoichiometric subspace).
* :func:`lyapunov_stability` -- a quadratic-Lyapunov (Lyapunov equation)
  certificate of local asymptotic stability.

These complement the stochastic Foster-Lyapunov and the structural RLF
tools; the same network object is used for all of them.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_lyapunov

from .network import ReactionNetwork


# ---------------------------------------------------------------------------
# Rates and RHS
# ---------------------------------------------------------------------------


def rre_rates(network: ReactionNetwork, x: np.ndarray) -> np.ndarray:
    """Deterministic mass-action rate vector ``r(x)``.

    ``r_k(x) = c_k * prod_i x_i ** nu_ik`` (continuous mass action; no
    falling factorials). Requires a mass-action network.
    """
    if not network.is_mass_action:
        raise ValueError("Deterministic analysis requires a mass-action "
                         "network (use add_mass_action).")
    x = np.asarray(x, dtype=float)
    nu = network.reactant_matrix  # (d, K)
    K = nu.shape[1]
    r = np.empty(K)
    for k in range(K):
        c = network.reactions[k].rate_constant
        c = 1.0 if c is None else c
        prod = c
        for i in range(network.num_species):
            e = int(nu[i, k])
            if e:
                prod *= x[i] ** e
        r[k] = prod
    return r


def rre_rhs(network: ReactionNetwork, x: np.ndarray) -> np.ndarray:
    """Right-hand side ``dx/dt = S r(x)`` of the deterministic RRE."""
    S = network.stoichiometry_matrix.astype(float)
    return S @ rre_rates(network, x)


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


@dataclass
class DeterministicTrajectory:
    times: np.ndarray
    states: np.ndarray  # (n_times, d)
    species: list

    def final(self) -> np.ndarray:
        return self.states[-1]


def simulate_deterministic(
    network: ReactionNetwork,
    x0,
    t_final: float,
    t_eval=None,
    method: str = "LSODA",
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> DeterministicTrajectory:
    """Integrate the deterministic RRE from ``x0`` to ``t_final``."""
    x0 = np.asarray(x0, dtype=float)
    if t_eval is None:
        t_eval = np.linspace(0.0, t_final, 200)

    def f(t, x):
        return rre_rhs(network, np.maximum(x, 0.0))

    sol = solve_ivp(f, (0.0, t_final), x0, t_eval=t_eval, method=method,
                    rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"RRE integration failed: {sol.message}")
    return DeterministicTrajectory(sol.t, sol.y.T, list(network.species))


# ---------------------------------------------------------------------------
# Jacobian
# ---------------------------------------------------------------------------


def jacobian(network: ReactionNetwork, x: np.ndarray) -> np.ndarray:
    """Jacobian ``J_ij = d(dx_i/dt)/dx_j`` of the RRE at ``x``.

    Computed analytically for mass-action kinetics:
    ``J = S diag-chain``; we use the closed form
    ``dr_k/dx_j = nu_jk * r_k / x_j`` (with care at zeros), assembled as
    ``J = S * (dr/dx)``.
    """
    x = np.asarray(x, dtype=float)
    S = network.stoichiometry_matrix.astype(float)
    nu = network.reactant_matrix
    d = network.num_species
    K = nu.shape[1]
    drdx = np.zeros((K, d))
    for k in range(K):
        c = network.reactions[k].rate_constant
        c = 1.0 if c is None else c
        for j in range(d):
            ejk = int(nu[j, k])
            if ejk == 0:
                continue
            # d/dx_j [ c prod_i x_i^nu_ik ] = c * nu_jk x_j^{nu_jk - 1}
            #                                   * prod_{i != j} x_i^{nu_ik}
            term = c * ejk
            for i in range(d):
                e = int(nu[i, k])
                if i == j:
                    e -= 1
                if e:
                    term *= x[i] ** e
            drdx[k, j] = term
    return S @ drdx


# ---------------------------------------------------------------------------
# Steady states
# ---------------------------------------------------------------------------


def _svd_rank(S: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """Left singular vectors, singular values and numerical rank of
    ``S`` with a relative threshold ``max(shape) * eps * sigma_max``."""
    S = np.asarray(S, dtype=float)
    if S.size == 0:
        return np.zeros((S.shape[0], 0)), np.zeros(0), 0
    u, s, _ = np.linalg.svd(S, full_matrices=False)
    if s.size == 0 or s[0] == 0.0:
        return u, s, 0
    tol = max(S.shape) * np.finfo(float).eps * s[0]
    return u, s, int((s > tol).sum())


def _stoichiometric_basis(network: ReactionNetwork) -> np.ndarray:
    """Orthonormal basis of the stoichiometric subspace ``Im(S)``, as
    the columns of a ``(d, rank)`` array.

    Uses the SVD, **not** an unpivoted QR: ``span(Q[:, :r])`` equals
    ``span(S[:, :r])``, which differs from ``Im(S)`` whenever the first
    ``r`` columns of ``S`` are linearly dependent (isozymes, parallel
    routes with identical stoichiometry). The left singular vectors
    belonging to the nonzero singular values always span ``Im(S)``.
    """
    S = network.stoichiometry_matrix.astype(float)
    u, _, rank = _svd_rank(S)
    return u[:, :rank]


def _conservation_basis(network: ReactionNetwork, tol=1e-9) -> np.ndarray:
    """Basis of the conservation laws: columns span the left null space
    of ``S``, i.e. ``L^T S = 0`` so ``L^T x`` is constant along every
    trajectory of the RRE."""
    S = network.stoichiometry_matrix.astype(float)
    u, s, vh = np.linalg.svd(S.T)
    rank = int((s > tol).sum())
    return vh[rank:].conj().T  # (d, n_cons): columns span left-null of S


@dataclass
class SteadyState:
    x: np.ndarray
    stable: bool | None
    jacobian_eigenvalues: np.ndarray
    note: str = ""
    conserved: np.ndarray | None = None
    conserved_at_start: np.ndarray | None = None
    x0: np.ndarray | None = None

    @property
    def conservation_drift(self) -> float:
        """Max absolute change in the conserved quantities ``L^T x``
        between the initial guess and the returned equilibrium. Zero (up
        to round-off) means the equilibrium lies in the stoichiometric
        compatibility class of the starting point."""
        if self.conserved is None or self.conserved_at_start is None:
            return 0.0
        return float(np.abs(np.asarray(self.conserved)
                            - np.asarray(self.conserved_at_start)).max())


def steady_states(
    network: ReactionNetwork,
    x0_list=None,
    n_random: int = 20,
    scale: float = 50.0,
    tol: float = 1e-8,
    max_iter: int = 200,
    seed: int | None = None,
) -> list[SteadyState]:
    """Find equilibria of the RRE by damped Newton from multiple starts.

    Every Newton step is projected onto the stoichiometric subspace
    ``Im(S)``, so each iterate stays in the stoichiometric compatibility
    class of its starting point and all conservation laws ``L^T x =
    L^T x0`` are preserved. This matters: the unprojected minimum-norm
    step lies in the row space of the Jacobian, which lets the iteration
    walk into a *different* compatibility class and return a genuine
    zero of ``S r(x)`` that the dynamics can never reach from ``x0``.

    Non-negativity is enforced by backtracking on the step length rather
    than by clamping ``x`` (clamping also breaks conservation, and
    biases the search towards boundary equilibria). Backtracking uses an
    Armijo sufficient-decrease condition on ``||S r(x)||``.

    Each returned :class:`SteadyState` records the conserved values
    ``L^T x`` alongside those of its starting point, so a compatibility
    class mismatch is visible via ``conservation_drift``.

    Parameters
    ----------
    x0_list : list of arrays, optional
        Explicit starting points. If omitted, ``n_random`` random
        non-negative starts are used.
    n_random, scale : int, float
        Number and magnitude of random starts.
    """
    rng = np.random.default_rng(seed)
    d = network.num_species
    basis = _stoichiometric_basis(network)      # (d, rank), Im(S)
    L = _conservation_basis(network)            # (d, n_cons)
    starts = []
    if x0_list is not None:
        starts.extend([np.asarray(x, float) for x in x0_list])
    starts.extend([rng.uniform(0, scale, size=d) for _ in range(n_random)])

    found: list[tuple[np.ndarray, np.ndarray]] = []
    for x0 in starts:
        x = np.maximum(x0.copy(), 0.0)
        ok = False
        for _ in range(max_iter):
            f = rre_rhs(network, x)
            fnorm = float(np.linalg.norm(f))
            if fnorm < tol:
                ok = True
                break
            # Jacobian and residual are evaluated at the *same* point.
            J = jacobian(network, x)
            if basis.shape[1] == 0:
                break
            try:
                # Solve J (basis @ y) = -f for the coefficients y, so the
                # step basis @ y lies in Im(S) by construction.
                y = np.linalg.lstsq(J @ basis, -f, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            step = basis @ y
            if not np.all(np.isfinite(step)):
                break
            alpha, accepted = 1.0, False
            for _ in range(60):
                xn = x + alpha * step
                if np.all(xn >= -1e-10):
                    # Only round-off-scale negatives are trimmed, so the
                    # conserved quantities are untouched.
                    xn = np.where(xn < 0.0, 0.0, xn)
                    fn = float(np.linalg.norm(rre_rhs(network, xn)))
                    if fn <= (1.0 - 1e-4 * alpha) * fnorm:
                        accepted = True
                        break
                alpha *= 0.5
            if not accepted:
                break
            x = xn
        if not ok:
            continue
        # dedupe
        if any(np.linalg.norm(x - g) < 1e-5 for g, _ in found):
            continue
        found.append((x, np.asarray(x0, float)))

    results = []
    for x, start in found:
        cls = local_stability(network, x)
        cons = L.T @ x if L.shape[1] else np.zeros(0)
        cons0 = L.T @ np.maximum(start, 0.0) if L.shape[1] else np.zeros(0)
        note = cls.note
        drift = float(np.abs(cons - cons0).max()) if cons.size else 0.0
        if drift > 1e-6:
            note += (f" WARNING: conserved quantities drifted by {drift:.3e} "
                     "from the initial guess.")
        results.append(SteadyState(
            x=x, stable=cls.stable,
            jacobian_eigenvalues=cls.eigenvalues, note=note,
            conserved=cons, conserved_at_start=cons0,
            x0=np.asarray(start, float)))
    return results


# ---------------------------------------------------------------------------
# Local stability
# ---------------------------------------------------------------------------


@dataclass
class StabilityResult:
    stable: bool | None
    eigenvalues: np.ndarray
    method: str
    note: str = ""

    def summary(self) -> str:
        ev = ", ".join(f"{e:.4g}" for e in self.eigenvalues)
        return (f"Local stability ({self.method})\n"
                f"  stable      : {self.stable}\n"
                f"  eigenvalues : [{ev}]\n"
                f"  {self.note}")


def local_stability(network: ReactionNetwork, x_eq: np.ndarray,
                    tol: float = 1e-8) -> StabilityResult:
    """Classify the equilibrium ``x_eq`` by the Jacobian spectrum,
    restricted to the stoichiometric subspace.

    The RRE is confined to the stoichiometric subspace ``Im(S)``, so the
    eigenvalues normal to that subspace (corresponding to conservation
    laws) are structurally zero and excluded. The equilibrium is locally
    asymptotically stable within its stoichiometric compatibility class
    if every remaining eigenvalue has strictly negative real part.
    """
    J = jacobian(network, np.asarray(x_eq, float))
    # Project onto the stoichiometric subspace Im(S). The basis comes
    # from the SVD: an unpivoted QR gives span(S[:, :rank]), which is
    # not Im(S) when the leading columns of S are dependent.
    basis = _stoichiometric_basis(network)
    rank = basis.shape[1]
    if rank == 0:
        return StabilityResult(None, np.array([]), "Jacobian",
                               "No reactions; degenerate.")
    Jr = basis.T @ J @ basis
    ev = np.linalg.eigvals(Jr)
    max_re = float(np.max(ev.real))
    # Scale the decision threshold by the size of the reduced Jacobian:
    # an absolute tolerance is meaningless for stiff or large-rate
    # networks.
    scale = max(float(np.linalg.norm(Jr, 2)), 1e-300)
    thr = tol * scale
    if max_re < -thr:
        stable, note = True, "all eigenvalues have negative real part."
    elif max_re > thr:
        stable, note = False, "an eigenvalue has positive real part."
    else:
        stable, note = None, "marginal (eigenvalue near the imaginary axis)."
    return StabilityResult(stable, ev, "Jacobian (stoichiometric subspace)",
                           note)


def lyapunov_stability(network: ReactionNetwork, x_eq: np.ndarray,
                       tol: float = 1e-8) -> StabilityResult:
    """Certify local asymptotic stability via a quadratic Lyapunov
    function obtained from the Lyapunov equation.

    On the stoichiometric subspace with reduced Jacobian ``Jr``, solve the
    continuous Lyapunov equation ``Jr^T P + P Jr = -I`` for ``P``. If
    ``Jr`` is Hurwitz the solution ``P`` is symmetric positive definite
    and ``V(y) = y^T P y`` is a local Lyapunov function, certifying
    asymptotic stability. We report success iff ``P`` is positive definite.
    """
    J = jacobian(network, np.asarray(x_eq, float))
    # SVD basis of Im(S); see _stoichiometric_basis.
    basis = _stoichiometric_basis(network)
    rank = basis.shape[1]
    if rank == 0:
        return StabilityResult(None, np.array([]), "Lyapunov equation",
                               "No reactions; degenerate.")
    Jr = basis.T @ J @ basis
    ev = np.linalg.eigvals(Jr)
    scale = max(float(np.linalg.norm(Jr, 2)), 1e-300)
    thr = tol * scale
    if np.max(ev.real) >= -thr:
        return StabilityResult(
            False if np.max(ev.real) > thr else None, ev,
            "Lyapunov equation",
            "Reduced Jacobian is not Hurwitz; no quadratic certificate.")
    try:
        P = solve_continuous_lyapunov(Jr.T, -np.eye(rank))
    except Exception as e:  # pragma: no cover
        return StabilityResult(None, ev, "Lyapunov equation",
                               f"Lyapunov solve failed: {e}")
    P = 0.5 * (P + P.T)
    p_ev = np.linalg.eigvalsh(P)
    pd = bool(np.all(p_ev > tol * max(float(np.abs(p_ev).max()), 1.0)))
    return StabilityResult(
        pd, ev, "Lyapunov equation",
        "V(y)=y^T P y with P>0 certifies local asymptotic stability."
        if pd else "Lyapunov solution not positive definite.")
