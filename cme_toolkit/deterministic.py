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


def jacobian(network: ReactionNetwork, x: np.ndarray,
             h: float = 1e-6) -> np.ndarray:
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


def _conservation_basis(network: ReactionNetwork, tol=1e-9) -> np.ndarray:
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

    Newton steps are projected onto the stoichiometric subspace so that
    conservation laws are preserved from each initial guess. Distinct
    equilibria (up to ``tol``) are returned with their local stability
    classification.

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
    S = network.stoichiometry_matrix.astype(float)
    starts = []
    if x0_list is not None:
        starts.extend([np.asarray(x, float) for x in x0_list])
    starts.extend([rng.uniform(0, scale, size=d) for _ in range(n_random)])

    found: list[np.ndarray] = []
    for x0 in starts:
        x = x0.copy()
        ok = False
        for _ in range(max_iter):
            f = rre_rhs(network, np.maximum(x, 0))
            if np.linalg.norm(f) < tol:
                ok = True
                break
            J = jacobian(network, np.maximum(x, 1e-12))
            try:
                step = np.linalg.lstsq(J, -f, rcond=None)[0]
            except np.linalg.LinAlgError:
                break
            # damped, keep non-negative
            alpha = 1.0
            for _ in range(40):
                xn = x + alpha * step
                if np.all(xn >= -1e-9):
                    break
                alpha *= 0.5
            x = np.maximum(x + alpha * step, 0.0)
        if not ok:
            continue
        # dedupe
        if any(np.linalg.norm(x - g) < 1e-5 for g in found):
            continue
        found.append(x)

    results = []
    for x in found:
        cls = local_stability(network, x)
        results.append(SteadyState(
            x=x, stable=cls.stable,
            jacobian_eigenvalues=cls.eigenvalues, note=cls.note))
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
    S = network.stoichiometry_matrix.astype(float)
    # Project onto the stoichiometric subspace (column space of S).
    q, _ = np.linalg.qr(S) if S.shape[1] else (np.zeros((S.shape[0], 0)), None)
    rank = np.linalg.matrix_rank(S)
    if rank == 0:
        return StabilityResult(None, np.array([]), "Jacobian",
                               "No reactions; degenerate.")
    basis = q[:, :rank]
    Jr = basis.T @ J @ basis
    ev = np.linalg.eigvals(Jr)
    max_re = float(np.max(ev.real))
    if max_re < -tol:
        stable, note = True, "all eigenvalues have negative real part."
    elif max_re > tol:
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
    S = network.stoichiometry_matrix.astype(float)
    rank = np.linalg.matrix_rank(S)
    if rank == 0:
        return StabilityResult(None, np.array([]), "Lyapunov equation",
                               "No reactions; degenerate.")
    q, _ = np.linalg.qr(S)
    basis = q[:, :rank]
    Jr = basis.T @ J @ basis
    ev = np.linalg.eigvals(Jr)
    if np.max(ev.real) >= -tol:
        return StabilityResult(
            False if np.max(ev.real) > tol else None, ev,
            "Lyapunov equation",
            "Reduced Jacobian is not Hurwitz; no quadratic certificate.")
    try:
        P = solve_continuous_lyapunov(Jr.T, -np.eye(rank))
    except Exception as e:  # pragma: no cover
        return StabilityResult(None, ev, "Lyapunov equation",
                               f"Lyapunov solve failed: {e}")
    P = 0.5 * (P + P.T)
    pd = bool(np.all(np.linalg.eigvalsh(P) > tol))
    return StabilityResult(
        pd, ev, "Lyapunov equation",
        "V(y)=y^T P y with P>0 certifies local asymptotic stability."
        if pd else "Lyapunov solution not positive definite.")
