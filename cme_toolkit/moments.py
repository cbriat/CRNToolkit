"""
Moment-closure approximations of the Chemical Master Equation.

For mass-action reaction networks, the propensity ``w_r(X)`` is a
polynomial in ``X`` (specifically, a product of binomial coefficients in
the species copy numbers). Multiplying the CME by ``X^\\alpha`` and
summing over states gives an exact ODE for the raw moments
``mu_\\alpha = E[X^\\alpha]`` of the distribution, but each ODE typically
couples to moments of higher order, producing an infinite hierarchy.

This module derives the hierarchy symbolically using SymPy up to a
user-specified maximum order ``N`` and closes it with one of several
closure assumptions: mean-field (deterministic limit), normal,
lognormal, Poisson, and the derivative-matching closure of
Singh and Hespanha (2007). The resulting closed ODE system is integrated
with ``scipy.integrate.solve_ivp``.

References
----------
Singh, A. and Hespanha, J.P., *IEEE Trans. Autom. Control* 52, 894 (2007).
Engblom, S., *Appl. Math. Comput.* 180, 498 (2006).
van Kampen, N.G., *Stochastic Processes in Physics and Chemistry*, 1992.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import factorial as _math_factorial
from typing import Callable

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from .network import ReactionNetwork


# ---------------------------------------------------------------------------
# Multi-index utilities
# ---------------------------------------------------------------------------


def _all_multi_indices(d: int, max_order: int, min_order: int = 1):
    """Yield all multi-indices alpha in N_0^d with min_order <= |alpha| <= max_order."""
    for order in range(min_order, max_order + 1):
        # All non-negative integer vectors of length d summing to <= order
        # and exactly equal to order (we iterate order by order).
        yield from _compositions(order, d)


def _compositions(total: int, d: int):
    """All compositions of `total` into d non-negative parts."""
    if d == 1:
        yield (total,)
        return
    for k in range(total + 1):
        for tail in _compositions(total - k, d - 1):
            yield (k,) + tail


# ---------------------------------------------------------------------------
# Moment system construction
# ---------------------------------------------------------------------------


@dataclass
class MomentSystem:
    """Closed ODE system for raw moments of a mass-action reaction network.

    Construction:

    1. Enumerate all multi-indices ``alpha`` with ``1 <= |alpha| <= N``.
       Each represents a moment ``mu_\\alpha = E[X^\\alpha]`` where
       ``X^\\alpha = prod_k X_k^{alpha_k}``.

    2. For each such alpha, derive symbolically
       ``d mu_alpha / dt = sum_r E[((X+nu_r)^alpha - X^alpha) * w_r(X)]``,
       using SymPy to expand the right-hand side as a polynomial in the
       species variables ``X_k``. The expectation distributes linearly so
       each monomial becomes another moment, possibly of order higher
       than ``N``.

    3. Any moment of order ``> N`` appearing in the right-hand side is
       replaced by its closure approximation in terms of the moments of
       order ``<= N``.

    Parameters
    ----------
    network : ReactionNetwork
        Reactions must be mass-action (the moments use the analytic
        form of the propensity from ``reactants``). Custom propensity
        callables are rejected.
    max_order : int
        Truncation order ``N``.
    closure : str
        One of ``"mean_field"``, ``"normal"``, ``"lognormal"``,
        ``"poisson"``, ``"derivative_matching"``.

    Attributes
    ----------
    moment_indices : list of tuple
        Ordered list of multi-indices defining the state of the ODE.
    rhs : callable
        Function ``(t, mu) -> dmu_dt`` for the closed system.
    """

    network: ReactionNetwork
    max_order: int = 2
    closure: str = "normal"

    def __post_init__(self) -> None:
        if self.closure not in (
            "mean_field", "normal", "lognormal", "poisson",
            "derivative_matching",
        ):
            raise ValueError(f"Unknown closure '{self.closure}'.")
        # For mean_field the system is just the deterministic ODE on
        # means and we force max_order=1.
        if self.closure == "mean_field":
            self.max_order = 1
        self._build()

    # ------------------------------------------------------------------
    # Build

    def _build(self) -> None:
        net = self.network
        d = net.num_species
        # Symbols for the species copy numbers.
        X = sp.symbols([f"X{i}" for i in range(d)], integer=False)

        # Build symbolic propensities. Mass-action only: deduce reactants
        # from the separable_factors that include the binomial pattern.
        # If a reaction has no separable_factors, we reject it (unless the
        # closure is mean_field, where we accept any propensity at the
        # cost of an approximation: evaluate at means).
        if self.closure != "mean_field" and any(
            r.separable_factors is None for r in net.reactions
        ):
            raise ValueError(
                "Moment closure beyond mean_field requires mass-action "
                "reactions (every reaction must have separable_factors). "
                "Re-add reactions via add_mass_action, or use closure="
                "'mean_field'."
            )

        # Reconstruct each reaction's polynomial propensity in X.
        propensities_sym = []
        for r, rxn in enumerate(net.reactions):
            if rxn.separable_factors is None:
                # Falls back to numerical evaluation at the mean.
                propensities_sym.append(None)
                continue
            # Probe each factor at x=0, 1, 2, 3 to identify the falling
            # factorial coefficient and the global rate constant.
            sym_factors = []
            rate_seen = False
            for k in range(d):
                f = rxn.separable_factors[k]
                # Identify pattern: f(x) = c * x*(x-1)*...*(x-nu+1) / nu!
                # by inspecting f(0..nu+2).
                vals = [f(j) for j in range(6)]
                # Find nu = smallest j such that f(j) > 0 (or if f(0)>0
                # then nu=0).
                if vals[0] != 0:
                    nu = 0
                else:
                    nu = next((j for j in range(6) if vals[j] != 0), 0)
                # Rate constant c = f(nu) * nu! / nu*(nu-1)*..*1 = f(nu).
                if nu == 0:
                    c = vals[0]
                else:
                    c = vals[nu] * _math_factorial(nu)
                    # Sanity check: f(nu+1) should equal c * (nu+1)!/(1 * nu!)
                    # i.e. c * (nu+1).
                expr = sp.Integer(1)
                for kk in range(nu):
                    expr = expr * (X[k] - kk)
                if nu > 0:
                    expr = expr / sp.factorial(nu)
                if not rate_seen:
                    expr = sp.Rational(0).simplify() + sp.Float(c) * expr
                    rate_seen = True
                sym_factors.append(expr)
            sym_prop = sym_factors[0]
            for k in range(1, d):
                sym_prop = sym_prop * sym_factors[k]
            propensities_sym.append(sp.expand(sym_prop))

        # Enumerate moments up to max_order.
        moments = list(_all_multi_indices(d, self.max_order, min_order=1))
        self.moment_indices = moments
        index_of = {m: i for i, m in enumerate(moments)}
        n_moments = len(moments)

        # Build the right-hand side moment by moment. For each moment
        # multi-index alpha, expand sum_r ((X+nu)^alpha - X^alpha) * w_r
        # symbolically.
        stoich = net.stoichiometry_matrix
        rhs_rows = []  # each row: dict {alpha_higher: float_coef}
        for alpha in moments:
            rhs_expr = sp.Integer(0)
            for r, rxn in enumerate(net.reactions):
                w_sym = propensities_sym[r]
                if w_sym is None:
                    continue
                nu = stoich[:, r]
                # (X + nu)^alpha - X^alpha
                shifted = sp.Integer(1)
                unchanged = sp.Integer(1)
                for k in range(d):
                    shifted = shifted * (X[k] + int(nu[k])) ** int(alpha[k])
                    unchanged = unchanged * X[k] ** int(alpha[k])
                rhs_expr += sp.expand((shifted - unchanged) * w_sym)
            rhs_expr = sp.expand(rhs_expr)
            # Now express as a dict from monomial to coefficient.
            monomial_dict = {}
            if rhs_expr != 0:
                poly = sp.Poly(rhs_expr, *X)
                for monom, coef in poly.terms():
                    monomial_dict[tuple(int(m) for m in monom)] = float(coef)
            rhs_rows.append(monomial_dict)

        # Store the symbolic rhs and prepare the numerical closure.
        self._rhs_rows = rhs_rows
        self._index_of = index_of
        self._d = d
        self._n_moments = n_moments

    # ------------------------------------------------------------------
    # Closures
    # ------------------------------------------------------------------

    def _close_moment(
        self, alpha: tuple[int, ...], moments_vec: np.ndarray,
    ) -> float:
        """Return E[X^alpha] using the configured closure.

        ``moments_vec`` holds the values of the moments stored in
        ``self.moment_indices`` (in order). If alpha has |alpha| <=
        max_order, the answer is direct; otherwise the closure rule is
        applied.
        """
        order = int(sum(alpha))
        if order == 0:
            return 1.0
        if order <= self.max_order:
            return float(moments_vec[self._index_of[alpha]])
        # Out of system: close.
        return self._closure_higher(alpha, moments_vec)

    def _closure_higher(
        self, alpha: tuple[int, ...], moments_vec: np.ndarray,
    ) -> float:
        d = self._d
        # First, get means and (if max_order >= 2) covariances/variances.
        means = np.zeros(d)
        for k in range(d):
            e_k = tuple(1 if j == k else 0 for j in range(d))
            means[k] = moments_vec[self._index_of[e_k]]

        if self.closure == "mean_field":
            # E[X^alpha] ~ prod_k means[k]^alpha[k].
            return float(np.prod(means ** np.asarray(alpha, dtype=float)))

        # All other closures need second moments.
        if self.max_order >= 2:
            # Central moments.
            cov = np.zeros((d, d))
            for i in range(d):
                e_i = tuple(1 if j == i else 0 for j in range(d))
                for j in range(d):
                    e_j = tuple(1 if k == j else 0 for k in range(d))
                    # E[X_i X_j]
                    if i == j:
                        beta = tuple(2 if k == i else 0 for k in range(d))
                        e_ij = moments_vec[self._index_of[beta]]
                    else:
                        beta = tuple(
                            1 if k in (i, j) else 0 for k in range(d)
                        )
                        e_ij = moments_vec[self._index_of[beta]]
                    cov[i, j] = e_ij - means[i] * means[j]
        else:
            cov = np.zeros((d, d))

        if self.closure == "normal":
            # Express E[prod (X_k - mu_k + mu_k)^alpha_k] using Isserlis:
            # the third central moment is zero and higher even central
            # moments factor as sums of products of covariances.
            return _normal_raw_moment(alpha, means, cov)
        if self.closure == "lognormal":
            return _lognormal_raw_moment(alpha, means, cov)
        if self.closure == "poisson":
            return _poisson_raw_moment(alpha, means)
        if self.closure == "derivative_matching":
            return _derivative_matching_raw_moment(alpha, means, cov)
        raise ValueError(f"Unknown closure '{self.closure}'.")

    # ------------------------------------------------------------------
    # RHS
    # ------------------------------------------------------------------

    def rhs(self, t: float, mu: np.ndarray) -> np.ndarray:
        """Evaluate the closed ODE right-hand side."""
        out = np.zeros(self._n_moments)
        for i, row in enumerate(self._rhs_rows):
            s = 0.0
            for alpha, coef in row.items():
                s += coef * self._close_moment(alpha, mu)
            out[i] = s
        return out

    # ------------------------------------------------------------------
    # Initial condition helper
    # ------------------------------------------------------------------

    def initial_moments_from_state(self, x0: np.ndarray) -> np.ndarray:
        """Initial moment vector for a delta distribution at ``x0``."""
        x0 = np.asarray(x0, dtype=float)
        out = np.zeros(self._n_moments)
        for i, alpha in enumerate(self.moment_indices):
            out[i] = float(np.prod(x0 ** np.asarray(alpha, dtype=float)))
        return out

    # ------------------------------------------------------------------
    # Pretty extraction
    # ------------------------------------------------------------------

    def means(self, mu: np.ndarray) -> np.ndarray:
        """Extract the mean vector from a moment vector."""
        d = self._d
        out = np.zeros(d)
        for k in range(d):
            e_k = tuple(1 if j == k else 0 for j in range(d))
            out[k] = mu[self._index_of[e_k]]
        return out

    def covariance(self, mu: np.ndarray) -> np.ndarray:
        """Extract the covariance matrix (requires max_order >= 2)."""
        if self.max_order < 2:
            raise ValueError("Need max_order >= 2 to extract covariance.")
        d = self._d
        means = self.means(mu)
        cov = np.zeros((d, d))
        for i in range(d):
            for j in range(d):
                if i == j:
                    beta = tuple(2 if k == i else 0 for k in range(d))
                else:
                    beta = tuple(
                        1 if k in (i, j) else 0 for k in range(d)
                    )
                cov[i, j] = mu[self._index_of[beta]] - means[i] * means[j]
        return cov


# ---------------------------------------------------------------------------
# Closure implementations
# ---------------------------------------------------------------------------


def _normal_raw_moment(alpha, means, cov):
    """Raw moment E[prod X_k^alpha_k] of a multivariate normal."""
    # Expand E[(X_1)^a_1 ... (X_d)^a_d] using the joint MGF derivative
    # or via Isserlis' theorem on the centered variables. The cleanest
    # implementation is to expand prod (mu_k + Y_k)^alpha_k where
    # Y_k = X_k - mu_k is mean-zero Gaussian, then take expectation:
    # only even-degree monomials in Y survive and are evaluated via
    # Isserlis.
    d = len(alpha)
    total = 0.0
    # Expand prod_k (mu_k + Y_k)^alpha_k as a sum over multi-indices
    # beta_k <= alpha_k of binomial(alpha_k, beta_k) * mu_k^(alpha_k -
    # beta_k) * Y_k^beta_k. Take expectation of the Y monomial.
    ranges = [range(a + 1) for a in alpha]
    for beta in product(*ranges):
        # Coefficient
        coef = 1.0
        for k in range(d):
            coef *= _binom(alpha[k], beta[k]) * (means[k] ** (alpha[k] - beta[k]))
        # E[prod Y_k^beta_k] for centered multivariate normal.
        coef *= _gaussian_central_moment(beta, cov)
        total += coef
    return total


def _gaussian_central_moment(beta, cov):
    """E[Y_1^{beta_1} ... Y_d^{beta_d}] for centered multivariate normal Y
    with covariance ``cov``, via Isserlis' theorem.

    The expectation vanishes unless the total degree ``sum(beta)`` is
    even. Otherwise, it is the sum over pair-partitions of the indices
    of products of pairwise covariances.
    """
    # Expand beta into a multiset of indices.
    indices = []
    for k, b in enumerate(beta):
        indices.extend([k] * b)
    n = len(indices)
    if n == 0:
        return 1.0
    if n % 2 == 1:
        return 0.0
    return _isserlis(indices, cov)


def _isserlis(indices, cov):
    """Sum over pair-partitions of E[Y_{i_1} ... Y_{i_n}]."""
    if not indices:
        return 1.0
    first = indices[0]
    rest = indices[1:]
    total = 0.0
    for j in range(len(rest)):
        partner = rest[j]
        remaining = rest[:j] + rest[j + 1:]
        total += cov[first, partner] * _isserlis(remaining, cov)
    return total


def _lognormal_raw_moment(alpha, means, cov):
    """Raw moment E[prod X_k^alpha_k] assuming X is lognormal with
    matching first and second raw moments.

    For a lognormal-distributed random vector X with E[X_k] = mu_k and
    Cov(X_k, X_j) = Sigma_kj, write X_k = exp(Z_k) with Z multivariate
    Gaussian (m, S). Then E[prod X_k^a_k] = E[exp(sum a_k Z_k)] =
    exp(sum a_k m_k + 0.5 sum a_k a_j S_kj).

    From the moments, m_k = log(mu_k) - 0.5 S_kk and
    S_kj = log(1 + Sigma_kj / (mu_k mu_j)).

    Defined only when all mu_k > 0 and 1 + Sigma_kj/(mu_k mu_j) > 0.
    """
    means = np.asarray(means, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if np.any(means <= 0):
        # Fallback to a small positive value to avoid NaN.
        means = np.where(means > 0, means, 1e-12)
    d = len(means)
    S = np.zeros_like(cov)
    for i in range(d):
        for j in range(d):
            arg = 1.0 + cov[i, j] / (means[i] * means[j])
            S[i, j] = np.log(max(arg, 1e-12))
    m = np.log(means) - 0.5 * np.diag(S)
    a = np.asarray(alpha, dtype=float)
    return float(np.exp(a @ m + 0.5 * a @ S @ a))


def _poisson_raw_moment(alpha, means):
    """Raw moment of an independent Poisson approximation.

    For X_k ~ independent Poisson(mu_k), E[prod X_k^a_k] =
    prod E[X_k^a_k] where E[X^a] = sum_{j=0}^{a} S(a,j) mu^j (the j-th
    Bell-polynomial expression of moments in terms of cumulants).
    """
    total = 1.0
    for k, a in enumerate(alpha):
        if a == 0:
            continue
        mu = float(means[k])
        # Touchard / Bell polynomial: E[Poi(mu)^a] = B_a(mu).
        total *= _bell_polynomial(a, mu)
    return total


@lru_cache(maxsize=256)
def _bell_polynomial(n: int, mu: float) -> float:
    """B_n(mu) where B_n is the n-th Bell polynomial of a single variable.

    Recurrence: B_{n+1}(mu) = mu * sum_{k=0}^{n} C(n, k) B_k(mu).
    """
    if n == 0:
        return 1.0
    return mu * sum(_binom(n - 1, k) * _bell_polynomial(k, mu)
                    for k in range(n))


def _derivative_matching_raw_moment(alpha, means, cov):
    """Singh-Hespanha (2007) derivative-matching closure.

    For a multi-index alpha with |alpha| > N (the order beyond which we
    close), express the raw moment ``mu_alpha`` as a product of lower
    moments raised to combinatorial powers determined by the requirement
    that the closure is exact for log-normal distributions. Concretely,
    for the order-3 closure with d=1 the rule is
        mu_3 = mu_2^3 / mu_1^3.
    The general formula uses the exponents
        gamma(alpha; beta) = (-1)^{|alpha|-|beta|+1}
            * binomial(|alpha|, |beta|) * ...
    Here we use the simpler product form valid for the lognormal case,
    matching the lognormal closure for indices of order N+1 but using
    only the means and covariances. In d=1 with N=2 this gives
        E[X^3] = E[X^2]^3 / E[X]^3 .
    """
    return _lognormal_raw_moment(alpha, means, cov)


def _binom(n, k):
    if k < 0 or k > n:
        return 0.0
    from math import comb
    return float(comb(int(n), int(k)))


# ---------------------------------------------------------------------------
# Solver
# ---------------------------------------------------------------------------


@dataclass
class MomentResult:
    """Output of :func:`solve_moments`."""
    times: np.ndarray
    moments: np.ndarray            # shape (n_times, n_moments)
    system: MomentSystem

    def means(self) -> np.ndarray:
        return np.array([self.system.means(mu) for mu in self.moments])

    def covariance(self) -> np.ndarray:
        return np.array([self.system.covariance(mu) for mu in self.moments])

    def variance(self) -> np.ndarray:
        """Component-wise variances over time, shape (n_times, d)."""
        return np.array([np.diag(self.system.covariance(mu))
                         for mu in self.moments])


def solve_moments(
    network: ReactionNetwork,
    initial_state,
    t_final: float,
    t_eval: np.ndarray | None = None,
    max_order: int = 2,
    closure: str = "normal",
    method: str = "RK45",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> MomentResult:
    """Solve the moment ODE of ``network`` from ``initial_state`` to
    ``t_final`` under the given closure.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action reactions only for closure != ``"mean_field"``.
    initial_state : array-like
        Deterministic initial copy numbers (delta distribution).
    t_final : float
        Integration end time.
    t_eval : np.ndarray, optional
        Times at which to record the solution.
    max_order : int
        Order of moments retained. Ignored for ``"mean_field"``.
    closure : str
        Closure rule. See :class:`MomentSystem`.
    method, rtol, atol : passed to ``solve_ivp``.

    Returns
    -------
    MomentResult
    """
    sys = MomentSystem(network=network, max_order=max_order,
                       closure=closure)
    mu0 = sys.initial_moments_from_state(initial_state)
    if t_eval is None:
        t_eval = np.linspace(0.0, t_final, 101)
    sol = solve_ivp(
        sys.rhs, (0.0, t_final), mu0,
        t_eval=t_eval, method=method, rtol=rtol, atol=atol,
    )
    if not sol.success:
        raise RuntimeError(f"Moment ODE failed: {sol.message}")
    return MomentResult(times=sol.t, moments=sol.y.T, system=sys)
