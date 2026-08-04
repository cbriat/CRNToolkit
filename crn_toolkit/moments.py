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

from .exceptions import ConvergenceError, NetworkError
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

        stoich = net.stoichiometry_matrix

        # Build the symbolic propensities directly from the recorded
        # mass-action data (``reactants`` and ``rate_constant``). Never
        # reverse-engineer them by probing ``separable_factors``: that
        # cannot see reactions whose order exceeds the probe range and
        # depends on which factor happens to carry the rate constant.
        if self.closure != "mean_field" and any(
            r.reactants is None or r.rate_constant is None
            for r in net.reactions
        ):
            raise NetworkError(
                "Moment closure beyond mean_field requires mass-action "
                "reactions (every reaction must record `reactants` and "
                "`rate_constant`). Re-add reactions via add_mass_action, "
                "or use closure='mean_field'."
            )

        propensities_sym = []
        # Reactions whose propensity is an opaque callable. Under the
        # mean_field closure they are evaluated numerically at the
        # current mean vector rather than dropped.
        numeric_terms: list[tuple] = []
        for r, rxn in enumerate(net.reactions):
            if rxn.reactants is None or rxn.rate_constant is None:
                propensities_sym.append(None)
                numeric_terms.append((rxn, stoich[:, r].copy()))
                continue
            # w_r(X) = rate * prod_k X_k (X_k - 1) ... (X_k - nu_k + 1) / nu_k!
            expr = sp.Float(float(rxn.rate_constant))
            for k in range(d):
                nu = int(rxn.reactants[k])
                for j in range(nu):
                    expr = expr * (X[k] - j)
                if nu > 1:
                    expr = expr / sp.factorial(nu)
            propensities_sym.append(sp.expand(expr))

        # Enumerate moments up to max_order.
        moments = list(_all_multi_indices(d, self.max_order, min_order=1))
        self.moment_indices = moments
        index_of = {m: i for i, m in enumerate(moments)}
        n_moments = len(moments)

        # Build the right-hand side moment by moment. For each moment
        # multi-index alpha, expand sum_r ((X+nu)^alpha - X^alpha) * w_r
        # symbolically.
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
        self._numeric_terms = numeric_terms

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
            if self.max_order <= 2:
                # Full Gaussianity and the kappa_3 = 0 cumulant closure
                # coincide when only means and covariances are tracked,
                # so use the direct Isserlis expansion.
                return _normal_raw_moment(alpha, means, cov)
            # With moments of order 3 and above tracked, assuming full
            # Gaussianity would discard them. Close instead by setting
            # the cumulants of order > max_order to zero, which keeps
            # every tracked moment.
            return _cumulant_closed_moment(alpha, self._cumulants(moments_vec),
                                           self.max_order)
        if self.closure == "lognormal":
            return _lognormal_raw_moment(alpha, means, cov)
        if self.closure == "poisson":
            return _poisson_raw_moment(alpha, means)
        if self.closure == "derivative_matching":
            return _derivative_matching_raw_moment(
                alpha, moments_vec, self._index_of, self.max_order,
                means, cov,
            )
        raise ValueError(f"Unknown closure '{self.closure}'.")

    def _cumulants(self, moments_vec: np.ndarray) -> dict:
        """Joint cumulants of the tracked moments, cached per rhs call."""
        cache = getattr(self, "_cumulant_cache", None)
        if cache is None:
            cache = _joint_cumulants(
                self._index_of, moments_vec, self._d, self.max_order,
            )
            self._cumulant_cache = cache
        return cache

    # ------------------------------------------------------------------
    # RHS
    # ------------------------------------------------------------------

    def rhs(self, t: float, mu: np.ndarray) -> np.ndarray:
        """Evaluate the closed ODE right-hand side."""
        out = np.zeros(self._n_moments)
        # Cumulants of the tracked moments, shared by every closure call
        # in this evaluation (only the ``normal`` closure needs them).
        self._cumulant_cache = None
        for i, row in enumerate(self._rhs_rows):
            s = 0.0
            for alpha, coef in row.items():
                s += coef * self._close_moment(alpha, mu)
            out[i] = s
        if self._numeric_terms:
            # mean_field only: reactions with an opaque propensity
            # callable contribute nu_r * w_r(means, t). They must not be
            # silently dropped from the ODE.
            means = self.means(mu)
            d = self._d
            for rxn, nu in self._numeric_terms:
                w = rxn.evaluate(means, t)
                for k in range(d):
                    if nu[k] != 0:
                        e_k = tuple(1 if j == k else 0 for j in range(d))
                        out[self._index_of[e_k]] += float(nu[k]) * w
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


@lru_cache(maxsize=None)
def _stirling2(n: int, k: int) -> int:
    """Stirling number of the second kind S(n, k)."""
    if n == 0 and k == 0:
        return 1
    if n == 0 or k == 0:
        return 0
    return k * _stirling2(n - 1, k) + _stirling2(n - 1, k - 1)


def _bell_polynomial(n: int, mu: float) -> float:
    """B_n(mu) where B_n is the n-th Bell (Touchard) polynomial.

    ``B_n(mu) = sum_k S(n, k) mu^k`` with ``S`` the Stirling numbers of
    the second kind. Only the integer Stirling numbers are memoised: the
    function itself must not be cached, since ``mu`` varies continuously
    along an integration and would make the cache both useless and
    unbounded.
    """
    return float(sum(_stirling2(n, k) * mu ** k for k in range(n + 1)))


# ---------------------------------------------------------------------------
# Set partitions, joint cumulants and the cumulant-truncation closure
# ---------------------------------------------------------------------------


def _set_partitions(items: list):
    """Yield every set partition of ``items`` as a list of lists."""
    if not items:
        yield []
        return
    first, rest = items[0], items[1:]
    for part in _set_partitions(rest):
        for i in range(len(part)):
            yield part[:i] + [[first] + part[i]] + part[i + 1:]
        yield [[first]] + part


@lru_cache(maxsize=None)
def _partition_terms(alpha: tuple, max_block: int) -> tuple:
    """Set partitions of the multiset ``alpha`` grouped by block pattern.

    Returns a tuple of ``(blocks, count)`` where ``blocks`` is a sorted
    tuple of multi-indices (one per block of the partition) and ``count``
    is the number of distinct set partitions producing that pattern.
    Partitions containing a block of more than ``max_block`` elements are
    discarded, which is exactly the truncation used by the cumulant
    closure.
    """
    d = len(alpha)
    items = []
    for k, a in enumerate(alpha):
        items.extend([k] * int(a))
    counts: dict = {}
    for part in _set_partitions(list(range(len(items)))):
        if any(len(b) > max_block for b in part):
            continue
        blocks = []
        for b in part:
            beta = [0] * d
            for i in b:
                beta[items[i]] += 1
            blocks.append(tuple(beta))
        key = tuple(sorted(blocks))
        counts[key] = counts.get(key, 0) + 1
    return tuple(counts.items())


def _joint_cumulants(index_of, moments_vec, d: int, max_order: int) -> dict:
    """Joint cumulants up to ``max_order`` from the tracked raw moments.

    Uses the Moebius inversion of ``mu_S = sum_pi prod_B kappa_B``:
    ``kappa_S = sum_pi (-1)^{|pi|-1} (|pi|-1)! prod_B mu_B``.
    """
    mu = {}
    for order in range(1, max_order + 1):
        for beta in _compositions(order, d):
            mu[beta] = float(moments_vec[index_of[beta]])
    kappa = {}
    for order in range(1, max_order + 1):
        for beta in _compositions(order, d):
            total = 0.0
            for blocks, count in _partition_terms(beta, order):
                prod = 1.0
                for b in blocks:
                    prod *= mu[b]
                m = len(blocks)
                total += count * ((-1) ** (m - 1)) * _math_factorial(m - 1) * prod
            kappa[beta] = total
    return kappa


def _cumulant_closed_moment(alpha, kappa: dict, max_order: int) -> float:
    """``E[X^alpha]`` with all cumulants of order > ``max_order`` set to 0.

    ``mu_alpha = sum_pi prod_B kappa_B`` over set partitions of the
    multiset ``alpha``; dropping the higher cumulants simply removes the
    partitions containing a block larger than ``max_order``.
    """
    total = 0.0
    for blocks, count in _partition_terms(tuple(alpha), max_order):
        prod = 1.0
        for b in blocks:
            prod *= kappa[b]
        total += count * prod
    return float(total)


@lru_cache(maxsize=None)
def _dm_exponents(alpha: tuple, max_order: int) -> tuple:
    """Singh-Hespanha (2007) derivative-matching exponents.

    The closure writes ``mu_alpha ~ prod_beta mu_beta^{gamma_beta}`` over
    the tracked multi-indices ``beta <= alpha`` with
    ``1 <= |beta| <= max_order``. The exponents are fixed by requiring
    that the closure be exact whenever the distribution is such that all
    the derivative-matching conditions hold, which reduces to the linear
    system (Singh and Hespanha 2007, Theorem 1)

        prod_k C(alpha_k, theta_k)
            = sum_beta gamma_beta prod_k C(beta_k, theta_k)

    for every tracked ``theta``. The system is triangular with unit
    diagonal in any ordering refining the componentwise partial order,
    so it always has a unique solution.
    """
    d = len(alpha)
    betas = [
        beta
        for order in range(1, max_order + 1)
        for beta in _compositions(order, d)
        if all(beta[k] <= alpha[k] for k in range(d))
    ]
    n = len(betas)
    M = np.zeros((n, n))
    rhs = np.zeros(n)
    for i, theta in enumerate(betas):
        for j, beta in enumerate(betas):
            p = 1.0
            for k in range(d):
                p *= _binom(beta[k], theta[k])
            M[i, j] = p
        p = 1.0
        for k in range(d):
            p *= _binom(alpha[k], theta[k])
        rhs[i] = p
    gamma = np.linalg.solve(M, rhs)
    return tuple((beta, float(g)) for beta, g in zip(betas, gamma))


def _derivative_matching_raw_moment(
    alpha, moments_vec, index_of, max_order, means, cov,
):
    """Singh-Hespanha (2007) derivative-matching closure.

    For a multi-index ``alpha`` with ``|alpha| > N`` the raw moment is
    approximated by the separable product

        mu_alpha ~ prod_beta mu_beta^{gamma_beta}

    over the *tracked* moments ``beta``, with the exponents
    ``gamma_beta`` from :func:`_dm_exponents`. Unlike a plain lognormal
    surrogate this uses every tracked moment, so for ``N >= 3`` the third
    and higher moments actually enter the closure. For ``d = 1`` and
    ``N = 2`` it reduces to the familiar ``E[X^3] = E[X^2]^3 / E[X]^3``.

    The product form requires strictly positive moments; if any tracked
    moment is non-positive we fall back to the lognormal closure, which
    applies the same guard.
    """
    exponents = _dm_exponents(tuple(alpha), int(max_order))
    log_total = 0.0
    for beta, gamma in exponents:
        m = float(moments_vec[index_of[beta]])
        if m <= 0.0:
            return _lognormal_raw_moment(alpha, means, cov)
        log_total += gamma * np.log(m)
    return float(np.exp(log_total))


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
        raise ConvergenceError(f"Moment ODE failed: {sol.message}")
    return MomentResult(times=sol.t, moments=sol.y.T, system=sys)
