"""
Phase-type distributions and their exact representation as a reaction
network.

A continuous phase-type (PH) random variable is the time to absorption of
a continuous-time Markov chain on ``d`` transient states plus one
absorbing state, with initial distribution ``alpha`` over the transient
states (and ``1 - alpha.sum()`` mass on the absorbing state at time 0,
the "defect"). Writing the sub-generator on the transient states as
``H`` (an ``(d, d)`` matrix with ``H_ii < 0``, ``H_ij >= 0`` for
``i != j``, and row sums ``<= 0``), the PDF, CDF and moments are:

.. math::

   f(t) = \\alpha \\exp(H t) (-H \\mathbf{1}),
   \\quad
   F(t) = 1 - \\alpha \\exp(H t) \\mathbf{1},
   \\quad
   \\mathbb{E}[\\tau^k] = k!\\,\\alpha (-H)^{-k} \\mathbf{1}.

PH distributions are dense in the family of distributions on
``[0, \\infty)``, which makes them attractive for approximating arbitrary
positive delays. This module provides:

* The :class:`PhaseType` class, with PDF/CDF/moment/sample methods and
  named constructors for the common structured families (exponential,
  Erlang, hyperexponential, hyper-Erlang, Coxian).
* :func:`PhaseType.fit_em` for hyper-Erlang EM fitting from i.i.d. samples,
  following the structured PH-fitting algorithm of Thummler, Buchholz and
  Telek (2006).
* :func:`PhaseType.from_moments` for two-moment matching (Bobbio,
  Horvath and Telek 2005, simplified branch).
* :func:`PhaseType.to_reaction_network` for converting a PH distribution
  to an irreducible unimolecular reaction network whose absorption time
  is exactly PH-distributed (Briat and Khammash 2018, Proposition 9).
* :func:`augment_with_phase_delays` for taking an existing reaction
  network whose delayed reactions carry PH delays and constructing the
  exact augmented network with phase species in place of the delays.

References
----------
Briat, C. and Khammash, M.,
*Ergodicity analysis and antithetic integral control of a class of
stochastic reaction networks with delays*, arXiv:1811.09188 (2018).
Bobbio, A., Horvath, A. and Telek, M., *Stoch. Models* 21, 303 (2005).
Thummler, A., Buchholz, P. and Telek, M.,
*IEEE Trans. Dependable Secure Comput.* 3, 245 (2006).
Asmussen, S., Nerman, O. and Olsson, M., *Scand. J. Statist.* 23, 419 (1996).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import scipy.linalg as sla

from .exceptions import NetworkError
from .network import ReactionNetwork


# ---------------------------------------------------------------------------
# PhaseType class
# ---------------------------------------------------------------------------


@dataclass
class PhaseType:
    """A continuous phase-type distribution ``PH(H, alpha)``.

    Parameters
    ----------
    H : ndarray, shape (d, d)
        Sub-generator on the ``d`` transient states. Off-diagonal entries
        non-negative, diagonal entries negative, row sums non-positive.
    alpha : ndarray, shape (d,)
        Initial probability distribution over transient states. Sum may
        be at most 1; the deficit ``1 - alpha.sum()`` is the probability
        of starting in the absorbing state (immediate absorption).
    """

    H: np.ndarray
    alpha: np.ndarray

    def __post_init__(self) -> None:
        self.H = np.asarray(self.H, dtype=float)
        self.alpha = np.asarray(self.alpha, dtype=float).flatten()
        d = self.H.shape[0]
        if self.H.shape != (d, d):
            raise NetworkError(f"H must be square, got shape {self.H.shape}.")
        if self.alpha.shape != (d,):
            raise NetworkError(
                f"alpha must have length d={d}, got shape "
                f"{self.alpha.shape}."
            )
        # Validation.
        off_diag = self.H - np.diag(np.diag(self.H))
        if np.any(off_diag < -1e-12):
            raise NetworkError("Off-diagonal entries of H must be >= 0.")
        if np.any(np.diag(self.H) > 1e-12):
            raise NetworkError("Diagonal entries of H must be <= 0.")
        row_sums = self.H.sum(axis=1)
        if np.any(row_sums > 1e-12):
            raise NetworkError("Row sums of H must be <= 0.")
        if np.any(self.alpha < -1e-12) or self.alpha.sum() > 1.0 + 1e-12:
            raise NetworkError(
                "alpha must be non-negative with sum at most 1."
            )

    # ------------------------------------------------------------------
    # Geometry

    @property
    def d(self) -> int:
        return self.H.shape[0]

    @property
    def absorption_rates(self) -> np.ndarray:
        """``-H @ 1``: rate of absorption from each transient state."""
        return -self.H @ np.ones(self.d)

    @property
    def defect(self) -> float:
        """Probability of immediate absorption at time 0."""
        return float(1.0 - self.alpha.sum())

    # ------------------------------------------------------------------
    # Density, CDF, moments

    def pdf(self, t) -> np.ndarray:
        """Probability density at scalar or array of times.

        Returns a float for scalar input and an ndarray of matching shape
        for array input, including length-1 arrays.
        """
        scalar = np.ndim(t) == 0
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros_like(t)
        h = self.absorption_rates
        for k, ti in enumerate(t):
            if ti < 0:
                out[k] = 0.0
            else:
                out[k] = float(self.alpha @ sla.expm(self.H * ti) @ h)
        return float(out[0]) if scalar else out

    def cdf(self, t) -> np.ndarray:
        """CDF at scalar or array of times.

        Returns a float for scalar input and an ndarray of matching shape
        for array input, including length-1 arrays.
        """
        scalar = np.ndim(t) == 0
        t = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.zeros_like(t)
        ones = np.ones(self.d)
        for k, ti in enumerate(t):
            if ti < 0:
                out[k] = 0.0
            else:
                out[k] = float(1.0 - self.alpha @ sla.expm(self.H * ti) @ ones)
        return float(out[0]) if scalar else out

    def moment(self, k: int) -> float:
        """``E[tau^k] = k! alpha (-H)^{-k} 1``."""
        if k < 1:
            return 1.0 if k == 0 else 0.0
        from math import factorial
        Hinv = np.linalg.inv(-self.H)
        v = np.ones(self.d)
        for _ in range(k):
            v = Hinv @ v
        return float(factorial(k) * self.alpha @ v)

    def mean(self) -> float:
        return self.moment(1)

    def variance(self) -> float:
        m1 = self.moment(1)
        m2 = self.moment(2)
        return m2 - m1 ** 2

    def std(self) -> float:
        return float(np.sqrt(self.variance()))

    def cv(self) -> float:
        """Coefficient of variation (std / mean)."""
        return self.std() / self.mean()

    # ------------------------------------------------------------------
    # Sampling

    def sample(self, rng=None, size=None) -> np.ndarray | float:
        """Draw samples by simulating the absorbing CTMC.

        Returns a scalar if ``size`` is None, else an array.
        """
        if rng is None:
            rng = np.random.default_rng()
        if size is None:
            return float(self._sample_one(rng))
        size = (size,) if isinstance(size, int) else tuple(size)
        out = np.empty(size)
        flat = out.reshape(-1)
        for i in range(flat.size):
            flat[i] = self._sample_one(rng)
        return out.reshape(size)

    def _sample_one(self, rng: np.random.Generator) -> float:
        # With probability defect, immediate absorption.
        if rng.random() < self.defect:
            return 0.0
        # Sample initial transient state from alpha (renormalised).
        p = self.alpha / self.alpha.sum()
        i = int(rng.choice(self.d, p=p))
        t = 0.0
        while True:
            # Exit rate from state i.
            exit_rate = -self.H[i, i]
            if exit_rate <= 0:
                # State i is absorbing in disguise; we should be done.
                return t
            dt = rng.exponential(1.0 / exit_rate)
            t += dt
            # Where do we jump to? Use the embedded chain probabilities.
            transitions = self.H[i].copy()
            transitions[i] = 0.0
            absorption_rate = self.absorption_rates[i]
            total = transitions.sum() + absorption_rate
            if total <= 0:
                return t
            r = rng.random() * total
            cumul = 0.0
            jumped = False
            for j in range(self.d):
                if j == i:
                    continue
                cumul += transitions[j]
                if r < cumul:
                    i = j
                    jumped = True
                    break
            if not jumped:
                return t

    # ------------------------------------------------------------------
    # Named constructors (structured PH families)
    # ------------------------------------------------------------------

    @classmethod
    def exponential(cls, rate: float) -> "PhaseType":
        """Exponential distribution with given rate."""
        return cls(H=np.array([[-rate]]), alpha=np.array([1.0]))

    @classmethod
    def erlang(cls, shape: int, rate: float) -> "PhaseType":
        """Erlang(shape, rate): sum of `shape` iid Exp(rate)."""
        if shape < 1:
            raise NetworkError("shape must be >= 1.")
        H = -rate * np.eye(shape)
        for i in range(shape - 1):
            H[i, i + 1] = rate
        alpha = np.zeros(shape)
        alpha[0] = 1.0
        return cls(H=H, alpha=alpha)

    @classmethod
    def hyperexponential(
        cls, rates: Sequence[float], weights: Sequence[float],
    ) -> "PhaseType":
        """Hyperexponential: mixture of independent exponentials.

        Phase ``i`` has its own rate ``rates[i]``, and ``weights[i]``
        is the probability of starting in phase ``i``.
        """
        rates = np.asarray(rates, dtype=float)
        weights = np.asarray(weights, dtype=float)
        if rates.shape != weights.shape:
            raise NetworkError("rates and weights must have the same shape.")
        if not np.isclose(weights.sum(), 1.0):
            raise NetworkError("weights must sum to 1.")
        d = len(rates)
        H = -np.diag(rates)
        alpha = weights.copy()
        return cls(H=H, alpha=alpha)

    @classmethod
    def hyper_erlang(
        cls,
        shapes: Sequence[int],
        rates: Sequence[float],
        weights: Sequence[float],
    ) -> "PhaseType":
        """Hyper-Erlang: weighted mixture of Erlang branches."""
        shapes = list(shapes)
        rates = list(rates)
        weights = np.asarray(weights, dtype=float)
        if len(shapes) != len(rates) or len(shapes) != len(weights):
            raise NetworkError("shapes, rates and weights must agree in length.")
        if not np.isclose(weights.sum(), 1.0):
            raise NetworkError("weights must sum to 1.")

        d = int(sum(shapes))
        H = np.zeros((d, d))
        alpha = np.zeros(d)
        offset = 0
        for r_j, lam_j, w_j in zip(shapes, rates, weights):
            block = -lam_j * np.eye(r_j)
            for i in range(r_j - 1):
                block[i, i + 1] = lam_j
            H[offset:offset + r_j, offset:offset + r_j] = block
            alpha[offset] = w_j
            offset += r_j
        return cls(H=H, alpha=alpha)

    @classmethod
    def coxian(
        cls, rates: Sequence[float], completion_probs: Sequence[float],
    ) -> "PhaseType":
        """Coxian distribution: sequential phases with early absorption.

        At each phase i (for i = 1..d-1), the chain either advances to
        phase i+1 with probability ``1 - completion_probs[i]`` or jumps
        directly to the absorbing state with probability
        ``completion_probs[i]``, both at the rate ``rates[i]``. The
        final phase d always absorbs at rate ``rates[d-1]``.
        """
        rates = np.asarray(rates, dtype=float)
        completion_probs = np.asarray(completion_probs, dtype=float)
        d = len(rates)
        if completion_probs.shape != (d,):
            raise NetworkError(
                "completion_probs must have length len(rates)."
            )
        H = np.zeros((d, d))
        for i in range(d):
            H[i, i] = -rates[i]
            if i + 1 < d:
                H[i, i + 1] = (1.0 - completion_probs[i]) * rates[i]
        alpha = np.zeros(d)
        alpha[0] = 1.0
        return cls(H=H, alpha=alpha)

    # ------------------------------------------------------------------
    # Moment-matching constructor
    # ------------------------------------------------------------------

    @classmethod
    def from_moments(
        cls, mean: float, variance: float | None = None,
        cv: float | None = None,
    ) -> "PhaseType":
        """Build a structured PH matching the given first two moments.

        Both branches match the requested mean and variance *exactly*.

        If ``cv <= 1`` (low variability) the Bobbio-Horvath-Telek (2005)
        acyclic construction is used: with ``n = ceil(1 / cv^2)`` so that
        ``1/n <= cv^2 <= 1/(n-1)``, the distribution is the mixture

            p * Erlang(n - 1, lambda) + (1 - p) * Erlang(n, lambda)

        with a *shared* rate ``lambda``. A single Erlang(n, n/mean) has
        variance pinned at ``mean^2 / n`` and therefore only matches the
        requested variance when ``1 / cv^2`` is an integer; the extra
        mixing weight is exactly the free parameter needed to hit any
        ``cv^2`` in the interval. Solving

            mean = (n - p) / lambda,
            E[X^2] = n (n + 1 - 2p) / lambda^2

        gives ``p = (n cv^2 - sqrt(n (1 - (n-1) cv^2))) / (1 + cv^2)``
        and ``lambda = (n - p) / mean``.

        If ``cv > 1`` (high variability) a two-phase hyperexponential
        with balanced means is returned.
        """
        if mean <= 0:
            raise NetworkError("mean must be positive.")
        if variance is None and cv is None:
            raise NetworkError("Provide either variance or cv.")
        if variance is None:
            variance = (cv * mean) ** 2
        cv2 = variance / mean ** 2
        if cv2 <= 0:
            raise NetworkError("Variance must be strictly positive.")
        if cv2 <= 1.0:
            # Bobbio-Horvath-Telek mixture of Erlang(n-1) and Erlang(n)
            # sharing one rate; matches both moments exactly.
            n = max(1, int(np.ceil(1.0 / cv2 - 1e-12)))
            disc = n * (1.0 - (n - 1) * cv2)
            p = (n * cv2 - np.sqrt(max(disc, 0.0))) / (1.0 + cv2)
            p = float(min(max(p, 0.0), 1.0))
            rate = (n - p) / mean
            if n == 1 or p <= 1e-12:
                return cls.erlang(n, rate)
            return cls.hyper_erlang(
                [n - 1, n], [rate, rate], [p, 1.0 - p],
            )
        # Hyperexponential of 2 branches with equal probabilities and
        # rates chosen to match the variance.
        # Let p = 0.5. Then m = 0.5 (1/lam1 + 1/lam2) and
        # E[X^2] = 0.5 (2/lam1^2 + 2/lam2^2).
        # Solve for lam1, lam2 given m and var.
        # Using the standard balanced-mean parametrisation
        # (see Bobbio et al. 2005, eq. 12), pick:
        p1 = 0.5 * (1.0 + np.sqrt((cv2 - 1.0) / (cv2 + 1.0)))
        p2 = 1.0 - p1
        lam1 = 2.0 * p1 / mean
        lam2 = 2.0 * p2 / mean
        return cls.hyperexponential([lam1, lam2], [p1, p2])

    # ------------------------------------------------------------------
    # EM fitting on a hyper-Erlang skeleton
    # ------------------------------------------------------------------

    @classmethod
    def fit_em(
        cls,
        samples: np.ndarray,
        shapes: Sequence[int] = (1, 2, 3),
        max_iter: int = 200,
        tol: float = 1e-6,
        seed: int | None = None,
        verbose: bool = False,
    ) -> "PhaseType":
        """Fit a hyper-Erlang PH to ``samples`` using EM.

        The structure is fixed by ``shapes``: branch ``j`` is an Erlang
        with that many phases. The branch rates ``lambda_j`` and the
        mixture weights ``p_j`` are estimated by maximum likelihood.

        Parameters
        ----------
        samples : array-like
            Non-negative iid samples to fit.
        shapes : sequence of int
            Number of phases in each Erlang branch. Total phase count
            is ``sum(shapes)``.
        max_iter : int
        tol : float
            Convergence tolerance on the log-likelihood improvement.
        seed : int, optional
            For reproducibility of the initialisation.
        verbose : bool

        Returns
        -------
        PhaseType
            Fitted hyper-Erlang.
        """
        samples = np.asarray(samples, dtype=float).ravel()
        if np.any(samples < 0):
            raise NetworkError("samples must be non-negative.")
        rng = np.random.default_rng(seed)
        m = len(shapes)
        shapes = np.asarray(shapes, dtype=int)
        # Initialise rates as 1 / sample-mean and weights uniform.
        sample_mean = float(samples.mean())
        rates = np.full(m, 1.0 / max(sample_mean, 1e-12))
        # Perturb each rate so branches start distinguishable.
        rates *= np.linspace(0.5, 2.0, m) * rng.uniform(0.8, 1.2, size=m)
        weights = np.full(m, 1.0 / m)

        prev_ll = -np.inf
        for it in range(max_iter):
            # E step: branch densities and posteriors. Work in logs
            # throughout: `lam ** r` and `samples ** (r - 1)` overflow for
            # even moderately large shapes (r = 200 already raises), while
            # the log-density stays in range for any shape.
            log_pdf = np.zeros((m, len(samples)))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_t = np.log(np.where(samples > 0.0, samples, 1.0))
                for j in range(m):
                    r = int(shapes[j])
                    lam = rates[j]
                    log_pdf[j] = (
                        r * np.log(lam) + (r - 1) * log_t
                        - lam * samples - _log_factorial(r - 1)
                    )
                    if r > 1:
                        # Density is exactly 0 at t = 0 for r > 1.
                        log_pdf[j] = np.where(samples > 0.0, log_pdf[j], -np.inf)
            log_mix = np.log(np.where(weights > 0.0, weights, 1e-300))[:, None] \
                + log_pdf
            # log-sum-exp over branches.
            shift = np.max(log_mix, axis=0)
            shift = np.where(np.isfinite(shift), shift, 0.0)
            exp_sum = np.exp(log_mix - shift).sum(axis=0)
            exp_sum = np.where(exp_sum > 1e-300, exp_sum, 1e-300)
            log_total = shift + np.log(exp_sum)
            posteriors = np.exp(log_mix - log_total)
            ll = float(log_total.sum())

            # M step.
            weights = posteriors.sum(axis=1) / len(samples)
            for j in range(m):
                num = shapes[j] * posteriors[j].sum()
                denom = (posteriors[j] * samples).sum()
                if denom > 0:
                    rates[j] = num / denom

            if verbose:
                print(f"EM iter {it:>3}: log-lik = {ll:.4f}, "
                      f"weights = {weights.round(3)}, "
                      f"rates = {rates.round(3)}")
            if it > 0 and abs(ll - prev_ll) < tol:
                break
            prev_ll = ll
        return cls.hyper_erlang(shapes.tolist(), rates.tolist(),
                                weights.tolist())

    # ------------------------------------------------------------------
    # Conversion to a reaction network (Briat-Khammash 2018)
    # ------------------------------------------------------------------

    def to_reaction_network(
        self,
        species_prefix: str = "D",
        trigger_rate: float = 1e6,
    ) -> ReactionNetwork:
        """Construct an irreducible unimolecular reaction network whose
        time to fully absorb a unit input is PH-distributed.

        Following Briat and Khammash (2018, Proposition 9), this builds
        the minimal network with ``d`` phase species, a trigger input
        choosing phase ``i`` with probability ``alpha_i``, intra-phase
        transitions at rates ``H_ij`` for ``i != j``, and completion
        reactions at the absorption rates ``h_i``. The trigger and
        completion are exposed as reactions to/from auxiliary species
        ``"input"`` and ``"output"`` so the network can be composed with
        other networks.

        Parameters
        ----------
        species_prefix : str
            Prefix for the ``d`` phase-species names.
        trigger_rate : float
            Speed ``c`` of the trigger reactions ``input -> D_i``, whose
            rates are ``c * alpha_i``. The total exit rate from ``input``
            is then ``c`` (since ``alpha`` sums to at most 1), so a
            molecule waits ``Exp(c)`` before entering the phase process
            while still selecting phase ``i`` with probability
            ``alpha_i``. The construction is exact only in the limit
            ``c -> infinity``; the default is large enough that the
            spurious holding time is negligible against any practical
            phase timescale. With ``c = 1`` the absorption time would be
            ``Exp(1) + PH`` rather than ``PH``.

        Notes
        -----
        Because the trigger is only *approximately* instantaneous, prefer
        seeding the ``D_i`` directly from ``alpha`` when composing this
        network by hand -- the ``input`` species exists for
        composability, not for exactness.
        """
        if trigger_rate <= 0:
            raise NetworkError("trigger_rate must be positive.")
        d = self.d
        species = ["input", "output"] + [f"{species_prefix}{i+1}"
                                          for i in range(d)]
        net = ReactionNetwork(species=species)
        # Trigger reactions: input -> D_i at rate c * alpha_i, so that the
        # phase is chosen with probability alpha_i and the holding time in
        # `input` vanishes as c -> infinity.
        for i in range(d):
            if self.alpha[i] <= 0:
                continue
            net.add_mass_action(
                reactants={"input": 1},
                products={f"{species_prefix}{i+1}": 1},
                rate=float(trigger_rate * self.alpha[i]),
                name=f"trigger -> {species_prefix}{i+1}",
            )
        # Intra-phase transitions: D_i -> D_j at rate H_ij.
        for i in range(d):
            for j in range(d):
                if i == j:
                    continue
                rate = float(self.H[i, j])
                if rate <= 0:
                    continue
                net.add_mass_action(
                    reactants={f"{species_prefix}{i+1}": 1},
                    products={f"{species_prefix}{j+1}": 1},
                    rate=rate,
                    name=f"{species_prefix}{i+1} -> {species_prefix}{j+1}",
                )
        # Completion: D_i -> output at rate h_i.
        h = self.absorption_rates
        for i in range(d):
            if h[i] <= 0:
                continue
            net.add_mass_action(
                reactants={f"{species_prefix}{i+1}": 1},
                products={"output": 1},
                rate=float(h[i]),
                name=f"{species_prefix}{i+1} -> output",
            )
        return net


# ---------------------------------------------------------------------------
# Augment an existing network's PH-delayed reactions
# ---------------------------------------------------------------------------


def augment_with_phase_delays(
    network: ReactionNetwork,
    species_prefix: str = "D",
) -> ReactionNetwork:
    """Convert delayed reactions whose delay is a :class:`PhaseType` into
    an equivalent delay-free network with phase species.

    For each delayed reaction ``R`` with PH delay ``(H, alpha)``, ``d``
    new phase species ``D_{rxn_id}_1, ..., D_{rxn_id}_d`` are added. The
    original reaction is replaced by:

    1. ``d`` trigger reactions: the original reactant pattern fires at
       rate ``alpha_i * w_R(x)`` and produces one molecule of phase
       species ``D_i``, in addition to the immediate stoichiometric
       change ``R.stoich``.
    2. Intra-phase transitions ``D_i -> D_j`` at rate ``H_ij`` for each
       ``i != j`` with ``H_ij > 0``.
    3. Completion reactions ``D_i -> products`` at rate ``h_i`` applying
       ``R.delayed_stoich`` to the deferred state change.

    If the PH delay is defective (``alpha.sum() < 1``) a fourth kind of
    reaction is emitted: a zero-delay trigger with propensity
    ``(1 - alpha.sum()) * w_R(x)`` applying ``R.stoich + R.delayed_stoich``
    at once. This carries the atom of the delay distribution at 0, and
    keeps the total firing rate of the original reaction equal to
    ``w_R(x)``.

    Reactions without a delay are copied verbatim. The new network has
    ``num_species + sum_R d_R`` species. Returned networks are exactly
    equivalent in distribution to the original delayed network (Briat
    and Khammash 2018, Theorem 11).
    """
    if not network.has_delays:
        return network

    new_species = list(network.species)
    # Map each delayed reaction index to its list of phase-species names.
    phase_species_map: dict[int, list[str]] = {}
    for r, rxn in enumerate(network.reactions):
        if not rxn.is_delayed:
            continue
        if not isinstance(rxn.delay, PhaseType):
            raise TypeError(
                f"Reaction '{rxn.name}' delay must be a PhaseType for "
                "augment_with_phase_delays."
            )
        d = rxn.delay.d
        names = [f"{species_prefix}_{r}_{k+1}" for k in range(d)]
        phase_species_map[r] = names
        new_species.extend(names)

    new_net = ReactionNetwork(species=new_species)
    d_total = new_net.num_species
    d_orig = network.num_species

    def _embed_stoich(s):
        """Embed an original-network stoichiometry vector into the new network."""
        out = np.zeros(d_total, dtype=np.int64)
        out[:d_orig] = np.asarray(s, dtype=np.int64)
        return out

    for r, rxn in enumerate(network.reactions):
        if not rxn.is_delayed:
            # Copy the reaction with stoich padded to the new species count.
            new_stoich = _embed_stoich(rxn.stoich)
            new_net.add_reaction(
                stoich=new_stoich,
                propensity=rxn.propensity,
                name=rxn.name,
                separable_factors=None,  # separability broken by padding
                time_varying=rxn.time_varying,
            )
            continue

        ph: PhaseType = rxn.delay
        phase_names = phase_species_map[r]
        d_ph = ph.d
        # Indices of the phase species in the new network.
        phase_idx = [new_net.species_idx(n) for n in phase_names]

        # 1. Trigger reactions.
        for i in range(d_ph):
            a_i = float(ph.alpha[i])
            if a_i <= 0:
                continue
            # Stoichiometric change: original immediate change + create one D_i.
            stoich_trig = _embed_stoich(rxn.stoich)
            stoich_trig[phase_idx[i]] += 1
            # Propensity multiplied by alpha_i.
            base = rxn.propensity
            if rxn.time_varying:
                def trig_prop(x, t, _base=base, _ai=a_i):
                    return _ai * _base(x, t)
            else:
                def trig_prop(x, _base=base, _ai=a_i):
                    return _ai * _base(x)
            new_net.add_reaction(
                stoich=stoich_trig,
                propensity=trig_prop,
                name=f"{rxn.name}: trigger -> {phase_names[i]}",
                time_varying=rxn.time_varying,
            )

        # 1b. Defect: with probability 1 - alpha.sum() the PH delay is
        # zero, so the immediate and deferred stoichiometries both apply
        # at firing time and no phase molecule is created. Omitting this
        # would make the total trigger propensity alpha.sum() * w_R
        # rather than w_R, losing the defect mass entirely.
        defect = float(ph.defect)
        if defect > 1e-12:
            stoich_zero = _embed_stoich(
                np.asarray(rxn.stoich) + np.asarray(rxn.delayed_stoich)
            )
            base = rxn.propensity
            if rxn.time_varying:
                def defect_prop(x, t, _base=base, _p=defect):
                    return _p * _base(x, t)
            else:
                def defect_prop(x, _base=base, _p=defect):
                    return _p * _base(x)
            new_net.add_reaction(
                stoich=stoich_zero,
                propensity=defect_prop,
                name=f"{rxn.name}: trigger (zero delay)",
                time_varying=rxn.time_varying,
            )

        # 2. Intra-phase transitions D_i -> D_j at rate H_ij.
        for i in range(d_ph):
            for j in range(d_ph):
                if i == j:
                    continue
                rate = float(ph.H[i, j])
                if rate <= 0:
                    continue
                stoich = np.zeros(d_total, dtype=np.int64)
                stoich[phase_idx[i]] -= 1
                stoich[phase_idx[j]] += 1
                # Mass-action propensity = rate * x[D_i].
                def phase_trans(x, _idx=phase_idx[i], _rate=rate):
                    return _rate * float(x[_idx])
                new_net.add_reaction(
                    stoich=stoich,
                    propensity=phase_trans,
                    name=f"{phase_names[i]} -> {phase_names[j]}",
                )

        # 3. Completion: D_i -> products at rate h_i, applying delayed_stoich.
        h = ph.absorption_rates
        for i in range(d_ph):
            hi = float(h[i])
            if hi <= 0:
                continue
            stoich = _embed_stoich(rxn.delayed_stoich)
            stoich[phase_idx[i]] -= 1
            def complete_prop(x, _idx=phase_idx[i], _rate=hi):
                return _rate * float(x[_idx])
            new_net.add_reaction(
                stoich=stoich,
                propensity=complete_prop,
                name=f"{rxn.name}: {phase_names[i]} -> products",
            )
    return new_net


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------


def _factorial(n: int) -> float:
    from math import factorial
    return float(factorial(int(n)))


def _log_factorial(n: int) -> float:
    """``log(n!)``, computed without forming ``n!`` (which overflows)."""
    from math import lgamma
    return float(lgamma(int(n) + 1))
