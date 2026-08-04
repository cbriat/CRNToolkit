"""
Reaction network specification.

A reaction network is a collection of species and reactions, where each
reaction has a stoichiometric vector (state change on firing) and a
propensity function (rate at which it fires as a function of the state).

References
----------
Munsky & Khammash, J. Chem. Phys. 124, 044104 (2006).
Gillespie, J. Phys. Chem. 81, 2340 (1977).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from .exceptions import NetworkError


PropensityFn = Callable[[np.ndarray], float]
TimeVaryingPropensityFn = Callable[[np.ndarray, float], float]
SeparablePropensity = Sequence[Callable[[int], float]]


@dataclass
class Reaction:
    """A single reaction in the network.

    Parameters
    ----------
    stoich : np.ndarray
        Instantaneous stoichiometric change vector at firing time. For
        non-delayed reactions this is ``products - reactants``. For
        delayed reactions in consuming mode this is ``-reactants`` (the
        products are deferred to ``delayed_stoich``); for non-consuming
        delays this is the zero vector.
    propensity : callable
        Propensity function. Takes a length-d state vector and returns a
        non-negative rate. If ``time_varying`` is True, the signature is
        instead ``(x, t) -> float`` with ``t`` the simulation time.
    name : str, optional
        Human-readable name (for printing only).
    separable_factors : list of callables, optional
        If the propensity is rank-one separable as
        ``w(x) = prod_k w_k(x_k)``, each ``w_k`` may be supplied here.
        Required for the tensor-structured operator construction
        (Kazeev et al. 2014). Mass-action reactions built via
        ``ReactionNetwork.add_mass_action`` populate this automatically.
    time_varying : bool, optional
        If True the ``propensity`` callable takes ``(x, t)`` and the
        reaction is treated as a non-homogeneous Poisson process by the
        SSA solvers (Anderson 2007 modified next reaction method).
    delay : object, optional
        Delay distribution between firing and effect. May be a
        ``PhaseType`` object, a callable returning a non-negative scalar
        when called with a NumPy ``Generator``, or a float (constant
        delay). When present, the SSA solvers handle the reaction via the
        delay-SSA of Bratsun et al. (2005) and Cai (2007).
    delayed_stoich : np.ndarray, optional
        Stoichiometric change at delay completion (the deferred effect).
        Required when ``delay`` is set. In both the consuming and the
        non-consuming variant this is ``+products``: the consuming
        variant already removed the reactants at firing time (via
        ``stoich = -reactants``) and the non-consuming variant never
        removes them at all, so in neither case does the deferred change
        carry a reactant term. This follows Cai (2007).
    delay_consuming : bool, optional
        If True (default), reactants are consumed at firing and products
        appear at completion. If False, the reaction leaves the state
        unchanged at firing and the products appear at completion (this
        is the non-consuming variant in Cai 2007).
    """

    stoich: np.ndarray
    propensity: Callable[..., float]
    name: str = ""
    separable_factors: SeparablePropensity | None = None
    time_varying: bool = False
    delay: Any = None
    delayed_stoich: np.ndarray | None = None
    delay_consuming: bool = True
    reactants: np.ndarray | None = None
    products: np.ndarray | None = None
    rate_constant: float | None = None
    kind: str = "custom"

    def __post_init__(self) -> None:
        # Always copy: np.asarray on an array that is already int64 returns
        # the caller's object, which would leave a live handle into the
        # reaction (mutating the caller's array would mutate the network).
        self.stoich = np.array(self.stoich, dtype=np.int64, copy=True)
        if self.stoich.ndim != 1:
            raise NetworkError("Stoichiometry must be a 1-D vector.")
        if self.reactants is not None:
            self.reactants = np.array(self.reactants, dtype=np.int64,
                                      copy=True)
        if self.products is not None:
            self.products = np.array(self.products, dtype=np.int64,
                                     copy=True)
        if self.delay is not None:
            if self.delayed_stoich is None:
                raise NetworkError(
                    f"Reaction '{self.name}' has a delay but no "
                    "delayed_stoich was provided."
                )
            self.delayed_stoich = np.array(self.delayed_stoich,
                                           dtype=np.int64, copy=True)
            if self.delayed_stoich.shape != self.stoich.shape:
                raise NetworkError(
                    "delayed_stoich must have the same shape as stoich."
                )

    @property
    def order(self) -> int:
        """Reaction order (total number of reactant molecules), or -1 if
        the reactant pattern is unknown (custom propensity)."""
        if self.reactants is None:
            return -1
        return int(self.reactants.sum())

    @property
    def is_delayed(self) -> bool:
        return self.delay is not None

    def evaluate(self, x: np.ndarray, t: float = 0.0) -> float:
        """Evaluate the propensity at state ``x`` and time ``t``."""
        if self.time_varying:
            return float(self.propensity(x, t))
        return float(self.propensity(x))


@dataclass
class ReactionNetwork:
    """A chemical reaction network.

    Parameters
    ----------
    species : list of str
        Names of the d species. Their order fixes the indexing of state
        vectors.
    reactions : list of Reaction, optional
        Reactions to include from the start. Reactions may also be added
        later with ``add_reaction`` or ``add_mass_action``.

    Examples
    --------
    >>> net = ReactionNetwork(species=['M', 'P'])
    >>> net.add_mass_action(reactants={}, products={'M': 1}, rate=50.0)
    >>> net.add_mass_action(reactants={'M': 1}, products={}, rate=0.5)
    >>> net.add_mass_action(reactants={'M': 1}, products={'M': 1, 'P': 1},
    ...                     rate=4.0)
    >>> net.add_mass_action(reactants={'P': 1}, products={}, rate=0.2)
    >>> net.num_species, net.num_reactions
    (2, 4)
    """

    species: list[str]
    reactions: list[Reaction] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.species, (str, bytes)):
            # A bare string would silently be iterated character by
            # character, giving one species per letter.
            raise TypeError(
                "species must be a sequence of names, not a string. "
                f"Did you mean {list(self.species)!r}?")
        try:
            names = list(self.species)
        except TypeError:
            raise TypeError(
                "species must be a sequence of species-name strings.")
        if not names:
            raise NetworkError("At least one species is required.")
        bad = [n for n in names if not isinstance(n, str)]
        if bad:
            raise TypeError(
                f"Species names must be strings; got {bad!r}.")
        seen: set[str] = set()
        dups = []
        for n in names:
            if n in seen and n not in dups:
                dups.append(n)
            seen.add(n)
        if dups:
            # A duplicate collapses _species_index onto the last
            # occurrence, silently mis-indexing every state vector.
            raise NetworkError(
                f"Duplicate species names: {dups!r}. Species names must "
                "be unique; they index the state vector.")
        self.species = names
        self._species_index = {name: i for i, name in enumerate(names)}

    @property
    def num_species(self) -> int:
        return len(self.species)

    @property
    def num_reactions(self) -> int:
        return len(self.reactions)

    @property
    def stoichiometry_matrix(self) -> np.ndarray:
        """Return the (num_species x num_reactions) stoichiometry matrix."""
        if not self.reactions:
            return np.zeros((self.num_species, 0), dtype=np.int64)
        return np.stack([r.stoich for r in self.reactions], axis=1)

    @property
    def reactant_matrix(self) -> np.ndarray:
        """The (num_species x num_reactions) reactant-count matrix (nu^-).

        Column k holds the consumed molecule counts of reaction k. Custom
        reactions without a recorded reactant pattern contribute a zero
        column; use with care for networks mixing mass-action and custom
        propensities.
        """
        d, R = self.num_species, self.num_reactions
        out = np.zeros((d, R), dtype=np.int64)
        for k, r in enumerate(self.reactions):
            if r.reactants is not None:
                out[:, k] = r.reactants
        return out

    @property
    def product_matrix(self) -> np.ndarray:
        """The (num_species x num_reactions) product-count matrix (nu^+)."""
        d, R = self.num_species, self.num_reactions
        out = np.zeros((d, R), dtype=np.int64)
        for k, r in enumerate(self.reactions):
            if r.products is not None:
                out[:, k] = r.products
        return out

    @property
    def is_mass_action(self) -> bool:
        """True if every reaction records a reactant/product pattern."""
        return all(r.reactants is not None for r in self.reactions)

    @property
    def max_order(self) -> int:
        """Highest reaction order present (0=source, 1=uni, 2=bi, ...)."""
        orders = [r.order for r in self.reactions if r.order >= 0]
        return max(orders) if orders else -1

    @property
    def is_time_varying(self) -> bool:
        """True if any reaction has a time-varying propensity."""
        return any(r.time_varying for r in self.reactions)

    @property
    def has_delays(self) -> bool:
        """True if any reaction has a delay."""
        return any(r.is_delayed for r in self.reactions)

    @property
    def delayed_reaction_indices(self) -> list[int]:
        """Indices of reactions that carry a delay."""
        return [i for i, r in enumerate(self.reactions) if r.is_delayed]

    def species_idx(self, name: str) -> int:
        # ``species`` is a plain list, so a caller may have appended to it
        # after construction. Rebuild (and re-validate) the index whenever
        # it no longer matches, rather than raising a confusing KeyError
        # for a species that is visibly present.
        if len(self._species_index) != len(self.species) or any(
                self._species_index.get(nm) != i
                for i, nm in enumerate(self.species)):
            self.__post_init__()
        if name not in self._species_index:
            raise KeyError(f"Unknown species '{name}'.")
        return self._species_index[name]

    def add_reaction(
        self,
        stoich,
        propensity: Callable[..., float],
        name: str = "",
        separable_factors: SeparablePropensity | None = None,
        time_varying: bool = False,
        delay: Any = None,
        delayed_stoich=None,
        delay_consuming: bool = True,
        reactants=None,
        products=None,
        rate_constant: float | None = None,
        kind: str = "custom",
    ) -> Reaction:
        """Add an arbitrary reaction with a custom propensity callable.

        ``stoich`` may be a dict ``{species_name: change}`` or a length-d
        array.

        When ``time_varying=True`` the ``propensity`` callable must accept
        ``(x, t)``. When ``delay`` is provided the reaction becomes a
        delayed reaction; the immediate effect at firing time is given by
        ``stoich`` and the deferred effect at delay completion by
        ``delayed_stoich``.

        The optional ``reactants`` and ``products`` (dicts or length-d
        arrays) record the consumed and produced molecule counts. They are
        populated automatically by ``add_mass_action`` and are used by the
        analysis tools (irreducibility, Foster-Lyapunov, RLF). ``kind`` is
        one of ``"source"``, ``"unimolecular"``, ``"bimolecular"``,
        ``"higher_order"``, or ``"custom"``.
        """
        stoich_vec = self._coerce_stoich(stoich)
        delayed_vec = (self._coerce_stoich(delayed_stoich)
                       if delayed_stoich is not None else None)
        reactants_vec = (self._coerce_stoich(reactants)
                         if reactants is not None else None)
        products_vec = (self._coerce_stoich(products)
                        if products is not None else None)
        rxn = Reaction(
            stoich=stoich_vec,
            propensity=propensity,
            name=name,
            separable_factors=separable_factors,
            time_varying=time_varying,
            delay=delay,
            delayed_stoich=delayed_vec,
            delay_consuming=delay_consuming,
            reactants=reactants_vec,
            products=products_vec,
            rate_constant=rate_constant,
            kind=kind,
        )
        self.reactions.append(rxn)
        return rxn

    def add_time_varying_reaction(
        self,
        stoich,
        propensity: TimeVaryingPropensityFn,
        name: str = "",
    ) -> Reaction:
        """Add a reaction whose propensity depends on simulation time.

        ``propensity`` must be a callable ``(x, t) -> float`` returning a
        non-negative rate. The reaction is treated as a non-homogeneous
        Poisson process by the SSA solvers via the modified next-reaction
        method of Anderson (2007).
        """
        return self.add_reaction(
            stoich=stoich, propensity=propensity, name=name,
            time_varying=True,
        )

    def add_delayed_reaction(
        self,
        reactants: dict | None = None,
        products: dict | None = None,
        rate: float | Callable[..., float] = 1.0,
        delay: Any = None,
        kind: str = "consuming",
        name: str = "",
        time_varying: bool = False,
    ) -> Reaction:
        """Add a delayed mass-action-like reaction.

        Parameters
        ----------
        reactants, products : dict
            ``{species_name: count}``. Used to derive both the propensity
            (if ``rate`` is a number, mass-action propensity is built from
            ``reactants``) and the immediate / deferred stoichiometries.
        rate : float or callable
            If a float, used as the mass-action rate constant. If a
            callable, used directly as the propensity (must accept ``x``
            or ``(x, t)`` if ``time_varying=True``).
        delay : PhaseType, callable, or float
            The delay distribution. A scalar gives a deterministic delay.
            A callable is invoked as ``delay(rng)`` to draw a sample. A
            PhaseType instance is sampled via its ``sample`` method.
        kind : {'consuming', 'non_consuming'}
            'consuming' (the default): reactants are removed at firing
            and products appear at completion. 'non_consuming': the state
            is unchanged at firing and the products appear at completion.
        name : str
            Optional reaction label.
        time_varying : bool
            If True, ``rate`` must be a callable taking ``(x, t)``.

        Returns
        -------
        Reaction
            The added reaction with ``is_delayed`` True.
        """
        if delay is None:
            raise NetworkError("add_delayed_reaction requires a delay.")
        if kind not in ("consuming", "non_consuming"):
            raise NetworkError(
                f"Unknown delay kind '{kind}'. Use 'consuming' or "
                "'non_consuming'."
            )
        if not callable(delay) and not hasattr(delay, "sample"):
            try:
                delay_val = float(delay)
            except (TypeError, ValueError):
                delay_val = None
            if delay_val is not None and delay_val < 0:
                raise NetworkError(
                    f"Delay must be non-negative, got {delay_val}.")
        reactants = reactants or {}
        products = products or {}

        d = self.num_species
        nu_in = _stoich_counts(self, reactants, "reactant")
        nu_out = _stoich_counts(self, products, "product")

        if kind == "consuming":
            immediate = -nu_in
            deferred = nu_out
            delay_consuming = True
        else:
            immediate = np.zeros(d, dtype=np.int64)
            deferred = nu_out
            delay_consuming = False

        # Build the propensity. A numeric rate makes this a genuine
        # mass-action reaction, so the reactant/product pattern, the rate
        # constant and the order-derived kind are all recorded below --
        # without them every structural tool keyed on ``reactant_matrix``
        # (ergodicity, RLF, deficiency) would see a zero reactant column.
        if callable(rate):
            propensity = rate
            ma_reactants = None
            ma_products = None
            rate_constant = None
            rxn_kind = "custom"
        else:
            rate = float(rate)
            if not np.isfinite(rate) or rate < 0:
                raise NetworkError(
                    f"Mass-action rate must be finite and non-negative, "
                    f"got {rate}.")

            # Mass-action propensity from reactants.
            def propensity(x, _nu=nu_in, _rate=rate):
                out = _rate
                for k in range(d):
                    nu_k = int(_nu[k])
                    if nu_k:
                        out *= _binomial(int(x[k]), nu_k)
                return out

            ma_reactants = nu_in
            ma_products = nu_out
            rate_constant = rate
            rxn_kind = _order_kind(int(nu_in.sum()))

        if not name:
            base = _mass_action_label(reactants, products, self.species)
            name = f"{base} (delayed{', non-consuming' if not delay_consuming else ''})"

        return self.add_reaction(
            stoich=immediate,
            propensity=propensity,
            name=name,
            time_varying=time_varying,
            delay=delay,
            delayed_stoich=deferred,
            delay_consuming=delay_consuming,
            reactants=ma_reactants,
            products=ma_products,
            rate_constant=rate_constant,
            kind=rxn_kind,
        )

    def add_mass_action(
        self,
        reactants: dict | None = None,
        products: dict | None = None,
        rate: float = 1.0,
        name: str = "",
    ) -> Reaction:
        """Add a mass-action reaction.

        The propensity is
            w(x) = rate * prod_i  x_i (x_i - 1) ... (x_i - nu_i + 1) / nu_i!
        where ``nu_i`` is the number of molecules of species i consumed by
        the reaction (from ``reactants``).

        Parameters
        ----------
        reactants : dict
            ``{species_name: stoichiometric_coefficient}``.
        products : dict
            ``{species_name: stoichiometric_coefficient}``.
        rate : float
            Mass-action rate constant. Must be finite and non-negative.
        name : str
            Optional name for the reaction.

        Raises
        ------
        ValueError
            If ``rate`` is negative or non-finite, or if any
            stoichiometric coefficient is negative or non-integer.
        """
        reactants = reactants or {}
        products = products or {}

        rate = float(rate)
        if not np.isfinite(rate) or rate < 0:
            raise NetworkError(
                f"Mass-action rate must be finite and non-negative, got "
                f"{rate}. (A negative rate gives a negative propensity, "
                "which is not a valid CME generator.)")

        d = self.num_species
        nu_in = _stoich_counts(self, reactants, "reactant")
        nu_out = _stoich_counts(self, products, "product")

        stoich = nu_out - nu_in

        # Build separable factor functions w_k(x_k).
        # For species k not consumed: w_k(x_k) = 1 (constant), except one
        # factor absorbs the global rate constant.
        factors: list[Callable[[int], float]] = []
        rate_placed = False
        for k in range(d):
            nu_k = int(nu_in[k])
            if nu_k == 0:
                if not rate_placed:
                    factors.append(lambda x, r=rate: r)
                    rate_placed = True
                else:
                    factors.append(lambda x: 1.0)
            else:
                if not rate_placed:
                    factors.append(
                        lambda x, nu=nu_k, r=rate: r * _binomial(x, nu)
                    )
                    rate_placed = True
                else:
                    factors.append(
                        lambda x, nu=nu_k: _binomial(x, nu)
                    )

        # If no species consumed, the rate constant still needs to be placed.
        if not rate_placed:
            factors[0] = lambda x, r=rate: r

        def propensity(x: np.ndarray, _factors=factors) -> float:
            out = 1.0
            for k, f in enumerate(_factors):
                out *= f(int(x[k]))
            return out

        if not name:
            name = _mass_action_label(reactants, products, self.species)

        kind = _order_kind(int(nu_in.sum()))

        return self.add_reaction(
            stoich=stoich,
            propensity=propensity,
            name=name,
            separable_factors=factors,
            reactants=nu_in,
            products=nu_out,
            rate_constant=float(rate),
            kind=kind,
        )

    def _coerce_stoich(self, stoich) -> np.ndarray:
        if isinstance(stoich, dict):
            v = np.zeros(self.num_species, dtype=np.int64)
            for sp, val in stoich.items():
                v[self.species_idx(sp)] = _as_int(
                    val, f"Stoichiometric coefficient for species '{sp}'")
            return v
        raw = np.asarray(stoich)
        if raw.dtype.kind == "f":
            # Casting straight to int64 truncates: a coefficient of 0.5
            # would silently become a reaction that changes nothing.
            if not np.all(np.isfinite(raw)):
                raise NetworkError(
                    "Stoichiometry vector contains non-finite entries.")
            if not np.allclose(raw, np.round(raw)):
                bad = raw[~np.isclose(raw, np.round(raw))]
                raise NetworkError(
                    f"Non-integer stoichiometry {bad.tolist()}; the CME "
                    "requires integer stoichiometric coefficients.")
            raw = np.round(raw)
        elif raw.dtype.kind not in "iub":
            raise TypeError(
                f"Stoichiometry must be numeric, got dtype {raw.dtype}.")
        v = raw.astype(np.int64)
        if v.shape != (self.num_species,):
            raise NetworkError(
                f"Stoichiometry vector has shape {v.shape}, expected "
                f"({self.num_species},)."
            )
        return v

    def propensities(self, x: np.ndarray, t: float = 0.0) -> np.ndarray:
        """Vector of propensities at state ``x`` and (optional) time ``t``.

        Time-invariant reactions ignore ``t``; time-varying ones evaluate
        their propensity at ``t``.
        """
        out = np.empty(self.num_reactions)
        for i, r in enumerate(self.reactions):
            out[i] = r.evaluate(x, t)
        return out

    def __repr__(self) -> str:
        lines = [f"ReactionNetwork(species={self.species})"]
        for i, r in enumerate(self.reactions):
            lines.append(f"  R{i + 1}: {r.name or 'reaction'}  stoich={r.stoich.tolist()}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers


def _order_kind(order: int) -> str:
    """Classify a reaction by its total order."""
    return {0: "source", 1: "unimolecular", 2: "bimolecular"}.get(
        order, "higher_order")


def _stoich_counts(net, counts: dict, side: str) -> np.ndarray:
    """Turn a ``{species: coefficient}`` dict into a nu vector.

    Coefficients must be non-negative integers: these are molecule
    counts consumed (or produced), so a negative or fractional value is
    always a mistake and would otherwise be absorbed silently.
    """
    v = np.zeros(net.num_species, dtype=np.int64)
    for sp, count in counts.items():
        n = _as_int(count, f"{side.capitalize()} coefficient for '{sp}'")
        if n < 0:
            raise NetworkError(
                f"{side.capitalize()} coefficient for '{sp}' must be "
                f"non-negative, got {count!r}.")
        v[net.species_idx(sp)] = n
    return v


def _as_int(val, what: str) -> int:
    """Coerce ``val`` to a Python int, rejecting non-integer values."""
    v = float(val)
    if not np.isfinite(v):
        raise NetworkError(f"{what} must be finite, got {val!r}.")
    if not np.isclose(v, round(v)):
        raise NetworkError(
            f"{what} must be an integer, got {val!r}.")
    return int(round(v))


def _binomial(x: int, nu: int) -> float:
    """Compute the binomial coefficient C(x, nu).

    That is ``x * (x-1) * ... * (x - nu + 1) / nu!``, the number of
    distinct ways to choose the ``nu`` reacting molecules of one species
    out of the ``x`` present. This is the standard stochastic
    mass-action combinatorial factor (Gillespie 1977); note it is *not*
    the plain falling factorial -- it is divided by ``nu!``.
    """
    if x < nu:
        return 0.0
    out = 1.0
    for k in range(nu):
        out *= (x - k) / (k + 1)
    return out


def _mass_action_label(reactants: dict, products: dict, species: list[str]) -> str:
    def side(d: dict) -> str:
        if not d:
            return "0"
        parts = []
        for sp in species:
            if sp in d and d[sp] != 0:
                coef = d[sp]
                parts.append(f"{coef}{sp}" if coef != 1 else sp)
        return " + ".join(parts) if parts else "0"

    return f"{side(reactants)} -> {side(products)}"
