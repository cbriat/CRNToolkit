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
        Required when ``delay`` is set. For consuming delays the natural
        choice is ``+products``; for non-consuming delays it is the full
        ``products - reactants``-style net change.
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
        self.stoich = np.asarray(self.stoich, dtype=np.int64)
        if self.stoich.ndim != 1:
            raise ValueError("Stoichiometry must be a 1-D vector.")
        if self.reactants is not None:
            self.reactants = np.asarray(self.reactants, dtype=np.int64)
        if self.products is not None:
            self.products = np.asarray(self.products, dtype=np.int64)
        if self.delay is not None:
            if self.delayed_stoich is None:
                raise ValueError(
                    f"Reaction '{self.name}' has a delay but no "
                    "delayed_stoich was provided."
                )
            self.delayed_stoich = np.asarray(self.delayed_stoich,
                                             dtype=np.int64)
            if self.delayed_stoich.shape != self.stoich.shape:
                raise ValueError(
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
        if not self.species:
            raise ValueError("At least one species is required.")
        self._species_index = {name: i for i, name in enumerate(self.species)}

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
            raise ValueError("add_delayed_reaction requires a delay.")
        if kind not in ("consuming", "non_consuming"):
            raise ValueError(
                f"Unknown delay kind '{kind}'. Use 'consuming' or "
                "'non_consuming'."
            )
        reactants = reactants or {}
        products = products or {}

        d = self.num_species
        nu_in = np.zeros(d, dtype=np.int64)
        nu_out = np.zeros(d, dtype=np.int64)
        for sp, count in reactants.items():
            nu_in[self.species_idx(sp)] = count
        for sp, count in products.items():
            nu_out[self.species_idx(sp)] = count

        if kind == "consuming":
            immediate = -nu_in
            deferred = nu_out
            delay_consuming = True
        else:
            immediate = np.zeros(d, dtype=np.int64)
            deferred = nu_out
            delay_consuming = False

        # Build the propensity.
        if callable(rate):
            propensity = rate
        else:
            # Mass-action propensity from reactants.
            def propensity(x, _nu=nu_in, _rate=float(rate)):
                out = _rate
                for k in range(d):
                    nu_k = int(_nu[k])
                    if nu_k:
                        out *= _falling_factorial(int(x[k]), nu_k)
                return out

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
            Mass-action rate constant.
        name : str
            Optional name for the reaction.
        """
        reactants = reactants or {}
        products = products or {}

        d = self.num_species
        nu_in = np.zeros(d, dtype=np.int64)
        nu_out = np.zeros(d, dtype=np.int64)
        for sp, count in reactants.items():
            nu_in[self.species_idx(sp)] = count
        for sp, count in products.items():
            nu_out[self.species_idx(sp)] = count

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
                        lambda x, nu=nu_k, r=rate: r * _falling_factorial(x, nu)
                    )
                    rate_placed = True
                else:
                    factors.append(
                        lambda x, nu=nu_k: _falling_factorial(x, nu)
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

        order = int(nu_in.sum())
        kind = {0: "source", 1: "unimolecular", 2: "bimolecular"}.get(
            order, "higher_order")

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
                v[self.species_idx(sp)] = val
            return v
        v = np.asarray(stoich, dtype=np.int64)
        if v.shape != (self.num_species,):
            raise ValueError(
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


def _falling_factorial(x: int, nu: int) -> float:
    """Compute x * (x-1) * ... * (x - nu + 1) / nu! .

    This is the binomial coefficient C(x, nu) for nu reacting molecules of
    one species (standard mass-action combinatorial factor).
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
