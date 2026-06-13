"""
SBML import and export for ``cme_toolkit`` networks.

Reads and writes Systems Biology Markup Language (SBML) Level 3 models
via the reference ``libsbml`` library. Each ``ReactionNetwork`` species
maps to an SBML ``<species>`` (in *amount* mode, which is the right
choice for stochastic CME models) and each ``Reaction`` to an SBML
``<reaction>`` with an explicit kinetic law.

What's supported
================
* **Mass-action kinetics**: detected automatically when the kinetic law
  matches ``c * prod_i X_i^{nu_i}`` for a numeric constant ``c`` and
  non-negative integer exponents. Networks built with
  :meth:`ReactionNetwork.add_mass_action` round-trip exactly (every
  reaction keeps its ``reactants``, ``products``, ``rate_constant``,
  and ``kind`` fields).
* **Arbitrary rate expressions**: kinetic laws that are not mass-action
  are imported as custom propensities -- the SymPy expression is
  lambdified into a NumPy-callable function of the state vector. The
  resulting ``Reaction`` has ``kind="custom"``, no recorded reactant
  pattern (the analysis tools that need ``reactants``/``products`` will
  refuse to run on it, by design), and the original MathML round-trips
  on export.
* **Multiple compartments**: their volumes are read; for the CME we
  assume well-mixed unit volume and emit a warning if any compartment
  has size != 1. The compartment id is preserved on round-trip.
* **Global SBML parameters**: substituted into kinetic laws on read,
  and emitted as a parameter table on write for each distinct
  mass-action rate.

Optional dependency
===================
This module needs ``libsbml`` (``pip install python-libsbml``). Import
is deferred so the rest of the package works without it; the
:class:`SBMLNotInstalled` exception is raised with a clear install
hint if the user calls into the SBML functions without the library.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np

from .network import ReactionNetwork

try:                       # libsbml is optional
    import libsbml as _libsbml
    _HAVE_LIBSBML = True
except Exception:           # pragma: no cover - exercised without libsbml
    _libsbml = None
    _HAVE_LIBSBML = False

try:
    import sympy as _sp
    _HAVE_SYMPY = True
except Exception:           # pragma: no cover - sympy is already a hard dep
    _sp = None
    _HAVE_SYMPY = False


__all__ = ["SBMLNotInstalled", "read_sbml", "write_sbml",
           "to_sbml_string", "from_sbml_string"]


class SBMLNotInstalled(ImportError):
    """Raised when SBML I/O is requested but ``libsbml`` is not installed."""


def _require_libsbml():
    if not _HAVE_LIBSBML:
        raise SBMLNotInstalled(
            "SBML I/O requires the `libsbml` package. Install with:\n"
            "    pip install python-libsbml\n"
            "or use the `[sbml]` extra:\n"
            "    pip install cme_toolkit[sbml]")


# ===========================================================================
# Reading
# ===========================================================================


def read_sbml(path: str) -> ReactionNetwork:
    """Read an SBML file and return a :class:`ReactionNetwork`.

    Parameters
    ----------
    path : str
        Path to an ``.xml`` / ``.sbml`` file.

    Returns
    -------
    ReactionNetwork

    Raises
    ------
    SBMLNotInstalled
        If ``libsbml`` is not available.
    ValueError
        If the SBML document is malformed or contains features that
        cannot be represented (e.g. assignment rules on species,
        events).

    Notes
    -----
    Mass-action reactions are detected and round-tripped exactly. Other
    rate expressions become custom propensities (``Reaction.kind ==
    "custom"``) that can be simulated but are opaque to the structural
    analysis tools.
    """
    _require_libsbml()
    reader = _libsbml.SBMLReader()
    doc = reader.readSBML(path)
    return _document_to_network(doc, source=path)


def from_sbml_string(sbml: str) -> ReactionNetwork:
    """Parse an SBML string and return a :class:`ReactionNetwork`."""
    _require_libsbml()
    reader = _libsbml.SBMLReader()
    doc = reader.readSBMLFromString(sbml)
    return _document_to_network(doc, source="<string>")


def _document_to_network(doc, source: str) -> ReactionNetwork:
    if doc.getNumErrors() > 0:
        fatal = []
        for k in range(doc.getNumErrors()):
            err = doc.getError(k)
            if err.getSeverity() >= _libsbml.LIBSBML_SEV_ERROR:
                fatal.append(err.getMessage())
        if fatal:
            joined = "\n  ".join(fatal)
            raise ValueError(
                f"SBML parse errors in {source}:\n  {joined}")
    model = doc.getModel()
    if model is None:
        raise ValueError(f"No <model> element found in {source}.")

    # ---- Compartments. CME assumes unit volume; warn otherwise. ---------
    compartments: dict[str, float] = {}
    for i in range(model.getNumCompartments()):
        c = model.getCompartment(i)
        size = c.getSize() if c.isSetSize() else 1.0
        compartments[c.getId()] = float(size)
        if not np.isclose(size, 1.0):
            warnings.warn(
                f"Compartment '{c.getId()}' has size={size}; the CME "
                "assumes unit volume. Rate constants will be used as "
                "written (no volume scaling applied).", stacklevel=3)

    # ---- Species. Build name list in document order. --------------------
    species_names: list[str] = []
    initial_amounts: dict[str, float] = {}
    species_compartment: dict[str, str] = {}
    species_has_substance_units: dict[str, bool] = {}
    species_boundary: dict[str, bool] = {}
    for i in range(model.getNumSpecies()):
        sp = model.getSpecies(i)
        sid = sp.getId()
        if sp.getBoundaryCondition():
            warnings.warn(
                f"Species '{sid}' has boundaryCondition=true; "
                "it will be treated as a constant external pool and "
                "removed from the dynamic state.", stacklevel=3)
            species_boundary[sid] = True
            # Record its value as a constant for substitution.
            if sp.isSetInitialAmount():
                initial_amounts[sid] = float(sp.getInitialAmount())
            elif sp.isSetInitialConcentration():
                comp = sp.getCompartment()
                vol = compartments.get(comp, 1.0)
                initial_amounts[sid] = float(sp.getInitialConcentration()) * vol
            else:
                initial_amounts[sid] = 0.0
            continue
        species_boundary[sid] = False
        species_names.append(sid)
        species_compartment[sid] = sp.getCompartment()
        has_subst = sp.getHasOnlySubstanceUnits()
        species_has_substance_units[sid] = has_subst
        if not has_subst:
            warnings.warn(
                f"Species '{sid}' has hasOnlySubstanceUnits=false; "
                "for stochastic CME models species should be in "
                "amount mode. Reading initial value as-is.",
                stacklevel=3)
        if sp.isSetInitialAmount():
            initial_amounts[sid] = float(sp.getInitialAmount())
        elif sp.isSetInitialConcentration():
            comp = sp.getCompartment()
            vol = compartments.get(comp, 1.0)
            initial_amounts[sid] = float(sp.getInitialConcentration()) * vol
        else:
            initial_amounts[sid] = 0.0

    if not species_names:
        raise ValueError(f"SBML model in {source} has no dynamic species.")

    # ---- Parameters. Global parameters substituted into kinetic laws. ---
    parameters: dict[str, float] = {}
    for i in range(model.getNumParameters()):
        par = model.getParameter(i)
        if par.isSetValue():
            parameters[par.getId()] = float(par.getValue())

    # ---- Detect unsupported features ------------------------------------
    if model.getNumRules() > 0:
        warnings.warn(
            f"SBML model contains {model.getNumRules()} rules "
            "(assignment/algebraic/rate); these are not interpreted "
            "by cme_toolkit.", stacklevel=3)
    if model.getNumEvents() > 0:
        warnings.warn(
            f"SBML model contains {model.getNumEvents()} events; "
            "these are not interpreted by cme_toolkit.", stacklevel=3)
    if model.getNumFunctionDefinitions() > 0:
        warnings.warn(
            "SBML model contains function definitions; these are not "
            "interpreted by cme_toolkit (they will be left symbolic).",
            stacklevel=3)

    # ---- Build the network ---------------------------------------------
    net = ReactionNetwork(species=species_names)
    # Attach SBML metadata as attributes (not core API; useful for
    # round-tripping unmodified).
    net._sbml_meta = {
        "level": doc.getLevel(),
        "version": doc.getVersion(),
        "model_id": model.getId() or None,
        "model_name": model.getName() or None,
        "compartments": dict(compartments),
        "species_compartment": dict(species_compartment),
        "species_has_substance_units": dict(species_has_substance_units),
        "initial_amounts": dict(initial_amounts),
        "boundary_species_amounts": {
            k: v for k, v in initial_amounts.items() if species_boundary.get(k)
        },
        "parameters": dict(parameters),
    }

    # Build symbolic substitutions: species symbols, parameter values, and
    # boundary species (treated as constants).
    species_syms = {nm: _sp.Symbol(nm, nonnegative=True) for nm in species_names}
    constant_subs: dict = dict(parameters)
    for sid, amt in initial_amounts.items():
        if species_boundary.get(sid):
            constant_subs[sid] = amt
    # Make 'time' a recognised symbol; CME is autonomous so we treat any
    # explicit time dependence by emitting a time_varying reaction.
    t_sym = _sp.Symbol("time", real=True)

    for k in range(model.getNumReactions()):
        rxn = model.getReaction(k)
        rid = rxn.getId() or f"reaction_{k}"

        # Reactants / products as integer stoichiometry vectors. We allow
        # non-integer stoichiometries by rounding only if they're very
        # close to integers; otherwise error out (CME requires integers).
        nu_in = np.zeros(len(species_names), dtype=np.int64)
        nu_out = np.zeros(len(species_names), dtype=np.int64)

        def _stoich_int(sref, where):
            v = sref.getStoichiometry()
            if not np.isfinite(v):
                raise ValueError(
                    f"Reaction '{rid}': non-finite stoichiometry on "
                    f"{where} species '{sref.getSpecies()}'.")
            rv = int(round(v))
            if abs(v - rv) > 1e-9:
                raise ValueError(
                    f"Reaction '{rid}': non-integer stoichiometry "
                    f"{v} on {where} species '{sref.getSpecies()}'. "
                    "CME requires integer stoichiometries.")
            return rv

        for j in range(rxn.getNumReactants()):
            sref = rxn.getReactant(j)
            sid = sref.getSpecies()
            if species_boundary.get(sid):
                continue   # boundary species: doesn't change in dynamics
            if sid not in species_syms:
                raise ValueError(
                    f"Reaction '{rid}' references unknown species "
                    f"'{sid}'.")
            nu_in[species_names.index(sid)] += _stoich_int(sref, "reactant")
        for j in range(rxn.getNumProducts()):
            sref = rxn.getProduct(j)
            sid = sref.getSpecies()
            if species_boundary.get(sid):
                continue
            if sid not in species_syms:
                raise ValueError(
                    f"Reaction '{rid}' references unknown species "
                    f"'{sid}'.")
            nu_out[species_names.index(sid)] += _stoich_int(sref, "product")

        stoich = nu_out - nu_in

        # Kinetic law -> symbolic expression -> classify as mass-action
        # or custom.
        kl = rxn.getKineticLaw()
        if kl is None:
            raise ValueError(
                f"Reaction '{rid}' has no <kineticLaw>; cme_toolkit "
                "requires explicit rate expressions for every "
                "reaction.")
        # Local parameters of the kinetic law.
        local_params: dict[str, float] = {}
        for j in range(kl.getNumLocalParameters()):
            lp = kl.getLocalParameter(j)
            if lp.isSetValue():
                local_params[lp.getId()] = float(lp.getValue())
        # Older Level 2 models use <listOfParameters> inside kineticLaw.
        for j in range(kl.getNumParameters()):
            lp = kl.getParameter(j)
            if lp.isSetValue():
                local_params[lp.getId()] = float(lp.getValue())

        formula = _libsbml.formulaToL3String(kl.getMath())
        if formula is None:
            raise ValueError(
                f"Reaction '{rid}' kinetic law could not be converted "
                "to a formula string.")
        # Parse the formula safely. We pre-declare every SBML identifier
        # (species, parameters, local parameters, time) as a SymPy Symbol
        # so that names like 'gamma', 'beta', 'pi' that collide with
        # built-in SymPy functions are treated as plain variables.
        sym_subs = {**constant_subs, **local_params}
        local_syms = {**species_syms, "time": t_sym}
        # Add a Symbol for every name appearing in sym_subs so the parser
        # does not see e.g. sympy.gamma when the SBML calls a parameter
        # 'gamma'.
        for nm in sym_subs:
            local_syms[nm] = _sp.Symbol(nm, real=True)
        try:
            from sympy.parsing.sympy_parser import (
                parse_expr, standard_transformations, convert_xor,
            )
            transformations = standard_transformations + (convert_xor,)
            expr = parse_expr(formula, local_dict=local_syms,
                              transformations=transformations,
                              evaluate=True)
        except (SyntaxError, TypeError, _sp.SympifyError) as e:
            raise ValueError(
                f"Reaction '{rid}': could not parse kinetic law "
                f"'{formula}': {e}")
        # Substitute parameter values into the expression. Substitute by
        # Symbol -> numeric, using the symbol objects we created.
        subs_map = {local_syms[nm]: val for nm, val in sym_subs.items()}
        if subs_map:
            expr = expr.subs(subs_map)
        expr = _sp.simplify(expr)

        is_time_varying = t_sym in expr.free_symbols

        ma_info = _detect_mass_action(expr, species_syms, nu_in, species_names)
        if ma_info is not None and not is_time_varying:
            rate_const = ma_info
            order = int(nu_in.sum())
            kind = {0: "source", 1: "unimolecular",
                    2: "bimolecular"}.get(order, "higher_order")
            reactants_dict = {species_names[i]: int(nu_in[i])
                              for i in range(len(species_names))
                              if nu_in[i] > 0}
            products_dict = {species_names[i]: int(nu_out[i])
                             for i in range(len(species_names))
                             if nu_out[i] > 0}
            rxn_obj = net.add_mass_action(
                reactants=reactants_dict, products=products_dict,
                rate=rate_const, name=rid)
            # Preserve the original SBML formula so round-trip export
            # uses the user's parameter naming rather than synthesising
            # a fresh k_<rid> parameter.
            rxn_obj._sbml_formula = formula
        else:
            prop = _make_custom_propensity(
                expr, species_syms, species_names, t_sym, is_time_varying)
            if is_time_varying:
                rxn_obj = net.add_time_varying_reaction(
                    stoich=stoich, propensity=prop, name=rid)
            else:
                rxn_obj = net.add_reaction(
                    stoich=stoich, propensity=prop, name=rid, kind="custom")
            # Stash the original formula so export round-trips exactly.
            rxn_obj._sbml_formula = formula

    return net


# ---------------------------------------------------------------------------
# Mass-action detection and custom propensity construction
# ---------------------------------------------------------------------------


def _detect_mass_action(expr, species_syms, nu_in, species_names):
    """Return the mass-action rate constant ``c`` if ``expr`` matches
    ``c * prod_i X_i^{nu_i}`` for the species pattern ``nu_in``, else
    None.

    This is the precise classifier:

    * The expression must factor as ``constant * monomial(species)``.
    * The monomial exponents must equal ``nu_in`` exactly.
    * The constant must be a finite real number.
    """
    if expr is None:
        return None
    # Build the target monomial.
    target_mono = _sp.Integer(1)
    for i, name in enumerate(species_names):
        n = int(nu_in[i])
        if n > 0:
            target_mono *= species_syms[name] ** n
    # Try to extract the coefficient of target_mono. We expand first to
    # normalise products/powers, then ask sympy.
    try:
        e = _sp.expand(expr)
    except Exception:
        return None
    # Use Poly to extract the coefficient cleanly.
    used_syms = tuple(species_syms[n] for n in species_names)
    try:
        poly = _sp.Poly(e, *used_syms)
    except _sp.PolynomialError:
        return None
    # The polynomial must have exactly one term, with the expected
    # monomial powers.
    monoms = poly.monoms()
    coeffs = poly.coeffs()
    if len(monoms) != 1:
        return None
    expected = tuple(int(n) for n in nu_in)
    if monoms[0] != expected:
        return None
    c = coeffs[0]
    if not c.is_real or not c.is_finite:
        return None
    cf = float(c)
    if cf < 0:
        return None
    return cf


def _make_custom_propensity(
    expr, species_syms, species_names, t_sym, is_time_varying: bool,
) -> Callable:
    """Lambdify a SymPy expression into a numpy callable on the state
    vector (and optionally time)."""
    sym_list = [species_syms[n] for n in species_names]
    if is_time_varying:
        f = _sp.lambdify((sym_list, t_sym), expr, modules="numpy")

        def prop(x, t):
            return float(f(list(x), float(t)))
        return prop
    else:
        f = _sp.lambdify((sym_list,), expr, modules="numpy")

        def prop(x):
            return float(f(list(x)))
        return prop


# ===========================================================================
# Writing
# ===========================================================================


def write_sbml(network: ReactionNetwork, path: str,
               level: int = 3, version: int = 2,
               initial_amounts=None, model_id: str | None = None,
               model_name: str | None = None) -> None:
    """Write a :class:`ReactionNetwork` to an SBML file.

    Parameters
    ----------
    network : ReactionNetwork
    path : str
        Output filename.
    level, version : int
        SBML Level and Version. Default Level 3 Version 2.
    initial_amounts : dict or array-like, optional
        Initial copy numbers per species. Default zeros, unless the
        network was originally read from SBML (in which case the
        original initial amounts are reused).
    model_id, model_name : str, optional
        Override the ``<model>`` id and name.

    Notes
    -----
    Mass-action reactions are emitted with kinetic laws of the form
    ``c * X_1^{nu_1} * ... * X_d^{nu_d}`` (continuous mass-action, not
    the stochastic falling factorial; this is the convention every SBML
    reader expects). Each distinct rate constant becomes an SBML
    ``<parameter>`` named ``k_<reaction_id>``.

    Custom (non-mass-action) reactions can only be exported if the
    network was *imported* from SBML (so the original MathML is
    retained as ``Reaction._sbml_formula``). Custom propensities built
    from Python callables alone cannot be exported and raise
    :class:`ValueError`.
    """
    _require_libsbml()
    doc = _network_to_document(
        network, level=level, version=version,
        initial_amounts=initial_amounts,
        model_id=model_id, model_name=model_name,
    )
    writer = _libsbml.SBMLWriter()
    if writer.writeSBMLToFile(doc, path) == 0:
        raise IOError(f"Failed to write SBML to {path}.")


def to_sbml_string(network: ReactionNetwork,
                   level: int = 3, version: int = 2,
                   initial_amounts=None,
                   model_id: str | None = None,
                   model_name: str | None = None) -> str:
    """Serialise the network as an SBML XML string."""
    _require_libsbml()
    doc = _network_to_document(
        network, level=level, version=version,
        initial_amounts=initial_amounts,
        model_id=model_id, model_name=model_name,
    )
    return _libsbml.SBMLWriter().writeToString(doc)


def _network_to_document(network, level, version, initial_amounts,
                         model_id, model_name):
    sbml_meta = getattr(network, "_sbml_meta", {}) or {}
    doc = _libsbml.SBMLDocument(int(level), int(version))
    model = doc.createModel()
    if model_id is not None:
        model.setId(model_id)
    elif sbml_meta.get("model_id"):
        model.setId(sbml_meta["model_id"])
    if model_name is not None:
        model.setName(model_name)
    elif sbml_meta.get("model_name"):
        model.setName(sbml_meta["model_name"])

    # ---- Compartment(s). One unit compartment 'cell' by default. -------
    src_compartments = sbml_meta.get("compartments") or {"cell": 1.0}
    for cid, size in src_compartments.items():
        c = model.createCompartment()
        c.setId(cid)
        c.setSize(float(size))
        c.setConstant(True)
        if level >= 3:
            c.setSpatialDimensions(3)

    # ---- Species --------------------------------------------------------
    # Initial amounts: argument > sbml_meta > zeros.
    if initial_amounts is None:
        initial_amounts = sbml_meta.get("initial_amounts", {})
    if not isinstance(initial_amounts, dict):
        ia = np.asarray(initial_amounts, dtype=float)
        initial_amounts = {nm: float(ia[i])
                           for i, nm in enumerate(network.species)}
    src_species_comp = sbml_meta.get("species_compartment", {})
    default_comp = next(iter(src_compartments))
    for nm in network.species:
        sp = model.createSpecies()
        sp.setId(nm)
        sp.setCompartment(src_species_comp.get(nm, default_comp))
        sp.setInitialAmount(float(initial_amounts.get(nm, 0.0)))
        sp.setHasOnlySubstanceUnits(True)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    # Boundary species, if any, get re-emitted as constant boundary species.
    for sid, val in sbml_meta.get("boundary_species_amounts", {}).items():
        if sid in network.species:
            continue
        sp = model.createSpecies()
        sp.setId(sid)
        sp.setCompartment(src_species_comp.get(sid, default_comp))
        sp.setInitialAmount(float(val))
        sp.setHasOnlySubstanceUnits(True)
        sp.setBoundaryCondition(True)
        sp.setConstant(True)

    # ---- Parameters -----------------------------------------------------
    # First, re-emit any global parameters from the source SBML (so kinetic
    # laws referring to them parse correctly on re-import).
    seen_params: set[str] = set()
    for pid, val in (sbml_meta.get("parameters") or {}).items():
        if pid in seen_params:
            continue
        par = model.createParameter()
        par.setId(pid)
        par.setValue(float(val))
        par.setConstant(True)
        seen_params.add(pid)

    # Then add one parameter per distinct mass-action rate that was not
    # already declared.
    rate_param_ids: dict[int, str] = {}   # reaction index -> parameter id
    for k, rxn in enumerate(network.reactions):
        # If this reaction was originally read from SBML with a kinetic
        # law formula, the rate constant should not be re-emitted as a
        # new parameter; the saved formula already references the
        # original parameters.
        if getattr(rxn, "_sbml_formula", None) is not None:
            continue
        if rxn.rate_constant is not None and rxn.kind != "custom":
            pid = f"k_{_safe_id(rxn.name or f'r{k}')}"
            base = pid
            j = 1
            while pid in seen_params or model.getParameter(pid) is not None:
                pid = f"{base}_{j}"
                j += 1
            par = model.createParameter()
            par.setId(pid)
            par.setValue(float(rxn.rate_constant))
            par.setConstant(True)
            rate_param_ids[k] = pid
            seen_params.add(pid)

    # ---- Reactions ------------------------------------------------------
    for k, rxn in enumerate(network.reactions):
        srxn = model.createReaction()
        srxn.setId(_safe_id(rxn.name or f"reaction_{k}"))
        srxn.setReversible(False)
        if level >= 3:
            srxn.setFast(False) if hasattr(srxn, "setFast") else None

        # Stoichiometry: prefer recorded reactants/products; fall back to
        # decomposing the net stoichiometry vector.
        if rxn.reactants is not None and rxn.products is not None:
            nu_in = rxn.reactants
            nu_out = rxn.products
        else:
            nu_in = np.where(rxn.stoich < 0, -rxn.stoich, 0)
            nu_out = np.where(rxn.stoich > 0, rxn.stoich, 0)
        for i, nm in enumerate(network.species):
            if int(nu_in[i]) > 0:
                sref = srxn.createReactant()
                sref.setSpecies(nm)
                sref.setStoichiometry(int(nu_in[i]))
                if level >= 3:
                    sref.setConstant(True)
            if int(nu_out[i]) > 0:
                sref = srxn.createProduct()
                sref.setSpecies(nm)
                sref.setStoichiometry(int(nu_out[i]))
                if level >= 3:
                    sref.setConstant(True)

        # Kinetic law.
        kl = srxn.createKineticLaw()
        formula = _formula_for_reaction(rxn, network, rate_param_ids.get(k))
        if formula is None:
            raise ValueError(
                f"Reaction '{rxn.name}' is a custom-propensity reaction "
                "with no SBML kinetic-law expression on record. Custom "
                "reactions built from a Python callable cannot be "
                "exported to SBML; either rebuild it from "
                "`add_mass_action` or import the network from SBML "
                "first (which preserves the kinetic-law formula).")
        ast = _libsbml.parseL3Formula(formula)
        if ast is None:
            err = _libsbml.getLastParseL3Error()
            raise ValueError(
                f"Reaction '{rxn.name}': could not encode formula "
                f"'{formula}' as MathML: {err}")
        kl.setMath(ast)

    return doc


def _formula_for_reaction(rxn, network, rate_param_id):
    """Build the kinetic-law formula string for a reaction."""
    # Custom-propensity reaction read from SBML: re-use the original
    # formula attached at read time.
    saved = getattr(rxn, "_sbml_formula", None)
    if saved is not None:
        return saved
    if rxn.kind == "custom":
        return None
    if rxn.reactants is None or rate_param_id is None:
        return None
    # Mass-action: c * X1^n1 * X2^n2 * ...
    parts = [rate_param_id]
    for i, nm in enumerate(network.species):
        n = int(rxn.reactants[i])
        if n == 1:
            parts.append(nm)
        elif n > 1:
            parts.append(f"{nm}^{n}")
    return " * ".join(parts)


def _safe_id(name: str) -> str:
    """Coerce an arbitrary string into a valid SBML SId (NCName-ish)."""
    if not name:
        return "id"
    out = []
    for ch in name:
        if ch.isalnum() or ch == "_":
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out)
    if not (s[0].isalpha() or s[0] == "_"):
        s = "id_" + s
    return s
