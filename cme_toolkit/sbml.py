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

from .exceptions import DependencyError, NetworkError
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


class SBMLNotInstalled(DependencyError):
    """Raised when SBML I/O is requested but ``libsbml`` is not installed.

    Inherits from :class:`~cme_toolkit.exceptions.DependencyError` (hence
    :class:`ImportError`), so ``except ImportError`` still catches it."""


def _require_libsbml():
    if not _HAVE_LIBSBML:
        raise SBMLNotInstalled(
            "SBML I/O requires the `libsbml` package. Install with:\n"
            "    pip install python-libsbml\n"
            "or use the `[sbml]` extra:\n"
            "    pip install cme_toolkit[sbml]")


# ===========================================================================
# MathML -> SymPy, by direct AST traversal
# ===========================================================================
#
# SBML files are third-party input: `read_sbml` exists precisely to read
# models you did not write (BioModels and friends). Converting the kinetic
# law to a string and handing that string to `sympy.parse_expr` is an
# arbitrary-code-execution hole, because libsbml renders the content of a
# <ci> element verbatim and `parse_expr` ultimately `eval`s the token
# stream -- a <ci> containing `__import__('os').system(...)` runs on
# import. Pre-populating `local_dict` does not sandbox anything.
#
# So we never build a string. We walk the libsbml ASTNode ourselves and
# map each node onto a SymPy object through an explicit whitelist. An
# identifier is only accepted if it was *declared* in the document (a
# species, compartment, parameter, local parameter, or the csymbol for
# time); anything else -- including a <ci> carrying a Python payload --
# is rejected before it can reach SymPy.

_AST_FUNCS: dict | None = None


def _ast_function_table() -> dict:
    """Whitelist of AST node types that map onto a SymPy function.

    Built lazily because the ``libsbml.AST_*`` constants only exist when
    libsbml is installed.
    """
    global _AST_FUNCS
    if _AST_FUNCS is not None:
        return _AST_FUNCS
    L = _libsbml
    sp = _sp
    table = {
        L.AST_FUNCTION_ABS: sp.Abs,
        L.AST_FUNCTION_EXP: sp.exp,
        L.AST_FUNCTION_LN: sp.log,
        L.AST_FUNCTION_FLOOR: sp.floor,
        L.AST_FUNCTION_CEILING: sp.ceiling,
        L.AST_FUNCTION_FACTORIAL: sp.factorial,
        L.AST_FUNCTION_SIN: sp.sin,
        L.AST_FUNCTION_COS: sp.cos,
        L.AST_FUNCTION_TAN: sp.tan,
        L.AST_FUNCTION_SEC: sp.sec,
        L.AST_FUNCTION_CSC: sp.csc,
        L.AST_FUNCTION_COT: sp.cot,
        L.AST_FUNCTION_SINH: sp.sinh,
        L.AST_FUNCTION_COSH: sp.cosh,
        L.AST_FUNCTION_TANH: sp.tanh,
        L.AST_FUNCTION_SECH: sp.sech,
        L.AST_FUNCTION_CSCH: sp.csch,
        L.AST_FUNCTION_COTH: sp.coth,
        L.AST_FUNCTION_ARCSIN: sp.asin,
        L.AST_FUNCTION_ARCCOS: sp.acos,
        L.AST_FUNCTION_ARCTAN: sp.atan,
        L.AST_FUNCTION_ARCSEC: sp.asec,
        L.AST_FUNCTION_ARCCSC: sp.acsc,
        L.AST_FUNCTION_ARCCOT: sp.acot,
        L.AST_FUNCTION_ARCSINH: sp.asinh,
        L.AST_FUNCTION_ARCCOSH: sp.acosh,
        L.AST_FUNCTION_ARCTANH: sp.atanh,
        L.AST_FUNCTION_ARCSECH: sp.asech,
        L.AST_FUNCTION_ARCCSCH: sp.acsch,
        L.AST_FUNCTION_ARCCOTH: sp.acoth,
        L.AST_FUNCTION_MAX: sp.Max,
        L.AST_FUNCTION_MIN: sp.Min,
    }
    _AST_FUNCS = table
    return table


def _ast_relational_table() -> dict:
    L = _libsbml
    sp = _sp
    return {
        L.AST_RELATIONAL_EQ: sp.Eq,
        L.AST_RELATIONAL_NEQ: sp.Ne,
        L.AST_RELATIONAL_LT: sp.Lt,
        L.AST_RELATIONAL_GT: sp.Gt,
        L.AST_RELATIONAL_LEQ: sp.Le,
        L.AST_RELATIONAL_GEQ: sp.Ge,
    }


def _ast_to_sympy(node, symbols: dict, rid: str):
    """Convert a libsbml ``ASTNode`` into a SymPy expression.

    Parameters
    ----------
    node : libsbml.ASTNode
        Root of the MathML tree of a kinetic law.
    symbols : dict
        Maps every *declared* SBML identifier to the SymPy object it
        stands for. An identifier outside this mapping is an error.
    rid : str
        Reaction id, used in error messages.

    Raises
    ------
    ValueError
        On an undeclared identifier or an unsupported MathML construct.
        Nothing in this function evaluates or compiles text, so a
        hostile document can at worst provoke this exception.
    """
    L = _libsbml
    sp = _sp
    if node is None:
        raise NetworkError(f"Reaction '{rid}': empty kinetic law.")

    kids = [_ast_to_sympy(node.getChild(i), symbols, rid)
            for i in range(node.getNumChildren())]
    ntype = node.getType()

    # ---- leaves ---------------------------------------------------------
    if ntype == L.AST_NAME:
        name = node.getName()
        if name not in symbols:
            raise NetworkError(
                f"Reaction '{rid}': kinetic law references undeclared "
                f"identifier {name!r}. Every <ci> must name a species, "
                "compartment, parameter or local parameter declared in "
                "the model.")
        return symbols[name]
    if ntype == L.AST_NAME_TIME:
        return symbols["__time__"]
    if ntype == L.AST_NAME_AVOGADRO:
        return sp.Float(6.02214179e23)
    if ntype == L.AST_INTEGER:
        return sp.Integer(node.getInteger())
    if ntype in (L.AST_REAL, L.AST_REAL_E):
        return sp.Float(node.getReal())
    if ntype == L.AST_RATIONAL:
        return sp.Rational(node.getNumerator(), node.getDenominator())
    if ntype == L.AST_CONSTANT_E:
        return sp.E
    if ntype == L.AST_CONSTANT_PI:
        return sp.pi
    if ntype == L.AST_CONSTANT_TRUE:
        return sp.true
    if ntype == L.AST_CONSTANT_FALSE:
        return sp.false

    # ---- arithmetic -----------------------------------------------------
    if ntype == L.AST_PLUS:
        return sp.Add(*kids) if kids else sp.Integer(0)
    if ntype == L.AST_TIMES:
        return sp.Mul(*kids) if kids else sp.Integer(1)
    if ntype == L.AST_MINUS:
        if len(kids) == 1:
            return -kids[0]
        if len(kids) == 2:
            return kids[0] - kids[1]
        raise NetworkError(
            f"Reaction '{rid}': <minus> with {len(kids)} arguments.")
    if ntype == L.AST_DIVIDE:
        if len(kids) != 2:
            raise NetworkError(
                f"Reaction '{rid}': <divide> with {len(kids)} arguments.")
        return kids[0] / kids[1]
    if ntype in (L.AST_POWER, L.AST_FUNCTION_POWER):
        if len(kids) != 2:
            raise NetworkError(
                f"Reaction '{rid}': <power> with {len(kids)} arguments.")
        return sp.Pow(kids[0], kids[1])
    if ntype == L.AST_FUNCTION_ROOT:
        if len(kids) == 1:
            return sp.sqrt(kids[0])
        if len(kids) == 2:          # <root><degree>n</degree> x </root>
            return sp.Pow(kids[1], 1 / kids[0])
        raise NetworkError(
            f"Reaction '{rid}': <root> with {len(kids)} arguments.")
    if ntype == L.AST_FUNCTION_LOG:
        if len(kids) == 1:
            return sp.log(kids[0], 10)
        if len(kids) == 2:          # <log><logbase>b</logbase> x </log>
            return sp.log(kids[1], kids[0])
        raise NetworkError(
            f"Reaction '{rid}': <log> with {len(kids)} arguments.")

    # ---- logic, comparison, piecewise -----------------------------------
    relationals = _ast_relational_table()
    if ntype in relationals:
        if len(kids) != 2:
            raise NetworkError(
                f"Reaction '{rid}': relational operator with "
                f"{len(kids)} arguments.")
        return relationals[ntype](kids[0], kids[1])
    if ntype == L.AST_LOGICAL_AND:
        return sp.And(*kids)
    if ntype == L.AST_LOGICAL_OR:
        return sp.Or(*kids)
    if ntype == L.AST_LOGICAL_NOT:
        return sp.Not(*kids)
    if ntype == L.AST_LOGICAL_XOR:
        return sp.Xor(*kids)
    if ntype == L.AST_FUNCTION_PIECEWISE:
        # MathML piecewise: (value, condition)* [, otherwise]
        pairs = []
        i = 0
        while i + 1 < len(kids):
            pairs.append((kids[i], kids[i + 1]))
            i += 2
        if i < len(kids):
            pairs.append((kids[i], sp.true))
        if not pairs:
            raise NetworkError(
                f"Reaction '{rid}': empty <piecewise>.")
        return sp.Piecewise(*pairs)

    # ---- whitelisted unary/binary functions -----------------------------
    funcs = _ast_function_table()
    if ntype in funcs:
        return funcs[ntype](*kids)

    # ---- everything else is refused -------------------------------------
    label = node.getName() or ""
    if ntype == L.AST_FUNCTION:
        raise NetworkError(
            f"Reaction '{rid}': kinetic law calls the user-defined "
            f"function {label!r}. <functionDefinition> bodies are not "
            "inlined by cme_toolkit; flatten the model first.")
    raise NetworkError(
        f"Reaction '{rid}': unsupported MathML construct in the kinetic "
        f"law (AST node type {ntype}{', name ' + repr(label) if label else ''}). "
        "Only arithmetic, comparisons, piecewise and the standard MathML "
        "elementary functions are supported.")


# ===========================================================================
# Reading
# ===========================================================================


def read_sbml(path: str,
              stochastic_convention: str = "as_written") -> ReactionNetwork:
    """Read an SBML file and return a :class:`ReactionNetwork`.

    Parameters
    ----------
    path : str
        Path to an ``.xml`` / ``.sbml`` file.
    stochastic_convention : {'as_written', 'convert'}
        How to interpret a deterministic mass-action rate constant. See
        the note on rate conventions below. The default preserves the
        number written in the file and warns when the two conventions
        disagree.

    Returns
    -------
    ReactionNetwork

    Raises
    ------
    SBMLNotInstalled
        If ``libsbml`` is not available.
    ValueError
        If the SBML document is malformed, references an undeclared
        identifier, or contains features that cannot be represented
        (e.g. assignment rules on species, events).

    Notes
    -----
    Kinetic laws are interpreted by walking the MathML AST against a
    whitelist of operators and functions; the formula text is never
    evaluated, so reading an untrusted model cannot execute code.

    **Rate conventions.** SBML kinetic laws are written in the
    deterministic convention ``c * X^nu``, while cme_toolkit's
    stochastic propensity is ``c * C(X, nu)``. For any reaction with a
    repeated reactant these differ by ``nu!``: ``2A -> B`` with ``c=3``
    has SBML rate 300 at ``A=10`` but stochastic propensity 135. With
    ``stochastic_convention='as_written'`` (the default) the constant is
    taken verbatim and a warning is issued; with ``'convert'`` it is
    multiplied by ``nu!`` so the two agree in the large-copy-number
    limit. Laws already written in the stochastic form (``k*A*(A-1)/2``)
    are recognised as such and are never rescaled.

    Round-tripping through :func:`write_sbml` with the *same*
    ``stochastic_convention`` is exact either way.
    """
    _require_libsbml()
    reader = _libsbml.SBMLReader()
    doc = reader.readSBML(path)
    return _document_to_network(
        doc, source=path, stochastic_convention=stochastic_convention)


def from_sbml_string(sbml: str,
                     stochastic_convention: str = "as_written"
                     ) -> ReactionNetwork:
    """Parse an SBML string and return a :class:`ReactionNetwork`.

    See :func:`read_sbml` for the meaning of ``stochastic_convention``.
    """
    _require_libsbml()
    reader = _libsbml.SBMLReader()
    doc = reader.readSBMLFromString(sbml)
    return _document_to_network(
        doc, source="<string>",
        stochastic_convention=stochastic_convention)


def _document_to_network(doc, source: str,
                         stochastic_convention: str = "as_written"
                         ) -> ReactionNetwork:
    if stochastic_convention not in ("as_written", "convert"):
        raise ValueError(
            "stochastic_convention must be 'as_written' or 'convert', "
            f"got {stochastic_convention!r}.")
    if doc.getNumErrors() > 0:
        fatal = []
        for k in range(doc.getNumErrors()):
            err = doc.getError(k)
            if err.getSeverity() >= _libsbml.LIBSBML_SEV_ERROR:
                fatal.append(err.getMessage())
        if fatal:
            joined = "\n  ".join(fatal)
            raise NetworkError(
                f"SBML parse errors in {source}:\n  {joined}")
    model = doc.getModel()
    if model is None:
        raise NetworkError(f"No <model> element found in {source}.")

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
        raise NetworkError(f"SBML model in {source} has no dynamic species.")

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
    # Compartment sizes are constants too. The concentration idiom
    # `k * A / cell` is extremely common; without this the compartment id
    # stays a free symbol and the model only fails mid-simulation.
    for cid, size in compartments.items():
        constant_subs.setdefault(cid, size)
    for sid, amt in initial_amounts.items():
        if species_boundary.get(sid):
            constant_subs[sid] = amt
    # Simulation time. CME is autonomous, so any explicit time dependence
    # is turned into a time_varying reaction. This symbol is bound to the
    # MathML <csymbol> for time, not to the name "time", so it cannot
    # collide with a species or parameter that happens to be called
    # "time".
    t_sym = _sp.Symbol("__sbml_time__", real=True)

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
                raise NetworkError(
                    f"Reaction '{rid}': non-finite stoichiometry on "
                    f"{where} species '{sref.getSpecies()}'.")
            rv = int(round(v))
            if abs(v - rv) > 1e-9:
                raise NetworkError(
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
                raise NetworkError(
                    f"Reaction '{rid}' references unknown species "
                    f"'{sid}'.")
            nu_in[species_names.index(sid)] += _stoich_int(sref, "reactant")
        for j in range(rxn.getNumProducts()):
            sref = rxn.getProduct(j)
            sid = sref.getSpecies()
            if species_boundary.get(sid):
                continue
            if sid not in species_syms:
                raise NetworkError(
                    f"Reaction '{rid}' references unknown species "
                    f"'{sid}'.")
            nu_out[species_names.index(sid)] += _stoich_int(sref, "product")

        # Modifiers (catalysts, enzymes, regulators). They do not change
        # the stoichiometry, but they are part of the reaction's declared
        # structure and must survive a round-trip.
        modifiers: list[str] = []
        for j in range(rxn.getNumModifiers()):
            msref = rxn.getModifier(j)
            msid = msref.getSpecies()
            if msid not in species_syms and not species_boundary.get(msid):
                raise NetworkError(
                    f"Reaction '{rid}' has a modifier referencing unknown "
                    f"species '{msid}'.")
            if msid not in modifiers:
                modifiers.append(msid)

        stoich = nu_out - nu_in

        # Kinetic law -> symbolic expression -> classify as mass-action
        # or custom.
        kl = rxn.getKineticLaw()
        if kl is None:
            raise NetworkError(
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

        # Keep the original formula string purely as an opaque payload to
        # re-emit on export. It is never parsed.
        formula = _libsbml.formulaToL3String(kl.getMath())
        if formula is None:
            raise NetworkError(
                f"Reaction '{rid}' kinetic law could not be converted "
                "to a formula string.")

        # Build the identifier table for the AST walk. Every declared name
        # maps either to its numeric value (parameters, compartments,
        # boundary species) or to the species Symbol. Undeclared names are
        # rejected by _ast_to_sympy. Note MathML represents simulation
        # time with a csymbol, not with the literal name "time", so a
        # model that happens to declare a species or parameter called
        # "time" is handled correctly here.
        sym_subs = {**constant_subs, **local_params}
        symbols: dict = dict(species_syms)
        for nm, val in sym_subs.items():
            symbols[nm] = _sp.Float(val)
        symbols["__time__"] = t_sym

        expr = _ast_to_sympy(kl.getMath(), symbols, rid)

        # Only species and time may survive. Anything else means an
        # identifier we could not resolve to a number -- most often a
        # compartment or parameter with no value -- and would otherwise
        # blow up much later as "Cannot convert expression to float"
        # in the middle of a simulation.
        allowed = set(species_syms.values()) | {t_sym}
        unresolved = sorted(str(s) for s in expr.free_symbols
                            if s not in allowed)
        if unresolved:
            raise NetworkError(
                f"Reaction '{rid}': kinetic law contains unresolved "
                f"symbol(s) {unresolved}. Every non-species identifier "
                "must have a value (a <parameter> with a value, a "
                "<compartment> with a size, or a local parameter).")

        # `cancel` normalises rational expressions (so that k*A/cell with
        # cell=1 reduces) without the unbounded cost of full `simplify`,
        # which matters on large BioModels imports.
        try:
            expr = _sp.cancel(_sp.expand(expr))
        except Exception:
            pass

        is_time_varying = t_sym in expr.free_symbols

        ma_info = _detect_mass_action(expr, species_syms, nu_in, species_names)
        if ma_info is not None and not is_time_varying:
            rate_const, detected_form = ma_info
            nu_fact = _nu_factorial(nu_in)
            if detected_form == "monomial" and nu_fact != 1:
                # The law was written as c * X^nu (the deterministic
                # convention every SBML reader assumes). The stochastic
                # propensity uses c * C(X, nu), so the two differ by nu!.
                if stochastic_convention == "convert":
                    rate_const = rate_const * nu_fact
                else:
                    warnings.warn(
                        f"Reaction '{rid}': kinetic law is written in the "
                        f"deterministic mass-action form (c * X^nu) and has "
                        f"a repeated reactant (nu! = {nu_fact}). It is being "
                        f"imported with rate constant {rate_const} used "
                        f"as-is, so cme_toolkit's stochastic propensity is "
                        f"1/{nu_fact} of the SBML rate at large copy "
                        f"numbers. Pass stochastic_convention='convert' to "
                        f"rescale by nu! instead.", stacklevel=3)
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
            # a fresh k_<rid> parameter -- but only when the rate was not
            # rescaled, otherwise the saved formula and the propensity
            # would disagree.
            if not (detected_form == "monomial"
                    and nu_fact != 1
                    and stochastic_convention == "convert"):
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
        rxn_obj._sbml_modifiers = list(modifiers)

    return net


# ---------------------------------------------------------------------------
# Mass-action detection and custom propensity construction
# ---------------------------------------------------------------------------


def _nu_factorial(nu_in) -> int:
    """``prod_i nu_i!`` -- the stochastic/deterministic conversion factor."""
    out = 1
    for n in nu_in:
        for k in range(2, int(n) + 1):
            out *= k
    return int(out)


def _detect_mass_action(expr, species_syms, nu_in, species_names):
    """Classify ``expr`` as a mass-action law for the pattern ``nu_in``.

    Returns ``(rate_constant, form)`` or ``None`` if the expression is
    not mass-action. ``form`` is one of:

    ``"monomial"``
        ``c * prod_i X_i^{nu_i}`` -- the deterministic convention, which
        is what SBML models are normally written in.
    ``"binomial"``
        ``c * prod_i C(X_i, nu_i)``, i.e. the falling-factorial form
        ``c * X*(X-1)/2`` that stochastic modellers write by hand. This
        is already cme_toolkit's own propensity convention, so its rate
        constant needs no rescaling.

    The two forms coincide whenever every ``nu_i <= 1``, in which case
    ``"monomial"`` is reported and the conversion factor is 1 anyway.

    In both cases the constant must be a finite, non-negative real.
    """
    if expr is None:
        return None
    try:
        e = _sp.expand(expr)
    except Exception:
        return None
    used_syms = tuple(species_syms[n] for n in species_names)
    try:
        poly = _sp.Poly(e, *used_syms)
    except (_sp.PolynomialError, Exception):
        return None

    expected = tuple(int(n) for n in nu_in)

    def _as_rate(c):
        if c is None or not c.is_real or not c.is_finite:
            return None
        cf = float(c)
        return None if cf < 0 else cf

    # ---- plain monomial: exactly one term, with the expected powers ----
    monoms = poly.monoms()
    coeffs = poly.coeffs()
    if len(monoms) == 1 and monoms[0] == expected:
        rate = _as_rate(coeffs[0])
        if rate is not None:
            return rate, "monomial"

    # ---- stochastic binomial form ---------------------------------------
    # e.g. k*A*(A-1)/2 for 2A -> B. This expands to two monomials and
    # would otherwise be demoted to kind="custom", throwing away all the
    # reaction's structure.
    if not any(n > 1 for n in expected):
        return None
    target = _sp.Integer(1)
    for i, name in enumerate(species_names):
        n = int(nu_in[i])
        if n <= 0:
            continue
        X = species_syms[name]
        for j in range(n):
            target *= (X - j)
        target /= _sp.factorial(n)
    try:
        quotient = _sp.cancel(_sp.together(e / target))
    except Exception:
        return None
    if quotient.free_symbols:
        return None
    rate = _as_rate(_sp.nsimplify(quotient) if quotient.is_number else None)
    if rate is None:
        return None
    return rate, "binomial"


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
               model_name: str | None = None,
               stochastic_convention: str = "as_written",
               sanitize_ids: bool = False) -> None:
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
    stochastic_convention : {'as_written', 'convert'}
        How to emit mass-action rate constants; see the note below.
    sanitize_ids : bool
        Species names must be valid SBML SIds. By default a name that is
        not (``"X-1"``, ``"my species"``, ``"2A"``) raises
        :class:`ValueError` rather than producing a file that no reader
        can load. Set this True to mangle such names into valid ids
        automatically, keeping the original in the ``<species name=...>``
        attribute.

    Notes
    -----
    **Rate conventions.** Mass-action reactions are emitted with kinetic
    laws of the form ``c * X_1^{nu_1} * ... * X_d^{nu_d}`` -- continuous
    mass-action, which is the convention every SBML reader expects, not
    the stochastic binomial factor cme_toolkit uses internally. The two
    differ by ``nu!`` for any reaction with a repeated reactant. With
    ``stochastic_convention='as_written'`` (the default) the stored
    ``rate_constant`` is emitted verbatim and a warning is issued when
    ``nu! != 1``; with ``'convert'`` it is divided by ``nu!`` so that the
    exported law matches the stochastic propensity in the
    large-copy-number limit. Reading the file back with the same setting
    is exact either way.

    Each distinct rate constant becomes an SBML ``<parameter>`` named
    ``k_<reaction_id>``. Reaction ids are uniquified, so two reactions
    that share an auto-generated label still get distinct SIds.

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
        stochastic_convention=stochastic_convention,
        sanitize_ids=sanitize_ids,
    )
    writer = _libsbml.SBMLWriter()
    if writer.writeSBMLToFile(doc, path) == 0:
        raise IOError(f"Failed to write SBML to {path}.")


def to_sbml_string(network: ReactionNetwork,
                   level: int = 3, version: int = 2,
                   initial_amounts=None,
                   model_id: str | None = None,
                   model_name: str | None = None,
                   stochastic_convention: str = "as_written",
                   sanitize_ids: bool = False) -> str:
    """Serialise the network as an SBML XML string.

    See :func:`write_sbml` for the parameters.
    """
    _require_libsbml()
    doc = _network_to_document(
        network, level=level, version=version,
        initial_amounts=initial_amounts,
        model_id=model_id, model_name=model_name,
        stochastic_convention=stochastic_convention,
        sanitize_ids=sanitize_ids,
    )
    return _libsbml.SBMLWriter().writeToString(doc)


def _network_to_document(network, level, version, initial_amounts,
                         model_id, model_name,
                         stochastic_convention="as_written",
                         sanitize_ids=False):
    if stochastic_convention not in ("as_written", "convert"):
        raise ValueError(
            "stochastic_convention must be 'as_written' or 'convert', "
            f"got {stochastic_convention!r}.")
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

    # Species ids must be valid SBML SIds. Writing an invalid one produces
    # a file that libsbml happily saves and then refuses to read back, so
    # check up front and either refuse or mangle.
    species_ids = _species_id_map(network.species, sanitize_ids)

    for nm in network.species:
        sid = species_ids[nm]
        sp = model.createSpecies()
        sp.setId(sid)
        if sid != nm:
            sp.setName(nm)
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
            pid = _unique_id(f"k_{_safe_id(rxn.name or f'r{k}')}", seen_params)
            par = model.createParameter()
            par.setId(pid)
            par.setValue(_rate_for_export(rxn, stochastic_convention))
            par.setConstant(True)
            rate_param_ids[k] = pid

    # ---- Reactions ------------------------------------------------------
    # Reaction ids must be unique SIds. Two reactions with the same
    # auto-generated label ("A -> B" at two different rates) would
    # otherwise both be written as id="A____B", which is invalid SBML and
    # is rejected by COPASI, Tellurium and the BioModels validator even
    # though libsbml's permissive reader accepts it back.
    seen_rxn_ids: set[str] = set()
    for k, rxn in enumerate(network.reactions):
        srxn = model.createReaction()
        srxn.setId(_unique_id(_safe_id(rxn.name or f"reaction_{k}"),
                              seen_rxn_ids))
        srxn.setReversible(False)
        # `fast` was removed in SBML L3V2 and is meaningless for the CME.
        if level == 3 and version == 1 and hasattr(srxn, "setFast"):
            srxn.setFast(False)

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
                sref.setSpecies(species_ids[nm])
                sref.setStoichiometry(int(nu_in[i]))
                if level >= 3:
                    sref.setConstant(True)
            if int(nu_out[i]) > 0:
                sref = srxn.createProduct()
                sref.setSpecies(species_ids[nm])
                sref.setStoichiometry(int(nu_out[i]))
                if level >= 3:
                    sref.setConstant(True)

        # Modifiers (enzymes, catalysts) recorded at read time.
        for msid in getattr(rxn, "_sbml_modifiers", None) or ():
            mref = srxn.createModifier()
            mref.setSpecies(species_ids.get(msid, msid))

        # Kinetic law.
        kl = srxn.createKineticLaw()
        formula = _formula_for_reaction(rxn, network, rate_param_ids.get(k),
                                        species_ids, stochastic_convention)
        if formula is None:
            raise NetworkError(
                f"Reaction '{rxn.name}' is a custom-propensity reaction "
                "with no SBML kinetic-law expression on record. Custom "
                "reactions built from a Python callable cannot be "
                "exported to SBML; either rebuild it from "
                "`add_mass_action` or import the network from SBML "
                "first (which preserves the kinetic-law formula).")
        ast = _libsbml.parseL3Formula(formula)
        if ast is None:
            err = _libsbml.getLastParseL3Error()
            raise NetworkError(
                f"Reaction '{rxn.name}': could not encode formula "
                f"'{formula}' as MathML: {err}")
        kl.setMath(ast)

    return doc


def _formula_for_reaction(rxn, network, rate_param_id, species_ids=None,
                          stochastic_convention="as_written"):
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
    if species_ids is None:
        species_ids = {nm: nm for nm in network.species}
    # Mass-action: c * X1^n1 * X2^n2 * ...
    parts = [rate_param_id]
    for i, nm in enumerate(network.species):
        n = int(rxn.reactants[i])
        if n == 1:
            parts.append(species_ids[nm])
        elif n > 1:
            parts.append(f"{species_ids[nm]}^{n}")
    return " * ".join(parts)


def _rate_for_export(rxn, stochastic_convention):
    """The numeric rate constant to emit for a mass-action reaction."""
    c = float(rxn.rate_constant)
    if rxn.reactants is None:
        return c
    nu_fact = _nu_factorial(rxn.reactants)
    if nu_fact == 1:
        return c
    if stochastic_convention == "convert":
        # Emit the deterministic constant that matches this stochastic
        # propensity in the large-copy-number limit.
        return c / nu_fact
    warnings.warn(
        f"Reaction '{rxn.name}' has a repeated reactant (nu! = {nu_fact}). "
        f"Its stochastic rate constant {c} is being written verbatim into "
        f"a deterministic SBML kinetic law (c * X^nu), so other tools will "
        f"read a rate {nu_fact}x larger than cme_toolkit's propensity at "
        f"large copy numbers. Pass stochastic_convention='convert' to emit "
        f"{c / nu_fact} instead.", stacklevel=4)
    return c


def _unique_id(candidate: str, seen: set) -> str:
    """Return ``candidate``, suffixed if needed so it is unused."""
    pid = candidate
    j = 1
    while pid in seen:
        pid = f"{candidate}_{j}"
        j += 1
    seen.add(pid)
    return pid


def _is_valid_sid(name: str) -> bool:
    """True if ``name`` matches the SBML SId grammar.

    SId ::= ( letter | '_' ) ( letter | digit | '_' )*  -- ASCII only.
    """
    if not name:
        return False
    if not (name[0].isascii() and (name[0].isalpha() or name[0] == "_")):
        return False
    return all(ch.isascii() and (ch.isalnum() or ch == "_")
               for ch in name[1:])


def _species_id_map(species, sanitize_ids: bool) -> dict:
    """Map each species name to the SBML SId to write it under.

    Species names that are already valid SIds are used as-is, which
    keeps the common case round-tripping exactly. Invalid ones either
    raise (the default) or are mangled and uniquified.
    """
    invalid = [nm for nm in species if not _is_valid_sid(nm)]
    if invalid and not sanitize_ids:
        suggestions = ", ".join(
            f"{nm!r} -> {_safe_id(nm)!r}" for nm in invalid[:5])
        raise NetworkError(
            f"Species name(s) {invalid!r} are not valid SBML identifiers. "
            "An SBML SId must start with a letter or underscore and "
            "contain only ASCII letters, digits and underscores. Writing "
            "them anyway produces a file that cannot be read back. "
            "Rename the species, or pass sanitize_ids=True to mangle "
            f"them automatically ({suggestions}).")
    out: dict = {}
    seen: set = set()
    for nm in species:
        sid = nm if _is_valid_sid(nm) else _safe_id(nm)
        out[nm] = _unique_id(sid, seen)
    return out


def _safe_id(name: str) -> str:
    """Coerce an arbitrary string into a valid SBML SId (NCName-ish)."""
    if not name:
        return "id"
    out = []
    for ch in name:
        if ch.isascii() and (ch.isalnum() or ch == "_"):
            out.append(ch)
        else:
            out.append("_")
    s = "".join(out)
    if not (s[0].isalpha() or s[0] == "_"):
        s = "id_" + s
    return s
