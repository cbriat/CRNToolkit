"""Tests for SBML import/export.

Run with:  python3 tests/test_sbml.py

Skips gracefully if libsbml is not installed.
"""
import os
import tempfile

import numpy as np

try:
    import libsbml  # noqa: F401
    HAVE_LIBSBML = True
except ImportError:
    HAVE_LIBSBML = False

from cme_toolkit import (
    ReactionNetwork, simulate_deterministic, check_ergodicity,
    analyze_irreducibility,
)
from cme_toolkit.sbml import (
    SBMLNotInstalled, from_sbml_string, read_sbml, to_sbml_string,
    write_sbml,
)

_checks = 0


def check(cond, msg):
    global _checks
    assert cond, f"FAILED: {msg}"
    _checks += 1


# ---------------------------------------------------------------------------
# Fixture networks
# ---------------------------------------------------------------------------


def gene_expression():
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0, name="transcription")
    net.add_mass_action(reactants={"M": 1}, rate=0.5, name="mRNA_decay")
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                        rate=4.0, name="translation")
    net.add_mass_action(reactants={"P": 1}, rate=0.2, name="protein_decay")
    return net


def enzyme_kinetics():
    net = ReactionNetwork(species=["S", "E", "C", "P"])
    net.add_mass_action(reactants={"S": 1, "E": 1}, products={"C": 1},
                        rate=1.0, name="bind")
    net.add_mass_action(reactants={"C": 1}, products={"S": 1, "E": 1},
                        rate=0.5, name="unbind")
    net.add_mass_action(reactants={"C": 1}, products={"E": 1, "P": 1},
                        rate=2.0, name="catalysis")
    net.add_mass_action(reactants={"P": 1}, rate=0.1, name="P_decay")
    net.add_mass_action(products={"S": 1}, rate=5.0, name="S_supply")
    return net


def hill_toggle_sbml():
    return """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="toggle">
    <listOfCompartments><compartment id="cell" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="cell" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
      <species id="B" compartment="cell" initialAmount="0" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="16" constant="true"/>
      <parameter id="K" value="8" constant="true"/>
      <parameter id="n" value="3" constant="true"/>
      <parameter id="gamma" value="1" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="make_A" reversible="false">
        <listOfProducts><speciesReference species="A" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><divide/><ci>k</ci>
            <apply><plus/><cn>1</cn>
              <apply><power/><apply><divide/><ci>B</ci><ci>K</ci></apply><ci>n</ci></apply></apply></apply>
        </math></kineticLaw>
      </reaction>
      <reaction id="make_B" reversible="false">
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/></listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><divide/><ci>k</ci>
            <apply><plus/><cn>1</cn>
              <apply><power/><apply><divide/><ci>A</ci><ci>K</ci></apply><ci>n</ci></apply></apply></apply>
        </math></kineticLaw>
      </reaction>
      <reaction id="A_decay" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>gamma</ci><ci>A</ci></apply>
        </math></kineticLaw>
      </reaction>
      <reaction id="B_decay" reversible="false">
        <listOfReactants><speciesReference species="B" stoichiometry="1" constant="true"/></listOfReactants>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>gamma</ci><ci>B</ci></apply>
        </math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>"""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_mass_action_roundtrip_unimolecular():
    """Unimolecular mass-action gene expression round-trips exactly."""
    orig = gene_expression()
    xml = to_sbml_string(orig, model_id="gene_expression")
    copy = from_sbml_string(xml)

    check(copy.species == orig.species, "species names preserved")
    check(np.array_equal(copy.stoichiometry_matrix,
                         orig.stoichiometry_matrix),
          "stoichiometry matrix preserved")
    check(np.array_equal(copy.reactant_matrix, orig.reactant_matrix),
          "reactant matrix preserved")
    check([r.rate_constant for r in copy.reactions]
          == [r.rate_constant for r in orig.reactions],
          "rate constants preserved")
    check([r.kind for r in copy.reactions]
          == [r.kind for r in orig.reactions],
          "reaction kinds preserved")
    # Analysis tools agree.
    r1 = check_ergodicity(orig)
    r2 = check_ergodicity(copy)
    check(r1.ergodic == r2.ergodic, "ergodicity verdict preserved")
    check(np.isclose(r1.decay_rate, r2.decay_rate),
          "ergodicity decay rate preserved")
    # Deterministic steady state matches.
    s1 = simulate_deterministic(orig, [0, 0], 100.0).final()
    s2 = simulate_deterministic(copy, [0, 0], 100.0).final()
    check(np.allclose(s1, s2, atol=1e-4),
          "deterministic steady state preserved")


def test_mass_action_roundtrip_bimolecular():
    """Bimolecular enzyme kinetics round-trips exactly."""
    orig = enzyme_kinetics()
    xml = to_sbml_string(orig)
    copy = from_sbml_string(xml)

    check(np.array_equal(copy.stoichiometry_matrix,
                         orig.stoichiometry_matrix),
          "bimolecular stoichiometry preserved")
    check(np.array_equal(copy.reactant_matrix, orig.reactant_matrix),
          "bimolecular reactant matrix preserved")
    check([r.rate_constant for r in copy.reactions]
          == [r.rate_constant for r in orig.reactions],
          "bimolecular rates preserved")
    check([r.kind for r in copy.reactions]
          == [r.kind for r in orig.reactions],
          "bimolecular kinds preserved")
    check(copy.max_order == 2, "bimolecular max order preserved")


def test_file_io():
    """write_sbml and read_sbml work over the filesystem."""
    orig = gene_expression()
    with tempfile.NamedTemporaryFile(suffix=".xml", delete=False) as f:
        path = f.name
    try:
        write_sbml(orig, path)
        check(os.path.exists(path), "SBML file written")
        check(os.path.getsize(path) > 200,
              "SBML file is non-trivial in size")
        copy = read_sbml(path)
        check(np.array_equal(copy.stoichiometry_matrix,
                             orig.stoichiometry_matrix),
              "round-trip via file preserves stoichiometry")
    finally:
        os.unlink(path)


def test_hill_kinetics_import():
    """Hill-repression kinetic laws import as custom propensities with
    correct numerical values."""
    ts = from_sbml_string(hill_toggle_sbml())
    check(ts.species == ["A", "B"], "Hill toggle species: A, B")
    kinds = [r.kind for r in ts.reactions]
    check(kinds.count("custom") == 2 and kinds.count("unimolecular") == 2,
          "two Hill reactions are custom, two decay reactions are unimolecular")
    # Hill values at known points.
    # k / (1 + (B/K)^n) at (A=0, B=0)  = 16
    # k / (1 + (B/K)^n) at (A=0, B=K)  = k/2 = 8
    # k / (1 + (B/K)^n) at (A=0, B=2K) = k/9 ~= 1.7778
    v_make_A = ts.reactions[0].evaluate
    check(np.isclose(v_make_A(np.array([0.0, 0.0])), 16.0),
          "Hill repression at B=0 evaluates to k")
    check(np.isclose(v_make_A(np.array([0.0, 8.0])), 8.0),
          "Hill repression at B=K evaluates to k/2")
    check(np.isclose(v_make_A(np.array([0.0, 16.0])), 16.0 / 9.0),
          "Hill repression at B=2K evaluates to k/9")


def test_hill_kinetics_roundtrip():
    """Hill kinetics round-trip with identical numerical evaluation."""
    ts1 = from_sbml_string(hill_toggle_sbml())
    xml = to_sbml_string(ts1)
    ts2 = from_sbml_string(xml)
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = rng.integers(0, 30, size=2).astype(float)
        for k in range(4):
            v1 = ts1.reactions[k].evaluate(x)
            v2 = ts2.reactions[k].evaluate(x)
            check(np.isclose(v1, v2),
                  f"reaction {k} round-trip at x={x}: {v1} vs {v2}")


def test_custom_python_propensity_export_refused():
    """A Python-callable custom propensity (no SBML formula on record)
    cannot be exported."""
    net = ReactionNetwork(species=["X"])
    net.add_reaction(stoich={"X": 1},
                     propensity=lambda x: 5.0 / (1.0 + x[0] ** 2),
                     name="custom_birth")
    try:
        to_sbml_string(net)
    except ValueError as e:
        msg = str(e)
        check("cannot be exported" in msg or "custom" in msg.lower(),
              "custom python propensity export raises clear ValueError")
    else:
        check(False, "custom-only export should raise")


def test_malformed_sbml_raises():
    """Malformed SBML raises ValueError, not a libsbml exception."""
    try:
        from_sbml_string("<not-sbml/>")
    except ValueError:
        check(True, "malformed SBML raises ValueError")
    else:
        check(False, "malformed SBML should raise")


def test_sbml_meta_preserved():
    """Round-tripping a network from SBML preserves model id and parameters."""
    xml = hill_toggle_sbml()
    net = from_sbml_string(xml)
    meta = getattr(net, "_sbml_meta", {})
    check(meta.get("model_id") == "toggle", "model id preserved")
    params = meta.get("parameters", {})
    check(params.get("k") == 16.0 and params.get("gamma") == 1.0,
          "global parameters captured")


def main():
    if not HAVE_LIBSBML:
        print("libsbml not installed; skipping SBML tests.")
        return
    tests = [
        test_mass_action_roundtrip_unimolecular,
        test_mass_action_roundtrip_bimolecular,
        test_file_io,
        test_hill_kinetics_import,
        test_hill_kinetics_roundtrip,
        test_custom_python_propensity_export_refused,
        test_malformed_sbml_raises,
        test_sbml_meta_preserved,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\nAll SBML tests passed ({_checks} checks).")


if __name__ == "__main__":
    main()
