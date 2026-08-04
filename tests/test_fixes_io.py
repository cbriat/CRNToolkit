"""Regression tests for the pre-release audit fixes.

One test per confirmed bug in ``cme_toolkit.sbml``, ``cme_toolkit.network``
and ``cme_toolkit.visualization``. Plain pytest style.
"""
import os
import warnings

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

import libsbml

from cme_toolkit.network import ReactionNetwork
from cme_toolkit.sbml import (from_sbml_string, to_sbml_string,
                              read_sbml, write_sbml)
from cme_toolkit.visualization import (plot_distribution_waterfall,
                                       plot_joint_heatmap)


MATHML = "http://www.w3.org/1998/Math/MathML"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _doc_with_ci(ci_text, stoich_a=1):
    """A valid SBML L3V1 document whose kinetic law is `<ci_text> * A`."""
    doc = libsbml.SBMLDocument(3, 1)
    model = doc.createModel()
    model.setId("m")
    comp = model.createCompartment()
    comp.setId("cell")
    comp.setSize(1.0)
    comp.setConstant(True)
    comp.setSpatialDimensions(3)
    for name, amount in (("A", 10.0), ("B", 0.0)):
        sp = model.createSpecies()
        sp.setId(name)
        sp.setCompartment("cell")
        sp.setInitialAmount(amount)
        sp.setHasOnlySubstanceUnits(True)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    rxn = model.createReaction()
    rxn.setId("r1")
    rxn.setReversible(False)
    rxn.setFast(False)
    sref = rxn.createReactant()
    sref.setSpecies("A")
    sref.setStoichiometry(stoich_a)
    sref.setConstant(True)
    pref = rxn.createProduct()
    pref.setSpecies("B")
    pref.setStoichiometry(1)
    pref.setConstant(True)
    kl = rxn.createKineticLaw()
    kl.setMath(libsbml.readMathMLFromString(
        f'<math xmlns="{MATHML}"><apply><times/>'
        f'<ci> {ci_text} </ci><ci> A </ci></apply></math>'))
    return libsbml.SBMLWriter().writeToString(doc)


def _model_with_law(law_mathml, *, stoich_a=1, extra_species="",
                    extra_params="", modifiers=""):
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="m">
  <listOfCompartments>
   <compartment id="cell" size="1" constant="true" spatialDimensions="3"/>
  </listOfCompartments>
  <listOfSpecies>
   <species id="A" compartment="cell" initialAmount="10"
            hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
   <species id="B" compartment="cell" initialAmount="0"
            hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>
   {extra_species}
  </listOfSpecies>
  <listOfParameters>
   <parameter id="k" value="3" constant="true"/>
   {extra_params}
  </listOfParameters>
  <listOfReactions>
   <reaction id="r1" reversible="false" fast="false">
    <listOfReactants>
     <speciesReference species="A" stoichiometry="{stoich_a}" constant="true"/>
    </listOfReactants>
    <listOfProducts>
     <speciesReference species="B" stoichiometry="1" constant="true"/>
    </listOfProducts>
    {modifiers}
    <kineticLaw>{law_mathml}</kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>"""


def _gene_network():
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0)
    net.add_mass_action(reactants={"M": 1}, rate=0.5)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.2)
    return net


# ===========================================================================
# Bug 1 -- arbitrary code execution reading an untrusted SBML file
# ===========================================================================


def test_bug1_ci_payload_is_rejected_not_executed(tmp_path):
    """A <ci> carrying a Python expression must raise, never execute.

    libsbml renders <ci> content verbatim into the L3 formula string and
    sympy's parse_expr evaluates it, so the old code executed this on
    import. The marker file proves no side effect occurred.
    """
    marker = tmp_path / "PWNED"
    payload = f"__import__('os').system('touch {marker}')"

    with pytest.raises(ValueError) as excinfo:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from_sbml_string(_doc_with_ci(payload))

    assert "undeclared identifier" in str(excinfo.value)
    assert not marker.exists(), "kinetic-law payload was executed"


@pytest.mark.parametrize("payload", [
    "eval('1+1')",
    "().__class__.__bases__",
    "open('/etc/passwd').read()",
    "os.system('id')",
])
def test_bug1_other_code_shaped_identifiers_rejected(payload):
    with pytest.raises(ValueError):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from_sbml_string(_doc_with_ci(payload))


def test_bug1_legitimate_kinetic_laws_still_parse():
    """The AST walk must not break ordinary models."""
    law = (f'<math xmlns="{MATHML}"><apply><times/>'
           f'<ci>k</ci><ci>A</ci></apply></math>')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_sbml_string(_model_with_law(law))
    rxn = net.reactions[0]
    assert rxn.kind == "unimolecular"
    assert rxn.rate_constant == pytest.approx(3.0)
    assert rxn.evaluate(np.array([10, 0])) == pytest.approx(30.0)


def test_bug1_hill_style_law_still_parses():
    """Non-mass-action laws must still import as custom propensities."""
    law = (f'<math xmlns="{MATHML}"><apply><divide/>'
           f'<apply><times/><ci>k</ci><apply><power/><ci>A</ci>'
           f'<cn type="integer">2</cn></apply></apply>'
           f'<apply><plus/><cn type="integer">1</cn>'
           f'<apply><power/><ci>A</ci><cn type="integer">2</cn></apply>'
           f'</apply></apply></math>')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_sbml_string(_model_with_law(law))
    rxn = net.reactions[0]
    assert rxn.kind == "custom"
    # 3*100/(1+100)
    assert rxn.evaluate(np.array([10, 0])) == pytest.approx(300.0 / 101.0)


# ===========================================================================
# Bug 2 -- matplotlib >= 3.9 removed cm.get_cmap
# ===========================================================================


def test_bug2_waterfall_works_on_modern_matplotlib():
    P = np.array([[0.1, 0.5, 0.4],
                  [0.2, 0.4, 0.4],
                  [0.3, 0.3, 0.4]])
    ax = plot_distribution_waterfall(P, [0.0, 1.0, 2.0], x=np.arange(3))
    assert len(ax.get_lines()) == 3


# ===========================================================================
# Bug 3 -- default z-clipping silently flattened the peaks
# ===========================================================================


def test_bug3_curves_are_not_clipped_by_default():
    """Plotted z data must equal the input exactly, peaks included."""
    rng = np.random.default_rng(0)
    P = rng.random((40, 200)) * 1e-3
    P[0, 0] = 1.0                 # delta-like initial slice
    P[20, 100] = 0.36             # the peak a 99th-percentile clip would eat

    ax = plot_distribution_waterfall(P, np.arange(40), x=np.arange(200))
    plotted_max = max(line.get_data_3d()[2].max() for line in ax.get_lines())

    assert plotted_max == pytest.approx(P.max())
    assert ax.get_zlim()[1] >= P.max()

    # Every curve must be reproduced pointwise, not merely in its maximum.
    for k, line in enumerate(ax.get_lines()):
        assert np.allclose(line.get_data_3d()[2], P[k])


def test_bug3_percentile_scaling_is_opt_in_and_does_not_clip_data():
    P = np.full((10, 50), 1e-4)
    P[5, 25] = 0.5
    ax = plot_distribution_waterfall(
        P, np.arange(10), x=np.arange(50), zscale="percentile")
    # The axis is squashed ...
    assert ax.get_zlim()[1] < P.max()
    # ... but the data is still drawn at full height.
    plotted_max = max(line.get_data_3d()[2].max() for line in ax.get_lines())
    assert plotted_max == pytest.approx(P.max())


def test_bug3_sparse_support_is_not_flattened_to_a_sheet():
    """Support much smaller than the grid used to collapse the whole plot."""
    P = np.zeros((20, 2000))
    P[:, 5] = 0.36
    ax = plot_distribution_waterfall(P, np.arange(20), x=np.arange(2000))
    plotted = sum(line.get_data_3d()[2].sum() for line in ax.get_lines())
    assert plotted == pytest.approx(P.sum())


# ===========================================================================
# Bug 4 -- caller-supplied arrays were aliased, not copied
# ===========================================================================


def test_bug4_reaction_arrays_are_copied():
    net = ReactionNetwork(species=list("ABCDE"))
    stoich = np.array([1, -1, 0, 0, 0], dtype=np.int64)
    reactants = np.array([0, 1, 0, 0, 0], dtype=np.int64)
    products = np.array([1, 0, 0, 0, 0], dtype=np.int64)
    delayed = np.array([1, 0, 0, 0, 0], dtype=np.int64)

    rxn = net.add_reaction(
        stoich=stoich, propensity=lambda x: 1.0,
        reactants=reactants, products=products,
        delay=1.0, delayed_stoich=delayed)

    stoich[0] = 99
    reactants[1] = 99
    products[0] = 99
    delayed[0] = 99

    assert rxn.stoich.tolist() == [1, -1, 0, 0, 0]
    assert rxn.reactants.tolist() == [0, 1, 0, 0, 0]
    assert rxn.products.tolist() == [1, 0, 0, 0, 0]
    assert rxn.delayed_stoich.tolist() == [1, 0, 0, 0, 0]


# ===========================================================================
# Bug 5 -- non-integer stoichiometry was truncated to zero
# ===========================================================================


def test_bug5_fractional_stoichiometry_raises():
    net = ReactionNetwork(species=list("ABCDE"))
    with pytest.raises(ValueError, match="Non-integer stoichiometry"):
        net.add_reaction(stoich=np.array([0.5, 0, 0, 0, 0]),
                         propensity=lambda x: 1.0)


def test_bug5_integer_valued_floats_are_still_accepted():
    net = ReactionNetwork(species=list("ABCDE"))
    rxn = net.add_reaction(stoich=np.array([1.0, -1.0, 0.0, 0.0, 0.0]),
                           propensity=lambda x: 1.0)
    assert rxn.stoich.tolist() == [1, -1, 0, 0, 0]
    assert rxn.stoich.dtype == np.int64


# ===========================================================================
# Bug 6 -- add_delayed_reaction dropped all mass-action bookkeeping
# ===========================================================================


def test_bug6_delayed_reaction_records_mass_action_structure():
    net = ReactionNetwork(species=["A", "B"])
    rxn = net.add_delayed_reaction(
        reactants={"A": 2}, products={"B": 1}, rate=4.0, delay=1.0)

    assert rxn.reactants.tolist() == [2, 0]
    assert rxn.products.tolist() == [0, 1]
    assert rxn.rate_constant == pytest.approx(4.0)
    assert rxn.kind == "bimolecular"
    assert rxn.order == 2

    assert net.is_mass_action
    assert net.max_order == 2
    # The structural tools key on this; it used to be an all-zero column.
    assert net.reactant_matrix.tolist() == [[2], [0]]

    # The propensity was already correct and must stay correct: 4*C(6,2)=60.
    assert rxn.evaluate(np.array([6, 0])) == pytest.approx(60.0)
    # Cai (2007) delayed stoichiometry conventions are unchanged.
    assert rxn.stoich.tolist() == [-2, 0]
    assert rxn.delayed_stoich.tolist() == [0, 1]


def test_bug6_non_consuming_delay_records_structure_too():
    net = ReactionNetwork(species=["A", "B"])
    rxn = net.add_delayed_reaction(
        reactants={"A": 1}, products={"B": 1}, rate=2.0, delay=1.0,
        kind="non_consuming")
    assert rxn.reactants.tolist() == [1, 0]
    assert rxn.kind == "unimolecular"
    assert rxn.rate_constant == pytest.approx(2.0)
    assert rxn.stoich.tolist() == [0, 0]
    assert rxn.delayed_stoich.tolist() == [0, 1]


def test_bug6_callable_rate_stays_custom():
    """A callable rate is genuinely unstructured and must not be faked."""
    net = ReactionNetwork(species=["A", "B"])
    rxn = net.add_delayed_reaction(
        reactants={"A": 1}, products={"B": 1},
        rate=lambda x: 1.0, delay=1.0)
    assert rxn.kind == "custom"
    assert rxn.reactants is None
    assert rxn.rate_constant is None


# ===========================================================================
# Bug 7 -- write_sbml emitted invalid SBML for ordinary species names
# ===========================================================================


@pytest.mark.parametrize("names", [
    ["X-1", "Y"],
    ["my species", "B"],
    ["2A", "B"],
])
def test_bug7_invalid_species_ids_raise_instead_of_corrupting(names):
    net = ReactionNetwork(species=names)
    net.add_mass_action(reactants={names[0]: 1}, products={names[1]: 1},
                        rate=1.0)
    with pytest.raises(ValueError, match="not valid SBML identifiers"):
        to_sbml_string(net)


@pytest.mark.parametrize("names,expected", [
    (["X-1", "Y"], ["X_1", "Y"]),
    (["my species", "B"], ["my_species", "B"]),
    (["2A", "B"], ["id_2A", "B"]),
])
def test_bug7_sanitize_ids_produces_a_readable_file(names, expected):
    net = ReactionNetwork(species=names)
    net.add_mass_action(reactants={names[0]: 1}, products={names[1]: 1},
                        rate=1.0)
    xml = to_sbml_string(net, sanitize_ids=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        back = from_sbml_string(xml)
    assert back.species == expected
    # The original name is preserved for the human reader.
    assert 'name="' + names[0] + '"' in xml


def test_bug7_valid_names_are_untouched():
    net = _gene_network()
    xml = to_sbml_string(net)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert from_sbml_string(xml).species == ["M", "P"]


# ===========================================================================
# Bug 8 -- duplicate reaction ids on export
# ===========================================================================


def test_bug8_reaction_ids_are_unique():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=5.0)
    xml = to_sbml_string(net)

    ids = [line.split('id="')[1].split('"')[0]
           for line in xml.splitlines() if "<reaction " in line]
    assert len(ids) == 2
    assert len(set(ids)) == 2, f"duplicate reaction ids: {ids}"

    # And the document is clean by libsbml's own validator.
    doc = libsbml.SBMLReader().readSBMLFromString(xml)
    assert doc.getNumErrors() == 0


def test_bug8_rate_parameters_stay_unique_too():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=5.0)
    xml = to_sbml_string(net)
    pids = [line.split('id="')[1].split('"')[0]
            for line in xml.splitlines() if "<parameter " in line]
    assert len(set(pids)) == len(pids) == 2


# ===========================================================================
# Bug 9 -- stochastic <-> SBML rate mis-scale by nu!
# ===========================================================================


def _dimer_sbml():
    law = (f'<math xmlns="{MATHML}"><apply><times/><ci>k</ci>'
           f'<apply><power/><ci>A</ci><cn type="integer">2</cn></apply>'
           f'</apply></math>')
    return _model_with_law(law, stoich_a=2)


def test_bug9_import_warns_about_the_convention_mismatch():
    with pytest.warns(UserWarning, match="nu!"):
        from_sbml_string(_dimer_sbml())


def test_bug9_convert_applies_the_factorial():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        as_written = from_sbml_string(_dimer_sbml())
        converted = from_sbml_string(_dimer_sbml(),
                                     stochastic_convention="convert")
    assert as_written.reactions[0].rate_constant == pytest.approx(3.0)
    assert converted.reactions[0].rate_constant == pytest.approx(6.0)


def test_bug9_unimolecular_import_is_unaffected_and_silent():
    law = f'<math xmlns="{MATHML}"><apply><times/><ci>k</ci><ci>A</ci></apply></math>'
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        net = from_sbml_string(_model_with_law(law))
    assert net.reactions[0].rate_constant == pytest.approx(3.0)


def test_bug9_stochastic_idiom_keeps_its_structure():
    """k*A*(A-1)/2 must be recognised, not demoted to kind='custom'."""
    law = (f'<math xmlns="{MATHML}"><apply><divide/>'
           f'<apply><times/><ci>k</ci><ci>A</ci>'
           f'<apply><minus/><ci>A</ci><cn type="integer">1</cn></apply>'
           f'</apply><cn type="integer">2</cn></apply></math>')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_sbml_string(_model_with_law(law, stoich_a=2))
    rxn = net.reactions[0]
    assert rxn.kind == "bimolecular"
    assert rxn.reactants.tolist() == [2, 0]
    assert rxn.rate_constant == pytest.approx(3.0)
    # Already in the stochastic convention, so no nu! rescaling: 3*C(10,2).
    assert rxn.evaluate(np.array([10, 0])) == pytest.approx(135.0)


def test_bug9_export_warns_and_convert_rescales():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 2}, products={"B": 1}, rate=6.0)
    with pytest.warns(UserWarning, match="repeated reactant"):
        to_sbml_string(net)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xml = to_sbml_string(net, stochastic_convention="convert")
    assert 'value="3"' in xml or "value=\"3.0\"" in xml


@pytest.mark.parametrize("convention", ["as_written", "convert"])
@pytest.mark.parametrize("level,version", [(2, 4), (3, 1), (3, 2)])
def test_bug9_roundtrip_stays_exact_in_both_conventions(
        convention, level, version):
    """The verified-correct round-trip must survive the new flag."""
    orig = ReactionNetwork(species=["A", "B"])
    orig.add_mass_action(products={"A": 1}, rate=10.0)
    orig.add_mass_action(reactants={"A": 2}, products={"B": 1}, rate=3.0)

    cur = orig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(2):
            xml = to_sbml_string(cur, level=level, version=version,
                                 stochastic_convention=convention)
            cur = from_sbml_string(xml, stochastic_convention=convention)

    assert cur.species == orig.species
    assert np.array_equal(cur.stoichiometry_matrix, orig.stoichiometry_matrix)
    assert np.array_equal(cur.reactant_matrix, orig.reactant_matrix)
    assert np.array_equal(cur.product_matrix, orig.product_matrix)
    assert [r.kind for r in cur.reactions] == [r.kind for r in orig.reactions]
    state = np.array([9, 2])
    assert np.allclose(cur.propensities(state), orig.propensities(state))


# ===========================================================================
# Bug 10 -- compartment symbols crashed at runtime, not read time
# ===========================================================================


def test_bug10_compartment_divided_law_resolves():
    law = (f'<math xmlns="{MATHML}"><apply><divide/>'
           f'<apply><times/><ci>k</ci><ci>A</ci></apply>'
           f'<ci>cell</ci></apply></math>')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_sbml_string(_model_with_law(law))
    rxn = net.reactions[0]
    # With a unit compartment this is plain mass action.
    assert rxn.evaluate(np.array([10, 0])) == pytest.approx(30.0)


def test_bug10_unresolved_symbol_raises_at_read_time():
    law = (f'<math xmlns="{MATHML}"><apply><times/>'
           f'<ci>k</ci><ci>A</ci><ci>ghost</ci></apply></math>')
    with pytest.raises(ValueError, match="ghost"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from_sbml_string(_model_with_law(law))


# ===========================================================================
# Bug 11 -- modifier species were silently dropped
# ===========================================================================


def test_bug11_modifiers_are_read_and_re_emitted():
    law = (f'<math xmlns="{MATHML}"><apply><times/>'
           f'<ci>k</ci><ci>A</ci><ci>E</ci></apply></math>')
    xml_in = _model_with_law(
        law,
        extra_species=('<species id="E" compartment="cell" initialAmount="5"'
                       ' hasOnlySubstanceUnits="true"'
                       ' boundaryCondition="false" constant="false"/>'),
        modifiers=('<listOfModifiers>'
                   '<modifierSpeciesReference species="E"/>'
                   '</listOfModifiers>'),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_sbml_string(xml_in)

    assert net.reactions[0]._sbml_modifiers == ["E"]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        xml_out = to_sbml_string(net)
    assert "listOfModifiers" in xml_out
    assert 'modifierSpeciesReference species="E"' in xml_out

    # And the modifier survives a second round-trip.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert from_sbml_string(xml_out).reactions[0]._sbml_modifiers == ["E"]


# ===========================================================================
# Bug 12 -- importing the package eagerly pulled in matplotlib.pyplot
# ===========================================================================


def test_bug12_visualization_import_does_not_load_pyplot():
    import subprocess
    import sys
    code = (
        "import sys; import cme_toolkit.visualization; "
        "print('matplotlib.pyplot' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False", (
        "importing cme_toolkit.visualization must not import pyplot")


# ===========================================================================
# Bug 13 -- no input validation
# ===========================================================================


def test_bug13_duplicate_species_rejected():
    with pytest.raises(ValueError, match="Duplicate species"):
        ReactionNetwork(species=["A", "A", "B"])


def test_bug13_string_species_rejected():
    with pytest.raises(TypeError, match="not a string"):
        ReactionNetwork(species="AB")


def test_bug13_non_string_species_rejected():
    with pytest.raises(TypeError, match="must be strings"):
        ReactionNetwork(species=["A", 3])


def test_bug13_negative_rate_rejected():
    net = ReactionNetwork(species=["A"])
    with pytest.raises(ValueError, match="non-negative"):
        net.add_mass_action(reactants={"A": 1}, rate=-5.0)


def test_bug13_negative_reactant_coefficient_rejected():
    net = ReactionNetwork(species=["A"])
    with pytest.raises(ValueError, match="non-negative"):
        net.add_mass_action(reactants={"A": -2}, rate=1.0)


def test_bug13_fractional_reactant_coefficient_rejected():
    net = ReactionNetwork(species=["A"])
    with pytest.raises(ValueError, match="must be an integer"):
        net.add_mass_action(reactants={"A": 1.5}, rate=1.0)


def test_bug13_negative_delay_rejected():
    net = ReactionNetwork(species=["A", "B"])
    with pytest.raises(ValueError, match="non-negative"):
        net.add_delayed_reaction(reactants={"A": 1}, products={"B": 1},
                                 rate=1.0, delay=-5.0)


def test_bug13_species_index_survives_post_hoc_append():
    net = ReactionNetwork(species=["A"])
    net.species.append("B")
    assert net.num_species == 2
    assert net.species_idx("B") == 1
    rxn = net.add_mass_action(reactants={"B": 1}, rate=2.0)
    assert rxn.reactants.tolist() == [0, 1]


def test_bug13_valid_construction_still_works():
    net = ReactionNetwork(species=["A", "B"])
    rxn = net.add_mass_action(reactants={"A": 2}, products={"B": 1}, rate=3.0)
    assert rxn.order == 2
    assert rxn.evaluate(np.array([10, 0])) == pytest.approx(135.0)


# ===========================================================================
# Bug 14 -- doc/code mismatches
# ===========================================================================


def test_bug14_binomial_helper_is_renamed_and_correct():
    from cme_toolkit import network as network_mod
    assert not hasattr(network_mod, "_falling_factorial")
    assert network_mod._binomial(10, 2) == pytest.approx(45.0)   # C(10,2)
    assert network_mod._binomial(10, 3) == pytest.approx(120.0)  # C(10,3)
    assert network_mod._binomial(1, 2) == pytest.approx(0.0)


def test_bug14_time_named_species_does_not_collide():
    """A species literally called 'time' must not be mistaken for t."""
    law = (f'<math xmlns="{MATHML}"><apply><times/>'
           f'<ci>k</ci><ci>time</ci></apply></math>')
    xml = _model_with_law(law).replace('<species id="A"', '<species id="time"')
    xml = xml.replace('species="A"', 'species="time"')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_sbml_string(xml)
    assert "time" in net.species
    rxn = net.reactions[0]
    assert not rxn.time_varying
    assert rxn.kind == "unimolecular"


# ===========================================================================
# Bug 15 -- heatmap marginals, log colour, length checks
# ===========================================================================


def test_bug15_marginals_come_from_the_uncropped_joint():
    xs = np.arange(60)
    J = np.exp(-((xs[:, None] - 12) ** 2) / 8.0
               - ((xs[None, :] - 9) ** 2) / 6.0)
    J += 1e-4 * np.exp(-((xs[:, None] - 50) ** 2) / 20.0)
    J /= J.sum()

    res = plot_joint_heatmap(J)
    x_range_lo = int(res["ax_heatmap"].get_ylim()[0] + 0.5)

    # Each displayed bar must equal the true full-row / full-column sum.
    true_row_sums = J.sum(axis=1)
    for i, patch in enumerate(res["ax_right"].patches):
        assert patch.get_width() == pytest.approx(
            true_row_sums[x_range_lo + i], abs=1e-12)


def test_bug15_log_color_on_all_zero_array_does_not_raise():
    res = plot_joint_heatmap(np.zeros((5, 5)), log_color=True)
    assert res["image"] is not None


def test_bug15_waterfall_checks_x_length():
    with pytest.raises(ValueError, match="columns"):
        plot_distribution_waterfall(np.zeros((3, 10)), [0, 1, 2],
                                    x=np.arange(4))


# ===========================================================================
# File-level I/O smoke test (read_sbml / write_sbml on disk)
# ===========================================================================


def test_file_roundtrip_on_disk(tmp_path):
    net = _gene_network()
    path = tmp_path / "gene.xml"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_sbml(net, str(path))
        back = read_sbml(str(path))
    assert back.species == net.species
    assert np.array_equal(back.stoichiometry_matrix, net.stoichiometry_matrix)
    state = np.array([4, 6])
    assert np.allclose(back.propensities(state), net.propensities(state))
