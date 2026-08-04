"""SBML import / export.

Builds a gene-expression network in Python, writes it to SBML, reads it
back, and verifies that the analysis tools agree on both. Then loads an
SBML file with Hill-repression kinetics (a toggle switch) and shows how
non-mass-action rate laws become custom-propensity reactions that can
still be simulated.

Requires the optional libsbml dependency:
    pip install python-libsbml
or
    pip install crn_toolkit[sbml]
"""
import numpy as np

from crn_toolkit import (
    ReactionNetwork, to_sbml_string, from_sbml_string,
    simulate_deterministic, check_ergodicity,
)


def main():
    # ---- 1. Build, write, read back, verify ---------------------------
    print("### Round-tripping gene expression through SBML")
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0, name="transcription")
    net.add_mass_action(reactants={"M": 1}, rate=0.5, name="mRNA_decay")
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                        rate=4.0, name="translation")
    net.add_mass_action(reactants={"P": 1}, rate=0.2, name="protein_decay")

    xml = to_sbml_string(net, model_id="gene_expression")
    print("\nGenerated SBML (first 700 chars):")
    print(xml[:700], "\n...")
    print(f"(full document is {len(xml)} characters)")

    copy = from_sbml_string(xml)
    print(f"\nspecies:       {copy.species}")
    print(f"rate constants: {[r.rate_constant for r in copy.reactions]}")
    print(f"reaction kinds: {[r.kind for r in copy.reactions]}")

    r_orig = check_ergodicity(net)
    r_copy = check_ergodicity(copy)
    print(f"\nergodic (orig): {r_orig.ergodic}, decay rate "
          f"{r_orig.decay_rate:.6f}")
    print(f"ergodic (copy): {r_copy.ergodic}, decay rate "
          f"{r_copy.decay_rate:.6f}")

    s_orig = simulate_deterministic(net, [0, 0], 100.0).final()
    s_copy = simulate_deterministic(copy, [0, 0], 100.0).final()
    print(f"\nRRE steady state (orig): {np.round(s_orig, 3)}")
    print(f"RRE steady state (copy): {np.round(s_copy, 3)}")

    # ---- 2. Import non-mass-action kinetics ---------------------------
    print("\n### Importing Hill-repression toggle switch from SBML")
    toggle_sbml = """<?xml version="1.0" encoding="UTF-8"?>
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
    toggle = from_sbml_string(toggle_sbml)
    print(f"species: {toggle.species}")
    print(f"reaction kinds: {[r.kind for r in toggle.reactions]}")
    print("Hill propensities (make_A) at sample states:")
    for x in [(0, 0), (0, 8), (0, 16), (5, 5)]:
        v = toggle.reactions[0].evaluate(np.array(x, dtype=float))
        print(f"  make_A @ A={x[0]}, B={x[1]}: {v:.4f}")
    print("(the decay reactions are recognised as unimolecular mass-action; "
          "the Hill productions are custom propensities.)")


if __name__ == "__main__":
    main()
