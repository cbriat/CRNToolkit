"""Irreducibility analysis (Gupta & Khammash 2015).

Determines whether the non-negative orthant is the unique irreducible
state-space for a network, or whether conservation laws / absorbing
states force the irreducible state-spaces to be smaller.

Three networks are analysed:
  1. a birth-death process (orthant irreducible),
  2. a gene-expression cascade with a gene-state conservation law
     (irreducible only within conservation classes),
  3. a dimerisation network.
"""
from crn_toolkit import ReactionNetwork
from crn_toolkit.irreducibility import analyze_irreducibility


def birth_death():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")
    return net


def gene_with_conservation():
    # Gene flips between Goff and Gon (gene copy number conserved); the
    # active gene transcribes mRNA, which is translated and degrades.
    net = ReactionNetwork(species=["Goff", "Gon", "M", "P"])
    net.add_mass_action(reactants={"Goff": 1}, products={"Gon": 1}, rate=0.5)
    net.add_mass_action(reactants={"Gon": 1}, products={"Goff": 1}, rate=0.3)
    net.add_mass_action(reactants={"Gon": 1}, products={"Gon": 1, "M": 1},
                        rate=5.0)
    net.add_mass_action(reactants={"M": 1}, rate=1.0)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=2.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.5)
    return net


def dimerisation():
    net = ReactionNetwork(species=["M", "D"])
    net.add_mass_action(products={"M": 1}, rate=10.0)
    net.add_mass_action(reactants={"M": 1}, rate=0.5)
    net.add_mass_action(reactants={"M": 2}, products={"D": 1}, rate=0.1)
    net.add_mass_action(reactants={"D": 1}, products={"M": 2}, rate=0.2)
    net.add_mass_action(reactants={"D": 1}, rate=0.3)
    return net


def main():
    for label, net in [("Birth-death", birth_death()),
                       ("Gene expression with gene conservation",
                        gene_with_conservation()),
                       ("Dimerisation", dimerisation())]:
        print(f"\n### {label}")
        print(analyze_irreducibility(net).summary())


if __name__ == "__main__":
    main()
