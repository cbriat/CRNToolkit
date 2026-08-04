"""Foster-Lyapunov ergodicity tests.

Demonstrates the linear Foster-Lyapunov framework of Gupta, Briat &
Khammash (2014) and the uncertainty-aware variants of Briat & Khammash
(2021):

  * unimolecular ergodicity via the LP  A v < 0  (A Hurwitz),
  * the asymptotic first-moment bound  E[<v,X>] <= c1 / c2,
  * sign- and structural-ergodicity,
  * robust ergodicity over a box of uncertain rate constants,
  * a bimolecular network handled through the N_q cone.
"""
import numpy as np

from crn_toolkit import ReactionNetwork
from crn_toolkit.foster_lyapunov import (
    characteristic_matrix, check_ergodicity, check_robust_ergodicity,
    check_interval_ergodicity, check_sign_ergodicity,
    check_structural_ergodicity,
)


def gene_expression():
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0)
    net.add_mass_action(reactants={"M": 1}, rate=0.5)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.2)
    return net


def main():
    ge = gene_expression()
    data = characteristic_matrix(ge)
    print("Characteristic matrix A =")
    print(data.A)
    print("source vector b =", data.b, "\n")

    print(check_ergodicity(ge).summary())
    print()
    print(check_sign_ergodicity(ge).summary())
    print()
    print(check_structural_ergodicity(ge).summary())

    print("\n### Robust ergodicity over uncertain rate constants")

    def factory(p):
        n = ReactionNetwork(species=["M", "P"])
        n.add_mass_action(products={"M": 1}, rate=p["km"])
        n.add_mass_action(reactants={"M": 1}, rate=p["gm"])
        n.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                          rate=4.0)
        n.add_mass_action(reactants={"P": 1}, rate=p["gp"])
        return n

    rr = check_robust_ergodicity(
        factory, {"km": (40, 60), "gm": (0.3, 0.7), "gp": (0.1, 0.3)})
    print(rr.summary())

    print("\n### Bimolecular network via the N_q cone")
    # Enzyme kinetics with substrate supply and product degradation.
    mm = ReactionNetwork(species=["S", "E", "C", "P"])
    mm.add_mass_action(reactants={"S": 1, "E": 1}, products={"C": 1}, rate=1.0)
    mm.add_mass_action(reactants={"C": 1}, products={"S": 1, "E": 1}, rate=1.0)
    mm.add_mass_action(reactants={"C": 1}, products={"E": 1, "P": 1}, rate=2.0)
    mm.add_mass_action(reactants={"P": 1}, rate=0.5)
    mm.add_mass_action(reactants={"S": 1}, rate=0.5)
    print(check_ergodicity(mm, certificate="auto").summary())


if __name__ == "__main__":
    main()
