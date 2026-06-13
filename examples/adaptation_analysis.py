"""Adaptation analysis: deficiency, ACR, and maxRPA.

Walks through three canonical networks:

  1. Birth-death `0 <-> X`: deficiency 0, weakly reversible. No
     non-trivial adaptation property.

  2. Shinar-Feinberg canonical `A + B -> 2B, B -> A`: deficiency 1,
     two non-terminal complexes (`A + B` and `B`) differ only in
     species A, so A is ACR with value `q = k2 / k1` (Shinar &
     Feinberg 2010). A Cappelletti-Gupta-Khammash linear integrator is
     constructed for the ACR species.

  3. Antithetic integral feedback controller (Briat, Gupta, Khammash
     2016 / Gupta-Khammash 2022 Fig 1A): both stochastic and
     deterministic maxRPA in species X1. The Gupta-Khammash integrator
     is `F(x) = (1/theta_2) * (X2 - X3)`, recovered from the
     stoichiometric matrix by solving `q^T S = (kappa, -1, 0, ..., 0)`.
"""
from cme_toolkit import ReactionNetwork, analyze_adaptation


def birth_death():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")
    return net


def shinar_feinberg_canonical():
    """Canonical ACR example: A + B -> 2B, B -> A."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2},
                        rate=2.0, name="k1")
    net.add_mass_action(reactants={"B": 1}, products={"A": 1},
                        rate=3.0, name="k2")
    return net


def aif_controller():
    """Antithetic integral feedback controller (Gupta-Khammash 2022 Fig 1A)."""
    net = ReactionNetwork(species=["X1", "X2", "X3", "X4"])
    net.add_mass_action(products={"X2": 1}, rate=1.0, name="theta_1")
    net.add_mass_action(reactants={"X1": 1}, products={"X1": 1, "X3": 1},
                        rate=2.0, name="theta_2")
    net.add_mass_action(reactants={"X2": 1}, products={"X2": 1, "X4": 1},
                        rate=3.0, name="theta_3")
    net.add_mass_action(reactants={"X4": 1}, rate=4.0, name="theta_4")
    net.add_mass_action(reactants={"X4": 1}, products={"X4": 1, "X1": 1},
                        rate=5.0, name="theta_5")
    net.add_mass_action(reactants={"X1": 1}, rate=6.0, name="theta_6")
    net.add_mass_action(reactants={"X2": 1, "X3": 1}, rate=7.0,
                        name="theta_7")
    return net


def main():
    print("=" * 70)
    print("BIRTH-DEATH: 0 -> X (rate 8),  X -> 0 (rate 1)")
    print("=" * 70)
    res = analyze_adaptation(birth_death(), output_species="X")
    print(res.structure.summary())
    print(f"\nstrongest property: {res.strongest_property}")

    print("\n" + "=" * 70)
    print("SHINAR-FEINBERG: A + B -> 2B,  B -> A")
    print("=" * 70)
    res = analyze_adaptation(shinar_feinberg_canonical(), output_species="A")
    print(res.structure.summary())
    print()
    print(res.acr.summary())
    if res.acr_integrator is not None:
        print()
        print(res.acr_integrator.summary())
    print(f"\nstrongest property: {res.strongest_property}")

    print("\n" + "=" * 70)
    print("ANTITHETIC INTEGRAL FEEDBACK (AIF) CONTROLLER")
    print("=" * 70)
    res = analyze_adaptation(aif_controller(), output_species="X1")
    print(res.structure.summary())
    print()
    print(res.rpa_stochastic.summary())
    if res.rpa_integrator_stochastic is not None:
        print()
        print(res.rpa_integrator_stochastic.summary())
    print(f"\nstrongest property: {res.strongest_property}")


if __name__ == "__main__":
    main()
