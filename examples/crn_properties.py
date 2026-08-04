"""CRN structural and algebraic properties.

Demonstrates the deficiency_report audit and the reaction-graph plot
on three networks chosen to exercise the distinctions:

  1. Birth-death `0 <-> X`: weakly reversible, reversible, complex-
     balanced (Horn-Jackson), detailed-balanced (Wegscheider trivial).

  2. 3-cycle `X -> Y -> Z -> X`: weakly reversible but NOT reversible
     (one-way arrows). Complex-balanced via Horn-Jackson DZT, but NOT
     detailed-balanced (no reverses, so detailed balance is impossible).
     Endotactic.

  3. Shinar-Feinberg canonical `A + B -> 2B, B -> A`: deficiency 1,
     not weakly reversible. The algebraic complex-balance test on
     ker(A_kappa) correctly reports False. ACR holds in species A
     (Shinar & Feinberg 2010) but complex balance does not.

  4. Reversible 4-cycle with broken Wegscheider conditions: weakly
     reversible AND reversible AND complex-balanced (still WR with
     deficiency 0), but NOT detailed-balanced because the rate-constant
     product around the fundamental cycle is wrong.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cme_toolkit import (
    ReactionNetwork, deficiency_report, plot_reaction_graph,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


def birth_death():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=5.0, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=2.0, name="death")
    return net


def three_cycle():
    net = ReactionNetwork(species=["X", "Y", "Z"])
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=1.0)
    net.add_mass_action(reactants={"Y": 1}, products={"Z": 1}, rate=1.0)
    net.add_mass_action(reactants={"Z": 1}, products={"X": 1}, rate=1.0)
    return net


def sf_canonical():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2},
                        rate=2.0, name="k1")
    net.add_mass_action(reactants={"B": 1}, products={"A": 1},
                        rate=3.0, name="k2")
    return net


def reversible_wegscheider_violation():
    """Reversible 4-cycle whose rate constants violate Wegscheider
    around the cycle X -> Y -> Z -> W -> X."""
    net = ReactionNetwork(species=["X", "Y", "Z", "W"])
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=2.0)
    net.add_mass_action(reactants={"Y": 1}, products={"X": 1}, rate=1.0)
    net.add_mass_action(reactants={"Y": 1}, products={"Z": 1}, rate=3.0)
    net.add_mass_action(reactants={"Z": 1}, products={"Y": 1}, rate=1.0)
    net.add_mass_action(reactants={"X": 1}, products={"W": 1}, rate=3.0)
    net.add_mass_action(reactants={"W": 1}, products={"X": 1}, rate=1.0)
    # Wegscheider would require k(W->Z) = 1/2; we use 5.0 instead.
    net.add_mass_action(reactants={"W": 1}, products={"Z": 1}, rate=5.0)
    net.add_mass_action(reactants={"Z": 1}, products={"W": 1}, rate=1.0)
    return net


def main():
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    cases = [
        ("Birth-death", birth_death(), "scc"),
        ("3-cycle", three_cycle(), "linkage"),
        ("Shinar-Feinberg", sf_canonical(), "linkage"),
        ("Wegscheider violation", reversible_wegscheider_violation(), "scc"),
    ]
    for ax, (name, net, mode) in zip(axes.ravel(), cases):
        print("=" * 60)
        print(name)
        print("=" * 60)
        report = deficiency_report(net)
        print(report.summary())
        print()
        plot_reaction_graph(net, ax=ax, colour_by=mode, title=name)
    fig.tight_layout()
    fig.savefig(_OUT / "crn_properties_overview.png", dpi=140)
    print("\nsaved crn_properties_overview.png")


if __name__ == "__main__":
    main()
