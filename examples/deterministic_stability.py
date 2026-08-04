"""Deterministic reaction-network analysis.

Integrates the deterministic reaction-rate equation, finds steady states,
and certifies their stability via the Jacobian spectrum and a quadratic
Lyapunov function. The Schlogl model illustrates deterministic
bistability: two stable steady states separated by an unstable one. A
phase-line plot is saved to ``deterministic_stability.png``.
"""
import numpy as np

from cme_toolkit import ReactionNetwork
from cme_toolkit.deterministic import (
    simulate_deterministic, steady_states, local_stability,
    lyapunov_stability, rre_rhs,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


def gene_expression():
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0)
    net.add_mass_action(reactants={"M": 1}, rate=0.5)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.2)
    return net


def schlogl():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 2}, products={"X": 3}, rate=0.18)
    net.add_mass_action(reactants={"X": 3}, products={"X": 2}, rate=2.5e-4)
    net.add_mass_action(products={"X": 1}, rate=2200.0)
    net.add_mass_action(reactants={"X": 1}, rate=37.5)
    return net


def main():
    print("### Gene expression: monostable steady state")
    ge = gene_expression()
    traj = simulate_deterministic(ge, [0, 0], 120.0)
    print("  final state:", np.round(traj.final(), 3))
    for s in steady_states(ge, x0_list=[[0, 0]], n_random=3, seed=0):
        print("  steady state:", np.round(s.x, 3), " stable:", s.stable)
    print(" ", lyapunov_stability(ge, [100, 2000]).summary().replace("\n",
                                                                     "\n  "))

    print("\n### Schlogl model: deterministic bistability")
    sch = schlogl()
    states = sorted(steady_states(sch, n_random=60, scale=600, seed=1),
                    key=lambda r: r.x[0])
    for s in states:
        kind = "stable" if s.stable else "unstable"
        print(f"  X* = {float(s.x[0]):7.2f}  ({kind})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        xs = np.linspace(0, 600, 800)
        fx = np.array([rre_rhs(sch, [x])[0] for x in xs])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.axhline(0, color="0.6", lw=0.8)
        ax.plot(xs, fx, color="#2b6cb0", lw=1.8)
        for s in states:
            xstar = float(s.x[0])
            ax.plot(xstar, 0, "o", ms=9,
                    color="#2f855a" if s.stable else "#c53030",
                    label=("stable" if s.stable else "unstable"))
        ax.set_xlabel("X")
        ax.set_ylabel("dX/dt")
        ax.set_title("Schlogl model phase line (deterministic bistability)")
        handles, labels = ax.get_legend_handles_labels()
        seen = dict(zip(labels, handles))
        ax.legend(seen.values(), seen.keys())
        fig.tight_layout()
        fig.savefig(_OUT / "deterministic_stability.png", dpi=130)
        print("\n  saved deterministic_stability.png")
    except Exception as e:  # pragma: no cover
        print("  (matplotlib not available:", e, ")")


if __name__ == "__main__":
    main()
