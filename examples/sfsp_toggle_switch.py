"""Stationary FSP (Gupta, Mikelson & Khammash 2017) on a toggle switch.

The classical two-gene mutual-repression toggle switch has a bimodal
stationary distribution: under stochastic noise the system spends most
of its time near one of two states (high A / low B, or vice versa) with
rare switching between them. We compute the stationary distribution
directly with ``solve_sfsp`` and visualise the joint p(A, B) and its
two marginals with ``plot_joint_heatmap`` -- the two basins are
immediately visible on the heatmap.

The model is

    0 -> A    with Hill repression rate  k_A / (1 + (B/K)^n),
    0 -> B    with Hill repression rate  k_B / (1 + (A/K)^n),
    A -> 0    at rate gamma * A,
    B -> 0    at rate gamma * B.

The saved figure is ``sfsp_toggle_switch_joint.png``.
"""
import numpy as np

from cme_toolkit import (
    ReactionNetwork, solve_sfsp, plot_joint_heatmap, marginals,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


def main():
    k, K, n, gamma = 16.0, 8.0, 3, 1.0
    net = ReactionNetwork(species=["A", "B"])

    # Repression of A by B and vice versa. Custom propensities (not
    # mass-action), so we use add_reaction with explicit stoichiometry.
    def make_birth(rep_idx, k_rate):
        def prop(x):
            return k_rate / (1.0 + (x[rep_idx] / K) ** n)
        return prop

    net.add_reaction(stoich={"A": 1}, propensity=make_birth(1, k),
                     name="produce A")
    net.add_reaction(stoich={"B": 1}, propensity=make_birth(0, k),
                     name="produce B")
    net.add_mass_action(reactants={"A": 1}, rate=gamma, name="A decay")
    net.add_mass_action(reactants={"B": 1}, rate=gamma, name="B decay")

    # Designated state sits in the interior of the support of either
    # basin; (8, 8) is roughly between the two modes, which makes the
    # redirected-mass approximation gentle.
    sfsp = solve_sfsp(
        net, designated_state=[8, 8], tolerance=1e-6,
        initial_shape=(40, 40), verbose=True, expansion_step=8,
    )
    print(f"\nstate-space shape : {sfsp.state_space.shape}")
    print(f"iterations        : {sfsp.iterations}")
    print(f"gamma (r_out beta): {sfsp.gamma:.3e}")
    print(f"r_out             : {sfsp.outflow_rate:.3e}")

    mA, mB = marginals(sfsp.p, sfsp.state_space)
    EA = float((mA * np.arange(len(mA))).sum())
    EB = float((mB * np.arange(len(mB))).sum())
    print(f"\nE[A] = {EA:.3f}   E[B] = {EB:.3f}")
    # Bimodality test: probability mass on the diagonal between the modes.
    states = sfsp.state_space.all_states()
    mid_band = ((np.abs(states[:, 0] - states[:, 1]) <= 2)
                & (states[:, 0] >= 4) & (states[:, 0] <= 12))
    print(f"P(|A - B| <= 2 and 4 <= A <= 12) = "
          f"{float(sfsp.p[mid_band].sum()):.4f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        out = plot_joint_heatmap(
            sfsp.p, state_space=sfsp.state_space, species_indices=(0, 1),
            species_names=("A", "B"), cmap="magma",
            title="Toggle switch: stationary p(A, B) (sFSP)",
        )
        out["fig"].savefig(_OUT / "sfsp_toggle_switch_joint.png", dpi=130)
        print("\nsaved sfsp_toggle_switch_joint.png")
    except Exception as e:  # pragma: no cover
        print("(matplotlib not available:", e, ")")


if __name__ == "__main__":
    main()
