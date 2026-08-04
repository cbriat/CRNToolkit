"""Transient FSP on a two-stage gene expression model.

The network is

    0 -> M, M -> 0, M -> M + P, P -> 0

with rate constants chosen so that the joint distribution at the chosen
stopping time has both M and P at non-trivial copy numbers and a clear
positive correlation. The full joint p(M, P; t_final) is computed by
``solve_fsp`` and visualised with ``plot_joint_heatmap``, which shows
the heatmap of the joint together with the M- and P-marginals on the
top and right.

The saved figure is ``fsp_gene_expression_joint.png``.
"""
import numpy as np

from crn_toolkit import (
    ReactionNetwork, solve_fsp, plot_joint_heatmap, marginals,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


def main():
    # Rate constants. At steady state E[M] = km/gm, E[P] = km kp / (gm gp).
    km, gm, kp, gp = 8.0, 1.0, 4.0, 0.6
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=km, name="transcription")
    net.add_mass_action(reactants={"M": 1}, rate=gm, name="mRNA decay")
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                        rate=kp, name="translation")
    net.add_mass_action(reactants={"P": 1}, rate=gp, name="protein decay")

    t_final = 30.0
    fsp = solve_fsp(
        net, initial_state=[0, 0], t_final=t_final, tolerance=1e-6,
        initial_shape=(40, 120), verbose=True,
    )
    print(f"\nstate-space shape: {fsp.state_space.shape}")
    print(f"expansions       : {fsp.expansions}")
    print(f"leaked mass      : {fsp.leaked:.3e}")

    mM, mP = marginals(fsp.p, fsp.state_space)
    EM = float((mM * np.arange(len(mM))).sum())
    EP = float((mP * np.arange(len(mP))).sum())
    print(f"\nE[M] = {EM:.3f}  (analytic km/gm = {km/gm:.3f})")
    print(f"E[P] = {EP:.3f}  (analytic km kp/(gm gp) = "
          f"{km*kp/(gm*gp):.3f})")

    try:
        import matplotlib
        matplotlib.use("Agg")
        out = plot_joint_heatmap(
            fsp.p, state_space=fsp.state_space, species_indices=(0, 1),
            species_names=("M", "P"), cmap="magma",
            title=f"Gene expression p(M, P) at t = {t_final}",
        )
        out["fig"].savefig(_OUT / "fsp_gene_expression_joint.png", dpi=130)
        print("\nsaved fsp_gene_expression_joint.png")
    except Exception as e:  # pragma: no cover
        print("(matplotlib not available:", e, ")")


if __name__ == "__main__":
    main()
