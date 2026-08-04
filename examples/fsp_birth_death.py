"""Transient FSP on a birth-death process with a 3-D waterfall plot.

Solves the Chemical Master Equation for the classical birth-death
process

    0 -> X   at rate b,    X -> 0   at rate d * X,

starting from a delta on X = 0, using ``solve_fsp_timeseries`` to obtain
the full distribution p(X; t) at a sequence of times, and visualises the
relaxation toward the Poisson(b/d) stationary distribution with
``plot_distribution_waterfall``.

The Munsky-Khammash error bound is certified at every recorded time and
reported. The saved figure is ``fsp_birth_death_waterfall.png``.
"""
import numpy as np

from crn_toolkit import (
    ReactionNetwork, solve_fsp_timeseries, plot_distribution_waterfall,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


def main():
    b, d = 12.0, 1.0
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=b, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=d, name="death")

    times = np.linspace(0.0, 8.0, 20)
    ts = solve_fsp_timeseries(
        net, initial_state=[0], times=times, tolerance=1e-7,
        initial_shape=(50,), verbose=True,
    )
    print(f"\nstate-space size : {ts.state_space.size}")
    print(f"expansions       : {ts.expansions}")
    print(f"final leaked mass: {ts.leaked[-1]:.3e}")

    # Mean over time. For the birth-death process E[X(t)] = (b/d) (1 - e^{-d t}).
    means = (ts.P * np.arange(ts.state_space.size)).sum(axis=1)
    print("\nE[X(t)] (numerical vs analytic):")
    for k in (0, 5, 10, 15, 19):
        analytic = (b / d) * (1.0 - np.exp(-d * ts.times[k]))
        print(f"  t={ts.times[k]:5.2f}  numerical={means[k]:7.4f}  "
              f"analytic={analytic:7.4f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        ax = plot_distribution_waterfall(
            ts.P, ts.times,
            state_space=ts.state_space, species_index=0,
            species_name="X", cmap="viridis",
            title=f"FSP: p(X; t) for 0 <-> X with b={b}, d={d}",
            xlim=(0, 30),
        )
        ax.figure.savefig(_OUT / "fsp_birth_death_waterfall.png", dpi=130)
        print("\nsaved fsp_birth_death_waterfall.png")
    except Exception as e:  # pragma: no cover
        print("(matplotlib not available:", e, ")")


if __name__ == "__main__":
    main()
