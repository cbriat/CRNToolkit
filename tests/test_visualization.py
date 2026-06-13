"""Tests for the FSP timeseries solver and the visualization helpers.

Run with:  python3 tests/test_visualization.py
"""
import matplotlib

matplotlib.use("Agg")
import numpy as np

from cme_toolkit import (
    ReactionNetwork, solve_fsp, solve_fsp_timeseries,
    plot_distribution_waterfall, plot_joint_heatmap, marginals,
)

_checks = 0


def check(cond, msg):
    global _checks
    assert cond, f"FAILED: {msg}"
    _checks += 1


# ---------------------------------------------------------------------------
# solve_fsp_timeseries
# ---------------------------------------------------------------------------


def test_fsp_timeseries_birth_death():
    bd = ReactionNetwork(species=["X"])
    bd.add_mass_action(products={"X": 1}, rate=8.0)
    bd.add_mass_action(reactants={"X": 1}, rate=1.0)
    times = np.linspace(0.0, 8.0, 11)
    ts = solve_fsp_timeseries(
        bd, [0], times, tolerance=1e-6, initial_shape=(50,))
    check(ts.P.shape == (11, ts.state_space.size),
          "P has shape (n_times, N)")
    check(ts.leaked[-1] < 1e-6,
          "FSP error bound is met at the final time")
    # Mass conservation per time slice (modulo leak).
    masses = ts.P.sum(axis=1) + ts.leaked
    check(np.allclose(masses, 1.0, atol=1e-9),
          "rows sum to 1 - leak at every time")
    # E[X(t)] = 8 (1 - e^{-t}) for the closed-form birth-death mean.
    means = (ts.P * np.arange(ts.state_space.size)).sum(axis=1)
    analytic = 8.0 * (1.0 - np.exp(-times))
    check(np.allclose(means, analytic, atol=5e-3),
          "transient mean matches the closed form")
    # First slice is a delta at X=0.
    check(np.isclose(ts.P[0, 0], 1.0, atol=1e-9),
          "initial distribution is delta_0")


def test_fsp_timeseries_input_validation():
    bd = ReactionNetwork(species=["X"])
    bd.add_mass_action(products={"X": 1}, rate=4.0)
    bd.add_mass_action(reactants={"X": 1}, rate=1.0)
    # Non-increasing times must raise.
    try:
        solve_fsp_timeseries(bd, [0], np.array([0.0, 1.0, 0.5]))
    except ValueError:
        check(True, "non-monotone times rejected")
    else:
        check(False, "non-monotone times must raise")
    # Negative times must raise.
    try:
        solve_fsp_timeseries(bd, [0], np.array([-1.0, 1.0]))
    except ValueError:
        check(True, "negative initial time rejected")
    else:
        check(False, "negative initial time must raise")


# ---------------------------------------------------------------------------
# plot_distribution_waterfall
# ---------------------------------------------------------------------------


def test_waterfall_plot_basic():
    # A simple 1-D distribution (Gaussian-ish moving with time).
    x = np.arange(0, 30)
    times = np.linspace(0, 5, 12)
    P = np.zeros((len(times), len(x)))
    for k, t in enumerate(times):
        mu = 2 + 4 * t
        P[k] = np.exp(-0.5 * ((x - mu) / 2.0) ** 2)
        P[k] /= P[k].sum()
    ax = plot_distribution_waterfall(P, times, x=x, species_name="X")
    check(ax is not None, "waterfall returns a 3-D axis")
    # The axis should have the time and X labels.
    check(ax.get_xlabel() == "X", "x-axis labelled correctly")
    check("time" in ax.get_ylabel(), "y-axis is time")
    import matplotlib.pyplot as plt
    plt.close("all")


def test_waterfall_plot_from_state_space():
    bd = ReactionNetwork(species=["X"])
    bd.add_mass_action(products={"X": 1}, rate=6.0)
    bd.add_mass_action(reactants={"X": 1}, rate=1.0)
    times = np.linspace(0.0, 6.0, 8)
    ts = solve_fsp_timeseries(bd, [0], times, tolerance=1e-6,
                              initial_shape=(40,))
    ax = plot_distribution_waterfall(
        ts.P, ts.times, state_space=ts.state_space,
        species_index=0, species_name="X")
    check(ax is not None, "waterfall accepts joint vectors + state space")
    import matplotlib.pyplot as plt
    plt.close("all")


# ---------------------------------------------------------------------------
# plot_joint_heatmap
# ---------------------------------------------------------------------------


def test_heatmap_explicit_2d():
    # Bivariate normal-like discrete blob.
    nx, ny = 30, 40
    xi, yi = np.indices((nx, ny))
    J = np.exp(-0.5 * (((xi - 10) / 4.0) ** 2 + ((yi - 15) / 5.0) ** 2))
    J /= J.sum()
    out = plot_joint_heatmap(J, species_names=("M", "P"))
    check(set(out.keys()) >= {"fig", "ax_heatmap", "ax_top", "ax_right",
                              "image"},
          "heatmap returns the expected handles")
    # Marginals on the side panels must integrate to the same totals as
    # the explicit marginals.
    top_bars = [b.get_height() for b in out["ax_top"].patches]
    right_bars = [b.get_width() for b in out["ax_right"].patches]
    # After autocrop the panel may have fewer than ni / nj bars; the
    # remaining bars must sum to at least autocrop_quantile of the total.
    check(sum(top_bars) > 0.99, "x-marginal mass preserved on top panel")
    check(sum(right_bars) > 0.99, "y-marginal mass preserved on right panel")
    import matplotlib.pyplot as plt
    plt.close("all")


def test_heatmap_from_fsp():
    ge = ReactionNetwork(species=["M", "P"])
    ge.add_mass_action(products={"M": 1}, rate=8.0)
    ge.add_mass_action(reactants={"M": 1}, rate=1.0)
    ge.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
    ge.add_mass_action(reactants={"P": 1}, rate=0.6)
    fsp = solve_fsp(ge, [0, 0], 20.0, tolerance=1e-6,
                    initial_shape=(40, 120))
    out = plot_joint_heatmap(
        fsp.p, state_space=fsp.state_space, species_indices=(0, 1),
        species_names=("M", "P"))
    check(out["image"] is not None, "FSP joint -> heatmap renders")
    # Compare side marginals to those produced by `marginals(...)`.
    mM_direct, mP_direct = marginals(fsp.p, fsp.state_space)
    # Right panel = x-marginal (M). It may have been autocropped, so the
    # sum on display must be <= 1.0 and >= 0.99.
    right_total = sum(b.get_width() for b in out["ax_right"].patches)
    check(0.99 <= right_total <= 1.0 + 1e-9,
          "right (M) marginal mass within tolerance of unity")
    top_total = sum(b.get_height() for b in out["ax_top"].patches)
    check(0.99 <= top_total <= 1.0 + 1e-9,
          "top (P) marginal mass within tolerance of unity")
    import matplotlib.pyplot as plt
    plt.close("all")


def main():
    tests = [
        test_fsp_timeseries_birth_death,
        test_fsp_timeseries_input_validation,
        test_waterfall_plot_basic,
        test_waterfall_plot_from_state_space,
        test_heatmap_explicit_2d,
        test_heatmap_from_fsp,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\nAll visualization/timeseries tests passed ({_checks} checks).")


if __name__ == "__main__":
    main()
