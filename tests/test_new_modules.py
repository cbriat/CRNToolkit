"""Tests for the SSA, moments and phase-type modules.

These tests check that each new solver produces statistically correct
results on small problems with analytic expectations.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from crn_toolkit import (
    PhaseType,
    ReactionNetwork,
    augment_with_phase_delays,
    delay_ssa,
    direct_method,
    first_reaction_method,
    modified_next_reaction,
    next_reaction_method,
    solve_moments,
    solve_sfsp,
    tau_leap,
)


def _check(condition, msg):
    if not condition:
        raise AssertionError(msg)
    print(f"  OK  {msg}")


def _section(name):
    print(f"\n=== {name} ===")


# ---------------------------------------------------------------------------
# SSA: birth-death mean and variance
# ---------------------------------------------------------------------------


def test_ssa_birth_death():
    """Empirical mean and variance from SSA match the analytical Poisson."""
    _section("SSA on birth-death (mean = variance = 8)")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)

    n_traj = 1500
    t_grid = np.array([0.0, 5.0, 15.0])
    for name, sim in [
        ("direct_method", direct_method),
        ("first_reaction_method", first_reaction_method),
        ("next_reaction_method", next_reaction_method),
    ]:
        ens = sim(
            net, initial_state=[0], t_final=15.0,
            n_trajectories=n_traj, t_grid=t_grid, seed=42,
        )
        mean = ens.mean()
        var = ens.variance()
        # At t=15, distribution is essentially Poisson(8).
        m, v = float(mean[-1, 0]), float(var[-1, 0])
        _check(abs(m - 8.0) < 0.35,
               f"{name} E[X(15)] = {m:.3f} (expect 8.0)")
        _check(abs(v - 8.0) < 0.8,
               f"{name} Var[X(15)] = {v:.3f} (expect 8.0)")


def test_tau_leap_birth_death():
    _section("Tau-leap on birth-death")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    ens = tau_leap(
        net, initial_state=[0], t_final=15.0,
        tau=0.05, n_trajectories=1000,
        t_grid=np.array([0.0, 15.0]), seed=42,
    )
    m = float(ens.mean()[-1, 0])
    v = float(ens.variance()[-1, 0])
    _check(abs(m - 8.0) < 0.5, f"E[X(15)] = {m:.3f}")
    _check(abs(v - 8.0) < 1.0, f"Var[X(15)] = {v:.3f}")


# ---------------------------------------------------------------------------
# SSA: time-varying propensity via modified NRM
# ---------------------------------------------------------------------------


def test_modified_nrm_time_varying():
    """Periodic birth rate b(t) = 5 + 3 cos(0.5 t).

    For a single-species birth-death with degradation rate d = 1 and
    sinusoidal birth rate b(t) = b0 + a cos(omega t), the time-dependent
    mean obeys dm/dt = b(t) - m and converges to the periodic solution
    m(t) = b0 + a (cos(omega t) + omega sin(omega t)) / (1 + omega^2).
    """
    _section("Modified NRM on a sinusoidal birth-rate")
    omega = 0.5
    b0, amp = 5.0, 3.0
    net = ReactionNetwork(species=["X"])
    net.add_time_varying_reaction(
        stoich={"X": 1},
        propensity=lambda x, t: b0 + amp * np.cos(omega * t),
    )
    net.add_mass_action(reactants={"X": 1}, rate=1.0)

    n_traj = 400
    t_grid = np.linspace(0.0, 30.0, 121)
    ens = modified_next_reaction(
        net, initial_state=[0], t_final=30.0,
        n_trajectories=n_traj, t_grid=t_grid,
        integration_subdivisions=50, seed=7,
    )
    mean_path = ens.mean()[:, 0]
    # Analytical periodic mean (assuming x(0) = b0 in equilibrium; we
    # check on the late-time portion).
    t = t_grid
    expected = b0 + amp * (np.cos(omega * t) + omega * np.sin(omega * t)) \
               / (1.0 + omega ** 2)
    # The transient dies out as e^{-t}, so compare past t = 6.
    mask = t > 6.0
    err = float(np.mean(np.abs(mean_path[mask] - expected[mask])))
    _check(err < 0.6,
           f"mean trajectory error = {err:.3f} (expect modest MC)")


# ---------------------------------------------------------------------------
# Delay SSA: empirical CDF of products matches PH delay
# ---------------------------------------------------------------------------


def test_delay_ssa_phasetype():
    """One trigger event with a PH delay: the firing time of the
    completion product matches the PH CDF empirically."""
    _section("Delay SSA with phase-type delay")
    ph = PhaseType.erlang(shape=3, rate=2.0)
    # Network: A -> B with PH delay. Start with 1 A; trigger rate is
    # large so the trigger essentially fires at t=0, then B appears
    # after a PH delay.
    net = ReactionNetwork(species=["A", "B"])
    net.add_delayed_reaction(
        reactants={"A": 1}, products={"B": 1},
        rate=1000.0,                 # near-immediate trigger
        delay=ph, kind="consuming",
    )
    n_traj = 2000
    t_grid = np.linspace(0.0, 6.0, 61)
    ens = delay_ssa(
        net, initial_state=[1, 0], t_final=6.0,
        n_trajectories=n_traj, t_grid=t_grid, seed=99,
    )
    # Empirical CDF of B = 1 at time t.
    b_seen = ens.states[:, :, 1] >= 1
    emp_cdf = b_seen.mean(axis=0)
    analytic_cdf = ph.cdf(t_grid)
    err = float(np.max(np.abs(emp_cdf - analytic_cdf)))
    _check(err < 0.05,
           f"max |emp CDF - PH CDF| = {err:.3f}")


# ---------------------------------------------------------------------------
# Moment closure: birth-death and gene expression
# ---------------------------------------------------------------------------


def test_moments_birth_death():
    """Birth-death: mean-field gives exact mean, normal closure gives
    exact mean and variance (linear network)."""
    _section("Moment closure on birth-death")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)

    r = solve_moments(net, [0], t_final=15.0, max_order=2,
                      closure="normal")
    m_final = float(r.means()[-1, 0])
    v_final = float(r.variance()[-1, 0])
    _check(abs(m_final - 8.0) < 1e-3,
           f"normal closure E[X(15)] = {m_final:.6f}")
    _check(abs(v_final - 8.0) < 1e-3,
           f"normal closure Var[X(15)] = {v_final:.6f}")

    r_mf = solve_moments(net, [0], t_final=15.0, closure="mean_field")
    m_mf = float(r_mf.means()[-1, 0])
    _check(abs(m_mf - 8.0) < 1e-3,
           f"mean-field E[X(15)] = {m_mf:.6f}")


def test_moments_gene_expression():
    """Two-stage gene expression: normal closure exact for both
    mean and variance because the network is linear."""
    _section("Moment closure on gene expression")
    k_m, g_m, k_p, g_p = 50.0, 0.5, 4.0, 0.2
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=k_m)
    net.add_mass_action(reactants={"M": 1}, rate=g_m)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                        rate=k_p)
    net.add_mass_action(reactants={"P": 1}, rate=g_p)
    r = solve_moments(net, [0, 0], t_final=200.0, max_order=2,
                      closure="normal")
    means = r.means()[-1]
    var = r.variance()[-1]
    _check(abs(means[0] - 100.0) < 1e-2,
           f"E[M] = {means[0]:.4f} (expect 100)")
    _check(abs(means[1] - 2000.0) < 0.1,
           f"E[P] = {means[1]:.4f} (expect 2000)")
    # Var(P) = E[P] * (1 + k_p/(g_m + g_p)).
    expected_var_P = means[1] * (1.0 + k_p / (g_m + g_p))
    _check(abs(var[1] - expected_var_P) < 5.0,
           f"Var[P] = {var[1]:.2f} (expect {expected_var_P:.2f})")


# ---------------------------------------------------------------------------
# Phase-type tests
# ---------------------------------------------------------------------------


def test_phasetype_moments():
    _section("PhaseType: closed forms vs sampling")
    ph = PhaseType.erlang(shape=4, rate=3.0)
    # Erlang(4, 3) mean = 4/3, var = 4/9.
    _check(abs(ph.mean() - 4.0 / 3.0) < 1e-12,
           f"Erlang(4,3) mean = {ph.mean()}")
    _check(abs(ph.variance() - 4.0 / 9.0) < 1e-12,
           f"Erlang(4,3) var = {ph.variance()}")
    # Sample-based check.
    rng = np.random.default_rng(0)
    samples = ph.sample(rng, size=10000)
    _check(abs(samples.mean() - 4.0 / 3.0) < 0.05,
           f"sampled mean = {samples.mean():.4f}")

    # Hyperexponential.
    ph2 = PhaseType.hyperexponential([1.0, 5.0], [0.5, 0.5])
    # Mean = 0.5 * 1 + 0.5 * 0.2 = 0.6.
    _check(abs(ph2.mean() - 0.6) < 1e-12,
           f"H2 mean = {ph2.mean()}")


def test_phasetype_from_moments():
    _section("PhaseType.from_moments")
    ph_low = PhaseType.from_moments(mean=2.0, cv=0.4)  # CV<1 -> Erlang
    _check(abs(ph_low.mean() - 2.0) < 1e-10,
           f"Erlang branch mean = {ph_low.mean()}")
    # CV check should be close to 0.4 (rounded by integer-order Erlang).
    _check(ph_low.cv() <= 0.6,
           f"Erlang branch cv = {ph_low.cv():.3f}")
    ph_hi = PhaseType.from_moments(mean=2.0, cv=1.5)  # CV>1 -> H2
    _check(abs(ph_hi.mean() - 2.0) < 1e-10,
           f"H2 branch mean = {ph_hi.mean()}")
    _check(abs(ph_hi.cv() - 1.5) < 0.05,
           f"H2 branch cv = {ph_hi.cv():.3f}")


def test_phasetype_em_recovery():
    _section("PhaseType.fit_em on hyper-Erlang samples")
    truth = PhaseType.hyper_erlang(
        shapes=[1, 3], rates=[1.0, 3.0], weights=[0.3, 0.7],
    )
    rng = np.random.default_rng(0)
    samples = truth.sample(rng, size=3000)
    fitted = PhaseType.fit_em(
        samples, shapes=[1, 3], max_iter=100, seed=1, verbose=False,
    )
    # The fitted PH should have similar mean and variance.
    _check(abs(fitted.mean() - truth.mean()) / truth.mean() < 0.1,
           f"fit mean = {fitted.mean():.4f} (truth = {truth.mean():.4f})")
    _check(abs(fitted.variance() - truth.variance()) / truth.variance() < 0.2,
           f"fit var  = {fitted.variance():.4f} (truth = {truth.variance():.4f})")


def test_phasetype_to_network():
    """The Briat-Khammash augmentation reproduces the PH distribution
    when simulated on the trigger -> completion pathway."""
    _section("PH-to-network: simulated delay matches PH CDF")
    ph = PhaseType.hyper_erlang(shapes=[2, 3], rates=[1.5, 2.0],
                                weights=[0.4, 0.6])

    # Pre-built network: A -> B with PH delay.
    delayed_net = ReactionNetwork(species=["A", "B"])
    delayed_net.add_delayed_reaction(
        reactants={"A": 1}, products={"B": 1},
        rate=1000.0, delay=ph, kind="consuming",
    )

    # Augmented network: should be a pure (non-delayed) mass-action network.
    aug = augment_with_phase_delays(delayed_net)
    _check(not aug.has_delays,
           f"augmented network is delay-free ({aug.num_reactions} reactions)")
    _check(aug.num_species == 2 + ph.d,
           f"augmented network has {aug.num_species} species (expect {2 + ph.d})")

    # Simulate the augmented network with direct method and check the
    # time-to-B distribution.
    n_traj = 2000
    t_grid = np.linspace(0.0, 6.0, 61)
    x0 = [1] + [0] * (aug.num_species - 1)
    ens = direct_method(
        aug, initial_state=x0, t_final=6.0,
        n_trajectories=n_traj, t_grid=t_grid, seed=11,
    )
    # B is index 1 (output species).
    emp_cdf = (ens.states[:, :, 1] >= 1).mean(axis=0)
    analytic_cdf = ph.cdf(t_grid)
    err = float(np.max(np.abs(emp_cdf - analytic_cdf)))
    _check(err < 0.05,
           f"max |emp - PH CDF| = {err:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    test_ssa_birth_death()
    test_tau_leap_birth_death()
    test_modified_nrm_time_varying()
    test_delay_ssa_phasetype()
    test_moments_birth_death()
    test_moments_gene_expression()
    test_phasetype_moments()
    test_phasetype_from_moments()
    test_phasetype_em_recovery()
    test_phasetype_to_network()
    print("\nAll new-module tests passed.")


if __name__ == "__main__":
    main()
