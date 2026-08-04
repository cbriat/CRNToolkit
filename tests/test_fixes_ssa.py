"""Regression tests for confirmed correctness bugs in the SSA, moment
closure and phase-type modules.

Each test pins a bug that was reproduced numerically before the fix. The
stochastic tests use fixed seeds and tolerances stated in units of the
Monte Carlo standard error, with the pre-fix value noted so the margin
against a regression is explicit.
"""
import numpy as np
import pytest

from cme_toolkit.network import ReactionNetwork
from cme_toolkit.moments import (
    MomentSystem,
    solve_moments,
    _bell_polynomial,
    _cumulant_closed_moment,
    _dm_exponents,
    _joint_cumulants,
    _normal_raw_moment,
)
from cme_toolkit.phasetype import PhaseType, augment_with_phase_delays
from cme_toolkit.ssa import (
    _dependency_graph,
    delay_ssa,
    direct_method,
    modified_next_reaction,
    next_reaction_method,
    tau_leap,
)


# ---------------------------------------------------------------------------
# Bug 1: mass-action propensity reconstruction was off by nu!
# ---------------------------------------------------------------------------


def test_dimerization_moment_rhs_matches_hand_derivation():
    """0 -> X (k=10), 2X -> 0 (k=1).

    w_2(x) = C(x, 2) = (x^2 - x) / 2 and the stoichiometry is -2, so

        dE[X]/dt = 10 - 2 * E[(X^2 - X) / 2] = 10 - mu_2 + mu_1.

    The old reconstruction multiplied by nu! *and* divided the falling
    factorial by nu!, yielding 10 - 2 mu_2 + 2 mu_1.
    """
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=10.0)
    net.add_mass_action(reactants={"X": 2}, products={}, rate=1.0)
    sys_ = MomentSystem(network=net, max_order=2, closure="normal")
    row = sys_._rhs_rows[0]
    assert row[(0,)] == pytest.approx(10.0)
    assert row[(2,)] == pytest.approx(-1.0)
    assert row[(1,)] == pytest.approx(1.0)


def test_dimerization_moment_rhs_is_species_order_invariant():
    """The bug only hit the factor carrying the rate constant, which sits
    at species index 0, so padding the network with an inert species in
    front used to change the coefficients."""
    net = ReactionNetwork(species=["A", "X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=10.0)
    net.add_mass_action(reactants={"X": 2}, products={}, rate=1.0)
    sys_ = MomentSystem(network=net, max_order=2, closure="normal")
    row = sys_._rhs_rows[sys_._index_of[(0, 1)]]
    assert row[(0, 0)] == pytest.approx(10.0)
    assert row[(0, 2)] == pytest.approx(-1.0)
    assert row[(0, 1)] == pytest.approx(1.0)


def test_dimerization_closure_tracks_ssa():
    """Closure mean must land near the SSA truth, not 30% below it."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=10.0)
    net.add_mass_action(reactants={"X": 2}, products={}, rate=1.0)
    res = solve_moments(net, [0], 5.0, max_order=2, closure="normal")
    closure_mean = float(res.means()[-1][0])

    n = 4000
    ens = direct_method(net, [0], 5.0, n_trajectories=n,
                        t_grid=np.array([0.0, 5.0]), seed=1)
    truth = float(ens.mean()[-1][0])
    se = float(ens.std()[-1][0]) / np.sqrt(n)
    assert se < 0.05
    # Normal closure on a bimolecular loss term carries a real O(few %)
    # error; the pre-fix value was 2.269, i.e. 32% low.
    assert closure_mean == pytest.approx(truth, rel=0.05)


# ---------------------------------------------------------------------------
# Bug 2: Gibson-Bruck dependency graph missed reactions of order >= 6
# ---------------------------------------------------------------------------


def test_dependency_graph_sees_high_order_reactants():
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=20.0)
    net.add_mass_action(reactants={"X": 6}, products={"Y": 1}, rate=0.05)
    dep = _dependency_graph(net)
    # Firing the birth reaction changes X, which the order-6 channel
    # consumes, so channel 1 must be re-sampled after channel 0 fires.
    assert 1 in dep[0]


def test_next_reaction_matches_direct_on_order_six_channel():
    """Pre-fix the order-6 channel never fired: E[Y] was exactly 0 and
    E[X] ran away to ~200."""
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=20.0)
    net.add_mass_action(reactants={"X": 6}, products={"Y": 1}, rate=0.05)
    n = 1500
    grid = np.array([0.0, 10.0])
    a = direct_method(net, [0, 0], 10.0, n_trajectories=n, t_grid=grid, seed=2)
    b = next_reaction_method(net, [0, 0], 10.0, n_trajectories=n,
                             t_grid=grid, seed=3)
    for k in range(2):
        ma, mb = float(a.mean()[-1][k]), float(b.mean()[-1][k])
        se = np.sqrt(
            (float(a.std()[-1][k]) ** 2 + float(b.std()[-1][k]) ** 2) / n
        )
        assert abs(ma - mb) < 4.0 * se, (k, ma, mb, se)
    assert float(b.mean()[-1][1]) > 1.0  # Y actually gets produced


# ---------------------------------------------------------------------------
# Bug 3: mean_field silently dropped non-mass-action reactions
# ---------------------------------------------------------------------------


def test_mean_field_keeps_custom_propensity_reactions():
    """Custom birth at rate 10 plus mass-action death at rate 1 has the
    deterministic steady state 10. Pre-fix the reaction vanished from the
    ODE and the mean stayed at 0."""
    net = ReactionNetwork(species=["X"])
    net.add_reaction(stoich={"X": 1}, propensity=lambda x: 10.0, name="birth")
    net.add_mass_action(reactants={"X": 1}, products={}, rate=1.0)
    res = solve_moments(net, [0], 20.0, closure="mean_field")
    assert float(res.means()[-1][0]) == pytest.approx(10.0, abs=1e-3)


def test_non_mean_field_closure_still_rejects_custom_propensities():
    net = ReactionNetwork(species=["X"])
    net.add_reaction(stoich={"X": 1}, propensity=lambda x: 10.0, name="birth")
    with pytest.raises(ValueError, match="mass-action"):
        MomentSystem(network=net, max_order=2, closure="normal")


# ---------------------------------------------------------------------------
# Bug 4: reactions of order >= 6 dropped from the moment hierarchy
# ---------------------------------------------------------------------------


def test_order_six_reaction_present_in_moment_hierarchy():
    """0 -> X (k=100), 6X -> 0 (k=1). The degradation contributes
    -6 * C(x, 6) to dE[X]/dt; at x = 10 that is -6 * 210 = -1260, so the
    whole rhs is -1160. Pre-fix the rhs was the constant 100."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=100.0)
    net.add_mass_action(reactants={"X": 6}, products={}, rate=1.0)
    sys_ = MomentSystem(network=net, max_order=1, closure="mean_field")
    row = sys_._rhs_rows[0]
    value = sum(c * 10.0 ** a[0] for a, c in row.items())
    assert value == pytest.approx(100.0 - 6 * 210.0)
    # And the leading coefficient must be -6/6! rather than absent.
    assert row[(6,)] == pytest.approx(-6.0 / 720.0)


def test_moment_propensity_matches_network_propensity():
    """The symbolic propensity must reproduce network.propensities()
    exactly on a mixed-order multi-species network."""
    import sympy as sp

    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={}, products={"A": 1}, rate=3.0)
    net.add_mass_action(reactants={"A": 2, "B": 1}, products={}, rate=0.7)
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.5)
    sys_ = MomentSystem(network=net, max_order=2, closure="normal")
    # Rebuild the symbolic propensities the same way _build does and
    # compare them to the numeric ones on a grid of states.
    X = sp.symbols(["X0", "X1"])
    for x0 in range(5):
        for x1 in range(5):
            x = np.array([x0, x1])
            numeric = net.propensities(x)
            for r, rxn in enumerate(net.reactions):
                expr = sp.Float(float(rxn.rate_constant))
                for k in range(2):
                    nu = int(rxn.reactants[k])
                    for j in range(nu):
                        expr = expr * (X[k] - j)
                    if nu > 1:
                        expr = expr / sp.factorial(nu)
                sym = float(expr.subs({X[0]: x0, X[1]: x1}))
                assert sym == pytest.approx(numeric[r])


# ---------------------------------------------------------------------------
# Bug 5: to_reaction_network added a spurious Exp(1) holding time
# ---------------------------------------------------------------------------


def test_to_reaction_network_absorption_time_is_ph():
    """Erlang(2, 1) has mean 2. With a unit-rate trigger the absorption
    time was Exp(1) + PH, giving an empirical mean near 3."""
    ph = PhaseType.erlang(2, 1.0)
    net = ph.to_reaction_network()
    out = net.species_idx("output")
    seeds = np.random.default_rng(0).integers(1 << 30, size=2000)
    hits = []
    for s in seeds:
        traj = direct_method(net, [1, 0, 0, 0], 60.0, seed=int(s))
        arrived = traj.states[:, out] > 0
        assert arrived.any(), "output never produced within the horizon"
        hits.append(float(traj.times[int(np.argmax(arrived))]))
    hits = np.asarray(hits)
    mean, se = hits.mean(), hits.std(ddof=1) / np.sqrt(len(hits))
    assert se < 0.05
    assert abs(mean - ph.mean()) < 4.0 * se, (mean, se)


# ---------------------------------------------------------------------------
# Bug 6: augment_with_phase_delays lost the PH defect
# ---------------------------------------------------------------------------


def test_augment_preserves_ph_defect():
    """PH with alpha.sum() = 0.6 used as a non-consuming delay on
    0 -> X (k=5) with X -> 0 (k=1). The steady state is 5 regardless of
    the delay; pre-fix the augmented network gave 0.6 * 5 = 3."""
    ph = PhaseType(H=[[-1.0]], alpha=[0.6])
    assert ph.defect == pytest.approx(0.4)
    net = ReactionNetwork(species=["X"])
    net.add_delayed_reaction(reactants={}, products={"X": 1}, rate=5.0,
                             delay=ph, kind="non_consuming")
    net.add_mass_action(reactants={"X": 1}, products={}, rate=1.0)

    n = 4000
    grid = np.array([0.0, 20.0])
    exact = delay_ssa(net, [0], 20.0, n_trajectories=n, t_grid=grid, seed=11)
    aug = augment_with_phase_delays(net)
    approx = direct_method(aug, [0, 0], 20.0, n_trajectories=n,
                           t_grid=grid, seed=12)
    ma, mb = float(exact.mean()[-1][0]), float(approx.mean()[-1][0])
    se = np.sqrt(
        (float(exact.std()[-1][0]) ** 2 + float(approx.std()[-1][0]) ** 2) / n
    )
    assert se < 0.06
    assert abs(ma - mb) < 4.0 * se, (ma, mb, se)


def test_augment_no_defect_unchanged():
    """A proper PH (alpha.sum() == 1) must not gain a zero-delay trigger."""
    ph = PhaseType.erlang(3, 3.0)
    net = ReactionNetwork(species=["X"])
    net.add_delayed_reaction(reactants={}, products={"X": 1}, rate=2.0,
                             delay=ph, kind="non_consuming")
    aug = augment_with_phase_delays(net)
    assert not any("zero delay" in r.name for r in aug.reactions)


# ---------------------------------------------------------------------------
# Bug 7: adaptive tau-leaping was orders of magnitude slower than exact SSA
# ---------------------------------------------------------------------------


def test_adaptive_tau_leap_not_slower_than_exact_ssa():
    """Birth-death (k=5, g=1) to T=20. Pre-fix the selector returned
    tau ~ 1.8e-4 at x = 0 and the run took 20762 leaps against 189 exact
    events."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=5.0)
    net.add_mass_action(reactants={"X": 1}, products={}, rate=1.0)
    leaps = tau_leap(net, [0], 20.0, adaptive=True, seed=3).n_steps
    events = direct_method(net, [0], 20.0, seed=3).n_steps
    assert leaps < 5 * events, (leaps, events)


def test_adaptive_tau_leap_accuracy_preserved():
    """The step selector change must not degrade accuracy: the stationary
    mean of the birth-death process is 5."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=5.0)
    net.add_mass_action(reactants={"X": 1}, products={}, rate=1.0)
    n = 2000
    ens = tau_leap(net, [0], 20.0, adaptive=True, epsilon=0.03,
                   n_trajectories=n, t_grid=np.array([0.0, 20.0]), seed=13)
    m = float(ens.mean()[-1][0])
    se = float(ens.std()[-1][0]) / np.sqrt(n)
    assert abs(m - 5.0) < 4.0 * se + 0.1, (m, se)


def test_fixed_tau_leap_step_recovers_after_rejection():
    """A rejection used to halve cur_tau permanently. After a run that
    forces rejections the nominal step must still be honoured, which we
    detect by requiring the number of leaps to stay near t_final / tau."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 1}, products={}, rate=5.0)
    traj = tau_leap(net, [3], 10.0, tau=0.5, adaptive=False, seed=17)
    # 10 / 0.5 = 20 nominal leaps; permanent halving produced hundreds.
    assert traj.n_steps <= 30, traj.n_steps


# ---------------------------------------------------------------------------
# Bug 8: from_moments did not match the second moment for cv^2 < 1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mean, variance",
    [(1.0, 0.4), (2.0, 2.8), (1.0, 0.5), (1.0, 1.0), (3.0, 0.1),
     (0.5, 0.2), (2.0, 0.9)],
)
def test_from_moments_matches_both_moments(mean, variance):
    ph = PhaseType.from_moments(mean, variance)
    assert ph.mean() == pytest.approx(mean, rel=1e-9)
    assert ph.variance() == pytest.approx(variance, rel=1e-9)


def test_from_moments_low_cv_sampling_agrees():
    """Sanity-check the new mixture by sampling it."""
    ph = PhaseType.from_moments(1.0, 0.4)
    s = ph.sample(np.random.default_rng(5), size=40000)
    se = s.std(ddof=1) / np.sqrt(len(s))
    assert abs(s.mean() - 1.0) < 4.0 * se


# ---------------------------------------------------------------------------
# Bug 9: MNRM quadrature resolution was tied to the horizon
# ---------------------------------------------------------------------------


def test_mnrm_time_varying_bias_independent_of_horizon():
    """Pure birth with w(t) = 5 (1 + sin(2 pi t)); E[N(T)] = 5T exactly.

    Pre-fix, T = 20 was fine (10 grid points per period) but T = 100 gave
    512.9 +/- 0.8 against the exact 500 -- a 2.6% aliasing bias.
    """
    net = ReactionNetwork(species=["N"])
    net.add_time_varying_reaction(
        stoich={"N": 1},
        propensity=lambda x, t: 5.0 * (1.0 + np.sin(2.0 * np.pi * t)),
    )
    for T in (20.0, 100.0):
        n = 400
        ens = modified_next_reaction(
            net, [0], T, n_trajectories=n, t_grid=np.array([0.0, T]), seed=4,
        )
        m = float(ens.mean()[-1][0])
        se = float(ens.std()[-1][0]) / np.sqrt(n)
        assert abs(m - 5.0 * T) < 4.0 * se, (T, m, se)


def test_mnrm_autonomous_matches_direct():
    """Autonomous channels take the exact closed-form path."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=5.0)
    net.add_mass_action(reactants={"X": 1}, products={}, rate=1.0)
    n = 2000
    grid = np.array([0.0, 10.0])
    a = direct_method(net, [0], 10.0, n_trajectories=n, t_grid=grid, seed=21)
    b = modified_next_reaction(net, [0], 10.0, n_trajectories=n,
                               t_grid=grid, seed=22)
    ma, mb = float(a.mean()[-1][0]), float(b.mean()[-1][0])
    se = np.sqrt(
        (float(a.std()[-1][0]) ** 2 + float(b.std()[-1][0]) ** 2) / n
    )
    assert abs(ma - mb) < 4.0 * se, (ma, mb, se)


# ---------------------------------------------------------------------------
# Bug 10: lower-severity items
# ---------------------------------------------------------------------------


def test_derivative_matching_uses_tracked_moments():
    """The Singh-Hespanha exponents for |alpha| = 3 with N = 2 are
    (-3, +3); with N = 3 and |alpha| = 4 they are (4, -6, 4). The old
    alias delegated to the lognormal closure and never saw mu_3."""
    assert dict(_dm_exponents((3,), 2)) == pytest.approx({(1,): -3.0, (2,): 3.0})
    assert dict(_dm_exponents((4,), 3)) == pytest.approx(
        {(1,): 4.0, (2,): -6.0, (3,): 4.0}
    )


def test_derivative_matching_exact_on_lognormal():
    """The closure is by construction exact for lognormal moments."""
    m, s = 0.3, 0.7
    mu = [np.exp(k * m + 0.5 * k ** 2 * s ** 2) for k in range(1, 5)]
    from cme_toolkit.moments import _derivative_matching_raw_moment

    index_of = {(1,): 0, (2,): 1, (3,): 2}
    vec = np.array(mu[:3])
    got = _derivative_matching_raw_moment(
        (4,), vec, index_of, 3, np.array([mu[0]]),
        np.array([[mu[1] - mu[0] ** 2]]),
    )
    assert got == pytest.approx(mu[3], rel=1e-10)


def test_normal_closure_uses_third_moment():
    """Poisson(5) inputs with max_order = 3: the kappa_4 = 0 closure gives
    E[X^4] = 1550 (true 1555). Assuming full Gaussianity discards mu_3 and
    gives 1450, short by exactly 4 kappa_3 kappa_1 = 100."""
    index_of = {(1,): 0, (2,): 1, (3,): 2}
    vec = np.array([_bell_polynomial(k, 5.0) for k in (1, 2, 3)])
    kappa = _joint_cumulants(index_of, vec, 1, 3)
    assert kappa[(1,)] == pytest.approx(5.0)
    assert kappa[(2,)] == pytest.approx(5.0)
    assert kappa[(3,)] == pytest.approx(5.0)
    assert _cumulant_closed_moment((4,), kappa, 3) == pytest.approx(1550.0)


def test_cumulant_closure_reduces_to_isserlis_at_order_two():
    """The order-2 truncation must reproduce the verified Gaussian path
    exactly, in one and in several dimensions."""
    kappa = _joint_cumulants({(1,): 0, (2,): 1}, np.array([3.0, 11.0]), 1, 2)
    assert _cumulant_closed_moment((4,), kappa, 2) == pytest.approx(
        _normal_raw_moment((4,), np.array([3.0]), np.array([[2.0]]))
    )
    index_of = {(1, 0): 0, (0, 1): 1, (2, 0): 2, (1, 1): 3, (0, 2): 4}
    vec = np.array([2.0, 3.0, 5.0, 7.0, 10.0])
    kappa2 = _joint_cumulants(index_of, vec, 2, 2)
    means = np.array([2.0, 3.0])
    cov = np.array([[5.0 - 4.0, 7.0 - 6.0], [7.0 - 6.0, 10.0 - 9.0]])
    for alpha in [(2, 1), (3, 0), (2, 2)]:
        assert _cumulant_closed_moment(alpha, kappa2, 2) == pytest.approx(
            _normal_raw_moment(alpha, means, cov)
        )


def test_normal_closure_order_three_solves():
    """End-to-end: max_order=3 must run and stay close to the SSA mean."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=10.0)
    net.add_mass_action(reactants={"X": 2}, products={}, rate=1.0)
    res = solve_moments(net, [0], 5.0, max_order=3, closure="normal")
    n = 4000
    ens = direct_method(net, [0], 5.0, n_trajectories=n,
                        t_grid=np.array([0.0, 5.0]), seed=31)
    assert float(res.means()[-1][0]) == pytest.approx(
        float(ens.mean()[-1][0]), rel=0.05
    )


def test_bell_polynomial_not_cached_on_float():
    """The Bell polynomial must not be memoised on its float argument."""
    from functools import _lru_cache_wrapper

    assert not isinstance(_bell_polynomial, _lru_cache_wrapper)
    # Values still correct: E[Poisson(3.7)^n] for n = 1..4.
    lam = 3.7
    assert _bell_polynomial(1, lam) == pytest.approx(lam)
    assert _bell_polynomial(2, lam) == pytest.approx(lam + lam ** 2)
    assert _bell_polynomial(3, lam) == pytest.approx(
        lam + 3 * lam ** 2 + lam ** 3
    )
    assert _bell_polynomial(4, lam) == pytest.approx(
        lam + 7 * lam ** 2 + 6 * lam ** 3 + lam ** 4
    )


def test_delay_ssa_rejects_time_varying():
    net = ReactionNetwork(species=["X"])
    net.add_time_varying_reaction(stoich={"X": 1},
                                  propensity=lambda x, t: 1.0 + t)
    net.add_delayed_reaction(reactants={"X": 1}, products={}, rate=1.0,
                             delay=1.0)
    with pytest.raises(ValueError, match="time-varying"):
        delay_ssa(net, [0], 1.0)


def test_fit_em_handles_large_shapes():
    """shapes=(200,) used to raise OverflowError from lam**r * t**(r-1)."""
    rng = np.random.default_rng(0)
    samples = rng.gamma(200, 1.0 / 200.0, 2000)
    ph = PhaseType.fit_em(samples, shapes=(200,), max_iter=20, seed=1)
    assert np.isfinite(ph.mean())
    assert ph.mean() == pytest.approx(samples.mean(), rel=0.05)


def test_fit_em_still_recovers_hyper_erlang():
    """EM correctness must survive the move to log-space."""
    from scipy import stats

    rng = np.random.default_rng(0)
    s = np.concatenate([rng.gamma(2, 1 / 2.0, 8000),
                        rng.gamma(5, 1 / 1.0, 8000)])
    ph = PhaseType.fit_em(s, shapes=(2, 5), max_iter=300, seed=1)
    ks = stats.kstest(s, lambda x: ph.cdf(np.atleast_1d(x))).statistic
    assert ks < 0.02, ks


def test_pdf_cdf_return_types_are_consistent():
    ph = PhaseType.erlang(2, 1.0)
    for fn in (ph.pdf, ph.cdf):
        assert isinstance(fn(1.0), float)
        one = fn([1.0])
        assert isinstance(one, np.ndarray) and one.shape == (1,)
        many = fn([1.0, 2.0])
        assert isinstance(many, np.ndarray) and many.shape == (2,)
        assert one[0] == pytest.approx(many[0])


def test_trajectory_evaluate_is_right_continuous():
    """The docstring used to claim left-continuity; the code is cadlag and
    that is the correct convention for a CTMC."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=1.0)
    traj = direct_method(net, [0], 5.0, seed=41)
    jump = float(traj.times[1])
    # At exactly the jump time the post-jump state is reported.
    assert int(traj.evaluate(np.array([jump]))[0, 0]) == int(traj.states[1][0])
    assert int(traj.evaluate(np.array([jump - 1e-9]))[0, 0]) == 0
