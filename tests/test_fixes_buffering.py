"""Regression tests for the mathematical-soundness fixes in
``crn_toolkit.buffering``, ``crn_toolkit.araujo_liotta`` and
``crn_toolkit.deterministic``.

Each test pins down one previously confirmed bug with the counterexample
that reproduced it, so a regression is caught rather than re-discovered.
Plain pytest style: ``python3 -m pytest tests/test_fixes_buffering.py``.
"""
import numpy as np
import pytest
import sympy as sp

from crn_toolkit import ReactionNetwork
from crn_toolkit import buffering as bf
from crn_toolkit import deterministic as det
from crn_toolkit import araujo_liotta as al


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def multi_substrate_network(k1: float = 1.0) -> ReactionNetwork:
    """0 -> A (5), A -> 0 (k1), A + B -> C (1), 0 -> B (2), C -> 0 (1).

    The bimolecular reaction A + B -> C reads A but is not contained in
    E_gamma = {A -> 0}, so ({A}, {A -> 0}) is NOT output-complete under
    the correct "any substrate" rule.
    """
    net = ReactionNetwork(species=["A", "B", "C"])
    net.add_mass_action(products={"A": 1}, rate=5.0, name="r0")
    net.add_mass_action(reactants={"A": 1}, rate=k1, name="r1")
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"C": 1},
                        rate=1.0, name="r2")
    net.add_mass_action(products={"B": 1}, rate=2.0, name="r3")
    net.add_mass_action(reactants={"C": 1}, rate=1.0, name="r4")
    return net


def isozyme_network() -> ReactionNetwork:
    """0 -> A, A -> B (k=1), A -> B (k=3), B -> 0.

    ``add_mass_action`` auto-generates the label from the stoichiometry,
    so the two isozymes share the name 'A -> B'.
    """
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(products={"A": 1}, rate=1.0)
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=3.0)
    net.add_mass_action(reactants={"B": 1}, rate=1.0)
    return net


def michaelis_menten() -> ReactionNetwork:
    net = ReactionNetwork(species=["S", "E", "ES", "P"])
    net.add_mass_action(reactants={"S": 1, "E": 1}, products={"ES": 1},
                        rate=1.0)
    net.add_mass_action(reactants={"ES": 1}, products={"S": 1, "E": 1},
                        rate=1.0)
    net.add_mass_action(reactants={"ES": 1}, products={"P": 1, "E": 1},
                        rate=1.0)
    return net


def decoupled_birth_death() -> ReactionNetwork:
    """Two entirely decoupled birth-death processes. No species adapts:
    each responds to both of its own rate constants, and the other
    module's rate constants cannot reach it at all."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(products={"A": 1}, rate=1.0, name="k1")
    net.add_mass_action(reactants={"A": 1}, rate=1.0, name="k2")
    net.add_mass_action(products={"B": 1}, rate=1.0, name="k3")
    net.add_mass_action(reactants={"B": 1}, rate=1.0, name="k4")
    return net


def shinar_feinberg() -> ReactionNetwork:
    """A + B -> 2B, B -> A. Genuine ACR in A with setpoint k2/k1."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2},
                        rate=2.0, name="k1")
    net.add_mass_action(reactants={"B": 1}, products={"A": 1},
                        rate=3.0, name="k2")
    return net


# ---------------------------------------------------------------------------
# Bug 1: output-completeness is the "any substrate" rule
# ---------------------------------------------------------------------------


def test_output_complete_requires_any_substrate_not_all():
    net = multi_substrate_network()
    # r2 = "A + B -> C" has substrate A, so ({A}, {r1}) is not
    # output-complete even though r2's substrates are not *all* in {A}.
    assert not bf.is_output_complete(net, ["A"], [1])
    assert not bf.is_buffering_structure(net, ["A"], [1])
    assert not bf.is_strong_buffering_structure(net, ["A"], [1])


def test_closure_grows_past_multi_substrate_reactions():
    net = multi_substrate_network()
    bs = bf.find_buffering_structure_for_reaction(net, 1)
    assert set(bs.species) == {"A", "B"}
    assert set(bs.reaction_indices) == {1, 2}
    assert bs.output_complete
    assert bs.influence_index == 0
    assert bs.is_buffering


def test_law_of_localization_holds_for_the_corrected_closure():
    """Perturb k1 and integrate: species outside V_gamma must not move
    for the corrected structure, and B (wrongly claimed invariant by the
    old rule) must move."""
    def steady(k1):
        traj = det.simulate_deterministic(
            multi_substrate_network(k1), [1.0, 1.0, 1.0], 4000.0)
        return traj.states[-1]

    x1, x2 = steady(1.0), steady(2.0)
    names = multi_substrate_network().species
    idx = {s: i for i, s in enumerate(names)}

    # B is outside the OLD (wrong) V_gamma = {A} yet doubles: the old
    # certificate was numerically false.
    assert abs(x2[idx["B"]] - x1[idx["B"]]) > 0.5
    # C is outside the CORRECTED V_gamma = {A, B} and is invariant.
    assert abs(x2[idx["C"]] - x1[idx["C"]]) < 1e-6


def _closure_under_all_substrates_rule(net):
    """Reproduce the pre-fix closure, which required *all* substrates of
    a reaction to lie in V before adding it. Used purely as a positive
    control: it must produce localization violations on the same random
    networks where the corrected rule produces none, otherwise the sweep
    below would be passing vacuously.
    """
    nu = net.reactant_matrix
    d = net.num_species
    out = []
    for seed in range(net.num_reactions):
        V = {i for i in range(d) if int(nu[i, seed]) > 0}
        E = {seed}
        changed = True
        while changed:
            changed = False
            for k in range(net.num_reactions):
                if k in E:
                    continue
                r = {i for i in range(d) if int(nu[i, k]) > 0}
                if r and r.issubset(V):          # the old, wrong rule
                    E.add(k)
                    changed = True
            for k in sorted(E):
                new = {i for i in range(d) if int(nu[i, k]) > 0} - V
                if new:
                    V.update(new)
                    changed = True
        lam = bf.compute_influence_index(net, sorted(V), sorted(E))
        out.append((sorted(V), sorted(E), lam))
    return out


def test_random_networks_no_certificate_violates_localization():
    """Every subnetwork certified as a buffering structure must really
    localize: perturbing a rate constant inside E_gamma may not move any
    steady-state concentration outside V_gamma.

    Only genuinely converged steady states are compared -- the law of
    localization says nothing about a trajectory that is still growing,
    so an unconverged run would otherwise register as a false violation.
    The old "all substrates" rule is run on the same networks as a
    positive control, so the sweep cannot pass by checking nothing.
    """
    rng = np.random.default_rng(7)
    checked = 0
    old_rule_violations = 0
    for _ in range(60):
        d = 3
        net_spec = []
        for _ in range(5):
            reac = {}
            for s in range(d):
                if rng.random() < 0.4:
                    reac[f"x{s}"] = 1
            prod = {}
            for s in range(d):
                if rng.random() < 0.4:
                    prod[f"x{s}"] = 1
            net_spec.append((reac, prod, float(rng.uniform(0.5, 2.0))))

        def build(scale, k):
            n = ReactionNetwork(species=[f"x{s}" for s in range(d)])
            for j, (reac, prod, rate) in enumerate(net_spec):
                n.add_mass_action(reactants=reac, products=prod,
                                  rate=rate * (scale if j == k else 1.0),
                                  name=f"e{j}")
            return n

        base = build(1.0, -1)

        def converged_pair(k):
            """Steady states before/after perturbing rate constant k,
            or None if either run did not actually reach equilibrium."""
            try:
                a = det.simulate_deterministic(
                    build(1.0, k), np.full(d, 1.0), 500.0).states[-1]
                b = det.simulate_deterministic(
                    build(1.7, k), np.full(d, 1.0), 500.0).states[-1]
            except RuntimeError:
                return None
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                return None
            # The law of localization is a statement about steady
            # states. Require the residual ||f(x)|| to be small relative
            # to the state scale, not merely that we integrated a long
            # time: a species growing without bound never converges and
            # would otherwise look like a violation.
            for net_k, x in ((build(1.0, k), a), (build(1.7, k), b)):
                res = float(np.linalg.norm(det.rre_rhs(net_k, x)))
                if res > 1e-6 * max(1.0, float(np.abs(x).max())):
                    return None
            return a, b

        def drift_outside(V_names, a, b):
            outside = [i for i, s in enumerate(base.species)
                       if s not in set(V_names)]
            if not outside:
                return None
            return (float(np.abs(a[outside] - b[outside]).max()),
                    max(1.0, float(np.abs(a[outside]).max())))

        for bs in bf.enumerate_buffering_structures(base):
            if not bs.is_buffering or not bs.reaction_indices:
                continue
            pair = converged_pair(bs.reaction_indices[0])
            if pair is None:
                continue
            d_out = drift_outside(bs.species, *pair)
            if d_out is None:
                continue
            drift, scale = d_out
            assert drift <= 1e-3 * scale, (
                f"certified {bs} violates the law of localization: "
                f"outside-species drift {drift:.3e}")
            checked += 1

        # Positive control on the very same networks and the very same
        # convergence filter.
        for V, E, lam in _closure_under_all_substrates_rule(base):
            if lam != 0 or not E:
                continue
            pair = converged_pair(E[0])
            if pair is None:
                continue
            d_out = drift_outside([base.species[i] for i in V], *pair)
            if d_out is None:
                continue
            drift, scale = d_out
            if drift > 1e-3 * scale:
                old_rule_violations += 1

    assert checked > 0, "the sweep exercised no certified structure"
    assert old_rule_violations > 0, (
        "positive control failed: the old 'all substrates' rule produced no "
        "localization violation, so this sweep proves nothing")


# ---------------------------------------------------------------------------
# Bug 6: reaction name collisions
# ---------------------------------------------------------------------------


def test_isozymes_are_not_collapsed_by_name():
    net = isozyme_network()
    assert [r.name for r in net.reactions].count("A -> B") == 2
    structures = bf.enumerate_buffering_structures(net)
    maximal = max(structures, key=lambda b: len(b.reaction_indices))
    # All four reactions, not three: the union is keyed on indices.
    assert set(maximal.reaction_indices) == {0, 1, 2, 3}
    assert maximal.influence_index == bf.compute_influence_index(
        net, maximal.species_indices, maximal.reaction_indices)


def test_every_structure_carries_consistent_indices():
    net = isozyme_network()
    for bs in bf.enumerate_buffering_structures(net):
        assert len(bs.reaction_indices) == len(bs.reactions)
        assert len(bs.species_indices) == len(bs.species)
        assert bs.output_complete == bf.is_output_complete(
            net, bs.species_indices, bs.reaction_indices)


def test_rre_symbolic_gives_isozymes_distinct_rate_symbols():
    net = isozyme_network()
    _, rate_syms, _ = al.rre_symbolic(net)
    assert len(set(rate_syms)) == net.num_reactions, (
        f"colliding rate symbols: {rate_syms}")


# ---------------------------------------------------------------------------
# Bug 7: output-completeness computed, not asserted
# ---------------------------------------------------------------------------


def test_source_reaction_seed_is_not_claimed_to_be_a_buffering_structure():
    net = multi_substrate_network()
    bs = bf.find_buffering_structure_for_reaction(net, 0)   # 0 -> A
    assert bs.species == ()
    assert bs.influence_index == 1
    assert not bs.is_buffering, (
        "a lambda=1 closure must not be reported as a buffering structure")


def test_is_strong_requires_output_completeness():
    net = multi_substrate_network()
    # lambda_f = 0 but not output-complete -> not a strong structure.
    assert bf.compute_flux_influence_index(net, ["A"], [1]) == 0
    assert not bf.is_strong_buffering_structure(net, ["A"], [1])


# ---------------------------------------------------------------------------
# Bug 8: exact (scale-invariant) ranks
# ---------------------------------------------------------------------------


def test_indices_are_invariant_under_stoichiometric_scaling():
    """Indices are integers built from ranks; an absolute tolerance on
    singular values makes them scale-dependent."""
    small = ReactionNetwork(species=["A", "B"])
    small.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    small.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)

    big = ReactionNetwork(species=["A", "B"])
    big.add_mass_action(reactants={"A": 1000}, products={"B": 1000}, rate=1.0)
    big.add_mass_action(reactants={"B": 1000}, products={"A": 1000}, rate=1.0)

    for net in (small, big):
        assert bf._ker_S_supp_dim(net, [0, 1]) == 1
        assert bf._coker_S_proj_dim(net, [0, 1]) == 1


def test_exact_rank_matches_numeric_rank_on_integer_matrices():
    rng = np.random.default_rng(3)
    for _ in range(50):
        M = rng.integers(-3, 4, size=(4, 5))
        assert bf._exact_rank(M) == np.linalg.matrix_rank(M)


# ---------------------------------------------------------------------------
# Bug 9: pinv consistency in reconstruct_fluxes
# ---------------------------------------------------------------------------


def test_reconstruct_fluxes_rejects_inconsistent_systems():
    reduced = {
        "E2": ["a"],
        # Im(S11) = span{e1}; S12 @ r2 has a component along e2.
        "S11": np.array([[1.0, 0.0], [0.0, 0.0]]),
        "S12": np.array([[0.0], [1.0]]),
        "S11_pinv": np.linalg.pinv(np.array([[1.0, 0.0], [0.0, 0.0]])),
        "perm_E": [0, 1, 2],
    }
    with pytest.raises(ValueError, match="not in the image of S11"):
        bf.reconstruct_fluxes(reduced, np.array([1.0]))


def test_reconstruct_fluxes_accepts_consistent_systems():
    reduced = {
        "E2": ["a"],
        "S11": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "S12": np.array([[0.0], [1.0]]),
        "S11_pinv": np.eye(2),
        "perm_E": [0, 1, 2],
    }
    out = bf.reconstruct_fluxes(reduced, np.array([2.0]))
    assert out.shape == (3,)
    assert np.allclose(out, [0.0, -2.0, 2.0])


# ---------------------------------------------------------------------------
# Bug 10: conserved-quantity seeds exist
# ---------------------------------------------------------------------------


def test_conserved_quantity_seeds_are_enumerated():
    net = shinar_feinberg()          # A + B conserved
    bs = bf.find_buffering_structure_for_conserved_quantity(net, 0)
    assert set(bs.species) == {"A", "B"}
    assert bs.output_complete
    with_seeds = bf.enumerate_buffering_structures(
        net, include_conserved_seeds=True)
    without = bf.enumerate_buffering_structures(
        net, include_conserved_seeds=False)
    assert len(with_seeds) >= len(without)


def test_intersections_are_output_complete_when_requested():
    net = multi_substrate_network()
    for bs in bf.enumerate_buffering_structures(net,
                                                include_intersections=True):
        assert bs.output_complete == bf.is_output_complete(
            net, bs.species_indices, bs.reaction_indices)


# ---------------------------------------------------------------------------
# Bug 3: stoichiometric-subspace basis from the SVD, not unpivoted QR
# ---------------------------------------------------------------------------


def test_stoichiometric_basis_spans_image_with_duplicated_columns():
    """S = [[-1,-1,0],[0,0,-1],[0,0,1]]: the first two columns are
    dependent, so span(Q[:, :2]) != Im(S)."""
    net = ReactionNetwork(species=["X", "Y", "Z"])
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="a")
    net.add_mass_action(reactants={"X": 1}, rate=2.0, name="b")
    net.add_mass_action(reactants={"Y": 1}, products={"Z": 1},
                        rate=1.0, name="c")
    S = net.stoichiometry_matrix.astype(float)
    basis = det._stoichiometric_basis(net)
    assert basis.shape == (3, 2)
    # Projector onto span(basis) must fix every column of S.
    P = basis @ basis.T
    assert np.allclose(P @ S, S, atol=1e-12)
    # And the unpivoted-QR basis must not (this is the bug).
    q, _ = np.linalg.qr(S)
    Pq = q[:, :2] @ q[:, :2].T
    assert not np.allclose(Pq @ S, S, atol=1e-8)


def test_local_stability_uses_the_true_image_of_S():
    """A duplicated leading column must not change the verdict."""
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)     # isozyme
    net.add_mass_action(reactants={"Y": 1}, rate=1.0)
    net.add_mass_action(products={"X": 1}, rate=1.0)
    net.add_mass_action(products={"Y": 1}, rate=1.0)
    x_eq = np.array([0.5, 1.0])
    res = det.local_stability(net, x_eq)
    assert len(res.eigenvalues) == 2
    # Truth: J = diag(-2, -1) on the full space (rank(S) = 2).
    assert np.allclose(sorted(res.eigenvalues.real), [-2.0, -1.0])
    assert res.stable is True


# ---------------------------------------------------------------------------
# Bug 4: steady_states preserves conservation laws
# ---------------------------------------------------------------------------


def test_steady_states_preserves_conservation_laws():
    mm = michaelis_menten()
    x0 = np.array([10.0, 2.0, 0.0, 0.0])
    states = det.steady_states(mm, x0_list=[x0], n_random=0, seed=0)
    assert states, "no equilibrium found from the Michaelis-Menten start"
    L = det._conservation_basis(mm)
    for s in states:
        assert np.allclose(L.T @ s.x, L.T @ x0, atol=1e-8), (
            f"left class: L^T x = {L.T @ s.x} vs L^T x0 = {L.T @ x0}")
        assert s.conservation_drift < 1e-8
        assert np.linalg.norm(det.rre_rhs(mm, s.x)) < 1e-6


def test_steady_states_finds_the_reachable_equilibrium():
    mm = michaelis_menten()
    x0 = np.array([10.0, 2.0, 0.0, 0.0])
    states = det.steady_states(mm, x0_list=[x0], n_random=0, seed=0)
    # Enzyme total is 2 and must not be destroyed; all substrate ends up
    # as product.
    x = states[0].x
    assert np.allclose(x, [0.0, 2.0, 0.0, 10.0], atol=1e-6), x


def test_steady_states_reports_conserved_values():
    mm = michaelis_menten()
    states = det.steady_states(mm, x0_list=[[5.0, 1.0, 0.0, 0.0]],
                               n_random=0, seed=0)
    s = states[0]
    assert s.conserved is not None
    assert s.conserved_at_start is not None
    assert s.x0 is not None


# ---------------------------------------------------------------------------
# Bug 11: dead parameter removed
# ---------------------------------------------------------------------------


def test_jacobian_has_no_unused_h_parameter():
    import inspect
    assert "h" not in inspect.signature(det.jacobian).parameters


# ---------------------------------------------------------------------------
# Bug 2: RPA verdict requires perturbation independence
# ---------------------------------------------------------------------------


def test_decoupled_birth_death_is_not_rpa():
    """The headline false positive: two decoupled birth-death processes
    used to be certified as RPA with setpoint k1/k2."""
    res = al.compute_rpa_polynomial(decoupled_birth_death(), "A", "B")
    assert res.is_rpa is not True
    assert res.setpoint is not None      # the setpoint is still reported


def test_scan_does_not_certify_every_species_of_a_decoupled_network():
    results = al.scan_rpa_species(decoupled_birth_death())
    assert not any(r.is_rpa for r in results.values()), (
        {k: v.is_rpa for k, v in results.items()})


def test_shinar_feinberg_acr_is_still_certified():
    """The true positive must survive: A adapts across compatibility
    classes with setpoint k2/k1."""
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B")
    assert res.is_rpa is True
    k1, k2 = sp.symbols("k1 k2", positive=True)
    assert sp.simplify(res.setpoint - k2 / k1) == 0
    assert res.perturbations, "a True verdict must name its scope"
    for p in res.perturbations:
        assert sp.simplify(sp.diff(res.setpoint, p)) == 0
    assert set(res.sensitive_parameters) == {k1, k2}


def test_explicit_perturbation_that_the_setpoint_responds_to_is_rejected():
    k1 = sp.Symbol("k1", positive=True)
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B",
                                    perturbations=[k1])
    assert res.is_rpa is False
    assert "responds to" in res.detail


def test_true_verdict_always_has_a_verified_nonempty_scope():
    for net, cand, aux in [(shinar_feinberg(), "A", "B"),
                           (decoupled_birth_death(), "A", "B")]:
        res = al.compute_rpa_polynomial(net, cand, aux)
        if res.is_rpa is True:
            assert res.perturbations
            for p in res.perturbations:
                assert sp.simplify(sp.diff(res.setpoint, p)) == 0


def test_pairing_function_sign_is_established_for_true_verdicts():
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B")
    assert res.is_rpa is True
    assert res.pairing_sign in (1, -1), (
        "a True verdict requires a sign-definite pairing function")


def test_sign_definiteness_helper_declines_indefinite_expressions():
    A, B = sp.symbols("A B", positive=True)
    k = sp.Symbol("k", positive=True)
    assert al._sign_definite_on_positive_orthant(k * A * B, [A, B]) == 1
    assert al._sign_definite_on_positive_orthant(-k * A, [A, B]) == -1
    # A - B changes sign on the positive orthant.
    assert al._sign_definite_on_positive_orthant(A - B, [A, B]) is None


# ---------------------------------------------------------------------------
# Bug 5: advertised guards actually exist
# ---------------------------------------------------------------------------


def test_use_conservation_laws_parameter_is_gone():
    import inspect
    params = inspect.signature(al.compute_rpa_polynomial).parameters
    assert "use_conservation_laws" not in params
    assert "perturbations" in params


def test_species_count_guard_refuses_rather_than_running():
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B",
                                    max_species=1)
    assert res.is_rpa is None
    assert "refused" in res.detail


def test_degree_guard_refuses_rather_than_running():
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B",
                                    max_total_degree=1)
    assert res.is_rpa is None
    assert "refused" in res.detail


def test_timeout_is_enforced():
    """A zero-second budget must abort with is_rpa=None, not silently
    run to completion."""
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B",
                                    timeout=1e-6)
    assert res.is_rpa is None
    assert "budget" in res.detail


def test_timeout_path_returns_the_same_answer_when_it_has_time():
    res = al.compute_rpa_polynomial(shinar_feinberg(), "A", "B", timeout=120)
    assert res.is_rpa is True
    k1, k2 = sp.symbols("k1 k2", positive=True)
    assert sp.simplify(res.setpoint - k2 / k1) == 0


def test_scan_reports_failures_instead_of_none():
    results = al.scan_rpa_species(shinar_feinberg(), max_species=1)
    for name, res in results.items():
        assert res is not None, f"{name} mapped to a bare None"
        assert res.is_rpa is None
        assert res.detail
