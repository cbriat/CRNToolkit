"""Regression tests for the mathematical-soundness fixes in
``cme_toolkit.bdc`` and ``cme_toolkit.irreducibility``.

Each test pins one previously-confirmed bug where the code returned a
positive certificate for a property it had not verified. The guiding
invariant across all of them: an unverified property must come back as
``None`` (undetermined) or ``False`` (refuted), never ``True``.
"""
from __future__ import annotations

import numpy as np
import pytest

from cme_toolkit import ReactionNetwork
from cme_toolkit.bdc import (
    bdc_decomposition,
    dual_is_structurally_stable,
    dual_network,
    is_structurally_stable_bdc,
    structural_non_singularity,
)
from cme_toolkit.irreducibility import (
    _hermite_generates_orthant,
    analyze_irreducibility,
    find_absorbing_states,
)
from cme_toolkit.rlf import p_matrix_necessary_condition


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def hopf_network() -> ReactionNetwork:
    """A network that passes the P-matrix minor test yet is NOT
    structurally stable: it admits a D > 0 with a complex pair in the
    open right half plane."""
    net = ReactionNetwork(species=["X1", "X2", "X3"])
    net.add_mass_action(products={"X2": 1}, rate=1.0, name="r1")
    net.add_mass_action(reactants={"X3": 1}, products={"X2": 1},
                        rate=1.0, name="r2")
    net.add_mass_action(reactants={"X2": 1}, products={"X2": 1, "X1": 1},
                        rate=1.0, name="r3")
    net.add_mass_action(reactants={"X3": 1}, products={"X1": 1},
                        rate=1.0, name="r4")
    net.add_mass_action(reactants={"X3": 1, "X1": 1}, products={"X1": 1},
                        rate=1.0, name="r5")
    return net


def enzymatic_network() -> ReactionNetwork:
    net = ReactionNetwork(species=["E", "S", "ES", "P"])
    net.add_mass_action(reactants={"E": 1, "S": 1}, products={"ES": 1},
                        rate=1.0, name="k1")
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "S": 1},
                        rate=1.0, name="k_1")
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1},
                        rate=1.0, name="kcat")
    return net


# ---------------------------------------------------------------------------
# Bug 1: structural stability was certified from a necessary-only condition
# ---------------------------------------------------------------------------


def test_bug1_minor_test_alone_never_certifies_stability():
    net = hopf_network()

    # The necessary condition genuinely passes...
    ns = structural_non_singularity(net)
    assert ns.structurally_non_singular is True

    # ...but the family is not Hurwitz for all D > 0. Explicit witness,
    # in the pairwise parameterisation.
    bdc = bdc_decomposition(net)
    assert bdc.num_d == 5
    d = np.array([13.99, 12.24, 0.232, 23.44, 23.44])
    evals = np.linalg.eigvals(bdc.jacobian(d))
    assert evals.real.max() > 1.0, "witness must be genuinely unstable"

    # So the verdict must never be True. Here sampling actually refutes.
    st = is_structurally_stable_bdc(net)
    assert st.structurally_stable is not True
    assert st.structurally_stable is False
    assert st.counterexample_d is not None
    ce = np.linalg.eigvals(bdc.jacobian(st.counterexample_d))
    assert ce.real.max() > 0.0, "reported counterexample must be unstable"


def test_bug1_passing_screen_is_undetermined_not_stable():
    """A network that survives every implemented test still gets None:
    no sufficient condition is implemented, and F stays None."""
    st = is_structurally_stable_bdc(enzymatic_network())
    assert st.structurally_stable is None
    assert st.non_singular is True
    assert st.F is None
    assert "undetermined" in st.detail.lower()


def test_bug1_sampling_is_on_by_default():
    """The numerical guard must actually run without being asked."""
    st = is_structurally_stable_bdc(enzymatic_network())
    assert st.n_vertices_checked >= 100


def test_bug1_refutation_still_reported_for_autocatalytic():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 2}, products={"X": 3}, rate=1.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    st = is_structurally_stable_bdc(net)
    assert st.structurally_stable is False


# ---------------------------------------------------------------------------
# Bug 2: identically-zero top minors and truncation were reported as passes
# ---------------------------------------------------------------------------


def test_bug2_identically_singular_network_is_refused():
    """Every order-r principal minor vanishes identically, so J is
    singular on the stoichiometric subspace for every D > 0."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"A": 1, "B": 1},
                        rate=1.0)
    net.add_mass_action(reactants={"A": 1}, products={"A": 2, "B": 2},
                        rate=1.0)
    ns = structural_non_singularity(net)
    assert ns.structurally_non_singular is not True


def test_bug2_zero_jacobian_network_is_refused():
    """No reaction has a reactant: J == 0 for every D, maximally singular."""
    net = ReactionNetwork(species=["A"])
    net.add_mass_action(products={"A": 1}, rate=1.0)
    ns = structural_non_singularity(net)
    assert ns.structurally_non_singular is False
    assert ns.nonsingular_on_full_space is False


def test_bug2_conservative_network_does_not_claim_full_space():
    """A -> B, B -> A has det(-BDC) identically 0. The result must say so
    explicitly instead of silently claiming non-singularity of J."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)

    bdc = bdc_decomposition(net)
    det = np.linalg.det(bdc.jacobian(np.array([1.0, 2.0])))
    assert abs(det) < 1e-12, "det is identically zero for this network"

    ns = structural_non_singularity(net)
    # The honest report: singular on R^n, non-singular on the
    # 1-dimensional stoichiometric subspace, and it says which.
    assert ns.nonsingular_on_full_space is False
    assert ns.subspace_rank == 1
    assert "conservation law" in ns.detail
    assert "stoichiometric subspace" in ns.detail


def test_bug2_truncated_enumeration_returns_none():
    """With n > max_full only low-order minors are seen, so no verdict."""
    net = ReactionNetwork(species=[f"S{i}" for i in range(8)])
    for i in range(8):
        net.add_mass_action(reactants={f"S{i}": 1}, rate=1.0)
    ns = structural_non_singularity(net)
    assert ns.structurally_non_singular is None
    assert ns.truncated is True
    assert "NOT established" in ns.detail

    # Raising the cap lets the same network be decided.
    ns_full = structural_non_singularity(net, max_full=8)
    assert ns_full.structurally_non_singular is True
    assert ns_full.truncated is False


# ---------------------------------------------------------------------------
# Bug 3: BDC factorisation for multi-reactant reactions
# ---------------------------------------------------------------------------


def test_bug3_one_parameter_per_reactant_pair():
    """X1 + X2 -> X3 has two independent partial derivatives."""
    net = ReactionNetwork(species=["X1", "X2", "X3"])
    net.add_mass_action(reactants={"X1": 1, "X2": 1}, products={"X3": 1},
                        rate=1.0)
    bdc = bdc_decomposition(net)

    assert bdc.num_d == 2
    assert bdc.reactant_pairs == [(0, 0), (0, 1)]
    assert bdc.B_star.shape == (3, 2)
    assert bdc.C_star.shape == (2, 3)
    # B* repeats the stoichiometric column once per reactant.
    gamma = np.array([-1.0, -1.0, 1.0])
    assert np.allclose(bdc.B_star[:, 0], gamma)
    assert np.allclose(bdc.B_star[:, 1], gamma)
    # C* rows are unit vectors e_j^T, NOT the reactant coefficients.
    assert np.allclose(bdc.C_star, np.array([[1.0, 0, 0], [0, 1.0, 0]]))

    # dR/dx1 and dR/dx2 can now differ, which the old single-d form
    # made impossible.
    J = bdc.jacobian(np.array([2.0, 5.0]))
    assert J[0, 0] == pytest.approx(-2.0)
    assert J[0, 1] == pytest.approx(-5.0)
    assert J[0, 0] != J[0, 1]


def test_bug3_agrees_with_rlf_p_matrix_condition():
    """bdc and rlf claim to run the same structural test; after the fix
    they genuinely agree on random networks."""
    rng = np.random.default_rng(7)
    compared = 0
    for _ in range(40):
        n_sp = int(rng.integers(2, 4))
        net = ReactionNetwork(species=[f"X{i}" for i in range(n_sp)])
        for _ in range(int(rng.integers(2, 5))):
            rea, pro = {}, {}
            for i in range(n_sp):
                a, b = int(rng.integers(0, 3)), int(rng.integers(0, 3))
                if a:
                    rea[f"X{i}"] = a
                if b:
                    pro[f"X{i}"] = b
            net.add_mass_action(reactants=rea, products=pro, rate=1.0)

        res = structural_non_singularity(net)
        rlf = p_matrix_necessary_condition(net)
        if res.failing_minor is None and res.structurally_non_singular is False:
            # bdc additionally refuses identically-singular networks,
            # which the pure sign test does not look at.
            continue
        compared += 1
        assert res.structurally_non_singular == rlf, (
            "bdc and rlf sign-pattern verdicts must agree")
    assert compared >= 20, "the comparison must be non-vacuous"


# ---------------------------------------------------------------------------
# Bug 4: the dual test was a tautology dressed up as independent evidence
# ---------------------------------------------------------------------------


def test_bug4_dual_jacobian_is_the_primal_transpose():
    net = enzymatic_network()
    dn = dual_network(net)
    d = np.array([2.5, 3.7, 1.1])
    assert np.allclose(dn.jacobian(d), dn.primal.jacobian(d).T)


def test_bug4_dual_verdict_matches_primal_exactly():
    """It must give the same answer as the primal on every network --
    that is the point: it carries no independent information. J* = (BDC)^T
    has the same eigenvalues as J, so the dual STABILITY verdict equals the
    primal stability verdict (never a bare True, unlike the old alias to
    non-singularity, which leaked True where stability is undetermined)."""
    for net in (enzymatic_network(), hopf_network()):
        primal = is_structurally_stable_bdc(net).structurally_stable
        assert dual_is_structurally_stable(net) is primal
        assert dual_is_structurally_stable(net) is not True


def test_bug4_documents_that_it_is_not_independent():
    doc = " ".join((dual_is_structurally_stable.__doc__ or "").split())
    assert "no information beyond the primal" in doc
    assert "not implemented" in doc


# ---------------------------------------------------------------------------
# Bug 5: lattice condition solved the LP relaxation, ignoring integrality
# ---------------------------------------------------------------------------


def test_bug5_parity_chain_fails_lattice_condition():
    """0 -> 2X, 2X -> 0 conserves the parity of x, so from x = 0 only
    even states are reachable and N_0^d is NOT irreducible. The LP
    relaxation accepted it via the fractional vertex y = (0, 0.5)."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 2}, rate=1.0)
    net.add_mass_action(reactants={"X": 2}, rate=1.0)

    S = net.stoichiometry_matrix.astype(float)
    assert np.allclose(S, np.array([[2.0, -2.0]]))

    # The LP relaxation is feasible -- this is exactly the trap.
    from cme_toolkit._convex import solve_lp
    lp = solve_lp(c=None, A_eq=S, b_eq=np.array([-1.0]),
                  bounds=[(0, None)] * 2, backend="lp")
    assert lp.feasible, "the relaxation really is feasible"

    # But there is no non-negative INTEGER solution, and we now say so.
    assert _hermite_generates_orthant(S) is False

    res = analyze_irreducibility(net)
    assert res.orthant_irreducible is not True
    assert res.lattice_condition is False


def test_bug5_ordinary_birth_death_still_passes():
    """The fix must not over-reject: 0 -> X, X -> 0 has the honest
    integer solution y = (0, 1)."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    S = net.stoichiometry_matrix.astype(float)
    assert _hermite_generates_orthant(S) is True
    assert analyze_irreducibility(net).orthant_irreducible is True


def test_bug5_lattice_verdict_is_never_a_false_true():
    """Whatever the outcome, a True verdict implies a genuine
    non-negative integer certificate exists."""
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 3}, rate=1.0)
    net.add_mass_action(reactants={"X": 3}, rate=1.0)
    net.add_mass_action(products={"Y": 1}, rate=1.0)
    net.add_mass_action(reactants={"Y": 1}, rate=1.0)
    # -e_X needs 3a - 3b = -1, impossible over Z.
    assert _hermite_generates_orthant(
        net.stoichiometry_matrix.astype(float)) is False


# ---------------------------------------------------------------------------
# Bug 6: truncated absorbing-state search reported "no absorbing states"
# ---------------------------------------------------------------------------


def test_bug6_truncated_absorbing_search_is_undetermined():
    species = [f"S{i}" for i in range(8)]
    net = ReactionNetwork(species=species)
    for s in species:
        net.add_mass_action(reactants={s: 6}, rate=1.0)

    absorbing = find_absorbing_states(net)
    # The candidate box is 7^8 = 5.7M states, far past the cap.
    assert absorbing.truncated is True
    assert absorbing.is_empty is None, "must not claim emptiness"
    assert "UNDETERMINED" in absorbing.note

    # Ground truth: x = 0 disables every reaction, so it IS absorbing.
    x0 = np.zeros(8, dtype=int)
    nu_in = net.reactant_matrix
    assert not any(np.all(x0 >= nu_in[:, k]) for k in range(nu_in.shape[1]))


def test_bug6_analysis_refuses_to_certify_after_truncation():
    species = [f"S{i}" for i in range(8)]
    net = ReactionNetwork(species=species)
    for s in species:
        # 0 -> S_i keeps the network birth-exhaustive; 6 S_i -> 0 blows
        # up the absorbing-state box.
        net.add_mass_action(products={s: 1}, rate=1.0)
        net.add_mass_action(reactants={s: 6}, rate=1.0)

    absorbing = find_absorbing_states(net)
    assert absorbing.is_empty is None

    res = analyze_irreducibility(net)
    assert res.orthant_irreducible is not True
    assert res.orthant_irreducible is None
    assert "truncated" in res.verdict


def test_bug6_small_networks_still_decided():
    """No regression on networks whose box is enumerable."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    absorbing = find_absorbing_states(net)
    assert absorbing.truncated is False
    assert absorbing.is_empty is True
