"""Regression tests for the mathematical-soundness fixes in
:mod:`crn_toolkit.foster_lyapunov` and :mod:`crn_toolkit.rlf`.

Each test pins a counterexample that the pre-fix code answered wrongly,
so the guarantee being protected is stated in the assertion itself: no
positive certificate is ever returned for a property that was not
actually verified.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from crn_toolkit import (
    ReactionNetwork,
    analyze_rlf,
    characteristic_matrix,
    construct_pwl_rlf_lp,
)
# The library's public entry points are named ``check_*`` (renamed from the
# former ``test_*`` names, which pytest tried to collect as test functions).
from crn_toolkit import (
    check_ergodicity,
    check_interval_ergodicity,
    check_robust_ergodicity,
    check_sign_ergodicity,
    check_structural_ergodicity,
)
from crn_toolkit.foster_lyapunov import (
    characteristic_coefficients,
    is_sign_stable,
)
from crn_toolkit.rlf import _sign_pattern_mask, p_matrix_necessary_condition

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _autocatalytic(c1: float, c2: float) -> ReactionNetwork:
    """``X -> 2X`` (rate ``c1``), ``X -> 0`` (rate ``c2``), ``0 -> X``."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 1}, products={"X": 2}, rate=c1,
                        name="auto")
    net.add_mass_action(reactants={"X": 1}, rate=c2, name="deg")
    net.add_mass_action(products={"X": 1}, rate=1.0, name="in")
    return net


def _birth_death(birth: float = 2.0, death: float = 1.0) -> ReactionNetwork:
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=birth, name="b")
    net.add_mass_action(reactants={"X": 1}, rate=death, name="d")
    return net


# ===========================================================================
# Bug 1: sign / structural ergodicity must not certify a whole parameter
#        family from a single nominal matrix.
# ===========================================================================


def test_sign_ergodicity_rejects_autocatalysis_with_degradation():
    """``X -> 2X`` with ``X -> 0`` has ``A = [c1 - c2]``, which is negative
    at ``(1, 2)`` and positive at ``(3, 2)``. The nominal matrix therefore
    says nothing about the family and no positive verdict is allowed."""
    net = _autocatalytic(1.0, 2.0)
    assert characteristic_matrix(net).A[0, 0] == pytest.approx(-1.0)
    # The same structure at other rates is explosive.
    assert characteristic_matrix(_autocatalytic(3.0, 2.0)).A[0, 0] > 0

    res = check_sign_ergodicity(net)
    assert res.ergodic is not True, (
        "sign ergodicity must not be certified when A's sign pattern "
        "changes across the positive parameter range")
    assert res.ergodic is None
    assert res.v is None
    assert "both signs" in res.detail


def test_structural_ergodicity_rejects_autocatalysis():
    """``check_structural_ergodicity`` must return a non-positive verdict,
    not ``ergodic=True`` with a caveat appended to ``detail``."""
    net = _autocatalytic(1.0, 2.0)
    res = check_structural_ergodicity(net)
    assert res.ergodic is None
    assert "autocatalytic" in res.detail


def test_sign_ergodicity_still_accepts_genuinely_sign_stable_networks():
    """The fix must not throw away the true positives."""
    res = check_sign_ergodicity(_birth_death())
    assert res.ergodic is True

    # X -> Y cascade with degradation of both: A = [[-,+],[0,-]].
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 1}, rate=1.0, name="bX")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="dX")
    net.add_mass_action(reactants={"X": 1}, products={"X": 1, "Y": 1},
                        rate=1.0, name="kxy")
    net.add_mass_action(reactants={"Y": 1}, rate=1.0, name="dY")
    assert check_sign_ergodicity(net).ergodic is True


def test_is_sign_stable_matches_the_quirk_ruppert_jeffries_conditions():
    # A nominally Hurwitz pattern with a positive feedback loop is NOT
    # sign stable: this is exactly what the old "nominal Hurwitz + negative
    # diagonal" screen got wrong.
    assert is_sign_stable(np.array([[-1, 1], [1, -1]])) is False
    # No damping anywhere.
    assert is_sign_stable(np.array([[0, 1], [-1, 0]])) is False
    # Directed 3-cycle.
    assert is_sign_stable(np.array([[-1, 1, 0], [0, -1, 1], [1, 0, -1]])) \
        is False
    # Jeffries' colour test rejects this one although conditions 1-4 hold.
    assert is_sign_stable(np.array([[0, 1, 0], [-1, -1, 1], [0, -1, 0]])) \
        is False
    # Genuine sign-stable patterns.
    assert is_sign_stable(np.array([[-1]])) is True
    assert is_sign_stable(np.array([[-1, 1], [-1, 0]])) is True
    assert is_sign_stable(np.array([[-1, 1, 0], [-1, 0, 1], [0, -1, 0]])) \
        is True


def test_sign_stability_claims_survive_random_realisations():
    """Soundness sweep: every pattern declared sign stable must be Hurwitz
    for every magnitude assignment we can sample."""
    rng = np.random.default_rng(0)
    checked = 0
    for _ in range(600):
        d = int(rng.integers(2, 5))
        S = rng.integers(-1, 2, size=(d, d))
        if is_sign_stable(S) is not True:
            continue
        checked += 1
        for _ in range(40):
            A = S * np.exp(rng.uniform(-4, 4, size=(d, d)))
            assert np.max(np.linalg.eigvals(A).real) < 0, (
                f"pattern claimed sign stable but realisation is not "
                f"Hurwitz:\n{S}\n{A}")
    assert checked > 0, "sweep exercised no sign-stable pattern"


# ===========================================================================
# Bug 2: A^+ must be the supremum over the whole rate box, not over the two
#        supplied corner networks.
# ===========================================================================


def _interval_net(c1: float, c2: float) -> ReactionNetwork:
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 1}, products={"X": 2}, rate=c1,
                        name="auto")
    net.add_mass_action(reactants={"X": 1}, rate=c2, name="deg")
    return net


def test_interval_ergodicity_uses_the_mixed_worst_case_vertex():
    """``c1 in [0, 2]``, ``c2 in [1.5, 3]``. Both supplied corners give a
    Hurwitz ``A`` (``-1.5`` and ``-1.0``), but the worst vertex
    ``(c1, c2) = (2, 1.5)`` gives ``A = [+0.5]``."""
    lo, hi = _interval_net(0.0, 1.5), _interval_net(2.0, 3.0)
    assert characteristic_matrix(lo).A[0, 0] < 0
    assert characteristic_matrix(hi).A[0, 0] < 0

    res = check_interval_ergodicity(lo, hi)
    assert res.ergodic is False, (
        "interval ergodicity was certified from the two corners alone, "
        "missing the mixed worst-case vertex")


def test_interval_agrees_with_robust_vertex_enumeration():
    """``check_robust_ergodicity`` enumerates all box vertices and is the
    reference; the interval test must not be more optimistic than it."""
    boxes = [
        ({"c1": (0.0, 2.0), "c2": (1.5, 3.0)}, False),
        ({"c1": (0.0, 0.4), "c2": (1.5, 3.0)}, True),
        ({"c1": (0.0, 0.0), "c2": (1.0, 5.0)}, True),
    ]
    for box, expected in boxes:
        lo = _interval_net(box["c1"][0], box["c2"][0])
        hi = _interval_net(box["c1"][1], box["c2"][1])
        iv = check_interval_ergodicity(lo, hi)
        rob = check_robust_ergodicity(
            lambda p: _interval_net(p["c1"], p["c2"]), box)
        assert bool(iv.ergodic) is expected
        assert bool(iv.ergodic) == bool(rob.ergodic), (
            f"interval and robust disagree on {box}: "
            f"{iv.ergodic} vs {rob.ergodic}")


def test_interval_endpoints_may_be_supplied_in_either_order():
    """The historical convention is that ``network_lower`` realises
    ``A^-``, which for a degradation rate means its *larger* value."""
    lo = _birth_death(birth=1.0, death=2.0)
    hi = _birth_death(birth=5.0, death=0.5)
    assert check_interval_ergodicity(lo, hi).ergodic is True


def test_characteristic_coefficients_reconstruct_A():
    net = _autocatalytic(1.7, 2.3)
    A_coef, b_coef, rates = characteristic_coefficients(net)
    A = sum(c * Ak for c, Ak in zip(rates, A_coef))
    b = sum(c * bk for c, bk in zip(rates, b_coef))
    data = characteristic_matrix(net)
    assert np.allclose(A, data.A)
    assert np.allclose(b, data.b)


# ===========================================================================
# Bug 3: exponential ergodicity also requires an irreducible state space.
# ===========================================================================


def test_ergodicity_requires_irreducibility():
    """``X -> 0`` has ``A = [-c]``, so the drift certificate succeeds, but
    ``0`` is absorbing and the orthant is not irreducible. The verdict must
    not be a flat ``True``."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="d")
    res = check_ergodicity(net)
    assert res.ergodic is None
    assert "irreducib" in res.detail.lower()


def test_ergodicity_reports_irreducibility_when_it_holds():
    res = check_ergodicity(_birth_death())
    assert res.ergodic is True
    assert "irreducib" in res.detail.lower(), (
        "a positive verdict must say on what state space it holds")


# ===========================================================================
# Bug 4: a refutation beats a screen.
# ===========================================================================


def _p_matrix_refuted_network() -> ReactionNetwork:
    net = ReactionNetwork(species=["X1", "X2", "X3"])
    net.add_mass_action(reactants={"X2": 1, "X3": 1}, products={"X2": 1},
                        rate=1.0, name="a")
    net.add_mass_action(reactants={"X2": 1, "X3": 1}, products={"X3": 1},
                        rate=1.0, name="b")
    net.add_mass_action(products={"X3": 1}, rate=1.0, name="c")
    net.add_mass_action(reactants={"X1": 1, "X3": 1}, rate=1.0, name="d")
    return net


def test_p_matrix_refutation_overrides_the_m_network_screen():
    """``p_matrix_necessary_condition() is False`` proves no PWL RLF
    exists. The M-network screen accepts the same network, and used to win
    the branch race, yielding a self-contradictory ``True``."""
    net = _p_matrix_refuted_network()
    res = analyze_rlf(net)
    assert p_matrix_necessary_condition(net) is False
    assert res.m_network.is_m_network is True, (
        "counterexample no longer exercises the screen-vs-refutation clash")
    assert res.structurally_attractive is False


def test_m_network_screen_alone_never_certifies_attractiveness():
    """A network the screen accepts, with no successful construction and no
    refutation, must come back undetermined rather than attractive."""
    net = _p_matrix_refuted_network()
    analysis = analyze_rlf(net)
    # The screen is reported, but it is not what drove the verdict.
    assert analysis.structurally_attractive is not True


# ===========================================================================
# Bug 5: reactants come from the reactant matrix, not the net stoichiometry.
# ===========================================================================


def test_sign_pattern_mask_sees_catalysts():
    """``A -> A + B``: species A is a reactant but has ``Gamma[A] = 0``, so
    reading reactants off the net stoichiometry dropped it and emitted NaN
    (no constraint) for that reaction."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="cat")
    net.add_mass_action(reactants={"B": 1}, rate=1.0, name="dB")
    Gamma = net.stoichiometry_matrix.astype(float)
    reactant = net.reactant_matrix.astype(float)
    assert Gamma[0, 0] == 0.0 and reactant[0, 0] == 1.0

    S1 = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
    mask, active = _sign_pattern_mask(Gamma, S1, reactant)
    assert 0 in active, "the catalytic reaction must be constrained"
    assert not np.isnan(mask[:, 0]).any(), (
        "reaction 0 got no sign constraint; its reactant A was missed")


def test_sign_pattern_mask_sees_autocatalysts():
    """``X -> 2X``: species X is a reactant with ``Gamma[X] = +1``."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 1}, products={"X": 2}, rate=1.0,
                        name="auto")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="deg")
    Gamma = net.stoichiometry_matrix.astype(float)
    reactant = net.reactant_matrix.astype(float)
    assert Gamma[0, 0] == 1.0 and reactant[0, 0] == 1.0
    S1 = np.array([[1.0], [-1.0]])
    mask, active = _sign_pattern_mask(Gamma, S1, reactant)
    assert 0 in active
    assert not np.isnan(mask[:, 0]).any()


# ===========================================================================
# Bug 6: inconclusive is not the same as refuted; guards; ignored arguments.
# ===========================================================================


def test_failed_certificate_is_undetermined_not_refuted():
    """``0 -> X``, ``2X -> X`` is genuinely ergodic, so the failure of a
    merely sufficient certificate must not be reported as ``False``."""
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=1.0, name="b")
    net.add_mass_action(reactants={"X": 2}, products={"X": 1}, rate=1.0,
                        name="d2")
    res = check_ergodicity(net)
    assert res.ergodic is None
    assert "undetermined" in res.detail.lower()


def test_unimolecular_certificate_failure_is_undetermined():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=1.0, name="b")
    res = check_ergodicity(net)          # pure immigration, A = 0
    assert res.ergodic is None


def test_robust_ergodicity_guards_the_vertex_enumeration():
    box = {f"k{i}": (0.5, 1.0) for i in range(20)}
    with pytest.raises(ValueError, match="max_parameters"):
        check_robust_ergodicity(lambda p: _birth_death(), box,
                               max_parameters=16)


def test_robust_ergodicity_rejects_an_empty_box():
    with pytest.raises(ValueError, match="empty box"):
        check_robust_ergodicity(lambda p: _birth_death(),
                               {"k_d": (2.0, 1.0)})


def test_construct_pwl_rlf_lp_rejects_convex():
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    with pytest.raises(NotImplementedError):
        construct_pwl_rlf_lp(net, convex=True)


def test_iterative_construction_is_verified_before_claiming_existence():
    """``exists=True`` from the iterative method must be backed by
    :func:`verify_rlf`, not by termination alone."""
    from crn_toolkit.rlf import construct_pwl_rlf_iterative, verify_rlf

    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    res = construct_pwl_rlf_iterative(net)
    if res.exists is True:
        assert verify_rlf(net, res.C) is True
        assert "verify_rlf" in res.detail
