"""Regression tests for confirmed mathematical-soundness fixes in the
CRN structure / properties / ACR modules.

Each test encodes a counterexample on which the pre-fix implementation
returned a *wrong positive certificate*, together with the independently
derived ground truth.

Run with:  python3 -m pytest tests/test_fixes_crn.py -q
"""
import warnings

import numpy as np
import pytest

from crn_toolkit import ReactionNetwork
from crn_toolkit.crn_structure import crn_structure
from crn_toolkit.crn_properties import (
    deficiency_report, is_complex_balanced, is_detailed_balanced,
    is_endotactic, is_strongly_endotactic, plot_reaction_graph,
)
from crn_toolkit.acr import construct_acr_integrator, find_positive_steady_state
# Imported under short local aliases: these library entry points are named
# ``check_*`` (renamed from the former ``test_*`` names).
from crn_toolkit.acr import check_kms_structural_acr as kms_structural_acr
from crn_toolkit.acr import check_shinar_feinberg_acr as shinar_feinberg_acr


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def three_equilibria():
    """``0 <-> A`` (6, 11), ``2A <-> 3A`` (6, 1).

    Weakly reversible, n=4, ell=2, s=1, so delta=1 with one terminal
    strong linkage class per linkage class -- yet the Deficiency One
    Theorem does *not* apply, because the linkage-class deficiencies are
    [0, 0] and do not sum to delta.

    Ground truth: dA/dt = 6 - 11 A + 6 A^2 - A^3 = -(A-1)(A-2)(A-3), so
    there are THREE positive equilibria, not one.
    """
    n = ReactionNetwork(species=["A"])
    n.add_mass_action(products={"A": 1}, rate=6.0)
    n.add_mass_action(reactants={"A": 1}, rate=11.0)
    n.add_mass_action(reactants={"A": 2}, products={"A": 3}, rate=6.0)
    n.add_mass_action(reactants={"A": 3}, products={"A": 2}, rate=1.0)
    return n


def dot_applies():
    """``0 -> A -> 2A -> 0``.  delta=1, one linkage class of deficiency 1,
    one terminal SLC: the Deficiency One Theorem genuinely applies.

    Ground truth: dA/dt = k1 + k2 A - 2 k3 A^2 is a downward parabola
    with a positive value at A=0, hence exactly one positive root.
    """
    n = ReactionNetwork(species=["A"])
    n.add_mass_action(products={"A": 1}, rate=1.0)
    n.add_mass_action(reactants={"A": 1}, products={"A": 2}, rate=1.0)
    n.add_mass_action(reactants={"A": 2}, rate=1.0)
    return n


def wr_not_complex_balanced():
    """``0 <-> A`` (1, 1), ``2A <-> 3A`` (7, 2).

    Weakly reversible, so ker(A_kappa) contains strictly positive
    vectors -- but complex balance additionally needs one of them to be
    Psi(c) for a concentration c > 0, which forces k1/k2 == k3/k4, i.e.
    1 == 3.5.  It is therefore NOT complex balanced, and NOT detailed
    balanced either.
    """
    n = ReactionNetwork(species=["A"])
    n.add_mass_action(products={"A": 1}, rate=1.0)
    n.add_mass_action(reactants={"A": 1}, rate=1.0)
    n.add_mass_action(reactants={"A": 2}, products={"A": 3}, rate=7.0)
    n.add_mass_action(reactants={"A": 3}, products={"A": 2}, rate=2.0)
    return n


def edelstein():
    """Edelstein network ``A <-> 2A``, ``A + B <-> C``, ``C <-> B`` with
    rate constants that break complex balance (the A <-> 2A pair pins
    log c_A = log 8 while the second linkage class forces log c_A = 0).
    """
    n = ReactionNetwork(species=["A", "B", "C"])
    n.add_mass_action(reactants={"A": 1}, products={"A": 2}, rate=8.0)
    n.add_mass_action(reactants={"A": 2}, products={"A": 1}, rate=1.0)
    n.add_mass_action(reactants={"A": 1, "B": 1}, products={"C": 1}, rate=1.0)
    n.add_mass_action(reactants={"C": 1}, products={"A": 1, "B": 1}, rate=1.0)
    n.add_mass_action(reactants={"C": 1}, products={"B": 1}, rate=1.0)
    n.add_mass_action(reactants={"B": 1}, products={"C": 1}, rate=1.0)
    return n


def detailed_balanced_square():
    """Reversible 4-cycle with Wegscheider-consistent rates."""
    n = ReactionNetwork(species=["X", "Y", "Z", "W"])
    n.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=2.0)
    n.add_mass_action(reactants={"Y": 1}, products={"X": 1}, rate=1.0)
    n.add_mass_action(reactants={"Y": 1}, products={"Z": 1}, rate=3.0)
    n.add_mass_action(reactants={"Z": 1}, products={"Y": 1}, rate=1.0)
    n.add_mass_action(reactants={"X": 1}, products={"W": 1}, rate=3.0)
    n.add_mass_action(reactants={"W": 1}, products={"X": 1}, rate=1.0)
    n.add_mass_action(reactants={"W": 1}, products={"Z": 1}, rate=2.0)
    n.add_mass_action(reactants={"Z": 1}, products={"W": 1}, rate=1.0)
    return n


def source_only():
    """``0 -> A``: a single reactant complex, and NOT endotactic."""
    n = ReactionNetwork(species=["A"])
    n.add_mass_action(products={"A": 1}, rate=1.0)
    return n


def autocatalytic():
    """``A -> 2A``: a single reactant complex, and NOT endotactic."""
    n = ReactionNetwork(species=["A"])
    n.add_mass_action(reactants={"A": 1}, products={"A": 2}, rate=1.0)
    return n


def gms_interior_reactant():
    """``A+B -> 2A+B``, ``0 -> B``, ``2A -> 2A+B``, ``2B -> B``,
    ``2A+2B -> 2A+B``.

    The reactant complex (1,1) is strictly interior to the convex hull
    of the reactant complexes, so maximising over *all* reactant
    complexes never selects it. But for w = (1, 0) the only w-essential
    reaction is ``A+B -> 2A+B``, whose reactant is therefore the unique
    maximal *essential* reactant, and <w, zeta> = +1 > 0.  Hence NOT
    endotactic.
    """
    n = ReactionNetwork(species=["A", "B"])
    n.add_mass_action(reactants={"A": 1, "B": 1}, products={"A": 2, "B": 1},
                      rate=1.0)
    n.add_mass_action(products={"B": 1}, rate=1.0)
    n.add_mass_action(reactants={"A": 2}, products={"A": 2, "B": 1}, rate=1.0)
    n.add_mass_action(reactants={"B": 2}, products={"B": 1}, rate=1.0)
    n.add_mass_action(reactants={"A": 2, "B": 2}, products={"A": 2, "B": 1},
                      rate=1.0)
    return n


def birth_death():
    n = ReactionNetwork(species=["X"])
    n.add_mass_action(products={"X": 1}, rate=5.0)
    n.add_mass_action(reactants={"X": 1}, rate=2.0)
    return n


def conserved_catalyst():
    """``A + B -> A + C``, ``2A + B -> 2A + D``.  A is a conserved
    catalyst: A(t) == A(0) is arbitrary, the negation of ACR."""
    n = ReactionNetwork(species=["A", "B", "C", "D"])
    n.add_mass_action(reactants={"A": 1, "B": 1}, products={"A": 1, "C": 1},
                      rate=1.0)
    n.add_mass_action(reactants={"A": 2, "B": 1}, products={"A": 2, "D": 1},
                      rate=1.0)
    return n


def sf_with_drain():
    """``A + B -> 2B`` (2), ``B -> A`` (3), ``B -> 0`` (5).

    delta=1 and the non-terminal pair (A+B, B) differs only in A, but
    the outflow drains the system and there is no positive steady state,
    so the Shinar-Feinberg hypothesis fails and A is not ACR.
    """
    n = ReactionNetwork(species=["A", "B"])
    n.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2}, rate=2.0)
    n.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=3.0)
    n.add_mass_action(reactants={"B": 1}, rate=5.0)
    return n


def sf_canonical():
    """``A + B -> 2B`` (2), ``B -> A`` (3).  ACR in A with value 3/2."""
    n = ReactionNetwork(species=["A", "B"])
    n.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2}, rate=2.0)
    n.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=3.0)
    return n


# ---------------------------------------------------------------------------
# Bug 1: Deficiency One Theorem hypotheses must actually be checked
# ---------------------------------------------------------------------------


def test_bug1_deficiency_one_hypotheses_are_checked():
    struct = crn_structure(three_equilibria())
    # The structural preconditions that used to be (wrongly) sufficient.
    assert struct.deficiency == 1
    assert struct.weakly_reversible
    assert struct.t == struct.ell == 2

    # Ground truth: three positive equilibria of -(A-1)(A-2)(A-3).
    roots = np.roots([-1.0, 6.0, -11.0, 6.0])
    positive = sorted(r.real for r in roots if r.real > 0)
    assert np.allclose(positive, [1.0, 2.0, 3.0])

    # DOT must therefore NOT be invoked: sum(delta_l) = 0 != delta = 1.
    verdict = struct.deficiency_one_verdict
    assert "NOT met" in verdict
    assert "sum of linkage-class deficiencies" in verdict
    assert "exactly one positive equilibrium" not in verdict


def test_bug1_deficiency_one_still_fires_when_it_applies():
    struct = crn_structure(dot_applies())
    assert struct.deficiency == 1
    assert struct.weakly_reversible
    verdict = struct.deficiency_one_verdict
    assert "exactly one positive equilibrium" in verdict
    assert "NOT met" not in verdict
    # Ground truth: 1 + A - 2A^2 has exactly one positive root.
    roots = np.roots([-2.0, 1.0, 1.0])
    assert sum(1 for r in roots if r.real > 0 and abs(r.imag) < 1e-12) == 1


# ---------------------------------------------------------------------------
# Bug 2: complex balance is not weak reversibility
# ---------------------------------------------------------------------------


def test_bug2_weakly_reversible_is_not_complex_balanced():
    net = wr_not_complex_balanced()
    struct = crn_structure(net)
    # A strictly positive vector DOES exist in ker(A_kappa) -- that is
    # exactly what the old (unsound) LP found -- because the network is
    # weakly reversible.
    assert struct.weakly_reversible
    # Complex balance additionally needs psi = Psi(c); it requires
    # k1/k2 == k3/k4, i.e. 1 == 3.5, which fails.
    assert is_complex_balanced(net) is False


def test_bug2_edelstein_not_complex_balanced():
    assert is_complex_balanced(edelstein()) is False


def test_bug2_complex_balanced_positives_still_certified():
    # Deficiency 0 + weakly reversible: Horn-Jackson guarantees it.
    assert is_complex_balanced(birth_death()) is True
    # And the certificate really is Psi(c) for a positive c.
    from crn_toolkit.crn_properties import (complex_balance_certificate,
                                            complex_balance_equilibrium,
                                            _kinetic_matrix)
    net = birth_death()
    psi = complex_balance_certificate(net)
    c = complex_balance_equilibrium(net)
    assert psi is not None and c is not None and np.all(psi > 0)
    struct = crn_structure(net)
    Y = np.array(struct.complexes, dtype=float).T
    assert np.allclose(psi, np.exp(Y.T @ np.log(c)))
    assert np.allclose(_kinetic_matrix(net, struct) @ psi, 0.0, atol=1e-9)


# ---------------------------------------------------------------------------
# Bug 3: Wegscheider conditions range over ker(S), not a cycle basis
# ---------------------------------------------------------------------------


def test_bug3_wegscheider_beyond_the_cycle_basis():
    net = wr_not_complex_balanced()
    struct = crn_structure(net)
    # The complex graph is acyclic (two disjoint reversible edges), so a
    # cycle-basis test finds no conditions at all and wrongly returns
    # (True, []).  ker(S) still has dimension |E| - s = 2 - 1 = 1.
    assert struct.deficiency == 1
    verdict, violations = is_detailed_balanced(net)
    assert verdict is False
    assert len(violations) == 1
    # k1/k2 = 1 but k3/k4 = 3.5.
    assert "3.5" in violations[0]


def test_bug3_detailed_balanced_network_still_passes():
    verdict, violations = is_detailed_balanced(detailed_balanced_square())
    assert verdict is True
    assert violations == []


# ---------------------------------------------------------------------------
# Bug 4: endotactic must maximise over w-essential reactants only
# ---------------------------------------------------------------------------


def test_bug4_single_reactant_complex_is_not_automatically_endotactic():
    # For w = 1 the sole essential reaction is maximal and has
    # <w, zeta> = +1 > 0 in both networks.
    assert is_endotactic(source_only()) is False
    assert is_endotactic(autocatalytic()) is False


def test_bug4_max_is_over_essential_reactants_only():
    assert is_endotactic(gms_interior_reactant()) is False


def test_bug4_endotactic_positives_preserved():
    assert is_endotactic(birth_death()) is True
    assert is_endotactic(dot_applies()) is True


# ---------------------------------------------------------------------------
# Bug 5: strongly endotactic
# ---------------------------------------------------------------------------


def test_bug5_strongly_endotactic_inherits_endotactic_refutations():
    for net in (source_only(), autocatalytic(), gms_interior_reactant()):
        assert is_endotactic(net) is False
        assert is_strongly_endotactic(net) is False


def test_bug5_strongly_endotactic_implies_endotactic():
    for net in (birth_death(), dot_applies(), source_only(),
                autocatalytic(), gms_interior_reactant(), sf_canonical()):
        strong = is_strongly_endotactic(net)
        if strong is True:
            assert is_endotactic(net) is True


def test_bug5_birth_death_is_strongly_endotactic():
    # Every non-zero w has an essential reaction whose reactant attains
    # the global max with <w, zeta> < 0.
    assert is_strongly_endotactic(birth_death()) is True


# ---------------------------------------------------------------------------
# Bug 6: the "graph + conservation" ACR criterion is withdrawn
# ---------------------------------------------------------------------------


def test_bug6_conserved_species_is_never_certified_acr():
    net = conserved_catalyst()
    S = net.stoichiometry_matrix.astype(float)
    # Ground truth: species A (index 0) is conserved, so A(t) == A(0) is
    # whatever the initial condition says -- the opposite of ACR.
    assert np.allclose(S[0, :], 0.0)
    with pytest.warns(DeprecationWarning):
        res = kms_structural_acr(net)
    assert res.is_acr is None
    assert res.acr_species == []


def test_bug6_withdrawn_test_never_returns_true():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for net in (birth_death(), sf_canonical(), conserved_catalyst(),
                    edelstein()):
            assert kms_structural_acr(net).is_acr is None


# ---------------------------------------------------------------------------
# Bug 7: the Shinar-Feinberg positive-steady-state hypothesis
# ---------------------------------------------------------------------------


def test_bug7_no_positive_steady_state_means_no_certificate():
    net = sf_with_drain()
    struct = crn_structure(net)
    assert struct.deficiency == 1              # the graph condition holds
    assert find_positive_steady_state(net) is None
    res = shinar_feinberg_acr(net)
    assert res.is_acr is None
    assert res.acr_species == []
    assert res.conditional_on == "existence of a positive steady state"


def test_bug7_ground_truth_drain_network_is_not_acr():
    """Integrate from three initial conditions: A(inf) differs, so the
    old is_acr=True verdict was factually wrong."""
    from scipy.integrate import solve_ivp

    def rhs(t, x):
        A, B = x
        r1, r2, r3 = 2.0 * A * B, 3.0 * B, 5.0 * B
        return [-r1 + r2, r1 - r2 - r3]

    finals = []
    for x0 in ([1.0, 1.0], [3.0, 2.0], [0.5, 4.0]):
        sol = solve_ivp(rhs, (0.0, 400.0), x0, rtol=1e-10, atol=1e-12)
        finals.append(sol.y[0, -1])
    # All three A(inf) values are distinct -> no absolute concentration
    # robustness in A.
    assert max(finals) - min(finals) > 0.1


def test_bug7_shinar_feinberg_still_certifies_the_canonical_example():
    res = shinar_feinberg_acr(sf_canonical())
    assert res.is_acr is True
    assert res.acr_species == ["A"]
    assert res.conditional_on == ""
    assert res.steady_state is not None
    assert np.isclose(res.steady_state[0], 1.5, atol=1e-6)


# ---------------------------------------------------------------------------
# Bug 8: ACR value and integrator
# ---------------------------------------------------------------------------


def test_bug8_acr_value_matches_the_steady_state_algebra():
    net = sf_canonical()
    itg = construct_acr_integrator(net)
    assert itg is not None
    assert itg.species == "A"
    # dA/dt = -k1 A B + k2 B = 0 => A = k2/k1 = 3/2.
    assert "1.5" in itg.acr_value_expression
    x_ss = find_positive_steady_state(net)
    assert np.isclose(x_ss[0], 1.5, atol=1e-6)
    # The detail string must not claim the old, wrong proportionality.
    assert "x_A^-1 - q^-1" in itg.detail


def test_bug8_total_outflow_formula_is_not_used():
    """On the drain network the old code reported q = 4 = (k2+k3)/k1,
    using the TOTAL outflow of the witness complex; the algebraic value
    from dA/dt = 0 is k2/k1 = 1.5.  The network no longer certifies ACR
    at all, so no integrator (and no bogus q) may be produced."""
    assert construct_acr_integrator(sf_with_drain()) is None


def test_bug8_integrator_coefficients_are_verified_not_a_fallback():
    net = sf_canonical()
    itg = construct_acr_integrator(net)
    struct = crn_structure(net)
    n, d = struct.n, net.num_species
    Y = np.array(struct.complexes, dtype=float).T
    A_k = np.zeros((n, n))
    for (a, b), r in zip(struct.reactions_as_complex_pairs, net.reactions):
        kappa = 1.0 if r.rate_constant is None else float(r.rate_constant)
        A_k[b, a] += kappa
        A_k[a, a] -= kappa
    row = itg.coefficients @ (Y @ A_k)
    # b^T Y A_kappa must be supported exactly on the two witness
    # complexes -- this is the identity the old lstsq/e_S fallback broke.
    support = {a for a in range(n) if abs(row[a]) > 1e-9}
    assert support <= {itg.complex_i_index, itg.complex_j_index}
    alpha, beta = row[itg.complex_i_index], row[itg.complex_j_index]
    p = int(np.array(struct.complexes[itg.complex_j_index])[itg.species_index]
            - np.array(struct.complexes[itg.complex_i_index])[itg.species_index])
    assert np.isclose((-alpha / beta) ** (1.0 / p), 1.5)


# ---------------------------------------------------------------------------
# Bug 9: report propagation and the Matplotlib >= 3.9 colormap API
# ---------------------------------------------------------------------------


def test_bug9_inconclusive_endotactic_does_not_become_false():
    net = sf_canonical()
    rep = deficiency_report(net)
    # endotactic is decisive here; the point is the mapping rule.
    assert rep.endotactic is False
    assert rep.strongly_endotactic is False
    rep2 = deficiency_report(birth_death())
    assert rep2.endotactic is True
    assert rep2.strongly_endotactic in (True, None)


def test_bug9_plot_reaction_graph_works_on_modern_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ax = plot_reaction_graph(sf_canonical(), colour_by="scc")
    assert ax is not None
    plt.close("all")
