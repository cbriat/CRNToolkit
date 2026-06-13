"""Tests for CRN structural and algebraic properties.

Run with:  python3 tests/test_crn_properties.py
"""
import matplotlib

matplotlib.use("Agg")
import numpy as np

from cme_toolkit import (
    ReactionNetwork,
    deficiency_report, plot_reaction_graph,
    is_complex_balanced, is_consistent, is_detailed_balanced,
    is_endotactic, is_reversible, is_strongly_endotactic,
    is_weakly_reversible, linkage_class_deficiencies,
    complex_balance_certificate,
)

_checks = 0


def check(cond, msg):
    global _checks
    assert cond, f"FAILED: {msg}"
    _checks += 1


def birth_death(b=5.0, d=2.0):
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=b)
    net.add_mass_action(reactants={"X": 1}, rate=d)
    return net


def three_cycle():
    """X -> Y -> Z -> X: WR, not reversible, complex-balanced (HJ),
    NOT detailed-balanced."""
    net = ReactionNetwork(species=["X", "Y", "Z"])
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=1.0)
    net.add_mass_action(reactants={"Y": 1}, products={"Z": 1}, rate=1.0)
    net.add_mass_action(reactants={"Z": 1}, products={"X": 1}, rate=1.0)
    return net


def sf_canonical():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"B": 2}, rate=2.0)
    net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=3.0)
    return net


def reversible_square_balanced():
    """A reversible 4-cycle X <-> Y, Y <-> Z, X <-> W, W <-> Z, with
    rate constants chosen so Wegscheider holds. Should be
    detailed-balanced.
    """
    net = ReactionNetwork(species=["X", "Y", "Z", "W"])
    # X <-> Y
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=2.0)
    net.add_mass_action(reactants={"Y": 1}, products={"X": 1}, rate=1.0)
    # Y <-> Z
    net.add_mass_action(reactants={"Y": 1}, products={"Z": 1}, rate=3.0)
    net.add_mass_action(reactants={"Z": 1}, products={"Y": 1}, rate=1.0)
    # X <-> W
    net.add_mass_action(reactants={"X": 1}, products={"W": 1}, rate=3.0)
    net.add_mass_action(reactants={"W": 1}, products={"X": 1}, rate=1.0)
    # W <-> Z
    # Wegscheider: around the cycle X->Y->Z->W->X, product of forward
    # rates must equal product of backward. fwd: 2*3*?*1 = 6*k_WZ.
    # bwd: 1*1*1*3 = 3. So k_WZ = 1/2.
    net.add_mass_action(reactants={"W": 1}, products={"Z": 1}, rate=2.0)
    net.add_mass_action(reactants={"Z": 1}, products={"W": 1}, rate=1.0)
    return net


def reversible_violating_wegscheider():
    """Same network as above but with rates that violate Wegscheider.
    Should be reversible and complex-balanced (still WR, deficiency 0,
    so Horn-Jackson applies) but NOT detailed-balanced.
    """
    net = ReactionNetwork(species=["X", "Y", "Z", "W"])
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=2.0)
    net.add_mass_action(reactants={"Y": 1}, products={"X": 1}, rate=1.0)
    net.add_mass_action(reactants={"Y": 1}, products={"Z": 1}, rate=3.0)
    net.add_mass_action(reactants={"Z": 1}, products={"Y": 1}, rate=1.0)
    net.add_mass_action(reactants={"X": 1}, products={"W": 1}, rate=3.0)
    net.add_mass_action(reactants={"W": 1}, products={"X": 1}, rate=1.0)
    net.add_mass_action(reactants={"W": 1}, products={"Z": 1}, rate=5.0)  # wrong
    net.add_mass_action(reactants={"Z": 1}, products={"W": 1}, rate=1.0)
    return net


# ---------------------------------------------------------------------------
# Weak reversibility / reversibility
# ---------------------------------------------------------------------------


def test_weakly_reversible_predicates():
    check(is_weakly_reversible(birth_death()),
          "birth-death is weakly reversible")
    check(is_weakly_reversible(three_cycle()),
          "3-cycle is weakly reversible")
    check(not is_weakly_reversible(sf_canonical()),
          "SF canonical is not weakly reversible")


def test_reversible_predicates():
    check(is_reversible(birth_death()), "birth-death is reversible")
    check(not is_reversible(three_cycle()),
          "3-cycle is NOT reversible (one-way arrows)")
    check(not is_reversible(sf_canonical()),
          "SF canonical is not reversible")
    check(is_reversible(reversible_square_balanced()),
          "4-cycle with all reverses is reversible")


# ---------------------------------------------------------------------------
# Consistency
# ---------------------------------------------------------------------------


def test_consistency():
    check(is_consistent(birth_death()), "birth-death is consistent")
    check(is_consistent(three_cycle()), "3-cycle is consistent")
    check(is_consistent(sf_canonical()), "SF canonical is consistent")


# ---------------------------------------------------------------------------
# Complex balance
# ---------------------------------------------------------------------------


def test_complex_balance_horn_jackson():
    check(is_complex_balanced(birth_death()),
          "birth-death is complex-balanced (Horn-Jackson)")
    check(is_complex_balanced(three_cycle()),
          "3-cycle is complex-balanced (HJ)")


def test_complex_balance_sf_canonical_false():
    res = is_complex_balanced(sf_canonical())
    check(res is False or res is None,
          "SF canonical is NOT complex-balanced (no positive vector "
          "in ker A_kappa)")


def test_complex_balance_certificate():
    psi = complex_balance_certificate(birth_death())
    check(psi is not None and np.all(psi > 0),
          "birth-death has a positive vector in ker(A_kappa)")
    # Verify A_kappa @ psi == 0.
    from cme_toolkit.crn_properties import _kinetic_matrix
    from cme_toolkit.crn_structure import crn_structure
    A_k = _kinetic_matrix(birth_death(), crn_structure(birth_death()))
    check(np.allclose(A_k @ psi, 0.0, atol=1e-7),
          "A_kappa @ psi = 0 for the certificate")


# ---------------------------------------------------------------------------
# Detailed balance
# ---------------------------------------------------------------------------


def test_detailed_balance_simple_reversible():
    """Birth-death is reversible with one trivial 2-cycle; Wegscheider
    around a 2-cycle is automatic (forward * 1 = backward * 1 only if
    nothing to multiply; the cycle is just X <-> 0). Should pass."""
    res, viol = is_detailed_balanced(birth_death())
    check(res, "birth-death satisfies detailed balance trivially")
    check(viol == [], "no violations reported")


def test_detailed_balance_irreversible_fails():
    res, viol = is_detailed_balanced(three_cycle())
    check(not res, "3-cycle is not detailed-balanced (not reversible)")


def test_detailed_balance_wegscheider():
    res, viol = is_detailed_balanced(reversible_square_balanced())
    check(res, "balanced 4-cycle satisfies Wegscheider")
    check(viol == [], "no Wegscheider violations")
    res, viol = is_detailed_balanced(reversible_violating_wegscheider())
    check(not res, "unbalanced 4-cycle FAILS Wegscheider")
    check(len(viol) >= 1, "at least one violation is reported")
    # Violation message mentions the offending cycle.
    check(any("k+" in v or "ratio" in v.lower() or "cycle" in v.lower()
              for v in viol),
          "violation message describes the cycle")


# ---------------------------------------------------------------------------
# Endotactic
# ---------------------------------------------------------------------------


def test_endotactic_reversible_birth_death():
    check(is_endotactic(birth_death()),
          "birth-death is endotactic")


def test_endotactic_three_cycle():
    check(is_endotactic(three_cycle()), "3-cycle is endotactic")


def test_endotactic_sf_not():
    check(not is_endotactic(sf_canonical()),
          "SF canonical is NOT endotactic")


def test_strongly_endotactic_birth_death():
    check(is_strongly_endotactic(birth_death()) in (True, None),
          "birth-death is strongly endotactic or test inconclusive")


# ---------------------------------------------------------------------------
# Linkage class deficiencies
# ---------------------------------------------------------------------------


def test_linkage_class_deficiencies():
    lc = linkage_class_deficiencies(sf_canonical())
    check(len(lc) == 2, "SF canonical has two linkage classes")
    check(sum(lc) == 0,
          "per-LC deficiencies sum to 0 for SF canonical (each LC is "
          "deficiency 0; the network deficiency 1 comes from rank "
          "deficit across LCs)")


def test_linkage_class_deficiencies_birth_death():
    lc = linkage_class_deficiencies(birth_death())
    check(lc == [0], "birth-death has 1 LC with deficiency 0")


# ---------------------------------------------------------------------------
# Deficiency report
# ---------------------------------------------------------------------------


def test_deficiency_report_birth_death():
    r = deficiency_report(birth_death())
    check(r.weakly_reversible, "report flags birth-death WR")
    check(r.reversible, "report flags birth-death reversible")
    check(r.consistent, "report flags birth-death consistent")
    check(r.structurally_complex_balanced, "report flags structural CB")
    check(r.algebraically_complex_balanced, "report flags algebraic CB")
    check(r.detailed_balanced, "report flags detailed balance")
    check(r.endotactic, "report flags endotactic")
    s = r.summary()
    check("Horn-Jackson DZT" in s,
          "summary mentions Horn-Jackson DZT in CB detail")


def test_deficiency_report_sf_canonical():
    r = deficiency_report(sf_canonical())
    check(not r.weakly_reversible, "SF report: not WR")
    check(not r.reversible, "SF report: not reversible")
    check(r.consistent, "SF report: consistent")
    check(r.structure.deficiency == 1, "SF report: deficiency 1")
    check(not r.structurally_complex_balanced, "SF: not structural CB")
    check(r.algebraically_complex_balanced is False,
          "SF: algebraic CB explicitly False")


def test_deficiency_report_wegscheider_violation():
    r = deficiency_report(reversible_violating_wegscheider())
    check(r.weakly_reversible, "violation network is still WR")
    check(r.reversible, "violation network is still reversible")
    check(r.structurally_complex_balanced,
          "structural CB still holds (deficiency 0 + WR)")
    check(not r.detailed_balanced,
          "Wegscheider failure detected -> not detailed-balanced")
    check(len(r.wegscheider_violations) >= 1,
          "violations reported")


# ---------------------------------------------------------------------------
# Reaction graph plot
# ---------------------------------------------------------------------------


def test_reaction_graph_plot_runs():
    ax = plot_reaction_graph(three_cycle(), colour_by="scc")
    check(ax is not None, "plot_reaction_graph returns an axes")
    import matplotlib.pyplot as plt
    plt.close("all")
    ax = plot_reaction_graph(sf_canonical(), colour_by="linkage")
    check(ax is not None, "plot works with colour_by='linkage'")
    plt.close("all")


def main():
    tests = [
        test_weakly_reversible_predicates,
        test_reversible_predicates,
        test_consistency,
        test_complex_balance_horn_jackson,
        test_complex_balance_sf_canonical_false,
        test_complex_balance_certificate,
        test_detailed_balance_simple_reversible,
        test_detailed_balance_irreversible_fails,
        test_detailed_balance_wegscheider,
        test_endotactic_reversible_birth_death,
        test_endotactic_three_cycle,
        test_endotactic_sf_not,
        test_strongly_endotactic_birth_death,
        test_linkage_class_deficiencies,
        test_linkage_class_deficiencies_birth_death,
        test_deficiency_report_birth_death,
        test_deficiency_report_sf_canonical,
        test_deficiency_report_wegscheider_violation,
        test_reaction_graph_plot_runs,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\nAll CRN-properties tests passed ({_checks} checks).")


if __name__ == "__main__":
    main()
