"""Comprehensive tests for robust and structural stability methods:

* Sign-, interval-, robust-, and structural-ergodicity (Briat-Khammash
  2021, *IEEE TAC* **66**(5):2087--2102) using sign matrices, interval
  matrices, and parameter-dependent matrices.
* BDC decomposition and structural Hurwitz analysis (Blanchini &
  Giordano, *Automatica* 2014, 2017).
* Dual reaction networks (Blanchini & Giordano, *IEEE L-CSS*
  **6**:488--493, 2022).
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np

from cme_toolkit import (
    ReactionNetwork,
    bdc_decomposition,
    characteristic_matrix,
    dual_is_structurally_stable,
    dual_network,
    is_structurally_stable_bdc,
    sign_pattern_matrix,
    structural_non_singularity,
    check_ergodicity,
    check_interval_ergodicity,
    check_robust_ergodicity,
    check_sign_ergodicity,
    check_structural_ergodicity,
)


PASS = []


def check(cond: bool, label: str) -> None:
    """Record, report and enforce a single assertion.

    Raising (rather than only collecting into ``PASS``) is what makes these
    checks meaningful under pytest, which calls the ``test_*`` functions
    directly and never reaches ``main()``.
    """
    cond = bool(cond)
    PASS.append(cond)
    tag = "ok " if cond else "FAIL"
    print(f"  {tag} {label}")
    if not cond:
        raise AssertionError(label)


# ===========================================================================
# Part 1: Briat-Khammash 2021 -- sign, interval, parameter-dependent
# ===========================================================================


# ---------------------------------------------------------------------------
# Test 1.1: sign-ergodicity on a unimolecular birth-death chain
# ---------------------------------------------------------------------------


def test_sign_ergodicity_birth_death():
    print("\n[1.1] Sign-ergodicity on birth-death:")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=2.0, name="b")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="d")
    sgn = sign_pattern_matrix(net)
    check(sgn.shape == (1, 1), "sign pattern matrix shape correct")
    check(int(sgn[0, 0]) == -1, "diagonal entry is negative (sign = -1)")

    r = check_sign_ergodicity(net)
    check(r.ergodic is True, "sign-ergodic per Briat-Khammash Prop 23")
    check("Briat-Khammash" in r.method, "method tagged Briat-Khammash")


# ---------------------------------------------------------------------------
# Test 1.2: sign-ergodicity for two-species cascade
# ---------------------------------------------------------------------------


def test_sign_ergodicity_cascade():
    print("\n[1.2] Sign-ergodicity on a two-species cascade X -> Y -> 0:")
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 1}, rate=1.0, name="bX")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="dX")
    net.add_mass_action(reactants={"X": 1}, products={"X": 1, "Y": 1},
                        rate=1.0, name="kxy")
    net.add_mass_action(reactants={"Y": 1}, rate=1.0, name="dY")

    sgn = sign_pattern_matrix(net)
    check(sgn.shape == (2, 2), "2x2 sign pattern matrix")
    # Diagonal should be negative (degradation dominates)
    check(int(sgn[0, 0]) == -1 and int(sgn[1, 1]) == -1,
          "both diagonal entries negative")
    r = check_sign_ergodicity(net)
    check(r.ergodic is True, "cascade is sign-ergodic")


# ---------------------------------------------------------------------------
# Test 1.3: interval ergodicity -- both bounds Hurwitz
# ---------------------------------------------------------------------------


def test_interval_ergodicity_both_bounds():
    print("\n[1.3] Interval ergodicity with both bounds Hurwitz:")
    net_lo = ReactionNetwork(species=["X"])
    net_lo.add_mass_action(products={"X": 1}, rate=1.0, name="b")
    net_lo.add_mass_action(reactants={"X": 1}, rate=5.0, name="d")
    net_hi = ReactionNetwork(species=["X"])
    net_hi.add_mass_action(products={"X": 1}, rate=10.0, name="b")
    net_hi.add_mass_action(reactants={"X": 1}, rate=0.5, name="d")

    r = check_interval_ergodicity(net_lo, net_hi)
    check(r.ergodic is True,
          "interval ergodic when worst-case death rate is still positive")
    check(r.method.startswith("interval"), "method tagged 'interval'")


# ---------------------------------------------------------------------------
# Test 1.4: interval ergodicity -- worst case NOT Hurwitz
# ---------------------------------------------------------------------------


def test_interval_ergodicity_failure():
    print("\n[1.4] Interval ergodicity should fail when worst case unstable:")
    # Conversion chain X -> Y with no degradation on Y: matrix is
    # marginally stable, A^+ is NOT strictly Hurwitz.
    net_lo = ReactionNetwork(species=["X", "Y"])
    net_lo.add_mass_action(reactants={"X": 1}, products={"Y": 1},
                           rate=1.0, name="conv")
    net_lo.add_mass_action(reactants={"X": 1}, rate=1.0, name="dX")
    net_lo.add_mass_action(products={"X": 1}, rate=1.0, name="bX")
    net_hi = ReactionNetwork(species=["X", "Y"])
    net_hi.add_mass_action(reactants={"X": 1}, products={"Y": 1},
                           rate=5.0, name="conv")
    net_hi.add_mass_action(reactants={"X": 1}, rate=2.0, name="dX")
    net_hi.add_mass_action(products={"X": 1}, rate=1.0, name="bX")
    # Y has no degradation in either network -> matrix has a zero eigenvalue.
    r = check_interval_ergodicity(net_lo, net_hi)
    check(r.ergodic is False,
          "interval ergodicity fails: no Y-degradation makes A^+ "
          "marginally stable (not Hurwitz)")


# ---------------------------------------------------------------------------
# Test 1.5: robust (parameter-dependent) ergodicity
# ---------------------------------------------------------------------------


def test_robust_parameter_dependent():
    print("\n[1.5] Robust (parameter-dependent) ergodicity:")

    def factory(params):
        net = ReactionNetwork(species=["X"])
        net.add_mass_action(products={"X": 1}, rate=params["k_b"], name="b")
        net.add_mass_action(reactants={"X": 1}, rate=params["k_d"], name="d")
        return net

    # k_b in [0.5, 5.0], k_d in [0.5, 2.0]: always Hurwitz (k_d > 0).
    r = check_robust_ergodicity(
        factory, parameter_box={"k_b": (0.5, 5.0), "k_d": (0.5, 2.0)})
    check(r.ergodic is True,
          "robustly ergodic over k_b in [0.5,5], k_d in [0.5,2]")

    # If k_d could be near zero, technically not stable enough.
    # Here we set k_d in [0.001, 2.0] which is still ergodic but with
    # very slow decay; LP should still certify.
    r = check_robust_ergodicity(
        factory, parameter_box={"k_b": (0.5, 5.0), "k_d": (0.001, 2.0)})
    check(r.ergodic is True,
          "robustly ergodic even with very small k_d (Hurwitz at k_d=0.001)")


# ---------------------------------------------------------------------------
# Test 1.6: structural ergodicity
# ---------------------------------------------------------------------------


def test_structural_for_simple_networks():
    print("\n[1.6] Structural ergodicity (no conversion reactions):")
    # Pure birth-death has no conversion: structural iff sign iff LP.
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=2.0, name="b")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="d")
    r = check_structural_ergodicity(net)
    check(r.ergodic is True, "birth-death is structurally ergodic")


# ---------------------------------------------------------------------------
# Test 1.7: certificate consistency -- LP/SDP/copositive hierarchy
# ---------------------------------------------------------------------------


def test_certificate_hierarchy():
    print("\n[1.7] LP <= nq <= SDP <= copositive certificate hierarchy:")
    # Unimolecular: LP always works.
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=2.0, name="b")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="d")
    r = check_ergodicity(net, certificate="auto")
    check(r.ergodic is True and "unimolecular" in r.method,
          "auto certificate picks LP for unimolecular")

    # Bimolecular network needing copositive.
    net2 = ReactionNetwork(species=["X", "Y"])
    net2.add_mass_action(products={"X": 1}, rate=1.0, name="bX")
    net2.add_mass_action(reactants={"X": 1}, rate=0.5, name="dX")
    net2.add_mass_action(reactants={"X": 1}, products={"X": 1, "Y": 1},
                         rate=1.0, name="k")
    net2.add_mass_action(reactants={"Y": 1}, rate=1.0, name="dY")
    net2.add_mass_action(reactants={"X": 1, "Y": 1}, rate=0.5, name="deg")
    r2 = check_ergodicity(net2, certificate="auto")
    check(r2.ergodic is True and "copositive" in r2.method.lower(),
          "auto certificate falls through to copositive for bimolecular")


# ===========================================================================
# Part 2: Blanchini-Giordano BDC decomposition (Automatica 2014, 2017)
# ===========================================================================


# ---------------------------------------------------------------------------
# Test 2.1: BDC decomposition matches stoichiometry x reactant matrix
# ---------------------------------------------------------------------------


def test_bdc_factorisation():
    print("\n[2.1] BDC factorisation: J(x) = B D(x) C:")
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    bdc = bdc_decomposition(net)
    check(bdc.B.shape == (3, 2), "B has shape (n_species, n_reactions)")
    check(bdc.C.shape == (2, 3), "C has shape (n_reactions, n_species)")
    # B should be the stoichiometry matrix.
    expected_B = np.array([[-1, 1], [-1, 1], [1, -1]], dtype=float)
    check(np.allclose(bdc.B, expected_B), "B equals stoichiometry matrix")
    # C should be nu_in^T.
    expected_C = np.array([[1, 1, 0], [0, 0, 1]], dtype=float)
    check(np.allclose(bdc.C, expected_C), "C equals reactant matrix transposed")

    # Reactant pairs.
    check(set(bdc.reactant_pairs) == {(0, 0), (0, 1), (1, 2)},
          "reactant pairs enumerate (reaction, reactant_species)")

    # Jacobian at d=1: J = B C; eigenvalues should have correct sign for
    # stoichiometric subspace.
    J = bdc.jacobian(np.array([1.0, 1.0]))
    check(J.shape == (3, 3), "Jacobian has shape (n_species, n_species)")


# ---------------------------------------------------------------------------
# Test 2.2: structural non-singularity passes on binding and enzymatic
# ---------------------------------------------------------------------------


def test_structural_non_singularity_passes():
    print("\n[2.2] Structural non-singularity on canonical networks:")
    # Binding
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    ns = structural_non_singularity(net)
    check(ns.structurally_non_singular is True,
          "A+B<->AB is structurally non-singular")

    # Enzymatic loop
    net2 = ReactionNetwork(species=["E", "S", "ES", "P"])
    net2.add_mass_action(reactants={"E": 1, "S": 1}, products={"ES": 1},
                        rate=1.0, name="k1")
    net2.add_mass_action(reactants={"ES": 1}, products={"E": 1, "S": 1},
                        rate=1.0, name="k_1")
    net2.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1},
                        rate=1.0, name="kcat")
    ns2 = structural_non_singularity(net2)
    check(ns2.structurally_non_singular is True,
          "enzymatic loop is structurally non-singular")


# ---------------------------------------------------------------------------
# Test 2.3: structural non-singularity correctly rules out autocatalytic
# ---------------------------------------------------------------------------


def test_structural_non_singularity_fails_autocatalytic():
    print("\n[2.3] Structural non-singularity fails for autocatalytic 2X->3X:")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 2}, products={"X": 3},
                        rate=1.0, name="auto")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="deg")
    ns = structural_non_singularity(net)
    check(ns.structurally_non_singular is False,
          "2X -> 3X violates structural non-singularity")


# ---------------------------------------------------------------------------
# Test 2.4: structural stability via BDC -- positive numerical sampling
# ---------------------------------------------------------------------------


def test_bdc_numerical_sampling():
    print("\n[2.4] BDC structural stability with numerical sampling:")
    net = ReactionNetwork(species=["E", "S", "ES", "P"])
    net.add_mass_action(reactants={"E": 1, "S": 1}, products={"ES": 1},
                        rate=1.0, name="k1")
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "S": 1},
                        rate=1.0, name="k_1")
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1},
                        rate=1.0, name="kcat")
    st = is_structurally_stable_bdc(net, sample_n_vertices=30)
    # The enzymatic loop carries conserved moieties (E + ES, S + ES + P), so
    # B D C is singular on the full state space and structural asymptotic
    # stability cannot be certified there. The correct verdict is therefore
    # "undetermined" (None), not True; asserting True previously accepted a
    # false stability certificate.
    check(st.structurally_stable is None,
          "enzymatic loop: structural stability undetermined "
          "(conserved moieties make the Jacobian singular)")
    check(st.non_singular is True, "and structurally non-singular")
    check(st.n_vertices_checked >= 30,
          "at least the 30 requested D vertices passed numerical check")


# ---------------------------------------------------------------------------
# Test 2.5: BDC test correctly refuses Schlogl-like network
# ---------------------------------------------------------------------------


def test_bdc_refuses_schlogl():
    print("\n[2.5] BDC structural stability refuses autocatalytic Schlogl:")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={"X": 2}, products={"X": 3},
                        rate=1.0, name="auto")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="deg")
    st = is_structurally_stable_bdc(net)
    check(st.structurally_stable is False,
          "autocatalytic network is NOT structurally stable")
    check("negative monomial" in st.detail or "Principal minor" in st.detail,
          "failure attributed to a principal minor sign violation")


# ===========================================================================
# Part 3: Dual reaction networks (Blanchini & Giordano 2022)
# ===========================================================================


# ---------------------------------------------------------------------------
# Test 3.1: dual network construction and matrix shapes
# ---------------------------------------------------------------------------


def test_dual_network_construction():
    print("\n[3.1] Dual reaction network construction:")
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    dn = dual_network(net)
    # Dual: dual_B = C^T, dual_C = B^T.
    check(np.allclose(dn.dual_B, dn.primal.C.T),
          "dual B equals primal C^T")
    check(np.allclose(dn.dual_C, dn.primal.B.T),
          "dual C equals primal B^T")
    check(set(dn.species_map.keys()) == {"A", "B", "AB"},
          "species map contains all primal species")


# ---------------------------------------------------------------------------
# Test 3.2: primal vs dual structural stability verdicts
# ---------------------------------------------------------------------------


def test_dual_stability_invariance():
    print("\n[3.2] Primal vs dual structural stability verdicts:")
    # J* = (BDC)^T has the same eigenvalues as J, so the dual structural
    # stability verdict must equal the primal one for every network.
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    st = is_structurally_stable_bdc(net)
    dual_ok = dual_is_structurally_stable(net)
    # A + B <-> AB conserves A + AB and B + AB, so the primal verdict is
    # "undetermined" rather than True (see test 2.4).
    check(st.structurally_stable is None,
          "binding network: primal structural stability undetermined")
    check(dual_ok is st.structurally_stable,
          "dual binding verdict equals primal (both None)")

    # Enzymatic loop: same equality of primal and dual verdicts.
    net2 = ReactionNetwork(species=["E", "S", "ES", "P"])
    net2.add_mass_action(reactants={"E": 1, "S": 1}, products={"ES": 1},
                        rate=1.0, name="k1")
    net2.add_mass_action(reactants={"ES": 1}, products={"E": 1, "S": 1},
                        rate=1.0, name="k_1")
    net2.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1},
                        rate=1.0, name="kcat")
    st2 = is_structurally_stable_bdc(net2)
    dual_ok2 = dual_is_structurally_stable(net2)
    check(st2.structurally_stable is None,
          "enzymatic primal structural stability undetermined")
    check(dual_ok2 is st2.structurally_stable,
          "dual enzymatic verdict equals primal (both None)")


# ---------------------------------------------------------------------------
# Test 3.3: dual Jacobian computation
# ---------------------------------------------------------------------------


def test_dual_jacobian():
    print("\n[3.3] Dual Jacobian matches J* = C^T D B^T:")
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    dn = dual_network(net)
    d = np.array([2.5, 3.7])
    J_dual = dn.jacobian(d)
    # Manual: C^T D B^T = primal.C.T @ diag(d) @ primal.B.T.
    expected = dn.primal.C.T @ np.diag(d) @ dn.primal.B.T
    check(np.allclose(J_dual, expected),
          "dual Jacobian matches C^T D B^T explicitly")


# ===========================================================================


def main():
    test_sign_ergodicity_birth_death()
    test_sign_ergodicity_cascade()
    test_interval_ergodicity_both_bounds()
    test_interval_ergodicity_failure()
    test_robust_parameter_dependent()
    test_structural_for_simple_networks()
    test_certificate_hierarchy()
    test_bdc_factorisation()
    test_structural_non_singularity_passes()
    test_structural_non_singularity_fails_autocatalytic()
    test_bdc_numerical_sampling()
    test_bdc_refuses_schlogl()
    test_dual_network_construction()
    test_dual_stability_invariance()
    test_dual_jacobian()
    n_ok = sum(PASS)
    n_total = len(PASS)
    print(f"\n{n_ok}/{n_total} checks passed.")
    if n_ok != n_total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
