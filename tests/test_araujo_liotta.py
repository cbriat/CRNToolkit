"""Tests for the Araujo-Liotta Grobner-basis RPA polynomial method.

Run with:  python3 tests/test_araujo_liotta.py
"""
import numpy as np

from crn_toolkit import (
    ReactionNetwork,
    compute_rpa_polynomial, scan_rpa_species, rre_symbolic,
    crn_structure, simulate_deterministic,
)

_checks = 0


def check(cond, msg):
    global _checks
    assert cond, f"FAILED: {msg}"
    _checks += 1


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def sf_canonical():
    """Shinar-Feinberg canonical: A+B -> 2B, B -> A. Deficiency 1.
    ACR in A with setpoint k2/k1."""
    net = ReactionNetwork(species=["A","B"])
    net.add_mass_action(reactants={"A":1,"B":1}, products={"B":2},
                        rate=2.0, name="k1")
    net.add_mass_action(reactants={"B":1}, products={"A":1},
                        rate=3.0, name="k2")
    return net


def aif_controller():
    """AIF (Gupta-Khammash 2022 Fig 1A). Deficiency 1; RPA in X1
    with setpoint t1/t2."""
    net = ReactionNetwork(species=["X1","X2","X3","X4"])
    net.add_mass_action(products={"X2":1}, rate=1.0, name="t1")
    net.add_mass_action(reactants={"X1":1}, products={"X1":1,"X3":1},
                        rate=2.0, name="t2")
    net.add_mass_action(reactants={"X2":1}, products={"X2":1,"X4":1},
                        rate=3.0, name="t3")
    net.add_mass_action(reactants={"X4":1}, rate=4.0, name="t4")
    net.add_mass_action(reactants={"X4":1}, products={"X4":1,"X1":1},
                        rate=5.0, name="t5")
    net.add_mass_action(reactants={"X1":1}, rate=6.0, name="t6")
    net.add_mass_action(reactants={"X2":1,"X3":1}, rate=7.0, name="t7")
    return net


def deficiency_2_antithetic():
    """Briat-Gupta-Khammash antithetic controller. Deficiency 2.
    Shinar-Feinberg cannot apply; Araujo-Liotta finds RPA in X with
    setpoint mu/theta."""
    net = ReactionNetwork(species=["X","Z1","Z2"])
    net.add_mass_action(reactants={"Z1":1}, products={"Z1":1,"X":1},
                        rate=1.0, name="k")
    net.add_mass_action(reactants={"X":1}, rate=1.0, name="gamma")
    net.add_mass_action(products={"Z1":1}, rate=2.0, name="mu")
    net.add_mass_action(reactants={"X":1}, products={"X":1,"Z2":1},
                        rate=1.0, name="theta")
    net.add_mass_action(reactants={"Z1":1,"Z2":1}, rate=1.0, name="eta")
    return net


def kms_deficiency_1():
    """Karp-Miller-Shiu deficiency-1 ACR network. ACR in B with setpoint
    k2/k1. SF detects it only with the right complex-pair choice."""
    net = ReactionNetwork(species=["A","B","C"])
    net.add_mass_action(reactants={"B":1,"C":1}, products={"C":2},
                        rate=1.0, name="k1")
    net.add_mass_action(reactants={"C":1}, products={"A":1},
                        rate=1.0, name="k2")
    net.add_mass_action(reactants={"A":1,"B":1}, products={"B":2},
                        rate=1.0, name="k3")
    return net


# ---------------------------------------------------------------------------
# rre_symbolic
# ---------------------------------------------------------------------------


def test_rre_symbolic_sf():
    syms, rates, fs = rre_symbolic(sf_canonical())
    check(len(syms) == 2, "SF has 2 species symbols")
    check(len(rates) == 2, "SF has 2 rate symbols")
    check(len(fs) == 2, "SF has 2 rate equations")
    # f_A = -k1*A*B + k2*B; f_B = +k1*A*B - k2*B (or expand reorders)
    import sympy as sp
    A, B, k1, k2 = sp.symbols("A B k1 k2", positive=True)
    expected_fA = -k1*A*B + k2*B
    check(sp.expand(fs[0] - expected_fA) == 0,
          "f_A matches the analytic form")


# ---------------------------------------------------------------------------
# compute_rpa_polynomial: positive cases
# ---------------------------------------------------------------------------


def test_sf_canonical_rpa():
    res = compute_rpa_polynomial(sf_canonical(), "A", "B")
    check(res.is_rpa is True, "SF canonical certified RPA in A")
    # Setpoint should be k2/k1
    import sympy as sp
    k1, k2 = sp.symbols("k1 k2", positive=True)
    expected = k2 / k1
    check(sp.simplify(res.setpoint - expected) == 0,
          f"SF setpoint is k2/k1, got {res.setpoint}")


def test_aif_rpa():
    res = compute_rpa_polynomial(aif_controller(), "X1", "X3")
    check(res.is_rpa is True, "AIF certified RPA in X1")
    import sympy as sp
    t1, t2 = sp.symbols("t1 t2", positive=True)
    check(sp.simplify(res.setpoint - t1/t2) == 0,
          f"AIF setpoint is t1/t2, got {res.setpoint}")


def test_deficiency_2_antithetic():
    """The headline test: a deficiency-2 network where SF cannot apply
    but Araujo-Liotta extracts the correct setpoint."""
    net = deficiency_2_antithetic()
    s = crn_structure(net)
    check(s.deficiency == 2, "antithetic network has deficiency 2")
    res = compute_rpa_polynomial(net, "X", "Z2")
    check(res.is_rpa is True,
          "Araujo-Liotta certifies RPA in deficiency-2 network")
    import sympy as sp
    mu, theta = sp.symbols("mu theta", positive=True)
    check(sp.simplify(res.setpoint - mu/theta) == 0,
          f"setpoint is mu/theta, got {res.setpoint}")


def test_deficiency_2_simulation_validates_setpoint():
    """The Araujo-Liotta-extracted setpoint should match the actual
    dynamical steady state."""
    net = deficiency_2_antithetic()
    traj = simulate_deterministic(net, [0.5, 0.5, 0.5], 200.0)
    X_final = traj.states[-1, 0]
    # Setpoint = mu/theta = 2/1 = 2.
    check(abs(X_final - 2.0) < 1e-4,
          f"simulated steady state X* = {X_final:.6f} matches "
          f"predicted setpoint 2.0")


def test_kms_scan():
    """The KMS deficiency-1 network: B is the ACR species, A and C
    are not."""
    results = scan_rpa_species(kms_deficiency_1())
    check(results["B"].is_rpa is True, "scan finds RPA in B")
    import sympy as sp
    k1, k2 = sp.symbols("k1 k2", positive=True)
    check(sp.simplify(results["B"].setpoint - k2/k1) == 0,
          f"B setpoint is k2/k1, got {results['B'].setpoint}")
    check(results["A"].is_rpa is not True,
          "scan correctly does NOT certify RPA in A")
    check(results["C"].is_rpa is not True,
          "scan correctly does NOT certify RPA in C")


# ---------------------------------------------------------------------------
# Negative cases
# ---------------------------------------------------------------------------


def test_bad_arguments():
    sf = sf_canonical()
    try:
        compute_rpa_polynomial(sf, "X", "B")  # X not in species
        check(False, "should raise for invalid rpa_candidate")
    except ValueError:
        check(True, "ValueError raised for invalid rpa_candidate")
    try:
        compute_rpa_polynomial(sf, "A", "A")  # same species
        check(False, "should raise for same rpa_candidate and aux")
    except ValueError:
        check(True, "ValueError raised for same species pair")


def main():
    tests = [
        test_rre_symbolic_sf,
        test_sf_canonical_rpa,
        test_aif_rpa,
        test_deficiency_2_antithetic,
        test_deficiency_2_simulation_validates_setpoint,
        test_kms_scan,
        test_bad_arguments,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\nAll Araujo-Liotta tests passed ({_checks} checks).")


if __name__ == "__main__":
    main()
