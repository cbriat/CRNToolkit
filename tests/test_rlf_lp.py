"""Tests for the LP-based RLF construction method (Al-Radhawi-Sontag
Method #3, LEARN ``ConstructL1.m``).

Validates that the LP method finds verified RLFs on the canonical
biological examples from the LEARN paper (Al-Radhawi, Angeli & Sontag,
PLOS Comput Biol 2020) and matches the structure documented there.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np

from cme_toolkit import (
    ReactionNetwork,
    analyze_rlf,
    construct_pwl_rlf_lp,
    construct_pwl_rlf_iterative,
    p_matrix_necessary_condition,
    verify_rlf,
    verify_rlf_structural,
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


def build_from_gamma(Gamma: np.ndarray) -> ReactionNetwork:
    """Build a ReactionNetwork with mass-action kinetics from a
    stoichiometry matrix ``Gamma`` (species x reactions)."""
    n, r = Gamma.shape
    species = [f"X{i+1}" for i in range(n)]
    net = ReactionNetwork(species=species)
    for j in range(r):
        col = Gamma[:, j]
        reactants = {species[i]: -int(col[i]) for i in range(n) if col[i] < 0}
        products = {species[i]: int(col[i]) for i in range(n) if col[i] > 0}
        if not reactants:
            continue
        net.add_mass_action(reactants=reactants, products=products,
                            rate=1.0, name=f"r{j+1}")
    return net


# ---------------------------------------------------------------------------
# Test 1: simple binding A + B <-> AB
# ---------------------------------------------------------------------------


def test_binding():
    print("\nLP RLF on A + B <-> AB:")
    net = ReactionNetwork(species=["A", "B", "AB"])
    net.add_mass_action(reactants={"A": 1, "B": 1}, products={"AB": 1},
                        rate=1.0, name="kf")
    net.add_mass_action(reactants={"AB": 1}, products={"A": 1, "B": 1},
                        rate=1.0, name="kr")
    check(p_matrix_necessary_condition(net) is True,
          "P-matrix necessary condition holds")
    r = construct_pwl_rlf_lp(net)
    check(r.exists is True, "LP RLF exists")
    check(r.C is not None and r.C.shape[0] == 1,
          "LP returns a single-piece RLF (V = |r_fwd - r_rev|)")
    check(verify_rlf_structural(net, r.C) is True,
          "LP output passes LEARN's structural verification")
    C_double = np.vstack([r.C, -r.C])
    check(verify_rlf(net, C_double) is True,
          "LP output passes strict max-piece verification")


# ---------------------------------------------------------------------------
# Test 2: enzymatic loop E + S <-> ES -> E + P
# ---------------------------------------------------------------------------


def test_enzymatic_loop():
    print("\nLP RLF on E + S <-> ES -> E + P:")
    net = ReactionNetwork(species=["E", "S", "ES", "P"])
    net.add_mass_action(reactants={"E": 1, "S": 1}, products={"ES": 1},
                        rate=1.0, name="k1")
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "S": 1},
                        rate=1.0, name="k_1")
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1},
                        rate=1.0, name="kcat")
    check(p_matrix_necessary_condition(net) is True,
          "P-matrix necessary condition holds")
    r = construct_pwl_rlf_lp(net)
    check(r.exists is True, "LP RLF exists")
    check(r.C is not None and r.C.shape[0] >= 1,
          "LP returns a non-trivial RLF")
    check(verify_rlf_structural(net, r.C) is True,
          "LP output passes LEARN's structural verification")
    C_double = np.vstack([r.C, -r.C])
    check(verify_rlf(net, C_double) is True,
          "LP output passes strict max-piece verification")


# ---------------------------------------------------------------------------
# Test 3: McKeithan kinetic proofreading (5 species, 6 reactions)
# This is the headline LP-method example in the LEARN paper.
# ---------------------------------------------------------------------------


def test_mckeithan():
    print("\nLP RLF on McKeithan kinetic proofreading:")
    Gamma = np.array([
        [-1,  1,  0,  0,  1,  1],
        [-1,  1,  0,  0,  1,  1],
        [ 1, -1, -1,  0,  0,  0],
        [ 0,  0,  1, -1, -1,  0],
        [ 0,  0,  0,  1,  0, -1],
    ], dtype=float)
    net = build_from_gamma(Gamma)
    check(net.num_species == 5 and net.num_reactions == 6,
          "5 species, 6 reactions")
    check(p_matrix_necessary_condition(net) is True,
          "P-matrix necessary condition holds")

    # Method #2: iterative
    it = construct_pwl_rlf_iterative(net)
    check(it.exists is True, "iterative RLF exists (Method #2)")

    # Method #3: LP
    r = construct_pwl_rlf_lp(net)
    check(r.exists is True, "LP RLF exists (Method #3)")
    check(verify_rlf_structural(net, r.C) is True,
          "LP output passes LEARN's structural verification")

    # Whichever method is used, the network is structurally attractive.
    res = analyze_rlf(net)
    check(res.structurally_attractive is True, "structurally attractive")


# ---------------------------------------------------------------------------
# Test 4: double processive PTM cycle (8 species, 8 reactions)
# Paper Fig. 9-b. Iterative method succeeds, LP method may fail on this
# network with the default partition H = Gamma (depends on the LP
# solver's numerics). We require the iterative method to succeed.
# ---------------------------------------------------------------------------


def test_processive_ptm_cycle():
    print("\nRLF on double processive PTM cycle:")
    Gamma = np.array([
        [-1,  1,  0,  0,  0,  0,  0,  1],
        [-1,  1,  0,  0,  0,  0,  1,  0],
        [ 1, -1, -1,  0,  0,  0,  0,  0],
        [ 0,  0,  0, -1,  1,  0,  1,  0],
        [ 0,  0,  0, -1,  1,  0,  0,  1],
        [ 0,  0,  0,  1, -1, -1,  0,  0],
        [ 0,  0,  1,  0,  0,  0, -1,  0],
        [ 0,  0,  0,  0,  0,  1,  0, -1],
    ], dtype=float)
    net = build_from_gamma(Gamma)
    check(net.num_species == 8 and net.num_reactions == 8,
          "8 species, 8 reactions")
    check(p_matrix_necessary_condition(net) is True,
          "P-matrix necessary condition holds")

    it = construct_pwl_rlf_iterative(net)
    check(it.exists is True, "iterative RLF exists (Method #2)")
    check(verify_rlf_structural(net, it.C) is True,
          "iterative output passes LEARN's structural verification")
    check(verify_rlf(net, it.C) is True,
          "iterative output passes strict verification")
    # Stronger: report the count of pieces.
    check(it.C.shape[0] >= 15, "iterative RLF has at least 15 pieces")

    res = analyze_rlf(net)
    check(res.structurally_attractive is True, "structurally attractive")


# ---------------------------------------------------------------------------
# Test 5: P-matrix necessary condition rules out distributive PTM cycle
# (9 species, 12 reactions). Per the paper, no PWL RLF exists for it.
# ---------------------------------------------------------------------------


def test_distributive_ptm_p_matrix():
    print("\nP-matrix necessary condition on distributive PTM:")
    Gamma = np.array([
        [-1,  1,  0,  0,  0,  1,  0,  0,  0,  0,  0,  0],
        [-1,  1,  1,  0,  0,  0, -1,  1,  1,  0,  0,  0],
        [ 0,  0,  0, -1,  1,  1,  0,  0,  0, -1,  1,  1],
        [ 1, -1, -1,  0,  0,  0,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  1, -1,  1,  0, -1,  1,  0,  0,  0,  1],
        [ 0,  0,  0,  1, -1, -1,  0,  0,  0,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  1, -1, -1,  0,  0,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  1, -1,  1,  0],
        [ 0,  0,  0,  0,  0,  0,  0,  0,  0,  1, -1, -1],
    ], dtype=float)
    net = build_from_gamma(Gamma)
    check(net.num_species == 9 and net.num_reactions == 12,
          "9 species, 12 reactions")
    # Note: the paper says P-matrix is violated, so no PWL RLF.
    # Our test_pmatrix uses the structural Jacobian; should match.
    pm = p_matrix_necessary_condition(net)
    check(pm is False,
          "P-matrix necessary condition is violated (paper Fig 9-d)")


# ---------------------------------------------------------------------------


def main():
    test_binding()
    test_enzymatic_loop()
    test_mckeithan()
    test_processive_ptm_cycle()
    test_distributive_ptm_p_matrix()
    n_ok = sum(PASS)
    n_total = len(PASS)
    print(f"\n{n_ok}/{n_total} checks passed.")
    if n_ok != n_total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
