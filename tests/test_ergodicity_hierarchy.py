"""Tests for the LP / SDP / copositive Foster-Lyapunov ergodicity
hierarchy (Gupta-Briat-Khammash 2014 + Briat-Khammash 2021).

Validates the canonical hierarchy
::

    LP (unimolecular)  <=  nq cone (bimolecular)  <=  SDP  <=  copositive (SDP + NN)

on networks where each successive certificate is strictly needed.
"""
from __future__ import annotations

import warnings
warnings.filterwarnings("ignore")

import numpy as np

from cme_toolkit import (
    ReactionNetwork,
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


# ---------------------------------------------------------------------------
# Test 1: birth-death is ergodic via the basic LP (unimolecular)
# ---------------------------------------------------------------------------


def test_birth_death_lp():
    print("\nLP ergodicity on birth-death:")
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=2.0, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")
    r = check_ergodicity(net, certificate="lp")
    check(r.ergodic is True, "LP certifies ergodicity")
    check(r.decay_rate > 0, "positive decay rate")
    check(r.moment_bound is not None and r.moment_bound > 0,
          "moment bound reported")


# ---------------------------------------------------------------------------
# Test 2: bimolecular network where the LP, nq and SDP certificates are all
# inconclusive, but the copositive relaxation succeeds.
# X + Y -> 0 with sources for X and Y. The bimolecular degradation puts the
# network outside the reach of the weaker certificates, while the copositive
# SDP+NN relaxation certifies ergodicity.
# ---------------------------------------------------------------------------


def test_bimolecular_hierarchy():
    print("\nBimolecular ergodicity hierarchy (X + Y -> 0):")
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 1}, rate=1.0, name="bX")
    net.add_mass_action(reactants={"X": 1}, rate=0.5, name="dX")
    net.add_mass_action(reactants={"X": 1}, products={"X": 1, "Y": 1},
                        rate=1.0, name="kxy")
    net.add_mass_action(reactants={"Y": 1}, rate=1.0, name="dY")
    net.add_mass_action(reactants={"X": 1, "Y": 1}, rate=0.5,
                        name="bimolecular_deg")

    # ``ergodic`` is tri-state: True = certified ergodic, False = certified
    # NOT ergodic, None = this certificate is inconclusive. Failing to find a
    # certificate does not prove non-ergodicity, so the weaker certificates
    # must report None here rather than False. (These checks previously
    # asserted False, which encoded the older, unsound conflation of
    # "no certificate found" with "not ergodic".)
    r_lp = check_ergodicity(net, certificate="lp")
    check(r_lp.ergodic is None,
          "LP unimolecular cone is inconclusive (network is bimolecular)")

    r_nq = check_ergodicity(net, certificate="nq")
    check(r_nq.ergodic is None,
          "nq cone is inconclusive (kernel of S_b has no positive v)")

    r_sdp = check_ergodicity(net, certificate="sdp")
    check(r_sdp.ergodic is None,
          "SDP is inconclusive for this network (M(v) cannot be made <= 0)")

    r_cop = check_ergodicity(net, certificate="copositive")
    check(r_cop.ergodic is True,
          "copositive SDP+NN relaxation certifies ergodicity")
    check("copositive" in r_cop.method.lower(),
          "method tagged 'copositive'")

    r_auto = check_ergodicity(net, certificate="auto")
    check(r_auto.ergodic is True,
          "auto certificate succeeds (falls through to copositive)")


# ---------------------------------------------------------------------------
# Test 3: interval / sign / structural ergodicity (Briat-Khammash 2021)
# A unimolecular birth-death with interval-uncertain rates.
# ---------------------------------------------------------------------------


def test_uncertain_ergodicity():
    print("\nUncertain-rate ergodicity (Briat-Khammash 2021):")
    net_lo = ReactionNetwork(species=["X"])
    net_lo.add_mass_action(products={"X": 1}, rate=1.0, name="birth")
    net_lo.add_mass_action(reactants={"X": 1}, rate=2.0, name="death")
    net_hi = ReactionNetwork(species=["X"])
    net_hi.add_mass_action(products={"X": 1}, rate=5.0, name="birth")
    net_hi.add_mass_action(reactants={"X": 1}, rate=0.5, name="death")

    r_iv = check_interval_ergodicity(net_lo, net_hi)
    check(r_iv.ergodic is True,
          "interval ergodicity holds (worst case still Hurwitz)")

    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=2.0, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")
    r_sig = check_sign_ergodicity(net)
    check(r_sig.ergodic is True,
          "sign ergodicity holds")

    r_str = check_structural_ergodicity(net)
    check(r_str.ergodic is True,
          "structural ergodicity holds")


# ---------------------------------------------------------------------------


def main():
    test_birth_death_lp()
    test_bimolecular_hierarchy()
    test_uncertain_ergodicity()
    n_ok = sum(PASS)
    n_total = len(PASS)
    print(f"\n{n_ok}/{n_total} checks passed.")
    if n_ok != n_total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
