"""Tests for the Hirono buffering structures and Hong-Moon-Hirono-Kim
flux RPA module.

Run with:  python3 tests/test_buffering.py
"""
import numpy as np

from cme_toolkit import (
    ReactionNetwork,
    compute_influence_index, compute_flux_influence_index,
    is_output_complete, is_buffering_structure,
    is_strong_buffering_structure,
    find_buffering_structure_for_reaction,
    enumerate_buffering_structures,
    enumerate_strong_buffering_structures,
    minimal_form, reconstruct_fluxes,
    simulate_deterministic,
)

_checks = 0


def check(cond, msg):
    global _checks
    assert cond, f"FAILED: {msg}"
    _checks += 1


def example_1():
    """Example 1 of Hong-Moon-Hirono-Kim (arXiv 2302.01270 SM): 4
    species, 6 reactions, linear cycle with output. Has 3 generators
    of strong buffering structures, maximal = ({v1,v2,v4}, {e2,e3,e5})
    with lambda_f = 0."""
    net = ReactionNetwork(species=["v1","v2","v3","v4"])
    net.add_mass_action(products={"v1":1}, rate=1.0, name="e1")
    net.add_mass_action(reactants={"v1":1}, products={"v2":1},
                        rate=1.0, name="e2")
    net.add_mass_action(reactants={"v2":1}, products={"v3":1},
                        rate=1.0, name="e3")
    net.add_mass_action(reactants={"v3":1}, products={"v4":1},
                        rate=1.0, name="e4")
    net.add_mass_action(reactants={"v4":1}, products={"v1":1},
                        rate=1.0, name="e5")
    net.add_mass_action(reactants={"v3":1}, rate=1.0, name="e6")
    return net


def example_3_with_conserved():
    """Example 3 of Hong-Moon-Hirono-Kim (SM Eq 113): 4 species, 5
    reactions, with conserved charge l = x_v3 - x_v4. Strong
    buffering structure ({v3,v4}, {e5}) includes the conserved
    charge."""
    net = ReactionNetwork(species=["v1","v2","v3","v4"])
    net.add_mass_action(products={"v1":1}, rate=1.0, name="e1")
    net.add_mass_action(reactants={"v1":1}, products={"v2":1},
                        rate=1.0, name="e2")
    net.add_mass_action(reactants={"v2":1}, rate=1.0, name="e3")
    net.add_mass_action(reactants={"v1":1,"v2":1},
                        products={"v3":1,"v4":1}, rate=1.0, name="e4")
    net.add_mass_action(reactants={"v3":1,"v4":1},
                        products={"v1":1,"v2":1}, rate=1.0, name="e5")
    return net


# ---------------------------------------------------------------------------
# Output completeness
# ---------------------------------------------------------------------------


def test_output_complete():
    net = example_1()
    # ({v1}, {e2}) is output-complete: only reaction with v1 as
    # reactant is e2.
    check(is_output_complete(net, ["v1"], ["e2"]),
          "({v1}, {e2}) output-complete")
    # ({v1}, {}) is NOT output-complete: e2 has v1 as reactant.
    check(not is_output_complete(net, ["v1"], []),
          "({v1}, {}) not output-complete")
    # The whole network is output-complete.
    check(is_output_complete(net,
                              ["v1","v2","v3","v4"],
                              ["e1","e2","e3","e4","e5","e6"]),
          "whole network output-complete")
    # ({v3}, {e4, e6}) -- e4 and e6 both have v3 as reactant.
    check(is_output_complete(net, ["v3"], ["e4","e6"]),
          "({v3}, {e4,e6}) output-complete")
    check(not is_output_complete(net, ["v3"], ["e4"]),
          "({v3}, {e4}) NOT output-complete (missing e6)")


# ---------------------------------------------------------------------------
# Index computations match paper
# ---------------------------------------------------------------------------


def test_example_1_indices():
    net = example_1()
    # gamma_7* = ({v1,v2,v4}, {e2,e3,e5}): paper says lambda=lambda_f=0
    lam = compute_influence_index(net, ["v1","v2","v4"], ["e2","e3","e5"])
    lamf = compute_flux_influence_index(net, ["v1","v2","v4"], ["e2","e3","e5"])
    check(lam == 0, f"lambda(gamma_7*) = 0, got {lam}")
    check(lamf == 0, f"lambda_f(gamma_7*) = 0, got {lamf}")
    # Generators per paper SM (Eq 81-83):
    for V, E in [(["v1"], ["e2"]), (["v2"], ["e3"]), (["v4"], ["e5"])]:
        lam = compute_influence_index(net, V, E)
        lamf = compute_flux_influence_index(net, V, E)
        check(lam == 0 and lamf == 0,
              f"({V},{E}) is a strong buffering structure")


def test_example_3_conserved_quantity():
    net = example_3_with_conserved()
    # gamma_1* = ({v3,v4}, {e5}): paper Eq 121 says lambda_f = 0
    # because L_gamma = 1 (the conserved charge l = x3-x4 is included)
    lamf = compute_flux_influence_index(net, ["v3","v4"], ["e5"])
    lam = compute_influence_index(net, ["v3","v4"], ["e5"])
    check(lamf == 0,
          f"lambda_f({{v3,v4}}, {{e5}}) = 0, got {lamf}")
    check(lam == 0,
          f"lambda({{v3,v4}}, {{e5}}) = 0, got {lam}")


# ---------------------------------------------------------------------------
# Enumeration
# ---------------------------------------------------------------------------


def test_enumeration_example_1():
    net = example_1()
    strong = enumerate_strong_buffering_structures(net)
    # Should find 3 generators ({v1},{e2}), ({v2},{e3}), ({v4},{e5})
    # plus the maximal union.
    keys = {(bs.species, bs.reactions) for bs in strong}
    check((("v1",), ("e2",)) in keys, "found ({v1}, {e2})")
    check((("v2",), ("e3",)) in keys, "found ({v2}, {e3})")
    check((("v4",), ("e5",)) in keys, "found ({v4}, {e5})")
    check((("v1","v2","v4"), ("e2","e3","e5")) in keys,
          "found maximal ({v1,v2,v4}, {e2,e3,e5})")
    # All listed should be strong.
    check(all(bs.is_strong for bs in strong),
          "every entry returned by enumerate_strong is actually strong")


# ---------------------------------------------------------------------------
# Flux RPA validation by simulation
# ---------------------------------------------------------------------------


def test_flux_rpa_perturbation_inside_gamma():
    """Theorem 1 of Hong-Moon-Hirono-Kim: perturbing k2 (inside
    gamma_7*) leaves all reaction fluxes globally invariant."""
    def build(k2):
        net = ReactionNetwork(species=["v1","v2","v3","v4"])
        net.add_mass_action(products={"v1":1}, rate=1.0, name="e1")
        net.add_mass_action(reactants={"v1":1}, products={"v2":1},
                            rate=k2, name="e2")
        net.add_mass_action(reactants={"v2":1}, products={"v3":1},
                            rate=1.0, name="e3")
        net.add_mass_action(reactants={"v3":1}, products={"v4":1},
                            rate=1.0, name="e4")
        net.add_mass_action(reactants={"v4":1}, products={"v1":1},
                            rate=1.0, name="e5")
        net.add_mass_action(reactants={"v3":1}, rate=1.0, name="e6")
        return net

    def fluxes(k2):
        net = build(k2)
        traj = simulate_deterministic(net, [1.0]*4, 500.0)
        x = traj.states[-1]
        return np.array([1.0, k2*x[0], x[1], x[2], x[3], x[2]])

    ref = fluxes(1.0)
    max_diff = 0.0
    for k2 in [0.5, 2.0, 5.0]:
        f = fluxes(k2)
        max_diff = max(max_diff, np.abs(f - ref).max())
    check(max_diff < 1e-6,
          f"flux RPA under k2 perturbation, max diff = {max_diff:.2e}")


def test_flux_changes_outside_gamma():
    """Sanity: perturbing k1 (outside gamma_7*) DOES change fluxes."""
    def build(k1):
        net = ReactionNetwork(species=["v1","v2","v3","v4"])
        net.add_mass_action(products={"v1":1}, rate=k1, name="e1")
        net.add_mass_action(reactants={"v1":1}, products={"v2":1},
                            rate=1.0, name="e2")
        net.add_mass_action(reactants={"v2":1}, products={"v3":1},
                            rate=1.0, name="e3")
        net.add_mass_action(reactants={"v3":1}, products={"v4":1},
                            rate=1.0, name="e4")
        net.add_mass_action(reactants={"v4":1}, products={"v1":1},
                            rate=1.0, name="e5")
        net.add_mass_action(reactants={"v3":1}, rate=1.0, name="e6")
        return net

    def fluxes(k1):
        net = build(k1)
        traj = simulate_deterministic(net, [1.0]*4, 500.0)
        x = traj.states[-1]
        return np.array([k1, x[0], x[1], x[2], x[3], x[2]])

    diff = np.abs(fluxes(2.0) - fluxes(1.0)).max()
    check(diff > 0.5,
          f"perturbing k1 (outside gamma) changes fluxes, diff={diff:.2f}")


# ---------------------------------------------------------------------------
# Minimal form and reconstruction
# ---------------------------------------------------------------------------


def test_minimal_form_example_1():
    net = example_1()
    red = minimal_form(net)
    check(red["V2"] == ["v3"],
          f"minimal form has only v3, got {red['V2']}")
    check(set(red["E2"]) == {"e1", "e4", "e6"},
          f"minimal form kept e1, e4, e6; got {red['E2']}")
    # Paper Eq 15: S' = [1, 0, -1].
    S_prime = np.round(red["S_prime"], decimals=10)
    expected = np.array([[1.0, 0.0, -1.0]])
    # Column order in E2 may not match paper; check up to column
    # permutation.
    e2_order = red["E2"]
    paper_order = ["e1", "e4", "e6"]
    perm = [e2_order.index(e) for e in paper_order]
    S_perm = S_prime[:, perm]
    check(np.allclose(S_perm, expected),
          f"S' matches paper [1, 0, -1], got {S_perm}")


def test_reconstruction_recovers_simulation():
    net = example_1()
    red = minimal_form(net)
    # Full simulation
    traj = simulate_deterministic(net, [1.0]*4, 500.0)
    x = traj.states[-1]
    r_sim = np.array([1.0, x[0], x[1], x[2], x[3], x[2]])
    # Extract r2 in the order red["E2"]
    name_to_orig = {"e1": 0, "e2": 1, "e3": 2, "e4": 3, "e5": 4, "e6": 5}
    r2 = np.array([r_sim[name_to_orig[e]] for e in red["E2"]])
    r_full = reconstruct_fluxes(red, r2)
    diff = np.abs(r_sim - r_full).max()
    check(diff < 1e-6,
          f"reconstructed fluxes match simulation, max diff = {diff:.2e}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    tests = [
        test_output_complete,
        test_example_1_indices,
        test_example_3_conserved_quantity,
        test_enumeration_example_1,
        test_flux_rpa_perturbation_inside_gamma,
        test_flux_changes_outside_gamma,
        test_minimal_form_example_1,
        test_reconstruction_recovers_simulation,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\nAll buffering tests passed ({_checks} checks).")


if __name__ == "__main__":
    main()
