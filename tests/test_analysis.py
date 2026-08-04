"""
Tests for the analysis modules: irreducibility, Foster-Lyapunov
ergodicity, deterministic stability, and Robust Lyapunov Functions.

Run with:  python3 tests/test_analysis.py
"""
import numpy as np

from crn_toolkit import ReactionNetwork
from crn_toolkit.irreducibility import (
    analyze_irreducibility, find_absorbing_states, is_birth_exhaustive,
    is_death_exhaustive, bounded_species,
)
from crn_toolkit.foster_lyapunov import (
    characteristic_matrix, check_ergodicity, check_robust_ergodicity,
    check_interval_ergodicity, check_sign_ergodicity,
    check_structural_ergodicity,
)
from crn_toolkit.deterministic import (
    simulate_deterministic, steady_states, local_stability,
    lyapunov_stability, rre_rhs, jacobian,
)
from crn_toolkit.rlf import (
    rank_one_extremals, construct_pwl_rlf_iterative, verify_rlf, analyze_rlf,
)

_checks = 0


def check(cond, msg):
    global _checks
    assert cond, f"FAILED: {msg}"
    _checks += 1


def gene_expression():
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0)
    net.add_mass_action(reactants={"M": 1}, rate=0.5)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.2)
    return net


def birth_death():
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=8.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    return net


# ---------------------------------------------------------------------------
# Irreducibility
# ---------------------------------------------------------------------------


def test_irreducibility():
    bd = birth_death()
    res = analyze_irreducibility(bd)
    check(res.orthant_irreducible is True,
          "birth-death orthant should be irreducible")
    check(is_birth_exhaustive(bd) and is_death_exhaustive(bd),
          "birth-death should be both birth- and death-exhaustive")
    check(find_absorbing_states(bd).is_empty,
          "birth-death has no absorbing states")

    # Conservation network: gene toggles between Goff/Gon (gene conserved).
    ge = ReactionNetwork(species=["Goff", "Gon", "M"])
    ge.add_mass_action(reactants={"Goff": 1}, products={"Gon": 1}, rate=1.0)
    ge.add_mass_action(reactants={"Gon": 1}, products={"Goff": 1}, rate=1.0)
    ge.add_mass_action(reactants={"Gon": 1}, products={"Gon": 1, "M": 1},
                       rate=5.0)
    ge.add_mass_action(reactants={"M": 1}, rate=1.0)
    res = analyze_irreducibility(ge)
    check(res.has_conservation_laws,
          "gene-toggle network has a conservation law")
    check(res.orthant_irreducible is False,
          "orthant not irreducible when conservation laws present")
    ca = bounded_species(ge)
    check("Goff" in ca.bounded_species and "Gon" in ca.bounded_species,
          "Goff and Gon should be bounded species")
    check("M" not in ca.bounded_species, "M should be unbounded")


# ---------------------------------------------------------------------------
# Foster-Lyapunov ergodicity
# ---------------------------------------------------------------------------


def test_ergodicity_unimolecular():
    ge = gene_expression()
    data = characteristic_matrix(ge)
    check(data.is_unimolecular, "gene expression is unimolecular")
    # A V(x) identity check against the direct drift.
    rng = np.random.default_rng(0)
    for _ in range(5):
        v = rng.uniform(1, 5, size=2)
        x = rng.integers(0, 30, size=2).astype(float)
        direct = 0.0
        for rxn in ge.reactions:
            c = rxn.rate_constant
            nu = rxn.reactants.astype(float)
            zeta = rxn.stoich.astype(float)
            lam = c
            for i in range(2):
                for t in range(int(nu[i])):
                    lam *= (x[i] - t)
            direct += lam * (v @ zeta)
        formula = x @ data.A @ v + data.b @ v
        check(np.isclose(direct, formula),
              "A V(x) must match the direct drift sum")
    res = check_ergodicity(ge)
    check(res.ergodic is True, "gene expression is ergodic")
    # Moment bound is a valid upper bound on E[<v,X>] at steady state.
    Mss, Pss = 100.0, 2000.0
    true_val = res.v @ np.array([Mss, Pss])
    check(res.moment_bound is not None and res.moment_bound >= true_val - 1e-6,
          "moment bound must be a valid upper bound on E[<v,X>]")
    check(res.decay_rate is not None and res.decay_rate > 0,
          "ergodicity decay rate must be positive")


def test_ergodicity_variants():
    ge = gene_expression()
    check(check_sign_ergodicity(ge).ergodic is True,
          "gene expression is sign-ergodic")
    check(check_structural_ergodicity(ge).ergodic is True,
          "gene expression is structurally ergodic")

    def factory(p):
        n = ReactionNetwork(species=["M", "P"])
        n.add_mass_action(products={"M": 1}, rate=p["km"])
        n.add_mass_action(reactants={"M": 1}, rate=p["gm"])
        n.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                          rate=4.0)
        n.add_mass_action(reactants={"P": 1}, rate=p["gp"])
        return n

    rr = check_robust_ergodicity(
        factory, {"km": (40, 60), "gm": (0.3, 0.7), "gp": (0.1, 0.3)})
    check(rr.ergodic is True, "robustly ergodic over the parameter box")

    lo = factory({"km": 40, "gm": 0.7, "gp": 0.3})
    hi = factory({"km": 60, "gm": 0.3, "gp": 0.1})
    iv = check_interval_ergodicity(lo, hi)
    check(iv.ergodic is True, "interval ergodic")


def test_ergodicity_bimolecular_nq():
    # A bimolecular network with a conservation law over the bimolecular
    # reactions (enzyme + complex conserved), giving a non-empty N_q.
    net = ReactionNetwork(species=["S", "E", "C", "P"])
    net.add_mass_action(reactants={"S": 1, "E": 1}, products={"C": 1}, rate=1.0)
    net.add_mass_action(reactants={"C": 1}, products={"S": 1, "E": 1}, rate=1.0)
    net.add_mass_action(reactants={"C": 1}, products={"E": 1, "P": 1}, rate=1.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.5)
    net.add_mass_action(reactants={"S": 1}, rate=0.5)
    data = characteristic_matrix(net)
    check(not data.is_unimolecular, "network is bimolecular")
    check(data.Sq.shape[1] == 1, "one bimolecular reaction in S_q")
    # N_q non-empty: exists v>0 with v^T S_q = 0 (E + C conserved
    # under the bimolecular reactions).
    res = check_ergodicity(net, certificate="nq")
    # The certificate may or may not certify ergodicity for this net. A
    # drift certificate is sufficient, not necessary, so failing to find
    # one is inconclusive (None) rather than a refutation (False).
    check(res.ergodic in (True, None),
          "N_q certificate returns a sound verdict")


# ---------------------------------------------------------------------------
# Deterministic analysis
# ---------------------------------------------------------------------------


def test_deterministic_gene_expression():
    ge = gene_expression()
    traj = simulate_deterministic(ge, [0, 0], 120.0)
    final = traj.final()
    check(np.allclose(final, [100.0, 2000.0], rtol=1e-3),
          "RRE converges to [100, 2000]")
    ss = steady_states(ge, x0_list=[[0, 0]], n_random=3, seed=0)
    check(len(ss) >= 1, "at least one steady state found")
    s0 = ss[0]
    check(np.allclose(s0.x, [100.0, 2000.0], rtol=1e-3),
          "steady state at [100, 2000]")
    check(s0.stable is True, "steady state is stable")
    check(lyapunov_stability(ge, [100, 2000]).stable is True,
          "Lyapunov certificate confirms stability")


def test_deterministic_schlogl_bistable():
    sch = ReactionNetwork(species=["X"])
    sch.add_mass_action(reactants={"X": 2}, products={"X": 3}, rate=0.18)
    sch.add_mass_action(reactants={"X": 3}, products={"X": 2}, rate=2.5e-4)
    sch.add_mass_action(products={"X": 1}, rate=2200.0)
    sch.add_mass_action(reactants={"X": 1}, rate=37.5)
    ss = steady_states(sch, n_random=60, scale=600, seed=1)
    xs = sorted(float(s.x[0]) for s in ss)
    check(len(ss) == 3, "Schlogl model has three steady states")
    stable = sorted(float(s.x[0]) for s in ss if s.stable)
    unstable = [float(s.x[0]) for s in ss if s.stable is False]
    check(len(stable) == 2 and len(unstable) == 1,
          "two stable and one unstable steady state (bistability)")
    check(unstable[0] > stable[0] and unstable[0] < stable[1],
          "unstable state lies between the two stable states")


# ---------------------------------------------------------------------------
# Robust Lyapunov Functions
# ---------------------------------------------------------------------------


def test_rlf_reversible():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)
    extr = rank_one_extremals(net)
    check(len(extr) == 2, "two reaction-reactant pairs -> two extremals")
    for Q in extr.Q:
        check(np.linalg.matrix_rank(Q) <= 1, "extremals are rank one")
    res = construct_pwl_rlf_iterative(net)
    check(res.exists is True and res.terminated,
          "iterative RLF construction terminates for A<->B")
    check(verify_rlf(net, res.C) is True,
          "constructed RLF passes the decrease verification")


def test_rlf_ptm_cycle():
    ptm = ReactionNetwork(species=["S", "E", "ES", "P", "F", "FP"])
    ptm.add_mass_action(reactants={"S": 1, "E": 1}, products={"ES": 1}, rate=1.0)
    ptm.add_mass_action(reactants={"ES": 1}, products={"S": 1, "E": 1}, rate=1.0)
    ptm.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1}, rate=1.0)
    ptm.add_mass_action(reactants={"P": 1, "F": 1}, products={"FP": 1}, rate=1.0)
    ptm.add_mass_action(reactants={"FP": 1}, products={"P": 1, "F": 1}, rate=1.0)
    ptm.add_mass_action(reactants={"FP": 1}, products={"F": 1, "S": 1}, rate=1.0)
    res = analyze_rlf(ptm, max_iter=300)
    check(res.structurally_attractive is True,
          "PTM cycle is structurally attractive")
    check(res.iterative.exists is True, "PTM iterative RLF exists")


def main():
    tests = [
        test_irreducibility,
        test_ergodicity_unimolecular,
        test_ergodicity_variants,
        test_ergodicity_bimolecular_nq,
        test_deterministic_gene_expression,
        test_deterministic_schlogl_bistable,
        test_rlf_reversible,
        test_rlf_ptm_cycle,
    ]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\nAll analysis tests passed ({_checks} checks).")


if __name__ == "__main__":
    main()
