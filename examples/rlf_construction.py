"""Robust Lyapunov Function (RLF) construction.

Uses the Al-Radhawi, Angeli & Sontag (2020) framework to certify that a
network is "structurally attractive": incapable of multistability,
oscillation, or chaos for *any* monotone kinetics, by virtue of its
reaction graph. The rank-one extremals are built, a convex
piecewise-linear RLF is constructed by the iterative algorithm
(Theorem 3), and the result is verified by the Lyapunov-decrease LP.
"""
from cme_toolkit import ReactionNetwork
from cme_toolkit.rlf import (
    rank_one_extremals, construct_pwl_rlf_iterative, verify_rlf, analyze_rlf,
)


def reversible_conversion():
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)
    return net


def ptm_cycle():
    # Covalent-modification (PTM) cycle: a kinase E and a phosphatase F
    # interconvert substrate S and product P through enzyme complexes.
    net = ReactionNetwork(species=["S", "E", "ES", "P", "F", "FP"])
    net.add_mass_action(reactants={"S": 1, "E": 1}, products={"ES": 1}, rate=1.0)
    net.add_mass_action(reactants={"ES": 1}, products={"S": 1, "E": 1}, rate=1.0)
    net.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1}, rate=1.0)
    net.add_mass_action(reactants={"P": 1, "F": 1}, products={"FP": 1}, rate=1.0)
    net.add_mass_action(reactants={"FP": 1}, products={"P": 1, "F": 1}, rate=1.0)
    net.add_mass_action(reactants={"FP": 1}, products={"F": 1, "S": 1}, rate=1.0)
    return net


def main():
    print("### Reversible conversion A <-> B")
    net = reversible_conversion()
    extr = rank_one_extremals(net)
    print(f"  rank-one extremals: {len(extr)} (pairs {extr.pairs})")
    res = construct_pwl_rlf_iterative(net)
    print(res.summary())
    print("  verified:", verify_rlf(net, res.C))

    print("\n### Post-translational modification cycle")
    ptm = ptm_cycle()
    print(analyze_rlf(ptm, max_iter=300).summary())


if __name__ == "__main__":
    main()
