"""Enzymatic futile cycle (Kazeev et al. 2014, Section "Numerical experiments").

A 5-species network demonstrating the tensor-structured operator. Phosphorylation
and dephosphorylation of a substrate, mediated by two enzymes:

    S + E1 <-> S_E1 -> P + E1
    P + E2 <-> P_E2 -> S + E2

Conservation laws: S + P + S_E1 + P_E2 = total substrate;
                   E1 + S_E1 = total kinase;
                   E2 + P_E2 = total phosphatase.

This example uses the tensor-structured operator to perform a transient
FSP integration without ever materializing the full sparse generator. For
moderate truncations this offers no advantage over the sparse method, but
the operator scales as O(R d N) per matvec rather than O(N^2).
"""
import numpy as np

from crn_toolkit import (
    ReactionNetwork,
    solve_fsp,
    solve_fsp_tensor,
)


def main():
    # Rate constants per Kazeev et al. (toy values that yield nontrivial
    # dynamics on a small truncation).
    k1f, k1r, k1c = 0.5, 0.5, 0.1   # binding/unbinding/catalysis at E1
    k2f, k2r, k2c = 0.5, 0.5, 0.1   # binding/unbinding/catalysis at E2

    net = ReactionNetwork(species=["S", "E1", "S_E1", "P", "E2", "P_E2"])
    net.add_mass_action(
        reactants={"S": 1, "E1": 1}, products={"S_E1": 1},
        rate=k1f, name="bind k1",
    )
    net.add_mass_action(
        reactants={"S_E1": 1}, products={"S": 1, "E1": 1},
        rate=k1r, name="unbind k1",
    )
    net.add_mass_action(
        reactants={"S_E1": 1}, products={"P": 1, "E1": 1},
        rate=k1c, name="cat k1",
    )
    net.add_mass_action(
        reactants={"P": 1, "E2": 1}, products={"P_E2": 1},
        rate=k2f, name="bind k2",
    )
    net.add_mass_action(
        reactants={"P_E2": 1}, products={"P": 1, "E2": 1},
        rate=k2r, name="unbind k2",
    )
    net.add_mass_action(
        reactants={"P_E2": 1}, products={"S": 1, "E2": 1},
        rate=k2c, name="cat k2",
    )

    # Small truncation to keep the dense comparison cheap.
    shape = (5, 3, 3, 5, 3, 3)
    x0 = np.array([4, 2, 0, 0, 2, 0])

    print(f"State-space size: {np.prod(shape)}")
    print(f"Initial state: S={x0[0]}, E1={x0[1]}, E2={x0[4]}")

    print("\nSparse FSP...")
    r_sparse = solve_fsp(
        net,
        initial_state=x0,
        t_final=5.0,
        tolerance=1e-6,
        initial_shape=shape,
        max_shape=shape,
        expansion_step=0,
    )
    print(f"  leaked = {r_sparse.leaked:.3e}")

    print("\nTensor FSP...")
    r_tensor = solve_fsp_tensor(
        net,
        initial_state=x0,
        t_final=5.0,
        tolerance=1e-6,
        initial_shape=shape,
        max_shape=shape,
        expansion_step=0,
    )
    print(f"  leaked = {r_tensor.leaked:.3e}")

    err = np.linalg.norm(r_sparse.p - r_tensor.p)
    print(f"\n||p_sparse - p_tensor||_2 = {err:.3e}")

    # Marginal for substrate at final time.
    P = r_tensor.p.reshape(shape)
    s_marginal = P.sum(axis=(1, 2, 3, 4, 5))
    print(f"\nFinal substrate (S) marginal:")
    for x, p in enumerate(s_marginal):
        bar = "#" * int(60 * p / s_marginal.max())
        print(f"  S={x}: {p:.4f}  {bar}")


if __name__ == "__main__":
    main()
