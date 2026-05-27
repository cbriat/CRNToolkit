"""Unit tests for cme_toolkit.

These tests verify correctness on small examples against either closed-form
solutions (birth-death, gene expression) or known qualitative results from
the source papers.
"""
import sys
import os

# Ensure the package is importable when running this file directly.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from cme_toolkit import (
    Boundary,
    ReactionNetwork,
    RectangularStateSpace,
    TrapezoidalStateSpace,
    build_generator,
    expected_value,
    marginals,
    solve_fsp,
    solve_fsp_tensor,
    solve_sfsp,
    stationary_distribution,
    TensorOperator,
)


# ---------------------------------------------------------------------------
# Helpers


def _check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"  OK  {message}")


def _section(name):
    print(f"\n=== {name} ===")


# ---------------------------------------------------------------------------
# 1. Birth-death process: stationary mean = b / d, Poisson at steady state.

def test_birth_death_stationary():
    _section("Birth-death process: Poisson stationary distribution")
    b, d = 8.0, 1.0
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=b)
    net.add_mass_action(reactants={"X": 1}, rate=d)

    result = solve_sfsp(
        net,
        designated_state=[0],
        tolerance=1e-8,
        initial_shape=(20,),
        expansion_step=4,
        verbose=False,
    )
    p = result.p
    # Expected: Poisson(b/d) with mean b/d = 8, variance 8.
    mean = float(np.arange(len(p)) @ p)
    var = float(np.arange(len(p)) ** 2 @ p) - mean ** 2
    _check(abs(mean - 8.0) < 1e-3, f"mean = {mean:.4f}  (expect 8.0)")
    _check(abs(var - 8.0) < 1e-2, f"variance = {var:.4f}  (expect 8.0)")
    _check(result.gamma < 1e-8, f"gamma = {result.gamma:.3e}")


# ---------------------------------------------------------------------------
# 2. Two independent birth-death processes: tensor product of marginals.

def test_two_independent_birth_death():
    _section("Two independent birth-death processes")
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 1}, rate=4.0)
    net.add_mass_action(reactants={"X": 1}, rate=1.0)
    net.add_mass_action(products={"Y": 1}, rate=6.0)
    net.add_mass_action(reactants={"Y": 1}, rate=1.0)

    result = solve_fsp(
        net,
        initial_state=[0, 0],
        t_final=10.0,
        tolerance=1e-8,
        initial_shape=(20, 20),
        expansion_step=4,
        verbose=False,
    )
    state_space = result.state_space
    means = expected_value(result.p, state_space)
    # At t=10, lambda(t) = b/d * (1 - e^{-d t}) ≈ b/d.
    _check(abs(means[0] - 4.0) < 1e-3, f"E[X] = {means[0]:.4f}  (expect ~4.0)")
    _check(abs(means[1] - 6.0) < 1e-3, f"E[Y] = {means[1]:.4f}  (expect ~6.0)")
    _check(result.leaked < 1e-8,
           f"FSP leaked mass = {result.leaked:.3e}")


# ---------------------------------------------------------------------------
# 3. Gene expression network from Section 4.3.1 of Gupta et al. (2017).

def test_gene_expression_stationary():
    _section("Gene expression (Gupta et al. 2017, Section 4.3.1)")
    # mRNA production rate 50, degradation 0.5; translation 4, protein
    # degradation 0.2. Expected steady-state means: <M> = 100, <P> = 2000.
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=50.0)
    net.add_mass_action(reactants={"M": 1}, rate=0.5)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                        rate=4.0)
    net.add_mass_action(reactants={"P": 1}, rate=0.2)

    # Use sFSP for steady-state (Gupta et al. 2017). E[M]=100 (std ~10),
    # E[P]=2000 (std ~45). Choosing a designated state inside the bulk
    # (rather than at the corner) keeps the redirected mass from biasing
    # the marginals.
    result = solve_sfsp(
        net,
        designated_state=[100, 2000],
        tolerance=1.0,         # loose; we rely on direct mean check below
        initial_shape=(180, 2400),
        expansion_step=10,
        max_iterations=3,
        verbose=False,
    )
    from cme_toolkit import expected_value as _ev
    means = _ev(result.p, result.state_space)
    _check(abs(means[0] - 100.0) < 1.0,
           f"E[M] = {means[0]:.2f}  (expect ~100)")
    _check(abs(means[1] - 2000.0) < 20.0,
           f"E[P] = {means[1]:.2f}  (expect ~2000)")


# ---------------------------------------------------------------------------
# 4. Toggle-switch bimodality (sFSP).

def test_toggle_switch_bimodality():
    _section("Toggle switch (Gupta et al. 2017, Section 4.3.2)")
    # Mutual inhibition with Hill functions. Smaller parameter regime to
    # keep the test fast while still exhibiting bimodality.
    a1, a2, beta, gamma, d = 200.0, 150.0, 1.5, 1.0, 0.4
    net = ReactionNetwork(species=["U", "V"])
    net.add_reaction(
        stoich={"U": 1},
        propensity=lambda x: a1 / (1 + x[1] ** beta),
        name="produce U",
    )
    net.add_mass_action(reactants={"U": 1}, rate=d, name="degrade U")
    net.add_reaction(
        stoich={"V": 1},
        propensity=lambda x: a2 / (1 + x[0] ** gamma),
        name="produce V",
    )
    net.add_mass_action(reactants={"V": 1}, rate=d, name="degrade V")

    # Per Gupta et al. Section 4.3.4, the convergence factor of sFSP can
    # be non-monotonic during expansion; we therefore use a fixed-size
    # truncation rather than the strict gamma threshold.
    result = solve_sfsp(
        net,
        designated_state=[10, 10],
        tolerance=50.0,
        initial_shape=(150, 150),
        max_shape=(150, 150),
        expansion_step=0,
        max_iterations=1,
        verbose=False,
    )

    mar = marginals(result.p, result.state_space)
    # The U marginal should have at least two local maxima (bimodality).
    u_marginal = mar[0]
    local_max = []
    for i in range(1, len(u_marginal) - 1):
        if (u_marginal[i] > u_marginal[i - 1]
                and u_marginal[i] > u_marginal[i + 1]
                and u_marginal[i] > 1e-4):
            local_max.append(i)
    _check(len(local_max) >= 2,
           f"U marginal has {len(local_max)} local maxima at indices "
           f"{local_max} (expected >= 2)")


# ---------------------------------------------------------------------------
# 5. Tensor operator agrees with the sparse operator.

def test_tensor_matches_sparse():
    _section("Tensor operator matvec matches sparse operator")
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 1}, rate=3.0)
    net.add_mass_action(reactants={"X": 1}, rate=0.5)
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=1.5)
    net.add_mass_action(reactants={"Y": 1}, rate=0.7)

    shape = (15, 15)
    space = RectangularStateSpace(shape)
    A_sparse = build_generator(net, space, boundary=Boundary.FSP)
    A_sparse_inner = A_sparse[: space.size, : space.size].toarray()

    op = TensorOperator(net, shape, boundary=Boundary.FSP)
    A_tensor_inner = np.zeros((space.size, space.size))
    I = np.eye(space.size)
    for j in range(space.size):
        A_tensor_inner[:, j] = op.matvec(I[:, j])

    err = np.linalg.norm(A_sparse_inner - A_tensor_inner, ord="fro")
    _check(err < 1e-10,
           f"||A_sparse - A_tensor||_F = {err:.3e}")


# ---------------------------------------------------------------------------
# 6. Tensor FSP solver runs and matches sparse FSP for a small system.

def test_tensor_fsp_matches_sparse_fsp():
    _section("Tensor FSP transient matches sparse FSP transient")
    net = ReactionNetwork(species=["X", "Y"])
    net.add_mass_action(products={"X": 1}, rate=3.0)
    net.add_mass_action(reactants={"X": 1}, rate=0.5)
    net.add_mass_action(reactants={"X": 1}, products={"Y": 1}, rate=1.5)
    net.add_mass_action(reactants={"Y": 1}, rate=0.7)

    shape = (25, 25)
    r_sparse = solve_fsp(
        net, initial_state=[0, 0], t_final=5.0, tolerance=1e-6,
        initial_shape=shape, max_shape=shape, expansion_step=0,
    )
    r_tensor = solve_fsp_tensor(
        net, initial_state=[0, 0], t_final=5.0, tolerance=1e-6,
        initial_shape=shape, max_shape=shape, expansion_step=0,
    )
    err = np.linalg.norm(r_sparse.p - r_tensor.p)
    _check(err < 1e-8,
           f"||p_sparse - p_tensor||_2 = {err:.3e}")
    _check(abs(r_sparse.leaked - r_tensor.leaked) < 1e-9,
           f"leaked sparse={r_sparse.leaked:.3e}, "
           f"tensor={r_tensor.leaked:.3e}")


# ---------------------------------------------------------------------------
# 7. Trapezoidal state space sanity.

def test_trapezoidal_state_space():
    _section("Trapezoidal state-space enumeration")
    space = TrapezoidalStateSpace(dim=2, sum_low=0, sum_high=3)
    # Count: states with sum 0 (1) + sum 1 (2) + sum 2 (3) + sum 3 (4) = 10.
    _check(space.size == 10, f"size = {space.size} (expect 10)")
    all_states = space.all_states()
    for x in all_states:
        s = int(x.sum())
        _check(0 <= s <= 3, f"state {x.tolist()} has sum {s} in range")
    # Round-trip indexing.
    for i in range(space.size):
        _check(space.index(space.state(i)) == i,
               f"round-trip index for state {space.state(i).tolist()}")


# ---------------------------------------------------------------------------
# Main


def main():
    test_birth_death_stationary()
    test_two_independent_birth_death()
    test_gene_expression_stationary()
    test_toggle_switch_bimodality()
    test_tensor_matches_sparse()
    test_tensor_fsp_matches_sparse_fsp()
    test_trapezoidal_state_space()
    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
