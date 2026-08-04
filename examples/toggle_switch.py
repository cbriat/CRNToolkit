"""Toggle switch (mutual inhibition with Hill propensities).

    0 -> U   at rate a1 / (1 + V^beta)
    U -> 0   at rate d * U
    0 -> V   at rate a2 / (1 + U^gamma)
    V -> 0   at rate d * V

Demonstrates use of non-mass-action propensities and the appearance of a
bimodal stationary distribution.

Note: Hill propensities are not separable in the product sense, so they
cannot be used with the tensor operator; sFSP or sparse FSP is required.
"""
import numpy as np

from crn_toolkit import ReactionNetwork, marginals, solve_sfsp


def main():
    a1, a2, beta, gamma, d = 200.0, 150.0, 1.5, 1.0, 0.4

    net = ReactionNetwork(species=["U", "V"])
    net.add_reaction(
        stoich={"U": 1},
        propensity=lambda x: a1 / (1.0 + x[1] ** beta),
        name="produce U",
    )
    net.add_mass_action(reactants={"U": 1}, rate=d, name="degrade U")
    net.add_reaction(
        stoich={"V": 1},
        propensity=lambda x: a2 / (1.0 + x[0] ** gamma),
        name="produce V",
    )
    net.add_mass_action(reactants={"V": 1}, rate=d, name="degrade V")

    result = solve_sfsp(
        net,
        designated_state=[10, 10],
        tolerance=50.0,
        initial_shape=(150, 150),
        max_shape=(150, 150),
        expansion_step=0,
        max_iterations=1,
        verbose=True,
    )

    mars = marginals(result.p, result.state_space)
    means = [float((np.arange(len(m)) * m).sum()) for m in mars]
    print(f"\nE[U] = {means[0]:.2f}")
    print(f"E[V] = {means[1]:.2f}")

    # Look for bimodality (local maxima above probability threshold).
    for name, m in [("U", mars[0]), ("V", mars[1])]:
        peaks = []
        for i in range(1, len(m) - 1):
            if (m[i] > m[i - 1] and m[i] > m[i + 1] and m[i] > 1e-4):
                peaks.append((i, float(m[i])))
        print(f"{name} marginal local maxima above 1e-4: "
              f"{peaks[:5]}{'...' if len(peaks) > 5 else ''}")


if __name__ == "__main__":
    main()
