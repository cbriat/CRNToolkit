"""Gene expression network (Gupta et al. 2017, Section 4.3.1).

    0 -> M           at rate k_m       (transcription)
    M -> 0           at rate g_m * M   (mRNA degradation)
    M -> M + P       at rate k_p * M   (translation)
    P -> 0           at rate g_p * P   (protein degradation)

Closed-form steady-state means:
    E[M] = k_m / g_m
    E[P] = (k_m / g_m) * (k_p / g_p)
"""
import numpy as np

from crn_toolkit import ReactionNetwork, marginals, solve_sfsp


def main():
    k_m, g_m, k_p, g_p = 50.0, 0.5, 4.0, 0.2

    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(products={"M": 1}, rate=k_m, name="transcribe")
    net.add_mass_action(reactants={"M": 1}, rate=g_m, name="degrade M")
    net.add_mass_action(
        reactants={"M": 1}, products={"M": 1, "P": 1},
        rate=k_p, name="translate",
    )
    net.add_mass_action(reactants={"P": 1}, rate=g_p, name="degrade P")

    # E[M] = 100, E[P] = 2000. Use a designated state inside the bulk to
    # minimize the bias from sFSP boundary redirection.
    result = solve_sfsp(
        net,
        designated_state=[100, 2000],
        tolerance=1.0,
        initial_shape=(180, 2400),
        expansion_step=10,
        max_iterations=3,
        verbose=True,
    )

    space = result.state_space
    mars = marginals(result.p, space)
    means = [float((np.arange(len(m)) * m).sum()) for m in mars]
    print(f"\nE[M] = {means[0]:.2f}  (expect {k_m/g_m})")
    print(f"E[P] = {means[1]:.2f}  (expect {k_m/g_m * k_p/g_p})")

    # Steady-state variance of the protein in the two-stage model
    # (Bokes & Singh, Thattai & van Oudenaarden):
    #     Var(P) = E[P] * (1 + k_p / (g_m + g_p))
    var_P = (float((np.arange(len(mars[1])) ** 2 * mars[1]).sum())
             - means[1] ** 2)
    expected_var = means[1] * (1.0 + k_p / (g_m + g_p))
    print(f"Var(P) = {var_P:.1f}  (expect {expected_var:.1f})")


if __name__ == "__main__":
    main()
