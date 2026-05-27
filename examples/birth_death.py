"""Birth-death process.

Compares the closed-form Poisson stationary distribution with the
output of both the transient FSP solver (Munsky & Khammash 2006) and the
stationary FSP solver (Gupta et al. 2017).

    0 -> X   at rate b
    X -> 0   at rate d * X.

Stationary distribution: Poisson(b / d).
"""
import numpy as np

from cme_toolkit import ReactionNetwork, solve_fsp, solve_sfsp


def main():
    b, d = 8.0, 1.0
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(products={"X": 1}, rate=b, name="birth")
    net.add_mass_action(reactants={"X": 1}, rate=d, name="death")

    # Transient FSP: integrate the CME from delta_0 to t=20 (essentially
    # at steady state for d=1).
    print("Transient FSP (Munsky & Khammash 2006)")
    fsp = solve_fsp(
        net,
        initial_state=[0],
        t_final=20.0,
        tolerance=1e-8,
        initial_shape=(20,),
        expansion_step=4,
        verbose=True,
    )
    mean = float(np.arange(len(fsp.p)) @ fsp.p)
    print(f"  E[X] at t=20: {mean:.4f}   (Poisson mean b/d = {b/d})")
    print(f"  Leaked mass:  {fsp.leaked:.3e}\n")

    # Stationary FSP: direct nullspace computation.
    print("Stationary FSP (Gupta et al. 2017)")
    sfsp = solve_sfsp(
        net,
        designated_state=[0],
        tolerance=1e-8,
        initial_shape=(20,),
        expansion_step=4,
        verbose=True,
    )
    mean = float(np.arange(len(sfsp.p)) @ sfsp.p)
    print(f"  E[X] stationary: {mean:.4f}")
    print(f"  Convergence factor gamma: {sfsp.gamma:.3e}")

    # Compare to closed-form Poisson(b/d).
    from math import factorial, exp
    n_show = 20
    print("\nx     P(X=x, sFSP)     Poisson(b/d)")
    for x in range(min(n_show, len(sfsp.p))):
        poisson = (b / d) ** x * exp(-b / d) / factorial(x)
        print(f"{x:>3}   {sfsp.p[x]:.6e}   {poisson:.6e}")


if __name__ == "__main__":
    main()
