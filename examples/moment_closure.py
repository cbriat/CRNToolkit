"""
Moment-closure approximations vs SSA
====================================

For mass-action networks the chemical master equation admits an
infinite hierarchy of moment ODEs:

    d E[X^alpha] / dt = sum_r E[((X+nu_r)^alpha - X^alpha) w_r(X)].

Each ODE involves moments of higher order (because the right-hand
side is polynomial), so the hierarchy must be *closed* by expressing
the higher moments in terms of the lower ones.

This example compares three closures on a network where the closures
are not all exact:

  * mean-field: drops fluctuations entirely
  * normal:     third central moments vanish (Gaussian closure)
  * lognormal:  third moments match a lognormal with the same first
                two moments

We benchmark the closures against a Monte Carlo SSA estimate.

Model
-----
A toy enzymatic feedback:

    0 -> X  at rate k_b
    X -> 0  at rate k_d * X
    X + X -> X  at rate k_2 * X * (X-1)
    0 -> X  at rate k_n / (K + X)   (negative feedback)

The second reaction is bimolecular, so the moment equations couple
to E[X^2], E[X^3], ... and the closures differ. We focus on the
mean and variance at steady state.
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import (
    ReactionNetwork,
    direct_method,
    solve_moments,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


# Network: bimolecular X+X -> X gives state-dependent variance.
k_b, k_d, k_2 = 4.0, 0.1, 0.05
net = ReactionNetwork(species=["X"])
net.add_mass_action(products={"X": 1}, rate=k_b, name="birth")
net.add_mass_action(reactants={"X": 1}, rate=k_d, name="degradation")
net.add_mass_action(
    reactants={"X": 2}, products={"X": 1}, rate=k_2, name="dimer collapse"
)
# (We omit the saturable feedback for symbolic-derivation simplicity.)

# Reference: SSA.
print("Running SSA reference (1500 trajectories, t = 100)...")
t_grid = np.linspace(0.0, 100.0, 101)
t0 = time.perf_counter()
ens = direct_method(net, initial_state=[0], t_final=100.0,
                     n_trajectories=1500, t_grid=t_grid, seed=2025)
print(f"  done in {time.perf_counter() - t0:.2f} s")
ssa_mean = ens.mean()[:, 0]
ssa_var = ens.variance()[:, 0]

# Closures.
print("\nMoment closures...")
results = {}
for closure in ("mean_field", "normal", "lognormal"):
    t0 = time.perf_counter()
    r = solve_moments(net, [0], t_final=100.0, t_eval=t_grid,
                      max_order=1 if closure == "mean_field" else 2,
                      closure=closure)
    results[closure] = r
    final_mean = r.means()[-1, 0]
    if closure != "mean_field":
        final_var = r.variance()[-1, 0]
        print(f"  {closure:<11}  E[X(100)] = {final_mean:6.3f}   "
              f"Var[X(100)] = {final_var:6.3f}   "
              f"({time.perf_counter() - t0:.2f} s)")
    else:
        print(f"  {closure:<11}  E[X(100)] = {final_mean:6.3f}   "
              f"(no variance from mean-field)   "
              f"({time.perf_counter() - t0:.2f} s)")

print(f"  SSA reference E[X(100)] = {ssa_mean[-1]:6.3f}   "
      f"Var[X(100)] = {ssa_var[-1]:6.3f}")

# Plot.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.plot(t_grid, ssa_mean, color="black", linewidth=2.5,
        label="SSA (1500 traj.)", alpha=0.9)
colors = {"mean_field": "#ff7f0e", "normal": "#1f77b4",
          "lognormal": "#2ca02c"}
for closure, r in results.items():
    ax.plot(t_grid, r.means()[:, 0], color=colors[closure],
            linewidth=1.5, label=closure.replace("_", "-"))
ax.set_xlabel("time")
ax.set_ylabel("E[X(t)]")
ax.set_title("Mean copy number")
ax.legend(fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax = axes[1]
ax.plot(t_grid, ssa_var, color="black", linewidth=2.5,
        label="SSA (1500 traj.)", alpha=0.9)
for closure in ("normal", "lognormal"):
    r = results[closure]
    ax.plot(t_grid, r.variance()[:, 0], color=colors[closure],
            linewidth=1.5, label=closure)
ax.set_xlabel("time")
ax.set_ylabel("Var[X(t)]")
ax.set_title("Variance")
ax.legend(fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "moment_closure_comparison.png", dpi=120)
print("\nSaved moment_closure_comparison.png")
