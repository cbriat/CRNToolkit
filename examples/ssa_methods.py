"""
Comparing SSA variants on birth-death and gene expression
=========================================================

This example runs four stochastic simulation algorithms on two
benchmark models and compares the empirical statistics against the
known analytical answers.

* Birth-death (single species). The stationary distribution is
  Poisson(rate_birth / rate_death). Each SSA variant must converge
  to this distribution.
* Two-stage gene expression (M -> P with degradation of both).
  Stationary E[M] = k_m / g_m, E[P] = (k_m / g_m) * (k_p / g_p).

The four SSA methods are mathematically equivalent on
time-homogeneous networks; we check this empirically and compare
wall-clock cost.
"""
import time

import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import (
    ReactionNetwork,
    direct_method,
    first_reaction_method,
    next_reaction_method,
    tau_leap,
)


# --------------------------------------------------------------------------
# Birth-death
# --------------------------------------------------------------------------
print("Birth-death model: 0 -> X at rate 8, X -> 0 at rate 1")
print("Stationary distribution is Poisson(8): mean = variance = 8.")

bd = ReactionNetwork(species=["X"])
bd.add_mass_action(products={"X": 1}, rate=8.0, name="birth")
bd.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")

n_traj = 1000
t_grid = np.linspace(0.0, 15.0, 61)

methods = {
    "direct":          direct_method,
    "first-reaction":  first_reaction_method,
    "next-reaction":   next_reaction_method,
    "tau-leap":        lambda *a, **kw: tau_leap(*a, tau=0.05, **kw),
}
results = {}
print(f"\nRunning {n_traj} trajectories with each method:")
for name, sim in methods.items():
    t0 = time.perf_counter()
    ens = sim(bd, initial_state=[0], t_final=15.0,
              n_trajectories=n_traj, t_grid=t_grid, seed=2025)
    dt = time.perf_counter() - t0
    results[name] = ens
    m, v = float(ens.mean()[-1, 0]), float(ens.variance()[-1, 0])
    print(f"  {name:<16} time = {dt:5.2f} s   E[X(15)] = {m:6.3f}   "
          f"Var[X(15)] = {v:6.3f}")

# Plot empirical mean trajectories.
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
for name, ens in results.items():
    ax.plot(ens.times, ens.mean()[:, 0], label=name)
ax.axhline(8.0, color="black", linestyle="--", alpha=0.5,
           label="analytical mean")
ax.set_xlabel("time")
ax.set_ylabel("E[X(t)]")
ax.set_title("Mean copy number")
ax.legend(fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

# Stationary histogram from one method against Poisson(8).
ax = axes[1]
ens = results["direct"]
counts = ens.states[:, -1, 0]
xs = np.arange(counts.max() + 1)
ax.hist(counts, bins=np.arange(-0.5, counts.max() + 1.5, 1),
        density=True, alpha=0.6, color="#1f77b4",
        edgecolor="white", label="SSA")
from scipy.stats import poisson
from pathlib import Path

_OUT = Path(__file__).resolve().parent
ax.plot(xs, poisson.pmf(xs, mu=8.0), "o-", color="#d62728",
        label="Poisson(8)")
ax.set_xlabel("X")
ax.set_ylabel("probability")
ax.set_title("Marginal at t = 15")
ax.legend()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "ssa_birth_death.png", dpi=120)
print("\nSaved ssa_birth_death.png")


# --------------------------------------------------------------------------
# Gene expression
# --------------------------------------------------------------------------
print("\n\nTwo-stage gene expression:")
print("  0 -> M at rate k_m = 50,   M -> 0 at rate g_m = 0.5")
print("  M -> M + P at rate k_p = 4, P -> 0 at rate g_p = 0.2")

ge = ReactionNetwork(species=["M", "P"])
ge.add_mass_action(products={"M": 1}, rate=50.0)
ge.add_mass_action(reactants={"M": 1}, rate=0.5)
ge.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
ge.add_mass_action(reactants={"P": 1}, rate=0.2)

t_grid = np.linspace(0.0, 80.0, 81)
ens = direct_method(ge, initial_state=[0, 0], t_final=80.0,
                     n_trajectories=150, t_grid=t_grid, seed=1)

fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
mean = ens.mean()
std = ens.std()
for i, (sp, c) in enumerate(zip(["mRNA M", "protein P"],
                                  ["#1f77b4", "#d62728"])):
    ax.plot(t_grid, mean[:, i], color=c, label=f"E[{sp}]")
    ax.fill_between(t_grid, mean[:, i] - std[:, i], mean[:, i] + std[:, i],
                    alpha=0.2, color=c, label=f"±1 std")
ax.axhline(100.0, color="#1f77b4", linestyle=":", alpha=0.5)
ax.axhline(2000.0, color="#d62728", linestyle=":", alpha=0.5)
ax.set_xlabel("time")
ax.set_ylabel("copy number")
ax.set_title("Gene expression: mean ± std from SSA (400 trajectories)")
ax.legend()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "ssa_gene_expression.png", dpi=120)
print(f"Saved ssa_gene_expression.png")
print(f"\nE[M](200) = {mean[-1, 0]:.2f}  (analytical: 100)")
print(f"E[P](200) = {mean[-1, 1]:.2f}  (analytical: 2000)")
