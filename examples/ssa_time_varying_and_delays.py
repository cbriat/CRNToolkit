"""
Time-varying propensities and delayed reactions
===============================================

Two stochastic features that go beyond plain mass-action SSA:

1. A periodic (non-homogeneous) propensity, simulated with Anderson's
   modified next-reaction method. We run a birth-death model whose
   birth rate is b(t) = b0 + a cos(omega t) and compare the empirical
   mean to the analytical periodic mean of the corresponding ODE.

2. A reaction with a phase-type delay (Erlang). The delay SSA fires
   the trigger at the propensity rate but defers the product
   appearance by a random time tau ~ PH. We compare the empirical
   distribution of completion times to the analytical PH CDF.
"""
import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import (
    PhaseType,
    ReactionNetwork,
    delay_ssa,
    modified_next_reaction,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# 1. Time-varying birth rate
# --------------------------------------------------------------------------
print("Periodic birth rate b(t) = 5 + 3 cos(omega t)  with omega = 0.5")
omega = 0.5
b0, amp = 5.0, 3.0
gamma = 1.0  # degradation rate

net = ReactionNetwork(species=["X"])
net.add_time_varying_reaction(
    stoich={"X": 1},
    propensity=lambda x, t: b0 + amp * np.cos(omega * t),
    name="birth(t)",
)
net.add_mass_action(reactants={"X": 1}, rate=gamma, name="death")

t_grid = np.linspace(0.0, 30.0, 151)
ens = modified_next_reaction(
    net, initial_state=[0], t_final=30.0,
    n_trajectories=400, t_grid=t_grid,
    integration_subdivisions=60, seed=11,
)
mean_path = ens.mean()[:, 0]

# Analytical periodic mean of the deterministic limit
# dm/dt = b(t) - gamma m, with steady periodic solution
# m_periodic(t) = b0/gamma + amp * (gamma cos(omega t) + omega sin(omega t))
#                  / (gamma^2 + omega^2).
periodic = (b0 / gamma + amp *
            (gamma * np.cos(omega * t_grid) + omega * np.sin(omega * t_grid))
            / (gamma ** 2 + omega ** 2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
# Plot a handful of trajectories.
for k in range(8):
    ax.step(t_grid, ens.states[k, :, 0], where="post",
            alpha=0.35, linewidth=0.7)
ax.set_xlabel("time")
ax.set_ylabel("X(t)")
ax.set_title("Sample paths (8 of 400)")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax = axes[1]
ax.plot(t_grid, mean_path, color="#1f77b4", linewidth=2.0,
        label="E[X(t)] from SSA")
ax.plot(t_grid, periodic, color="#d62728", linestyle="--",
        label="analytical periodic mean")
# Also overlay the underlying birth rate scaled to be visible.
ax.plot(t_grid, b0 + amp * np.cos(omega * t_grid), color="grey",
        alpha=0.4, label="b(t)")
ax.set_xlabel("time")
ax.set_ylabel("E[X(t)]")
ax.set_title("Mean tracking the forcing")
ax.legend(fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "ssa_time_varying.png", dpi=120)
print("Saved ssa_time_varying.png")


# --------------------------------------------------------------------------
# 2. PH-distributed delay (delay SSA)
# --------------------------------------------------------------------------
print("\nA single delayed reaction A -> B with Erlang(3, 2) delay.")
ph = PhaseType.erlang(shape=3, rate=2.0)
print(f"  PH delay: mean = {ph.mean():.3f}, std = {ph.std():.3f}, "
      f"CV = {ph.cv():.3f}")

net = ReactionNetwork(species=["A", "B"])
# Large rate -> trigger essentially at t = 0 so the time to B is
# purely the delay distribution.
net.add_delayed_reaction(
    reactants={"A": 1}, products={"B": 1},
    rate=1000.0, delay=ph, kind="consuming",
    name="A -> B with PH delay",
)

t_grid = np.linspace(0.0, 6.0, 61)
n_traj = 3000
ens = delay_ssa(net, initial_state=[1, 0], t_final=6.0,
                 n_trajectories=n_traj, t_grid=t_grid, seed=99)
emp_cdf = (ens.states[:, :, 1] >= 1).mean(axis=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.plot(t_grid, ph.pdf(t_grid), color="#1f77b4", linewidth=2,
        label="Erlang(3, 2) PDF")
ax.set_xlabel("delay tau")
ax.set_ylabel("density")
ax.set_title(f"PH delay distribution\n"
             f"(mean = {ph.mean():.2f}, std = {ph.std():.2f})")
ax.legend()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax = axes[1]
ax.plot(t_grid, ph.cdf(t_grid), color="#d62728", linewidth=2,
        label="analytical PH CDF")
ax.plot(t_grid, emp_cdf, "o", color="#1f77b4", markersize=4,
        label=f"empirical from delay SSA\n({n_traj} trajectories)")
ax.set_xlabel("time")
ax.set_ylabel("P(B = 1)")
ax.set_title("Delay-SSA hits PH CDF")
ax.legend(fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "ssa_delayed.png", dpi=120)
print("Saved ssa_delayed.png")
print(f"Max |empirical - analytical| CDF error: "
      f"{float(np.max(np.abs(emp_cdf - ph.cdf(t_grid)))):.4f}")
