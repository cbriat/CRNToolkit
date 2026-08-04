"""
Phase-type approximation and the Briat-Khammash construction
============================================================

Phase-type (PH) distributions are dense in the family of positive
distributions, and they have an exact representation as the time to
absorption of a finite-state CTMC. Briat and Khammash (2018) showed
that this CTMC representation lets you implement any PH-distributed
delay *exactly* as an irreducible unimolecular reaction network. The
augmented network is delay-free and can be analyzed with any standard
CME tool (FSP, SSA, moments).

This example does three things:

1. Fits a hyper-Erlang PH to samples drawn from a target distribution
   (a heavy-tailed mixture).
2. Plots the fitted PDF and CDF against the target.
3. Converts the fitted PH into a reaction network and simulates the
   augmented network to verify that the empirical delay distribution
   matches the analytical one.
"""
import matplotlib.pyplot as plt
import numpy as np

from cme_toolkit import (
    PhaseType,
    ReactionNetwork,
    augment_with_phase_delays,
    delay_ssa,
    direct_method,
)
from pathlib import Path

_OUT = Path(__file__).resolve().parent


# --------------------------------------------------------------------------
# 1. Target: a bimodal mixture (lognormal + shifted exponential)
# --------------------------------------------------------------------------
rng = np.random.default_rng(0)
n_samples = 4000
component = rng.random(n_samples) < 0.4
samples = np.empty(n_samples)
samples[component]  = rng.lognormal(mean=np.log(0.5), sigma=0.3,
                                     size=component.sum())
samples[~component] = 1.0 + rng.exponential(scale=1.5,
                                              size=(~component).sum())
print(f"Target: 40% lognormal(mean=log 0.5, sigma=0.3) + "
      f"60% (1 + Exp(1.5))")
print(f"  sample mean = {samples.mean():.3f},  "
      f"sample std = {samples.std():.3f}")


# --------------------------------------------------------------------------
# 2. Fit a hyper-Erlang PH with three branches
# --------------------------------------------------------------------------
print("\nFitting hyper-Erlang PH with shapes (1, 2, 4)...")
ph = PhaseType.fit_em(samples, shapes=[1, 2, 4], max_iter=200,
                      seed=1, verbose=False)
print(f"  fitted mean = {ph.mean():.3f},  fitted std = {ph.std():.3f}")
print(f"  PH dimension d = {ph.d}")

# Compare PDF and CDF.
t = np.linspace(0.0, 10.0, 200)
pdf_fit = ph.pdf(t)
cdf_fit = ph.cdf(t)

# Empirical PDF (histogram) and CDF.
emp_cdf = np.searchsorted(np.sort(samples), t, side="right") / n_samples

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.hist(samples, bins=60, density=True, alpha=0.5, color="grey",
        edgecolor="white", label="target samples")
ax.plot(t, pdf_fit, color="#1f77b4", linewidth=2, label="fitted PH PDF")
ax.set_xlim(0, 10)
ax.set_xlabel("t")
ax.set_ylabel("density")
ax.set_title("Hyper-Erlang fit (PDF)")
ax.legend()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

ax = axes[1]
ax.plot(t, emp_cdf, color="grey", linewidth=2, label="empirical CDF")
ax.plot(t, cdf_fit, color="#d62728", linewidth=2, label="fitted PH CDF")
ax.set_xlabel("t")
ax.set_ylabel("CDF")
ax.set_title("Hyper-Erlang fit (CDF)")
ax.legend()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "phasetype_fitting.png", dpi=120)
print("Saved phasetype_fitting.png")


# --------------------------------------------------------------------------
# 3. Briat-Khammash: use the fitted PH as a delay in a reaction network
# --------------------------------------------------------------------------
print("\nUsing the fitted PH as a delay in a reaction A -> B...")
net = ReactionNetwork(species=["A", "B"])
net.add_delayed_reaction(
    reactants={"A": 1}, products={"B": 1},
    rate=1000.0,        # trigger essentially immediate
    delay=ph, kind="consuming",
    name="A -> B (PH-delayed)",
)
print(f"  delayed network: {net.num_species} species, "
      f"{net.num_reactions} reaction")

aug = augment_with_phase_delays(net)
print(f"  augmented network: {aug.num_species} species, "
      f"{aug.num_reactions} reactions")
print(f"  augmented has_delays = {aug.has_delays}")

# Simulate the augmented network as a plain mass-action SSA: starting
# with one A molecule, the time to B = 1 should match the PH CDF.
n_traj = 2000
t_grid = np.linspace(0.0, 10.0, 201)
x0 = [1] + [0] * (aug.num_species - 1)
ens = direct_method(aug, initial_state=x0, t_final=10.0,
                     n_trajectories=n_traj, t_grid=t_grid, seed=7)
emp_b = (ens.states[:, :, 1] >= 1).mean(axis=0)

# For reference also run the delay SSA on the original network.
ens2 = delay_ssa(net, initial_state=[1, 0], t_final=10.0,
                  n_trajectories=n_traj, t_grid=t_grid, seed=8)
emp_b2 = (ens2.states[:, :, 1] >= 1).mean(axis=0)

fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
ax.plot(t_grid, ph.cdf(t_grid), color="black", linewidth=2,
        label="PH CDF (analytical)")
ax.plot(t_grid, emp_b, "o", color="#1f77b4", markersize=3,
        label="augmented network (mass-action SSA)")
ax.plot(t_grid, emp_b2, "x", color="#d62728", markersize=4,
        label="delay SSA (Bratsun 2005)")
ax.set_xlabel("time")
ax.set_ylabel("P(B = 1)")
ax.set_title("Briat-Khammash exact augmentation:\nboth approaches "
             "match the PH CDF")
ax.legend(fontsize=8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(_OUT / "phasetype_augmentation.png", dpi=120)
print("Saved phasetype_augmentation.png")
err1 = float(np.max(np.abs(emp_b - ph.cdf(t_grid))))
err2 = float(np.max(np.abs(emp_b2 - ph.cdf(t_grid))))
print(f"\nMax CDF error: augmented mass-action  = {err1:.4f}")
print(f"               native delay SSA       = {err2:.4f}")
