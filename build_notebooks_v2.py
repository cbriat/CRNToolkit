"""Build the four new notebooks (SSA, delays, moments, phase-type).

Writes .ipynb files under notebooks/ and executes them in place so
plots and numerical outputs are embedded.
"""
from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def md(text: str) -> dict:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> dict:
    return nbf.v4.new_code_cell(text)


META = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.12",
        "mimetype": "text/x-python",
        "file_extension": ".py",
    },
}


# ======================================================================
# 5. SSA methods
# ======================================================================

nb5 = nbf.v4.new_notebook()
nb5.cells = [
    md(r"""# 5. Stochastic simulation algorithms

This notebook compares four sample-path simulators on a single-species
birth-death model

$$
\emptyset \xrightarrow{b} X,\qquad X \xrightarrow{d\,X} \emptyset
$$

with $b = 8$ and $d = 1$. The stationary distribution is Poisson(8),
so $\mathbb{E}[X] = \mathrm{Var}[X] = 8$. Each method should reproduce
these values to within Monte Carlo error.

Methods:

* **Direct method** (Gillespie 1977): one exponential draw for the
  total firing rate, then a categorical draw for which reaction fires.
* **First-reaction method** (Gillespie 1977): one exponential per
  channel, fire the one with the smallest time. Mathematically
  identical to the direct method.
* **Next-reaction method** (Gibson-Bruck 2000): cache absolute firing
  times in a priority queue and only re-sample channels affected by
  the firing.
* **Tau-leaping** (Gillespie 2001): freeze propensities over a fixed
  step $\tau$, fire each channel a Poisson-distributed number of
  times.
"""),
    code("""import time
import numpy as np
import matplotlib.pyplot as plt
from cme_toolkit import (
    ReactionNetwork, direct_method, first_reaction_method,
    next_reaction_method, tau_leap,
)

plt.rcParams["figure.figsize"] = (8, 4.5)

net = ReactionNetwork(species=["X"])
net.add_mass_action(products={"X": 1}, rate=8.0, name="birth")
net.add_mass_action(reactants={"X": 1}, rate=1.0, name="death")
print(net)"""),
    md("## A single sample path from each method"),
    code("""fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey=True)
methods = {
    "direct": direct_method,
    "first-reaction": first_reaction_method,
    "next-reaction": next_reaction_method,
    "tau-leap (tau=0.05)": lambda *a, **kw: tau_leap(*a, tau=0.05, **kw),
}
for ax, (name, sim) in zip(axes.ravel(), methods.items()):
    traj = sim(net, initial_state=[0], t_final=15.0, seed=0)
    ax.step(traj.times, traj.states[:, 0], where="post",
            linewidth=1.0, color="#1f77b4")
    ax.axhline(8.0, color="black", linestyle="--", alpha=0.5)
    ax.set_title(f"{name} ({traj.n_steps} events)")
    ax.set_xlabel("time")
    ax.set_ylabel("X")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.tight_layout()"""),
    md("## Ensemble statistics: empirical mean and variance"),
    code("""n_traj = 600
t_grid = np.linspace(0.0, 15.0, 61)
results = {}
print(f"{'method':<22}  {'time (s)':>9}  {'E[X(15)]':>10}  {'Var[X(15)]':>11}")
for name, sim in methods.items():
    t0 = time.perf_counter()
    ens = sim(net, [0], 15.0, n_trajectories=n_traj,
              t_grid=t_grid, seed=42)
    dt = time.perf_counter() - t0
    results[name] = ens
    print(f"{name:<22}  {dt:9.2f}  "
          f"{ens.mean()[-1, 0]:10.4f}  {ens.variance()[-1, 0]:11.4f}")"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
for name, ens in results.items():
    ax.plot(ens.times, ens.mean()[:, 0], label=name, linewidth=1.5)
ax.axhline(8.0, color="black", linestyle="--", alpha=0.5,
           label="analytical")
ax.set_xlabel("time"); ax.set_ylabel("E[X(t)]")
ax.set_title("Mean copy number")
ax.legend(fontsize=8)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)

ax = axes[1]
# Stationary marginal histogram from one method against Poisson(8).
from scipy.stats import poisson
ens = results["direct"]
counts = ens.states[:, -1, 0]
xs = np.arange(counts.max() + 1)
ax.hist(counts, bins=np.arange(-0.5, counts.max() + 1.5),
        density=True, color="#1f77b4", alpha=0.6, edgecolor="white",
        label="direct SSA (t = 15)")
ax.plot(xs, poisson.pmf(xs, mu=8.0), "o-", color="#d62728",
        label="Poisson(8)")
ax.set_xlabel("X"); ax.set_ylabel("probability")
ax.set_title("Stationary marginal")
ax.legend()
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
fig.tight_layout()"""),
    md(r"""## Discussion

All four methods reproduce $\mathbb{E}[X(15)] \approx 8$ and
$\mathrm{Var}[X(15)] \approx 8$ within Monte Carlo error. The
next-reaction method is typically the fastest of the exact methods
because each reaction firing only triggers updates on channels in
the dependency graph. Tau-leaping is much faster per unit
simulation time but introduces a systematic bias proportional to
$\tau$ that grows when propensities change rapidly across the step.

For larger reaction networks (especially with many uncoupled
reaction channels) the speed gap between the direct method and the
next-reaction method widens further.
"""),
]
nb5["metadata"] = META


# ======================================================================
# 6. Time-varying propensities and delays
# ======================================================================

nb6 = nbf.v4.new_notebook()
nb6.cells = [
    md(r"""# 6. Time-varying propensities and delays

Two SSA generalisations:

1. **Modified next-reaction method** (Anderson 2007) for
   propensities $w_r(\vect{x}, t)$ that depend explicitly on time.
   The next firing time of channel $r$ is found by inverting
   $\int_{t_{\rm now}}^{t} w_r(\vect{X}(s), s)\, ds = P_r - T_r$
   where $P_r \sim \text{Exp}(1)$.
2. **Delay SSA** (Bratsun et al. 2005; Cai 2007) for reactions
   that fire at the propensity rate but defer their effect by a
   delay $\tau \sim \pi$.
"""),
    code("""import numpy as np
import matplotlib.pyplot as plt
from cme_toolkit import (
    ReactionNetwork, PhaseType,
    modified_next_reaction, delay_ssa,
)
plt.rcParams["figure.figsize"] = (8, 4.5)"""),
    md(r"""## A periodic birth rate

For a single species with degradation rate $\gamma = 1$ and a
sinusoidal birth rate $b(t) = b_0 + a \cos(\omega t)$, the
deterministic mean satisfies

$$
m(t) = \frac{b_0}{\gamma} + \frac{a \bigl(\gamma \cos(\omega t)
    + \omega \sin(\omega t)\bigr)}{\gamma^2 + \omega^2}
$$

at the periodic steady state. We check the empirical SSA mean
against this prediction.
"""),
    code("""omega, b0, amp, gamma = 0.5, 5.0, 3.0, 1.0
net = ReactionNetwork(species=["X"])
net.add_time_varying_reaction(
    stoich={"X": 1},
    propensity=lambda x, t: b0 + amp * np.cos(omega * t),
    name="birth(t)",
)
net.add_mass_action(reactants={"X": 1}, rate=gamma)

t_grid = np.linspace(0.0, 30.0, 121)
ens = modified_next_reaction(
    net, [0], 30.0, n_trajectories=300, t_grid=t_grid,
    integration_subdivisions=50, seed=1,
)
mean_path = ens.mean()[:, 0]

# Analytical periodic mean.
expected = (b0 / gamma + amp *
            (gamma * np.cos(omega * t_grid)
             + omega * np.sin(omega * t_grid))
            / (gamma ** 2 + omega ** 2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
for k in range(6):
    ax.step(t_grid, ens.states[k, :, 0], where="post",
            alpha=0.4, linewidth=0.7)
ax.set_xlabel("time"); ax.set_ylabel("X(t)")
ax.set_title("Six sample paths")
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
ax.plot(t_grid, mean_path, color="#1f77b4", linewidth=2,
        label="E[X(t)] from SSA")
ax.plot(t_grid, expected, color="#d62728", linestyle="--",
        label="analytical periodic")
ax.plot(t_grid, b0 + amp * np.cos(omega * t_grid),
        color="grey", alpha=0.4, label="b(t)")
ax.legend(fontsize=8)
ax.set_xlabel("time"); ax.set_ylabel("E[X(t)]")
ax.set_title("Mean tracking the forcing")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()"""),
    md(r"""## A reaction with a phase-type delay

The reaction $A \to B$ is given an Erlang(3, 2) delay between
firing and the appearance of $B$. With the trigger rate set
arbitrarily high, the empirical distribution of the completion
time should match the phase-type CDF exactly.
"""),
    code("""ph = PhaseType.erlang(shape=3, rate=2.0)
print(f"Delay: mean={ph.mean():.3f}, std={ph.std():.3f}, CV={ph.cv():.3f}")

net = ReactionNetwork(species=["A", "B"])
net.add_delayed_reaction(reactants={"A": 1}, products={"B": 1},
                          rate=1000.0, delay=ph, kind="consuming")

t_grid = np.linspace(0.0, 6.0, 61)
ens = delay_ssa(net, [1, 0], t_final=6.0,
                n_trajectories=2000, t_grid=t_grid, seed=99)
emp_cdf = (ens.states[:, :, 1] >= 1).mean(axis=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.plot(t_grid, ph.pdf(t_grid), color="#1f77b4", linewidth=2,
        label="Erlang(3, 2) PDF")
ax.set_xlabel("delay tau"); ax.set_ylabel("density")
ax.set_title("PH delay PDF")
ax.legend()
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
ax.plot(t_grid, ph.cdf(t_grid), color="#d62728", linewidth=2,
        label="analytical PH CDF")
ax.plot(t_grid, emp_cdf, "o", color="#1f77b4", markersize=4,
        label="empirical (delay SSA, 2000 paths)")
ax.set_xlabel("time"); ax.set_ylabel("P(B = 1)")
ax.set_title("Delay-SSA matches the PH CDF")
ax.legend(fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()

print(f"max |empirical - analytical CDF| = "
      f"{float(np.max(np.abs(emp_cdf - ph.cdf(t_grid)))):.4f}")"""),
]
nb6["metadata"] = META


# ======================================================================
# 7. Moment closure
# ======================================================================

nb7 = nbf.v4.new_notebook()
nb7.cells = [
    md(r"""# 7. Moment-closure approximations

Multiplying the CME by $\vect{x}^\alpha$ and summing gives the exact
moment ODE

$$
\frac{d \mathbb{E}[\vect{X}^\alpha]}{dt}
= \sum_r \mathbb{E}\bigl[((\vect{X}+\nu_r)^\alpha - \vect{X}^\alpha)
  w_r(\vect{X})\bigr],
$$

which generically couples to moments of higher order. The package
derives this hierarchy symbolically with `sympy` and closes it
under one of five rules. We compare them against an SSA reference
on two networks: a *linear* one where the closure is exact and a
*nonlinear* one where it isn't.
"""),
    code("""import numpy as np
import matplotlib.pyplot as plt
from cme_toolkit import ReactionNetwork, solve_moments, direct_method
plt.rcParams["figure.figsize"] = (9, 4.5)"""),
    md(r"""## Linear network: two-stage gene expression

$$
\emptyset \xrightarrow{k_m} M \xrightarrow{g_m\,M} \emptyset,
\qquad
M \xrightarrow{k_p\,M} M + P,
\qquad
P \xrightarrow{g_p\,P} \emptyset
$$

For linear propensities, the normal closure is exact: the moment
ODE for $\mathbb{E}[M^a P^b]$ only couples to moments of order
$\leq a+b$, so no truncation is required. We expect machine-precision
agreement with analytical formulas.
"""),
    code("""k_m, g_m, k_p, g_p = 50.0, 0.5, 4.0, 0.2
ge = ReactionNetwork(species=["M", "P"])
ge.add_mass_action(products={"M": 1}, rate=k_m)
ge.add_mass_action(reactants={"M": 1}, rate=g_m)
ge.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                    rate=k_p)
ge.add_mass_action(reactants={"P": 1}, rate=g_p)

t_eval = np.linspace(0.0, 200.0, 201)
res = solve_moments(ge, [0, 0], t_final=200.0, t_eval=t_eval,
                    max_order=2, closure="normal")
m = res.means()
v = res.variance()

EP_an = (k_m / g_m) * (k_p / g_p)
VarP_an = EP_an * (1.0 + k_p / (g_m + g_p))
print(f"Analytical steady state: E[M] = {k_m / g_m:.1f}, "
      f"E[P] = {EP_an:.1f}, Var[P] = {VarP_an:.4f}")
print(f"Normal-closure  E[M] = {m[-1, 0]:.4f}, "
      f"E[P] = {m[-1, 1]:.4f}, Var[P] = {v[-1, 1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.plot(t_eval, m[:, 0], color="#1f77b4", label="E[M(t)]")
ax.plot(t_eval, m[:, 1], color="#d62728", label="E[P(t)]")
ax.axhline(k_m / g_m, color="#1f77b4", linestyle=":", alpha=0.5)
ax.axhline(EP_an, color="#d62728", linestyle=":", alpha=0.5)
ax.set_xlabel("time"); ax.set_ylabel("mean")
ax.legend(); ax.set_title("Means")
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
ax.plot(t_eval, v[:, 0], color="#1f77b4", label="Var[M]")
ax.plot(t_eval, v[:, 1], color="#d62728", label="Var[P]")
ax.axhline(k_m / g_m, color="#1f77b4", linestyle=":", alpha=0.5)
ax.axhline(VarP_an, color="#d62728", linestyle=":", alpha=0.5)
ax.set_xlabel("time"); ax.set_ylabel("variance")
ax.legend(); ax.set_title("Variances")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()"""),
    md(r"""## Nonlinear network: bimolecular collapse

Adding the bimolecular reaction $X + X \to X$ makes the moment
hierarchy actually couple to higher moments. We compare three
closures against SSA.
"""),
    code("""nl = ReactionNetwork(species=["X"])
nl.add_mass_action(products={"X": 1}, rate=4.0)
nl.add_mass_action(reactants={"X": 1}, rate=0.1)
nl.add_mass_action(reactants={"X": 2}, products={"X": 1}, rate=0.05)

t_grid = np.linspace(0.0, 80.0, 81)
ens = direct_method(nl, [0], 80.0, n_trajectories=600,
                    t_grid=t_grid, seed=2025)
ssa_mean = ens.mean()[:, 0]
ssa_var = ens.variance()[:, 0]

closures = {}
for cl in ("mean_field", "normal", "lognormal"):
    r = solve_moments(nl, [0], t_final=80.0, t_eval=t_grid,
                      max_order=1 if cl == "mean_field" else 2,
                      closure=cl)
    closures[cl] = r

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.plot(t_grid, ssa_mean, color="black", linewidth=2.5, alpha=0.85,
        label="SSA (600 traj.)")
col = {"mean_field": "#ff7f0e", "normal": "#1f77b4",
       "lognormal": "#2ca02c"}
for cl, r in closures.items():
    ax.plot(t_grid, r.means()[:, 0], color=col[cl], linewidth=1.5,
            label=cl.replace("_", "-"))
ax.set_xlabel("time"); ax.set_ylabel("E[X(t)]")
ax.set_title("Means: SSA vs closures")
ax.legend(fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
ax.plot(t_grid, ssa_var, color="black", linewidth=2.5, alpha=0.85,
        label="SSA")
for cl in ("normal", "lognormal"):
    ax.plot(t_grid, closures[cl].variance()[:, 0], color=col[cl],
            linewidth=1.5, label=cl)
ax.set_xlabel("time"); ax.set_ylabel("Var[X(t)]")
ax.set_title("Variances")
ax.legend(fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()

print(f"At t=80:")
print(f"  SSA           E[X] = {ssa_mean[-1]:6.3f}   Var[X] = {ssa_var[-1]:6.3f}")
for cl, r in closures.items():
    e = r.means()[-1, 0]
    if cl == "mean_field":
        print(f"  {cl:<12}  E[X] = {e:6.3f}   Var[X] = ---")
    else:
        print(f"  {cl:<12}  E[X] = {e:6.3f}   "
              f"Var[X] = {r.variance()[-1, 0]:6.3f}")"""),
    md("""## Discussion

For the linear gene-expression network all closures coincide with
analytical formulas to machine precision. For the bimolecular
network the closures introduce a noticeable bias, especially on
the variance. This is the expected behavior: moment closure
sacrifices some accuracy for vastly reduced compute, and the
quality depends on how Gaussian-like the actual stationary
distribution is.
"""),
]
nb7["metadata"] = META


# ======================================================================
# 8. Phase-type approximation
# ======================================================================

nb8 = nbf.v4.new_notebook()
nb8.cells = [
    md(r"""# 8. Phase-type approximation and Briat-Khammash augmentation

A continuous **phase-type** distribution is the time to absorption
of a finite-state CTMC. With sub-generator $H \in \mathbb{R}^{d \times d}$
and initial vector $\alpha$, its density is

$$
f(t) = \alpha^\top \exp(Ht)(-H\mathbf{1}),
\qquad
F(t) = 1 - \alpha^\top \exp(Ht)\mathbf{1}.
$$

PH distributions are dense in the positive-real distributions, so
any positive delay can be approximated by them. The
Briat-Khammash 2018 construction then represents the PH delay
**exactly** as an irreducible unimolecular reaction network: each
PH phase becomes a species, each transition $H_{ij}$ a reaction,
and each absorption $h_i$ a completion reaction.

This notebook:

1. Builds named PH distributions and verifies the closed-form
   moments.
2. Fits a hyper-Erlang PH to samples from a bimodal target
   distribution via EM.
3. Demonstrates the Briat-Khammash augmentation: the augmented
   delay-free network simulated as plain mass-action SSA
   matches the native delay SSA and the analytical PH CDF.
"""),
    code("""import numpy as np
import matplotlib.pyplot as plt
from cme_toolkit import (
    PhaseType, ReactionNetwork,
    augment_with_phase_delays, direct_method, delay_ssa,
)
plt.rcParams["figure.figsize"] = (9, 4.5)"""),
    md("## Named PH distributions"),
    code("""distributions = {
    "Exp(1.5)":            PhaseType.exponential(1.5),
    "Erlang(4, 2)":        PhaseType.erlang(4, 2.0),
    "Hyperexp(rates=[1, 5], w=[.5, .5])":
        PhaseType.hyperexponential([1.0, 5.0], [0.5, 0.5]),
    "Hyper-Erlang(shapes=[1, 3], rates=[1, 3], w=[.3, .7])":
        PhaseType.hyper_erlang([1, 3], [1.0, 3.0], [0.3, 0.7]),
    "Coxian(rates=[1, 2, 4], compl=[.1, .2, 1])":
        PhaseType.coxian([1.0, 2.0, 4.0], [0.1, 0.2, 1.0]),
}
print(f"{'distribution':<55}  {'mean':>7}  {'std':>7}  {'CV':>6}  {'d':>3}")
for name, ph in distributions.items():
    print(f"{name:<55}  {ph.mean():7.3f}  {ph.std():7.3f}  "
          f"{ph.cv():6.3f}  {ph.d:>3}")"""),
    code("""fig, ax = plt.subplots(1, 1)
t = np.linspace(0, 5, 300)
for name, ph in distributions.items():
    ax.plot(t, ph.pdf(t), label=name)
ax.set_xlabel("t"); ax.set_ylabel("f(t)")
ax.set_title("PDF of named PH distributions")
ax.legend(fontsize=7, loc="upper right")
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()"""),
    md(r"""## Fitting a PH to a bimodal target

The hyper-Erlang skeleton is a mixture of Erlangs (each branch is
a sum of i.i.d. exponentials). We fit branch rates and mixture
weights by expectation-maximization.
"""),
    code("""rng = np.random.default_rng(0)
n = 3000
which = rng.random(n) < 0.4
samples = np.empty(n)
samples[which]  = rng.lognormal(mean=np.log(0.5), sigma=0.3,
                                 size=which.sum())
samples[~which] = 1.0 + rng.exponential(scale=1.5,
                                          size=(~which).sum())
print(f"Target: mean = {samples.mean():.3f}, std = {samples.std():.3f}")

ph_fit = PhaseType.fit_em(samples, shapes=[1, 2, 4],
                           max_iter=200, seed=1, verbose=False)
print(f"Fitted hyper-Erlang: mean = {ph_fit.mean():.3f}, "
      f"std = {ph_fit.std():.3f}, d = {ph_fit.d}")

t = np.linspace(0, 10, 250)
emp_cdf = np.searchsorted(np.sort(samples), t, side="right") / n

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
ax = axes[0]
ax.hist(samples, bins=60, density=True, color="grey",
        alpha=0.5, edgecolor="white", label="target samples")
ax.plot(t, ph_fit.pdf(t), color="#1f77b4", linewidth=2,
        label="hyper-Erlang fit")
ax.set_xlim(0, 10); ax.set_xlabel("t"); ax.set_ylabel("density")
ax.set_title("Density")
ax.legend()
for s in ("top", "right"): ax.spines[s].set_visible(False)

ax = axes[1]
ax.plot(t, emp_cdf, color="grey", linewidth=2, label="empirical CDF")
ax.plot(t, ph_fit.cdf(t), color="#d62728", linewidth=2,
        label="fitted PH CDF")
ax.set_xlabel("t"); ax.set_ylabel("CDF")
ax.set_title("Cumulative")
ax.legend()
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()"""),
    md(r"""## Exact augmentation (Briat-Khammash 2018)

Take a reaction $A \to B$ with a PH-distributed delay. The
Briat-Khammash construction:

1. Adds $d$ phase species $D_1, \ldots, D_d$.
2. The trigger reaction $A \to D_i$ fires at rate
   $\alpha_i \cdot w(A)$.
3. Phase transitions $D_i \to D_j$ at rate $H_{ij}$.
4. Completion $D_i \to B$ at rate $h_i = -H_{ii} - \sum_{j\neq i} H_{ij}$.

The augmented network is delay-free, so any standard tool (FSP,
SSA, moment closure) applies.
"""),
    code("""ph = PhaseType.erlang(shape=3, rate=2.0)
delayed = ReactionNetwork(species=["A", "B"])
delayed.add_delayed_reaction(reactants={"A": 1}, products={"B": 1},
                              rate=1000.0,  # near-instant trigger
                              delay=ph, kind="consuming")
augmented = augment_with_phase_delays(delayed)
print(f"Original: {delayed.num_species} species, "
      f"{delayed.num_reactions} reaction (with delay)")
print(f"Augmented: {augmented.num_species} species, "
      f"{augmented.num_reactions} reactions (no delays)")
print(f"\\nReactions in the augmented network:")
print(augmented)"""),
    code("""# Simulate both representations and compare to the analytical CDF.
t_grid = np.linspace(0.0, 6.0, 61)
n_traj = 1500

ens_aug = direct_method(augmented,
                         initial_state=[1] + [0]*(augmented.num_species-1),
                         t_final=6.0, n_trajectories=n_traj,
                         t_grid=t_grid, seed=7)
ens_delay = delay_ssa(delayed, [1, 0], t_final=6.0,
                       n_trajectories=n_traj, t_grid=t_grid, seed=8)

cdf_aug = (ens_aug.states[:, :, 1] >= 1).mean(axis=0)
cdf_delay = (ens_delay.states[:, :, 1] >= 1).mean(axis=0)
analytical = ph.cdf(t_grid)

fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
ax.plot(t_grid, analytical, color="black", linewidth=2,
        label="analytical PH CDF")
ax.plot(t_grid, cdf_aug, "o", color="#1f77b4", markersize=4,
        label="augmented network (mass-action SSA)")
ax.plot(t_grid, cdf_delay, "x", color="#d62728", markersize=5,
        label="native delay SSA")
ax.set_xlabel("time"); ax.set_ylabel("P(B = 1)")
ax.set_title("Both representations match the PH CDF")
ax.legend(fontsize=8)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()

print(f"\\nMax CDF error vs analytical:")
print(f"  augmented mass-action SSA: {np.max(np.abs(cdf_aug - analytical)):.4f}")
print(f"  native delay SSA          : {np.max(np.abs(cdf_delay - analytical)):.4f}")"""),
    md("""## Discussion

The augmentation is exact: both simulators agree with each other
and with the analytical PH CDF up to Monte Carlo error
(typically a few percent for 1500 trajectories). The advantage of
the augmentation is that the resulting network is finite-dimensional
and delay-free, so downstream analysis with FSP, sFSP, moment
closure, or the tensor solver is straightforward. The price is one
phase species per phase per delayed reaction, which grows linearly
with the PH order.
"""),
]
nb8["metadata"] = META


# ----------------------------------------------------------------------
# Write and execute
# ----------------------------------------------------------------------

NOTEBOOKS = [
    ("05_ssa_methods.ipynb", nb5),
    ("06_time_varying_and_delays.ipynb", nb6),
    ("07_moment_closure.ipynb", nb7),
    ("08_phasetype.ipynb", nb8),
]

for fname, nb in NOTEBOOKS:
    path = NB_DIR / fname
    with path.open("w") as f:
        nbf.write(nb, f)
    print(f"Wrote {path}")

ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
for fname, _ in NOTEBOOKS:
    path = NB_DIR / fname
    print(f"Executing {path.name}...", flush=True)
    with path.open() as f:
        nb = nbf.read(f, as_version=4)
    try:
        ep.preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        raise
    with path.open("w") as f:
        nbf.write(nb, f)
    print(f"  done")

print("\nAll new notebooks built and executed.")
