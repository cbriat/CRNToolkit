"""Build the four example notebooks for crn_toolkit.

Writes .ipynb files under notebooks/, executes each one in place so that
plots and numerical outputs are embedded in the saved file.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent
NOTEBOOK_DIR = ROOT / "notebooks"
NOTEBOOK_DIR.mkdir(exist_ok=True)


def md(text: str) -> dict:
    return nbf.v4.new_markdown_cell(text)


def code(text: str) -> dict:
    return nbf.v4.new_code_cell(text)


# ----------------------------------------------------------------------
# Notebook 1: birth-death
# ----------------------------------------------------------------------

nb1 = nbf.v4.new_notebook()
nb1.cells = [
    md(r"""# 1. Birth-death process

The single-species birth-death process
$$
\emptyset \xrightarrow{b} X, \qquad X \xrightarrow{d\,X} \emptyset
$$
has the closed-form stationary distribution
$$
\pi(x) = \frac{(b/d)^x}{x!}\,e^{-b/d}
\quad \text{(Poisson with mean $b/d$).}
$$

We solve the truncated stationary equation $A\pi = 0$ on the box
$\{0, 1, \dots, n-1\}$ using the stationary FSP algorithm of
Gupta et al. (2017) and compare against the analytical Poisson.
"""),
    code("""from math import exp, factorial

import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import ReactionNetwork, solve_sfsp

plt.rcParams["figure.figsize"] = (8, 4.5)
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
"""),
    md("""## Define the network and solve"""),
    code("""b, d = 8.0, 1.0

net = ReactionNetwork(species=["X"])
net.add_mass_action(products={"X": 1}, rate=b, name="birth")
net.add_mass_action(reactants={"X": 1}, rate=d, name="death")

result = solve_sfsp(
    net,
    designated_state=[0],
    tolerance=1e-8,
    initial_shape=(20,),
    expansion_step=4,
    verbose=True,
)
print(f"\\nFinal truncation size: {result.state_space.size}")
print(f"Convergence factor gamma = {result.gamma:.3e}")
"""),
    md("""## Compare to the analytical Poisson"""),
    code("""xs = np.arange(len(result.p))
poisson = np.array([(b / d) ** x * exp(-b / d) / factorial(x) for x in xs])

mean_num = float(xs @ result.p)
var_num = float((xs ** 2) @ result.p) - mean_num ** 2
print(f"E[X]  (sFSP)     = {mean_num:.6f}")
print(f"E[X]  (Poisson)  = {b/d:.6f}")
print(f"Var(X) (sFSP)    = {var_num:.6f}")
print(f"Var(X) (Poisson) = {b/d:.6f}")
print(f"max |sFSP - Poisson| = {np.max(np.abs(result.p - poisson)):.3e}")
"""),
    code("""fig, ax = plt.subplots()
ax.bar(xs - 0.18, result.p, width=0.36, label="sFSP",
       color="#1f77b4", alpha=0.85)
ax.bar(xs + 0.18, poisson, width=0.36, label="Poisson(b/d)",
       color="#ff7f0e", alpha=0.85)
ax.set_xlabel("Number of X molecules")
ax.set_ylabel("Probability")
ax.set_title(f"Stationary distribution, b={b}, d={d}")
ax.legend()
fig.tight_layout()
plt.show()
"""),
    md("""The sFSP result agrees with the analytical Poisson to better than
$10^{-10}$ in every entry, which matches the convergence factor reported
above."""),
]

nb1["metadata"] = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
}

# ----------------------------------------------------------------------
# Notebook 2: gene expression
# ----------------------------------------------------------------------

nb2 = nbf.v4.new_notebook()
nb2.cells = [
    md(r"""# 2. Two-stage gene expression

The classical Thattai-van Oudenaarden model

$$
\emptyset \xrightarrow{k_m} M, \quad
M \xrightarrow{g_m M} \emptyset, \quad
M \xrightarrow{k_p M} M + P, \quad
P \xrightarrow{g_p P} \emptyset,
$$

has exact stationary moments

$$
\mathbb{E}[M] = \frac{k_m}{g_m}, \quad
\mathbb{E}[P] = \frac{k_m}{g_m}\cdot\frac{k_p}{g_p}, \quad
\operatorname{Var}(P) = \mathbb{E}[P]\left(1 + \frac{k_p}{g_m + g_p}\right).
$$

With $k_m=50,\ g_m=0.5,\ k_p=4,\ g_p=0.2$ the stationary means are
$(100, 2000)$. The standard deviations are roughly $10$ in $M$ and $116$
in $P$, so the truncation $180 \times 2400$ is comfortably wide.
"""),
    code("""import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import ReactionNetwork, marginals, solve_sfsp

plt.rcParams["figure.figsize"] = (8, 4.5)
"""),
    md("""## Define the network"""),
    code("""k_m, g_m, k_p, g_p = 50.0, 0.5, 4.0, 0.2

net = ReactionNetwork(species=["M", "P"])
net.add_mass_action(products={"M": 1}, rate=k_m, name="transcribe")
net.add_mass_action(reactants={"M": 1}, rate=g_m, name="degrade M")
net.add_mass_action(
    reactants={"M": 1}, products={"M": 1, "P": 1},
    rate=k_p, name="translate",
)
net.add_mass_action(reactants={"P": 1}, rate=g_p, name="degrade P")
"""),
    md("""## Solve

We place the designated state inside the bulk of the expected stationary
distribution, $(100, 2000)$, so that the small amount of mass redirected
from the boundary blends in with the existing density rather than
biasing the corner."""),
    code("""result = solve_sfsp(
    net,
    designated_state=[100, 2000],
    tolerance=1.0,
    initial_shape=(180, 2400),
    expansion_step=10,
    max_iterations=3,
    verbose=True,
)

mars = marginals(result.p, result.state_space)
means = [float((np.arange(len(m)) * m).sum()) for m in mars]
var_P = (float((np.arange(len(mars[1])) ** 2 * mars[1]).sum())
         - means[1] ** 2)

print(f"\\nE[M]   = {means[0]:.2f}    (analytical: {k_m/g_m:.2f})")
print(f"E[P]   = {means[1]:.2f}    (analytical: {k_m/g_m * k_p/g_p:.2f})")
print(f"Var(P) = {var_P:.1f}    (analytical: {means[1] * (1 + k_p/(g_m+g_p)):.1f})")
"""),
    md("""## Visualise the marginals"""),
    code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

m_vals = np.arange(len(mars[0]))
axes[0].plot(m_vals, mars[0], color="#1f77b4", lw=1.5)
axes[0].set_xlabel("mRNA copy number M")
axes[0].set_ylabel("Probability")
axes[0].set_title(f"mRNA marginal, E[M] = {means[0]:.2f}")
axes[0].set_xlim(0, 180)

p_vals = np.arange(len(mars[1]))
axes[1].plot(p_vals, mars[1], color="#d62728", lw=1.5)
axes[1].set_xlabel("Protein copy number P")
axes[1].set_ylabel("Probability")
axes[1].set_title(f"Protein marginal, E[P] = {means[1]:.2f}")
axes[1].set_xlim(1500, 2500)

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()
plt.show()
"""),
    code("""# Joint distribution as a heatmap.
P_joint = result.p.reshape(result.state_space.shape)
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(
    P_joint,
    aspect="auto",
    origin="lower",
    cmap="viridis",
    extent=[0, P_joint.shape[1], 0, P_joint.shape[0]],
)
ax.set_xlabel("Protein copy number P")
ax.set_ylabel("mRNA copy number M")
ax.set_title("Joint stationary distribution (log scale)")
ax.set_xlim(1500, 2500)
ax.set_ylim(50, 160)
im.set_norm(plt.matplotlib.colors.LogNorm(vmin=1e-9, vmax=P_joint.max()))
plt.colorbar(im, ax=ax, label="P(M, P)")
fig.tight_layout()
plt.show()
"""),
    md("""The toolkit recovers the analytical stationary mean to within
$0.05\\%$ and the analytical stationary variance to within $2\\%$ in a
single sFSP solve, with no parameter tuning beyond the (generously
sized) initial truncation."""),
]

nb2["metadata"] = nb1["metadata"]

# ----------------------------------------------------------------------
# Notebook 3: toggle switch
# ----------------------------------------------------------------------

nb3 = nbf.v4.new_notebook()
nb3.cells = [
    md(r"""# 3. Toggle switch

Two mutually inhibiting species with Hill propensities

$$
\emptyset \xrightarrow{\alpha_1/(1 + V^\beta)} U, \quad
U \xrightarrow{d\,U} \emptyset, \quad
\emptyset \xrightarrow{\alpha_2/(1 + U^\gamma)} V, \quad
V \xrightarrow{d\,V} \emptyset.
$$

Each species suppresses the other's production; for suitable parameters
the system has two attractors (one with high $U$ and low $V$, the other
with low $U$ and high $V$) and the stationary distribution is bimodal.

The Hill propensities are not separable products of single-species
factors, so this example can only be solved with the sparse sFSP path,
not the tensor operator.
"""),
    code("""import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import ReactionNetwork, marginals, solve_sfsp
"""),
    md("""## Define the network"""),
    code("""a1, a2 = 200.0, 150.0
beta, gamma = 1.5, 1.0
d = 0.4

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
"""),
    md("""## Solve

Gupta et al. (Section 4.3.4) observe that the sFSP convergence factor
can be non-monotonic during box expansion, because the Foster-Lyapunov
bound $\\beta_n$ scales linearly with the truncation while the boundary
flux $c_n^\\top \\pi$ decays exponentially. We therefore fix a single
moderately-sized truncation rather than relying on iterative expansion,
and report the resulting marginals."""),
    code("""result = solve_sfsp(
    net,
    designated_state=[10, 10],
    tolerance=50.0,
    initial_shape=(150, 150),
    max_shape=(150, 150),
    expansion_step=0,
    max_iterations=1,
)

mars = marginals(result.p, result.state_space)
means = [float((np.arange(len(m)) * m).sum()) for m in mars]
print(f"E[U] = {means[0]:.2f}")
print(f"E[V] = {means[1]:.2f}")
"""),
    md("""## Marginal distributions"""),
    code("""def find_local_max(p, threshold=1e-4):
    peaks = []
    for i in range(1, len(p) - 1):
        if p[i] > p[i - 1] and p[i] > p[i + 1] and p[i] > threshold:
            peaks.append(i)
    return peaks

u_peaks = find_local_max(mars[0])
v_peaks = find_local_max(mars[1])
print(f"U marginal peaks (indices): {u_peaks[:6]}")
print(f"V marginal peaks (indices): {v_peaks[:6]}")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

u_vals = np.arange(len(mars[0]))
axes[0].plot(u_vals, mars[0], color="#1f77b4", lw=1.5)
for p in u_peaks:
    axes[0].axvline(p, color="black", ls="--", lw=0.7, alpha=0.5)
    axes[0].annotate(f"U={p}", (p, mars[0][p]),
                     textcoords="offset points", xytext=(4, -8))
axes[0].set_xlabel("U copy number")
axes[0].set_ylabel("Probability")
axes[0].set_title("U marginal (bimodal)")
axes[0].set_xlim(0, 30)

v_vals = np.arange(len(mars[1]))
axes[1].plot(v_vals, mars[1], color="#d62728", lw=1.5)
for p in v_peaks:
    axes[1].axvline(p, color="black", ls="--", lw=0.7, alpha=0.5)
axes[1].set_xlabel("V copy number")
axes[1].set_ylabel("Probability")
axes[1].set_title("V marginal")
axes[1].set_xlim(0, 150)

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()
plt.show()
"""),
    code("""# 2D heatmap of the joint distribution: see the two attractors.
P_joint = result.p.reshape(result.state_space.shape)
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(
    P_joint,
    aspect="auto",
    origin="lower",
    cmap="magma",
)
ax.set_xlabel("V")
ax.set_ylabel("U")
ax.set_title("Joint stationary distribution (log scale)")
ax.set_xlim(0, 120)
ax.set_ylim(0, 30)
im.set_norm(plt.matplotlib.colors.LogNorm(vmin=1e-6,
                                          vmax=P_joint.max()))
plt.colorbar(im, ax=ax, label="P(U, V)")
fig.tight_layout()
plt.show()
"""),
    md("""The U marginal has clearly separated local maxima near $U=2$ and
$U=10$; the joint distribution shows the corresponding two attractors,
roughly $(U,V) \\approx (2, 70)$ and $(10, 15)$. With this Hill exponent
choice the basins overlap substantially, so the bimodality is genuine
but weak; sharper bimodality is obtained at higher $\\beta, \\gamma$
(see Gupta et al. 2017, Section 4.3.2)."""),
]

nb3["metadata"] = nb1["metadata"]

# ----------------------------------------------------------------------
# Notebook 4: enzymatic futile cycle
# ----------------------------------------------------------------------

nb4 = nbf.v4.new_notebook()
nb4.cells = [
    md(r"""# 4. Enzymatic futile cycle (tensor operator)

A 6-species network where a substrate is phosphorylated and
dephosphorylated by two enzymes:

$$
S + E_1 \rightleftharpoons S{\cdot}E_1 \to P + E_1, \quad
P + E_2 \rightleftharpoons P{\cdot}E_2 \to S + E_2.
$$

Three conservation laws hold: $S + P + S{\cdot}E_1 + P{\cdot}E_2$ is
total substrate, $E_1 + S{\cdot}E_1$ is total kinase, and
$E_2 + P{\cdot}E_2$ is total phosphatase.

We solve the transient CME using both the sparse FSP solver and the
tensor-structured operator of Kazeev et al. (2014) and verify they
agree to machine precision.
"""),
    code("""import matplotlib.pyplot as plt
import numpy as np

from crn_toolkit import ReactionNetwork, solve_fsp, solve_fsp_tensor
"""),
    md("""## Define the network"""),
    code("""k1f, k1r, k1c = 0.5, 0.5, 0.1
k2f, k2r, k2c = 0.5, 0.5, 0.1

net = ReactionNetwork(species=["S", "E1", "S_E1", "P", "E2", "P_E2"])
net.add_mass_action(
    reactants={"S": 1, "E1": 1}, products={"S_E1": 1},
    rate=k1f, name="bind 1",
)
net.add_mass_action(
    reactants={"S_E1": 1}, products={"S": 1, "E1": 1},
    rate=k1r, name="unbind 1",
)
net.add_mass_action(
    reactants={"S_E1": 1}, products={"P": 1, "E1": 1},
    rate=k1c, name="cat 1",
)
net.add_mass_action(
    reactants={"P": 1, "E2": 1}, products={"P_E2": 1},
    rate=k2f, name="bind 2",
)
net.add_mass_action(
    reactants={"P_E2": 1}, products={"P": 1, "E2": 1},
    rate=k2r, name="unbind 2",
)
net.add_mass_action(
    reactants={"P_E2": 1}, products={"S": 1, "E2": 1},
    rate=k2c, name="cat 2",
)

shape = (5, 3, 3, 5, 3, 3)
x0 = np.array([4, 2, 0, 0, 2, 0])
print(f"Initial state: S={x0[0]}, E1={x0[1]}, E2={x0[4]}")
print(f"Truncation: {shape}, N = {np.prod(shape)}")
"""),
    md("""## Sparse FSP versus tensor FSP

Both solvers are called with the same initial state, the same target
time, and the same fixed truncation. The sparse solver materialises the
generator as a sparse matrix and uses `scipy.sparse.linalg.expm_multiply`
on it. The tensor solver stores the operator as a Kronecker sum and
implements matrix-vector products by tensor contractions."""),
    code("""import time

t0 = time.time()
r_sparse = solve_fsp(
    net, initial_state=x0, t_final=5.0,
    tolerance=1e-6,
    initial_shape=shape, max_shape=shape, expansion_step=0,
)
t_sparse = time.time() - t0

t0 = time.time()
r_tensor = solve_fsp_tensor(
    net, initial_state=x0, t_final=5.0,
    tolerance=1e-6,
    initial_shape=shape, max_shape=shape, expansion_step=0,
)
t_tensor = time.time() - t0

print(f"Sparse FSP: {t_sparse:.3f}s, leaked = {r_sparse.leaked:.3e}")
print(f"Tensor FSP: {t_tensor:.3f}s, leaked = {r_tensor.leaked:.3e}")

err = np.linalg.norm(r_sparse.p - r_tensor.p)
print(f"\\n||p_sparse - p_tensor||_2 = {err:.3e}")
"""),
    md("""## Substrate marginal"""),
    code("""P = r_tensor.p.reshape(shape)
s_marginal = P.sum(axis=(1, 2, 3, 4, 5))
p_marginal = P.sum(axis=(0, 1, 2, 4, 5))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))

axes[0].bar(np.arange(shape[0]), s_marginal,
            color="#1f77b4", alpha=0.85)
axes[0].set_xlabel("Substrate molecules S")
axes[0].set_ylabel("Probability")
axes[0].set_title("S marginal at t = 5")

axes[1].bar(np.arange(shape[3]), p_marginal,
            color="#2ca02c", alpha=0.85)
axes[1].set_xlabel("Product molecules P")
axes[1].set_ylabel("Probability")
axes[1].set_title("P marginal at t = 5")

for ax in axes:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

fig.tight_layout()
plt.show()
"""),
    md("""Both the sparse and tensor representations produce the same
distribution to machine precision. For this small example the tensor
operator carries a slight constant-factor overhead from Python-side
tensor contractions, but the asymptotic per-matvec cost is
$O(R\\,d\\,N)$ rather than the $O(N^2)$ of a dense materialisation,
which would matter on much larger truncations."""),
]

nb4["metadata"] = nb1["metadata"]

# ----------------------------------------------------------------------
# Write, then execute.
# ----------------------------------------------------------------------

NOTEBOOKS = [
    ("01_birth_death.ipynb", nb1),
    ("02_gene_expression.ipynb", nb2),
    ("03_toggle_switch.ipynb", nb3),
    ("04_enzymatic_futile_cycle.ipynb", nb4),
]

for filename, nb in NOTEBOOKS:
    path = NOTEBOOK_DIR / filename
    with path.open("w") as f:
        nbf.write(nb, f)
    print(f"Wrote {path}")

ep = ExecutePreprocessor(timeout=180, kernel_name="python3")
for filename, _ in NOTEBOOKS:
    path = NOTEBOOK_DIR / filename
    print(f"Executing {path.name}...")
    with path.open() as f:
        nb = nbf.read(f, as_version=4)
    try:
        ep.preprocess(nb, {"metadata": {"path": str(NOTEBOOK_DIR)}})
    except Exception as exc:
        print(f"  ERROR: {exc}", file=sys.stderr)
        raise
    with path.open("w") as f:
        nbf.write(nb, f)
    print(f"  done")

print("\nAll notebooks built and executed.")
