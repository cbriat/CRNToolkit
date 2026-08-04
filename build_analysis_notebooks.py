"""Build the four analysis notebooks (irreducibility, ergodicity,
deterministic, RLF). Writes .ipynb files under notebooks/ and executes
them in place so outputs are embedded.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

ROOT = Path(__file__).resolve().parent
NB_DIR = ROOT / "notebooks"
NB_DIR.mkdir(exist_ok=True)


def md(text):
    return nbf.v4.new_markdown_cell(text)


def code(text):
    return nbf.v4.new_code_cell(text)


META = {
    "kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"},
    "language_info": {"name": "python", "version": "3.12",
                      "mimetype": "text/x-python", "file_extension": ".py"},
}


# ----------------------------------------------------------------------
# 09. Irreducibility
# ----------------------------------------------------------------------
nb9 = nbf.v4.new_notebook()
nb9.cells = [
    md(r"""# 9. Irreducibility analysis

The Gupta-Khammash (2015) framework determines whether the non-negative
orthant $\mathbb{N}_0^d$ is the unique irreducible state-space of a
network, using absorbing-state detection, birth/death cascades, the
Hermite-normal-form lattice condition (Theorem 4.6), and a
conservation-law analysis."""),
    code("""from cme_toolkit import ReactionNetwork
from cme_toolkit.irreducibility import analyze_irreducibility

bd = ReactionNetwork(species=["X"])
bd.add_mass_action(products={"X": 1}, rate=8.0)
bd.add_mass_action(reactants={"X": 1}, rate=1.0)
print(analyze_irreducibility(bd).summary())"""),
    md(r"""A network with a conservation law cannot be irreducible on the
whole orthant; the irreducible state-spaces are the conservation
classes."""),
    code("""ge = ReactionNetwork(species=["Goff", "Gon", "M", "P"])
ge.add_mass_action(reactants={"Goff": 1}, products={"Gon": 1}, rate=0.5)
ge.add_mass_action(reactants={"Gon": 1}, products={"Goff": 1}, rate=0.3)
ge.add_mass_action(reactants={"Gon": 1}, products={"Gon": 1, "M": 1}, rate=5.0)
ge.add_mass_action(reactants={"M": 1}, rate=1.0)
ge.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=2.0)
ge.add_mass_action(reactants={"P": 1}, rate=0.5)
print(analyze_irreducibility(ge).summary())"""),
]
nb9.metadata = META


# ----------------------------------------------------------------------
# 10. Ergodicity
# ----------------------------------------------------------------------
nb10 = nbf.v4.new_notebook()
nb10.cells = [
    md(r"""# 10. Foster-Lyapunov ergodicity

For a unimolecular network the generator acts on the linear Lyapunov
function $V(x)=\langle v,x\rangle$ as
$\mathcal{A}V(x)=x^\top A v + b^\top v$, and the chain is exponentially
ergodic iff $A$ is Hurwitz, i.e. iff there is $v>0$ with $Av<0$
(Gupta-Briat-Khammash 2014)."""),
    code("""import numpy as np
from cme_toolkit import ReactionNetwork
from cme_toolkit.foster_lyapunov import characteristic_matrix, check_ergodicity

ge = ReactionNetwork(species=["M", "P"])
ge.add_mass_action(products={"M": 1}, rate=50.0)
ge.add_mass_action(reactants={"M": 1}, rate=0.5)
ge.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
ge.add_mass_action(reactants={"P": 1}, rate=0.2)

data = characteristic_matrix(ge)
print("A =\\n", data.A, "\\nb =", data.b)
print()
print(check_ergodicity(ge).summary())"""),
    md(r"""The Briat-Khammash (2021) variants handle uncertain rates:
sign, structural, interval, and robust ergodicity."""),
    code("""from cme_toolkit.foster_lyapunov import (
    check_sign_ergodicity, check_structural_ergodicity, check_robust_ergodicity)

print(check_sign_ergodicity(ge).summary()); print()
print(check_structural_ergodicity(ge).summary()); print()

def factory(p):
    n = ReactionNetwork(species=["M", "P"])
    n.add_mass_action(products={"M": 1}, rate=p["km"])
    n.add_mass_action(reactants={"M": 1}, rate=p["gm"])
    n.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
    n.add_mass_action(reactants={"P": 1}, rate=p["gp"])
    return n

print(check_robust_ergodicity(
    factory, {"km": (40, 60), "gm": (0.3, 0.7), "gp": (0.1, 0.3)}).summary())"""),
]
nb10.metadata = META


# ----------------------------------------------------------------------
# 11. Deterministic stability
# ----------------------------------------------------------------------
nb11 = nbf.v4.new_notebook()
nb11.cells = [
    md(r"""# 11. Deterministic analysis

The deterministic reaction-rate equation
$\dot x = S\,r(x)$ (continuous mass action) is integrated, its steady
states located, and their stability certified by the Jacobian spectrum
and a quadratic Lyapunov function. The Schlogl model is bistable."""),
    code("""import numpy as np
import matplotlib.pyplot as plt
from cme_toolkit import ReactionNetwork
from cme_toolkit.deterministic import (
    simulate_deterministic, steady_states, lyapunov_stability, rre_rhs)

ge = ReactionNetwork(species=["M", "P"])
ge.add_mass_action(products={"M": 1}, rate=50.0)
ge.add_mass_action(reactants={"M": 1}, rate=0.5)
ge.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1}, rate=4.0)
ge.add_mass_action(reactants={"P": 1}, rate=0.2)
traj = simulate_deterministic(ge, [0, 0], 120.0)
print("final:", np.round(traj.final(), 2))
print(lyapunov_stability(ge, [100, 2000]).summary())"""),
    code("""sch = ReactionNetwork(species=["X"])
sch.add_mass_action(reactants={"X": 2}, products={"X": 3}, rate=0.18)
sch.add_mass_action(reactants={"X": 3}, products={"X": 2}, rate=2.5e-4)
sch.add_mass_action(products={"X": 1}, rate=2200.0)
sch.add_mass_action(reactants={"X": 1}, rate=37.5)
states = sorted(steady_states(sch, n_random=60, scale=600, seed=1),
                key=lambda r: r.x[0])
xs = np.linspace(0, 600, 800)
fx = [rre_rhs(sch, [x])[0] for x in xs]
plt.figure(figsize=(7, 4))
plt.axhline(0, color="0.6", lw=0.8)
plt.plot(xs, fx, color="#2b6cb0")
for s in states:
    plt.plot(float(s.x[0]), 0, "o", ms=9,
             color="#2f855a" if s.stable else "#c53030")
    print(f"X* = {float(s.x[0]):7.2f}  stable={s.stable}")
plt.xlabel("X"); plt.ylabel("dX/dt"); plt.title("Schlogl phase line")
plt.tight_layout(); plt.show()"""),
]
nb11.metadata = META


# ----------------------------------------------------------------------
# 12. Robust Lyapunov Functions
# ----------------------------------------------------------------------
nb12 = nbf.v4.new_notebook()
nb12.cells = [
    md(r"""# 12. Robust Lyapunov Functions

The Al-Radhawi-Angeli-Sontag (2020) framework certifies that a network
is *structurally attractive* (no multistability, oscillation, or chaos
for any monotone kinetics) by constructing a common Lyapunov function
for the rank-one extremals $Q_\ell = e_{j}\gamma_{i}^\top$."""),
    code("""from cme_toolkit import ReactionNetwork
from cme_toolkit.rlf import (
    rank_one_extremals, construct_pwl_rlf_iterative, verify_rlf, analyze_rlf)

net = ReactionNetwork(species=["A", "B"])
net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)
extr = rank_one_extremals(net)
print("extremals:", len(extr), "pairs:", extr.pairs)
res = construct_pwl_rlf_iterative(net)
print(res.summary())
print("verified:", verify_rlf(net, res.C))"""),
    md(r"""A post-translational modification cycle is also structurally
attractive."""),
    code("""ptm = ReactionNetwork(species=["S", "E", "ES", "P", "F", "FP"])
ptm.add_mass_action(reactants={"S": 1, "E": 1}, products={"ES": 1}, rate=1.0)
ptm.add_mass_action(reactants={"ES": 1}, products={"S": 1, "E": 1}, rate=1.0)
ptm.add_mass_action(reactants={"ES": 1}, products={"E": 1, "P": 1}, rate=1.0)
ptm.add_mass_action(reactants={"P": 1, "F": 1}, products={"FP": 1}, rate=1.0)
ptm.add_mass_action(reactants={"FP": 1}, products={"P": 1, "F": 1}, rate=1.0)
ptm.add_mass_action(reactants={"FP": 1}, products={"F": 1, "S": 1}, rate=1.0)
print(analyze_rlf(ptm, max_iter=300).summary())"""),
]
nb12.metadata = META


def main():
    targets = [
        ("09_irreducibility.ipynb", nb9),
        ("10_ergodicity.ipynb", nb10),
        ("11_deterministic.ipynb", nb11),
        ("12_robust_lyapunov.ipynb", nb12),
    ]
    ep = ExecutePreprocessor(timeout=300, kernel_name="python3")
    for fname, nb in targets:
        print(f"executing {fname} ...")
        ep.preprocess(nb, {"metadata": {"path": str(ROOT)}})
        with open(NB_DIR / fname, "w") as f:
            nbf.write(nb, f)
        print(f"  wrote {fname}")


if __name__ == "__main__":
    main()
