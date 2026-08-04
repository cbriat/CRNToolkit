"""
Robust Perfect Adaptation (RPA) and maximal RPA (maxRPA) characterization
for biomolecular reaction networks.

A network exhibits *robust perfect adaptation* in an output species
``X_1`` if the steady-state expectation of ``X_1`` remains at a fixed
"set point" despite arbitrary perturbations to a designated set of
*susceptible reactions*. The set point depends on a small number of
rate constants; for *maximal* RPA (maxRPA) it depends on the minimum
number, which the Gupta-Khammash (2022) PNAS paper shows is exactly two.

This module implements the characterization of Gupta-Khammash 2022
(Theorems S2.2 and S2.6 of the SI Appendix):

**Deterministic maxRPA** (Theorem S2.2): a network is maxRPA in
species ``X_1`` if and only if

1. Reactions 1 and 2 have unequal reactant counts of ``X_1`` but equal
   reactant counts of every other species:
   ``nu_{1,1} != nu_{1,2}`` but ``nu_{i,1} = nu_{i,2}`` for ``i >= 2``.
2. There exists a column vector ``q in R^N`` and a positive constant
   ``kappa`` satisfying
       ``q^T S = (kappa, -1, 0, ..., 0)``.

**Stochastic maxRPA** (Theorem S2.6): condition (2) is the same;
condition (1) is more restrictive — reactions 1 and 2 have no reactants
other than ``X_1``, and exactly one of them has ``nu_{1,k} = 1``, the
other ``nu_{1,k} = 0``.

When both conditions hold, the *integrator* function (the hidden
internal model) is recovered from ``q``:

    F(x) = (1 / theta_2) * sum_i q_i * integral(1 / m_1(x), dx_i),

reducing in the stochastic case (where ``m_1 = 1``) to the linear form
``F(x) = (1/theta_2) * <q, x>``.

The classification of maxRPA networks into *antithetic* (``q`` has
both positive and negative entries) and *homothetic* (``q`` is
single-signed) follows immediately from the sign pattern of ``q``.

Public API:

* :func:`check_rpa` -- run the maxRPA test in a chosen setting.
* :func:`construct_rpa_integrator` -- return the integrator function /
  formula when maxRPA holds.

References
----------
* Gupta and Khammash (2022), Universal structural requirements for
  maximal robust perfect adaptation in biomolecular networks,
  PNAS 119(43):e2207802119.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .network import ReactionNetwork


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class RPAResult:
    is_rpa: bool | None
    setting: str                 # "deterministic" or "stochastic"
    output_species: str = ""
    q: np.ndarray | None = None
    kappa: float | None = None
    antithetic: bool | None = None
    homothetic: bool | None = None
    positive_charges: list = field(default_factory=list)
    negative_charges: list = field(default_factory=list)
    set_point_formula: str = ""
    sensing_reaction: int = -1
    setpoint_reaction: int = -1
    trivial: bool = False
    detail: str = ""

    def summary(self) -> str:
        lines = ["Robust Perfect Adaptation (maxRPA) analysis",
                 "=" * 44,
                 f"  setting        : {self.setting}",
                 f"  output species : {self.output_species}",
                 f"  maxRPA         : {self.is_rpa}"]
        if self.is_rpa:
            lines.append(f"  q-vector       : {np.round(self.q, 4)}")
            lines.append(f"  kappa          : {self.kappa:.4g}")
            kind = "antithetic" if self.antithetic else "homothetic"
            lines.append(f"  classification : {kind}")
            if self.antithetic:
                lines.append(f"  positive charges (C+): {self.positive_charges}")
                lines.append(f"  negative charges (C-): {self.negative_charges}")
            lines.append(f"  set-point      : {self.set_point_formula}")
            lines.append(f"  set-point reaction : index {self.setpoint_reaction}")
            lines.append(f"  sensing reaction   : index {self.sensing_reaction}")
        if self.detail:
            lines.append(f"  {self.detail}")
        return "\n".join(lines)


@dataclass
class RPAIntegrator:
    species: str
    q: np.ndarray
    formula: str
    setting: str
    detail: str = ""

    def summary(self) -> str:
        return "\n".join([
            "Internal-model integrator (Gupta-Khammash 2022)",
            "=" * 48,
            f"  output species : {self.species}",
            f"  setting        : {self.setting}",
            f"  F(x)           : {self.formula}",
            f"  q-vector       : {np.round(self.q, 4)}",
            f"  {self.detail}",
        ])


# ---------------------------------------------------------------------------
# Core test
# ---------------------------------------------------------------------------


def _check_condition_8(S: np.ndarray, output_index: int = 0):
    """Solve ``q^T S = (kappa, -1, 0, ..., 0)`` with ``kappa > 0``.

    Returns ``(q, kappa)`` if a solution exists, else ``(None, None)``.

    The system is ``S^T q = (kappa, -1, 0, ..., 0)^T``, an
    underdetermined linear system (K equations in N unknowns plus the
    free parameter ``kappa``). We rewrite as

        [S^T | -e_1] [q; kappa] = [0; -1; 0; ...; 0],

    where ``e_1`` is the K-vector with a 1 in the output-reaction
    position. Then solve and check ``kappa > 0`` and the residual is
    zero.

    Note ``output_index`` here is the species axis index (we always
    pin species 0 = output to be the column with ``kappa``).
    """
    N, K = S.shape
    # Build augmented system: M [q; kappa] = b
    # row k of S^T is column k of S, transposed. We want
    #   (S^T q)_1 = kappa,  (S^T q)_2 = -1,  (S^T q)_k = 0 for k>=3.
    # Equivalently:
    #   S^T q - kappa * e_1 = -e_2     (with all in R^K).
    M = np.hstack([S.T, -np.eye(K)[:, [0]]])
    b = np.zeros(K)
    if K >= 2:
        b[1] = -1.0
    sol, res, rank, _ = np.linalg.lstsq(M, b, rcond=None)
    if not np.allclose(M @ sol, b, atol=1e-8):
        return None, None
    q = sol[:N]
    kappa = float(sol[N])
    if kappa <= 1e-9:
        # Try flipping the role of reactions 1 and 2: maybe rate
        # constant for reaction 2 is the kappa, reaction 1 is -1.
        M2 = np.hstack([S.T, -np.eye(K)[:, [1]]])
        b2 = np.zeros(K)
        b2[0] = -1.0
        sol2, _, _, _ = np.linalg.lstsq(M2, b2, rcond=None)
        if np.allclose(M2 @ sol2, b2, atol=1e-8):
            kappa2 = float(sol2[N])
            if kappa2 > 1e-9:
                # In this case roles of reactions 1 and 2 are swapped;
                # caller should be aware. Encode by returning a tuple.
                return sol2[:N], kappa2
        return None, None
    return q, kappa


def _check_condition_7_deterministic(
    nu_in: np.ndarray, output_index: int = 0,
) -> tuple:
    """Check the deterministic condition (7): reactions 1 and 2 differ
    in reactant count of ``X_output`` but agree on every other species.

    Returns ``(ok, sensing_reaction, setpoint_reaction)`` where
    ``sensing`` is the reaction with more output reactants.
    """
    K = nu_in.shape[1]
    if K < 2:
        return False, -1, -1
    diff_output = nu_in[output_index, 0] != nu_in[output_index, 1]
    same_others = True
    for i in range(nu_in.shape[0]):
        if i == output_index:
            continue
        if nu_in[i, 0] != nu_in[i, 1]:
            same_others = False
            break
    if diff_output and same_others:
        sensing = 0 if nu_in[output_index, 0] > nu_in[output_index, 1] else 1
        setpoint = 1 - sensing
        return True, sensing, setpoint
    return False, -1, -1


def _check_condition_12_stochastic(
    nu_in: np.ndarray, output_index: int = 0,
) -> tuple:
    """Check the stochastic condition (12): reactions 1 and 2 only
    involve the output species as reactant, and exactly one is 1 and
    the other is 0.
    """
    K = nu_in.shape[1]
    if K < 2:
        return False, -1, -1
    # No non-output reactants in either reaction.
    for i in range(nu_in.shape[0]):
        if i == output_index:
            continue
        if nu_in[i, 0] != 0 or nu_in[i, 1] != 0:
            return False, -1, -1
    n1 = int(nu_in[output_index, 0])
    n2 = int(nu_in[output_index, 1])
    if {n1, n2} != {0, 1}:
        return False, -1, -1
    sensing = 0 if n1 == 1 else 1
    setpoint = 1 - sensing
    return True, sensing, setpoint


def check_rpa(
    network: ReactionNetwork,
    output_species: str | None = None,
    setting: str = "deterministic",
) -> RPAResult:
    """Test maxRPA per Gupta-Khammash 2022.

    Parameters
    ----------
    network : ReactionNetwork
        The reaction network (mass-action, at least 2 reactions).
    output_species : str, optional
        Name of the output species; defaults to the first species.
    setting : {"deterministic", "stochastic"}
        Which characterization to apply.

    Returns
    -------
    RPAResult
    """
    if setting not in ("deterministic", "stochastic"):
        raise ValueError(
            f"setting must be 'deterministic' or 'stochastic', got "
            f"{setting!r}.")
    if not network.is_mass_action:
        return RPAResult(
            is_rpa=None, setting=setting,
            output_species=output_species or "",
            detail="maxRPA test requires a mass-action network.")
    if network.num_reactions < 2:
        return RPAResult(
            is_rpa=None, setting=setting,
            output_species=output_species or "",
            detail="maxRPA test requires at least 2 reactions.")
    if output_species is None:
        out_idx = 0
        output_species = network.species[0]
    else:
        if output_species not in network.species:
            raise ValueError(
                f"output_species {output_species!r} not in network.species "
                f"({network.species}).")
        out_idx = network.species.index(output_species)
    # The Gupta-Khammash characterization assumes the output species is
    # X_1 and reactions 1 and 2 are the candidate set-point-encoding
    # reactions. We try every ordered pair of reactions as the
    # candidates (1, 2) and accept the first that works.
    K = network.num_reactions
    nu_full = network.reactant_matrix
    S_full = network.stoichiometry_matrix.astype(float)
    # Permute species so the output is row 0.
    perm = [out_idx] + [i for i in range(network.num_species) if i != out_idx]
    inv_perm = np.argsort(perm)
    nu_perm = nu_full[perm]
    S_perm = S_full[perm]
    for r1 in range(K):
        for r2 in range(K):
            if r1 == r2:
                continue
            # Reorder S so columns r1, r2 are first.
            other_cols = [k for k in range(K) if k not in (r1, r2)]
            col_order = [r1, r2] + other_cols
            nu_co = nu_perm[:, col_order]
            S_co = S_perm[:, col_order]
            # Condition 7 or 12.
            if setting == "deterministic":
                ok, sensing, setpoint = _check_condition_7_deterministic(nu_co)
            else:
                ok, sensing, setpoint = _check_condition_12_stochastic(nu_co)
            if not ok:
                continue
            # Condition 8.
            q, kappa = _check_condition_8(S_co)
            if q is None:
                continue
            # We have a candidate. Translate sensing/setpoint reaction
            # indices back to original network indices.
            real_sensing = r1 if sensing == 0 else r2
            real_setpoint = r1 if setpoint == 0 else r2
            # Translate q back to original species order.
            q_full = np.zeros(network.num_species)
            for i, sp in enumerate(perm):
                q_full[sp] = q[i]
            # Classify antithetic vs homothetic.
            pos = [network.species[i] for i in range(network.num_species)
                   if q_full[i] > 1e-9]
            neg = [network.species[i] for i in range(network.num_species)
                   if q_full[i] < -1e-9]
            antithetic = bool(pos and neg)
            homothetic = not antithetic
            # Condition (15) of Gupta-Khammash 2022: the output species
            # must be in the range of the *susceptible* reactions'
            # stoichiometric vectors. If this fails the RPA is trivial
            # (the susceptible reactions cannot affect the output, so
            # the conclusion is vacuous).
            susceptible_S = S_co[:, 2:] if S_co.shape[1] > 2 else \
                np.zeros((S_co.shape[0], 0))
            e_out = np.zeros(S_co.shape[0])
            e_out[0] = 1.0
            trivial = True
            if susceptible_S.size:
                # e_out in column span of susceptible_S?
                qq, _, _, _ = np.linalg.lstsq(susceptible_S, e_out, rcond=None)
                if np.allclose(susceptible_S @ qq, e_out, atol=1e-8):
                    trivial = False
            # Set-point formula.
            nu11 = int(nu_co[0, 0])
            nu12 = int(nu_co[0, 1])
            theta1_name = network.reactions[real_setpoint].name or f"k_{real_setpoint}"
            theta2_name = network.reactions[real_sensing].name or f"k_{real_sensing}"
            if setting == "stochastic":
                if nu_co[0, 1] == 1:
                    sp_formula = f"E[{output_species}] = {kappa:.4g} * {theta1_name} / {theta2_name}"
                else:
                    sp_formula = f"E[{output_species}] = {theta2_name} / ({kappa:.4g} * {theta1_name})"
            else:
                power = nu12 - nu11
                sp_formula = (f"{output_species}* = ({kappa:.4g} * "
                              f"{theta1_name} / {theta2_name})^(1/{power})")
            return RPAResult(
                is_rpa=True, setting=setting,
                output_species=output_species, q=q_full, kappa=kappa,
                antithetic=antithetic, homothetic=homothetic,
                positive_charges=pos, negative_charges=neg,
                set_point_formula=sp_formula,
                sensing_reaction=real_sensing,
                setpoint_reaction=real_setpoint,
                trivial=trivial,
                detail=(("trivially RPA (condition 15 fails: no "
                         "susceptible reaction affects the output). "
                         if trivial else "")
                        + f"reaction {real_setpoint!r} is the set-point "
                        f"encoder, reaction {real_sensing!r} is the "
                        f"sensing reaction; the other {K-2} reactions are "
                        f"susceptible."))
    return RPAResult(
        is_rpa=False, setting=setting, output_species=output_species,
        detail=f"no pair of reactions satisfies the conditions of "
               f"Gupta-Khammash {setting} maxRPA.")


def test_rpa(*args, **kwargs):
    """Deprecated alias for :func:`check_rpa`. Will be removed in a future release."""
    warnings.warn(
        "test_rpa is deprecated and will be removed in a future release; "
        "use check_rpa instead. (It was renamed because the test_ prefix "
        "makes pytest collect it as a test.)",
        DeprecationWarning, stacklevel=2,
    )
    return check_rpa(*args, **kwargs)


# ---------------------------------------------------------------------------
# Integrator construction
# ---------------------------------------------------------------------------


def construct_rpa_integrator(
    network: ReactionNetwork,
    output_species: str | None = None,
    setting: str = "stochastic",
) -> RPAIntegrator | None:
    """Construct the maxRPA integrator function ``F(x)`` if the network
    is maxRPA in ``output_species``.

    For stochastic maxRPA the integrator is exactly linear:
    ``F(x) = (1/theta_2) * <q, x>``, where ``theta_2`` is the rate
    constant of the sensing reaction. For deterministic maxRPA the
    formula involves the mass-action monomial of the set-point reaction.
    """
    res = check_rpa(network, output_species=output_species, setting=setting)
    if not res.is_rpa:
        return None
    theta2_name = network.reactions[res.sensing_reaction].name or \
        f"k_{res.sensing_reaction}"
    parts = []
    for i, val in enumerate(res.q):
        if abs(val) < 1e-9:
            continue
        sp = network.species[i]
        if val == 1.0:
            parts.append(f"{sp}")
        elif val == -1.0:
            parts.append(f"-{sp}")
        else:
            parts.append(f"{val:+.4g}*{sp}")
    qx = " + ".join(parts).replace("+ -", "- ") if parts else "0"
    if setting == "stochastic":
        formula = f"F(x) = (1/{theta2_name}) * ({qx})"
        detail = ("d/dt E[F(X(t))] = E[m_2(X(t))] (sensing rate); at "
                  "steady state E[F] is a constant integral of the "
                  "deviation from the set point.")
    else:
        setpoint_rxn = network.reactions[res.setpoint_reaction]
        # Mass-action monomial m_1(x) for the set-point-encoding reaction.
        m1_parts = []
        for i, n in enumerate(setpoint_rxn.reactants):
            if int(n) == 0:
                continue
            sp = network.species[i]
            if int(n) == 1:
                m1_parts.append(sp)
            else:
                m1_parts.append(f"{sp}^{int(n)}")
        m1 = " * ".join(m1_parts) if m1_parts else "1"
        formula = (f"F(x) = (1/{theta2_name}) * sum_i q_i * integral "
                   f"1/m_1(x) dx_i,  with m_1(x) = {m1}, q = {res.q}")
        detail = ("deterministic integrator: d/dt F(x(t)) = "
                  "(set point) - x_output(t).")
    return RPAIntegrator(
        species=res.output_species, q=res.q.copy(), formula=formula,
        setting=setting, detail=detail)
