"""
Unified adaptation analysis: runs deficiency, ACR, and RPA checks in
order of decreasing strength, returning the strongest property
established together with the appropriate integrator.

The cascade is:

1. **CRN structure**: complexes, linkage classes, strong-linkage
   classes, deficiency, weakly-reversibility, and the
   Deficiency Zero / One Theorem verdicts (Feinberg).

2. **ACR test**: Shinar-Feinberg deficiency-1 theorem first, then the
   Karp-Millan-Salaria-Shiu structural test. If ACR is certified, the
   Cappelletti-Gupta-Khammash linear constrained integrator is
   constructed.

3. **maxRPA test**: Gupta-Khammash (2022) deterministic and stochastic
   characterizations. If maxRPA holds, the explicit integrator
   ``F(x) = (1/theta_2) sum_i q_i x_i`` (stochastic case) or its
   monomial-weighted generalization (deterministic case) is returned.

The user-facing function :func:`analyze_adaptation` runs all three and
returns an :class:`AdaptationAnalysis` with the verdicts and any
integrators that could be constructed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .network import ReactionNetwork
from .crn_structure import CRNStructure, crn_structure
from .acr import (
    ACRResult, ACRIntegrator, construct_acr_integrator, check_acr,
)
from .rpa import (
    RPAResult, RPAIntegrator, construct_rpa_integrator, check_rpa,
)


@dataclass
class AdaptationAnalysis:
    """Result of :func:`analyze_adaptation`.

    Contains the CRN structure, the ACR verdict and integrator, and
    the deterministic/stochastic maxRPA verdicts and integrators.
    """
    structure: CRNStructure
    acr: ACRResult | None
    acr_integrator: ACRIntegrator | None
    rpa_deterministic: RPAResult | None
    rpa_stochastic: RPAResult | None
    rpa_integrator_deterministic: RPAIntegrator | None
    rpa_integrator_stochastic: RPAIntegrator | None
    strongest_property: str = ""

    def summary(self) -> str:
        lines = ["Adaptation analysis",
                 "=" * 20,
                 self.structure.summary(),
                 ""]
        if self.acr is not None:
            lines.append(self.acr.summary())
            lines.append("")
        if self.acr_integrator is not None:
            lines.append(self.acr_integrator.summary())
            lines.append("")
        if self.rpa_deterministic is not None:
            lines.append(self.rpa_deterministic.summary())
            lines.append("")
        if self.rpa_integrator_deterministic is not None:
            lines.append(self.rpa_integrator_deterministic.summary())
            lines.append("")
        if self.rpa_stochastic is not None:
            lines.append(self.rpa_stochastic.summary())
            lines.append("")
        if self.rpa_integrator_stochastic is not None:
            lines.append(self.rpa_integrator_stochastic.summary())
            lines.append("")
        lines.append(f"strongest established property : "
                     f"{self.strongest_property}")
        return "\n".join(lines)


def analyze_adaptation(
    network: ReactionNetwork,
    output_species: str | None = None,
) -> AdaptationAnalysis:
    """Run the full deficiency -> ACR -> RPA cascade.

    Parameters
    ----------
    network : ReactionNetwork
        Mass-action network.
    output_species : str, optional
        Output species to test for RPA (defaults to the first species).

    Returns
    -------
    AdaptationAnalysis
    """
    struct = crn_structure(network)

    # ACR.
    try:
        acr = check_acr(network)
    except Exception:
        acr = None
    acr_integrator = None
    if acr is not None and acr.is_acr is True:
        try:
            acr_integrator = construct_acr_integrator(network)
        except Exception:
            acr_integrator = None

    # RPA, deterministic and stochastic.
    rpa_det = None
    rpa_sto = None
    rpa_int_det = None
    rpa_int_sto = None
    try:
        rpa_det = check_rpa(network, output_species=output_species,
                           setting="deterministic")
    except Exception:
        pass
    try:
        rpa_sto = check_rpa(network, output_species=output_species,
                           setting="stochastic")
    except Exception:
        pass
    if rpa_det is not None and rpa_det.is_rpa:
        try:
            rpa_int_det = construct_rpa_integrator(
                network, output_species=output_species,
                setting="deterministic")
        except Exception:
            pass
    if rpa_sto is not None and rpa_sto.is_rpa:
        try:
            rpa_int_sto = construct_rpa_integrator(
                network, output_species=output_species,
                setting="stochastic")
        except Exception:
            pass

    # Choose the "strongest" property. Trivial RPA (condition 15 fails)
    # is demoted below ACR because the conclusion is vacuous.
    rpa_sto_nontrivial = (rpa_sto is not None and rpa_sto.is_rpa
                          and not rpa_sto.trivial)
    rpa_det_nontrivial = (rpa_det is not None and rpa_det.is_rpa
                          and not rpa_det.trivial)
    if rpa_sto_nontrivial:
        strongest = "stochastic maxRPA"
    elif rpa_det_nontrivial:
        strongest = "deterministic maxRPA"
    elif acr is not None and acr.is_acr is True:
        strongest = "ACR"
    elif rpa_sto is not None and rpa_sto.is_rpa:
        strongest = "trivial stochastic maxRPA (no susceptible " \
                    "reaction affects the output)"
    elif rpa_det is not None and rpa_det.is_rpa:
        strongest = "trivial deterministic maxRPA"
    elif struct.deficiency == 0 and struct.weakly_reversible:
        strongest = "unique complex-balanced equilibrium (DZT)"
    elif struct.deficiency == 1:
        strongest = "deficiency-1 (no ACR / RPA certified)"
    else:
        strongest = "(no special structural property certified)"

    return AdaptationAnalysis(
        structure=struct, acr=acr, acr_integrator=acr_integrator,
        rpa_deterministic=rpa_det, rpa_stochastic=rpa_sto,
        rpa_integrator_deterministic=rpa_int_det,
        rpa_integrator_stochastic=rpa_int_sto,
        strongest_property=strongest,
    )
