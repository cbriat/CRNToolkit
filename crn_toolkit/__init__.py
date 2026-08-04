"""
crn_toolkit
===========

A Python toolkit for the analysis and simulation of (bio)chemical reaction
networks across complementary regimes: stochastic analysis of the Chemical
Master Equation (CME) via finite state projection and a tensor-structured
operator, the Gillespie family of stochastic simulation algorithms, moment
closure and phase-type delays, deterministic reaction-rate-equation analysis
(independent of the CME), structural reaction-network theory (deficiency,
balance, ACR/RPA, buffering), and stability and ergodicity certificates.

Submodules
----------
network      Reaction networks, including time-varying and delayed
             reactions.
statespace   Rectangular and trapezoidal truncations.
operator     Sparse construction of the truncated generator.
fsp          Transient FSP solver (Munsky and Khammash 2006).
sfsp         Stationary FSP solver (Gupta, Mikelson and Khammash 2017).
tensor       Tensor-structured (Kronecker-sum) operator
             (Kazeev, Khammash, Nip and Schwab 2014).
ssa          Stochastic simulation algorithms (direct, first-reaction,
             next-reaction, modified NRM for time-varying propensities,
             tau-leaping, delay SSA).
moments      Moment-closure solvers (mean-field, normal, lognormal,
             Poisson, derivative-matching).
phasetype    Phase-type distributions and the Briat-Khammash (2018)
             reaction-network construction for PH-distributed delays.
irreducibility
             Irreducible state-space analysis (Gupta and Khammash 2018).
foster_lyapunov
             Stochastic ergodicity via linear Foster-Lyapunov functions
             (Gupta, Briat and Khammash 2014) with interval / robust /
             sign / structural variants (Briat and Khammash 2021).
deterministic
             Deterministic reaction-rate-equation simulation, steady
             states, and Jacobian / Lyapunov stability.
rlf          Robust Lyapunov Functions and structural attractivity
             (Al-Radhawi, Angeli and Sontag 2020).
visualization
             Reusable plot helpers: 3D waterfall for distributions over
             time, 2D heatmap of a joint with marginals on the sides.
sbml         SBML Level 3 import and export (requires the optional
             libsbml dependency).
crn_structure
             CRN structural analysis: complexes, linkage classes,
             deficiency, Deficiency Zero / One Theorem verdicts
             (Feinberg).
crn_properties
             Structural predicates: weak reversibility, reversibility,
             consistency, complex balance (Horn-Jackson + algebraic),
             detailed balance (Wegscheider), endotactic / strongly
             endotactic (Gopalkrishnan-Miller-Shiu), the
             deficiency_report audit, and reaction-graph plot.
acr          Absolute Concentration Robustness: Shinar-Feinberg test,
             Karp-Millan-Salaria-Shiu structural extension, and the
             Cappelletti-Gupta-Khammash linear integrator construction.
rpa          Robust Perfect Adaptation: Gupta-Khammash maxRPA test
             (deterministic and stochastic) and integrator extraction.
adaptation   Unified analyze_adaptation cascade.
araujo_liotta
             Araujo-Liotta (Nat. Commun. 2023) Grobner-basis
             elimination for RPA polynomial extraction; detects
             adaptation in networks of arbitrary deficiency where
             Shinar-Feinberg and Gupta-Khammash do not apply.
exceptions   Catchable error hierarchy rooted at CRNToolkitError.

Quick start
-----------
>>> from crn_toolkit import ReactionNetwork, solve_fsp
>>> net = ReactionNetwork(species=['M', 'P'])
>>> net.add_mass_action(products={'M': 1}, rate=50.0)
>>> net.add_mass_action(reactants={'M': 1}, rate=0.5)
>>> result = solve_fsp(net, initial_state=[0, 0], t_final=10.0,
...                    tolerance=1e-6, initial_shape=(40, 10))

Lazy imports
------------
``import crn_toolkit`` is cheap: only the lightweight exception hierarchy
is imported eagerly. Every other name is loaded on first access (PEP 562),
so the heavy optional dependencies (``sympy``, ``cvxpy``, ``libsbml``) are
pulled in only when a tool that needs them is actually used.
"""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

# The exception hierarchy has no third-party dependencies and must always
# be catchable without triggering a heavy submodule import, so it is the
# one thing imported eagerly.
from .exceptions import (
    CRNToolkitError,
    ConvergenceError,
    DependencyError,
    NetworkError,
    StateSpaceError,
    TruncationError,
)

__version__ = "0.10.0"

# Public name -> submodule, used for lazy (PEP 562) attribute loading.
# Grouped by submodule to mirror the package layout.
_EXPORTS: dict[str, list[str]] = {
    "network": ["Reaction", "ReactionNetwork"],
    "statespace": [
        "RectangularStateSpace",
        "StateSpace",
        "TrapezoidalStateSpace",
    ],
    "operator": ["Boundary", "build_generator", "outflow_rate"],
    "fsp": [
        "FSPResult",
        "FSPTimeseriesResult",
        "expected_value",
        "marginals",
        "solve_fsp",
        "solve_fsp_timeseries",
    ],
    "sfsp": ["SFSPResult", "solve_sfsp", "stationary_distribution"],
    "tensor": ["TensorOperator", "solve_fsp_tensor"],
    "ssa": [
        "Trajectory",
        "TrajectoryEnsemble",
        "delay_ssa",
        "direct_method",
        "first_reaction_method",
        "modified_next_reaction",
        "next_reaction_method",
        "tau_leap",
    ],
    "moments": ["MomentResult", "MomentSystem", "solve_moments"],
    "phasetype": ["PhaseType", "augment_with_phase_delays"],
    "irreducibility": [
        "AbsorbingStates",
        "ConservationAnalysis",
        "IrreducibilityResult",
        "analyze_irreducibility",
        "bounded_species",
        "conservation_laws",
        "find_absorbing_states",
        "is_birth_exhaustive",
        "is_death_exhaustive",
    ],
    "foster_lyapunov": [
        "CharacteristicData",
        "ErgodicityResult",
        "characteristic_matrix",
        "check_ergodicity",
        "check_interval_ergodicity",
        "check_robust_ergodicity",
        "check_sign_ergodicity",
        "check_structural_ergodicity",
        "sign_pattern_matrix",
        # Deprecated test_* aliases (renamed to check_*).
        "test_ergodicity",
        "test_interval_ergodicity",
        "test_robust_ergodicity",
        "test_sign_ergodicity",
        "test_structural_ergodicity",
    ],
    "deterministic": [
        "DeterministicTrajectory",
        "SteadyState",
        "StabilityResult",
        "jacobian",
        "local_stability",
        "lyapunov_stability",
        "rre_rates",
        "rre_rhs",
        "simulate_deterministic",
        "steady_states",
    ],
    "rlf": [
        "Extremals",
        "MNetworkResult",
        "RLFAnalysis",
        "RLFResult",
        "analyze_rlf",
        "construct_pwl_rlf_iterative",
        "construct_pwl_rlf_lp",
        "is_M_network",
        "maxmin_rlf",
        "p_matrix_necessary_condition",
        "rank_one_extremals",
        "verify_rlf",
        "verify_rlf_structural",
    ],
    "bdc": [
        "BDCDecomposition",
        "DualNetwork",
        "StructuralNonSingularity",
        "StructuralStabilityResult",
        "bdc_decomposition",
        "dual_is_structurally_stable",
        "dual_network",
        "is_structurally_stable_bdc",
        "structural_non_singularity",
    ],
    "visualization": ["plot_distribution_waterfall", "plot_joint_heatmap"],
    "sbml": [
        "SBMLNotInstalled",
        "from_sbml_string",
        "read_sbml",
        "to_sbml_string",
        "write_sbml",
    ],
    "crn_structure": ["CRNStructure", "crn_structure"],
    "crn_properties": [
        "DeficiencyReport",
        "complex_balance_certificate",
        "deficiency_report",
        "is_complex_balanced",
        "is_consistent",
        "is_detailed_balanced",
        "is_endotactic",
        "is_reversible",
        "is_strongly_endotactic",
        "is_weakly_reversible",
        "linkage_class_deficiencies",
        "plot_reaction_graph",
    ],
    "acr": [
        "ACRIntegrator",
        "ACRResult",
        "check_acr",
        "check_kms_structural_acr",
        "check_shinar_feinberg_acr",
        "construct_acr_integrator",
        # Deprecated test_* aliases (renamed to check_*).
        "test_acr",
        "test_kms_structural_acr",
        "test_shinar_feinberg_acr",
    ],
    "rpa": [
        "RPAIntegrator",
        "RPAResult",
        "check_rpa",
        "construct_rpa_integrator",
        # Deprecated test_* alias (renamed to check_rpa).
        "test_rpa",
    ],
    "adaptation": ["AdaptationAnalysis", "analyze_adaptation"],
    "araujo_liotta": [
        "RPAPolynomialResult",
        "compute_rpa_polynomial",
        "extract_setpoint",
        "rre_symbolic",
        "scan_rpa_species",
    ],
    "buffering": [
        "BufferingStructure",
        "compute_influence_index",
        "compute_flux_influence_index",
        "is_output_complete",
        "is_buffering_structure",
        "is_strong_buffering_structure",
        "find_buffering_structure_for_reaction",
        "enumerate_buffering_structures",
        "enumerate_strong_buffering_structures",
        "minimal_form",
        "reconstruct_fluxes",
    ],
    # Backend-availability error lives in the private convex module; surface
    # it lazily so accessing it does not eagerly import cvxpy.
    "_convex": ["BackendUnavailable"],
}

# Flat name -> submodule map consumed by __getattr__.
_LAZY: dict[str, str] = {
    name: module for module, names in _EXPORTS.items() for name in names
}

# Eagerly imported exceptions (already real module attributes).
_EAGER = [
    "CRNToolkitError",
    "NetworkError",
    "StateSpaceError",
    "TruncationError",
    "ConvergenceError",
    "DependencyError",
]

__all__ = _EAGER + sorted(_LAZY)


def __getattr__(name: str):
    """Lazily import a public name from its submodule on first access (PEP 562)."""
    module_name = _LAZY.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = importlib.import_module(f".{module_name}", __name__)
    value = getattr(module, name)
    globals()[name] = value  # cache so __getattr__ is not called again
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


if TYPE_CHECKING:
    # Eager imports for static type checkers and IDE autocompletion only;
    # never executed at runtime, so they cost nothing at import time.
    from .acr import (
        ACRIntegrator,
        ACRResult,
        check_acr,
        check_kms_structural_acr,
        check_shinar_feinberg_acr,
        construct_acr_integrator,
        test_acr,
        test_kms_structural_acr,
        test_shinar_feinberg_acr,
    )
    from .adaptation import AdaptationAnalysis, analyze_adaptation
    from .araujo_liotta import (
        RPAPolynomialResult,
        compute_rpa_polynomial,
        extract_setpoint,
        rre_symbolic,
        scan_rpa_species,
    )
    from .bdc import (
        BDCDecomposition,
        DualNetwork,
        StructuralNonSingularity,
        StructuralStabilityResult,
        bdc_decomposition,
        dual_is_structurally_stable,
        dual_network,
        is_structurally_stable_bdc,
        structural_non_singularity,
    )
    from .buffering import (
        BufferingStructure,
        compute_flux_influence_index,
        compute_influence_index,
        enumerate_buffering_structures,
        enumerate_strong_buffering_structures,
        find_buffering_structure_for_reaction,
        is_buffering_structure,
        is_output_complete,
        is_strong_buffering_structure,
        minimal_form,
        reconstruct_fluxes,
    )
    from ._convex import BackendUnavailable
    from .crn_properties import (
        DeficiencyReport,
        complex_balance_certificate,
        deficiency_report,
        is_complex_balanced,
        is_consistent,
        is_detailed_balanced,
        is_endotactic,
        is_reversible,
        is_strongly_endotactic,
        is_weakly_reversible,
        linkage_class_deficiencies,
        plot_reaction_graph,
    )
    from .crn_structure import CRNStructure, crn_structure
    from .deterministic import (
        DeterministicTrajectory,
        StabilityResult,
        SteadyState,
        jacobian,
        local_stability,
        lyapunov_stability,
        rre_rates,
        rre_rhs,
        simulate_deterministic,
        steady_states,
    )
    from .foster_lyapunov import (
        CharacteristicData,
        ErgodicityResult,
        characteristic_matrix,
        check_ergodicity,
        check_interval_ergodicity,
        check_robust_ergodicity,
        check_sign_ergodicity,
        check_structural_ergodicity,
        sign_pattern_matrix,
        test_ergodicity,
        test_interval_ergodicity,
        test_robust_ergodicity,
        test_sign_ergodicity,
        test_structural_ergodicity,
    )
    from .fsp import (
        FSPResult,
        FSPTimeseriesResult,
        expected_value,
        marginals,
        solve_fsp,
        solve_fsp_timeseries,
    )
    from .irreducibility import (
        AbsorbingStates,
        ConservationAnalysis,
        IrreducibilityResult,
        analyze_irreducibility,
        bounded_species,
        conservation_laws,
        find_absorbing_states,
        is_birth_exhaustive,
        is_death_exhaustive,
    )
    from .moments import MomentResult, MomentSystem, solve_moments
    from .network import Reaction, ReactionNetwork
    from .operator import Boundary, build_generator, outflow_rate
    from .phasetype import PhaseType, augment_with_phase_delays
    from .rlf import (
        Extremals,
        MNetworkResult,
        RLFAnalysis,
        RLFResult,
        analyze_rlf,
        construct_pwl_rlf_iterative,
        construct_pwl_rlf_lp,
        is_M_network,
        maxmin_rlf,
        p_matrix_necessary_condition,
        rank_one_extremals,
        verify_rlf,
        verify_rlf_structural,
    )
    from .rpa import (
        RPAIntegrator,
        RPAResult,
        check_rpa,
        construct_rpa_integrator,
        test_rpa,
    )
    from .sbml import (
        SBMLNotInstalled,
        from_sbml_string,
        read_sbml,
        to_sbml_string,
        write_sbml,
    )
    from .sfsp import SFSPResult, solve_sfsp, stationary_distribution
    from .ssa import (
        Trajectory,
        TrajectoryEnsemble,
        delay_ssa,
        direct_method,
        first_reaction_method,
        modified_next_reaction,
        next_reaction_method,
        tau_leap,
    )
    from .statespace import (
        RectangularStateSpace,
        StateSpace,
        TrapezoidalStateSpace,
    )
    from .tensor import TensorOperator, solve_fsp_tensor
    from .visualization import (
        plot_distribution_waterfall,
        plot_joint_heatmap,
    )
