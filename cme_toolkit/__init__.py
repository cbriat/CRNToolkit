"""
cme_toolkit
===========

A Python toolkit for the direct numerical solution and stochastic
simulation of the Chemical Master Equation (CME) of a stochastic reaction
network.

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

Quick start
-----------
>>> from cme_toolkit import ReactionNetwork, solve_fsp
>>> net = ReactionNetwork(species=['M', 'P'])
>>> net.add_mass_action(products={'M': 1}, rate=50.0)
>>> net.add_mass_action(reactants={'M': 1}, rate=0.5)
>>> result = solve_fsp(net, initial_state=[0, 0], t_final=10.0,
...                    tolerance=1e-6, initial_shape=(40, 10))
"""

from .network import Reaction, ReactionNetwork
from .statespace import (
    RectangularStateSpace,
    StateSpace,
    TrapezoidalStateSpace,
)
from .operator import Boundary, build_generator, outflow_rate
from .fsp import (
    FSPResult,
    FSPTimeseriesResult,
    expected_value,
    marginals,
    solve_fsp,
    solve_fsp_timeseries,
)
from .sfsp import SFSPResult, solve_sfsp, stationary_distribution
from .tensor import TensorOperator, solve_fsp_tensor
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
from .moments import (
    MomentResult,
    MomentSystem,
    solve_moments,
)
from .phasetype import (
    PhaseType,
    augment_with_phase_delays,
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
    # Deprecated test_* aliases (renamed to check_*; kept for back-compat).
    test_ergodicity,
    test_interval_ergodicity,
    test_robust_ergodicity,
    test_sign_ergodicity,
    test_structural_ergodicity,
)
from .deterministic import (
    DeterministicTrajectory,
    SteadyState,
    StabilityResult,
    jacobian,
    local_stability,
    lyapunov_stability,
    rre_rates,
    rre_rhs,
    simulate_deterministic,
    steady_states,
)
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
from .visualization import (
    plot_distribution_waterfall,
    plot_joint_heatmap,
)
from .sbml import (
    SBMLNotInstalled,
    from_sbml_string,
    read_sbml,
    to_sbml_string,
    write_sbml,
)
from .crn_structure import (
    CRNStructure,
    crn_structure,
)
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
from .acr import (
    ACRIntegrator,
    ACRResult,
    check_acr,
    check_kms_structural_acr,
    check_shinar_feinberg_acr,
    construct_acr_integrator,
    # Deprecated test_* aliases (renamed to check_*; kept for back-compat).
    test_acr,
    test_kms_structural_acr,
    test_shinar_feinberg_acr,
)
from .rpa import (
    RPAIntegrator,
    RPAResult,
    check_rpa,
    construct_rpa_integrator,
    # Deprecated test_* alias (renamed to check_rpa; kept for back-compat).
    test_rpa,
)
from .adaptation import (
    AdaptationAnalysis,
    analyze_adaptation,
)
from .araujo_liotta import (
    RPAPolynomialResult,
    compute_rpa_polynomial,
    extract_setpoint,
    rre_symbolic,
    scan_rpa_species,
)
from .buffering import (
    BufferingStructure,
    compute_influence_index,
    compute_flux_influence_index,
    is_output_complete,
    is_buffering_structure,
    is_strong_buffering_structure,
    find_buffering_structure_for_reaction,
    enumerate_buffering_structures,
    enumerate_strong_buffering_structures,
    minimal_form,
    reconstruct_fluxes,
)

__all__ = [
    # Core
    "Boundary",
    "Reaction",
    "ReactionNetwork",
    "RectangularStateSpace",
    "StateSpace",
    "TrapezoidalStateSpace",
    "build_generator",
    "outflow_rate",
    # FSP
    "FSPResult",
    "FSPTimeseriesResult",
    "expected_value",
    "marginals",
    "solve_fsp",
    "solve_fsp_timeseries",
    # sFSP
    "SFSPResult",
    "solve_sfsp",
    "stationary_distribution",
    # Tensor
    "TensorOperator",
    "solve_fsp_tensor",
    # SSA
    "Trajectory",
    "TrajectoryEnsemble",
    "delay_ssa",
    "direct_method",
    "first_reaction_method",
    "modified_next_reaction",
    "next_reaction_method",
    "tau_leap",
    # Moments
    "MomentResult",
    "MomentSystem",
    "solve_moments",
    # Phase-type
    "PhaseType",
    "augment_with_phase_delays",
    # Irreducibility (Gupta-Khammash 2018)
    "AbsorbingStates",
    "ConservationAnalysis",
    "IrreducibilityResult",
    "analyze_irreducibility",
    "bounded_species",
    "conservation_laws",
    "find_absorbing_states",
    "is_birth_exhaustive",
    "is_death_exhaustive",
    # Foster-Lyapunov ergodicity (Gupta-Briat-Khammash, Briat-Khammash)
    "CharacteristicData",
    "ErgodicityResult",
    "characteristic_matrix",
    "check_ergodicity",
    "check_interval_ergodicity",
    "check_robust_ergodicity",
    "check_sign_ergodicity",
    "check_structural_ergodicity",
    "sign_pattern_matrix",
    # Deprecated ergodicity aliases (renamed check_*; removed in a future release)
    "test_ergodicity",
    "test_interval_ergodicity",
    "test_robust_ergodicity",
    "test_sign_ergodicity",
    "test_structural_ergodicity",
    # Deterministic analysis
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
    # Robust Lyapunov Functions (Al-Radhawi-Angeli-Sontag 2020)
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
    # Blanchini BDC decomposition and dual networks
    "BDCDecomposition",
    "DualNetwork",
    "StructuralNonSingularity",
    "StructuralStabilityResult",
    "bdc_decomposition",
    "dual_is_structurally_stable",
    "dual_network",
    "is_structurally_stable_bdc",
    "structural_non_singularity",
    # Visualization
    "plot_distribution_waterfall",
    "plot_joint_heatmap",
    # SBML I/O
    "SBMLNotInstalled",
    "from_sbml_string",
    "read_sbml",
    "to_sbml_string",
    "write_sbml",
    # CRN structure (Feinberg)
    "CRNStructure",
    "crn_structure",
    # CRN properties (predicates and plot)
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
    # ACR (Shinar-Feinberg, Cappelletti-Gupta-Khammash)
    "ACRIntegrator",
    "ACRResult",
    "check_acr",
    "check_kms_structural_acr",
    "check_shinar_feinberg_acr",
    "construct_acr_integrator",
    # Deprecated ACR aliases (renamed check_*; removed in a future release)
    "test_acr",
    "test_kms_structural_acr",
    "test_shinar_feinberg_acr",
    # maxRPA (Gupta-Khammash)
    "RPAIntegrator",
    "RPAResult",
    "check_rpa",
    "construct_rpa_integrator",
    # Deprecated maxRPA alias (renamed check_rpa; removed in a future release)
    "test_rpa",
    # Unified entry point
    "AdaptationAnalysis",
    "analyze_adaptation",
    # Araujo-Liotta Grobner-basis RPA polynomial
    "RPAPolynomialResult",
    "compute_rpa_polynomial",
    "extract_setpoint",
    "rre_symbolic",
    "scan_rpa_species",
    # Hirono buffering structures and Hong-Moon-Hirono-Kim flux RPA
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
]

__version__ = "0.10.0"
