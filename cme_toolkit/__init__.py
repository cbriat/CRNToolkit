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
from .fsp import FSPResult, expected_value, marginals, solve_fsp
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
    "expected_value",
    "marginals",
    "solve_fsp",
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
]

__version__ = "0.2.0"
