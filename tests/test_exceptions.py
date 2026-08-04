"""
Tests for the ``crn_toolkit`` exception hierarchy.

Each concrete exception must be catchable BOTH as
:class:`~crn_toolkit.exceptions.CRNToolkitError` (the new single base) AND
as the stock built-in it replaces, so that existing ``except``/
``pytest.raises`` code keeps working. The triggers below use real networks
and solvers, not hand-raised exceptions.
"""
import numpy as np
import pytest

from crn_toolkit.exceptions import (
    CRNToolkitError,
    ConvergenceError,
    DependencyError,
    NetworkError,
    StateSpaceError,
    TruncationError,
)
from crn_toolkit._convex import BackendUnavailable, solve_sdp_feasibility
from crn_toolkit.fsp import solve_fsp
from crn_toolkit.network import ReactionNetwork
from crn_toolkit.sbml import SBMLNotInstalled
from crn_toolkit.sfsp import solve_sfsp
from crn_toolkit.statespace import RectangularStateSpace


def _birth_death() -> ReactionNetwork:
    """A simple irreducible birth-death network on one species."""
    net = ReactionNetwork(species=["M"])
    net.add_mass_action(reactants={}, products={"M": 1}, rate=1.0)
    net.add_mass_action(reactants={"M": 1}, products={}, rate=1.0)
    return net


# ---------------------------------------------------------------------------
# Static hierarchy checks
# ---------------------------------------------------------------------------


def test_base_classes():
    assert issubclass(NetworkError, (CRNToolkitError, ValueError))
    assert issubclass(StateSpaceError, (CRNToolkitError, ValueError))
    assert issubclass(TruncationError, (CRNToolkitError, RuntimeError))
    assert issubclass(ConvergenceError, (CRNToolkitError, RuntimeError))
    assert issubclass(DependencyError, (CRNToolkitError, ImportError))


def test_rehomed_custom_exceptions():
    # SBMLNotInstalled must stay catchable as ImportError.
    assert issubclass(
        SBMLNotInstalled, (DependencyError, ImportError, CRNToolkitError))
    # BackendUnavailable must stay catchable as BOTH ImportError (new) and
    # RuntimeError (its original base).
    assert issubclass(
        BackendUnavailable,
        (DependencyError, ImportError, RuntimeError, CRNToolkitError))


# ---------------------------------------------------------------------------
# Real triggers: raised, and catchable as base + original builtin
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("catch_as", [NetworkError, ValueError, CRNToolkitError])
def test_network_error_bad_species(catch_as):
    # A duplicate species list is an invalid network specification.
    with pytest.raises(catch_as):
        ReactionNetwork(species=["M", "M"])


@pytest.mark.parametrize("catch_as", [NetworkError, ValueError, CRNToolkitError])
def test_network_error_bad_rate(catch_as):
    net = ReactionNetwork(species=["M"])
    with pytest.raises(catch_as):
        net.add_mass_action(reactants={}, products={"M": 1}, rate=-1.0)


@pytest.mark.parametrize("catch_as",
                         [StateSpaceError, ValueError, CRNToolkitError])
def test_statespace_error_bad_shape(catch_as):
    with pytest.raises(catch_as):
        RectangularStateSpace([0])


@pytest.mark.parametrize("catch_as",
                         [StateSpaceError, ValueError, CRNToolkitError])
def test_statespace_error_bad_index(catch_as):
    space = RectangularStateSpace([4])
    with pytest.raises(catch_as):
        space.index(np.array([1, 2]))  # wrong shape


@pytest.mark.parametrize("catch_as",
                         [TruncationError, RuntimeError, CRNToolkitError])
def test_truncation_error_fsp_exhausted(catch_as):
    net = _birth_death()
    # tolerance=0 can never be met; the capped truncation exhausts.
    with pytest.raises(catch_as):
        solve_fsp(
            net, np.array([0]), t_final=1.0,
            tolerance=0.0, initial_shape=(3,), max_shape=(3,),
            max_iterations=1,
        )


@pytest.mark.parametrize("catch_as",
                         [ConvergenceError, RuntimeError, CRNToolkitError])
def test_convergence_error_sfsp(catch_as):
    net = _birth_death()
    # tolerance=0 is unattainable, so the adaptive loop fails to converge.
    with pytest.raises(catch_as):
        solve_sfsp(
            net, designated_state=np.array([0]),
            tolerance=0.0, initial_shape=(6,), max_shape=(6,),
            max_iterations=1,
        )


@pytest.mark.parametrize(
    "catch_as",
    [BackendUnavailable, DependencyError, ImportError, RuntimeError,
     CRNToolkitError],
)
def test_dependency_error_backend(catch_as):
    # The 'lp' backend cannot handle a semidefinite program.
    with pytest.raises(catch_as):
        solve_sdp_feasibility([np.eye(2)], backend="lp")
