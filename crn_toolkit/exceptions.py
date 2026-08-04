"""
Exception hierarchy for ``crn_toolkit``.

Every error raised by the package derives from :class:`CRNToolkitError`, so
user code can catch *all* package errors with a single ``except
CRNToolkitError``. Each concrete subclass *also* inherits the stock built-in
exception it replaces (``ValueError``, ``RuntimeError`` or ``ImportError``),
so existing ``except ValueError`` / ``except RuntimeError`` /
``except ImportError`` handlers -- and ``pytest.raises(...)`` on those
built-ins -- keep working unchanged via the method-resolution order.

The mapping is:

======================  ==================  =============================
Class                   Also a subclass of  Use for
======================  ==================  =============================
:class:`NetworkError`   ``ValueError``      bad network/reaction/rate spec
:class:`StateSpaceError`  ``ValueError``    bad truncation / state index
:class:`TruncationError`  ``RuntimeError``  FSP/sFSP truncation exhausted
:class:`ConvergenceError` ``RuntimeError``  iterative solver diverged
:class:`DependencyError`  ``ImportError``   missing optional dependency
======================  ==================  =============================
"""
from __future__ import annotations


class CRNToolkitError(Exception):
    """Base class for all errors raised by crn_toolkit.

    Catch this to handle any error originating from the package. It is a
    plain :class:`Exception`; the concrete subclasses additionally inherit
    the stock built-in they replace.
    """


class NetworkError(CRNToolkitError, ValueError):
    """Invalid reaction-network, reaction, species, or rate specification.

    Raised for malformed inputs describing the *network object* itself:
    duplicate or empty species lists, negative or non-integer stoichiometric
    coefficients, non-finite or negative rate constants, ill-formed delay or
    phase-type specifications, and networks incompatible with a requested
    solver (e.g. time-varying or delayed reactions passed to a generator
    builder). Also a :class:`ValueError`.
    """


class StateSpaceError(CRNToolkitError, ValueError):
    """Invalid state-space truncation or state indexing.

    Raised for bad truncation shapes or bounds, state vectors of the wrong
    shape or with negative entries, and designated/initial states that fall
    outside the current truncation. Also a :class:`ValueError`.
    """


class TruncationError(CRNToolkitError, RuntimeError):
    """An FSP/sFSP truncation was exhausted or failed to meet its tolerance.

    Raised when a truncation-based solve cannot certify its result on the
    given state space: the FSP tolerance is not met at ``max_shape`` or
    after the iteration cap, or the projected generator is singular / not
    irreducible on the truncation (the direct stationary solve fails).
    Also a :class:`RuntimeError`.
    """


class ConvergenceError(CRNToolkitError, RuntimeError):
    """An iterative solver failed to converge.

    Raised when an iterative or numerical solve does not converge to an
    acceptable answer: the adaptive sFSP loop exhausts its expansions
    without meeting ``tolerance``, an eigen/stationary solve returns a
    degenerate vector or fails its residual check, or an ODE integration
    reports failure. Also a :class:`RuntimeError`.
    """


class DependencyError(CRNToolkitError, ImportError):
    """A required optional dependency is not installed.

    Raised when a feature needs an optional third-party package (e.g.
    ``libsbml`` for SBML I/O, or ``cvxpy`` for semidefinite/copositive
    programs) that is not available. Also an :class:`ImportError`, so
    ``except ImportError`` still catches it.
    """


__all__ = [
    "CRNToolkitError",
    "NetworkError",
    "StateSpaceError",
    "TruncationError",
    "ConvergenceError",
    "DependencyError",
]
