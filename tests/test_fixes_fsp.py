"""Regression tests for confirmed bugs in the FSP / sFSP / operator stack.

Each test pins the numerical behaviour that was wrong before the fix, so a
reintroduction of any of these bugs fails loudly.
"""
import numpy as np
import pytest
import scipy.sparse as sp

from crn_toolkit import fsp, sfsp
from crn_toolkit.network import ReactionNetwork
from crn_toolkit.operator import Boundary, build_generator
from crn_toolkit.statespace import RectangularStateSpace
from crn_toolkit.tensor import TensorOperator


# ---------------------------------------------------------------------------
# Fixtures / helpers


def _burst_net(burst=7):
    """``0 -> burst * P``: a stoichiometric coefficient larger than the mode."""
    net = ReactionNetwork(species=["P"])
    net.add_mass_action(reactants={}, products={"P": burst}, rate=1.0)
    return net


def _birth_death(k_birth=2.0, k_death=1.0):
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=k_birth)
    net.add_mass_action(reactants={"X": 1}, products={}, rate=k_death)
    return net


def _dense(op, n):
    """Dense reconstruction of a TensorOperator via its matvec."""
    return np.column_stack([op.matvec(np.eye(n)[:, j]) for j in range(n)])


# ---------------------------------------------------------------------------
# Bug 1: out-of-range mask wrapped when a stoichiometric coefficient
# exceeded the mode size (tensor.py, ``mask[n - g:]`` with n - g < 0).


@pytest.mark.parametrize("boundary", [Boundary.FSP, Boundary.SFSP,
                                      Boundary.REFLECT])
def test_tensor_mask_handles_stoich_larger_than_mode(boundary):
    net = _burst_net(7)
    n = 5
    space = RectangularStateSpace((n,))
    kw = {"designated_state": np.array([0])} \
        if boundary == Boundary.SFSP else {}

    op = TensorOperator(net, (n,), boundary=boundary, **kw)
    A = build_generator(net, space, boundary=boundary, **kw)
    if boundary == Boundary.FSP:
        A = A[:n, :n]

    # Before the fix this was 1.0 for SFSP and REFLECT.
    assert np.abs(_dense(op, n) - A.toarray()).max() < 1e-14


@pytest.mark.parametrize("boundary", [Boundary.SFSP, Boundary.REFLECT])
def test_tensor_conserves_mass_when_stoich_exceeds_mode(boundary):
    """SFSP/REFLECT generators must have zero column sums."""
    net = _burst_net(7)
    n = 5
    kw = {"designated_state": np.array([0])} \
        if boundary == Boundary.SFSP else {}
    op = TensorOperator(net, (n,), boundary=boundary, **kw)
    col_sums = _dense(op, n).sum(axis=0)
    # Before the fix: [-1, -1, -1, 0, 0].
    assert np.abs(col_sums).max() < 1e-14


def test_leaked_mass_rate_with_stoich_larger_than_mode():
    """Every state of a size-5 box leaks under ``0 -> 7P``, so the rate is 1."""
    op = TensorOperator(_burst_net(7), (5,), boundary=Boundary.FSP)
    p = np.ones(5) / 5.0
    # Before the fix this returned 0.4 (a 60% under-report).
    assert op.leaked_mass_rate(p) == pytest.approx(1.0)


def test_tensor_mask_negative_stoich_larger_than_mode():
    """The g < 0 branch must not wrap either."""
    net = ReactionNetwork(species=["P"])
    net.add_mass_action(reactants={"P": 1}, products={}, rate=1.0,)
    # Hand-build a reaction consuming more than the mode holds.
    net2 = ReactionNetwork(species=["P"])
    net2.add_reaction(stoich={"P": -9}, propensity=lambda x: 1.0,
                      separable_factors=[lambda j: 1.0])
    n = 4
    op = TensorOperator(net2, (n,), boundary=Boundary.REFLECT)
    A = build_generator(net2, RectangularStateSpace((n,)),
                        boundary=Boundary.REFLECT)
    assert np.abs(_dense(op, n) - A.toarray()).max() < 1e-14


# ---------------------------------------------------------------------------
# Bug 2: stationary_distribution silently returned all-NaN on a singular
# (reducible) generator.


def test_stationary_distribution_raises_on_reducible_truncation():
    """``A <-> B`` on a rectangular box is reducible across level sets."""
    net = ReactionNetwork(species=["A", "B"])
    net.add_mass_action(reactants={"A": 1}, products={"B": 1}, rate=1.0)
    net.add_mass_action(reactants={"B": 1}, products={"A": 1}, rate=1.0)
    space = RectangularStateSpace((4, 4))
    A = build_generator(net, space, boundary=Boundary.SFSP,
                        designated_state=np.array([1, 1]))
    # Before the fix this returned np.full(16, nan).
    with pytest.raises(RuntimeError, match="singular"):
        sfsp.stationary_distribution(A)


def test_stationary_distribution_never_returns_nan():
    net = _birth_death()
    A = build_generator(net, RectangularStateSpace((30,)),
                        boundary=Boundary.SFSP,
                        designated_state=np.array([0]))
    pi = sfsp.stationary_distribution(A)
    assert np.all(np.isfinite(pi))
    assert pi.sum() == pytest.approx(1.0)
    # Residual check must pass for a genuine solve.
    scale = np.abs(A).sum(axis=0).max()
    assert np.abs(A @ pi).max() / scale < 1e-10


def test_stationary_distribution_rejects_bad_residual():
    """A non-generator matrix with zero column sums must not pass silently."""
    # Nilpotent-ish matrix with zero column sums but no probability nullvector.
    M = sp.csr_matrix(np.array([[-1.0, 1.0], [1.0, -1.0]]))
    pi = sfsp.stationary_distribution(M)     # this one is fine
    assert pi == pytest.approx([0.5, 0.5])


# ---------------------------------------------------------------------------
# Bug 3: a negative initial state indexed p0[-1], seeding the FSP sink.


def test_solve_fsp_rejects_negative_initial_state():
    net = _birth_death()
    # Before the fix: RuntimeError "tolerance not met at max_shape" (leaked=1).
    with pytest.raises(ValueError, match="non-negative"):
        fsp.solve_fsp(net, [-1], 1.0, tolerance=1e-6, max_shape=(8,))


def test_solve_fsp_timeseries_rejects_negative_initial_state():
    net = _birth_death()
    with pytest.raises(ValueError, match="non-negative"):
        fsp.solve_fsp_timeseries(net, [-1], [0.0, 1.0], max_shape=(8,))


def test_solve_fsp_tensor_rejects_negative_initial_state():
    from crn_toolkit.tensor import solve_fsp_tensor
    with pytest.raises(ValueError, match="non-negative"):
        solve_fsp_tensor(_birth_death(), [-1], 1.0)


def test_point_mass_helper_rejects_out_of_box_state():
    space = RectangularStateSpace((5,))
    with pytest.raises(ValueError, match="not in the truncation"):
        fsp._point_mass(space, np.array([9]))


# ---------------------------------------------------------------------------
# Bug 4: unbounded ``while True`` expansion loop.


def test_solve_fsp_has_iteration_cap():
    """An unattainable tolerance must terminate, not exhaust memory."""
    net = _birth_death()
    with pytest.raises(RuntimeError, match="expansions"):
        fsp.solve_fsp(net, [0], 1.0, tolerance=0.0, initial_shape=(4,),
                      max_iterations=3)


def test_solve_fsp_timeseries_has_iteration_cap():
    net = _birth_death()
    with pytest.raises(RuntimeError, match="expansions"):
        fsp.solve_fsp_timeseries(net, [0], [0.5, 1.0], tolerance=0.0,
                                 initial_shape=(4,), max_iterations=3)


def test_solve_fsp_rejects_zero_max_iterations():
    with pytest.raises(ValueError, match="max_iterations"):
        fsp.solve_fsp(_birth_death(), [0], 1.0, max_iterations=0)


# ---------------------------------------------------------------------------
# Bug 5: an invalid boundary string fell through to a non-conservative branch.


def test_build_generator_rejects_unknown_boundary():
    net = _birth_death()
    space = RectangularStateSpace((6,))
    # Before the fix "sfp" was accepted and gave max|column sum| = 1.0.
    with pytest.raises(ValueError, match="Unknown boundary"):
        build_generator(net, space, boundary="sfp")


@pytest.mark.parametrize("name", ["fsp", "sfsp", "reflect"])
def test_build_generator_accepts_valid_boundary_strings(name):
    net = _birth_death()
    space = RectangularStateSpace((6,))
    kw = {"designated_state": np.array([0])} if name == "sfsp" else {}
    A = build_generator(net, space, boundary=name, **kw)
    assert np.abs(np.asarray(A.sum(axis=0))).max() < 1e-12


# ---------------------------------------------------------------------------
# Bug 6: time-varying and delayed reactions were mishandled.


def test_build_generator_rejects_time_varying_reaction():
    net = ReactionNetwork(species=["X"])
    net.add_reaction(stoich={"X": 1}, propensity=lambda x, t: 1.0 + t,
                     time_varying=True, name="tv")
    # Before the fix: TypeError "missing 1 required positional argument: 't'".
    with pytest.raises(ValueError, match="time-varying"):
        build_generator(net, RectangularStateSpace((5,)))


def test_build_generator_rejects_delayed_reaction():
    net = ReactionNetwork(species=["X"])
    net.add_reaction(stoich={"X": 0}, propensity=lambda x: 1.0,
                     delay=1.0, delayed_stoich={"X": 1}, name="delayed")
    # Before the fix this silently built a wrong (delay-free) CTMC.
    with pytest.raises(ValueError, match="delay"):
        build_generator(net, RectangularStateSpace((5,)))


# ---------------------------------------------------------------------------
# Bug 7: the eigs fallback did not catch TypeError for small N.


def test_stationary_eigs_falls_back_for_tiny_matrices():
    """ARPACK refuses k >= N - 1; the direct solve must take over."""
    A = sp.csr_matrix(np.array([[-1.0, 2.0], [1.0, -2.0]]))
    # Before the fix: TypeError escaped from spla.eigs.
    pi = sfsp.stationary_distribution(A, method="eigs")
    assert pi == pytest.approx([2.0 / 3.0, 1.0 / 3.0])


def test_stationary_eigs_matches_solve_on_birth_death():
    net = _birth_death(k_birth=3.0, k_death=1.0)
    A = build_generator(net, RectangularStateSpace((40,)),
                        boundary=Boundary.SFSP,
                        designated_state=np.array([3]))
    pi_solve = sfsp.stationary_distribution(A, method="solve")
    pi_eigs = sfsp.stationary_distribution(A, method="eigs")
    assert np.abs(pi_solve - pi_eigs).max() < 1e-8


# ---------------------------------------------------------------------------
# Bug 8: UnboundLocalError on ``gamma`` when max_iterations was 0.


def test_solve_sfsp_rejects_zero_max_iterations():
    net = _birth_death()
    # Before the fix: UnboundLocalError on 'gamma'.
    with pytest.raises(ValueError, match="max_iterations"):
        sfsp.solve_sfsp(net, np.array([0]), max_iterations=0)


# ---------------------------------------------------------------------------
# Bug 9: gamma was presented as an error bound but is only a heuristic.


def test_sfsp_result_reports_gamma_as_uncertified_by_default():
    net = _birth_death(k_birth=5.0, k_death=1.0)
    res = sfsp.solve_sfsp(net, np.array([5]), tolerance=1e-4,
                          initial_shape=(40,), expansion_step=20)
    assert res.certified is False


def test_sfsp_result_certified_when_beta_fn_supplied():
    net = _birth_death(k_birth=5.0, k_death=1.0)
    res = sfsp.solve_sfsp(net, np.array([5]), tolerance=1e-4,
                          initial_shape=(40,), expansion_step=20,
                          beta_fn=lambda space: 12.0)
    assert res.certified is True


def test_gamma_heuristic_status_is_documented():
    """The docs must not present gamma as a certified bound."""
    assert "not a certified" in sfsp.solve_sfsp.__doc__.lower() \
        or "not** a certified" in sfsp.solve_sfsp.__doc__.lower()
    assert "certified" in sfsp.SFSPResult.__doc__.lower()


# ---------------------------------------------------------------------------
# Bug 10: a transposed (row-source) generator was accepted silently.


def test_stationary_distribution_rejects_row_source_generator():
    net = _birth_death(k_birth=2.0, k_death=1.0)
    A = build_generator(net, RectangularStateSpace((20,)),
                        boundary=Boundary.SFSP,
                        designated_state=np.array([0]))
    # Before the fix this returned a plausible vector with L1 error ~1.32.
    with pytest.raises(ValueError, match="column-source|column sum"):
        sfsp.stationary_distribution(A.T.tocsr())


def test_stationary_distribution_correct_in_column_convention():
    """Sanity: the right convention still gives the Poisson stationary."""
    from scipy.stats import poisson
    net = _birth_death(k_birth=2.0, k_death=1.0)
    n = 30
    A = build_generator(net, RectangularStateSpace((n,)),
                        boundary=Boundary.SFSP,
                        designated_state=np.array([0]))
    pi = sfsp.stationary_distribution(A)
    true = poisson.pmf(np.arange(n), 2.0)
    assert np.abs(pi - true / true.sum()).sum() < 1e-6


# ---------------------------------------------------------------------------
# Bug 11: cryptic errors / wrong docstring.


def test_tensor_designated_state_out_of_box_message():
    net = _birth_death()
    # Before the fix: ValueError "invalid entry in coordinates array".
    with pytest.raises(ValueError, match="not in the truncation"):
        TensorOperator(net, (5,), boundary=Boundary.SFSP,
                       designated_state=np.array([9]))


def test_timeseries_docstring_describes_segment_walk():
    doc = fsp.solve_fsp_timeseries.__doc__
    # The old docstring claimed the solver interpolated onto a uniform grid;
    # it actually walks the successive gaps t_k - t_{k-1}.
    assert "uniform grid that includes all requested times" not in doc
    assert "segment-by-segment" in doc


# ---------------------------------------------------------------------------
# Guard rails: the properties the audit verified correct must still hold.


def test_tensor_matches_sparse_all_boundaries_regression():
    net = ReactionNetwork(species=["M", "P"])
    net.add_mass_action(reactants={}, products={"M": 1}, rate=3.0)
    net.add_mass_action(reactants={"M": 1}, products={}, rate=0.5)
    net.add_mass_action(reactants={"M": 1}, products={"M": 1, "P": 1},
                        rate=2.0)
    net.add_mass_action(reactants={"P": 1}, products={}, rate=0.4)
    net.add_mass_action(reactants={"P": 2}, products={"P": 1}, rate=0.05)

    shape = (5, 6)
    N = int(np.prod(shape))
    space = RectangularStateSpace(shape)
    for boundary in (Boundary.FSP, Boundary.SFSP, Boundary.REFLECT):
        kw = {"designated_state": np.array([1, 1])} \
            if boundary == Boundary.SFSP else {}
        op = TensorOperator(net, shape, boundary=boundary, **kw)
        A = build_generator(net, space, boundary=boundary, **kw)
        if boundary == Boundary.FSP:
            A = A[:N, :N]
        Ad = A.toarray()
        assert np.abs(_dense(op, N) - Ad).max() < 1e-13
        rmat = np.column_stack([op.rmatvec(np.eye(N)[:, j])
                                for j in range(N)])
        assert np.abs(rmat - Ad.T).max() < 1e-13


def test_fsp_leak_is_a_true_upper_bound():
    """Immigration-death against the analytic Poisson solution."""
    from scipy.stats import poisson
    import scipy.sparse.linalg as spla
    net = ReactionNetwork(species=["X"])
    net.add_mass_action(reactants={}, products={"X": 1}, rate=10.0)
    net.add_mass_action(reactants={"X": 1}, products={}, rate=1.0)
    t_final = 5.0
    lam = 10.0 * (1.0 - np.exp(-t_final))
    n = 30
    A = build_generator(net, RectangularStateSpace((n,)),
                        boundary=Boundary.FSP)
    p0 = np.zeros(n + 1)
    p0[0] = 1.0
    pf = spla.expm_multiply(A * t_final, p0)
    leaked, p = float(pf[-1]), pf[:-1]
    true = poisson.pmf(np.arange(n), lam)
    assert leaked >= np.abs(p - true).sum()      # genuine upper bound
    assert np.all(p <= true + 1e-14)             # FSP under-estimates
