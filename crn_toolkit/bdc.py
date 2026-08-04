r"""BDC decomposition and structural stability tests for biochemical
reaction networks (Blanchini & Giordano).

The structural Jacobian of a reaction network ``dx/dt = S R(x)`` with
positive reaction-rate partial-derivatives can be factored as

.. math::

   J(x) \;=\; B \, D(x) \, C,

where

* :math:`B \in \mathbb{R}^{n \times \nu}` is the stoichiometry matrix
  (columns = stoichiometric vectors of each reaction);
* :math:`D(x)` is a diagonal matrix collecting the positive
  partial-derivatives of the reaction rates. Crucially there is **one
  entry per (reaction, reactant-species) pair**, not one per reaction:
  for a reaction :math:`l` with reactant species :math:`j` the entry is
  :math:`d_{lj}(x) = \partial R_l / \partial x_j \ge 0`. Under the
  standard monotone kinetics (mass-action, Michaelis-Menten, Hill) these
  partial derivatives are independent of one another, so they must be
  given independent symbols;
* :math:`C` is the corresponding selection matrix whose row for the pair
  :math:`(l, j)` is the unit row vector :math:`e_j^T`, and :math:`B` is
  the matrix whose column for the pair :math:`(l, j)` is the
  stoichiometric vector :math:`\gamma_l` of reaction :math:`l` (so a
  reaction with several reactants contributes several columns of
  :math:`B`, all equal to :math:`\gamma_l`).

The factorisation makes the **structural stability** question precise:
:math:`J(x)` is Hurwitz for *every* positive diagonal matrix :math:`D`
iff a polyhedral Lyapunov function exists that is decreasing along every
admissible :math:`J`. Blanchini & Giordano (Automatica 2014, 2017) study
two linear-algebraic conditions:

1. **Structural non-singularity** of :math:`J`: every principal minor of
   :math:`-B D C` is non-negative for all positive :math:`D` (the
   P-matrix sign-pattern property). This is **necessary** for structural
   stability but *not sufficient* -- a family of P-matrices can still
   lose stability through a complex conjugate pair crossing the
   imaginary axis (a Hopf-type crossing), which no sign condition on
   principal minors can detect.
2. **Polyhedral Lyapunov function**: there exists a full-row-rank matrix
   :math:`F` such that for every positive diagonal :math:`D` the matrix
   :math:`F B D C F^+` (with :math:`F^+` the Moore-Penrose pseudoinverse)
   is Hurwitz in a polyhedral sense. **This test is not implemented in
   this module** -- see :func:`is_structurally_stable_bdc`, which
   therefore never returns a positive structural-stability certificate.

The module provides:

* :func:`bdc_decomposition` -- compute :math:`B` and :math:`C`;
* :func:`is_structurally_stable_bdc` -- the P-matrix necessary condition
  plus randomised numerical *refutation*; it can return ``False``
  (refuted) or ``None`` (undetermined), never ``True``;
* :func:`dual_network` -- the formal BDC dual (`B` and `C^T` swapped);
* :func:`structural_non_singularity` -- the P-matrix sign-pattern
  necessary condition.

References
----------
* F. Blanchini and G. Giordano (2014). "Piecewise-linear Lyapunov
  functions for structural stability of biochemical networks."
  *Automatica*, 50(10):2482--2493.
* F. Blanchini and G. Giordano (2017). "Polyhedral Lyapunov functions
  structurally ensure global asymptotic stability of dynamical
  networks iff the Jacobian is non-singular." *Automatica*,
  86:183--191.
* F. Blanchini and G. Giordano (2022). "Dual chemical reaction
  networks and implications for Lyapunov-based structural stability."
  *IEEE Control Systems Letters*, 6:488--493. (This is an L-CSS paper;
  some bibliographies mis-cite it as an IEEE TAC article.) The
  dual-network construction of that paper is **not** implemented in
  this module -- see :func:`dual_is_structurally_stable`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations
from typing import List

import numpy as np

from .network import ReactionNetwork


# ---------------------------------------------------------------------------
# BDC decomposition
# ---------------------------------------------------------------------------


@dataclass
class BDCDecomposition:
    """Structural Jacobian factorisation ``J(x) = B D(x) C``.

    Two factorisations are stored.

    ``B_star`` / ``C_star`` are the **correct** Blanchini-Giordano
    factorisation, with one diagonal entry per ``(reaction, reactant)``
    pair (the entries of :attr:`reactant_pairs`). This is the one used
    by every analysis routine in this module, because the partial
    derivatives of a multi-reactant rate law with respect to its
    different reactants are mutually independent.

    ``B`` / ``C`` are the *restricted* per-reaction factorisation
    (``B`` = stoichiometry matrix, ``C`` = reactant matrix transposed)
    kept for backwards compatibility and for display. It ties all
    partial derivatives of one reaction to a single parameter and
    therefore generates a strict **subset** of the admissible Jacobian
    family whenever some reaction has more than one distinct reactant
    species. Do not use it to certify structural properties.
    """
    B: np.ndarray                   # (n, nu) stoichiometry matrix
    C: np.ndarray                   # (nu, n) reactant matrix transposed
    species: List[str]
    reactions: List[str]
    reactant_pairs: List[tuple]     # list of (reaction_index, species_index)
    B_star: np.ndarray | None = None  # (n, m) gamma_l repeated per reactant
    C_star: np.ndarray | None = None  # (m, n) rows e_j^T

    @property
    def num_species(self) -> int:
        return self.B.shape[0]

    @property
    def num_reactions(self) -> int:
        return self.B.shape[1]

    @property
    def num_d(self) -> int:
        """Number of independent rate-derivative parameters, i.e. the
        number of ``(reaction, reactant)`` pairs."""
        return len(self.reactant_pairs)

    def jacobian(self, d: np.ndarray) -> np.ndarray:
        """Structural Jacobian for a positive rate-derivative vector.

        If ``d`` has length :attr:`num_d` the correct pairwise
        factorisation ``B_star diag(d) C_star`` is used. For backwards
        compatibility a vector of length :attr:`num_reactions` is also
        accepted and evaluates the restricted per-reaction factorisation
        ``B diag(d) C`` (a member of the same family, but not a
        generator of all of it).
        """
        d = np.asarray(d, dtype=float).flatten()
        if self.B_star is not None and d.shape[0] == self.num_d:
            return self.B_star @ np.diag(d) @ self.C_star
        if d.shape[0] == self.num_reactions:
            return self.B @ np.diag(d) @ self.C
        raise ValueError(
            f"d has length {d.shape[0]}, expected {self.num_d} "
            f"(pairwise) or {self.num_reactions} (per-reaction).")


def bdc_decomposition(network: ReactionNetwork) -> BDCDecomposition:
    """Compute the BDC factorisation ``J = B D C`` of the structural
    Jacobian.

    The factorisation used for analysis is indexed by the
    ``(reaction, reactant-species)`` pairs of the network:

    * ``B_star[:, p] = gamma_l`` -- the stoichiometric vector of the
      reaction of pair ``p = (l, j)``, so a reaction with several
      distinct reactant species contributes several identical columns;
    * ``C_star[p, :] = e_j^T`` -- the unit row vector selecting the
      reactant species of pair ``p``;
    * ``D = diag(d_p)`` with ``d_p = dR_l / dx_j >= 0``.

    This is exact for any monotone kinetics, because the partial
    derivatives of one rate law with respect to its different reactants
    are independent quantities. For mass-action with rate constant
    :math:`\\kappa_l` and reaction ``X1 + X2 -> ...`` one has
    ``d_(l,1) = kappa_l x_2`` and ``d_(l,2) = kappa_l x_1``, which vary
    independently as ``x`` ranges over the positive orthant.

    The legacy per-reaction matrices are also returned: ``B`` is the
    stoichiometry matrix (species x reactions) and ``C`` the reactant
    matrix transposed, with ``C[l, j] = nu^-_{jl}``. These use a single
    parameter per reaction and hence span only a subset of the
    admissible Jacobians; they are retained for inspection and
    backwards compatibility only.
    """
    if not network.is_mass_action:
        raise ValueError("bdc_decomposition requires a mass-action "
                         "network (use add_mass_action).")
    Gamma = network.stoichiometry_matrix.astype(float)        # (n, nu)
    nu_in = network.reactant_matrix.astype(float)             # (n, nu)
    n, nu_r = Gamma.shape
    B = Gamma
    C = nu_in.T                                                # (nu, n)
    pairs = []
    for l in range(nu_r):
        for j in range(n):
            if nu_in[j, l] > 0:
                pairs.append((l, j))
    m = len(pairs)
    B_star = np.zeros((n, m), dtype=float)
    C_star = np.zeros((m, n), dtype=float)
    for p, (l, j) in enumerate(pairs):
        B_star[:, p] = Gamma[:, l]
        C_star[p, j] = 1.0
    return BDCDecomposition(
        B=B, C=C, species=list(network.species),
        reactions=[r.name for r in network.reactions],
        reactant_pairs=pairs, B_star=B_star, C_star=C_star)


# ---------------------------------------------------------------------------
# Structural non-singularity (Blanchini-Giordano 2017 Theorem 1)
# ---------------------------------------------------------------------------


@dataclass
class StructuralNonSingularity:
    """Result of the structural non-singularity test.

    ``structurally_non_singular`` is ``True`` only when the test could
    actually be completed: every principal minor of :math:`-BDC` up to
    the relevant order was expanded and found to have non-negative
    coefficients, *and* the top-order minors do not vanish identically.
    It is ``False`` on a definite refutation and ``None`` when the test
    was truncated and no conclusion is available.

    ``nonsingular_on_full_space`` records whether :math:`\\det(-BDC)`
    is not identically zero on the whole of :math:`\\mathbb{R}^n`. It is
    ``False`` exactly when the network has conservation laws, in which
    case the verdict in ``structurally_non_singular`` refers to the
    restriction of :math:`J` to the stoichiometric subspace (see
    ``subspace_rank``).
    """
    structurally_non_singular: bool | None
    failing_minor: tuple | None = None       # (indices, sign) on failure
    detail: str = ""
    nonsingular_on_full_space: bool | None = None
    subspace_rank: int | None = None
    truncated: bool = False

    def __repr__(self) -> str:
        return (f"StructuralNonSingularity(non_singular={self.structurally_non_singular})")


def structural_non_singularity(
    network: ReactionNetwork, tol: float = 1e-9, max_full: int = 6,
) -> StructuralNonSingularity:
    """Structural non-singularity (Blanchini-Giordano 2017, Theorem 1).

    The Jacobian :math:`J = BDC` is structurally non-singular iff every
    principal minor of :math:`-BDC`, viewed as a polynomial in the
    rate-derivative vector :math:`d > 0`, has non-negative
    coefficients, *and* the minors of top order do not vanish
    identically. The coefficient test is exact: by the Cauchy-Binet
    formula the coefficient of the squarefree monomial :math:`d_L` in
    the principal minor on rows/columns :math:`I` is
    :math:`\\det(B[I, L]) \\cdot \\det(C[L, I])`, so a negative
    coefficient certifies a choice of :math:`d > 0` making the minor
    negative.

    Two soundness points that the sign test alone does not cover are
    handled explicitly:

    * **Identically vanishing top minors.** A minor of top order that is
      the zero polynomial means :math:`J` is singular for *every*
      :math:`D > 0`, which is the strongest possible failure of
      non-singularity, not a pass. When the network has ``c > 0``
      conservation laws, :math:`\\det(-BDC) \\equiv 0` holds trivially
      and the meaningful object is the restriction of :math:`J` to the
      ``r``-dimensional stoichiometric subspace (``r = n - c``). We
      therefore test the minors of order ``r``: since every one of them
      has non-negative coefficients no cancellation can occur in their
      sum, so they all vanish identically iff :math:`\\operatorname{rank}
      J < r` for every :math:`D > 0`, which forces :math:`J` restricted
      to the stoichiometric subspace to be singular. That case is
      reported as ``False``.
    * **Truncation.** For ``n > max_full`` only minors up to order
      ``max_full`` are enumerated, which cannot establish the property.
      The result is then ``None``, never ``True``.

    The test uses the pairwise factorisation ``B_star``/``C_star`` (one
    parameter per ``(reaction, reactant)`` pair) and is therefore exactly
    the same test as
    :func:`crn_toolkit.rlf.p_matrix_necessary_condition`.

    Note that this condition is **necessary but not sufficient** for
    structural stability; see :func:`is_structurally_stable_bdc`.
    """
    try:
        import sympy as sp
    except ImportError:
        return StructuralNonSingularity(
            structurally_non_singular=None,
            detail="sympy not installed; cannot run symbolic test.")
    bdc = bdc_decomposition(network)
    B = bdc.B_star                                            # (n, m)
    C = bdc.C_star                                            # (m, n)
    n = B.shape[0]
    m = B.shape[1]
    # Rank of the stoichiometric subspace actually reachable by the
    # structural Jacobian: J maps into im(B_star).
    r = int(np.linalg.matrix_rank(B)) if m > 0 else 0
    if m == 0 or r == 0:
        return StructuralNonSingularity(
            structurally_non_singular=False,
            detail="The structural Jacobian is identically zero "
                   "(no reaction has a reactant), hence singular for "
                   "every D > 0.",
            nonsingular_on_full_space=False, subspace_rank=0)
    d_syms = [sp.Symbol(f"d_{l+1}", positive=True) for l in range(m)]
    D = sp.diag(*d_syms)
    J = -sp.Matrix(B.tolist()) * D * sp.Matrix(C.tolist())

    truncated = n > max_full
    top_order = min(r, max_full) if r > 0 else 0
    rng = range(1, min(n, max_full) + 1)
    top_all_zero = True
    for k in rng:
        for idx in combinations(range(n), k):
            sub = J.extract(list(idx), list(idx))
            d_minor = sp.expand(sub.det())
            if d_minor == 0:
                continue
            if k == top_order:
                top_all_zero = False
            try:
                poly = sp.Poly(d_minor, *d_syms)
                coeffs = poly.coeffs()
            except (sp.PolynomialError, AttributeError):
                coeffs = [d_minor]
            for c in coeffs:
                try:
                    c_num = float(c)
                except (TypeError, ValueError):
                    continue
                if c_num < -tol:
                    return StructuralNonSingularity(
                        structurally_non_singular=False,
                        failing_minor=(tuple(idx), c_num),
                        detail=f"Principal minor on indices {idx} has "
                               f"a negative monomial coefficient {c_num}.",
                        nonsingular_on_full_space=False,
                        subspace_rank=r, truncated=truncated)

    if top_all_zero and top_order == r:
        return StructuralNonSingularity(
            structurally_non_singular=False,
            detail=(f"Every principal minor of order {r} of -BDC "
                    "vanishes identically, so rank(BDC) < "
                    f"{r} = dim(stoichiometric subspace) for every "
                    "D > 0: J is singular on the stoichiometric "
                    "subspace, i.e. structurally singular."),
            nonsingular_on_full_space=False, subspace_rank=r)

    if truncated:
        return StructuralNonSingularity(
            structurally_non_singular=None,
            detail=(f"n = {n} > max_full = {max_full}: only principal "
                    f"minors up to order {max_full} were enumerated. No "
                    "negative coefficient was found among those, but "
                    "structural non-singularity is NOT established."),
            nonsingular_on_full_space=None, subspace_rank=r,
            truncated=True)

    if r < n:
        return StructuralNonSingularity(
            structurally_non_singular=True,
            detail=(f"Every principal minor of -BDC has non-negative "
                    f"polynomial coefficients in d > 0, and some minor "
                    f"of order r = {r} is not identically zero. NOTE: "
                    f"the network has {n - r} conservation law(s), so "
                    "det(-BDC) = 0 identically on R^n; the verdict "
                    "refers to J restricted to the "
                    f"{r}-dimensional stoichiometric subspace."),
            nonsingular_on_full_space=False, subspace_rank=r)

    return StructuralNonSingularity(
        structurally_non_singular=True,
        detail="Every principal minor of -BDC has non-negative "
               "polynomial coefficients in d > 0, and det(-BDC) is not "
               "identically zero.",
        nonsingular_on_full_space=True, subspace_rank=r)


# ---------------------------------------------------------------------------
# Polyhedral Lyapunov / structural Hurwitz (Blanchini-Giordano 2014)
# ---------------------------------------------------------------------------


@dataclass
class StructuralStabilityResult:
    """Result of the BDC structural Hurwitz screen.

    ``structurally_stable`` is ``False`` on a refutation and ``None``
    when undetermined. It is **never** ``True``: this module implements
    no sufficient condition for structural stability (see
    :func:`is_structurally_stable_bdc`).

    ``F`` (the polyhedral Lyapunov matrix) is always ``None`` because
    the polyhedral construction of Blanchini-Giordano 2014 is not
    implemented here.
    """
    structurally_stable: bool | None
    non_singular: bool | None
    F: np.ndarray | None = None              # polyhedral Lyapunov matrix
    detail: str = ""
    n_vertices_checked: int = 0
    counterexample_d: np.ndarray | None = None

    def __repr__(self) -> str:
        return (f"StructuralStabilityResult("
                f"structurally_stable={self.structurally_stable}, "
                f"non_singular={self.non_singular})")


def is_structurally_stable_bdc(
    network: ReactionNetwork,
    require_non_singular: bool = True,
    sample_n_vertices: int = 300,
) -> StructuralStabilityResult:
    """Screen a network for structural stability using the BDC form.

    The routine can **refute** structural stability; it cannot confirm
    it. Two refutation mechanisms are combined.

    1. :func:`structural_non_singularity`. Structural non-singularity
       (the P-matrix sign-pattern condition) is *necessary* for
       :math:`J = BDC` to be Hurwitz for all :math:`D > 0`, so its
       failure refutes structural stability.
    2. Random sampling of ``sample_n_vertices`` positive vectors
       :math:`d`, spread log-uniformly over four decades, with a direct
       eigenvalue check of :math:`B \\operatorname{diag}(d) C`. Finding
       one non-Hurwitz sample is a rigorous refutation; the vector is
       returned in ``counterexample_d``.

    **Why no positive verdict.** Structural non-singularity is *not*
    sufficient: the family can lose stability through a complex
    conjugate pair of eigenvalues crossing the imaginary axis, which no
    sign condition on principal minors detects. For example the network
    ``0 -> X2``, ``X3 -> X2``, ``X2 -> X2 + X1``, ``X3 -> X1``,
    ``X3 + X1 -> X1`` passes the minor test yet admits a :math:`D > 0`
    with eigenvalues :math:`\\{-40.0,\\ 1.18 \\pm 9.94 i\\}`.
    Certifying structural stability requires the polyhedral Lyapunov
    construction of Blanchini-Giordano (2014), which is **not
    implemented** in this module; consequently ``F`` is always ``None``
    and a passing screen returns ``structurally_stable=None``. Use
    :func:`crn_toolkit.rlf.analyze_rlf` for an actual piecewise-linear
    Lyapunov certificate.
    """
    ns = structural_non_singularity(network)
    if ns.structurally_non_singular is False:
        return StructuralStabilityResult(
            structurally_stable=False,
            non_singular=False,
            detail=ns.detail)
    bdc = bdc_decomposition(network)
    n_checked = 0
    if sample_n_vertices > 0 and bdc.num_d > 0:
        n_species = bdc.num_species
        # J maps into im(B_star); the orthogonal complement contributes
        # exactly ``n_zero`` structural zero eigenvalues (conservation
        # laws), which are not instabilities.
        n_zero = n_species - int(np.linalg.matrix_rank(bdc.B_star))
        rng = np.random.default_rng(0)
        best_margin = -np.inf     # max Re, measured against the noise floor
        best_max_re = 0.0
        best_d = None
        for _ in range(sample_n_vertices):
            # Log-uniform over [1e-2, 1e2]: the ill-conditioned corners
            # of the parameter space are where Hopf crossings live.
            d = 10.0 ** rng.uniform(-2.0, 2.0, size=bdc.num_d)
            evals = np.linalg.eigvals(bdc.jacobian(d))
            n_checked += 1
            # Discard the structural zeros: keep the eigenvalues of
            # largest modulus.
            keep = evals[np.argsort(-np.abs(evals))][:n_species - n_zero]
            if keep.size == 0:
                continue
            # An eigenvalue counts as unstable only if its real part is
            # well clear of the conditioning floor of the eigensolver.
            floor = max(1e-9, 1e-7 * float(np.max(np.abs(evals))))
            max_re = float(np.max(keep.real))
            # Keep the most convincing violation over the whole sample,
            # not merely the first marginal one.
            if max_re - floor > best_margin:
                best_margin, best_max_re, best_d = max_re - floor, max_re, d
        if best_margin > 0.0:
            return StructuralStabilityResult(
                structurally_stable=False, non_singular=True,
                detail=("Random sampling found a D > 0 making "
                        "J = BDC non-Hurwitz (max Re eigenvalue "
                        f"{best_max_re:.4g}); structural "
                        "stability is refuted."),
                n_vertices_checked=n_checked,
                counterexample_d=best_d)

    if ns.structurally_non_singular is None:
        return StructuralStabilityResult(
            structurally_stable=None, non_singular=None,
            detail=("The non-singularity screen was inconclusive ("
                    + ns.detail + f") and {n_checked} random samples "
                    "found no instability. Undetermined."),
            n_vertices_checked=n_checked)

    return StructuralStabilityResult(
        structurally_stable=None, non_singular=True,
        F=None,
        detail=("Structurally non-singular (a NECESSARY condition only) "
                f"and {n_checked} random D > 0 samples were all Hurwitz. "
                "This does not certify structural stability: the "
                "polyhedral Lyapunov test of Blanchini-Giordano 2014 is "
                "not implemented, and the minor sign test cannot exclude "
                "a Hopf-type crossing. Verdict: undetermined."),
        n_vertices_checked=n_checked)


# ---------------------------------------------------------------------------
# Dual reaction network (Blanchini & Giordano, "Dual chemical reaction networks")
# ---------------------------------------------------------------------------


@dataclass
class DualNetwork:
    """The formal transpose ``N*`` of ``N`` obtained by swapping the
    roles of ``B`` and ``C`` in the BDC decomposition.

    For the original network :math:`J = B D C`; for this object
    :math:`J^* = C^T D B^T`, which is exactly :math:`J^T` for the same
    :math:`D`. It is thus a *transposition*, not the dual reaction
    network of Blanchini, Giordano et al. (2022), which is a genuinely
    different network and is not constructed here. Any spectral or
    principal-minor property of :math:`J^*` is identical to that of
    :math:`J` and yields no additional information.
    """
    primal: BDCDecomposition
    dual_B: np.ndarray              # = C^T
    dual_C: np.ndarray              # = B^T
    species_map: dict               # primal species -> dual species
    reaction_map: dict              # primal reactions -> dual reactions

    def jacobian(self, d: np.ndarray) -> np.ndarray:
        """Dual Jacobian ``J* = C^T D B^T``."""
        d = np.asarray(d, dtype=float).flatten()
        return self.dual_B @ np.diag(d) @ self.dual_C


def dual_network(network: ReactionNetwork) -> DualNetwork:
    """Build the formal BDC transpose of ``network``.

    Swaps :math:`B` and :math:`C^T`: if the primal Jacobian is
    :math:`J = BDC`, this object's Jacobian is
    :math:`J^* = C^T D B^T = J^T`.

    .. warning::

       Despite the name this is **not** the dual reaction network of
       Blanchini, Giordano et al. (2022); it is the transpose of the
       primal Jacobian. Because a matrix and its transpose share their
       spectrum and all their principal minors, no stability question
       answered on :math:`J^*` is independent of the same question on
       :math:`J`. The true dual-network construction (whose species
       correspond to the primal reactions) is not implemented.

    Only the matrices are computed; no :class:`ReactionNetwork` is
    reconstructed.
    """
    bdc = bdc_decomposition(network)
    dual_B = bdc.C.T                                            # (n_dual, nu_dual)
    dual_C = bdc.B.T                                            # (nu_dual, n_dual)
    # In the dual: dual species correspond to primal reactions, dual
    # reactions correspond to primal species (where applicable).
    species_map = {
        sp: f"{sp}*" for sp in bdc.species
    }
    reaction_map = {
        r: f"{r}*" for r in bdc.reactions
    }
    return DualNetwork(
        primal=bdc, dual_B=dual_B, dual_C=dual_C,
        species_map=species_map, reaction_map=reaction_map)


def dual_is_structurally_stable(network: ReactionNetwork) -> bool | None:
    """Non-singularity screen applied to the formal BDC dual.

    .. warning::

       **This carries no information beyond the primal test.** The
       formal dual Jacobian is
       :math:`J^* = C^T D B^T = (B D C)^T`, i.e. literally the
       transpose of the primal Jacobian for the same :math:`D`. A
       matrix and its transpose have identical eigenvalues, so the
       dual family is Hurwitz-for-all-:math:`D` exactly when the primal
       family is. This function is therefore a thin alias for
       :func:`is_structurally_stable_bdc` and must not be presented as
       independent corroborating evidence.

    The genuine dual *network* construction of Blanchini and Giordano,
    "Dual chemical reaction networks and implications for Lyapunov-based
    structural stability", *IEEE Control Systems Letters* 6:488--493
    (2022), builds a new reaction
    network whose species correspond to the primal reactions, and is
    not a transposition of the primal Jacobian. It is **not
    implemented** here.

    Returns the same value as
    ``is_structurally_stable_bdc(network).structurally_stable``, i.e.
    ``False`` on a refutation and ``None`` otherwise -- never a bare
    ``True``, since the minor screen alone cannot confirm stability
    (a Hopf crossing is invisible to it).
    """
    return is_structurally_stable_bdc(network).structurally_stable
