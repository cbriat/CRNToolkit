"""
Chemical reaction network structure analysis: complexes, linkage
classes, strong-linkage classes, terminal nodes, deficiency, and the
Deficiency Zero and Deficiency One theorems.

A reaction network ``{S, C, R}`` consists of species ``S``, complexes
``C`` (the multisets ``y = (nu_1, ..., nu_N)`` that appear on either
side of a reaction arrow), and reactions ``R`` (ordered pairs of
complexes). The deficiency is the non-negative integer

    delta = n - ell - s,

where ``n`` is the number of distinct complexes, ``ell`` is the number
of linkage classes (connected components of the reaction graph), and
``s`` is the rank of the stoichiometric subspace
``span{y' - y : (y, y') in R}``.

This module exposes :func:`crn_structure` which returns a
:class:`CRNStructure` dataclass containing the complex list, linkage
classes, strong-linkage classes (cycles), terminal complexes, the
deficiency, and the Feinberg Deficiency Zero / One Theorem verdicts on
the existence and uniqueness of positive equilibria.

References
----------
* Shinar and Feinberg (2010), Structural sources of robustness in
  biochemical reaction networks, Science 327.
* Feinberg (1987), Chemical reaction network structure and the
  stability of complex isothermal reactors, Chem. Eng. Sci. 42.
* Feinberg (2019), Foundations of Chemical Reaction Network Theory,
  Springer.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .network import ReactionNetwork


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class CRNStructure:
    """Structural report for a reaction network.

    Attributes
    ----------
    complexes : list of tuples
        Distinct complexes in document order. Each complex is a tuple of
        non-negative integers of length ``num_species`` giving the
        species multiplicities (e.g. the complex ``A + 2B`` is
        ``(1, 2, 0, ...)``).
    complex_labels : list of str
        Human-readable labels for each complex (e.g. ``"A + 2B"`` or
        ``"0"`` for the empty complex).
    reactions_as_complex_pairs : list of (int, int)
        Each reaction encoded as ``(reactant_complex_index,
        product_complex_index)``.
    n : int
        Number of complexes.
    ell : int
        Number of linkage classes.
    s : int
        Rank of the stoichiometric subspace.
    deficiency : int
        ``delta = n - ell - s`` (non-negative).
    linkage_classes : list of list of int
        Each inner list is the set of complex indices in one linkage
        class (weakly connected component).
    strong_linkage_classes : list of list of int
        Strongly connected components.
    terminal_complex_indices : set of int
        Indices of complexes belonging to terminal strong linkage
        classes (complexes in a SCC with no outgoing reaction to
        another SCC).
    t : int
        Number of terminal strong linkage classes.
    weakly_reversible : bool
        True iff every linkage class is a single strong linkage class.
    deficiency_zero_verdict : str
    deficiency_one_verdict : str
    """
    complexes: list
    complex_labels: list
    reactions_as_complex_pairs: list
    n: int
    ell: int
    s: int
    deficiency: int
    linkage_classes: list
    strong_linkage_classes: list
    terminal_complex_indices: set
    t: int
    weakly_reversible: bool
    deficiency_zero_verdict: str = ""
    deficiency_one_verdict: str = ""

    def summary(self) -> str:
        lines = ["Reaction network structure",
                 "=" * 28,
                 f"  species              : {self._species_count}",
                 f"  complexes (n)        : {self.n}",
                 f"  linkage classes (ell): {self.ell}",
                 f"  rank (s)             : {self.s}",
                 f"  deficiency (delta)   : {self.deficiency}",
                 f"  terminal SLCs (t)    : {self.t}",
                 f"  weakly reversible    : {self.weakly_reversible}"]
        if self.deficiency_zero_verdict:
            lines.append(f"  delta=0 theorem      : {self.deficiency_zero_verdict}")
        if self.deficiency_one_verdict:
            lines.append(f"  delta=1 theorem      : {self.deficiency_one_verdict}")
        lines.append(f"  complexes: {', '.join(self.complex_labels)}")
        return "\n".join(lines)

    @property
    def nonterminal_complex_indices(self) -> set:
        return set(range(self.n)) - self.terminal_complex_indices

    _species_count: int = 0   # populated by crn_structure


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _format_complex(vec, species) -> str:
    parts = []
    for i, n in enumerate(vec):
        n = int(n)
        if n == 0:
            continue
        if n == 1:
            parts.append(species[i])
        else:
            parts.append(f"{n} {species[i]}")
    return " + ".join(parts) if parts else "0"


def _enumerate_complexes(network: ReactionNetwork):
    """Return the list of distinct complexes and a list of
    ``(reactant_idx, product_idx)`` pairs for each reaction."""
    if not network.is_mass_action:
        raise ValueError(
            "CRN structure analysis requires a mass-action network "
            "(every reaction must record reactants/products).")
    d = network.num_species
    seen: dict = {}
    complexes_in_order: list = []

    def index_of(vec):
        key = tuple(int(x) for x in vec)
        if key not in seen:
            seen[key] = len(complexes_in_order)
            complexes_in_order.append(key)
        return seen[key]

    pairs = []
    for rxn in network.reactions:
        ridx = index_of(rxn.reactants)
        pidx = index_of(rxn.products)
        pairs.append((ridx, pidx))
    return complexes_in_order, pairs


def _connected_components(n_nodes: int, edges: list) -> list:
    """Return weakly connected components of a directed graph as lists
    of node indices."""
    parent = list(range(n_nodes))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for a, b in edges:
        union(a, b)
    groups: dict = {}
    for v in range(n_nodes):
        r = find(v)
        groups.setdefault(r, []).append(v)
    return sorted(groups.values(), key=lambda g: g[0])


def _linkage_class_deficiencies(linkage_classes, pairs, S) -> list:
    """Per-linkage-class deficiencies ``delta_l = n_l - 1 - s_l``.

    ``s_l`` is the rank of the stoichiometric subspace spanned by the
    reactions whose two endpoints both lie in linkage class ``l``
    (equivalently, by all reactions of that linkage class, since a
    linkage class is a connected component).

    Lives here rather than in :mod:`crn_toolkit.crn_properties` so that
    :func:`_deficiency_one_verdict` can use it without creating an
    import cycle; ``crn_properties.linkage_class_deficiencies`` is the
    public wrapper.
    """
    out = []
    for lc in linkage_classes:
        lc_set = set(lc)
        cols = [k for k, (a, b) in enumerate(pairs)
                if a in lc_set and b in lc_set]
        if cols and S.size:
            s_l = int(np.linalg.matrix_rank(S[:, cols]))
        else:
            s_l = 0
        out.append(len(lc) - 1 - s_l)
    return out


def _tarjan_sccs(n_nodes: int, adj: list) -> list:
    """Tarjan's strongly-connected-components algorithm. ``adj[v]`` is
    the list of successors of node ``v``. Returns a list of SCCs as
    lists of node indices."""
    index_counter = [0]
    stack: list = []
    lowlinks = [0] * n_nodes
    indexes = [-1] * n_nodes
    on_stack = [False] * n_nodes
    result: list = []

    def strongconnect(v):
        # Iterative to avoid recursion limits on large networks.
        call_stack = [(v, iter(adj[v]))]
        indexes[v] = lowlinks[v] = index_counter[0]
        index_counter[0] += 1
        stack.append(v)
        on_stack[v] = True
        while call_stack:
            current, it = call_stack[-1]
            try:
                w = next(it)
                if indexes[w] == -1:
                    indexes[w] = lowlinks[w] = index_counter[0]
                    index_counter[0] += 1
                    stack.append(w)
                    on_stack[w] = True
                    call_stack.append((w, iter(adj[w])))
                elif on_stack[w]:
                    lowlinks[current] = min(lowlinks[current], indexes[w])
            except StopIteration:
                call_stack.pop()
                if call_stack:
                    parent_node = call_stack[-1][0]
                    lowlinks[parent_node] = min(lowlinks[parent_node],
                                                 lowlinks[current])
                if lowlinks[current] == indexes[current]:
                    scc = []
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        scc.append(w)
                        if w == current:
                            break
                    result.append(sorted(scc))

    for v in range(n_nodes):
        if indexes[v] == -1:
            strongconnect(v)
    return result


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def crn_structure(network: ReactionNetwork) -> CRNStructure:
    """Compute the structural quantities of a reaction network.

    Returns a :class:`CRNStructure` with the complex list, linkage
    classes, strong-linkage classes, deficiency, and the Deficiency
    Zero / One Theorem verdicts on positive-equilibrium existence and
    uniqueness.
    """
    species = list(network.species)
    complexes, pairs = _enumerate_complexes(network)
    n = len(complexes)
    labels = [_format_complex(c, species) for c in complexes]

    # Linkage classes: undirected connected components.
    undirected_edges = [(a, b) for a, b in pairs]
    linkage_classes = _connected_components(n, undirected_edges)
    ell = len(linkage_classes)

    # Strong linkage classes: SCCs of the directed reaction graph.
    adj = [[] for _ in range(n)]
    for a, b in pairs:
        adj[a].append(b)
    sccs = _tarjan_sccs(n, adj)

    # Terminal SCCs: an SCC has no edge leaving it.
    scc_of = [0] * n
    for idx, scc in enumerate(sccs):
        for v in scc:
            scc_of[v] = idx
    is_terminal = [True] * len(sccs)
    for a, b in pairs:
        if scc_of[a] != scc_of[b]:
            is_terminal[scc_of[a]] = False
    terminal_indices: set = set()
    for idx, scc in enumerate(sccs):
        if is_terminal[idx]:
            terminal_indices.update(scc)
    t = sum(is_terminal)

    # Weakly reversible iff every linkage class is itself an SCC.
    # Equivalently: number of linkage classes equals number of SCCs and
    # the partitions match.
    lc_sets = [frozenset(g) for g in linkage_classes]
    scc_sets = [frozenset(g) for g in sccs]
    weakly_reversible = set(lc_sets) == set(scc_sets)

    # Rank of the stoichiometric subspace.
    S = network.stoichiometry_matrix.astype(float)
    s = int(np.linalg.matrix_rank(S)) if S.size else 0
    delta = n - ell - s

    # Feinberg Deficiency Zero and Deficiency One Theorem verdicts.
    dzt = _deficiency_zero_verdict(delta, weakly_reversible)
    dot = _deficiency_one_verdict(delta, linkage_classes, sccs, scc_of,
                                  is_terminal, weakly_reversible, S, pairs)

    result = CRNStructure(
        complexes=complexes,
        complex_labels=labels,
        reactions_as_complex_pairs=pairs,
        n=n, ell=ell, s=s, deficiency=delta,
        linkage_classes=linkage_classes,
        strong_linkage_classes=sccs,
        terminal_complex_indices=terminal_indices,
        t=t,
        weakly_reversible=weakly_reversible,
        deficiency_zero_verdict=dzt,
        deficiency_one_verdict=dot,
    )
    result._species_count = network.num_species
    return result


def _deficiency_zero_verdict(delta: int, weakly_reversible: bool) -> str:
    """Feinberg's Deficiency Zero Theorem (DZT).

    For mass-action networks of deficiency 0:
    * If weakly reversible: there is exactly one positive equilibrium
      in each positive stoichiometric compatibility class, it is
      locally asymptotically stable, and the network is complex
      balanced.
    * If not weakly reversible: no positive equilibrium exists.
    """
    if delta != 0:
        return ""
    if weakly_reversible:
        return ("network is weakly reversible with deficiency 0: by the "
                "Deficiency Zero Theorem there is a unique positive "
                "equilibrium in each stoichiometric compatibility class, "
                "complex-balanced and locally asymptotically stable.")
    return ("deficiency 0 but not weakly reversible: by the Deficiency "
            "Zero Theorem the system admits no positive equilibrium.")


def _deficiency_one_verdict(delta: int, linkage_classes, sccs, scc_of,
                            is_terminal, weakly_reversible, S,
                            pairs) -> str:
    """Feinberg's Deficiency One Theorem (DOT).

    The theorem requires *all three* of the following (Feinberg 1987,
    1995; Feinberg 2019 Thm 8.2.1):

    1. ``delta_l <= 1`` for every linkage class ``l``;
    2. ``sum_l delta_l == delta`` (the network deficiency);
    3. every linkage class contains exactly one terminal strong linkage
       class.

    Note that the network deficiency itself is *not* required to be 1 --
    the theorem applies whenever (1)-(3) hold, including ``delta > 1``.

    When the hypotheses hold, the network admits **at most one**
    positive equilibrium per stoichiometric compatibility class; if it
    is also weakly reversible, exactly one such equilibrium exists for
    every choice of rate constants.

    If any hypothesis fails the theorem is silent, and this function
    says so explicitly rather than emitting a uniqueness claim. The
    ``delta == 0`` case is left to :func:`_deficiency_zero_verdict`.
    """
    if delta == 0:
        return ""    # covered by the (stronger) Deficiency Zero Theorem.

    # Condition 1 & 2: per-linkage-class deficiencies.
    per_lc_def = _linkage_class_deficiencies(linkage_classes, pairs, S)
    cond_each_le_one = all(dl <= 1 for dl in per_lc_def)
    cond_sum = sum(per_lc_def) == delta

    # Condition 3: exactly one terminal strong linkage class per LC.
    lc_id_of = [None] * len(scc_of)
    for i, lc in enumerate(linkage_classes):
        for v in lc:
            lc_id_of[v] = i
    terminal_count_per_lc = [0] * len(linkage_classes)
    for idx_scc, scc in enumerate(sccs):
        if is_terminal[idx_scc]:
            terminal_count_per_lc[lc_id_of[scc[0]]] += 1
    cond_one_terminal = all(c == 1 for c in terminal_count_per_lc)

    if cond_each_le_one and cond_sum and cond_one_terminal:
        if weakly_reversible:
            return (f"deficiency {delta} with per-linkage-class deficiencies "
                    f"{per_lc_def} (each <= 1, summing to {delta}) and one "
                    "terminal strong-linkage class per linkage class; the "
                    "network is weakly reversible, so by the Deficiency One "
                    "Theorem there is exactly one positive equilibrium in "
                    "each stoichiometric compatibility class.")
        return (f"deficiency {delta} with per-linkage-class deficiencies "
                f"{per_lc_def} (each <= 1, summing to {delta}) and one "
                "terminal strong-linkage class per linkage class: by the "
                "Deficiency One Theorem there is at most one positive "
                "equilibrium in each stoichiometric compatibility class "
                "(existence is not asserted).")

    failed = []
    if not cond_each_le_one:
        failed.append(f"some linkage class has deficiency > 1 "
                      f"(delta_l = {per_lc_def})")
    if not cond_sum:
        failed.append(f"sum of linkage-class deficiencies "
                      f"{sum(per_lc_def)} != network deficiency {delta} "
                      f"(delta_l = {per_lc_def})")
    if not cond_one_terminal:
        failed.append("some linkage class does not have exactly one "
                      "terminal strong-linkage class "
                      f"(counts = {terminal_count_per_lc})")
    return (f"deficiency {delta}, but the Deficiency One Theorem hypotheses "
            f"are NOT met ({'; '.join(failed)}); the theorem gives no "
            "conclusion about the number of positive equilibria.")
