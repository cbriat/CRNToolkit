"""
Visualization helpers for CME distributions.

Two reusable plot functions, both built on matplotlib with no other
external dependencies:

* :func:`plot_distribution_waterfall` -- 1-D distributions over time,
  rendered as a stack of curves in 3-D with axes ``(time, x, p(x; t))``.
  Useful for showing how a marginal of a CME solution evolves.

* :func:`plot_joint_heatmap` -- a 2-D heatmap of a joint distribution
  ``p(x_i, x_j)`` with the two marginals drawn as bar plots on the top
  and right of the main axes.

Both functions accept either a flat probability vector + state-space
(returned by the FSP solvers) or a NumPy array already in
``(time, n_x)`` / ``(n_xi, n_xj)`` form.
"""
from __future__ import annotations

import numpy as np

from .statespace import RectangularStateSpace, StateSpace
from .fsp import marginals as _marginals

# Matplotlib is an optional dependency and an expensive one to import, so it
# is pulled in on first use rather than at module scope. Importing this
# module (and therefore the package) must not drag in pyplot.
_plt = None


# Matlab "gem" / parula-like default colour cycle (the user's requested
# default). Used for line plots that need a sequence of distinct colours.
_MATLAB_GEM = [
    "#0072BD", "#D95319", "#EDB120", "#7E2F8E",
    "#77AC30", "#4DBEEE", "#A2142F",
]


def _require_mpl():
    """Import ``matplotlib.pyplot`` on first use and return the module.

    Raises ``ImportError`` with an install hint only when matplotlib is
    genuinely absent. Any other failure (a broken backend, a missing
    display, a corrupt font cache) is propagated unchanged so the user
    sees the real cause instead of a misleading "install matplotlib".
    """
    global _plt
    if _plt is not None:
        return _plt
    try:
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D   # noqa: F401 - registers 3D
    except ImportError as exc:
        raise ImportError(
            "Plotting requires matplotlib. Install with "
            "`pip install matplotlib`.") from exc
    _plt = plt
    return _plt


def _colormap(name):
    """Look up a colormap by name.

    ``matplotlib.cm.get_cmap`` was removed in matplotlib 3.9; the
    ``matplotlib.colormaps`` registry (3.5+) is the supported spelling.
    """
    import matplotlib
    return matplotlib.colormaps[name]


# ---------------------------------------------------------------------------
# 1-D distributions over time (3-D waterfall)
# ---------------------------------------------------------------------------


def plot_distribution_waterfall(
    distributions,
    times,
    x=None,
    *,
    species_index: int = 0,
    state_space: StateSpace | None = None,
    species_name: str | None = None,
    cmap: str = "viridis",
    alpha: float = 0.85,
    linewidth: float = 1.8,
    fill: bool = True,
    ax=None,
    elev: float = 28.0,
    azim: float = -62.0,
    figsize=(8.5, 5.5),
    xlim=None,
    zlim=None,
    zscale: str = "full",
    zclip_percentile: float = 99.0,
    title: str | None = None,
):
    """Plot a family of 1-D distributions ``p(x; t)`` as a 3-D waterfall.

    Each time slice is drawn as a curve in the plane ``y = t_k`` with
    height ``p(x; t_k)``. The optional fill below the curve gives the
    classic "joyplot" look without the visual clutter of stacked offsets.

    Parameters
    ----------
    distributions : ndarray (n_times, n_x) or (n_times, N)
        Either: a 2-D array whose rows are 1-D distributions over ``x``
        (already marginalised), in which case ``x`` must be supplied; or a
        2-D array whose rows are full joint probability vectors on a
        ``state_space``, in which case the marginal of species
        ``species_index`` is plotted (``x`` is then taken from the state
        space). The rows do *not* have to sum to one (FSP leakage is
        handled transparently).
    times : array-like (n_times,)
        Time labels for each row.
    x : array-like (n_x,), optional
        Values of the random variable. Required when ``distributions`` is
        already a marginal; otherwise extracted from ``state_space``.
    species_index : int
        Which species to marginalise when ``state_space`` is supplied.
    state_space : StateSpace, optional
        Pass to interpret ``distributions`` rows as joint probability
        vectors.
    species_name : str, optional
        Label for the ``x`` axis. Defaults to ``"x[<species_index>]"``
        when a ``state_space`` is supplied and to ``"x"`` otherwise.
        (State-space objects do not carry species names; pass this
        explicitly to label the axis with a species name.)
    cmap : str
        Matplotlib colormap; curves are coloured by their time index.
    alpha, linewidth, fill : float, float, bool
        Aesthetic controls. ``fill`` shades under each curve.
    ax : Axes3D, optional
        Existing 3-D axis. If ``None``, one is created.
    elev, azim : float
        3-D view angles.
    figsize : tuple
    xlim : (xlo, xhi), optional
        Clip the ``x`` axis (avoids long trailing zeros from FSP padding).
    zlim : (0, zhi), optional
        Explicit upper limit for the probability axis. By default the
        axis spans the full height of the data, ``Y.max() * 1.05``, so
        no curve is ever drawn shorter than it really is. Pass
        ``zlim=(0, None)`` for the same default explicitly.
    zscale : {'full', 'percentile'}
        How the default z-axis limit is chosen when ``zlim`` is None.
        ``'full'`` (the default) uses the true maximum. ``'percentile'``
        sets the axis to ``zclip_percentile`` of the curves after the
        first time point, which stops a delta-like initial slice from
        dominating the scale; curves taller than the limit are drawn at
        their true height and simply run off the top of the axes rather
        than being silently flattened.
    zclip_percentile : float
        Percentile used by ``zscale='percentile'``.
    title : str, optional

    Returns
    -------
    matplotlib.axes.Axes3D
    """
    plt = _require_mpl()
    if zscale not in ("full", "percentile"):
        raise ValueError(
            f"zscale must be 'full' or 'percentile', got {zscale!r}.")
    P = np.asarray(distributions, dtype=float)
    times = np.asarray(times, dtype=float)
    if P.ndim != 2:
        raise ValueError("distributions must be 2-D (n_times, n_x).")
    if P.shape[0] != len(times):
        raise ValueError(
            f"distributions has {P.shape[0]} rows but times has "
            f"{len(times)} entries.")

    if state_space is not None:
        # Each row of P is a joint distribution; marginalise.
        marg = []
        for k in range(P.shape[0]):
            m = _marginals(P[k], state_space)[species_index]
            marg.append(m)
        max_len = max(len(m) for m in marg)
        Y = np.zeros((len(marg), max_len))
        for k, m in enumerate(marg):
            Y[k, :len(m)] = m
        if x is None:
            x = np.arange(max_len)
        if species_name is None:
            species_name = f"x[{species_index}]"
    else:
        if x is None:
            x = np.arange(P.shape[1])
        Y = P
        if species_name is None:
            species_name = "x"

    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or len(x) != Y.shape[1]:
        raise ValueError(
            f"x has {x.size} entries but the distributions have "
            f"{Y.shape[1]} columns.")
    if xlim is not None:
        sel = (x >= xlim[0]) & (x <= xlim[1])
        x = x[sel]
        Y = Y[:, sel]

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    colours = _colormap(cmap)(np.linspace(0.08, 0.92, len(times)))
    # The z limit only sets the *axis*; the curves are always drawn at
    # their true height. Clipping the data instead (as an earlier version
    # did) silently rescaled every peak, because the peaks are exactly the
    # entries above a high percentile.
    full_max = float(Y.max() * 1.05) if Y.size else 1.0
    if zlim is not None and zlim[1] is not None:
        zmax = float(zlim[1])
    elif zscale == "percentile":
        # Ignore the first time point so a delta-like initial slice does
        # not dominate the scale.
        ref = Y[1:] if Y.shape[0] > 1 else Y
        z_hi = float(np.percentile(ref, zclip_percentile)) if ref.size else 1.0
        zmax = max(z_hi * 1.15, 1e-6)
    else:
        zmax = full_max
    zmax = max(zmax, 1e-12)
    for k, t in enumerate(times):
        col = colours[k]
        # Curve in the plane y = t at height p(x; t).
        Yk = Y[k]
        ax.plot(x, np.full_like(x, t, dtype=float), Yk,
                color=col, lw=linewidth, alpha=min(1.0, alpha + 0.05))
        if fill:
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            verts = [list(zip(
                np.concatenate([x, x[::-1]]),
                np.full(2 * len(x), t),
                np.concatenate([Yk, np.zeros_like(Yk)]),
            ))]
            poly = Poly3DCollection(verts, facecolor=col, alpha=alpha * 0.45,
                                    edgecolor="none")
            ax.add_collection3d(poly)

    ax.set_xlabel(species_name)
    ax.set_ylabel("time t")
    ax.set_zlabel("p(x; t)")
    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(float(times.min()), float(times.max()))
    ax.set_zlim(0.0, zmax)
    ax.view_init(elev=elev, azim=azim)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    return ax


# ---------------------------------------------------------------------------
# 2-D joint heatmap with side marginals
# ---------------------------------------------------------------------------


def plot_joint_heatmap(
    joint,
    *,
    state_space: StateSpace | None = None,
    species_indices: tuple = (0, 1),
    species_names: tuple | None = None,
    cmap: str = "magma",
    log_color: bool = False,
    title: str | None = None,
    figsize=(7.5, 7.5),
    xlim=None,
    ylim=None,
    autocrop: bool = True,
    autocrop_quantile: float = 0.999,
):
    """Plot a 2-D joint distribution as a heatmap with marginal bars
    on the top (x-marginal) and right (y-marginal) of the main axes.

    Parameters
    ----------
    joint : ndarray
        Either a 2-D array of shape ``(n_xi, n_xj)`` indexed by copy
        numbers of species ``species_indices[0]`` (rows) and
        ``species_indices[1]`` (columns), or a 1-D probability vector on
        a ``state_space`` (in which case the joint of the two species in
        ``species_indices`` is computed by marginalising the rest).
    state_space : StateSpace, optional
        Required when ``joint`` is a flat probability vector.
    species_indices : (i, j)
        Which species are on the x- and y-axes when marginalising.
    species_names : (str, str), optional
        Axis labels. Defaults to ``"x[i]"`` / ``"x[j]"``; state-space
        objects do not carry species names, so pass this explicitly to
        label the axes with species names.
    cmap : str
        Matplotlib colormap for the heatmap.
    log_color : bool
        If True, use a logarithmic colour scale (useful for distributions
        with very long tails).
    title : str, optional
    figsize : tuple
    xlim, ylim : tuple, optional
        Explicit clip range on each axis (overrides ``autocrop``).
    autocrop : bool
        If True (default), automatically clip each axis to the smallest
        interval containing ``autocrop_quantile`` of the marginal mass,
        which avoids large empty regions on the heatmap when the FSP
        truncation was generous.
    autocrop_quantile : float
        Marginal-mass quantile to retain when autocropping.

    Returns
    -------
    dict with keys ``"fig"``, ``"ax_heatmap"``, ``"ax_top"``,
    ``"ax_right"``, ``"image"`` (the AxesImage).
    """
    plt = _require_mpl()

    # ---- assemble the 2-D joint ------------------------------------------
    if state_space is not None:
        p = np.asarray(joint, dtype=float)
        if p.ndim != 1:
            raise ValueError(
                "When state_space is supplied, joint must be a flat "
                "probability vector.")
        if not isinstance(state_space, RectangularStateSpace):
            # For non-rectangular spaces, sum over states explicitly.
            states = state_space.all_states()
            i, j = species_indices
            ni = int(states[:, i].max()) + 1
            nj = int(states[:, j].max()) + 1
            J = np.zeros((ni, nj))
            for idx in range(state_space.size):
                xi = int(states[idx, i])
                xj = int(states[idx, j])
                J[xi, xj] += p[idx]
        else:
            # Reshape to the full d-D tensor in C order, then sum out the
            # remaining axes.
            T = p.reshape(state_space.shape)
            keep = sorted(species_indices)
            sum_axes = tuple(k for k in range(state_space.dim) if k not in keep)
            J = T.sum(axis=sum_axes) if sum_axes else T
            # Reorder so the first axis is species_indices[0] regardless of
            # whether i<j or i>j in the original ordering.
            if species_indices[0] > species_indices[1]:
                J = J.T
    else:
        J = np.asarray(joint, dtype=float)
        if J.ndim != 2:
            raise ValueError("joint must be 2-D when state_space is None.")

    if species_names is None:
        species_names = (f"x[{species_indices[0]}]",
                         f"x[{species_indices[1]}]")
    x_name, y_name = species_names

    # ---- crop optionally --------------------------------------------------
    # The marginals are computed from the *uncropped* joint and only then
    # sliced for display, so a bar labelled p(x) really is p(x) and not the
    # partial sum over the surviving columns.
    ni, nj = J.shape
    x_range = np.arange(ni)
    y_range = np.arange(nj)
    mx_full = J.sum(axis=1)
    my_full = J.sum(axis=0)
    if autocrop and (xlim is None or ylim is None):
        mx = mx_full
        my = my_full

        def auto_range(m):
            total = m.sum()
            if total <= 0:
                return 0, len(m) - 1
            csum = np.cumsum(m) / total
            # Smallest contiguous interval covering autocrop_quantile.
            tail = (1.0 - autocrop_quantile) / 2.0
            lo = int(np.searchsorted(csum, tail))
            hi = int(np.searchsorted(csum, 1.0 - tail))
            return max(0, lo - 1), min(len(m) - 1, hi + 1)

        if xlim is None:
            xlim = auto_range(mx)
        if ylim is None:
            ylim = auto_range(my)
    if xlim is not None:
        xs = (x_range >= xlim[0]) & (x_range <= xlim[1])
        J = J[xs, :]
        x_range = x_range[xs]
        mx_full = mx_full[xs]
    if ylim is not None:
        ys = (y_range >= ylim[0]) & (y_range <= ylim[1])
        J = J[:, ys]
        y_range = y_range[ys]
        my_full = my_full[ys]

    marg_x = mx_full
    marg_y = my_full

    # ---- layout: heatmap + top + right + colourbar -----------------------
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(
        2, 3, figure=fig,
        width_ratios=[5, 1.2, 0.18], height_ratios=[1, 5],
        wspace=0.10, hspace=0.05,
        left=0.10, right=0.88, bottom=0.10, top=0.93,
    )
    ax_heat = fig.add_subplot(gs[1, 0])
    ax_top = fig.add_subplot(gs[0, 0], sharex=ax_heat)
    ax_right = fig.add_subplot(gs[1, 1], sharey=ax_heat)
    ax_cbar = fig.add_subplot(gs[1, 2])

    # ---- heatmap ---------------------------------------------------------
    norm = None
    if log_color:
        from matplotlib.colors import LogNorm
        pos = J[J > 0]
        if pos.size:
            vmin = float(pos.min())
            vmax = float(J.max())
            # LogNorm rejects vmin == vmax (and a degenerate all-zero
            # array); widen the range rather than raising at draw time.
            if not vmax > vmin:
                vmax = vmin * 10.0
        else:
            vmin, vmax = 1e-12, 1.0
        norm = LogNorm(vmin=vmin, vmax=vmax)
    extent = (float(y_range.min()) - 0.5, float(y_range.max()) + 0.5,
              float(x_range.min()) - 0.5, float(x_range.max()) + 0.5)
    im = ax_heat.imshow(
        J, origin="lower", aspect="auto", extent=extent,
        cmap=cmap, norm=norm, interpolation="nearest",
    )
    ax_heat.set_xlabel(y_name)
    ax_heat.set_ylabel(x_name)

    # ---- marginals -------------------------------------------------------
    bar_kwargs = dict(color="#0072BD", edgecolor="none", linewidth=0)
    # Top: x-marginal (sum over y), aligned with the heatmap's vertical axis.
    # The heatmap's x-axis is y_range, so the *top* panel should plot the
    # marginal of x_name? Standard convention: the top marginal shows the
    # variable on the heatmap's x-axis, and the right marginal the variable
    # on the y-axis. We follow that convention.
    ax_top.bar(y_range, marg_y, width=1.0, **bar_kwargs)
    ax_top.set_ylabel("p(" + y_name + ")", fontsize=9)
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.yaxis.set_major_locator(plt.MaxNLocator(3))
    for s in ("top", "right"):
        ax_top.spines[s].set_visible(False)

    ax_right.barh(x_range, marg_x, height=1.0, **bar_kwargs)
    ax_right.set_xlabel("p(" + x_name + ")", fontsize=9)
    ax_right.tick_params(axis="y", labelleft=False)
    ax_right.xaxis.set_major_locator(plt.MaxNLocator(3))
    for s in ("top", "right"):
        ax_right.spines[s].set_visible(False)

    fig.colorbar(im, cax=ax_cbar, label="p(" + x_name + ", " + y_name + ")")
    if title:
        fig.suptitle(title, y=0.99)
    return {"fig": fig, "ax_heatmap": ax_heat, "ax_top": ax_top,
            "ax_right": ax_right, "image": im}
