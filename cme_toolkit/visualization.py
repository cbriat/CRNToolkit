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

# Matplotlib is an optional dependency; import lazily so the visualization
# module can be imported on minimal installs without crashing the package.
from .statespace import RectangularStateSpace, StateSpace
from .fsp import marginals as _marginals

try:                               # pragma: no cover - import-time only
    import matplotlib.pyplot as plt
    from matplotlib import cm
    from mpl_toolkits.mplot3d import Axes3D     # noqa: F401 - registers 3D
    _HAVE_MPL = True
except Exception:                  # pragma: no cover
    _HAVE_MPL = False


# Matlab "gem" / parula-like default colour cycle (the user's requested
# default). Used for line plots that need a sequence of distinct colours.
_MATLAB_GEM = [
    "#0072BD", "#D95319", "#EDB120", "#7E2F8E",
    "#77AC30", "#4DBEEE", "#A2142F",
]


def _require_mpl():
    if not _HAVE_MPL:
        raise ImportError(
            "Plotting requires matplotlib. Install with "
            "`pip install matplotlib`.")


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
        Label for the ``x`` axis (defaults to the species name in
        ``state_space``, or "x").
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
        Clip the probability axis. By default the z-axis is the 99-th
        percentile of the curves excluding the first time point, which
        prevents a delta-like initial distribution from dominating the
        scale; pass an explicit value (or ``(0, None)`` to disable
        clipping) to override.
    title : str, optional

    Returns
    -------
    matplotlib.axes.Axes3D
    """
    _require_mpl()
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
            try:
                species_name = (state_space.species[species_index]
                                if hasattr(state_space, "species")
                                else f"x[{species_index}]")
            except Exception:
                species_name = f"x[{species_index}]"
    else:
        if x is None:
            x = np.arange(P.shape[1])
        Y = P
        if species_name is None:
            species_name = "x"

    x = np.asarray(x, dtype=float)
    if xlim is not None:
        sel = (x >= xlim[0]) & (x <= xlim[1])
        x = x[sel]
        Y = Y[:, sel]

    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    colours = cm.get_cmap(cmap)(np.linspace(0.08, 0.92, len(times)))
    if zlim is None:
        # Auto: clip to the 99th percentile of curves after t > 0 so a
        # delta-like initial slice doesn't dominate the scale.
        ref = Y[1:] if Y.shape[0] > 1 else Y
        z_hi = float(np.percentile(ref, 99)) if ref.size else 1.0
        zmax = max(z_hi * 1.15, 1e-6)
    else:
        zmax = float(zlim[1]) if zlim[1] is not None else float(Y.max() * 1.05)
    for k, t in enumerate(times):
        col = colours[k]
        # Curve in the plane y = t at height p(x; t), clipped to zmax so
        # the polygon stays within the axes.
        Yk = np.minimum(Y[k], zmax)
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
    _require_mpl()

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
        if species_names is None and hasattr(state_space, "species"):
            try:
                species_names = (state_space.species[species_indices[0]],
                                 state_space.species[species_indices[1]])
            except Exception:
                species_names = None
    else:
        J = np.asarray(joint, dtype=float)
        if J.ndim != 2:
            raise ValueError("joint must be 2-D when state_space is None.")

    if species_names is None:
        species_names = (f"x[{species_indices[0]}]",
                         f"x[{species_indices[1]}]")
    x_name, y_name = species_names

    # ---- crop optionally --------------------------------------------------
    ni, nj = J.shape
    x_range = np.arange(ni)
    y_range = np.arange(nj)
    if autocrop and (xlim is None or ylim is None):
        mx = J.sum(axis=1)
        my = J.sum(axis=0)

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
    if ylim is not None:
        ys = (y_range >= ylim[0]) & (y_range <= ylim[1])
        J = J[:, ys]
        y_range = y_range[ys]

    marg_x = J.sum(axis=1)
    marg_y = J.sum(axis=0)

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
        vmin = float(pos.min()) if pos.size else 1e-12
        norm = LogNorm(vmin=vmin, vmax=float(J.max()))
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
