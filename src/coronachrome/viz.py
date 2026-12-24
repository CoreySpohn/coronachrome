"""Plots of a dispersed frame and of the spectra in it, on eyepiece.

They need the extra ``viz`` (``pip install 'coronachrome[viz]'``). The imports are
inside the functions, so the library works without it.
"""

import numpy as np
from hwoutils.status import is_unknown
from optixstuff.grids import PixelGrid


def _eyepiece():
    """Import eyepiece, or say how to install it."""
    try:
        import eyepiece
    except ImportError:
        raise ImportError(
            "coronachrome.viz needs eyepiece: pip install 'coronachrome[viz]'"
        ) from None
    return eyepiece


def _axes(ax):
    if ax is not None:
        return ax
    import matplotlib.pyplot as plt

    return plt.subplots()[1]


def plot_traces(
    camera,
    frame,
    *,
    grid=None,
    lenslets=(),
    nm=None,
    cbar_label="electrons",
    ax=None,
    imshow_kw=None,
    line_kw=None,
):
    """Draw a frame and where the spectra of some lenslets lie on it.

    Args:
        camera: The ``LensletSpectrograph``.
        frame: Recorded pixels, shape (ny, nx).
        grid: Their grid, ``detector.grid``. None has the optical axis in the middle.
        lenslets: The lenslets ``(j, i)`` whose spectra are traced.
        nm: Wavelengths that get a dot on each trace. None takes the ends of the band.
        cbar_label: Label of the color bar.
        ax: Axes to draw into. None makes a figure.
        imshow_kw: Passed on to ``ax.imshow``.
        line_kw: Passed on to ``ax.plot`` for the traces.

    Returns:
        An ``eyepiece.PlotResult`` with the artists ``"image"``, ``"cbar"``, ``"line"``
        (one per lenslet) and ``"markers"``. ``update(frame)`` draws another frame.
    """
    ep, ax = _eyepiece(), _axes(ax)
    import hwostyle

    frame = np.asarray(frame)
    if grid is None:
        grid = PixelGrid.regular(frame.shape, camera.pixel_arcsec, "arcsec")
    settings = dict(cmap=hwostyle.cmaps.readouts, origin="lower") | (imshow_kw or {})
    image = ax.imshow(frame, **settings)
    bar = ax.figure.colorbar(image, ax=ax, label=cbar_label)
    band = camera.band
    ends = [band.low_nm, band.high_nm] if nm is None else nm
    at = np.array([lenslet for lenslet in lenslets], int).reshape(-1, 2).T

    def pixels(waves):
        """Return the columns and the rows of the spots, shape (W, S) each."""
        spots = [grid.unit_to_pixel(*camera.spot_centers(one)) for one in waves]
        return np.moveaxis(
            np.array([[np.asarray(a)[*at] for a in s] for s in spots]), 1, 0
        )

    # Dark pixels are dark in every style, so the lines are white.
    settings = dict(color="white", lw=1.0) | (line_kw or {})
    lines = ax.plot(*pixels(np.geomspace(band.low_nm, band.high_nm, 33)), **settings)
    dots = ax.plot(*pixels(ends), ".", color=settings["color"], ms=4)
    ax.set(xlabel="column [pixels]", ylabel="row [pixels]")
    artists = {"image": image, "cbar": bar, "line": lines, "markers": dots}
    return ep.PlotResult(ax=ax, artists=artists, update=image.set_data)


def plot_spectra(cube, lenslets, *, labels=None, ax=None, errorbar_kw=None):
    """Draw the spectra of some lenslets with the errors of their channels.

    The width of a point is that of its channel. Unknown channels are left out. The
    errors of neighboring channels go together, which no error bar shows: see
    :func:`plot_channel_covariance`.

    Args:
        cube: The ``SpectralCube``.
        lenslets: The lenslets ``(j, i)``.
        labels: One name per lenslet, or None for their numbers.
        ax: Axes to draw into. None makes a figure.
        errorbar_kw: Passed on to ``ax.errorbar``.

    Returns:
        An ``eyepiece.PlotResult`` with the artists ``"errorbar"``, one per lenslet.
    """
    ep, ax = _eyepiece(), _axes(ax)
    edges = np.array(cube.edges_nm)
    middle, half = (edges[1:] + edges[:-1]) / 2, np.diff(edges) / 2
    labels = labels or [f"lenslet [{j}, {i}]" for j, i in lenslets]
    drawn = []
    for (j, i), label in zip(lenslets, labels, strict=True):
        known = ~np.asarray(is_unknown(cube.status[:, j, i]))
        drawn.append(
            ax.errorbar(
                middle[known],
                np.asarray(cube.flux)[known, j, i],
                np.asarray(cube.errors)[known, j, i],
                half[known],
                **(dict(fmt="o", ms=4, capsize=2, label=label) | (errorbar_kw or {})),
            )
        )
    ax.set(xlabel="wavelength [nm]", ylabel="flux [photons / s / m$^2$ / nm]")
    ax.legend()
    return ep.PlotResult(ax=ax, artists={"errorbar": drawn})


def plot_channel_covariance(covariance, edges_nm, *, correlation=True, ax=None):
    """Draw how the errors of the channels of one lenslet go together.

    Args:
        covariance: Covariance of the channels, shape (C, C), such as
            ``cube.covariance[j, i]``.
        edges_nm: Edges of the channels, shape (C + 1,).
        correlation: Divide by the errors, so that the colors run from -1 to 1.
        ax: Axes to draw into. None makes a figure.

    Returns:
        An ``eyepiece.PlotResult`` with the artists ``"image"`` and ``"cbar"``.
    """
    ep = _eyepiece()
    covariance, edges = np.asarray(covariance), np.asarray(edges_nm)
    if covariance.shape != (edges.size - 1,) * 2:
        raise ValueError(
            f"a covariance of shape {covariance.shape} does not belong to "
            f"{edges.size - 1} channels: take that of one lenslet, "
            "cube.covariance[j, i]"
        )
    size = np.sqrt(np.diagonal(covariance)) if correlation else np.ones(edges.size - 1)
    values = covariance / np.outer(size, size)
    drawn = ep.plot.imshow_diverging(
        values,
        ax=ax,
        grid=PixelGrid.regular(values.shape, 1, "pixel", center=(0, 0)),
        vlim=1.0 if correlation else np.max(np.abs(values)),
        cbar_label="correlation" if correlation else "covariance",
    )
    at = np.arange(0, edges.size - 1, max(1, (edges.size - 1) // 5))
    names = [f"{nm:.0f}" for nm in ((edges[1:] + edges[:-1]) / 2)[at]]
    drawn.ax.set_xticks(at, names)
    drawn.ax.set_yticks(at, names)
    drawn.ax.set(xlabel="channel [nm]", ylabel="channel [nm]")
    return drawn
