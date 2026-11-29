"""Observe a scene through the lenslet IFS as one dispersed detector frame.

A dispersed frame is one detector plane that integrates many wavelengths. The
exposure therefore commands one bandpass and the frame is ``(1, ny, nx)``; the
renderer's fine spectral bands only have to tile that commanded band. The
extracted per-lenslet cube is a separate, derived product (see
:mod:`coronachrome.extract`).
"""

import jax.numpy as jnp
from optixstuff.data import ELECTRON_COUNT_QUANTITIES, ExposureData
from optixstuff.grids import Image, Measure
from optixstuff.rates import Rates
from optixstuff.sampling import require_tiling

from coronachrome.extract import detector_statistics

__all__ = ["observe"]

_RATE_QUANTITIES = ("e/s", "electron/s")


def observe(renderer, cube, detector, exposure, *, key=None) -> ExposureData:
    """Return the dispersed detector frame of a scene cube as ``ExposureData``.

    The cube is dispersed onto the detector plane by
    :meth:`IFSRenderer.forward_spmv`, the plane is the electron rate of every
    source summed over the renderer's bands, and the detector's count statistics
    are applied once per pixel (``detector_statistics``). The image has shape
    ``(1, ny, nx)``: the single band axis is the commanded band of ``exposure``.

    Args:
        renderer: Renderer whose IR bands tile the commanded band.
        cube: Scene electron-rate Image of shape ``(band, y, x)`` on the IR
            focal-plane grid, quantity ``"e/s"``, with one plane per IR band.
            The sources are not separable after dispersion, so they enter as
            one total.
        detector: Detector providing the count mean, variance and draws.
        exposure: Commanded event with exactly one band and a frame plan.
        key: PRNG key for a noisy draw; None returns the expected counts.

    Returns:
        ``ExposureData`` with an integral electron image of shape ``(1, ny, nx)``
        on the detector grid and the per-pixel count variance.

    Raises:
        ValueError: If the exposure commands more than one band or has no plan,
            the IR bands do not tile the commanded band, or the cube is not an
            integral electron-rate Image.
    """
    if len(exposure.bands) != 1:
        raise ValueError(
            "a dispersed exposure commands one bandpass, got "
            f"{len(exposure.bands)} bands"
        )
    if exposure.plan is None:
        raise ValueError("observe needs an exposure with a frame plan")
    if cube.quantity not in _RATE_QUANTITIES or cube.measure != Measure.integral():
        raise ValueError(
            "cube must be an integral electron rate (e/s per cell, not per nm), "
            f"got {cube.quantity!r} as {cube.measure}"
        )
    require_tiling(exposure.bands, renderer.ir.bands)
    plane = renderer.forward_spmv(cube).data
    # The sources are not separable after dispersion: the planet slot holds the
    # total of all of them.
    rates = Rates(exposure.bands, "electron", planet=plane[None])
    mean, variance = detector_statistics(renderer, detector, rates, exposure.plan)
    counts = mean.data
    if key is not None:
        # An ideal detector draws integer counts; ExposureData with a variance
        # takes floating values.
        counts = detector.draw(key, rates, exposure.plan)[0].astype(counts.dtype)
    image = Image(
        counts[None],
        renderer.ir.detector_grid,
        ("band",),
        Measure.integral(),
        ELECTRON_COUNT_QUANTITIES[1],
        "nearest",
    )
    return ExposureData(image, exposure, variance=jnp.asarray(variance.data)[None])
