"""Shared pytest fixtures and Hypothesis configuration for coronachrome tests."""

import importlib.util
import os

from hypothesis import settings
from optixstuff.grids import Measure

# Released hwoutils versions may not include the optional budget plugin yet.
pytest_plugins = []
if importlib.util.find_spec("hwoutils.testbudget") is not None:
    pytest_plugins.append("hwoutils.testbudget.plugin")
if importlib.util.find_spec("hwoutils.internal_refs") is not None:
    pytest_plugins.append("hwoutils.internal_refs")
if importlib.util.find_spec("hwoutils.precision_guard") is not None:
    pytest_plugins.append("hwoutils.precision_guard")
if importlib.util.find_spec("hwoutils.leaves_contract") is not None:
    pytest_plugins.append("hwoutils.leaves_contract")

settings.register_profile("quick", max_examples=25, deadline=None)
settings.register_profile("nightly", max_examples=200, deadline=None)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "quick"))


def bands_at(wavelengths_nm, width_nm=1e-3):
    """Tiny explicit Bands with the requested geometric reference wavelengths.

    These monochromatic-limit fixtures separate geometry/profile tests from
    band-integration tests, which supply their physical intervals directly.
    """
    import math

    from optixstuff.spectral import Band

    return tuple(
        Band(
            math.sqrt(float(w) ** 2 + width_nm**2 / 4) - width_nm / 2,
            math.sqrt(float(w) ** 2 + width_nm**2 / 4) + width_nm / 2,
        )
        for w in wavelengths_nm
    )


def make_renderer(
    n=2,
    n_bands=5,
    fp=(32, 32),
    *,
    detector_shape=(64, 64),
    lam_nm=(580.0, 740.0),
    grid_kind="square",
):
    """Gaussian-PSFlet IFS renderer on a square or hex layout, with its band count.

    The wavelengths are spread widely so that adjacent PSFlets are well
    separated on the detector.

    Returns:
        The ``IFSRenderer`` and ``n_bands``.
    """
    import jax.numpy as jnp
    from optixstuff.disperser import LensletDisperser

    from coronachrome.build import build_ir
    from coronachrome.render import IFSRenderer

    disp = LensletDisperser(
        pitch_m=174e-6,
        sky_pitch_arcsec=0.2,
        pixsize_m=13e-6,
        angle_rad=float(jnp.arcsin(1.0 / jnp.sqrt(5.0))),
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([100.0, 0.0]),
        psflet_params=jnp.array([0.7]),
        psflet_ref_nm=660.0,
        grid_kind=grid_kind,
        n_lenslets=n,
        psflet_kind="gaussian",
        detector_shape=detector_shape,
    )
    lam = jnp.linspace(*lam_nm, n_bands)
    ir = build_ir(disp, fp_grid=sky_grid(fp, 0.2 / 2.0), bands=bands_at(lam))
    return IFSRenderer(ir), n_bands


def spectra_of(renderer, cube):
    """The integrals of a lenslet cube by lenslet and band, in the order of the IR."""
    ir = renderer.ir
    return cube.data.reshape(ir.n_bands, -1)[:, ir.lenslet_indices].T


def sky_grid(shape, step=0.1, **kwargs):
    """Geometrically centred focal-plane PixelGrid in arcsec."""
    from optixstuff.grids import PixelGrid

    return PixelGrid.regular(shape, step, "arcsec", **kwargs)


def focal_image(data, grid, *, reconstruction="nearest", measure=None):
    """Explicit band-integrated test Image, including stacks of mode cubes."""
    from optixstuff.grids import Image

    axes = ("mode", "band") if data.ndim == 4 else ("band",)
    return Image(
        data,
        grid,
        axes,
        Measure.integral() if measure is None else measure,
        "e/s",
        reconstruction,
    )


def square_rectangle_area(center, angle_rad, side, bounds):
    """Independent polygon oracle by enumerating boundary-line intersections.

    Intersect eight half-planes, keep all feasible line intersections, then
    angularly order the vertices. Unlike the implementation, no polygon is
    successively clipped. All inputs are physical coordinates.
    """
    from itertools import combinations

    import numpy as np

    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    normals = np.array(
        [[ca, sa], [-ca, -sa], [-sa, ca], [sa, -ca], [1, 0], [-1, 0], [0, 1], [0, -1]]
    )
    xmin, xmax, ymin, ymax = bounds
    limits = np.r_[normals[:4] @ center + side / 2, xmax, -xmin, ymax, -ymin]
    vertices = []
    for i, j in combinations(range(8), 2):
        pair = normals[[i, j]]
        if abs(np.linalg.det(pair)) < 1e-14:
            continue
        point = np.linalg.solve(pair, limits[[i, j]])
        if np.all(normals @ point <= limits + 2e-15):
            vertices.append(point)
    if len(vertices) < 3:
        return 0.0
    vertices = np.array(vertices)
    vertices -= vertices.mean(axis=0)
    vertices = vertices[np.argsort(np.arctan2(vertices[:, 1], vertices[:, 0]))]
    return (
        abs(
            np.sum(
                vertices[:, 0] * np.roll(vertices[:, 1], -1)
                - vertices[:, 1] * np.roll(vertices[:, 0], -1)
            )
        )
        / 2
    )
