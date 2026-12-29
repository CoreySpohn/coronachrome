"""Optical plane checks independent of any instrument prescription."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import PrecisionError
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff.grids import PixelGrid
from physicaloptix import SlicerRelay

from coronachrome import GratingGeometry, SlicerTrain, slicer_image, slicer_response


@pytest.fixture(scope="module")
def geometry():
    """Unit focal length in pixels and a rectangular slit imaged at unit scale."""
    plane = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]]
    return GratingGeometry(
        apertures_m=[[0.0, 0.0, 0.2, 0.6]],
        angles_rad=[0.0, 0.0, 0.0, 0.0],
        band_nm=[400.0, 800.0],
        incident=[[[0.0, 0.0], [0.2, 0.0], [0.0, 0.6], [0.0, 0.0], [0.0, 0.0]]],
        camera=[plane, plane],
        field=[plane, plane],
        drift_arcsec=[[1.0, -2.0], [0.1, 0.2]],
        dispersion_per_nm=0.0005,
    )


@pytest.mark.float32_only(reason="the geometry requires double precision")
def test_precision():
    """Fails if a float32 process silently narrows the angular calibration."""
    with pytest.raises(PrecisionError):
        GratingGeometry(*([0.0] * 7))


@pytest.mark.float64_only(reason="double precision slit inversion")
def test_ray(geometry):
    """Fails if a direction cosine becomes a tangent or reflection flips x only."""
    # With a transverse tangent of 3/20, the reflected transverse
    # direction cosine is -3/sqrt(409). Dispersion adds 1/4 on x.
    normal = np.sqrt(1 - 1 / 16 - 9 / 409)
    x, y = 0.25 / normal, -3 / np.sqrt(409) / normal

    @eqx.filter_jit
    def trace(g, x, y):
        sky = g.at_pixel(0, x, y)
        return (
            g.detector(0, 0.0, 0.25, 500.0),
            g.inverse(x, y, 500.0),
            g.local(0, x, y, 500.0),
            g.slit(0, x, y),
            sky,
            g.project(0, *sky),
        )

    xy, (p, q, area), local, (along, wave), sky, projected = trace(geometry, x, y)
    np.testing.assert_allclose(xy, [x, y], rtol=0, atol=ulps(16, 1.0))
    # The tangent-to-cosine area ratio is the fourth power of the
    # normal cosine. Reflection and translation preserve cosine area.
    expected = (normal * np.sqrt(409) / 20) ** 4
    np.testing.assert_allclose(
        [p, q, area * geometry.pixel_arcsec**2],
        [0, 0.15, expected],
        atol=ulps(32, 1.0),
        rtol=0,
    )
    np.testing.assert_allclose(local, [0.0, 0.15], rtol=0, atol=ulps(32, 1.0))
    np.testing.assert_allclose(
        [wave, along], [500.0, 0.25], rtol=0, atol=ulps(32, 500.0)
    )
    np.testing.assert_allclose(sky, [0.95, -1.95, 500.0], rtol=0, atol=ulps(32, 500.0))
    np.testing.assert_allclose(projected, [x, y], rtol=0, atol=ulps(64, 1.0))


@pytest.mark.medium(reason="second derivatives in both directions through the wheel")
@pytest.mark.float64_only(reason="angle differences at 1e-5 radians")
def test_wheel(geometry):
    """Fails if the wheel is detached, turns once, or rotates in the wrong sense.

    A plane mirror at normal incidence deflects twice its rotation.
    The finite difference step acts on angles in radians.
    """
    mirror = eqx.tree_at(lambda g: g.dispersion_per_nm, geometry, jnp.asarray(0.0))

    def turn(angles):
        g = eqx.tree_at(lambda g: g.angles_rad, mirror, angles)
        return jnp.stack(g.detector(0, 0.0, 0.0, 500.0))

    expected = [[0.0, 2.0, 0.0, 2.0], [-2.0, 0.0, 0.0, 0.0]]
    np.testing.assert_allclose(
        jax.jacfwd(turn)(geometry.angles_rad), expected, atol=ulps(16, 2.0), rtol=0
    )

    @eqx.filter_jit
    def rays(g, angles):
        g = eqx.tree_at(lambda a: a.angles_rad, g, angles)
        return jnp.stack(
            (
                *g.detector(0, 0.18, 0.2, 560.0),
                *g.project(0, 1.0, -1.94, 620.0),
                *g.local(0, 0.32, -0.07, 550.0),
                *g.slit(0, 0.32, -0.07, 0.03),
                *g.at_pixel(0, 0.32, -0.07),
            )
        )

    check_grads(
        lambda a: rays(geometry, a),
        (jnp.array([0.01, -0.003, 0.005, 0.018]),),
        order=2,
        modes=("fwd", "rev"),
        eps=1.0e-5,
        atol=1.0e-4,
        rtol=1.0e-4,
    )


@pytest.mark.float64_only(reason="integrated coherent response")
@pytest.mark.medium(reason="a small spectrum through the full grating")
def test_sliced_spectrum(geometry):
    """Fails if light wraps over an edge, bad pixels leak or colors interfere.

    A tripled photon count from two independent lines at the same wavelength
    must give three times the original image. A unit of flux clipped on the
    left must never appear on the right.
    """
    plane = jnp.array(
        [[[0.0, 0.0], [0.05, 0.0], [0.0, 0.05]], [[0.0, 0.0], [20.0, 0.0], [0.0, 20.0]]]
    )
    g = eqx.tree_at(lambda p: p.camera, geometry, plane)
    # The transverse reflection puts the center on row zero.
    grid = PixelGrid.regular((44, 44), 0.04, "arcsec")
    relay = SlicerRelay(
        [[1.0, 1.0]],
        [[0.0, 0.0]],
        [[0.0, 0.0]],
        (1.0, 1.0),
        np.zeros((2, 2)),
        np.zeros((1, 2, 2)),
        [0.0],
    )
    t = SlicerTrain.from_calibration(g, relay, grid, (56, 48), (48, 40))
    data = jnp.ones((1, *grid.shape)) + 0j
    bad = jnp.zeros(g.chip_shape, bool).at[0, 5].set(True)
    nm = jnp.array([500.0, 500.0])
    flux = jnp.array([[1.0], [2.0]])

    @eqx.filter_jit
    def spectrum(t, data, bad, nm, flux):
        return slicer_image(t, lambda w: data, nm, flux, bad, box=(3, 3))

    result = spectrum(t, data, bad, nm, flux)
    response = eqx.filter_jit(slicer_response)(
        t, eqx.filter_jit(SlicerTrain.prepare)(t, data, nm[0]), nm[0], box=(3, 3)
    )
    assert np.isnan(result[0, 5]) and result[1, 5] > 0
    np.testing.assert_allclose(
        result[1, 4:7], 3 * response.boxes[0, 0, 2], rtol=0, atol=ulps(128, 1.0)
    )
    assert np.all(np.asarray(result[-1]) == 0)
    check_grads(
        lambda f: response.add(jnp.zeros((2, 7)), f),
        (flux[:1],),
        order=2,
        modes=("fwd", "rev"),
        eps=1e-4,
        atol=1e-4,
        rtol=1e-4,
    )
