"""Optical plane checks independent of any instrument prescription."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils import PrecisionError
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from jax.test_util import check_grads
from optixstuff.spectral import Band

from coronachrome import Chip, SlicerScale, TraceGeometry
from coronachrome.cube import _scatter
from coronachrome.slicer import _finish, _stencils, _windows


def test_image_scale(precision):
    """Fails if magnification swaps axes, detaches a scale or creates light.

    Sample a separable Gaussian at eight or more points per sigma, with
    tails beyond ten sigma. Allow 128 ulps for the sums and their slopes.
    """
    axis = jnp.arange(-160, 161, dtype=precision) / 10
    step = jnp.array([0.5, -0.25], dtype=precision)
    factors = jnp.array([1.25, 0.9], dtype=precision)

    def moments(scale):
        x, y, amplitude = scale.incident(axis, axis)
        px, py = jnp.exp(-0.5 * (x - step[0]) ** 2), jnp.exp(-0.5 * (y - step[1]) ** 2)
        center = jnp.stack([axis @ px / px.sum(), axis @ py / py.sum()])
        flux = amplitude**2 * px.sum() * py.sum() / (200 * np.pi)
        return jnp.append(center, flux)

    def scaled(values):
        return moments(SlicerScale(values, "synthetic"))

    tol = ulps(128, jnp.asarray(1.0, dtype=precision))
    np.testing.assert_allclose(moments(SlicerScale()), [*step, 1], atol=tol, rtol=0)
    np.testing.assert_allclose(
        scaled(factors), [*(step * factors), 1], atol=tol, rtol=0
    )
    np.testing.assert_allclose(
        jax.jacrev(scaled)(factors),
        jnp.pad(jnp.diag(step), ((0, 1), (0, 0))),
        atol=tol,
        rtol=0,
    )
    if precision == np.float64:
        args = (SlicerScale(factors, "synthetic"), axis, axis)
        assert_precision_closed(SlicerScale.incident, *jax.tree.map(jnp.float32, args))
        # basis="spike": four times the observed 7.2e-8, rounded up.
        precision_pair(SlicerScale.incident, args, bound=3 * np.finfo(np.float32).eps)
        check_grads(scaled, (factors,), order=2, eps=1e-4, atol=1e-4, rtol=1e-4)


@pytest.fixture(scope="module")
def geometry():
    """Unit focal length in pixels and a rectangular slit imaged at unit scale."""
    plane = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    return TraceGeometry(
        apertures_m=[[0.0, 0.0, 0.2, 0.6]],
        wheel_rad=[0.0, 0.0, 0.0, 0.0],
        band=Band(400.0, 800.0),
        incident_coefficients=[
            [[0.0, 0.0], [0.2, 0.0], [0.0, 0.6], [0.0, 0.0], [0.0, 0.0]]
        ],
        chips=(Chip([plane, plane], 1.0, (20, 20)),),
        sky_coefficients=[plane, plane],
        chromatic_offset_arcsec=[[1.0, -2.0], [0.1, 0.2]],
        groove_density_per_nm=0.0005,
        diffraction_order=-1,
        grating_width_m=[1.0, 1.0],
    )


@pytest.mark.float32_only(reason="the geometry requires double precision")
def test_precision():
    """Fails if a float32 process silently narrows the angular calibration."""
    with pytest.raises(PrecisionError):
        Chip(0.0, 1.0, (20, 20))


@pytest.mark.float64_only(reason="double precision slit inversion")
def test_ray(geometry):
    """Fails if a direction cosine becomes a tangent or reflection flips x only."""
    # With a transverse tangent of 3/20, the reflected transverse
    # direction cosine is -3/sqrt(409). Dispersion adds 1/4 on x.
    normal = np.sqrt(1 - 1 / 16 - 9 / 409)
    x, y = 0.25 / normal, -3 / np.sqrt(409) / normal

    chip = geometry.chips[0]
    xy = geometry.slit_to_pixel(chip, 0, 0.0, 0.25, 500.0)
    p, q, area, _ = geometry._inverse(chip, x, y, 500.0)
    np.testing.assert_allclose(xy, [x, y], rtol=0, atol=ulps(16, 1.0))
    # The tangent-to-cosine area ratio is the fourth power of the
    # normal cosine. Reflection and translation preserve cosine area.
    expected = (normal * np.sqrt(409) / 20) ** 4
    np.testing.assert_allclose(
        [p, q, area],
        [0, 0.15, expected],
        atol=ulps(32, 1.0),
        rtol=0,
    )


@pytest.mark.medium(reason="second derivatives in both directions through the wheel")
@pytest.mark.float64_only(reason="angle differences at 1e-5 radians")
def test_wheel(geometry):
    """Fails if the wheel is detached, turns once, or rotates in the wrong sense.

    A plane mirror at normal incidence deflects twice its rotation.
    The finite difference step acts on angles in radians.
    """
    mirror = eqx.tree_at(lambda g: g.groove_density_per_nm, geometry, jnp.asarray(0.0))

    def turn(angles):
        g = eqx.tree_at(lambda g: g.wheel_rad, mirror, angles)
        return jnp.stack(g.slit_to_pixel(g.chips[0], 0, 0.0, 0.0, 500.0))

    expected = [[0.0, 2.0, 0.0, 2.0], [-2.0, 0.0, 0.0, 0.0]]
    np.testing.assert_allclose(
        jax.jacfwd(turn)(geometry.wheel_rad), expected, atol=ulps(16, 2.0), rtol=0
    )

    @eqx.filter_jit
    def rays(g, angles):
        g = eqx.tree_at(lambda a: a.wheel_rad, g, angles)
        return jnp.stack(g.slit_to_pixel(g.chips[0], 0, 0.18, 0.2, 560.0))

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
def test_overlap():
    """Fails if the nearer row hides an offset patch or its boundary jumps.

    Row six belongs to both windows. Column nine belongs only to the
    second. Moving a window across half a pixel must leave at most the
    quadratic tail of its cosine taper at the vanishing edge.
    """

    @eqx.filter_jit
    def frame(shift):
        first, weights, _ = _windows(
            jnp.array([4.25, 8.0]), jnp.array([5.0, 7.0 + shift]), (5, 5)
        )
        return _scatter(jnp.zeros((12, 12)), first, weights)

    for offset in np.linspace(0, 1, 7):
        _, one, _ = _windows(
            jnp.array([3.0 + offset]), jnp.array([4.0 - offset]), (5, 5)
        )
        np.testing.assert_allclose(one.sum(), 16.0, atol=ulps(8, 16.0), rtol=0)
    assert frame(jnp.asarray(0.0))[6, 9] > 0
    step = 1e-4
    assert 0 < frame(jnp.asarray(-0.5 + step))[6, 9] <= (np.pi * step) ** 2
    assert frame(jnp.asarray(-0.5 - step))[6, 9] == 0


@pytest.mark.float64_only(reason="quintic interpolation at the endpoints")
def test_reciprocal():
    """Fails if the reciprocal stencil changes variable or falls back to linear."""
    nodes = 1 / np.linspace(1 / 3000.0, 1 / 5000.0, 7)
    bins = np.linspace(3020.0, 4980.0, 9)
    knots, _, ix, weight = _stencils(nodes, bins)
    values = (3000 / knots) ** 5
    actual = np.einsum("ijk,ik->ij", weight, values)
    np.testing.assert_allclose(
        np.bincount(ix.ravel(), actual.ravel()),
        (3000 / bins) ** 5,
        rtol=0,
        atol=ulps(32, 1.0),
    )
    with pytest.raises(ValueError, match="six"):
        _stencils(nodes[:2], bins)


@pytest.mark.float64_only(reason="sub-electron gain at a deep minimum")
def test_signed_patch():
    """Fails for a lost clip, duplicate pre-window charge, or negative optical loss."""
    account = jnp.array([1.0, 0.9, 0.8, 0.75, 0.75, 0.72, 0.02])

    def finish(gain, book):
        return jax.block_until_ready(
            _finish((jnp.array([0.7 + gain, -gain]),), 1.0, book, 0.001)
        )

    (image,), budget = finish(1e-9, account)
    assert image[1] == 0 and budget["clipped"] == 1e-9
    for gain, book in [
        (1e-6, account),
        (0.0, account.at[4].multiply(2)),
        (0.0, account.at[2].set(0.95)),
    ]:
        with pytest.raises(eqx.EquinoxRuntimeError, match="budget"):
            finish(gain, book)
