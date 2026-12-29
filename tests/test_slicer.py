"""Two separated slits whose diffraction patterns meet on the chip."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from physicaloptix import SlicerRelay

from coronachrome import GratingGeometry, SlicerTrain, slicer_image

pytestmark = pytest.mark.float64_only(reason="phase-sensitive slit diffraction")


@pytest.fixture(scope="module")
def train():
    """Parallel slits eight pixels apart."""
    plane = [[0, 0], [1, 0], [0, 1]]
    forward = [[0, 7], [100, 0], [0, 100]]
    inverse = [[0, -0.07], [0.01, 0], [0, 0.01]]
    g = GratingGeometry(
        [[-0.1, 0, 0.2, 0.6], [0.1, 0, 0.2, 0.6]],
        [450.0, 550.0],
        [0.0] * 4,
        [[[0, y], [0.02, 0], [0, 0.06], [0, 0], [0, 0]] for y in [-0.04, 0.04]],
        [inverse, forward],
        [plane, plane],
        [[0, 0]],
        0.0005,
        chip_shape=(16, 48),
    )
    zero = np.zeros((2, 2))
    relay = SlicerRelay(
        np.ones((2, 2)), zero, zero, (1.0, 1.0), zero, np.zeros((2, 2, 2)), [0.0, 120.0]
    )
    sky = PixelGrid.regular((72, 72), 0.04, "arcsec")
    return SlicerTrain.from_calibration(g, relay, sky, (56, 40), (48, 40))


def entrance(train):
    """Independent plane waves with perpendicular slopes."""
    x, y = train.cells().coordinates()
    return jnp.stack([jnp.exp(4j * x), jnp.exp(-1j * y)])


@pytest.mark.medium(reason="compile spectral integration and its transpose")
def test_lines(train):
    """Fails if a line is smoothed, points interfere or a bin loses its slope."""
    nodes = np.linspace(490.0, 510.0, 7)
    bins = np.array([490.0, 497.15, 500.0, 509.95, 510.0])
    light = entrance(train)

    def render(f):
        return slicer_image(train, lambda nm: light, nodes, bins, f, box=(11, 9))[0]

    counts = jnp.arange(10.0).reshape(5, 2)
    image, push = jax.linearize(render, counts)
    pull = jax.linear_transpose(push, counts)
    weight = jnp.sin(jnp.arange(image.size).reshape(image.shape))
    slopes = pull(weight)[0]
    np.testing.assert_allclose(
        jnp.vdot(slopes, counts),
        jnp.vdot(weight, image),
        rtol=0,
        atol=ulps(256, float(image.sum())),
    )
    for i in range(len(bins)):
        one = push(jnp.zeros_like(counts).at[i, 1].set(1))
        assert float(one.sum()) > 0
        np.testing.assert_allclose(
            slopes[i, 1],
            jnp.vdot(weight, one),
            rtol=0,
            atol=ulps(256, float(one.sum())),
        )
    with pytest.raises(ValueError, match="invalid photon"):
        render(-counts)


@pytest.mark.slow(
    reason="directly sum both complete slits at each pixel quadrature point"
)
def test_cross_terms(train):
    """Fails if overlapping beams add as powers or either pixel area is missing.

    Integrate a pixel between the two traces and a core pixel to one
    part per million of the peak of the patch, including interpolation.
    """
    light = entrance(train)[:1]
    nm = jnp.asarray(500.0)
    q, w = gauss_legendre_rule(-0.5, 0.5, 9)

    @eqx.filter_jit
    def direct(t, wave, data):
        x = 26 + np.tile(q, len(q))
        y = jnp.array([[3], [7]]) + np.repeat(q, len(q))
        p, r, area = t.geometry.inverse(x, y, wave)
        nodes = t._nodes(wave)
        centers = t.slits.centers_arcsec
        fields = t.relay.diffract(
            t.prepare(data, wave),
            nodes,
            centers,
            p,
            r,
            wave,
            registration=t.geometry.registration(nodes, centers),
        )[:, 0]
        total = jnp.einsum("s,sij->ij", t.relay.phase(wave), fields)
        weight = area * np.outer(w, w).ravel() * t.geometry.pixel_arcsec**2
        return (abs(total) ** 2 * weight).sum(1), (abs(fields) ** 2 * weight).sum(
            (0, 2)
        )

    expected, powers = direct(train, nm, light)
    actual, _ = slicer_image(
        train,
        lambda nm: light,
        np.linspace(492.0, 508.0, 6),
        np.array([500.0]),
        jnp.ones((1, 1)),
        box=(11, 9),
    )
    tol = 1e-6 * float(actual.max())
    assert abs(expected[1] - powers[1]) > tol
    np.testing.assert_allclose(
        actual[jnp.array([3, 7]), 26], expected, atol=tol, rtol=0
    )
