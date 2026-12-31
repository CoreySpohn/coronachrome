"""Throughput, signed diffraction, handedness and the camera contract."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField
from optixstuff.spectral import Band
from optixstuff.testing_camera import check_camera
from physicaloptix import SlicerRelay
from scipy.special import erf

from coronachrome import Chip, Sampling, SlicerSpectrograph, TraceGeometry
from coronachrome.slicer import _integrate, _pullback, _stencils

pytestmark = pytest.mark.float64_only(reason="coherent diffraction at a slit")
BAND = Band(4800.0, 4900.0)
GRID = PixelGrid.regular((90, 90), 0.05, "arcsec", center=(0.0, 0.0))
SIGMA = 0.085


def camera(curve=0.0, sign=1.0, samples=4):
    """One arcsec square slices at +/-0.5, reimaged at +/-1 in y."""
    sky = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    origin = np.array([44.5 - sign * 0.04 * 4850.0, 44.5])
    matrix = np.array([[0.0, 1.0], [1.0, 0.0]])
    scale = sign * 1.0e-6
    chip = Chip(
        [
            np.vstack((-origin * scale, matrix * scale)),
            np.vstack((origin, matrix / scale)),
        ],
        0.05,
        GRID.shape,
    )
    incident = (
        np.array(
            [
                [[0, s], [1 + s * curve, 0], [0, 1], [curve / 4, 0], [curve / 1000, 0]]
                for s in (1.0, -1.0)
            ]
        )
        * 2.0e-5
    )
    g = TraceGeometry(
        [[-0.5, 0, 1, 1], [0.5, 0, 1, 1]],
        BAND,
        [0.0] * 4,
        incident,
        [sky, sky],
        [[0.0, 0.0], [0.01, 0.0]],
        4.0e-8,
        -1,
        [16.0, 16.0],
        (chip,),
    )
    zero = np.zeros((2, 2))
    relay = SlicerRelay([[16.0, 16.0]] * 2, zero, zero, zero[..., None], [0.0, 0.0])
    return SlicerSpectrograph(
        g,
        relay,
        Sampling(
            PixelGrid.regular((96, 96), 0.03, "arcsec"),
            (92, 92),
            (60, 60),
            grating_shape=(200, 144),
            pitch_arcsec=(0.03, 0.03),
            deposit=ShortRead(0.29, 64, margin=8),
            read=ShortRead(0.29, (120, 136), margin=8),
            box=(33, 41),
            samples=samples,
            work_bytes=21 << 20,
        ),
    )


def gaussian(grid, nm, *, center=-0.5):
    """A unit Gaussian, centered on the left slice."""
    x, y = grid.coordinates()
    data = jnp.exp(-((x - center) ** 2 + y**2) / (4 * SIGMA**2)) / (
        np.sqrt(2 * np.pi) * SIGMA
    )
    return FocalField(data[None] + 0j, [1.0], 0, grid, 9.0)


@pytest.mark.medium(reason="compile both directions of the shared camera checks")
def test_camera():
    """Fails if phase, status, cutoff, registration, or signed weights are lost."""
    c = camera()
    check_camera(
        c,
        GRID,
        BAND,
        detector=GRID,
        source_arcsec=(-0.5, 0.0),
        width_arcsec=SIGMA,
        trace=lambda nm: 0.05 * np.array([44.5 + 0.04 * (nm - 4850.0), 24.5]),
        step_arcsec=(1.0, 0.0),
        moved_arcsec=(0.0, 2.0),
        refused_nm=4901.0,
    )
    with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match="cycles"):
        camera(samples=2).design()
    with pytest.raises(ValueError, match="beads"):
        c.band_image(None, BandRule.from_band(BAND, order=1), jnp.ones((1, 1)))


@pytest.mark.slow(reason="integrate both camera directions and an independent slit sum")
def test_curved():
    """Fails for missing stretch, a reversed dispersion, second flip or unbooked clip.

    Mirror and grating transmit the Gaussian to one part per million.
    The mixed term changes the magnification with height, the quadratic
    term bends the slit by under 0.001 pixel. Both are included in the
    direct diffraction sum. The windows include more than nine sigma.
    """
    c = camera(0.1)
    reverse = camera(0.1, -1.0)
    bins = np.linspace(4801.7, 4897.8, 7)
    field = eqx.Partial(gaussian, c.cells())

    def render(model, counts):
        (image,), book = model.band_image(field, bins, counts, lines=True)
        return image, book

    counts = jnp.arange(1.0, 8.0)[:, None]
    image, book = render(c, counts)
    wide = replace(c, sampling=replace(c.sampling, work_bytes=256 << 20))
    np.testing.assert_allclose(
        image, render(wide, counts)[0], atol=ulps(256, 1.0), rtol=0
    )
    other, _ = render(reverse, counts)
    np.testing.assert_allclose(
        image, other[::-1, ::-1], atol=1.0e-9 * float(image.max()), rtol=0
    )
    _, push = jax.linearize(lambda flux: render(c, flux)[0], counts)
    weight = jnp.sin(jnp.arange(image.size).reshape(image.shape))
    slopes = jax.linear_transpose(push, counts)(weight)[0]
    np.testing.assert_allclose(
        jnp.vdot(slopes, counts),
        jnp.vdot(weight, image),
        rtol=0,
        atol=ulps(256, float(image.sum())),
    )
    for i, nm in enumerate(bins):
        line = push(jnp.zeros_like(counts).at[i, 0].set(1.0))
        f = arcsec_to_lambda_d(1, nm, 16)
        expected = erf(np.sqrt(2) * np.pi * SIGMA * f) * erf(
            np.sqrt(2) * np.pi * SIGMA * 1.1 * f
        )
        np.testing.assert_allclose(line.sum(), expected, atol=1.0e-6, rtol=0)
        center = np.array(
            [line.sum(0) @ np.arange(90), line.sum(1) @ np.arange(90)]
        ) / float(line.sum())
        np.testing.assert_allclose(
            center, [44.5 + 0.04 * (nm - 4850.0), 24.5], atol=0.001, rtol=0
        )
    assert abs(
        float(sum(book.values()) - 2 * book["clipped"] + image.sum() - counts.sum())
    ) < ulps(1024, 28.0)
    with pytest.raises(eqx.EquinoxRuntimeError, match="unit power"):

        def wrong(nm):
            light = field(nm)
            return eqx.tree_at(lambda f: f.data, light, 0.97 * light.data)

        jax.block_until_ready(c.band_image(wrong, bins[:1], counts[:1], lines=True))
    with pytest.raises(ValueError, match="invalid counts"):
        render(c, -counts)
    np.testing.assert_allclose(book["balance"], 0.0, atol=1.0e-6, rtol=0)
    q, w = gauss_legendre_rule(-0.5, 0.5, 7)

    def direct(c, nm, light):
        g = c.geometry
        x, y = jnp.meshgrid(44 + q, 24 + q)
        p, r, area, _ = g._inverse(g.chips[0], x, y, nm)
        slit, nodes, (a, b, stretch) = c._prepare(light.data, nm)
        f = arcsec_to_lambda_d(1, nm, 16.0)

        def at(u, v):
            return (
                slit[:, 0]
                * nodes[2]
                * stretch
                * f**2
                * jnp.sinc(f * (u - a))
                * jnp.sinc(f * (v - b))
            ).sum()

        wave = jax.vmap(jax.vmap(at))(p, r)
        return w @ (abs(wave) ** 2 * area) @ w

    at = jnp.asarray(bins[3])
    exact = eqx.filter_jit(direct)(c, at, field(at))
    got = push(jnp.zeros_like(counts).at[3, 0].set(1.0))
    np.testing.assert_allclose(got[24, 44], exact, rtol=1.0e-6)
    density = c.disperse(field(at), at, GRID)
    # Native samples and integrated pixels have the same total on this grid.
    np.testing.assert_allclose(
        (density.data * GRID.pixel_area).sum(), got.sum(), rtol=1.0e-6
    )


@pytest.mark.medium(
    reason="trace a full field twice and exercise the compiled refusal paths"
)
def test_live_field():
    """Fails if a changing source recompiles or a second chip silently takes a slice."""
    c = camera()
    bins = np.array([4850.0])
    plan = c.plan(bins)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def draw(m, center):
        field = eqx.Partial(gaussian, m.cells(), center=center)
        return m.band_image(field, bins, jnp.ones((1, 1)), lines=True, plan=plan)[0][0]

    first = draw(c, jnp.asarray(-0.5))
    second = draw(c, jnp.asarray(0.5))
    assert first[:45].sum() > second[:45].sum()
    # Magnification moves the center onto the left edge. The finite
    # mirror also loses some of the half Gaussian that enters the slit.
    scaled = eqx.tree_at(
        lambda m: m.geometry.image_scale.factors, c, jnp.array([1.25, 1.0])
    )
    assert 0.25 < draw(scaled, jnp.asarray(-0.8)).sum() < 0.5
    duplicated = eqx.tree_at(lambda m: m.geometry.chips, c, c.geometry.chips * 2)
    light = gaussian(c.cells(), bins[0])
    with pytest.raises(ValueError, match="chip"):
        duplicated.disperse(light, bins[0], GRID)
    with pytest.raises(ValueError, match="chip"):
        duplicated.check_detector(GRID)
    with pytest.raises(ValueError, match="chip"):
        duplicated.on(-1)
    other = camera(sign=-1.0)
    pair = eqx.tree_at(
        lambda m: m.geometry.chips, c, c.geometry.chips + other.geometry.chips
    )
    for i, single in enumerate((c, other)):
        got = pair.on(i).disperse(light, bins[0], GRID)
        np.testing.assert_array_equal(
            got.data, single.disperse(light, bins[0], GRID).data
        )
    for model, why in [
        (duplicated, "two chips"),
        (
            replace(
                c,
                sampling=replace(
                    c.sampling, read=ShortRead(0.1, c.sampling.read.count)
                ),
            ),
            "read cutoff",
        ),
    ]:
        with pytest.raises(eqx.EquinoxRuntimeError, match=why):
            jax.block_until_ready(
                model.band_image(
                    eqx.Partial(gaussian, c.cells()), bins, jnp.ones((1, 1)), lines=True
                )
            )


@pytest.mark.slow(reason="compile both derivatives of several overlapping stencils")
def test_rolling_slopes():
    """Fails if a shared color loses a row or detector motion misses the projection.

    Compare the transpose with an independent forward derivative. The
    asymmetric spacing leaves empty rows and pads the last group.
    A translation changes both polynomials of the camera independently
    of the grating wheel.
    """
    c = camera(0.1)
    nm = np.r_[np.linspace(4801.0, 4803.0, 13), 4830.0, 4870.0, 4896.0, 4898.0]
    stencil = _stencils(np.linspace(4801.0, 4898.0, 10), nm)
    flux = jnp.arange(1.0, len(nm) + 1.0)[:, None]
    params = (
        jnp.asarray(-0.43),
        c.geometry.wheel_rad,
        jnp.array([80.0, -80.0]),
        jnp.asarray(0.0),
    )
    direction = (
        jnp.asarray(0.01),
        jnp.array([2.0, 1.0, -3.0, 0.5]) * 1e-7,
        jnp.array([-4.0, 1.0]),
        jnp.asarray(0.125),
    )
    adj = (jnp.sin(jnp.arange(90**2).reshape(90, 90)),)

    def build(p):
        x, wheel, piston, shift_px = p
        coeff = c.geometry.chips[0].camera_coefficients
        coeff = coeff.at[0, 0, 0].add(-1e-6 * shift_px).at[1, 0, 0].add(shift_px)
        model = eqx.tree_at(
            lambda m: (
                m.geometry.wheel_rad,
                m.relay.slice_piston_nm,
                m.geometry.chips[0].camera_coefficients,
            ),
            c,
            (wheel, piston, coeff),
        )
        return model, eqx.Partial(gaussian, model.cells(), center=x)

    def render(p, counts):
        model, field = build(p)
        return _integrate(model, (0,), field, counts, *stencil)[0][0]

    slopes, df = _pullback(build, params, (0,), flux, stencil, adj)
    change = jnp.cos(flux)
    _, tangent = jax.jvp(render, (params, flux), (direction, change))
    expected = jnp.vdot(adj[0], tangent)
    got = sum(jax.tree.leaves(jax.tree.map(jnp.vdot, slopes, direction))) + jnp.vdot(
        change, df
    )
    np.testing.assert_allclose(
        got, expected, rtol=0, atol=ulps(4096, float(abs(tangent).sum()))
    )
