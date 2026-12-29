"""Disjoint apertures, pixel coordinates and coherent spectral integration."""

from dataclasses import replace
from itertools import combinations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import two_pi
from hwoutils.leaves import canonical
from hwoutils.precision import PrecisionError
from hwoutils.status import SOURCE_LEFT_OUT
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField
from optixstuff.spectral import Band
from physicaloptix import SlicerRelay
from reference_spectrograph import LinearGratingGeometry, ReferenceTrain, Spectrograph

from coronachrome import ImageSlicer, Openings

pytestmark = pytest.mark.float64_only(reason="coherent camera uses FocalField")


@pytest.fixture(scope="module")
def setup():
    """Five turned facets, reordered spectra and two waves of different phase."""
    i = np.arange(-2, 3)
    grid = PixelGrid.regular((96, 104), 0.04, "arcsec")
    facets = Openings(
        np.stack([0.16 * i, i * 0], -1), [[0.13, 0.52]] * 5, (52, 32), 0.02 * i
    )
    relay = SlicerRelay(
        [[1.12, 1.39]] * 5,
        [[0.055, -0.04]] * 5,
        [[0.13, 0.02]] * 5,
        (1.35, 1.03),
        [[-8, 0, 27], [22, 4, 13]],
        np.arange(30).reshape(5, 2, 3) ** 2 / 8,
        129.0 * i,
    )
    g = LinearGratingGeometry(1000.0, 2.0, 0.05, 0.1, 0.1, 0.25)
    slits = Openings(
        np.column_stack((i * 0.012, 0.6 * i))[[0, 3, 2, 1, 4]],
        [[0.18, 0.55]] * 5,
        (36, 30),
    )
    camera = Spectrograph(
        Band(990, 1010), ReferenceTrain(ImageSlicer(facets, grid), relay, slits, g)
    )
    x, y = grid.coordinates()
    field = FocalField(
        jnp.stack([jnp.exp(3j * x + 4j * y), jnp.exp(7j * y)]),
        [1.0, 0.37],
        0,
        grid,
        3.0,
    )
    return camera, field, PixelGrid.regular((9, 11), 0.1, "arcsec")


def test_geometry_and_gaps(setup):
    """Fails if rotated facets miss a plane wave integral by over 1 ppm."""
    camera, field, grid = setup
    t = camera.train
    g = t.geometry
    x, y = g.forward(0.025, 0.3, 1004.0)
    u, v, area = g.inverse(x, y, 1004.0)
    np.testing.assert_allclose(
        [x, y, u, v, area], [3.05, 3, 0.025, 0.3, 0.5], atol=ulps(32, 3.0), rtol=0
    )
    nm = g.wavelength(x, y, u)
    np.testing.assert_allclose(nm, 1004.0, atol=ulps(32, 1004.0), rtol=0)
    facets = t.slicer.facets
    with pytest.raises(ValueError, match="overlap"):
        replace(facets, size_arcsec=facets.size_arcsec.at[:, 0].set(0.2))
    with pytest.raises(ValueError, match="overlap"):
        replace(t.slits, centers_arcsec=jnp.zeros((5, 2)))
    distant = replace(
        t.slits, centers_arcsec=t.slits.centers_arcsec.at[:, 0].add(2.0**55)
    )
    with pytest.raises(ValueError, match="recenter"):
        distant.nodes(jnp.ones((5, 2)))
    with pytest.raises(ValueError, match="quadrature"):
        t.slits.nodes(jnp.full((5, 2), 100.0))
    cut, (_, _, root) = eqx.filter_jit(ImageSlicer.cut)(
        t.slicer, field.data, jnp.ones((5, 2))
    )
    angle = np.asarray(facets.angle_rad)
    c, s = np.cos(angle), np.sin(angle)
    across = np.sinc(0.13 * (3 * c + 4 * s) / two_pi)
    along = np.sinc(0.52 * (4 * c - 3 * s) / two_pi)
    center = np.exp(3j * np.asarray(facets.centers_arcsec[:, 0]))
    actual = (cut[:, 0] * root).sum(axis=(1, 2)) / (0.13 * 0.52)
    np.testing.assert_allclose(actual, center * across * along, atol=1e-6, rtol=0)

    r = t.relay
    moved = replace(
        r, strip_nm=r.strip_nm.at[:, 0].add(r.path_nm[:, None]), path_nm=jnp.zeros(5)
    )
    gap = camera.largest_gap_nm(nm)
    np.testing.assert_allclose(
        replace(t, relay=moved).largest_gap_nm(nm), gap, atol=ulps(32, gap), rtol=0
    )
    with pytest.raises(PrecisionError):
        canonical(camera, precision="float32").disperse(field, nm, grid)


@pytest.mark.medium(reason="pair expansions and a traced optical fit")
def test_pairs_and_new_wavefront(setup):
    """Fails if changing wavefront or delay breaks one program and the pair identity."""
    camera, field, grid = setup
    nm = jnp.asarray(1001.0)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def forward(camera, field, nm, grid):
        return camera.disperse(field, nm, grid).data

    t = camera.train
    pairs = tuple(combinations(range(5), 2))
    waves = eqx.filter_jit(ReferenceTrain.waves)(
        t, eqx.filter_jit(ReferenceTrain.prepare)(t, field.data, nm), nm, grid
    )
    own = jnp.einsum("c,scyx->yx", field.weights, abs(waves) ** 2)
    i, j = np.asarray(pairs).T
    cross = 2 * jnp.einsum("c,pcyx,pcyx->pyx", field.weights, waves[i].conj(), waves[j])
    tolerance = ulps(256, float(own.max()))
    direct = forward(camera, field, nm, grid)
    moved = eqx.tree_at(lambda c: c.train.relay.path_nm, camera, t.relay.path_nm * -1.8)
    for model in (camera, moved):
        phase = model.train.relay.phase(nm)
        np.testing.assert_allclose(
            own + jnp.einsum("p,pyx->yx", phase[i].conj() * phase[j], cross).real,
            forward(model, field, nm, grid),
            atol=tolerance,
            rtol=0,
        )
    changed = eqx.tree_at(
        lambda c: c.train.relay.common_nm, camera, t.relay.common_nm * 3
    )
    assert np.max(abs(forward(changed, field, nm, grid) - direct)) > tolerance
    rotated = replace(field, data=field.data.at[0].multiply(1j))
    np.testing.assert_allclose(
        forward(camera, rotated, nm, grid), direct, atol=tolerance, rtol=0
    )
    marked = replace(field, status=SOURCE_LEFT_OUT)
    assert np.all(
        eqx.filter_jit(Spectrograph.disperse)(camera, marked, nm, grid).status
        == SOURCE_LEFT_OUT
    )
    # A fit bypasses construction. It must never duplicate an input or output.
    for selector in (
        lambda c: c.train.slits.centers_arcsec,
        lambda c: c.train.slicer.facets.centers_arcsec,
    ):
        bad = eqx.tree_at(selector, camera, jnp.zeros((5, 2)))
        with pytest.raises(eqx.EquinoxRuntimeError, match="overlap"):
            forward(bad, field, nm, grid).block_until_ready()


@pytest.mark.medium(reason="reverse derivatives with moving apertures")
def test_slopes(setup):
    """Fails if a relay or a moving aperture loses a derivative."""
    camera, field, grid = setup

    def sample(delta, camera, field, grid):
        def parameters(c):
            t = c.train
            f, r = t.slicer.facets, t.relay
            return (
                f.size_arcsec,
                f.angle_rad,
                r.stop_m,
                r.path_nm,
                r.common_nm,
                r.strip_nm,
                t.geometry.wheel_px,
                r.stop_center_m,
                r.walk_m,
                t.slits.size_arcsec,
            )

        size, angle, stop, path, common, strip, wheel, offset, walk, slit = parameters(
            camera
        )
        changes = (
            size.at[2, 0].add(0.1 * delta[0]),
            angle.at[2].add(delta[1]),
            stop.at[2, 0].add(delta[2]),
            path.at[2].add(100 * delta[3]) + 100 * delta[10],
            common.at[0, 1].add(100 * delta[4]),
            strip.at[2, 1, 2].add(100 * delta[5]),
            wheel + delta[6],
            offset.at[2, 0].add(delta[7]),
            walk.at[2, 0].add(delta[8]),
            slit.at[2, 0].add(0.1 * delta[9]),
        )
        model = eqx.tree_at(parameters, camera, changes)
        return model.disperse(field, 1001.0, grid).data[5, 6]

    slope = eqx.filter_jit(jax.grad(sample))(jnp.zeros(11), camera, field, grid)
    evaluate = eqx.filter_jit(sample)
    assert np.all(abs(slope[:-1]) > 1e-8) and abs(slope[-1]) < 1e-9
    for step in (2e-5, 1e-5):
        differences = np.array(
            [
                (evaluate(d, camera, field, grid) - evaluate(-d, camera, field, grid))
                / (2 * step)
                for d in np.eye(11) * step
            ]
        )
        np.testing.assert_allclose(slope, differences, rtol=1e-5, atol=1e-8)


@pytest.mark.medium(reason="compare a mosaic and two chip views")
def test_footprint(setup):
    """Fails if a flipped chip disagrees with its part of a mosaic."""
    camera, field, _ = setup
    whole = PixelGrid.regular((36, 32), 0.1, "arcsec")
    left = replace(whole, shape=(36, 15))
    right = replace(left, basis=((-0.1, 0.0), (0.0, 0.1)))
    camera.check_detector(whole)
    with pytest.raises(ValueError, match="outside"):
        camera.check_detector(left)
    direct = eqx.filter_jit(Spectrograph.disperse)
    both = direct(camera, field, 1000.0, whole)
    for chip, expected in (
        (left, both.data[:, :15]),
        (right, both.data[:, ::-1][:, :15]),
    ):
        image = direct(camera, field, 1000.0, chip)
        np.testing.assert_allclose(
            image.data, expected, atol=ulps(128, float(both.data.max())), rtol=0
        )


@pytest.mark.medium(reason="integrate a complex table and an independent fine sum")
def test_band(setup):
    """Fails if interpolation blurs the phase or a single-channel feature."""
    camera, field, grid = setup
    camera = eqx.tree_at(
        lambda c: c.train.relay.path_nm, camera, jnp.arange(5) * 35000.0
    )
    field = replace(field, weights=jnp.ones(2))
    nodes = np.arange(990.25, 1010.0, 0.5)
    rule = BandRule(nodes, np.full(len(nodes), 0.5), camera.band)
    flux = jnp.ones((len(nodes), 2)).at[13, 1].set(10.0)

    @eqx.filter_jit
    def table(camera, field, rule, flux, grid):
        return camera.band_image(lambda nm: field, rule, flux, grid, 3)

    actual = table(camera, field, rule, flux, grid)
    direct = eqx.filter_jit(Spectrograph.disperse)
    expected = sum(
        direct(
            camera, eqx.tree_at(lambda f: f.weights, field, f), jnp.asarray(nm), grid
        ).data
        * 0.5
        for f, nm in zip(flux, nodes, strict=True)
    )
    np.testing.assert_allclose(
        actual.data, expected, atol=1e-9 * float(expected.max()), rtol=0
    )
    with pytest.raises(ValueError, match="exceeds"):
        camera.train.check_power(jnp.ones((5, 2, 3, 4)), jnp.ones(2))
