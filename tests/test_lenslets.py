"""The lenslet spectrograph against the camera contract, closed forms and a slow sum."""

import math
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import PIXEL_UNKNOWN
from jax.scipy.special import erf
from optixstuff.grids import PixelGrid
from optixstuff.light import FocalField
from optixstuff.spectral import Band
from optixstuff.testing_camera import check_camera

from coronachrome.lenslets import LensletSpectrograph
from coronachrome.places import SpotPlaces
from coronachrome.spots import MeasuredSpots, RoundSpots

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")
BAND = Band(600.0, 720.0)
SIGMA_PX = 2 / (2 * math.sqrt(2 * math.log(2)))
"""Two pixels at half the height, as in the published design of CRISPY."""
LENSLETS = LensletSpectrograph(
    BAND,
    16,
    pitch_arcsec=0.01,
    angle_rad=math.atan(0.5),
    places=SpotPlaces.straight(
        174 / 13, np.array([10.0, 1300.0, 150.0]) / 13, 660.0, shift_px=(2.3, -1.5)
    ),
    spots=RoundSpots(SIGMA_PX, 660.0),
)
PIXEL = LENSLETS.pixel_arcsec


def gaussians(sigmas, step=0.25, half=28):
    """Templates of round Gaussians, one for each width in pixels."""
    away = (np.arange(2 * half + 1) - half) * step
    square = np.add.outer(away**2, away**2)
    return np.stack([np.exp(-square / (2 * s**2)) for s in sigmas])


@pytest.mark.medium(reason="the shared test compiles the camera 40 times, 14 s")
@pytest.mark.parametrize("kind", ["round spots", "measured spots, tilted and curved"])
def test_the_spectrograph_keeps_the_contract(kind):
    """Fails if it loses light, or a step or a wavelength lands at a wrong place."""
    camera, tilt = LENSLETS, (0.0, 0.0)
    if kind != "round spots":
        nm, tilt = np.linspace(600, 720, 4), (9.0, -40.0)
        table = gaussians(SIGMA_PX * nm / 660)[:, None, None]
        bend = LENSLETS.places.bend_px.at[1, 1:, 0, 0].set(jnp.array(tilt))
        camera = replace(
            LENSLETS,
            places=replace(LENSLETS.places, bend_px=bend),
            spots=MeasuredSpots(table, 0.25, nm, finest=0.9),
        )
    source = np.array([0.003, -0.004])

    def trace(nm):
        u = math.log(nm / 660)
        along = 150 / 13 * u**2 + 100 * u + 10 / 13 + 2.3
        return source + PIXEL * np.array([along, -1.5 + tilt[0] * u + tilt[1] * u**2])

    c, s = math.cos(math.atan(0.5)), math.sin(math.atan(0.5))
    step = 0.01 * np.array([2 * c - s, 2 * s + c])
    check_camera(
        camera,
        PixelGrid.regular((400, 460), PIXEL / 2, "arcsec"),
        BAND,
        detector=PixelGrid.regular((290, 310), PIXEL, "arcsec"),
        source_arcsec=source,
        width_arcsec=0.0145,
        trace=trace,
        step_arcsec=step,
        moved_arcsec=step,
        refused_nm=599.0,
        reading_rtol=1e-3,
    )


@vv.case("lenslet-collection", "code-verification")
def test_the_light_of_each_lenslet():
    """A spot and a fringe over turned squares, against integrals with 20 by 20 points.

    Fails if a lenslet reads the wrong square, also one that is turned the other way, if
    the samples do not reach around the corners of the array, which lie nearly farthest
    out at this angle, or if the reading between the samples is worse than 3e-5 of the
    brightest lenslet. The fringe has the highest frequency that two samples allow, and
    lies along the lenslets, where three points per side are off by 6e-4 of the mean.
    """
    # The spectra of a wide band would meet at this angle. At 45 degrees a square that
    # is turned the other way is the same one.
    narrow, angle = Band(655.0, 665.0), math.radians(40.0)
    lenslets = replace(LENSLETS, angle_rad=angle, band=narrow)
    cells = lenslets.cells()
    width, at = 0.014, (0.006, 0.011)
    c, s = math.cos(angle), math.sin(angle)

    def spot(x, y):
        away = ((x - at[0]) ** 2 + (y - at[1]) ** 2) / width**2
        return np.exp(-away / 2) / (2 * np.pi * width**2)

    def fringe(x, y):
        return 1 - np.sin(2 * np.pi * (c * x + s * y) / 0.02)

    points, shares = np.polynomial.legendre.leggauss(20)
    for density in (spot, fringe):
        x, y = map(np.asarray, cells.coordinates())
        words = jnp.zeros(cells.shape, jnp.int32)
        fluxes, words = lenslets.collect(jnp.asarray(density(x, y)), words)
        due = np.zeros((16, 16))
        for j, i in np.ndindex(16, 16):
            u = i - 7.5 + points[:, None] / 2
            v = j - 7.5 + points[None, :] / 2
            here = density(0.01 * (c * u - s * v), 0.01 * (s * u + c * v))
            due[j, i] = 0.01**2 / 4 * shares @ here @ shares
        np.testing.assert_allclose(fluxes, due, atol=3e-5 * due.max())
        assert not np.any(words)


@vv.case("lenslet-spots", "code-verification")
def test_the_frame_is_the_sum_of_its_spots():
    """One wavelength in each pixel against integrals of Gaussians, spot by spot.

    Fails if a spot has another width or lies beside its bent place, if a lenslet passes
    its share twice, or if a spot beyond an edge comes back on the other side. The
    detector cuts through the array.
    """
    rng = np.random.default_rng(0)
    bend = np.zeros((2, 3, 3, 3))
    bend[:, :, :1, :1] = LENSLETS.places.bend_px
    bend[:, 1, 1, 0], bend[:, 0, 0, 2] = (0.8, -0.5), (0.02, -0.04)
    share = rng.uniform(0.5, 1.0, (16, 16))
    camera = replace(
        LENSLETS, places=replace(LENSLETS.places, bend_px=bend), share=share
    )
    cells = camera.cells()
    data = jnp.zeros(cells.shape).at[4:-4, 4:-4].set(1.0)
    data = data * (1 + 0.3 * jnp.sin(jnp.arange(cells.shape[1]) / 3))
    light = FocalField(jnp.sqrt(data[None]) + 0j, [1.0], 0, cells, 0.24 / cells.step)
    grid = replace(PixelGrid.regular((90, 70), PIXEL, "arcsec"), center_x=10.0)
    fine = grid.refined(8)
    image = camera.disperse(light, 690.0, fine)
    pixels = np.asarray(image.data).reshape(90, 8, 70, 8).sum((1, 3))
    fluxes, _ = camera.collect(data, light.status)
    c, s = math.cos(math.atan(0.5)), math.sin(math.atan(0.5))
    j, i = np.indices((16, 16)) - 7.5
    x, y = c * i - s * j, s * i + c * j
    u = math.log(690 / 660)
    way = 10 / 13 + 100 * u + 150 / 13 * u**2 + 2.3
    x, y = (
        PIXEL * (174 / 13 * x + way + 0.8 * u * x + 0.02 * y**2),
        PIXEL * (174 / 13 * y - 1.5 - 0.5 * u * x - 0.04 * y**2),
    )
    sigma = math.sqrt(2) * SIGMA_PX * 690 / 660 * PIXEL

    def part(center, at):
        away = at[:, None] - np.ravel(center)
        half = PIXEL / 2
        return (erf((away + half) / sigma) - erf((away - half) / sigma)) / 2

    to_x, to_y = grid.regular_axes()
    light = np.ravel(fluxes * share)
    due = np.einsum("l,yl,xl->yx", light, part(y, to_y), part(x, to_x))
    np.testing.assert_allclose(pixels * fine.pixel_area, due, atol=2e-3 * due.max())


def places(dispersion_px, pitch_px=174 / 13):
    """Straight spectra behind the array."""
    return SpotPlaces.straight(pitch_px, dispersion_px, 660.0)


@pytest.mark.parametrize(
    ("wrong", "words"),
    [
        (dict(n_lenslets=0), "n_lenslets"),
        (dict(share=np.ones(16)), "share is one number"),
        (dict(share=-1.0), "not negative"),
        # Without a way, with an end that turns back at 660 nm, and without a number.
        (dict(places=places((0.0, 0.0))), "stop or turn back"),
        (dict(places=places((0.0, 0.0, 40.0))), "stop or turn back"),
        (dict(places=places((math.nan, 100.0))), "stop or turn back"),
        # On one row the next spectrum starts 29.93 pixels away. This one is 28.05 long,
        # and its last spot 2.18 wide. An array that is not turned has it at 13.4.
        (dict(places=places((0.0, 153.85))), "within 1.88 pixels"),
        (dict(angle_rad=0.0), "within 0.00 pixels"),
        # Spectra 3.5 pixels apart, whose spots are 2 pixels wide at one end and 4 at
        # the other.
        (
            dict(
                places=places((0.0, 145.0)),
                spots=MeasuredSpots(
                    gaussians([0.85, 1.7])[:, None, None], 0.25, [600.0, 720.0]
                ),
            ),
            "a spot is 4.00 pixels wide",
        ),
    ],
)
def test_a_design_without_sense_is_refused(wrong, words):
    """Fails if a size of zero, a fold or two spectra in one place make a camera."""
    replace(LENSLETS, places=places((0.0, 151.5)))
    with pytest.raises(ValueError, match=words):
        replace(LENSLETS, **wrong)


def test_two_live_lenslets_in_a_large_array_are_compared():
    """Fails if spectra that are 6 pixels long and 4 apart are missed between others."""
    share = np.zeros((25, 25))
    share[23, :2] = 1.0
    places = SpotPlaces.straight(4.0, (0.0, 100.0), 660.0)
    with pytest.raises(ValueError, match="two spectra"):
        LensletSpectrograph(
            Band(640.0, 680.0), 25, 0.1, 0.0, places, RoundSpots(1.0, 660.0), share
        )


def test_a_detector_of_another_scale_is_refused():
    """Fails if spectra that are 10 percent too long go through without a word.

    Or if a detector does that holds the middle of each spot and cuts the outer ones.
    """
    LENSLETS.check_detector(PixelGrid.regular((290, 310), PIXEL, "arcsec"))
    for wrong in (0.5, 1.1, 1.001):
        grid = PixelGrid.regular((900, 900), wrong * PIXEL, "arcsec")
        with pytest.raises(ValueError, match=r"pixel_scale_arcsec=spectrograph\."):
            LENSLETS.check_detector(grid)
    ends = [LENSLETS.spot_centers(nm) for nm in (600.0, 720.0)]
    columns, rows = 2 * np.ceil(np.abs(ends).max((0, 2, 3)) / PIXEL).astype(int) + 1
    with pytest.raises(ValueError, match="entrances end"):
        LENSLETS.check_detector(PixelGrid.regular((rows, columns), PIXEL, "arcsec"))


def test_collection_keeps_missing_light_local():
    """Fails if one missing sample spoils a distant lenslet, within the 3e-5 floor."""
    cells = LENSLETS.cells()
    sky = jnp.ones(cells.shape)
    mid = cells.shape[0] // 2
    flux, words = LENSLETS.collect(
        sky.at[mid, mid].set(jnp.nan), jnp.zeros(cells.shape, jnp.int32)
    )
    assert words[8, 8] != 0 and words[0, 0] == 0
    np.testing.assert_allclose(flux[0, 0] / LENSLETS.pitch_arcsec**2, 1.0, atol=3e-5)


def test_a_lenslet_that_passes_nothing_may_lie_anywhere():
    """Fails if an array larger than its detector is refused, or its dark part marked.

    CRISPY has 108 by 108 lenslets on a detector that holds half of their spectra.
    """
    grid = PixelGrid.regular((150, 160), PIXEL, "arcsec")
    with pytest.raises(ValueError, match="entrances end"):
        LENSLETS.check_detector(grid)
    x, y = np.abs([LENSLETS.spot_centers(nm) for nm in (600.0, 660.0, 720.0)]).max(0)
    live = (x < 74 * PIXEL) & (y < 69 * PIXEL)
    assert 20 < live.sum() < 200
    camera = replace(LENSLETS, share=live.astype(float))
    camera.check_detector(grid)
    marked = jnp.where(live, 0, PIXEL_UNKNOWN)
    image = camera.spread(jnp.ones((16, 16)), marked, 660.0, grid)
    assert not np.any(image.status)
    np.testing.assert_allclose(
        image.data.sum() * grid.pixel_area, live.sum(), rtol=0.01
    )


def test_the_calibration_has_derivatives():
    """Fails if the array, the places, the shares or the templates cannot be freed."""
    table = gaussians([0.8, 0.9], 0.3, 14)[:, None, None]
    camera = replace(
        LENSLETS,
        share=np.linspace(0.5, 1.0, 256).reshape(16, 16),
        spots=MeasuredSpots(table, 0.3, [600.0, 720.0]),
    )
    grid = PixelGrid.regular((120, 140), PIXEL / 2, "arcsec")
    cells = camera.cells()
    x, y = cells.coordinates()
    data = jnp.exp(-(x**2 + y**2) / (2 * 0.014**2))
    light = FocalField(jnp.sqrt(data[None]) + 0j, [1.0], 0, cells, 0.24 / cells.step)
    free = [
        lambda c: c.angle_rad,
        lambda c: c.places.shift_px,
        lambda c: c.places.turn_rad,
        lambda c: c.places.bend_px,
        lambda c: c.share,
        lambda c: c.spots.templates,
    ]

    def frame(step, way):
        moved = eqx.tree_at(
            lambda c: [pick(c) for pick in free],
            camera,
            [pick(camera) + step * move for pick, move in zip(free, way, strict=True)],
        )
        return moved.disperse(light, 700.0, grid).data

    rng = np.random.default_rng(0)
    sizes = 1e-2, 1.0, 1e-2, 1.0, 0.1, 0.1
    for k, pick in enumerate(free):
        way = [jnp.zeros(p(camera).shape) for p in free]
        way[k] = sizes[k] * jnp.asarray(rng.normal(size=pick(camera).shape))
        slope = jax.jvp(lambda s, way=way: frame(s, way), (0.0,), (1.0,))[1]
        step = 1e-4
        difference = (frame(step, way) - frame(-step, way)) / (2 * step)
        peak = float(jnp.max(jnp.abs(difference)))
        assert peak > 0
        np.testing.assert_allclose(slope, difference, atol=1e-6 * peak)


@vv.case("lenslet-collection", "code-verification")
def test_a_lenslet_covering_two_periods():
    """Fails if a wide lenslet aliases a fringe into the mean (3e-5 as above)."""
    camera = replace(
        LENSLETS, n_lenslets=3, samples=8, angle_rad=0.0, band=Band(655.0, 665.0)
    )
    cells = camera.cells()
    x, _ = cells.coordinates()
    sky = 1 + jnp.cos(4 * jnp.pi * x / camera.pitch_arcsec)
    flux, _ = camera.collect(sky, jnp.zeros(cells.shape, jnp.int32))
    np.testing.assert_allclose(flux / camera.pitch_arcsec**2, 1.0, atol=3e-5)
