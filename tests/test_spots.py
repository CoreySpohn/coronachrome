"""The shapes of the spots against an Airy pattern and against centers of light."""

import math

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from optixstuff.grids import PixelGrid
from optixstuff.psflet_pack import PsfletPack
from optixstuff.spectral import Band
from scipy.special import j1

from coronachrome.lenslets import LensletSpectrograph
from coronachrome.places import SpotPlaces, lattice
from coronachrome.spots import MeasuredSpots

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")
BAND = Band(600.0, 720.0)


def camera_of(spots, n=1, pitch=12.0, **more):
    """A spectrograph with straight spectra and these spots."""
    places = SpotPlaces.straight(pitch, (0.0, 20.0), 660.0, **more)
    return LensletSpectrograph(BAND, n, 0.01, 0.2, places, spots)


def airy_light(x, y, wide, finest):
    """Return the light of an Airy pattern in squares about (x, y), and its density.

    The transform of the pattern is the overlap of two disks, and that of a square a
    product of two sincs. Their product is integrated over the disk of ``finest``.
    """
    points, shares = np.polynomial.legendre.leggauss(80)
    s, angle = (points + 1) / 2, 2 * math.pi * np.arange(200) / 200
    weight = np.multiply.outer(shares / 2 * s, 2 * math.pi / 200 + 0 * angle)
    weight *= finest**2
    overlap = 2 / math.pi * (np.arccos(s) - s * np.sqrt(1 - s**2))
    u, v = (np.multiply.outer(finest * s, f(angle)) for f in (np.cos, np.sin))
    kernel = weight * overlap[:, None] * wide**2 * np.sinc(wide * u) * np.sinc(wide * v)
    light = [
        np.sum(kernel * np.cos(2 * math.pi * (a * u + b * v)))
        for a, b in zip(np.ravel(x), np.ravel(y), strict=True)
    ]
    light = np.reshape(light, np.shape(x))
    r = math.pi * finest * np.maximum(np.hypot(x, y), 1e-9)
    return light, math.pi / 4 * finest**2 * (2 * j1(r) / r) ** 2


@vv.case("lenslet-spots", "code-verification")
@pytest.mark.parametrize("kind", ["density", "pixels"])
def test_an_airy_pattern_in_the_pixels(kind):
    """Every pixel of a spot between the pixels, to 5e-4 of the brightest one.

    A template is sampled every third of a pixel, once as the light before the pixels
    and once as what pixels show of it. Fails if the pixel is counted twice or not at
    all (13 percent), or if the spot is read at a wrong place between the samples.
    """
    finest, step = 0.7, 1 / 3
    along = (np.arange(61) - 30) * step
    x, y = np.meshgrid(along, along)
    window = airy_light(np.zeros(1), np.zeros(1), 61 * step, finest)[0]
    if kind == "density":
        table = airy_light(x, y, 1.0, finest)[1][None, None, None]
        spots = MeasuredSpots(table, step, [660.0], finest=finest)
    else:
        table = airy_light(x, y, 1.0, finest)[0][None, None, None]
        spots = MeasuredSpots.from_pixels(7 * table, step, [660.0], finest=finest)
    at = np.array([0.23, -0.41])
    camera = camera_of(spots, shift_px=at)
    hardware = Hardware(pixel_scale_arcsec=camera.pixel_arcsec, shape=(15, 17), qe=1.0)
    chip = IntegratingDetector(hardware, oversample=2)
    dark = jnp.zeros((1, 1), jnp.int32)
    image = camera.spread(jnp.ones((1, 1)), dark, 660.0, chip.cells())
    pixels = np.asarray(chip.gather(image).data)
    x, y = np.meshgrid(np.arange(17) - 8.0, np.arange(15) - 7.0)
    due = airy_light(x - at[0], y - at[1], 1.0, finest)[0] / window
    np.testing.assert_allclose(pixels, due, atol=5e-4 * due.max())


@vv.case("lenslet-spots", "code-verification")
def test_templates_are_mixed_by_wavelength_and_place():
    """The center of the light of each spot, against the mean of its templates' centers.

    Each template is a Gaussian beside its place by another way along x and y. To read
    it between its samples moves a center by 1e-4 pixels. Fails if
    a template is turned by a quarter, if its x and y or the axes of the places are
    exchanged, if a spot takes the nearest template, or if one beyond the outermost
    templates is extrapolated.
    """
    step, rng = 0.25, np.random.default_rng(0)
    nm, up, across = [600.0, 720.0], [-9.0, 7.0], [-10.0, 1.0, 8.0]
    beside = rng.uniform(-1.5, 1.5, (2, 2, 3, 2))
    along = (np.arange(65) - 32) * step
    x, y = (
        np.exp(-((along - beside[..., a, None]) ** 2) / (2 * 0.9**2)) for a in (0, 1)
    )
    scale = rng.uniform(1, 9, (2, 2, 3, 1, 1))
    table = scale * y[..., :, None] * x[..., None, :]
    camera = camera_of(MeasuredSpots(table, step, nm, across, up), n=3)
    grid = PixelGrid.regular((120, 130), camera.pixel_arcsec / 2, "arcsec")
    each = jnp.eye(9).reshape(9, 3, 3)
    dark = jnp.zeros(each.shape, jnp.int32)
    image = camera.spread(each, dark, 630.0, grid, ("source",))
    light = np.asarray(image.data) * grid.pixel_area
    np.testing.assert_allclose(light.sum((1, 2)), 1.0, rtol=1e-6)
    to_x, to_y = (axis / camera.pixel_arcsec for axis in grid.regular_axes())
    found = np.stack([light.sum(1) @ to_x, light.sum(2) @ to_y], axis=-1)
    at = np.stack(camera.places.at(*lattice(3, 0.2), 630.0), axis=-1).reshape(9, 2)
    mean = 0.75 * beside[0] + 0.25 * beside[1]
    for spot, place in zip(found, at, strict=True):
        due = [
            np.interp(place[1], up, [np.interp(place[0], across, row) for row in part])
            for part in np.moveaxis(mean, -1, 0)
        ]
        np.testing.assert_allclose(spot, place + due, atol=3e-4)


@pytest.mark.parametrize(
    ("wrong", "words"),
    [
        (dict(templates=np.ones((1, 1, 2, 9, 9))), "do not have the shape"),
        (dict(templates=np.zeros((1, 1, 1, 9, 9))), "holds no light"),
        (dict(step_px=0.6), "take samples every 0.44 pixels"),
        (dict(wavelengths_nm=[700.0, 600.0]), "must increase"),
    ],
)
def test_templates_without_sense_are_refused(wrong, words):
    """Fails if templates that a spot cannot be read from make one."""
    wrong = dict(wrong)
    if "wavelengths_nm" in wrong:
        wrong["templates"] = np.ones((2, 1, 1, 9, 9))
    given = dict(
        templates=np.ones((1, 1, 1, 9, 9)), step_px=0.4, wavelengths_nm=[660.0]
    )
    MeasuredSpots(**given)
    with pytest.raises(ValueError, match=words):
        MeasuredSpots(**(given | wrong))


def test_a_band_beyond_the_templates_is_refused():
    """Fails if the shape of a spot is made up where nobody measured it."""
    along = (np.arange(33) - 16) / 3
    blob = np.exp(-np.add.outer(along**2, along**2) / 2)
    table = np.broadcast_to(blob, (2, 1, 1, 33, 33))
    camera_of(MeasuredSpots(table, 1 / 3, [600.0, 720.0]))
    with pytest.raises(ValueError, match="cover 610 to 720 nm"):
        camera_of(MeasuredSpots(table, 1 / 3, [610.0, 720.0]))


def test_the_anchors_of_a_pack_are_a_grid():
    """Fails if templates of a pack come to another place, or if a gap is filled."""
    along = np.linspace(-4, 4, 33)
    wide = np.array([0.9, 1.0, 1.1, 1.2])
    blobs = np.exp(-np.add.outer(along**2, along**2) / (2 * wide[:, None, None] ** 2))
    anchors = np.array([[5.0, -2.0], [-5.0, 2.0], [-5.0, -2.0], [5.0, 2.0]])
    given = dict(offsets=along, wavelengths_nm=[660.0], template_origin="centroid")
    pack = PsfletPack(templates=blobs[:, None], field_xy=anchors, **given)
    spots = MeasuredSpots.from_pack(pack, pitch_px=10.0)
    np.testing.assert_array_equal(spots.field_x_px.values, [-50.0, 50.0])
    np.testing.assert_array_equal(spots.field_y_px.values, [-20.0, 20.0])
    peaks = np.asarray(
        spots.templates[0, :, :, 16, 16] / spots.templates[0].sum((2, 3))
    )
    # The narrowest one has the highest peak.
    np.testing.assert_array_equal(np.argsort(-peaks.ravel()), [1, 2, 0, 3])
    with pytest.raises(ValueError, match="do not form a grid"):
        pack = PsfletPack(templates=blobs[:3, None], field_xy=anchors[:3], **given)
        MeasuredSpots.from_pack(pack, pitch_px=10.0)
