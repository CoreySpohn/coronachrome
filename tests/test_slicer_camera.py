"""The image slicer against a direct image and independent detector coordinates."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import arcsec2rad, nm2m
from optixstuff.grids import PixelGrid
from optixstuff.light import FocalField
from optixstuff.spectral import Band
from optixstuff.testing_camera import check_camera
from physicaloptix import SlicerRelay
from reference_spectrograph import LinearGratingGeometry, ReferenceTrain, Spectrograph

from coronachrome import ImageSlicer, Openings

pytestmark = pytest.mark.float64_only(reason="coherent camera uses FocalField")


@pytest.mark.medium(reason="camera contract includes a wavelength scan and derivatives")
def test_open_image():
    """Fails if a wide strip loses flux, distorts or breaks the camera contract.

    Twelve cycles per arcsec pass the Gaussian with negligible loss. At
    the central wavelength the slit reimages the sky at unit magnification.
    Require the image to one part per million of peak.
    """
    pupil_m = 12 * 1000 * nm2m / arcsec2rad
    grid = PixelGrid.regular((96, 156), 0.035, "arcsec")
    facets = Openings([[-1, 0], [1, 0]], [[1.6, 1.8]] * 2, (128, 128))
    strips = ImageSlicer(facets, grid)
    relay = SlicerRelay(
        np.full((2, 2), 2 * pupil_m),
        np.zeros((2, 2)),
        np.zeros((2, 2)),
        (pupil_m, pupil_m),
        np.zeros((2, 2)),
        np.zeros((2, 2, 2)),
        [0, 0],
    )
    g = LinearGratingGeometry(1000.0, 2.0, 0.1, 0.1)
    camera = Spectrograph(Band(996, 1004), ReferenceTrain(strips, relay, facets, g))
    detector = PixelGrid.regular((32, 140), 0.1, "arcsec")
    samples = PixelGrid.regular((80, 350), 0.04, "arcsec")
    width = 0.107
    at = (-0.985, 0.051)

    def amplitude(grid):
        x, y = grid.coordinates()
        return jnp.exp(-((x - at[0]) ** 2 + (y - at[1]) ** 2) / (4 * width**2))

    field = FocalField(amplitude(grid)[None] + 0j, [1], 0, grid, 0.683 / width)
    image = eqx.filter_jit(Spectrograph.disperse)(
        camera, field, jnp.asarray(1000.0), samples
    )
    np.testing.assert_allclose(image.data, amplitude(samples) ** 2, atol=1e-6, rtol=0)
    check_camera(
        camera,
        samples,
        camera.band,
        detector=detector,
        source_arcsec=at,
        width_arcsec=width,
        trace=lambda nm: (at[0] + (nm - 1000) * 0.05, at[1]),
        step_arcsec=(2, 0),
        moved_arcsec=(2, 0),
        refused_nm=995.0,
    )


@pytest.mark.medium(reason="passive relay with fitted steering and aperture edges")
def test_steered_spots():
    """Fails if two orthogonal spots can be steered to give gain.

    Separation by two zeros makes the equal coherent superposition
    unit power. Integrate a window at a pitch smaller than the inverse
    intensity bandwidth. Allow 1e-9 of input for roundoff in the sums.
    """
    sky = PixelGrid.regular((101, 101), 0.02, "arcsec")
    facets = Openings([[-0.2, 0], [0.2, 0]], [[0.39, 0.55]] * 2, (84, 64))
    slits = Openings([[0, -0.28], [0, 0.28]], [[0.44, 0.55]] * 2, (60, 54))
    zeros = np.zeros((2, 2))
    relay = SlicerRelay(
        [[3.9, 3.9]] * 2,
        zeros,
        zeros,
        (4.2, 4.2),
        np.zeros((2, 3)),
        np.zeros((2, 2, 3)),
        [0, 0],
    )
    g = LinearGratingGeometry(1000.0, 2.0, 0.1, 0.1)
    camera = Spectrograph(
        Band(995, 1005), ReferenceTrain(ImageSlicer(facets, sky), relay, slits, g)
    )
    x, y = sky.coordinates()
    wave = (
        5 * jnp.sinc(5 * y) * (jnp.sinc(5 * x - 1) + jnp.sinc(5 * x + 1)) / np.sqrt(2)
    )
    field = FocalField(wave[None] + 0j, [1.0], 0, sky, 5.0)
    grid = PixelGrid.regular((120, 120), 0.03, "arcsec")

    @eqx.filter_jit
    def power(camera, field, grid):
        return camera.disperse(field, 1000.0, grid).data.sum() * grid.pixel_area

    tilt = (
        slits.centers_arcsec[:, :, None] * jnp.array([-2.1, 0, 2.1]) * arcsec2rad / nm2m
    )
    rng = np.random.default_rng(0)
    outputs = []
    for move in (0, -1, 1, *rng.uniform(-3, 3, 8)):
        changes = (tilt * move, jnp.zeros(2), facets.size_arcsec, jnp.zeros((2, 2)))
        if move not in (0, -1, 1):
            changes = (
                tilt * move,
                jnp.asarray(rng.uniform(-1e6, 1e6, 2)),
                facets.size_arcsec.at[:, 0].set(rng.uniform(0.1, 0.395, 2)),
                jnp.asarray(rng.uniform(-0.9, 0.9, (2, 2))),
            )
        model = eqx.tree_at(
            lambda c: (
                c.train.relay.strip_nm,
                c.train.relay.path_nm,
                c.train.slicer.facets.size_arcsec,
                c.train.relay.walk_m,
            ),
            camera,
            changes,
        )
        outputs.append(float(power(model, field, grid)))
    assert max(outputs) <= 1 + 1e-9
    assert 0 < outputs[1] < outputs[0]
