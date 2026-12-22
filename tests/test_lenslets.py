"""The lenslet spectrograph against the camera contract, closed forms and a slow sum."""

import math
from dataclasses import replace

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.scipy.special import erf
from optixstuff.grids import PixelGrid
from optixstuff.light import Image
from optixstuff.spectral import Band
from optixstuff.testing_camera import check_camera

from coronachrome.lenslets import LensletSpectrograph

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")
BAND = Band(600.0, 720.0)
SPOT_UM = 26 / (2 * math.sqrt(2 * math.log(2)))
"""Two pixels of 13 um at half the height, as in the published design of CRISPY."""
LENSLETS = LensletSpectrograph(
    BAND,
    16,
    pitch_arcsec=0.01,
    pitch_um=174.0,
    angle_rad=math.atan(0.5),
    dispersion_um=[150.0, 1300.0, 10.0],
    reference_nm=660.0,
    spot_um=SPOT_UM,
    pixel_um=13.0,
    shift_um=[30.0, -20.0],
)
PIXEL = LENSLETS.pixel_arcsec


@pytest.mark.medium(reason="the shared test compiles the camera 40 times, 9 s")
def test_the_spectrograph_keeps_the_contract():
    """Fails if it loses light, or a step or a wavelength lands at a wrong place."""
    source = np.array([0.003, -0.004])
    um = LENSLETS.arcsec_per_um

    def trace(nm):
        u = math.log(nm / 660)
        return source + um * np.array([150 * u**2 + 1300 * u + 40, -20])

    c, s = math.cos(math.atan(0.5)), math.sin(math.atan(0.5))
    step = 0.01 * np.array([2 * c - s, 2 * s + c])
    check_camera(
        LENSLETS,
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

    Fails if a lenslet reads the wrong square, or if the reading between the samples is
    worse than 2e-4 of the brightest lenslet. The fringe has the highest frequency that
    two samples allow, and lies along the lenslets, where three points per side are off
    by 6e-4 of the mean and four by 1.3e-4.
    """
    cells = LENSLETS.cells()
    width, at = 0.014, (0.006, 0.011)
    c, s = math.cos(math.atan(0.5)), math.sin(math.atan(0.5))

    def spot(x, y):
        away = ((x - at[0]) ** 2 + (y - at[1]) ** 2) / width**2
        return np.exp(-away / 2) / (2 * np.pi * width**2)

    def fringe(x, y):
        return 1 - np.sin(2 * np.pi * (c * x + s * y) / 0.02)

    points, shares = np.polynomial.legendre.leggauss(20)
    for density in (spot, fringe):
        x, y = map(np.asarray, cells.coordinates())
        words = jnp.zeros(cells.shape, jnp.int32)
        fluxes, words = LENSLETS._collect(jnp.asarray(density(x, y)), words)
        due = []
        for i in range(16):
            for j in range(16):
                u = i - 7.5 + points[:, None] / 2
                v = j - 7.5 + points[None, :] / 2
                here = density(0.01 * (c * u - s * v), 0.01 * (s * u + c * v))
                due.append(0.01**2 / 4 * shares @ here @ shares)
        np.testing.assert_allclose(fluxes, due, atol=2e-4 * max(due))
        assert not np.any(words)


@vv.case("lenslet-spots", "code-verification")
def test_the_frame_is_the_sum_of_its_spots():
    """One wavelength in each pixel against integrals of Gaussians, spot by spot.

    Fails if a spot has another width, or if a spot beyond an edge comes back on the
    other side. The detector cuts through the array.
    """
    cells = LENSLETS.cells()
    data = jnp.zeros(cells.shape).at[4:-4, 4:-4].set(1.0)
    data = data * (1 + 0.3 * jnp.sin(jnp.arange(cells.shape[1]) / 3))
    light = Image(data, 0, cells, (), "density", 0.24 / cells.step)
    grid = replace(PixelGrid.regular((90, 70), PIXEL, "arcsec"), center_x=10.0)
    fine = grid.refined(8)
    image = LENSLETS.disperse(light, 690.0, fine)
    pixels = np.asarray(image.data).reshape(90, 8, 70, 8).sum((1, 3))
    fluxes, _ = LENSLETS._collect(light.data, light.status)
    x, y = LENSLETS.spot_centers(690.0)
    sigma = math.sqrt(2) * SPOT_UM * 690 / 660 * LENSLETS.arcsec_per_um

    def share(center, at):
        away = at[:, None] - np.asarray(center)
        half = PIXEL / 2
        return (erf((away + half) / sigma) - erf((away - half) / sigma)) / 2

    to_x, to_y = grid.regular_axes()
    due = np.einsum("l,yl,xl->yx", fluxes, share(y, to_y), share(x, to_x))
    np.testing.assert_allclose(pixels * fine.pixel_area, due, atol=2e-3 * due.max())


@pytest.mark.parametrize(
    ("wrong", "words"),
    [
        (dict(pitch_um=0.0), "pitch_um"),
        (dict(pixel_um=0.0), "pixel_um"),
        (dict(n_lenslets=0), "n_lenslets"),
        (dict(dispersion_um=[3.0]), "a slope and a constant"),
        (dict(shift_um=[1.0]), "shift_um"),
        # Without a way, with an end that turns back at 660 nm, and without a number.
        (dict(dispersion_um=[0.0, 0.0]), "stop or turn back"),
        (dict(dispersion_um=[500.0, 0.0, 0.0]), "stop or turn back"),
        (dict(dispersion_um=[math.nan, 0.0]), "stop or turn back"),
        # On one row the next spectrum starts 389.1 um away. This one is 364.6 um long,
        # and its last spot 28.4 um wide. An array that is not turned has it at 174 um.
        (dict(dispersion_um=[2000.0, 0.0]), "within 24.4 um"),
        (dict(angle_rad=0.0), "within 0.0 um"),
    ],
)
def test_a_design_without_sense_is_refused(wrong, words):
    """Fails if a size of zero, a fold or two spectra in one place make a camera."""
    replace(LENSLETS, dispersion_um=[1970.0, 0.0])
    with pytest.raises(ValueError, match=words):
        replace(LENSLETS, **wrong)


def test_a_detector_of_another_scale_is_refused():
    """Fails if spectra that are 10 percent too long go through without a word."""
    LENSLETS.check_detector(PixelGrid.regular((290, 310), PIXEL, "arcsec"))
    for wrong in (0.5, 1.1, 1.001):
        grid = PixelGrid.regular((900, 900), wrong * PIXEL, "arcsec")
        with pytest.raises(ValueError, match=r"pixel_scale_arcsec=spectrograph\."):
            LENSLETS.check_detector(grid)


def test_the_solution_has_derivatives():
    """Fails if the angle, the dispersion or the shift cannot be freed in a fit."""
    grid = PixelGrid.regular((240, 260), PIXEL / 2, "arcsec")
    cells = LENSLETS.cells()
    x, y = cells.coordinates()
    data = jnp.exp(-(x**2 + y**2) / (2 * 0.014**2))
    light = Image(data, 0, cells, (), "density", 0.24 / cells.step)

    def frame(moved):
        camera = replace(
            LENSLETS,
            angle_rad=LENSLETS.angle_rad + 1e-2 * moved[0],
            dispersion_um=LENSLETS.dispersion_um + moved[1:4],
            shift_um=LENSLETS.shift_um + moved[4:],
        )
        return camera.disperse(light, 700.0, grid).data

    ways = jnp.eye(6)
    slopes = jax.lax.map(lambda way: jax.jvp(frame, (jnp.zeros(6),), (way,))[1], ways)
    step = 1e-4
    for way, slope in zip(ways, slopes, strict=True):
        difference = (frame(step * way) - frame(-step * way)) / (2 * step)
        np.testing.assert_allclose(
            slope, difference, atol=1e-6 * float(jnp.max(jnp.abs(difference)))
        )
