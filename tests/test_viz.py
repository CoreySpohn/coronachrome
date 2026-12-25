"""The plots show the numbers of the spectrograph and of the cube."""

import math
import subprocess
import sys

import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest

from coronachrome import viz
from coronachrome.cube import SpectralCube
from coronachrome.lenslets import LensletSpectrograph
from coronachrome.places import SpotPlaces
from coronachrome.spots import RoundSpots

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from optixstuff.spectral import Band

pytestmark = pytest.mark.float64_only(reason="spectra are kept in 64 bits")


def test_a_trace_lies_on_its_spectrum():
    """Fails if rows and columns, or the two numbers of a lenslet, are exchanged."""
    camera = LensletSpectrograph(
        Band(600.0, 720.0),
        4,
        0.01,
        math.atan(0.5),
        SpotPlaces.straight(13.4, (0.0, 100.0), 660.0),
        RoundSpots(0.85, 660.0),
    )
    drawn = viz.plot_traces(camera, np.zeros((80, 100)), lenslets=[(3, 0), (1, 2)])
    x, y = (at / camera.pixel_arcsec for at in camera.spot_centers(600.0))
    for line, (j, i) in zip(drawn.artists["line"], [(3, 0), (1, 2)], strict=True):
        first = line.get_xydata()[0]
        np.testing.assert_allclose(first, [x[j, i] + 49.5, y[j, i] + 39.5], atol=1e-9)
    plt.close(drawn.ax.figure)


def test_a_spectrum_is_drawn_with_its_errors():
    """Fails if an unknown channel is drawn, or if a covariance passes for an error.

    A point is as wide as its channel.
    """
    covariance = np.zeros((2, 2, 3, 3)) + np.diag([4.0, 9.0, 16.0])
    covariance[1, 0, 0, 1] = covariance[1, 0, 1, 0] = -3.0
    flux = jnp.arange(12.0).reshape(3, 2, 2)
    status = np.zeros((3, 2, 2), np.int32)
    status[2, 1, 0] = 1
    cube = SpectralCube(flux, covariance, 0 * flux + 1, status, (600.0, 640, 680, 720))
    drawn = viz.plot_spectra(cube, [(1, 0)])
    points, _, bars = drawn.artists["errorbar"][0]
    np.testing.assert_array_equal(points.get_xydata(), [[620.0, 2.0], [660.0, 6.0]])
    ends = np.array(bars[1].get_segments())[:, :, 1]
    np.testing.assert_array_equal(ends, [[0.0, 4.0], [3.0, 9.0]])
    ends = np.array(bars[0].get_segments())[:, :, 0]
    np.testing.assert_array_equal(ends, [[600.0, 640.0], [640.0, 680.0]])
    drawn = viz.plot_channel_covariance(cube.covariance[1, 0], cube.edges_nm)
    np.testing.assert_allclose(drawn.artists["image"].get_array()[0, 1], -0.5)
    with pytest.raises(ValueError, match="that of one lenslet"):
        viz.plot_channel_covariance(cube.covariance, cube.edges_nm)
    plt.close("all")


def test_the_library_works_without_the_plots():
    """Fails if a plain import needs eyepiece, or if its absence is not explained."""
    code = "import sys; sys.modules['eyepiece'] = None; from coronachrome import viz\n"
    code += "try: viz.plot_spectra(None, [])\n"
    code += "except ImportError as e: assert 'coronachrome[viz]' in str(e)\n"
    subprocess.run([sys.executable, "-c", code], check=True)
