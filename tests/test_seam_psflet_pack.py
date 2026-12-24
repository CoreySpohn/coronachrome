"""Templates from the wave optics of a lenslet, read by the spectrograph."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from optixstuff.grids import PixelGrid
from optixstuff.psflet_pack import load_psflet_pack, save_psflet_pack
from optixstuff.spectral import Band
from physicaloptix.ifs import LensletChain, psflet_pack

from coronachrome.lenslets import LensletSpectrograph
from coronachrome.places import SpotPlaces
from coronachrome.spots import MeasuredSpots

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")


@vv.case("psflet-pack-seam", "code-verification")
@vv.seam("physicaloptix.psflet_pack", "coronachrome.MeasuredSpots")
def test_a_tilted_stop_moves_the_spot(tmp_path):
    """A linear phase of 0.3 pixels in the stop moves the light by 0.3 pixels in x.

    The pack holds a template about the center of its light and the way to that center
    beside it. The pixels have to hold what the pack says they get, to 2e-3 of the
    brightest one, with the detector shifted by whole steps of the pack. Fails if the
    way is lost, taken twice or along y, or if the pixel is counted twice.
    """
    grid = PixelGrid.pupil(64)
    axis = (np.arange(64) - grid.center_x) * grid.step
    pupil = jnp.asarray(axis[:, None] ** 2 + axis[None, :] ** 2 <= 0.25)
    optics = dict(
        pitch_lod_ref=0.5,
        lam_ref_nm=1000.0,
        micropupil_px=1.5,
        n_tile=48,
        illumination="flat",
        pinhole_radius=1.5,
    )
    plain = LensletChain(pupil, grid, **optics)
    stop = plain.stop_grid
    x = (np.arange(stop.shape[1]) - stop.center_x) * stop.step
    slope = 0.3 * 1000.0 / plain.px_per_diffraction(1000.0)
    tilted = LensletChain(
        pupil, grid, **optics, stop_opd_nm=np.broadcast_to(slope * x, stop.shape)
    )
    pack = psflet_pack(tilted, [1000.0], half_extent=7.0, step=0.25, n_quad=8)
    save_psflet_pack(tmp_path / "tilted.npz", pack)
    pack = load_psflet_pack(tmp_path / "tilted.npz")
    way = np.asarray(pack.centroids)[0, 0]
    np.testing.assert_allclose(way, [0.3, 0.0], atol=2e-3)

    spots = MeasuredSpots.from_pack(pack, pitch_px=10.0)
    # The center of the template now lies on the middle of a pixel.
    places = SpotPlaces.straight(10.0, (0.0, 20.0), 1000.0, shift_px=-way)
    band = Band(995.0, 1005.0)
    camera = LensletSpectrograph(band, 1, 0.01, 0.0, places, spots)
    hardware = Hardware(pixel_scale_arcsec=camera.pixel_arcsec, shape=(13, 13), qe=1.0)
    chip = IntegratingDetector(hardware, oversample=2)
    dark = jnp.zeros((1, 1), jnp.int32)
    image = camera.spread(jnp.ones((1, 1)), dark, 1000.0, chip.cells())
    pixels = np.asarray(chip.gather(image).data)
    due = np.asarray(pack.templates)[0, 0, 4:-4:4, 4:-4:4]
    due = due / (np.asarray(pack.templates)[0, 0].sum() * 0.25**2)
    np.testing.assert_allclose(pixels, due, atol=2e-3 * due.max())
