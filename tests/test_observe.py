"""A dispersed IFS exposure: one commanded band, one detector plane (1, ny, nx)."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import sky_grid
from hwoutils.epoch import Epoch
from hwoutils.leaves import canonical
from hwoutils.testing import assert_precision_closed
from optixstuff import Exposure, Pointing, Quadrature, SpectralSampling
from optixstuff.detector import Detector, IdealDetector
from optixstuff.disperser import LensletDisperser
from optixstuff.exposure import FramePlan
from optixstuff.grids import Image, Measure
from optixstuff.spectral import Band

from coronachrome import IFSRenderer, build_ir, observe, spectral_grid

BAND = Band(600.0, 700.0)
EPOCH = Epoch(2460000.5, 0.0, "tdb")


def _world(n_lenslets=2, fp=(16, 16), det=(48, 48), read=3.0, ideal=False):
    disperser = LensletDisperser(
        pitch_m=174e-6,
        sky_pitch_arcsec=0.2,
        pixsize_m=13e-6,
        angle_rad=float(jnp.arcsin(1.0 / jnp.sqrt(5.0))),
        lam_ref_nm=650.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([100.0, 0.0]),
        psflet_params=jnp.array([0.7]),
        psflet_ref_nm=650.0,
        grid_kind="square",
        n_lenslets=n_lenslets,
        psflet_kind="gaussian",
        detector_shape=det,
    )
    bands = spectral_grid(30.0, BAND.low_nm, BAND.high_nm)
    ir = build_ir(disperser, bands, sky_grid(fp, 0.1))
    if ideal:
        return IFSRenderer(ir), IdealDetector(pixel_scale_arcsec=0.1, shape=det)
    detector = Detector(
        pixel_scale_arcsec=0.1,
        shape=det,
        dark_current_e_per_pixel_s=0.01,
        clock_induced_charge_e_per_pixel_frame=0.002,
        read_noise_e_rms=read,
        excess_noise_factor_sq=1.0,
    )
    return IFSRenderer(ir), detector


def _exposure(bands=(BAND,), plan=True):
    plan = FramePlan(600.0, 2) if plan is True else plan
    return Exposure(
        0.0, Pointing(0.0), plan, epoch=EPOCH, instrument="ifs", bands=bands
    )


def _cube(renderer, amplitude=1.0):
    """A bright source on the central lenslets with a tilted spectrum, in e/s."""
    ir = renderer.ir
    ny, nx = ir.fp_shape
    plane = (
        jnp.zeros((ny, nx))
        .at[ny // 2 - 1 : ny // 2 + 1, nx // 2 - 1 : nx // 2 + 1]
        .set(1.0)
    )
    tilt = jnp.linspace(1.0, 2.0, ir.n_bands)[:, None, None]
    return Image(
        amplitude * 0.5 * tilt * plane[None],
        ir.fp_grid,
        ("band",),
        Measure.integral(),
        "e/s",
        "nearest",
    )


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_observe_returns_one_plane_that_is_the_sum_of_the_band_renders():
    """Fails if the frame is not one (1, ny, nx) plane of the summed band renders.

    SRQ: mean electron counts per detector pixel. Truth source: linearity of
    the dispersion operator, the frame of the whole cube equals the sum of the
    frames of each band alone, with the detector's dark and CIC counts added
    once per pixel (not once per band). Tolerance basis: rtol 1e-5 float32 and
    1e-12 float64 on counts of order 1e2 (a sum of nb partial frames).
    """
    renderer, detector = _world()
    cube = _cube(renderer)
    exposure = _exposure()
    data = observe(renderer, cube, detector, exposure)
    ny, nx = renderer.ir.det_shape
    assert data.image.data.shape == (1, ny, nx)
    assert data.image.leading_axes == ("band",) and data.image.quantity == "electrons"
    assert data.exposure.bands == (BAND,) and len(renderer.ir.bands) > 1
    plan = exposure.plan
    each = [
        renderer.forward_spmv(
            eqx.tree_at(
                lambda c: c.data,
                cube,
                cube.data * (jnp.arange(cube.data.shape[0]) == b)[:, None, None],
            )
        ).data
        for b in range(renderer.ir.n_bands)
    ]
    frame = sum(each) * plan.frame_time_s * plan.n_frames
    dark = (0.01 * plan.frame_time_s + 0.002) * plan.n_frames
    tol = (
        1e-12 if jax.config.jax_enable_x64 and cube.data.dtype == jnp.float64 else 1e-5
    )
    np.testing.assert_allclose(data.image.data[0], frame + dark, rtol=tol, atol=tol)
    variance = frame + dark + 3.0**2 * plan.n_frames
    np.testing.assert_allclose(data.variance[0], variance, rtol=tol, atol=tol)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_the_fine_bands_tile_the_commanded_band_in_the_sampling_check():
    """Fails if the sampling of the fine bands is refused for the commanded band.

    Truth source: the contract. A sampling over the renderer's fine bands
    serves the one-band event; a commanded band that the fine bands do not
    tile is refused by ``observe`` and by ``check_event``. Tolerance basis: exact.
    """
    renderer, detector = _world()
    sampling = SpectralSampling(Quadrature.build(renderer.ir.bands, order=2))
    assert sampling.check_event(_exposure()) == ("instrument", "layout")
    narrow = _exposure(bands=(Band(600.0, 650.0),))
    with pytest.raises(ValueError, match=r"beyond the high edge"):
        sampling.check_event(narrow)
    with pytest.raises(ValueError, match=r"beyond the high edge"):
        observe(renderer, _cube(renderer), detector, narrow)


@vv.case("scene-fits", "code-verification", basis="exact-algebra")
def test_observe_refuses_what_is_not_a_dispersed_command():
    """Fails if two commanded bands, a missing plan or a non-rate cube is accepted.

    Truth source: the contract (one bandpass, a frame plan, an electron-rate
    cube). Tolerance basis: exact.
    """
    renderer, detector = _world()
    cube = _cube(renderer)
    halves = BAND.split(2)
    with pytest.raises(ValueError, match="one bandpass"):
        observe(
            renderer, cube, detector, _exposure(bands=halves, plan=FramePlan(1.0, 1))
        )
    with pytest.raises(ValueError, match="frame plan"):
        observe(renderer, cube, detector, _exposure(plan=None))
    counts = replace(cube, quantity="e")
    with pytest.raises(ValueError, match="integral electron rate"):
        observe(renderer, counts, detector, _exposure())
    per_nm = replace(cube, measure=Measure.density("sr"))
    with pytest.raises(ValueError, match="integral electron rate"):
        observe(renderer, per_nm, detector, _exposure())


@vv.case("scene-fits", "code-verification", basis="monte-carlo")
@pytest.mark.parametrize("ideal", [False, True], ids=["detector", "ideal"])
def test_a_noisy_draw_has_the_stated_variance(ideal):
    """Fails if the draw is not centred on the mean with the stated variance.

    SRQ: standardized residual z of the draw about the expected counts, over the
    pixels whose mean is at least 20 electrons. Truth source: the noiseless
    frame and its per-pixel variance. Tolerance basis: the mean of z is within 5
    standard errors 1/sqrt(n), and the mean of z^2 within 5 standard errors of
    the sample variance, sqrt((2 + k) / n) with the Poisson excess kurtosis
    bound k = 1/20 (Var(z^2) = 2 + kurtosis for unit-variance z).
    The ideal detector draws integer counts; the draw is returned as floats.
    """
    renderer, detector = _world(ideal=ideal)
    cube = _cube(renderer, amplitude=20.0)
    exposure = _exposure()
    mean = observe(renderer, cube, detector, exposure)
    draw = observe(renderer, cube, detector, exposure, key=jax.random.PRNGKey(0))
    assert jnp.issubdtype(draw.image.data.dtype, jnp.floating)
    use = mean.image.data >= 20.0
    n = int(use.sum())
    assert n > 30
    z = ((draw.image.data - mean.image.data) / jnp.sqrt(mean.variance))[use]
    assert abs(float(jnp.mean(z))) < 5 / n**0.5
    assert abs(float(jnp.mean(z**2)) - 1.0) < 5 * ((2 + 1 / 20) / n) ** 0.5


@pytest.mark.float64_only(reason="traces a float32 forward with x64 enabled")
def test_observe_is_precision_closed():
    """Fails if the dispersed frame widens a float32 scene with x64 enabled.

    The same cube and renderer cast to float32 trace without float64 values, in
    the counts and in the variance.
    """
    renderer, detector = _world()
    cube = _cube(renderer)
    exposure = _exposure()

    def evaluate(r, c, d, e):
        data = observe(r, c, d, e)
        return data.image.data, data.variance

    args = (renderer, cube, detector, exposure)
    assert_precision_closed(evaluate, *canonical(args, precision="float32"))
