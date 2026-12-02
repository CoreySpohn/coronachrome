"""Tests for the IFS renderer forward model."""

from itertools import pairwise

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import bands_at, focal_image, sky_grid, square_rectangle_area
from hwoutils.leaves import canonical
from hwoutils.numerics import roundoff
from hwoutils.testing import assert_precision_closed, precision_pair, ulps
from optixstuff.disperser import LensletDisperser
from optixstuff.grids import Image, Measure

from coronachrome.build import build_ir
from coronachrome.extract import amplitude_basis
from coronachrome.render import IFSRenderer, spatial_sample


def _renderer(n=6, n_bands=5, fp=(64, 64), *, grid_kind="square", step=0.1):
    disp = LensletDisperser(
        pitch_m=174e-6,
        sky_pitch_arcsec=0.2,
        pixsize_m=13e-6,
        angle_rad=float(np.arcsin(1 / np.sqrt(5))),
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([100.0, 0.0]),
        psflet_params=jnp.array([0.7]),
        psflet_ref_nm=660.0,
        grid_kind=grid_kind,
        n_lenslets=n,
        psflet_kind="gaussian",
        detector_shape=(256, 256),
    )
    lam = jnp.linspace(640.0, 680.0, n_bands)
    ir = build_ir(disp, fp_grid=sky_grid(fp, step), bands=bands_at(lam))
    return IFSRenderer(ir), ir, fp, n_bands


@pytest.fixture(scope="module")
def _precision_renderer():
    renderer, ir, shape, n_bands = _renderer(n=2, n_bands=2, fp=(6, 6))
    cube = jnp.linspace(0.25, 1.0, n_bands * np.prod(shape)).reshape(n_bands, *shape)
    return renderer, focal_image(cube, ir.fp_grid, measure=Measure.density("grid"))


@pytest.mark.float64_only(reason="precision_pair and jaxpr audit require x64")
@pytest.mark.parametrize(
    "entry",
    [
        "spatial_sample",
        "amplitude_basis",
        "dispersion_operator",
        "forward_spmv",
        "forward_streaming",
    ],
)
def test_render_precision_closure(_precision_renderer, entry):
    """Allow 32 rounding units at the peak output for positive fluxes.

    A rotated two-pixel lenslet can touch at most 16 focal pixels. Each
    detector pixel receives at most one tap from each of eight channel-band
    pairs. Add eight units for input/table rounding, products and the density
    area factor. The direct matvec assembles the BCOO inside the trace.
    """

    def evaluate(renderer, cube):
        if entry == "spatial_sample":
            return spatial_sample(cube, renderer.ir)
        if entry == "amplitude_basis":
            return amplitude_basis(cube, renderer.ir)
        if entry == "dispersion_operator":
            spectra = spatial_sample(cube, renderer.ir)
            return IFSRenderer(renderer.ir).dispersion_operator @ spectra.ravel()
        return getattr(renderer, entry)(cube).data

    args = _precision_renderer
    assert_precision_closed(evaluate, *canonical(args, precision="float32"))
    precision_pair(evaluate, args, bound=float(ulps(32, np.float32(1))))


def test_forward_spmv_shape_and_flux():
    """forward_spmv returns a detector-shaped map with positive total flux."""
    r, ir, fp, n_bands = _renderer()
    cube = jnp.ones((n_bands, fp[0], fp[1]))
    det = r.forward_spmv(focal_image(cube, r.ir.fp_grid)).data
    assert det.shape == ir.det_shape
    assert float(det.sum()) > 0.0


def test_dispersion_operator_matches_spmv():
    """forward_spmv equals the spatial step then a dispersion_operator matvec."""
    r, ir, fp, n_bands = _renderer()
    cube = jnp.ones((n_bands, fp[0], fp[1]))
    z = spatial_sample(focal_image(cube, ir.fp_grid), ir)
    direct = (r.dispersion_operator @ z.reshape(-1)).reshape(ir.det_shape)
    assert jnp.allclose(direct, r.forward_spmv(focal_image(cube, r.ir.fp_grid)).data)


def test_streaming_matches_spmv():
    """Streaming scatter-add forward equals the BCOO spmv forward."""
    r, _ir, fp, n_bands = _renderer()
    key_cube = jnp.arange(n_bands * fp[0] * fp[1], dtype=float).reshape(
        n_bands, fp[0], fp[1]
    )
    cube = jnp.sin(key_cube)
    assert jnp.allclose(
        r.forward_streaming(focal_image(cube, r.ir.fp_grid)).data,
        r.forward_spmv(focal_image(cube, r.ir.fp_grid)).data,
        atol=1e-9,
    )


def test_adjoint_dot_product_identity():
    """The adjoint satisfies the inner-product identity <H z, y> == <z, H^T y>."""
    r, ir, _fp, _n_bands = _renderer()
    k1, k2 = jax.random.split(jax.random.PRNGKey(0))
    z = jax.random.normal(k1, (ir.n_channels, ir.n_bands))
    y = jax.random.normal(k2, ir.det_shape)
    hz = r.dispersion_operator @ z.reshape(-1)
    hty = r.channel_spectra(r.adjoint(r.detector_image(y, "e/s")))
    assert jnp.allclose(
        jnp.dot(hz, y.reshape(-1)),
        jnp.dot(z.reshape(-1), hty.reshape(-1)),
        atol=1e-8,
    )


def test_forward_is_differentiable():
    """forward_spmv has a finite, nonzero gradient w.r.t. the input cube."""
    r, ir, fp, n_bands = _renderer()
    target = jnp.ones(ir.det_shape)

    def misfit(cube):
        return jnp.sum(
            (r.forward_spmv(focal_image(cube, r.ir.fp_grid)).data - target) ** 2
        )

    cube0 = jnp.zeros((n_bands, fp[0], fp[1]))
    g = jax.grad(misfit)(cube0)
    assert g.shape == cube0.shape
    assert float(jnp.linalg.norm(g)) > 0.0


def test_det_vals_is_the_only_values_leaf():
    """The dispersion values exist once: the renderer pytree adds no second copy."""
    r, ir, _fp, _n_bands = _renderer()
    ir_leaves = jax.tree_util.tree_leaves(ir)
    leaves = jax.tree_util.tree_leaves(r)
    assert len(leaves) == len(ir_leaves)
    assert sum(leaf is ir.det_vals for leaf in leaves) == 1
    paths = [jax.tree_util.keystr(k) for k, _ in jax.tree_util.tree_leaves_with_path(r)]
    assert not any("dispersion_operator" in p for p in paths)
    assert jnp.array_equal(r.dispersion_operator.data, ir.det_vals.ravel())


@pytest.mark.float64_only(reason="central difference needs float64")
def test_freeing_det_vals_moves_image_and_gradient():
    """Scaling the one values leaf scales the image; its gradient is checked."""
    r, ir, fp, n_bands = _renderer()
    cube = jnp.linspace(0.25, 1.0, n_bands * fp[0] * fp[1]).reshape(n_bands, *fp)
    image = focal_image(cube, ir.fp_grid)
    target = jnp.ones(ir.det_shape)

    def render(s):
        rs = eqx.tree_at(lambda m: m.ir.det_vals, r, ir.det_vals * s)
        return rs.forward_spmv(image).data

    base = render(1.0)
    assert jnp.allclose(render(2.0), 2.0 * base, rtol=1e-12)
    assert not jnp.allclose(render(1.5), base)

    def misfit(s):
        return jnp.sum((render(s) - target) ** 2)

    h = 1e-6
    central = (misfit(1.0 + h) - misfit(1.0 - h)) / (2 * h)
    grad = jax.grad(misfit)(1.0)
    assert float(grad) != 0.0
    assert jnp.allclose(grad, central, rtol=1e-6)


@vv.case("ifs-geometry", "code-verification")
def test_end_to_end_point_source_lands_on_detector():
    """Fails on axis, sky parity, or half-lenslet errors; typed centres, FP floor.

    Sky (E,N)=(-.08,+.12) at PA=90, parity=-1 maps to (x,y)=(+.12,-.08).
    Nearest lenslet (+.1,-.1) is channel 2 (x-major). Its detector trace is
    (29.5+5+2,19.5-5)=(36.5,14.5), with constant +2px dispersion.
    """
    from optixstuff.grids import SkyOrientation
    from optixstuff.spectral import Band

    from coronachrome.build import lenslet_cell_centers

    grid = sky_grid((21, 25), 0.02, orientation=SkyOrientation(90, -1))
    disp = LensletDisperser(
        pitch_m=130e-6,
        pixsize_m=13e-6,
        angle_rad=0.0,
        sky_pitch_arcsec=0.2,
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([2.0]),
        psflet_params=jnp.array([0.15]),
        psflet_ref_nm=660.0,
        grid_kind="square",
        n_lenslets=2,
        psflet_kind="gaussian",
        detector_shape=(40, 60),
    )
    r = IFSRenderer(build_ir(disp, (Band(659, 661),), grid))
    xy = grid.orientation.sky_to_detector(-0.08, 0.12)
    pixel = grid.unit_to_pixel(*xy)
    assert jnp.allclose(jnp.array(pixel), jnp.array([18.0, 6.0]), atol=3e-15, rtol=0)
    cube = focal_image(jnp.zeros((1, 21, 25)).at[0, 6, 18].set(1), grid)
    cx, cy = lenslet_cell_centers(disp, grid)
    assert int(jnp.argmin((cx - 18) ** 2 + (cy - 6) ** 2)) == 2
    assert jnp.allclose(
        spatial_sample(cube, r.ir)[:, 0],
        jnp.array([0.0, 0.0, 1.0, 0.0]),
        atol=1e-15,
        rtol=0,
    )
    detector = r.forward_spmv(cube)
    yy, xx = jnp.indices(detector.grid.shape)
    assert jnp.allclose(detector.data.sum(), 1, atol=2e-15, rtol=0)
    assert jnp.allclose(
        jnp.array([(xx * detector.data).sum(), (yy * detector.data).sum()]),
        jnp.array([36.5, 14.5]),
        atol=1e-12,
        rtol=0,
    )
    assert (
        r.channel_cube(jnp.array([[0.0], [0.0], [1.0], [0.0]]), "e/s").data[0, 0, 1]
        == 1
    )


def test_hex_grid_pipeline_streaming_matches_spmv():
    """Square cell flux and streaming agree with the area and sparse references.

    Cell roundoff covers up to 16 overlaps of a rotated two-pixel square and
    four scalar roundings for weight storage, products and area conversion.
    The detector comparison budgets two products and two sums per contributor
    at the local sum of absolute contributions, including signed cancellation.
    """
    disp = LensletDisperser(
        pitch_m=174e-6,
        sky_pitch_arcsec=0.2,
        pixsize_m=13e-6,
        angle_rad=float(jnp.arcsin(1.0 / jnp.sqrt(5.0))),
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([100.0, 0.0]),
        psflet_params=jnp.array([0.7]),
        psflet_ref_nm=660.0,
        grid_kind="hex",
        n_lenslets=6,
        psflet_kind="gaussian",
        detector_shape=(256, 256),
    )
    lam = jnp.linspace(640.0, 680.0, 5)
    r = IFSRenderer(
        build_ir(disp, fp_grid=sky_grid((64, 64), 0.2 / (2.0)), bands=bands_at(lam))
    )
    # Square collection cells retain area .2**2, despite axial output packing.
    density = focal_image(
        jnp.full((5, 64, 64), 100.0), r.ir.fp_grid, measure=Measure.density("grid")
    )
    flux = spatial_sample(density, r.ir)
    tol = float(ulps(16 + 4, flux.dtype.type(4)))
    np.testing.assert_allclose(flux, 4.0, atol=tol, rtol=0)
    cube = jnp.sin(jnp.arange(5 * 64 * 64, dtype=float).reshape(5, 64, 64))
    image = focal_image(cube, r.ir.fp_grid)
    streaming = r.forward_streaming(image).data
    sparse = r.forward_spmv(image).data
    scale = r.forward_spmv(focal_image(jnp.abs(cube), r.ir.fp_grid)).data
    rows = np.asarray(r.ir.det_rows)[np.asarray(r.ir.det_vals) != 0]
    n_terms = np.bincount(rows, minlength=scale.size).reshape(scale.shape)
    np.testing.assert_array_equal(
        abs(streaming - sparse) <= roundoff(scale, n_ops=4 * n_terms), True
    )


@vv.case("ifs-geometry", "code-verification")
@pytest.mark.parametrize("n,grid_kind", [(6, "square"), (5, "square"), (5, "hex")])
def test_spatial_sample_integrates_cell_area(n, grid_kind):
    """Fails if rotated collection uses deposition instead of aperture area.

    Independent half-plane vertex enumeration checks every clipped edge;
    interior cells have area .04 arcsec^2. The full-cell flux sets the
    roundoff scale, with 16 overlap contributions, four weight and area
    operations, 24 for four clipping edges, and eight for polygon area.
    Even/odd square origins and staggered square apertures are exercised.
    """
    angle = np.arcsin(1 / np.sqrt(5))
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    # Derive channel centres without production layout/geometry helpers.
    if grid_kind == "square":
        centres = [
            (x - (n - 1) / 2, y - (n - 1) / 2) for x in range(n) for y in range(n)
        ]
    else:
        centres = [
            (
                x - (n - 1) / 2 + (y % 2) / 2 - (n // 2) / (2 * n),
                (y - (n - 1) / 2) * np.sqrt(3) / 2,
            )
            for y in range(n)
            for x in range(n)
        ]
    centres = 0.2 * np.array(centres) @ rotation.T
    for size in (64, 2 * n):
        if size == 64:
            _, ir, _, _ = _renderer(n, 2, (size, size), grid_kind=grid_kind)
        else:
            with pytest.warns(UserWarning, match="extend past"):
                _, ir, _, _ = _renderer(n, 2, (size, size), grid_kind=grid_kind)
        half_width = size * 0.1 / 2
        areas = np.array(
            [
                square_rectangle_area(
                    c, angle, 0.2, (-half_width, half_width, -half_width, half_width)
                )
                for c in centres
            ]
        )
        interior = (
            np.max(np.abs(centres), axis=1) + 0.1 * (np.cos(angle) + np.sin(angle))
            < half_width
        )
        assert interior.any()
        np.testing.assert_allclose(areas[interior], 0.04, rtol=0, atol=1e-16)
        if size != 64:
            assert (~interior).any()
        data = jnp.ones((2, size, size)) * jnp.array([1.0, 2.0])[:, None, None]
        expected = areas[:, None] / 0.01 * np.array([1.0, 2.0])
        for measure, scale in ((Measure.integral(), 1), (Measure.density("grid"), 100)):
            z = spatial_sample(
                focal_image(data * scale, ir.fp_grid, measure=measure), ir
            )
            tol = ulps(16 + 4 + 24 + 8, jnp.asarray([4, 8], dtype=z.dtype))
            np.testing.assert_array_equal(
                np.abs(np.asarray(z) - expected) <= np.asarray(tol), True
            )
        if size == 64:
            # Restores the original rotated 6x6 fixture's first lenslet to 4.
            np.testing.assert_allclose(z[:, 0], 4.0, rtol=0, atol=float(tol[0]))


@vv.case("ifs-geometry", "code-verification")
def test_spatial_sample_pixel_overlap_and_covered_flux():
    """Fails if a lit pixel is assigned to centres or edge weights renormalize.

    A rotated 6x6 tiling fully covers this 6x6 focal field. Independently
    intersect the lit pixel with each square; sum arbitrary positive flux
    over the entire covered field. Tolerance is the float64 accumulation floor.
    """
    with pytest.warns(UserWarning, match="extend past"):
        _, ir, _, _ = _renderer(6, 2, (6, 6))
    angle = np.arcsin(1 / np.sqrt(5))
    ca, sa = np.cos(angle), np.sin(angle)
    centres = [
        0.2 * np.array([ca * x - sa * y, sa * x + ca * y])
        for x in np.arange(6) - 2.5
        for y in np.arange(6) - 2.5
    ]
    # Pixel (row 2, col 3): x in [0,.1], y in [-.1,0].
    expected = (
        np.array(
            [square_rectangle_area(c, angle, 0.2, (0, 0.1, -0.1, 0)) for c in centres]
        )
        / 0.01
    )
    assert np.count_nonzero(expected > 1e-14) > 1
    data = jnp.stack(
        [jnp.zeros((6, 6)).at[2, 3].set(1), jnp.arange(1.0, 37.0).reshape(6, 6)]
    )
    z = spatial_sample(focal_image(data, ir.fp_grid), ir)
    np.testing.assert_allclose(
        z[:, 0], expected, rtol=0, atol=128 * np.finfo(float).eps
    )
    np.testing.assert_allclose(
        z.sum(axis=0), [1.0, 666.0], rtol=128 * np.finfo(float).eps, atol=0
    )


@vv.case(
    "ifs-geometry", "solution-verification", refined_parameter="focal pixel spacing"
)
def test_band_limited_cell_integral_error():
    """Fails if the constant-pixel approximation does not converge to the DFT integral.

    A sigma=.2 arcsec Gaussian sampled on a 3.2 arcsec field is zero-padded
    by 2, matching the shared band_limited convention. Integrate every DFT
    mode analytically over a rotated .2 arcsec square using two sinc factors.
    Three spacings measure convergence; refinement must meet a 1% budget,
    not a universal bound for band-limited inputs (especially near Nyquist).
    """
    angle = np.arcsin(1 / np.sqrt(5))
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
    )
    centres = (
        0.2
        * np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]])
        @ rotation.T
    )
    errors = []
    for size in (32, 64, 128):
        step = 3.2 / size
        _, ir, _, _ = _renderer(2, 1, (size, size), step=step)
        coords = (np.arange(size) - (size - 1) / 2) * step
        density = np.exp(-(coords[:, None] ** 2 + coords[None, :] ** 2) / (2 * 0.2**2))
        cube = focal_image(
            jnp.asarray(density[None] * step**2),
            ir.fp_grid,
            reconstruction="band_limited",
        )
        sampled = np.asarray(spatial_sample(cube, ir))[:, 0]
        padded = 2 * size
        coeff = np.fft.fft2(density, s=(padded, padded)) / padded**2
        freq = np.fft.fftfreq(padded, d=step)
        ky, kx = np.meshgrid(freq, freq, indexing="ij")
        # Real cosine Nyquist convention is immaterial here: Gaussian modes
        # at Nyquist are below roundoff at all three spacings.
        aperture = 0.04 * np.sinc(0.2 * (kx * rotation[0, 0] + ky * rotation[1, 0]))
        aperture *= np.sinc(0.2 * (kx * rotation[0, 1] + ky * rotation[1, 1]))
        exact = np.array(
            [
                np.sum(
                    coeff
                    * aperture
                    * np.exp(
                        2j
                        * np.pi
                        * (
                            kx * (c[0] + (size - 1) * step / 2)
                            + ky * (c[1] + (size - 1) * step / 2)
                        )
                    )
                ).real
                for c in centres
            ]
        )
        errors.append(np.max(np.abs(sampled / exact - 1)))
    print("band_limited max relative cell errors:", errors)
    assert errors[1] < 0.01
    assert all(2.5 < a / b < 6 for a, b in pairwise(errors))


def test_band_cube_round_trip():
    """A band axis survives focal integration, dispersion and adjoint extraction."""
    renderer, ir, fp, count = _renderer(n=1, n_bands=2, fp=(4, 4))
    cube = focal_image(jnp.ones((count, *fp)), ir.fp_grid)
    assert cube.leading_axes == ("band",)
    spectra = spatial_sample(cube, ir)
    packed = renderer.channel_cube(spectra, cube.quantity)
    assert packed.leading_axes == ("band",)
    np.testing.assert_array_equal(renderer.channel_spectra(packed), spectra)
    extracted = renderer.adjoint(renderer.forward_spmv(cube))
    assert extracted.leading_axes == ("band",)


@pytest.mark.parametrize("lenslet_grid", [False, True])
def test_monochromatic_axis_refused(lenslet_grid):
    """Both focal and lenslet cubes distinguish band flux from spectral samples."""
    renderer, ir, _, count = _renderer(n=1, n_bands=2, fp=(4, 4))
    grid = ir.lenslet_grid if lenslet_grid else ir.fp_grid
    cube = Image(
        jnp.ones((count, *grid.shape)),
        grid,
        ("wavelength",),
        Measure.integral(),
        "e/s",
        "nearest",
    )
    with pytest.raises(
        ValueError, match=r"wavelength bands.*monochromatic wavelengths"
    ):
        if lenslet_grid:
            renderer.channel_spectra(cube)
        else:
            spatial_sample(cube, ir)
