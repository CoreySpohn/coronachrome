"""Contract tests for coronachrome.viz: geometry drawn is the operator's."""

import subprocess
import sys

import jax.numpy as jnp
import matplotlib
import numpy as np
import pytest
from conftest import bands_at, sky_grid
from hwoutils.testing import ulps
from optixstuff.disperser import LensletDisperser

matplotlib.use("Agg")

# Imported directly, not through importorskip: the test extra carries the viz
# extra, so a missing plotting stack must fail loudly rather than skip.
import eyepiece as ep
import matplotlib.pyplot as plt

from coronachrome import (
    IFSRenderer,
    analytic_psflet_pack,
    build_ir,
    viz,
)
from coronachrome.build import (
    detector_centroids,
    lenslet_cell_centers,
)

FP_SHAPE = (40, 48)  # (ny, nx), deliberately non-square
DET_SHAPE = (96, 128)
LAM = jnp.array([600.0, 630.0, 660.0, 690.0, 720.0])
FP_PX = 5.0
FP_GRID = sky_grid(FP_SHAPE, 0.2 / FP_PX)


def _disperser(**overrides):
    """A LensletDisperser with test defaults."""
    kwargs = dict(
        pitch_m=174e-6,
        sky_pitch_arcsec=0.2,
        pixsize_m=13e-6,
        angle_rad=float(np.arctan(0.5)),
        lam_ref_nm=660.0,
        pix_per_reselt=2.0,
        dispersion_coeffs=jnp.array([140.0, 0.0]),
        psflet_params=jnp.array([1.0]),
        psflet_ref_nm=660.0,
        grid_kind="square",
        n_lenslets=5,
        psflet_kind="gaussian",
        detector_shape=DET_SHAPE,
    )
    kwargs.update(overrides)
    return LensletDisperser(**kwargs)


@pytest.fixture(scope="module")
def setup():
    """A small square-grid disperser and its IR on non-square planes."""
    disperser = _disperser()
    ir = build_ir(
        disperser, fp_grid=sky_grid(FP_SHAPE, 0.2 / (FP_PX)), bands=bands_at(LAM)
    )
    return disperser, ir


@pytest.fixture(autouse=True)
def _close_figures():
    """Close every figure a test opened."""
    yield
    plt.close("all")


def _by_label(artists, label):
    """The single artist carrying ``label``."""
    matches = [a for a in artists if a.get_label() == label]
    assert len(matches) == 1, [a.get_label() for a in artists]
    return matches[0]


# -- import mechanics -------------------------------------------------------


def _run(code):
    """Run a snippet in a fresh interpreter."""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)


def test_base_install_imports_without_eyepiece():
    """The base package and its viz package import with eyepiece blocked."""
    result = _run(
        "import sys; sys.modules['eyepiece'] = None\n"
        "import coronachrome\n"
        "import coronachrome.viz\n"
        "assert 'matplotlib' not in sys.modules\n"
    )
    assert result.returncode == 0, result.stderr


def test_missing_eyepiece_names_the_viz_extra():
    """Touching a plot function without eyepiece names the viz extra."""
    result = _run(
        "import sys; sys.modules['eyepiece'] = None\n"
        "import coronachrome.viz\n"
        "try:\n"
        "    coronachrome.viz.plot_traces\n"
        "except ImportError as err:\n"
        "    assert 'coronachrome[viz]' in str(err), str(err)\n"
        "else:\n"
        "    raise SystemExit('expected ImportError')\n"
    )
    assert result.returncode == 0, result.stderr


def test_top_level_package_does_not_import_viz():
    """Importing coronachrome does not import the viz package."""
    result = _run(
        "import sys, coronachrome; assert 'coronachrome.viz' not in sys.modules"
    )
    assert result.returncode == 0, result.stderr


def test_dir_lists_the_exports():
    """dir() advertises the lazily exported plot functions."""
    assert {
        "footprint_box",
        "plot_channel_covariance",
        "plot_lenslet_cells",
        "plot_traces",
    } <= set(dir(viz))


# -- the ax-first contract --------------------------------------------------


def _calls(setup):
    """One call per view, each drawing into the given axes."""
    disperser, ir = setup
    cov = np.eye(LAM.shape[0]) + 0.3 * np.eye(LAM.shape[0], k=1)
    cov = cov + cov.T
    return [
        lambda ax: viz.plot_lenslet_cells(disperser, FP_GRID, channels=(12,), ax=ax),
        lambda ax: viz.plot_traces(ir, disperser, LAM, channels=(12, 17), ax=ax),
        lambda ax: viz.plot_channel_covariance(cov, wavelengths_nm=LAM, ax=ax),
    ]


@pytest.mark.parametrize("which", [0, 1, 2])
def test_draws_on_supplied_ax_without_global_state_change(setup, which):
    """A handed-in axes is drawn into and nothing global changes."""
    fig, axes = plt.subplots(1, 2, layout="constrained")
    widths = [a.get_position(original=True).width for a in axes]
    rc_before = dict(matplotlib.rcParams)
    figs_before = plt.get_fignums()
    plt.sca(axes[1])

    result = _calls(setup)[which](axes[0])

    assert isinstance(result, ep.PlotResult)
    assert result.ax is axes[0]
    assert result.fig is fig
    assert set(result.artists) <= ep.plot.ARTIST_KEYS
    assert plt.get_fignums() == figs_before
    assert plt.gca() is axes[1]
    assert dict(matplotlib.rcParams) == rc_before
    assert [a.get_position(original=True).width for a in axes] == widths


@pytest.mark.parametrize("which", [0, 1, 2])
def test_creates_its_own_figure_when_no_ax(setup, which):
    """With no axes, each view creates and returns its own figure."""
    result = _calls(setup)[which](None)
    assert isinstance(result, ep.PlotResult)
    assert result.ax.figure is result.fig


# -- entrance plane: cells and origins ---------------------------------------


def test_lenslet_grid_origin_is_drawn_at_declared_cube_center(setup):
    """The declared grid centre and the supplied optical centre are drawn."""
    disperser, _ = setup
    center = (21.25, 17.5)
    result = viz.plot_lenslet_cells(disperser, FP_GRID, optical_center_px=center)
    grid = _by_label(result.artists["lines"], "lenslet-grid origin")
    optical = _by_label(result.artists["lines"], "optical center")
    ny, nx = FP_SHAPE
    assert np.allclose(np.ravel(grid.get_data()), [(nx - 1) / 2.0, (ny - 1) / 2.0])
    assert np.allclose(np.ravel(optical.get_data()), center)


def test_no_optical_center_is_invented(setup):
    """Without optical_center_px no optical center is drawn."""
    disperser, _ = setup
    result = viz.plot_lenslet_cells(disperser, FP_GRID)
    labels = [a.get_label() for a in result.artists["lines"]]
    assert labels == ["lenslet-grid origin"]


def test_drawn_cells_are_the_cells_the_operator_integrates(setup):
    """Each outlined cell has the area, centroid and angle of its footprint.

    Six affine roundings at the grid extent bound the corner coordinates.
    Propagate that coordinate error through perimeter times corner distance
    for area, and through two endpoints divided by side length for angle.
    The centered shoelace sum allows twelve additional operations.
    """
    disperser, _ir = setup
    channels = (0, 7, 12, 24)
    result = viz.plot_lenslet_cells(disperser, FP_GRID, channels=channels)
    cx, cy = lenslet_cell_centers(disperser, FP_GRID)
    coordinate_tol = float(ulps(6, cx.dtype.type(max(FP_SHAPE))))
    corner_tol = np.sqrt(2) * coordinate_tol
    area_tol = 4 * FP_PX * corner_tol + float(ulps(12, cx.dtype.type(FP_PX**2)))
    angle_tol = 2 * corner_tol / FP_PX + float(ulps(1, cx.dtype.type(1)))
    for ch, patch in zip(channels, result.artists["ellipse"], strict=True):
        xy = patch.get_xy()[:4]
        center = xy.mean(axis=0)
        x, y = (xy - center).T
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        assert area == pytest.approx(FP_PX**2, abs=area_tol, rel=0)
        assert center == pytest.approx(
            [float(cx[ch]), float(cy[ch])], abs=coordinate_tol, rel=0
        )
        edge = xy[1] - xy[0]
        assert np.arctan2(edge[1], edge[0]) == pytest.approx(
            float(disperser.angle_rad), abs=angle_tol, rel=0
        )


def test_every_cell_outline_is_drawn_in_channel_order(setup):
    """One outline per channel, centered on the library's cell centers."""
    disperser, ir = setup
    result = viz.plot_lenslet_cells(disperser, FP_GRID)
    paths = result.artists["collection"].get_paths()
    assert len(paths) == ir.n_channels
    cx, cy = lenslet_cell_centers(disperser, FP_GRID)
    centers = np.array([p.vertices[:4].mean(axis=0) for p in paths])
    assert np.allclose(centers, np.stack([cx, cy], axis=1))


def test_bare_centers_door_matches_the_disperser_door(setup):
    """Bare cell centers draw the same cells as the descriptor."""
    disperser, _ = setup
    cx, cy = lenslet_cell_centers(disperser, FP_GRID)
    a = viz.plot_lenslet_cells(disperser, FP_GRID, channels=(3,))
    b = viz.plot_lenslet_cells(
        np.stack([cx, cy], axis=1),
        FP_GRID,
        fp_px_per_lenslet=FP_PX,
        angle_rad=disperser.angle_rad,
        channels=(3,),
    )
    assert np.allclose(
        a.artists["ellipse"][0].get_xy(), b.artists["ellipse"][0].get_xy()
    )
    with pytest.raises(ValueError, match="angle_rad"):
        viz.plot_lenslet_cells(np.stack([cx, cy], axis=1), FP_GRID)


def test_cube_image_is_band_summed_or_one_plane(setup):
    """A cube is band-summed by default, or one plane is drawn."""
    disperser, _ = setup
    cube = np.ones((3, *FP_SHAPE)) * np.array([1.0, 2.0, 4.0])[:, None, None]
    summed = viz.plot_lenslet_cells(disperser, FP_GRID, image=cube)
    plane = viz.plot_lenslet_cells(disperser, FP_GRID, image=cube, plane=2)
    assert np.allclose(summed.artists["image"].get_array(), 7.0)
    assert np.allclose(plane.artists["image"].get_array(), 4.0)


# -- detector plane: traces, centroids, origin --------------------------------


def test_trace_origin_is_drawn_at_geometric_detector_center(setup):
    """The trace origin sits at ((nx-1)/2, (ny-1)/2)."""
    disperser, ir = setup
    result = viz.plot_traces(ir, disperser, LAM, channels=(12,))
    origin = _by_label(result.artists["lines"], "detector trace origin")
    ny, nx = DET_SHAPE
    assert np.allclose(np.ravel(origin.get_data()), [(nx - 1) / 2.0, (ny - 1) / 2.0])


def test_drawn_centroids_equal_the_library_centroids(setup):
    """Marked centroids equal detector_centroids for the same inputs."""
    disperser, ir = setup
    channels = (12, 17)
    marked = np.array([0, 2, 4])
    result = viz.plot_traces(ir, disperser, LAM, channels=channels, marked=marked)
    xc, yc = detector_centroids(disperser, LAM)
    expected = np.concatenate(
        [np.stack([xc[ch, marked], yc[ch, marked]], axis=1) for ch in channels]
    )
    assert np.allclose(result.artists["scatter"].get_offsets(), expected)


def test_centroids_follow_the_documented_dispersion_law(setup):
    """Lenslet (0, 0): x = nx/2 + c1 log(lambda/lam_ref), y = ny/2."""
    disperser, ir = setup
    center = 12  # lenslet-index (0, 0) on a 5 x 5 square grid
    result = viz.plot_traces(ir, disperser, LAM, channels=(center,))
    ny, nx = DET_SHAPE
    lam = np.asarray(LAM)
    expected_x = (nx - 1) / 2.0 + 140.0 * np.log(lam / 660.0)
    offsets = result.artists["scatter"].get_offsets()
    assert np.allclose(offsets[:, 0], expected_x)
    assert np.allclose(offsets[:, 1], (ny - 1) / 2.0)
    assert np.all(np.diff(offsets[:, 0]) > 0)  # longer wavelength, larger x


def test_template_correction_moves_markers_off_the_geometric_trace():
    """The correction shifts the markers, and host centroids set pixel support."""
    disperser = _disperser(psflet_kind="template")
    shift = np.zeros((1, LAM.shape[0], 2))
    shift[0, :, 1] = 0.75  # +0.75 px along y at every wavelength
    pack = analytic_psflet_pack(
        "gaussian",
        jnp.array([1.0]),
        LAM.at[0].add(-1e-3).at[-1].add(1e-3),
        psflet_ref_nm=660.0,
        centroids=shift,
    )
    ir = build_ir(
        disperser,
        psflet_pack=pack,
        fp_grid=sky_grid(FP_SHAPE, 0.2 / (FP_PX)),
        bands=bands_at(LAM),
    )
    result = viz.plot_traces(ir, disperser, LAM, channels=(12,), psflet_pack=pack)
    trace = _by_label(result.artists["lines"], "lenslet 12 trace")
    markers = result.artists["scatter"].get_offsets()
    assert np.allclose(markers[:, 0], trace.get_xdata())
    assert np.allclose(markers[:, 1] - trace.get_ydata(), 0.75)
    # Lenslet 12 is at the layout origin. The center band's x coordinate is
    # exactly 63.5 px in the host geometry and rounds to the even column 64.
    waves = np.array([band.geometric_center_nm for band in ir.bands])
    expected_x = 63.5 + 140 * np.log(waves / 660.0)
    expected_y = 47.5 + 0.75
    assert np.allclose(markers[:, 0], expected_x)
    assert np.allclose(markers[:, 1], expected_y)
    rows = np.asarray(ir.det_rows[12])
    center_pixel = rows[:, rows.shape[1] // 2]
    cy, cx = np.divmod(center_pixel, DET_SHAPE[1])
    np.testing.assert_array_equal(cx, np.rint(expected_x))
    np.testing.assert_array_equal(cy, np.rint(expected_y))


def test_footprint_image_is_the_forward_operator_applied_to_unit_spectra(setup):
    """The detector image is H applied to unit spectra in the channels."""
    disperser, ir = setup
    channels = (12, 13)
    result = viz.plot_traces(
        ir, disperser, LAM, channels=channels, floor=1e-30, vmin=1e-30
    )
    z = jnp.zeros((ir.n_channels, ir.n_bands)).at[jnp.array(channels)].set(1.0)
    expected = (IFSRenderer(ir).dispersion_operator @ z.reshape(-1)).reshape(DET_SHAPE)
    drawn = np.asarray(result.artists["image"].get_array())
    assert np.allclose(drawn, np.clip(np.asarray(expected), 1e-30, None))


def test_bare_image_and_centroids_door(setup):
    """A bare image and centroid pair draw without an IR or descriptor."""
    disperser, _ = setup
    xc, yc = detector_centroids(disperser, LAM)
    image = np.random.default_rng(0).random(DET_SHAPE)
    result = viz.plot_traces(
        image, (xc, yc), LAM, channels=(12,), trace_origin_px=(64.0, 48.0)
    )
    origin = _by_label(result.artists["lines"], "detector trace origin")
    assert np.allclose(np.ravel(origin.get_data()), [64.0, 48.0])
    assert np.allclose(result.artists["scatter"].get_offsets()[:, 0], xc[12])


# -- the wavelength-scan updater --------------------------------------------


def _snapshot(result):
    """Everything the updater must leave unchanged."""
    ax = result.ax
    image = result.artists["image"]
    return {
        "image": np.array(image.get_array()),
        "clim": image.get_clim(),
        "xlim": ax.get_xlim(),
        "ylim": ax.get_ylim(),
        "lines": [np.array(ln.get_xydata()) for ln in result.artists["lines"]],
        "scatter": np.array(result.artists["scatter"].get_offsets()),
        "edge": _by_label(result.artists["ellipse"], "detector edge").get_bbox(),
        "n_children": len(ax.get_children()),
    }


def test_update_moves_only_the_declared_artists(setup):
    """update(k) moves the highlight, footprint box and readout only."""
    disperser, ir = setup
    ch = 12
    result = viz.plot_traces(ir, disperser, LAM, channels=(ch, 17), scan_index=0)
    before = _snapshot(result)
    readout = _by_label(result.artists["text"], "scan readout")
    box = _by_label(result.artists["ellipse"], "scan footprint")
    text_before = readout.get_text()

    result.update(3)

    xc, yc = detector_centroids(disperser, LAM)
    assert np.allclose(
        np.ravel(result.artists["line"].get_data()), [xc[ch, 3], yc[ch, 3]]
    )
    assert readout.get_text() != text_before and "690 nm" in readout.get_text()
    # the box frames the 7 x 7 footprint window (half = 3) around the centroid
    assert box.get_width() == pytest.approx(7.0)
    assert box.get_height() == pytest.approx(7.0)
    assert box.get_x() == pytest.approx(float(np.round(xc[ch, 3])) - 3.5)
    assert box.get_y() == pytest.approx(float(np.round(yc[ch, 3])) - 3.5)

    after = _snapshot(result)
    assert np.array_equal(after["image"], before["image"])
    assert after["clim"] == before["clim"]
    assert after["xlim"] == before["xlim"] and after["ylim"] == before["ylim"]
    for a, b in zip(after["lines"], before["lines"], strict=True):
        assert np.array_equal(a, b)
    assert np.array_equal(after["scatter"], before["scatter"])
    assert np.allclose(after["edge"].bounds, before["edge"].bounds)
    assert after["n_children"] == before["n_children"]


def test_scan_box_on_a_clipped_trace_stays_on_the_detector():
    """A footprint cut by the detector edge frames only its on-detector pixels.

    Lenslet-index (-2, 2) on a 60 x 80 detector runs off the left edge: its
    600 nm footprint is wholly off, its 630 nm footprint is cut, and its
    660 nm footprint is whole.
    """
    det_shape = (60, 80)
    disperser = _disperser(detector_shape=det_shape)
    with pytest.warns(UserWarning, match="fell off the detector"):
        ir = build_ir(
            disperser, fp_grid=sky_grid(FP_SHAPE, 0.2 / (FP_PX)), bands=bands_at(LAM)
        )
    ch, half = 4, 3
    result = viz.plot_traces(ir, disperser, LAM, channels=(ch,), scan_index=0)
    box = _by_label(result.artists["ellipse"], "scan footprint")
    assert not box.get_visible()  # 600 nm: nothing reaches the detector

    xc, _ = detector_centroids(disperser, LAM)
    for k in (1, 2):
        result.update(k)
        assert box.get_visible()
        assert box.get_width() <= 2 * half + 1
        assert box.get_height() <= 2 * half + 1
        assert box.get_x() >= -0.5
        assert box.get_x() + box.get_width() <= det_shape[1] - 0.5
        right = np.round(float(xc[ch, k])) + half + 0.5
        assert box.get_x() + box.get_width() == pytest.approx(right)
    assert box.get_width() == 2 * half + 1  # 660 nm is whole
    result.update(0)
    assert not box.get_visible()


def test_no_scan_means_no_updater(setup):
    """Without scan_index there is no highlight and no updater."""
    disperser, ir = setup
    result = viz.plot_traces(ir, disperser, LAM, channels=(12,))
    assert result.update is None
    assert "line" not in result.artists


def test_update_records_through_eyepiece(setup, tmp_path):
    """The updater drives an eyepiece recording frame by frame."""
    disperser, ir = setup
    result = viz.plot_traces(ir, disperser, LAM, channels=(12,), scan_index=0)
    path = tmp_path / "scan.gif"
    with ep.record(result.fig, str(path), fps=5, dpi=40) as rec:
        for k in range(LAM.shape[0]):
            result.update(k)
            rec.frame()
    assert path.stat().st_size > 0


# -- footprint box --------------------------------------------------------------


def _weighted_pixels(ir, channel, index):
    """Detector ``(x, y)`` of every footprint pixel that carries weight."""
    rows = np.asarray(ir.det_rows[channel, index])
    rows = rows[np.asarray(ir.det_vals[channel, index]) > 0]
    ys, xs = np.divmod(rows, ir.det_shape[1])
    return xs, ys


def test_footprint_box_is_the_tight_pixel_edge_box_of_the_weighted_pixels(setup):
    """Every weighted pixel lies inside the box, and each edge touches one."""
    _, ir = setup
    for ch, k in ((12, 0), (12, 4), (17, 2)):
        x0, y0, w, h = viz.footprint_box(ir, ch, k)
        xs, ys = _weighted_pixels(ir, ch, k)
        assert x0 == xs.min() - 0.5 and x0 + w == xs.max() + 0.5
        assert y0 == ys.min() - 0.5 and y0 + h == ys.max() + 0.5


def test_footprint_box_is_the_box_plot_traces_draws(setup):
    """The public box and the scan footprint rectangle agree at every bin."""
    disperser, ir = setup
    result = viz.plot_traces(ir, disperser, LAM, channels=(17,), scan_index=0)
    box = _by_label(result.artists["ellipse"], "scan footprint")
    for k in range(LAM.shape[0]):
        result.update(k)
        drawn = (box.get_x(), box.get_y(), box.get_width(), box.get_height())
        assert drawn == viz.footprint_box(ir, 17, k)


def test_footprint_box_keeps_only_the_on_detector_part():
    """A clipped footprint is boxed on the detector; a lost one is None."""
    det_shape = (60, 80)
    disperser = _disperser(detector_shape=det_shape)
    with pytest.warns(UserWarning, match="fell off the detector"):
        ir = build_ir(
            disperser, fp_grid=sky_grid(FP_SHAPE, 0.2 / (FP_PX)), bands=bands_at(LAM)
        )
    assert viz.footprint_box(ir, 4, 0) is None  # 600 nm: wholly off
    x0, _, w, _ = viz.footprint_box(ir, 4, 1)  # 630 nm: cut at the left edge
    assert x0 == -0.5
    assert w < 7


# -- stretch, colormap, and mark halos ----------------------------------------


def _decades(result):
    """Dynamic range of a result's log norm, in decades."""
    norm = result.artists["image"].norm
    return np.log10(norm.vmax / norm.vmin)


def _scene():
    """A positive entrance image on FP_SHAPE."""
    yy, xx = np.mgrid[: FP_SHAPE[0], : FP_SHAPE[1]]
    return np.exp(-((xx - 24.0) ** 2 + (yy - 20.0) ** 2) / 50.0)


@pytest.mark.parametrize("decades", [None, 2, 5.5])
def test_log_stretch_spans_the_stated_decades(setup, decades):
    """The returned norm spans ``decades`` below the peak (default 4 and 3)."""
    disperser, ir = setup
    kw = {} if decades is None else {"decades": decades}
    cells = viz.plot_lenslet_cells(disperser, FP_GRID, image=_scene(), **kw)
    traces = viz.plot_traces(ir, disperser, LAM, channels=(12,), **kw)
    assert _decades(cells) == pytest.approx(4 if decades is None else decades)
    assert _decades(traces) == pytest.approx(3 if decades is None else decades)
    peak = float(np.max(np.asarray(traces.artists["image"].get_array())))
    assert traces.artists["image"].norm.vmax == pytest.approx(peak)


def test_an_absolute_floor_overrides_decades(setup):
    """With floor given, the norm starts at the floor whatever decades says."""
    disperser, ir = setup
    result = viz.plot_traces(ir, disperser, LAM, channels=(12,), floor=1e-6, decades=1)
    assert result.artists["image"].norm.vmin == pytest.approx(1e-6)


@pytest.mark.parametrize("bad", [0, -1.0])
def test_decades_must_be_positive(setup, bad):
    """A zero or negative stretch is refused, not drawn as an empty norm."""
    disperser, ir = setup
    with pytest.raises(ValueError, match="decades"):
        viz.plot_traces(ir, disperser, LAM, channels=(12,), decades=bad)


def test_cmap_is_applied_and_defaults_are_kept(setup):
    """The cmap option sets the image colormap; None keeps each default."""
    import hwostyle

    disperser, ir = setup
    traces = viz.plot_traces(ir, disperser, LAM, channels=(12,), cmap="magma")
    cells = viz.plot_lenslet_cells(disperser, FP_GRID, image=_scene(), cmap="magma")
    assert traces.artists["image"].get_cmap().name == "magma"
    assert cells.artists["image"].get_cmap().name == "magma"

    default = viz.plot_traces(ir, disperser, LAM, channels=(12,))
    readouts = hwostyle.cmaps.readouts
    name = readouts if isinstance(readouts, str) else readouts.name
    assert default.artists["image"].get_cmap().name == name


def _stroked(artist):
    """Whether ``artist`` is drawn with a stroke path effect."""
    from matplotlib import patheffects

    return any(
        isinstance(e, patheffects.withStroke) for e in artist.get_path_effects() or ()
    )


@pytest.mark.parametrize("halo", [False, True])
def test_halo_marks_strokes_the_source_colored_marks_only(setup, halo):
    """halo_marks strokes traces, centroids and the scan box, nothing else."""
    disperser, ir = setup
    result = viz.plot_traces(
        ir, disperser, LAM, channels=(12, 17), scan_index=1, halo_marks=halo
    )
    ellipses = result.artists["ellipse"]
    marks = [
        _by_label(result.artists["lines"], "lenslet 12 trace"),
        _by_label(result.artists["lines"], "lenslet 17 trace"),
        result.artists["scatter"],
        _by_label(ellipses, "scan footprint"),
    ]
    assert all(_stroked(m) == halo for m in marks)
    assert not _stroked(_by_label(ellipses, "detector edge"))
    # The reference markers carry their own halo either way.
    assert _stroked(_by_label(result.artists["lines"], "detector trace origin"))
    assert _stroked(result.artists["line"])


# -- show: building a view up part by part ----------------------------------

CELL_LABELS = {
    "cells": [],  # the one PolyCollection, found as artists["collection"]
    "lenslets": ["lenslet 12", "lenslet 17"],
    "lenslet_labels": ["lenslet 12 label", "lenslet 17 label"],
    "reference_marks": ["optical center", "lenslet-grid origin"],
    "reference_labels": ["optical center label", "lenslet-grid origin label"],
}
TRACE_LABELS = {
    "traces": ["lenslet 12 trace", "lenslet 17 trace"],
    "centroids": ["PSFlet centroids"],
    "wavelength_labels": ["600 nm label", "720 nm label"],
    "detector_edge": ["detector edge"],
    "reference_marks": ["detector trace origin"],
    "reference_labels": ["detector trace origin label"],
    "scan_marker": ["scan centroid"],
    "scan_box": ["scan footprint"],
    "readout": ["scan readout"],
}


def _part_artists(result, labels):
    """The artists of a result carrying one of ``labels``."""
    if not labels:
        return [result.artists["collection"]]
    return [a for a in _all_artists(result) if a.get_label() in labels]


def _all_artists(result):
    """Every artist in a result, flattened."""
    out = []
    for key, value in result.artists.items():
        if key != "cbar":
            out.extend(value if isinstance(value, list) else [value])
    return out


def _cells(setup, **kw):
    """The entrance view with every part it can draw."""
    disperser, _ = setup
    return viz.plot_lenslet_cells(
        disperser,
        FP_GRID,
        image=_scene(),
        channels=(12, 17),
        optical_center_px=(23.5, 19.5),
        **kw,
    )


def _traces(setup, **kw):
    """The detector view with every part it can draw."""
    disperser, ir = setup
    return viz.plot_traces(ir, disperser, LAM, channels=(12, 17), scan_index=2, **kw)


def test_part_names_are_the_documented_tuples():
    """The part tuples name exactly the parts the views document."""
    from coronachrome.viz import lenslets

    assert lenslets.CELL_PARTS == tuple(CELL_LABELS)
    assert lenslets.TRACE_PARTS == tuple(TRACE_LABELS)


@pytest.mark.parametrize("draw", [_cells, _traces])
def test_show_none_draws_every_part(setup, draw):
    """With show None nothing the view creates is hidden."""
    assert all(a.get_visible() for a in _all_artists(draw(setup)))


@pytest.mark.parametrize(
    ("draw", "labels"), [(_cells, CELL_LABELS), (_traces, TRACE_LABELS)]
)
def test_a_left_out_part_is_created_hidden_and_nothing_else_is(setup, draw, labels):
    """Leaving one part out hides its artists only; all stay in the result."""
    n_full = len(_all_artists(draw(setup)))
    for part, names in labels.items():
        result = draw(setup, show=[p for p in labels if p != part])
        drawn = _all_artists(result)
        assert len(drawn) == n_full
        mine = _part_artists(result, names)
        assert len(mine) == max(len(names), 1)
        assert not any(a.get_visible() for a in mine)
        assert all(a.get_visible() for a in drawn if a not in mine)


@pytest.mark.parametrize("draw", [_cells, _traces])
def test_unknown_part_is_refused(setup, draw):
    """A misspelled part raises rather than silently drawing everything."""
    with pytest.raises(ValueError, match="unknown show part"):
        draw(setup, show=("labels",))


def test_one_part_name_is_accepted_as_a_string(setup):
    """A single part name is accepted in place of an iterable."""
    result = _cells(setup, show="reference_marks")
    marks = [a for a in _all_artists(result) if a is not result.artists["image"]]
    visible = {a.get_label() for a in marks if a.get_visible()}
    assert visible == {"optical center", "lenslet-grid origin"}


def test_hidden_scan_parts_still_follow_the_scan(setup):
    """Hidden scan parts follow update; a left-out scan box stays hidden."""
    result = _traces(setup, show=("traces", "centroids"))
    marker = result.artists["line"]
    box = _by_label(result.artists["ellipse"], "scan footprint")
    readout = _by_label(result.artists["text"], "scan readout")
    for k in range(LAM.shape[0]):
        result.update(k)
        assert not marker.get_visible()
        assert not box.get_visible()
        assert not readout.get_visible()
        drawn = (box.get_x(), box.get_y(), box.get_width(), box.get_height())
        assert drawn == viz.footprint_box(setup[1], 12, k)
        assert f"{float(LAM[k]):.0f} nm" in readout.get_text()


# -- channel covariance -------------------------------------------------------


def test_correlation_view_normalizes_and_pins_the_scale():
    """Correlation is cov / sqrt(d d^T) on a norm fixed to [-1, 1]."""
    cov = np.array([[4.0, -1.0], [-1.0, 1.0]])
    result = viz.plot_channel_covariance(cov, wavelengths_nm=[600.0, 650.0])
    drawn = np.asarray(result.artists["image"].get_array())
    assert np.allclose(drawn, [[1.0, -0.5], [-0.5, 1.0]])
    assert result.artists["image"].get_clim() == (-1.0, 1.0)
    labels = [t.get_text() for t in result.ax.get_xticklabels()]
    assert labels == ["600", "650"]


def test_covariance_view_selects_a_block_and_updates_under_one_norm():
    """A stacked block is selected and updates keep the first norm."""
    stack = np.stack([np.eye(3) * 2.0, np.eye(3) * 5.0])
    result = viz.plot_channel_covariance(stack, block=1, correlation=False)
    assert result.artists["image"].get_clim() == (-5.0, 5.0)
    result.update(stack * 10.0)
    assert result.artists["image"].get_clim() == (-5.0, 5.0)
    assert np.allclose(np.diagonal(result.artists["image"].get_array()), 50.0)
    with pytest.raises(ValueError, match="block"):
        viz.plot_channel_covariance(stack)


def test_multi_lenslet_covariance_draws_block_separators():
    """A multi-lenslet matrix gets block separators and labels."""
    lam = [600.0, 650.0, 700.0]
    cov = np.eye(6) + 0.2 * np.eye(6, k=3) + 0.2 * np.eye(6, k=-3)
    result = viz.plot_channel_covariance(
        cov, wavelengths_nm=lam, channel_labels=["lenslet 12", "lenslet 13"]
    )
    positions = sorted(
        {float(np.ravel(ln.get_xdata())[0]) for ln in result.artists["lines"]}
        | {float(np.ravel(ln.get_ydata())[0]) for ln in result.artists["lines"]}
    )
    assert 2.5 in positions
    assert [t.get_text() for t in result.artists["text"]] == [
        "lenslet 12",
        "lenslet 13",
    ]
    with pytest.raises(ValueError, match="multiple"):
        viz.plot_channel_covariance(np.eye(5), wavelengths_nm=lam)


def test_covariance_orientation_is_row_up_column_right():
    """Entry [i, j] is drawn at x = j, y = i, and each label sits on its block.

    An asymmetric matrix pins the orientation: a transpose or a flipped
    origin would move the one nonzero off-diagonal entry.
    """
    lam = [600.0, 650.0, 700.0]
    cov = np.eye(6)
    cov[4, 1] = 0.5  # row 4 (lenslet B, 650 nm), column 1 (lenslet A, 650 nm)
    result = viz.plot_channel_covariance(
        cov, wavelengths_nm=lam, correlation=False, channel_labels=["A", "B"]
    )
    image = result.artists["image"]
    assert np.array_equal(np.asarray(image.get_array()), cov)
    assert image.origin == "lower"
    x0, x1, y0, y1 = image.get_extent()
    assert x0 < x1 and y0 < y1
    ylim = result.ax.get_ylim()
    assert ylim[0] < ylim[1]
    for b, text in enumerate(result.artists["text"]):
        x, y = text.get_position()
        assert b * 3 - 0.5 < x < (b + 1) * 3 - 0.5
        assert b * 3 - 0.5 < y < (b + 1) * 3 - 0.5


@pytest.mark.float64_only(reason="GLS spectrum covariance requires float64")
def test_spectrum_covariance_output_plots_directly(setup):
    """spectrum_covariance output plots with unit diagonal correlation."""
    from coronachrome import spectrum_covariance

    _, ir = setup
    cov = spectrum_covariance(IFSRenderer(ir), channels=jnp.array([12]))
    result = viz.plot_channel_covariance(cov, block=0, wavelengths_nm=LAM)
    drawn = np.asarray(result.artists["image"].get_array())
    assert np.allclose(np.diagonal(drawn), 1.0)
