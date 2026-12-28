"""A cube of spectra against dense matrices, drawn frames and a closed form."""

import math
from dataclasses import replace

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.status import REJECTED, is_unknown
from optixstuff import FramePlan
from optixstuff.light import BandRule, Image, Passband
from optixstuff.spectral import Band
from optixstuff.spectrum import SourceResponse
from priorities import Gaussian, GridNoise, ReadOffsets
from scipy.special import erf

from coronachrome import cube, lenslets, measure
from coronachrome.cube import extract_cube, lenslet_response
from coronachrome.lenslets import LensletSpectrograph
from coronachrome.measure import measure_spectrum
from coronachrome.places import SpotPlaces, lattice
from coronachrome.spots import RoundSpots

pytestmark = pytest.mark.float64_only(reason="extraction needs 64 bits")
BAND, PLAN, ANGLE = Band(600.0, 720.0), FramePlan(100.0, 1), math.atan(0.5)
EDGES = np.geomspace(600.0, 720.0, 8)
EDGES[[0, -1]] = 600.0, 720.0
RULE = BandRule.from_band(BAND, order=6, breaks_nm=EDGES[1:-1])
SIDE, PITCH, WAY = (64, 70), 5.5, 50.0
"""Pixels, pixels between lenslets, and pixels per unit of log(wavelength)."""


def share():
    """Uneven lenslets, and one that is dark."""
    share = np.random.default_rng(0).uniform(0.7, 1.2, (5, 5))
    share[4, 0] = 0.0
    return share


def setup(camera, noise_e=3.0, shape=SIDE):
    """Return a detector for a camera, and what light on its lenslets gives there."""
    hardware = DetectorHardware(
        pixel_scale_arcsec=camera.pixel_arcsec,
        shape=shape,
        qe=1.0,
        read_noise_e_rms=noise_e,
    )
    chip = IntegratingDetector(hardware, oversample=2, offset_e=40.0)
    gain = 100.0 * RULE.weights_nm
    return chip, lenslet_response(camera, chip, RULE, gain, PLAN, edges_nm=EDGES)


@pytest.fixture(scope="module")
def crowded():
    """Five by five lenslets whose spectra lie 2.5 pixels apart, and their columns.

    The columns are the light of each channel and lenslet in each pixel, from integrals
    of Gaussians and without the camera, shape (pixels, channels, 25).
    """
    places = SpotPlaces.straight(PITCH, (1.5, WAY), 660.0)
    spots = RoundSpots(0.85, 660.0)
    camera = LensletSpectrograph(BAND, 5, 0.01, ANGLE, places, spots, share())
    chip, response = setup(camera)
    x, y = (PITCH * np.ravel(at) for at in lattice(5, ANGLE, xp=np))

    def part(center, count, sigma):
        away = np.arange(count)[:, None] - (count - 1) / 2 - center
        ends = [erf((away + half) / (math.sqrt(2) * sigma)) for half in (0.5, -0.5)]
        return (ends[0] - ends[1]) / 2

    columns = np.zeros((*SIDE, 7, 25))
    channel = np.searchsorted(EDGES, RULE.nodes_nm) - 1
    for c, nm, weight in zip(channel, RULE.nodes_nm, RULE.weights_nm, strict=True):
        sigma, along = 0.85 * nm / 660, 1.5 + WAY * math.log(nm / 660)
        up, across = part(y, SIDE[0], sigma), part(x + along, SIDE[1], sigma)
        spots = np.einsum("yl,xl,l->yxl", up, across, share().ravel())
        columns[:, :, c] += 100 * weight * spots
    return camera, chip, response, columns.reshape(-1, 7, 25)


def bright_and_dim():
    """Spectra of the lenslets: one a hundred times as bright as the one below it."""
    flux = np.random.default_rng(1).uniform(0.05, 0.15, (7, 5, 5))
    flux[:, 2, 2] *= 100
    flux[:, 0, 4] *= 100
    return flux


@vv.case("cube-likelihood", "code-verification")
def test_the_cube_is_the_dense_least_squares_fit(crowded):
    """Fluxes and covariances of 24 lenslets against the inverse of the whole matrix.

    A noisy frame with bad pixels. Fluxes agree to 1e-5 of their errors. Fails if a
    neighbor is left out of the fit (some fluxes are then off by 10 errors), if the
    share of a lenslet counts twice, if a bad pixel is read, also one that only the law
    knows of, or if the covariance is that of a lenslet without neighbors.
    """
    _, chip, response, columns = crowded
    flux = bright_and_dim()
    light = np.einsum("pcl,cl->p", columns, flux.reshape(7, 25)).reshape(SIDE)
    np.testing.assert_allclose(response.frame(flux), light, atol=1e-5 * light.max())
    # A channel that a cube calls unknown leaves no hole in the model of its frame.
    unknown = np.where(flux == flux.max(), np.nan, flux)
    assert np.all(np.isfinite(response.frame(unknown)))
    law = chip.law(jnp.asarray(light), PLAN, 0)
    law = replace(law, mean=jnp.full((1, *SIDE), 40.0))
    data = np.array(chip.draw(jax.random.key(0), jnp.asarray(light), PLAN))
    words = np.zeros(SIDE, np.int32)
    words[30:33, 33], words[20, 40] = REJECTED, REJECTED
    data[words != 0] = np.nan
    seen = np.where(np.arange(SIDE[1]) == 40, 0, words)
    told = replace(law, status=jnp.asarray(words - seen)[None])
    cube = extract_cube(told, data, seen, response)

    dense = columns.reshape(-1, 175)
    live = dense.any(axis=0)
    good = words.ravel() == 0
    dense, left = dense[good][:, live], (data - 40.0).ravel()[good]
    weight = 1 / np.asarray(law.noise.variance)[0].ravel()[good]
    covariance = np.linalg.inv((dense.T * weight) @ dense)
    due = covariance @ (dense.T @ (weight * left))
    errors = np.sqrt(np.diag(covariance))
    found = np.asarray(cube.flux).ravel()
    np.testing.assert_allclose((found[live] - due) / errors, 0, atol=1e-5)
    # Neighbors of neighbors are held, which leaves 2e-3 of a variance here.
    np.testing.assert_allclose(np.ravel(cube.errors)[live], errors, rtol=1e-3)
    whole = np.full((175, 175), np.nan)
    whole[np.ix_(live, live)] = covariance
    whole = whole.reshape(7, 25, 7, 25)
    for j, i in ((2, 2), (1, 2), (0, 4)):
        block = whole[:, 5 * j + i, :, 5 * j + i]
        size = np.sqrt(np.outer(np.diag(block), np.diag(block)))
        np.testing.assert_allclose(
            cube.covariance[j, i] / size, block / size, atol=2e-3
        )
        assert np.all(np.diag(block, 1) < 0)
    # What a pixel does to one flux is a row of the dense solution.
    slope = jax.grad(lambda d: extract_cube(law, d, words, response).flux[3, 1, 2])
    row = np.zeros(SIDE)
    entry = np.flatnonzero(np.flatnonzero(live) == 3 * 25 + 7)[0]
    row.ravel()[good] = covariance[entry] @ (dense.T * weight)
    slopes = np.asarray(slope(jnp.asarray(data)))
    np.testing.assert_allclose(slopes, row, atol=1e-6 * abs(row).max())
    # The dark lenslet is not known, and says so.
    assert np.isnan(cube.flux[:, 4, 0]).all() and np.all(cube.status[:, 4, 0])
    assert np.isinf(np.diag(cube.covariance[4, 0])).all()
    assert np.sum(cube.status != 0) == 7


@vv.case("cube-scatter", "code-verification")
def test_the_errors_are_the_scatter_of_the_cube(crowded):
    """200 frames with photon and read noise: a bright, a dim and a crowded lenslet.

    The whitened misses of each lenslet have 1,400 entries, so their mean square is
    known to 4 percent and their mean to 0.03. Both have to be within five of these
    errors. Fails if the light of a bright neighbor stays in a dim spectrum, or if the
    quoted errors are off by 10 percent.
    """
    _, chip, response, _ = crowded
    flux = bright_and_dim()
    light = response.frame(flux)
    law = replace(chip.law(light, PLAN, 0), mean=jnp.full((1, *SIDE), 40.0))
    words = jnp.zeros(SIDE, jnp.int32)

    def one(key):
        cube = extract_cube(law, chip.draw(key, light, PLAN), words, response)
        return cube.flux, cube.covariance

    found, covariance = jax.lax.map(one, jax.random.split(jax.random.key(0), 200))
    for j, i in ((2, 2), (0, 1), (1, 2)):  # bright, dim, dim beside the bright one
        root = np.linalg.cholesky(np.asarray(covariance[0, j, i]))
        miss = np.asarray(found[:, :, j, i]) - flux[:, j, i]
        white = np.linalg.solve(root, miss.T)
        assert abs(np.mean(white)) < 5 / math.sqrt(1400)
        assert abs(np.mean(white**2) - 1) < 5 * math.sqrt(2 / 1400)


@vv.case("cube-crowding", "code-verification")
@pytest.mark.parametrize("sigmas_apart", [2.6, 3.5])
def test_what_a_neighbor_costs(sigmas_apart):
    """Two spectra side by side under even noise, against ``1 / sqrt(1 - r**2)``.

    ``r`` is what two round spots share, ``exp(-d**2 / 4)`` for a distance of ``d``
    standard deviations. Fails if the loss is that of the variance or of one channel.
    """
    band, sigma = Band(655.0, 665.0), 1.0
    # A pixel adds its own width to that of a spot.
    pitch = sigmas_apart * math.sqrt(sigma**2 + 1 / 12)
    places = SpotPlaces.straight(pitch, (0.0, 600.0), 660.0)
    only = np.array([[1.0, 1.0], [0.0, 0.0]])
    camera = LensletSpectrograph(
        band, 2, 0.01, math.pi / 2, places, RoundSpots(sigma, 660.0), only
    )
    chip = IntegratingDetector(
        DetectorHardware(
            pixel_scale_arcsec=camera.pixel_arcsec,
            shape=(41, 51),
            qe=1.0,
            read_noise_e_rms=3.0,
        ),
        oversample=2,
    )
    rule = camera.rule(band)
    edges = np.linspace(655.0, 665.0, 5)
    response = lenslet_response(
        camera, chip, rule, rule.weights_nm, PLAN, edges_nm=edges
    )
    law = chip.law(jnp.zeros((41, 51)), PLAN, 0)
    blank = np.zeros((41, 51))
    cube = extract_cube(law, blank, blank.astype(np.int32), response)
    due = 1 / math.sqrt(1 - math.exp(-(sigmas_apart**2) / 2))
    np.testing.assert_allclose(cube.loss[:, 0], due, rtol=2e-3)


@vv.case("cube-source", "code-verification")
def test_a_source_from_the_cube_and_from_the_frame(crowded):
    """One source over nine lenslets: the cube holds what the fit of the frame finds.

    The best mean of the lenslets, each with its covariance, has the errors of
    ``measure_spectrum`` to 5 percent. It takes neighbors as independent, which costs
    this in spectra that lie 2.5 pixels apart, and nothing in ones 6 apart. Fails if the
    cube has another unit than the spectrum of a source, or if it loses light.
    """
    camera, chip, response, _ = crowded
    x, y = lattice(5, 0.0, xp=np)
    part = np.exp(-(x**2 + y**2) / (2 * 0.9**2)) / (2 * math.pi * 0.9**2)
    truth = np.linspace(2.0, 3.0, 7)
    light = response.frame(np.multiply.outer(truth, part))
    law = replace(chip.law(light, PLAN, 0), mean=jnp.full((1, *SIDE), 40.0))
    data = chip.draw(jax.random.key(0), light, PLAN)
    words = np.zeros(SIDE, np.int32)
    cube = extract_cube(law, data, words, response)

    def one(node):
        dark = jnp.zeros(part.shape, jnp.int32)
        spots = camera.spread(jnp.asarray(part), dark, node[0], chip.cells())
        return 100 * node[1] * chip.gather(spots).data

    nodes = jax.lax.map(one, (jnp.array(RULE.nodes_nm), jnp.array(RULE.weights_nm)))
    zero = np.zeros(RULE.nodes_nm.size)
    source = SourceResponse(
        Image(nodes, 0, chip.grid, ("node",), "total"),
        Passband(RULE),
        (0.0, 1.0),
        "one",
        "a",
        zero + 1,
        zero,
        {},
    )
    spectrum = measure_spectrum(
        law, data[None], words[None], [source], name="a", edges_nm=EDGES
    )
    belief = spectrum.measurements[0].factor.gaussian()
    errors = np.sqrt(np.sum(np.asarray(belief.root) ** 2, axis=1))
    weight = (
        np.linalg.inv(np.minimum(cube.covariance, 1e9)) * (part**2)[..., None, None]
    )
    covariance = np.linalg.inv(weight.sum((0, 1)))
    flux = np.nan_to_num(np.moveaxis(cube.flux, 0, -1)) / part[..., None]
    found = covariance @ np.einsum("jicd,jid->c", weight, flux)
    np.testing.assert_allclose(np.sqrt(np.diag(covariance)), errors, rtol=0.05)
    np.testing.assert_allclose((found - belief.mean) / errors, 0, atol=0.3)


def test_a_channel_that_nothing_sees_leaves_the_others(crowded):
    """Fails if a channel without any gain raises, or costs one of the other six."""
    camera, chip, _, _ = crowded
    gain = np.where(RULE.nodes_nm < EDGES[1], 0.0, RULE.weights_nm)
    response = lenslet_response(camera, chip, RULE, gain, PLAN, edges_nm=EDGES)
    law = replace(chip.law(jnp.zeros(SIDE), PLAN, 0), mean=jnp.zeros((1, *SIDE)))
    result = extract_cube(law, response.frame(jnp.ones((7, 5, 5))), 0, response)
    assert np.all(is_unknown(result.status[0])) and np.all(np.isinf(result.errors[0]))
    known = ~is_unknown(result.status[1:])
    assert known.sum() == 6 * 24
    np.testing.assert_allclose(result.flux[1:][known], 1.0, rtol=1e-6)


def test_a_dead_half_of_the_detector_leaves_the_other(crowded):
    """Fails if spectra that end in dead pixels stop the fit of the whole frame.

    Next to nothing of some channels falls on good pixels, so they are hard to tell from
    their neighbors. The frame has no noise: what is known is the truth.
    """
    _, chip, response, _ = crowded
    flux = bright_and_dim()
    light = response.frame(flux)
    law = replace(chip.law(light, PLAN, 0), mean=jnp.zeros((1, *SIDE)))
    words = np.zeros(SIDE, np.int32)
    words[:, : SIDE[1] // 2] = REJECTED
    result = extract_cube(law, light, words, response)
    known = ~is_unknown(result.status)
    assert 100 < known.sum() < 150
    miss = (np.asarray(result.flux) - flux) / np.asarray(result.errors)
    np.testing.assert_allclose(miss[known], 0, atol=1e-5)


def test_a_counting_detector_answers_at_the_light_that_it_holds(crowded):
    """Fails if a pixel that is half full counts one more electron as an empty one does.

    A frame counts once, so with 0.7 electrons in a pixel only exp(-0.7) of the light
    that comes on top counts.
    """
    camera = crowded[0]
    hardware = DetectorHardware(
        pixel_scale_arcsec=camera.pixel_arcsec, shape=SIDE, qe=1.0
    )
    chip = CountingDetector(hardware, oversample=2, em_gain=1e3, threshold_e=0.0)
    empty, half = (
        lenslet_response(
            camera,
            chip,
            RULE,
            RULE.weights_nm,
            PLAN,
            edges_nm=EDGES,
            held=jnp.full(chip.charge_grid.shape, electrons),
        ).boxes
        for electrons in (0.0, 0.7)
    )
    np.testing.assert_allclose(half, math.exp(-0.7) * empty, rtol=1e-9)


def test_a_law_that_a_cube_cannot_hold_is_refused(crowded):
    """Fails if a drift or an offset of a line is taken for noise of single pixels."""
    _, chip, response, _ = crowded
    blank = np.zeros(SIDE)
    words = blank.astype(np.int32)
    law = chip.law(jnp.asarray(blank), PLAN, 0)
    drift = replace(
        law,
        response=jnp.ones((1, *SIDE, 1)),
        belief=Gaussian(("drift",), [0.0], [[1.0]]),
        reads=((0,),),
    )
    lines = replace(law, noise=replace(law.noise, offsets=ReadOffsets([1], [1], [0])))
    for shares in (drift, lines):
        with pytest.raises(ValueError, match="shares unknowns"):
            extract_cube(shares, blank, words, response)
    two = jnp.ones((2, *SIDE))
    pair = replace(
        law,
        mean=two,
        status=0 * two.astype(jnp.int32),
        noise=GridNoise(two, two),
        response=jnp.zeros((2, *SIDE, 0)),
        reads=((), ()),
    )
    with pytest.raises(ValueError, match="each exposure by itself"):
        extract_cube(pair, blank, words, response)


def test_distant_same_color_boxes():
    """An unseen ring cannot isolate overlapping endpoints."""
    seen = np.zeros((4, 4), bool)
    seen[0, [0, 3]] = True
    assert not cube._apart(np.zeros((1, 2, 4, 4)), seen, 1, (1, 1))


def test_reciprocal_distant_neighbors():
    """Two of 25 lenslets share their only pixel, at the two ends of one row.

    Fails if a step that few lenslets have is missed, or its reverse.
    """
    first = np.stack([np.arange(25), np.zeros(25, int)], axis=1)
    first[9] = first[5]
    response = cube.LensletResponse(
        jnp.ones((25, 1, 1, 1)),
        jnp.asarray(first[:, None], jnp.int32),
        jnp.arange(25),
        jnp.zeros((25, 0), jnp.int32),
        (),
        (600.0, 720.0),
        5,
        (25, 2),
        (1, 1),
    )
    result = cube._with_neighbors(response, first)
    assert set(result.steps) == {(0, 4), (0, -4)}


def test_an_isolated_overlap_in_a_large_array():
    """A single bright trace must leave its only neighbor dark."""
    ids = np.arange(17**2)
    first = np.stack((0 * ids, 3 * ids), axis=1).astype(np.int32)
    first[17, 1] = first[8, 1] - 1
    shape = (1, 3 * len(ids))
    response = cube.LensletResponse(
        jnp.ones((len(ids), 1, 1, 2)),
        jnp.asarray(first[:, None]),
        jnp.asarray(ids),
        jnp.zeros((len(ids), 0), jnp.int32),
        (),
        (600.0, 601.0),
        17,
        shape,
        (1, 2),
    )
    response = cube._with_neighbors(response, first)
    detector = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=1.0, shape=shape, read_noise_e_rms=1.0)
    )
    law = detector.law(jnp.zeros(shape), PLAN, 0)
    flux = jnp.zeros((1, 17, 17)).at[0, 1, 0].set(10.0)
    result = extract_cube(law, response.frame(flux), 0, response)
    np.testing.assert_allclose(result.flux, flux, atol=1e-10)


def test_curved_spectra_touch():
    """Opposite parabolas touch at the origin despite separated chords."""
    x = np.linspace(-2.0, 2.0, 33)
    assert (
        lenslets._closest(
            np.stack([x, x * x], 1)[..., None], np.stack([x, -x * x], 1)[..., None]
        )
        == 0.0
    )


def test_filter_shape_against_unity():
    """A sloped transmission changes spectral shape."""
    plain = Passband(RULE, None, [600.0, 720.0])
    tilted = Passband(RULE, lambda x: x / 720.0, [600.0, 720.0])
    assert not measure._agree(plain, tilted)


def test_a_dead_pixel_brings_a_neighbor_close():
    """Fails if the error holds a neighbor that only a dead pixel kept apart.

    The first lenslet lights the first of three pixels. The other has its light in the
    third, which is dead, and 5e-4 and 5e-5 of it in the first two. That leaves
    ``f0 = d0 - 10 d1`` and ``f1 = d1 / 5e-5``, where each pixel has a variance of one.
    """
    rows = jnp.array([[1.0, 0.0, 0.0], [5e-4, 5e-5, 1.0]])
    response = cube.LensletResponse(
        rows[:, None, None],
        jnp.zeros((2, 1, 2), jnp.int32),
        jnp.array([0, 1]),
        jnp.zeros((2, 0), jnp.int32),
        (),
        (600.0, 720.0),
        2,
        (2, 3),
        (1, 3),
    )
    response = cube._with_neighbors(response, np.zeros((2, 2), int))
    detector = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=0.01, shape=(2, 3))
    )
    law = detector.law(jnp.ones((2, 3)), PLAN, 0)
    data = law.mean[0].at[0].add(jnp.array([7.0, 0.5, jnp.nan]))
    words = jnp.zeros((2, 3), jnp.int32).at[0, 2].set(REJECTED)
    result = extract_cube(law, data, words, response)
    np.testing.assert_allclose(result.flux[0, 0], [2.0, 1e4], rtol=1e-8)
    np.testing.assert_allclose(result.errors[0, 0], [101**0.5, 2e4], rtol=1e-6)


def test_two_pixels_hold_what_they_can():
    """Fails if a pixel without a variance counts, or if alike channels get numbers.

    The two channels of the second cube differ by a millionth in one pixel.
    """
    detector = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=0.01, shape=(2, 2))
    )

    def extract(charge, *channels):
        """Return the cube of one lenslet over the first row, by its channels."""
        count = len(channels)
        response = cube.LensletResponse(
            jnp.array(channels)[None, :, None],
            jnp.zeros((1, count, 2), jnp.int32),
            jnp.array([0]),
            jnp.zeros((1, 0), jnp.int32),
            (),
            tuple(np.linspace(600.0, 720.0, count + 1).tolist()),
            1,
            (2, 2),
            (1, 2),
        )
        law = detector.law(jnp.array([charge, [1.0, 1.0]]), PLAN, 0)
        data = law.mean[0] + jnp.array([[2.0, 3.0], [0.0, 0.0]])
        return extract_cube(law, data, 0, response)

    np.testing.assert_allclose(extract([1.0, 0.0], [1.0, 1.0]).flux, 2.0)
    alike = extract([1.0, 1.0], [1.0, 1.0], [1.0, 1.0 + 1e-6])
    assert np.isnan(alike.flux).all() and np.all(is_unknown(alike.status))


@vv.case("cube-likelihood", "code-verification")
@pytest.mark.parametrize("across", [False, True])
def test_masked_channels(across):
    """Fails if a lost channel contaminates a neighbor or gets a finite error.

    The fourth pixel distinguishes two channels, either of the same lenslet
    or of different ones. After its loss the second pixel still measures
    the other lenslet alone in the first case, to solver tolerance.
    """
    detector = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=0.01, shape=(2, 4))
    )
    law = detector.law(jnp.ones((2, 4)), PLAN, 0)
    if across:
        # A tiny wing becomes the only light of this channel.
        rows = [[1, 0, 0, 0], [0, 1, 0, 0], [0.0005, 0, 0, 1], [0, 0, 1, 0]]
    else:
        rows = [[1, 0, 0, 0], [1, 0, 0, 1], [0.5, 1, 0, 0], [0, 0, 1, 0]]
    response = cube.LensletResponse(
        jnp.asarray(rows).reshape(2, 2, 1, 4),
        jnp.zeros((2, 2, 2), jnp.int32),
        jnp.array([0, 1]),
        jnp.zeros((2, 0), jnp.int32),
        (),
        (600.0, 660.0, 720.0),
        2,
        (2, 4),
        (1, 4),
    )
    response = cube._with_neighbors(response, np.zeros((2, 2), int))
    data = law.mean[0].at[0].add(jnp.array([4.0, 6.0, 2.0, 3.0]) @ jnp.asarray(rows))
    words = jnp.zeros((2, 4), jnp.int32).at[0, 3].set(REJECTED)
    result = extract_cube(law, data, words, response)
    if across:
        assert np.all(np.isinf(result.errors[0, 0]))
        assert np.all(np.isnan(result.flux[0, 0]))
    else:
        np.testing.assert_allclose(result.flux[:, 0, 1], [2, 3], rtol=1e-8)
        np.testing.assert_allclose(result.errors[:, 0, 1], 1, rtol=1e-8)
