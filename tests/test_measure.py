"""A measured spectrum against dense matrices, a narrow line, and drawn frames."""

import math
from dataclasses import replace
from types import SimpleNamespace

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import PIXEL_UNKNOWN, REJECTED
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image, Passband
from optixstuff.spectral import Band, Transmission
from optixstuff.spectrum import SourceResponse, at_nodes
from priorities import Gaussian, GridNoise, SetLaw

from coronachrome.lenslets import LensletSpectrograph
from coronachrome.measure import _channels, measure_spectrum
from coronachrome.places import SpotPlaces
from coronachrome.spots import RoundSpots

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")
BAND = Band(600.0, 720.0)
SHAPE = (56, 70)


def line(center, fwhm=2.0):
    """A flux of 300 with a Gaussian line that takes 80 percent of it."""
    sigma = fwhm / 2.355

    def flux(nm):
        return 300 * (1 - 0.8 * jnp.exp(-((nm - center) ** 2) / (2 * sigma**2)))

    return flux


@pytest.fixture(scope="module")
def bench():
    """A source on a few lenslets in front of an uneven background.

    Returns the rule, the electrons per unit of flux in each pixel and node, the node
    values of nine channels, the edges of those, a flux with a line of 2 nm at the
    nodes, a pattern of the background that is known to 20 percent only, and what draws
    the electrons of another rule.
    """
    camera = LensletSpectrograph(
        BAND,
        5,
        0.01,
        math.atan(0.5),
        SpotPlaces.straight(174 / 13, (0.0, 100.0), 660.0),
        RoundSpots(11 / 13, 660.0),
    )
    grid = PixelGrid.regular(SHAPE, camera.pixel_arcsec, "arcsec")
    rule, cells = camera.rule(BAND), camera.cells()
    x, y = cells.coordinates()
    data = jnp.exp(-((x - 0.002) ** 2 + (y + 0.003) ** 2) / (2 * 0.009**2))
    light = FocalField(jnp.sqrt(data[None]) + 0j, [1.0], 0, cells, 0.24 / cells.step)

    def spots(node):
        image = camera.disperse(light, node[0], grid.refined(2)).data
        pixels = image.reshape(SHAPE[0], 2, SHAPE[1], 2).sum((1, 3))
        return node[1] * pixels / 4e3

    def draw(rule):
        nodes = (jnp.asarray(rule.nodes_nm), jnp.asarray(rule.weights_nm))
        return np.moveaxis(np.asarray(jax.lax.map(spots, nodes)), 0, -1)

    edges = np.geomspace(600, 720, 10)
    edges[[0, -1]] = 600, 720
    basis = np.asarray(_channels(Passband(rule), edges))
    flux = np.asarray(at_nodes(rule, line(671)))
    row, column = np.indices(SHAPE)
    pattern = 40 + 20 * np.sin(row / 5) * np.cos(column / 7)
    return rule, draw(rule), basis, edges, flux, pattern, draw


def law_of(bench, held=0.0):
    """The law with the noise of all light, and the background as a shared unknown."""
    _, response, _, _, flux, pattern, _ = bench
    noise = GridNoise((pattern + response @ flux)[None], np.full((1, *SHAPE), 9.0))
    return SetLaw(
        (pattern + held * response @ flux)[None],
        np.zeros((1, *SHAPE), np.int32),
        noise,
        None,
        pattern[None, ..., None],
        Gaussian(("background",), [0.0], [[0.2]]),
        ((0,),),
    )


def image_of(response, words=0):
    """The images of a response at each node, as the camera gives them."""
    grid = PixelGrid.regular(SHAPE, 1.0, "arcsec")
    return Image(np.moveaxis(response, -1, 0), words, grid, ("node",), "total")


def source_of(bench, response, words=0, held=None, levels=None, parent="one"):
    """The response of one exposure to the source."""
    rule = bench[0]
    zero = np.zeros(rule.nodes_nm.size)
    held = zero if held is None else held
    image = image_of(response, words)
    return SourceResponse(
        image, Passband(rule), (0.0, 60.0), parent, "a", zero + 1, held, levels or {}
    )


def measure(bench, law, data, status=None, words=0, mean=None, levels=None, **given):
    """Measure the source of the bench in one frame."""
    status = np.zeros((1, *SHAPE), np.int32) if status is None else status
    source = source_of(bench, bench[1], words, mean, levels)
    given = dict(name="a", edges_nm=bench[3]) | given
    return measure_spectrum(law, data, status, [source], **given)


def only(spectrum):
    """The one measurement of a spectrum."""
    (one,) = spectrum.measurements
    return one


@vv.case("spectrum-likelihood", "code-verification")
def test_the_factor_is_the_likelihood_of_the_frame(bench):
    """Against a covariance written out, with a bad pixel and a shared unknown.

    Fails if the constant, the weights or the prior of the background is lost, or if the
    point does not follow a source that the mean already holds.
    """
    _, response, basis, _, flux, pattern, _ = bench
    rng = np.random.default_rng(0)
    data = pattern + response @ flux + 7 * rng.normal(size=SHAPE)
    # A frame of a few rows, or the dense matrix is large.
    keep = np.zeros(SHAPE, bool)
    keep[22:34, 20:50] = True
    keep[27, 33] = False
    data[27, 33] = np.nan
    status = np.where(keep, 0, REJECTED)[None]
    other = np.linspace(200, 400, 9)
    design = (response @ basis)[keep]
    noise = np.asarray(law_of(bench).noise.variance)[0]
    covariance = np.diag(noise[keep]) + 0.04 * np.outer(pattern[keep], pattern[keep])
    miss = (data - pattern - response @ basis @ other)[keep]
    due = -0.5 * miss @ np.linalg.solve(covariance, miss)
    due -= 0.5 * np.linalg.slogdet(2 * np.pi * covariance)[1]
    for held, model in ((0.0, None), (1.0, flux)):
        spectrum = measure(bench, law_of(bench, held), data[None], status, mean=model)
        factor = only(spectrum).factor
        left = (data - pattern)[keep] - design @ factor.gaussian().mean
        chi2 = left @ np.linalg.solve(covariance, left)
        np.testing.assert_allclose(only(spectrum).misfit, chi2, rtol=1e-9)
        assert only(spectrum).pixels == keep.sum()
        misfit = factor.rows @ (other - factor.point) - factor.rhs
        found = factor.constant - misfit @ misfit / 2
        np.testing.assert_allclose(found, due, rtol=1e-10)
    weights = np.linalg.solve(covariance, design)
    due = np.linalg.solve(weights.T @ design, weights.T @ response[keep])
    responses = only(spectrum)._responses
    np.testing.assert_allclose(responses, due, atol=1e-9 * abs(due).max())
    np.testing.assert_allclose(responses @ basis, np.eye(9), atol=1e-9)


@vv.case("spectrum-bias", "code-verification")
def test_a_line_that_no_channel_holds(bench):
    """The record predicts the channels of any spectrum, and its band means do not.

    Fails if a line that is narrower than a channel biases a fit that asks the record
    what it expects. The second half states what it is for.
    """
    _, response, basis, _, flux, pattern, _ = bench
    spectrum = measure(bench, law_of(bench), (pattern + response @ flux)[None])
    belief = only(spectrum).factor.gaussian()
    np.testing.assert_allclose(belief.mean, spectrum.expected(line(671)), rtol=1e-9)
    weights = basis * np.asarray(response.sum((0, 1)))[:, None]
    means = weights.T @ flux / weights.sum(0)
    errors = np.sqrt(np.sum(np.asarray(belief.root) ** 2, axis=1))
    assert np.max(np.abs(belief.mean - means) / errors) > 0.3


@vv.case("spectrum-bias", "code-verification")
def test_narrow_lines_come_back_in_full(bench):
    """Fifteen lines of 1 nm, far narrower than the nodes are apart, to 1 percent.

    The frames are drawn on a rule with a piece every 2 nm, and the record has four
    nodes in 17 nm and more. Read at its nodes, a line would be seen at between a
    tenth and twice its strength. Fails if the record forms what it expects from
    values instead of moments.
    """
    _, _, _, _, _, pattern, draw = bench
    fine = BandRule.from_band(BAND, order=4, breaks_nm=np.arange(602.0, 720.0, 2.0))
    response = draw(fine)
    for i in range(15):
        model = line(660 + 0.1 * i, 1.0)
        data = pattern + response @ np.asarray(at_nodes(fine, model))
        spectrum = measure(bench, law_of(bench), data[None])

        # The misfit is linear in the strength of the line.
        def scaled(s, line=model):
            return lambda nm: 300 - s * (300 - line(nm))

        misfit = [np.asarray(spectrum.likelihood(scaled(s)).rhs) for s in (0.0, 1.0)]
        slope = misfit[0] - misfit[1]
        strength = slope @ misfit[0] / (slope @ slope)
        np.testing.assert_allclose(strength, 1.0, atol=0.01)


@vv.case("spectrum-scatter", "code-verification")
def test_the_errors_are_the_scatter(bench):
    """Photon counts and read noise in 1,000 frames, correlations included.

    Every entry of the whitened covariance has to be within five standard deviations of
    that of independent unit normals. Fails if the errors are off by 12 percent in any
    direction, or if neighboring channels come out independent.
    """
    _, response, _, _, flux, pattern, _ = bench
    count, rng, law = 1000, np.random.default_rng(0), law_of(bench)
    gain = 1 + 0.2 * rng.normal(size=(count, 1, 1))
    frames = rng.poisson(np.maximum(gain * pattern + response @ flux, 0)).astype(float)
    frames += 3 * rng.normal(size=frames.shape)
    spectra = jax.lax.map(
        lambda frame: only(measure(bench, law, frame[None])).factor,
        jnp.asarray(frames),
    )
    rows = spectra.rows[0]
    truth = only(measure(bench, law, law.mean))._responses @ flux
    score = np.asarray(spectra.rhs - (truth - spectra.point) @ rows.T)
    np.testing.assert_allclose(score.mean(0), 0, atol=5 / math.sqrt(count))
    found = score.T @ score / count
    allowed = 5 * np.sqrt((1 + np.eye(9)) / count)
    assert np.all(np.abs(found - np.eye(9)) < allowed)
    covariance = np.linalg.inv(np.asarray(rows.T @ rows))
    sd = np.sqrt(np.diag(covariance))
    assert np.all(np.diag(covariance / np.outer(sd, sd), 1) < -0.1)


def test_what_the_data_do_not_hold(bench):
    """Fails if equal or dark channels get finite errors, or if unknown pixels count.

    Channels that reach beyond the band at either end are refused.
    """
    rule, response, basis, _, flux, pattern, _ = bench
    data = (pattern + response @ flux)[None]
    # A level that adds what the first channel adds cannot be told from it.
    levels = {"a.disk": response @ basis[:, 0]}
    factor = only(measure(bench, law_of(bench), data, levels=levels)).factor
    np.testing.assert_array_equal(factor.flat(), [True, *[False] * 8, True])
    dark = np.where(np.abs(basis[:, 0]) > 1e-12, 0.0, response)
    other = (rule, dark, *bench[2:])
    factor = only(measure(other, law_of(bench), data)).factor
    np.testing.assert_array_equal(factor.flat(), [True, *[False] * 8])
    assert np.all(np.isfinite(factor.rows))
    law = law_of(bench)
    law = replace(law, status=law.status.at[0, 28, 35].set(PIXEL_UNKNOWN))
    refused = only(measure(bench, law, data)).factor
    assert refused.constant == -np.inf and np.all(np.isfinite(refused.rows))
    with pytest.raises(ValueError, match="not finite"):
        measure(bench, law, data).as_arrays(np.linspace(600, 720, 1201))
    for edges in ([590.0, 660.0, 720.0], [600.0, 660.0, 730.0]):
        with pytest.raises(ValueError, match="must lie in the band, 600 to 720 nm"):
            measure(bench, law, data, edges_nm=edges)
    # Levels 2e-7 and 5e-8 apart are one level, and NaN stays NaN.
    known = replace(law_of(bench), belief=Gaussian(("background",), [0.0], [[0.0]]))
    for delta in (2e-7, 5e-8):
        uneven = pattern * (1 + delta * (np.indices(SHAPE)[1] % 2))
        levels = {"a.disk": pattern, "a.local_sky": uneven}
        factor = only(measure(bench, known, data, levels=levels)).factor
        assert factor.flat()[-2:].all()
    bad = np.array(pattern)
    bad[28, 35] = np.nan
    spoilt = only(measure(bench, known, data, levels={"a.disk": bad})).factor
    assert np.isnan(spoilt.rows).all() and np.isnan(spoilt.rhs).all()
    # A pixel that one node of the response does not know is no pixel at all.
    words = np.zeros((rule.nodes_nm.size, *SHAPE), np.int32)
    words[3, 28, 35] = PIXEL_UNKNOWN
    kept = np.array(data)
    kept[0, 28, 35] += 1e3
    marked = only(measure(bench, law_of(bench), kept, words=words)).factor
    status = np.any(words, axis=0)[None] * np.int32(REJECTED)
    left_out = only(measure(bench, law_of(bench), data, status)).factor
    np.testing.assert_allclose(marked.rhs, left_out.rhs, atol=1e-9)
    np.testing.assert_allclose(marked.constant, left_out.constant, rtol=1e-12)


def test_each_exposure_has_its_own_response(bench):
    """Two frames with the source at two places give the sum of what each one says.

    Fails if the images of the exposures are swapped, or if one serves for both.
    """
    _, response, _, edges, flux, pattern, _ = bench
    nothing = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
    responses = [response, np.roll(response, (9, -4), (0, 1))]
    means = np.stack([pattern + one @ flux for one in responses])

    def fit(*chosen):
        at = list(chosen)
        zero = np.zeros(means[at].shape)
        law = SetLaw(
            means[at],
            zero.astype(np.int32),
            GridNoise(means[at], zero + 9),
            None,
            zero[..., None][..., :0],
            nothing,
            ((),) * len(at),
        )
        data = means[at] + 7 * np.random.default_rng(0).normal(size=means.shape)[at]
        sources = [source_of(bench, responses[i], parent=str(i)) for i in at]
        given = dict(name="a", edges_nm=edges)
        fitted = measure_spectrum(law, data, law.status, sources, **given)
        if len(at) == 2:
            strangers = [sources[0], replace(sources[1], target="b")]
            with pytest.raises(ValueError, match="one instrument, with one"):
                measure_spectrum(law, data, law.status, strangers, **given)
            # A value at a node means another thing behind another filter.
            knots = np.linspace(600.0, 720.0, 4)
            for shape, agree in (([1, 2, 1, 1], False), ([0.5] * 4, True)):
                rule, one = bench[0].owned(), Transmission(knots, np.ones(4))
                seen = [
                    replace(source, passband=Passband(rule, curve, knots))
                    for source, curve in zip(
                        sources, (one, Transmission(knots, shape)), strict=True
                    )
                ]
                if agree:
                    measure_spectrum(law, data, law.status, seen, **given)
                    continue
                with pytest.raises(ValueError, match="one filter curve"):
                    measure_spectrum(law, data, law.status, seen, **given)
        if len(at) == 1:
            for wrong in ([], sources * 2):
                with pytest.raises(ValueError, match="one per exposure"):
                    measure_spectrum(law, data, law.status, wrong, **given)
            visit = SimpleNamespace(pixels=law)
            with pytest.raises(TypeError, match=r"joint\.pixels"):
                measure_spectrum(visit, data, law.status, sources, **given)
        return only(fitted).factor

    both, sum_ = fit(0, 1).gaussian(), fit(0).add(fit(1)).gaussian()
    np.testing.assert_allclose(both.mean, sum_.mean, rtol=1e-9)
    covariances = [belief.root @ belief.root.T for belief in (both, sum_)]
    np.testing.assert_allclose(*covariances, rtol=1e-7, atol=1e-9)


def test_the_star_counts_as_the_source_does(bench):
    """Fails if a star that varies has another mean than the light it is held against.

    Its second exposure is a tenth brighter, and so is the planet, a thousandth of it.
    The first exposure has less noise. A free background can absorb its entire
    signal in one channel, changing how much each exposure counts.
    """
    _, response, basis, edges, flux, _, _ = bench
    stars = np.array([[1.0], [1.1]]) * 1e3 * np.full(flux.size, 300.0)
    frames = 1e-3 * np.einsum("yxq,eq->eyx", response, stars)
    zero = np.zeros(frames.shape)
    sigma = np.broadcast_to(np.array([3.0, 12.0])[:, None, None], frames.shape)
    law = SetLaw(
        zero,
        zero.astype(np.int32),
        GridNoise(zero + 1, sigma**2),
        None,
        zero[..., None][..., :0],
        Gaussian((), jnp.zeros(0), jnp.zeros((0, 0))),
        ((), ()),
    )
    sources = [
        replace(source_of(bench, response, parent=str(i)), star=star)
        for i, star in enumerate(stars)
    ]
    dust = zero.copy()
    dust[0] = response @ basis[:, 0]
    for shared in ({}, {"dust": dust}):
        found = measure_spectrum(
            law, frames, law.status, sources, name="a", edges_nm=edges, shared=shared
        )
        told = found.as_arrays(np.linspace(600, 720, 241))
        ratio = told["flux_photon_per_s_m2_nm"] / told["star_flux_photon_per_s_m2_nm"]
        np.testing.assert_allclose(ratio, 1e-3, rtol=1e-9)


def test_a_level_is_an_unknown_unless_it_is_held(bench):
    """Fails if a level is held without a word, counts twice or counts from zero.

    With its prior added it has to give what the law gives that integrates it out. The
    law holds the pattern once and the frame 1.1 times.
    """
    _, response, _, _, flux, pattern, _ = bench
    data = (1.1 * pattern + response @ flux)[None]
    whole = law_of(bench)
    known = replace(whole, belief=Gaussian(("background",), [0.0], [[0.0]]))
    levels = {"a.disk": pattern}
    # Dust that differs from the pattern of the law by half a percent is the same one.
    uneven = pattern * (1 + 0.005 * np.sin(np.indices(SHAPE)[1]))
    for level in (pattern, uneven):
        with pytest.raises(ValueError, match="integrates over"):
            measure(bench, whole, data, levels={"a.disk": level})
    inside = only(measure(bench, whole, data, levels=levels, held=["a.disk"])).factor
    spectrum = measure(bench, known, data, levels=levels)
    kept = only(spectrum).factor
    assert spectrum.levels == ("a.disk",) and inside.names == kept.names[:-1]
    held = measure(bench, known, data, levels=levels, held=["a.disk"])
    assert held.levels == () and only(held).factor.names == inside.names
    with pytest.raises(ValueError, match="held in one measurement"):
        other = source_of(bench, bench[1], levels=levels, parent="two")
        given = dict(name="b", edges_nm=bench[3])
        held.add(
            measure_spectrum(
                known, data, np.zeros((1, *SHAPE), np.int32), [other], **given
            )
        )
    other = only(measure(bench, known, data, shared={"a.disk": pattern[None]})).factor
    np.testing.assert_array_equal(other.rows, kept.rows)
    # The misfit says whether the frames fit: dust of another shape does not.
    noise = np.asarray(known.noise.variance)[0]
    fits = pattern + response @ flux
    fits += np.sqrt(noise) * np.random.default_rng(0).normal(size=SHAPE)
    other = 0.5 * pattern * np.sin(np.indices(SHAPE)[1] / 3)
    misfits = [
        only(measure(bench, known, frame[None], levels=levels)).misfit
        for frame in (fits, fits + other)
    ]
    count = pattern.size
    assert abs(misfits[0] - (count - 10)) < 5 * math.sqrt(2 * count)
    assert misfits[1] > 1.5 * count
    # A level that adds nothing has nothing to say and is no unknown.
    dark = {**levels, "a.local_sky": 0 * pattern}
    assert measure(bench, known, data, levels=dark).levels == ("a.disk",)
    with pytest.raises(ValueError, match="no level"):
        measure(bench, known, data, levels=levels, held=["disk"])
    due = 0.1 + only(spectrum)._responses[-1] @ flux
    np.testing.assert_allclose(kept.gaussian().mean[-1], due, rtol=1e-9)
    prior = replace(
        kept,
        names=("a.disk",),
        point=jnp.zeros(1),
        rows=jnp.array([[5.0]]),
        rhs=jnp.zeros(1),
        constant=jnp.log(5 / jnp.sqrt(2 * jnp.pi)),
    )
    joint = kept.add(prior).marginalize(inside.names)
    beliefs = [factor.gaussian() for factor in (inside, joint)]
    for a, b in zip(*[(g.mean, g.root @ g.root.T) for g in beliefs], strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7 * np.max(np.abs(a)))
    at = jnp.full(9, 250.0)
    scores = [
        f.constant - jnp.sum((f.rows @ (at - f.point) - f.rhs) ** 2) / 2
        for f in (inside, joint)
    ]
    np.testing.assert_allclose(*scores, rtol=1e-9)
