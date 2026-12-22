"""A measured spectrum against dense matrices, a narrow line, and drawn frames."""

import math
from dataclasses import replace

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import PIXEL_UNKNOWN, REJECTED
from optixstuff.grids import PixelGrid
from optixstuff.light import Image
from optixstuff.spectral import Band
from priorities import Gaussian, GridNoise, SetLaw

from coronachrome.lenslets import LensletSpectrograph
from coronachrome.measure import measure_spectrum

pytestmark = pytest.mark.float64_only(reason="sampled light is stored in 64 bits")
BAND = Band(600.0, 720.0)
SHAPE = (56, 70)


@pytest.fixture(scope="module")
def bench():
    """A source on a few lenslets in front of an uneven background.

    Returns the nodes, the electrons per unit of flux in each pixel and node, a basis of
    nine channels, a flux with a line of 2 nm, the mean without the source and a pattern
    of the background that is known to 20 percent only.
    """
    camera = LensletSpectrograph(
        BAND, 5, 0.01, 174.0, math.atan(0.5), [1300.0, 0.0], 660.0, 11.0, 13.0
    )
    grid = PixelGrid.regular(SHAPE, camera.pixel_arcsec, "arcsec")
    rule, cells = camera.rule(BAND), camera.cells()
    x, y = cells.coordinates()
    data = jnp.exp(-((x - 0.002) ** 2 + (y + 0.003) ** 2) / (2 * 0.009**2))
    light = Image(data, 0, cells, (), "density", 0.24 / cells.step)

    def spots(node):
        image = camera.disperse(light, node[0], grid.refined(2)).data
        pixels = image.reshape(SHAPE[0], 2, SHAPE[1], 2).sum((1, 3))
        return node[1] * pixels / 4e3

    nodes = rule.nodes_nm
    response = jax.lax.map(spots, (jnp.asarray(nodes), jnp.asarray(rule.weights_nm)))
    edges = np.geomspace(600, 720, 10)
    edges[-1] += 1
    basis = (nodes[:, None] >= edges[:-1]) & (nodes[:, None] < edges[1:])
    flux = 300 * (1 - 0.8 * np.exp(-((nodes - 671) ** 2) / (2 * 0.85**2)))
    row, column = np.indices(SHAPE)
    pattern = 40 + 20 * np.sin(row / 5) * np.cos(column / 7)
    return nodes, np.moveaxis(np.asarray(response), 0, -1), basis, flux, pattern


def law_of(bench, held=0.0):
    """The law with the noise of all light, and the background as a shared unknown."""
    _, response, _, flux, pattern = bench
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


def measure(bench, law, data, status=None, words=0, **changes):
    """Measure the source of the bench in one frame."""
    nodes, response, basis, *_ = bench
    status = np.zeros((1, *SHAPE), np.int32) if status is None else status
    given = dict(nodes_nm=nodes, windows_s=(0.0, 60.0), parents=("one",)) | changes
    basis = given.pop("basis", basis)
    images = [image_of(response, words)]
    return measure_spectrum(law, data, status, images, basis, **given)


@vv.case("spectrum-likelihood", "code-verification")
def test_the_factor_is_the_likelihood_of_the_frame(bench):
    """Against a covariance written out, with a bad pixel and a shared unknown.

    Fails if the constant, the weights or the prior of the background is lost, or if the
    point does not follow a source that the mean already holds.
    """
    _, response, basis, flux, pattern = bench
    rng = np.random.default_rng(0)
    data = pattern + response @ flux + 7 * rng.normal(size=SHAPE)
    # A frame of a few rows, or the dense matrix is large.
    keep = np.zeros(SHAPE, bool)
    keep[22:34, 20:50] = True
    keep[27, 33] = False
    data[27, 33] = np.nan
    status = np.where(keep, 0, REJECTED)[None]
    other = np.linspace(200, 400, 9)
    noise = np.asarray(law_of(bench).noise.variance)[0]
    covariance = np.diag(noise[keep]) + 0.04 * np.outer(pattern[keep], pattern[keep])
    miss = (data - pattern - response @ basis @ other)[keep]
    due = -0.5 * miss @ np.linalg.solve(covariance, miss)
    due -= 0.5 * np.linalg.slogdet(2 * np.pi * covariance)[1]
    for held, model in ((0.0, None), (1.0, flux)):
        spectrum = measure(
            bench, law_of(bench, held), data[None], status, model_flux=model
        )
        factor = spectrum.factor
        misfit = factor.rows @ (other - factor.point) - factor.rhs
        found = factor.constant - misfit @ misfit / 2
        np.testing.assert_allclose(found, due, rtol=1e-10)
    design = (response @ basis)[keep]
    weights = np.linalg.solve(covariance, design)
    due = np.linalg.solve(weights.T @ design, weights.T @ response[keep])
    np.testing.assert_allclose(spectrum.responses, due, atol=1e-9 * abs(due).max())
    np.testing.assert_allclose(spectrum.responses @ basis, np.eye(9), atol=1e-9)


@vv.case("spectrum-bias", "code-verification")
def test_a_line_that_no_channel_holds(bench):
    """The responses predict the channels of any spectrum, and its band means do not.

    Fails if a line that is narrower than a channel biases a fit that follows the
    description of ``Spectrum``. The second half states what they are for.
    """
    _, response, basis, flux, pattern = bench
    spectrum = measure(bench, law_of(bench), (pattern + response @ flux)[None])
    belief = spectrum.factor.gaussian()
    np.testing.assert_allclose(belief.mean, spectrum.responses @ flux, rtol=1e-9)
    weights = basis * np.asarray(response.sum((0, 1)))[:, None]
    means = weights.T @ flux / weights.sum(0)
    errors = np.sqrt(np.sum(np.asarray(belief.root) ** 2, axis=1))
    assert np.max(np.abs(belief.mean - means) / errors) > 0.3


@vv.case("spectrum-scatter", "code-verification")
def test_the_errors_are_the_scatter(bench):
    """Photon counts and read noise in 1,000 frames, correlations included.

    Every entry of the whitened covariance has to be within five standard deviations of
    that of independent unit normals. Fails if the errors are off by 12 percent in any
    direction, or if neighboring channels come out independent.
    """
    _, response, _, flux, pattern = bench
    count, rng, law = 1000, np.random.default_rng(0), law_of(bench)
    gain = 1 + 0.2 * rng.normal(size=(count, 1, 1))
    frames = rng.poisson(np.maximum(gain * pattern + response @ flux, 0)).astype(float)
    frames += 3 * rng.normal(size=frames.shape)
    spectra = jax.lax.map(
        lambda frame: measure(bench, law, frame[None]).factor, jnp.asarray(frames)
    )
    rows, truth = spectra.rows[0], measure(bench, law, law.mean).responses @ flux
    score = np.asarray(spectra.rhs - (truth - spectra.point) @ rows.T)
    np.testing.assert_allclose(score.mean(0), 0, atol=5 / math.sqrt(count))
    found = score.T @ score / count
    allowed = 5 * np.sqrt((1 + np.eye(9)) / count)
    assert np.all(np.abs(found - np.eye(9)) < allowed)
    covariance = np.linalg.inv(np.asarray(rows.T @ rows))
    sd = np.sqrt(np.diag(covariance))
    assert np.all(np.diag(covariance / np.outer(sd, sd), 1) < -0.1)


def test_what_the_data_do_not_hold(bench):
    """Fails if equal or dark channels get finite errors, or if unknown pixels count."""
    nodes, response, basis, flux, pattern = bench
    data = (pattern + response @ flux)[None]
    twice = np.concatenate([basis, basis[:, :1]], axis=1)
    factor = measure(bench, law_of(bench), data, basis=twice).factor
    np.testing.assert_array_equal(factor.flat(), [True, *[False] * 8, True])
    dark = np.where(basis[:, 0], 0.0, response)
    factor = measure((nodes, dark, basis, flux, pattern), law_of(bench), data).factor
    np.testing.assert_array_equal(factor.flat(), [True, *[False] * 8])
    assert np.all(np.isfinite(factor.rows))
    law = law_of(bench)
    law = replace(law, status=law.status.at[0, 28, 35].set(PIXEL_UNKNOWN))
    refused = measure(bench, law, data).factor
    assert refused.constant == -np.inf and np.all(np.isfinite(refused.rows))
    # A pixel that one node of the response does not know is no pixel at all.
    words = np.zeros((nodes.size, *SHAPE), np.int32)
    words[3, 28, 35] = PIXEL_UNKNOWN
    kept = np.array(data)
    kept[0, 28, 35] += 1e3
    marked = measure(bench, law_of(bench), kept, words=words).factor
    status = np.any(words, axis=0)[None] * np.int32(REJECTED)
    left_out = measure(bench, law_of(bench), data, status).factor
    np.testing.assert_allclose(marked.rhs, left_out.rhs, atol=1e-9)
    np.testing.assert_allclose(marked.constant, left_out.constant, rtol=1e-12)


def test_each_exposure_has_its_own_response(bench):
    """Two frames with the source at two places give the sum of what each one says.

    Fails if the images of the exposures are swapped, or if one serves for both.
    """
    nodes, response, basis, flux, pattern = bench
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
        given = dict(nodes_nm=nodes, windows_s=(0.0, 60.0), parents=("a", "b"))
        images = [image_of(responses[i]) for i in at]
        fitted = measure_spectrum(law, data, law.status, images, basis, **given)
        if len(at) == 1:
            for wrong in ([], images * 2, [replace(images[0], axes=("source",))]):
                with pytest.raises(ValueError, match="one per exposure"):
                    measure_spectrum(law, data, law.status, wrong, basis, **given)
        return fitted.factor

    both, sum_ = fit(0, 1).gaussian(), fit(0).add(fit(1)).gaussian()
    np.testing.assert_allclose(both.mean, sum_.mean, rtol=1e-9)
    covariances = [belief.root @ belief.root.T for belief in (both, sum_)]
    np.testing.assert_allclose(*covariances, rtol=1e-7, atol=1e-9)


def test_a_shared_unknown_stays_a_coordinate(bench):
    """Fails if a kept background is integrated out, counts twice or counts from zero.

    With its prior added it has to give what the law gives that integrates it out. The
    law holds the pattern once and the frame 1.1 times.
    """
    _, response, _, flux, pattern = bench
    data = (1.1 * pattern + response @ flux)[None]
    whole = law_of(bench)
    known = replace(whole, belief=Gaussian(("background",), [0.0], [[0.0]]))
    inside = measure(bench, whole, data).factor
    spectrum = measure(bench, known, data, shared={"dust": pattern[None]})
    kept = spectrum.factor
    assert kept.names[-1] == "dust" and inside.names == kept.names[:-1]
    due = 0.1 + spectrum.responses[-1] @ flux
    np.testing.assert_allclose(kept.gaussian().mean[-1], due, rtol=1e-9)
    prior = replace(
        kept,
        names=("dust",),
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
