"""coronachrome observes a dispersed frame and photomancy scores it."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_observe import _cube, _exposure, _world

from coronachrome import observe

dispersed = pytest.importorskip("photomancy.dispersed")

pytestmark = pytest.mark.float64_only(reason="photomancy scores in float64")

TRUE_AMPLITUDE = 30.0


class _Model(eqx.Module):
    amplitude: jax.Array


class _Render(eqx.Module):
    """Expected dispersed counts of a scene whose spectrum and shape are fixed."""

    renderer: eqx.Module
    detector: eqx.Module
    exposure: eqx.Module
    template: eqx.Module

    def __call__(self, model):
        cube = replace(self.template, data=model.amplitude * self.template.data)
        return observe(self.renderer, cube, self.detector, self.exposure).image.data


def _term(key):
    renderer, detector = _world()
    exposure = _exposure()
    template = _cube(renderer)
    truth = replace(template, data=TRUE_AMPLITUDE * template.data)
    data = observe(renderer, truth, detector, exposure, key=key)
    render = _Render(renderer, detector, exposure, template)
    return dispersed.dispersed_term(data, render), data


def _newton(term, start):
    """One Newton step of a log likelihood that is quadratic in the amplitude."""

    def value(a):
        return term(_Model(a))

    grad = jax.grad(value)(start)
    hess = jax.grad(jax.grad(value))(start)
    return start - grad / hess, 1.0 / jnp.sqrt(-hess)


@vv.case("scene-fits", "code-verification", basis="floating-point")
def test_a_dispersed_frame_without_noise_recovers_the_injected_amplitude():
    """Fails if the dispersed frame and the term disagree about the plane or its band.

    SRQ: the amplitude that maximizes the dispersed-frame log likelihood. Truth
    source: the injected amplitude of the scene that coronachrome observed,
    noiseless, so the likelihood peaks at it exactly. Tolerance basis: rtol 1e-8
    (float64 sums over a 48 x 48 frame; the step is exact for a quadratic).
    """
    term, data = _term(None)
    assert data.image.data.shape[0] == 1 and len(data.exposure.bands) == 1
    amplitude, _ = _newton(term, jnp.asarray(10.0))
    np.testing.assert_allclose(amplitude, TRUE_AMPLITUDE, rtol=1e-8)
    step = 1e-3
    fd = (
        term(_Model(jnp.asarray(12.0 + step))) - term(_Model(jnp.asarray(12.0 - step)))
    ) / (2 * step)
    grad = jax.grad(lambda a: term(_Model(a)))(jnp.asarray(12.0))
    np.testing.assert_allclose(grad, fd, rtol=1e-6)


@vv.case("scene-fits", "code-verification", basis="monte-carlo")
def test_a_noisy_dispersed_frame_recovers_the_amplitude_within_its_error():
    """Fails if the stated variance or the term's gradient misstates the information.

    SRQ: the fitted amplitude of one noisy draw. Truth source: the injected
    amplitude. Tolerance basis: the fit lies within 4 standard errors, the
    standard error being the curvature of the log likelihood (one draw, so a
    miss at 4 sigma is a 6e-5 event under a Gaussian error).
    """
    term, _ = _term(jax.random.PRNGKey(7))
    amplitude, sigma = _newton(term, jnp.asarray(10.0))
    assert abs(float(amplitude) - TRUE_AMPLITUDE) < 4 * float(sigma)
    assert float(sigma) < 0.05 * TRUE_AMPLITUDE
