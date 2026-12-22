"""From a dispersed frame back to the spectrum of one source, with honest errors."""

from collections.abc import Mapping, Sequence

import equinox as eqx
import jax.numpy as jnp
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf
from hwoutils.precision import require_float64
from hwoutils.status import is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff.light import Image
from optixstuff.spectrum import Spectrum
from priorities import Factor, SetLaw

__all__ = ["measure_spectrum"]


def measure_spectrum(
    law: SetLaw,
    data: ArrayLike,
    status: ArrayLike,
    response: Sequence[Image],
    basis: ArrayLike,
    *,
    nodes_nm: ArrayLike,
    windows_s: ArrayLike,
    parents: tuple[str, ...],
    model_flux: ArrayLike | None = None,
    shared: Mapping[str, ArrayLike] | None = None,
) -> Spectrum:
    """Return the spectrum of a source in the frames of a law.

    It fits the frames themselves by weighted least squares, all lenslets and channels
    at once, with the covariance of the law. Light that the spectrum shares pixels with
    is separated and not subtracted, bad pixels are left out, and whatever the law
    integrates over, such as a drift or a star image, is in the errors.

    **The channels are only coordinates**, and a channel is not the mean of the spectrum
    in it: next to a deep line the two differ by several percent, whatever the noise.
    The result says how each one weighs the spectrum (``Spectrum.responses``), so
    channels that are too wide lose detail and never bias a fit. Channels much narrower
    than a spot make each other uncertain, and ``spectrum.factor`` still holds the right
    likelihood. One channel per two pixels is a good choice.

    **The noise must not come from these data.** Take the law at the charge of a model:
    a variance read from the frame itself favors the pixels that came out low.

    Args:
        law: The law of the frames, from the model of everything else in them. Its mean
            may hold a first guess of this source too, and its noise should.
        data: Recorded frames, shape (E, ny, nx).
        status: Their status words, same shape.
        response: What one unit of flux at each node adds to each frame: one image per
            exposure with the axis ``"node"``, such as ``source_response`` of
            ``coronagraphoto.observation`` gives. A pixel that is unknown at any node is
            left out.
        basis: Spectrum of each channel at one unit of its flux, at the nodes, shape
            (Q, C). Channels without a gap that are flat inside::

                (nodes[:, None] >= edges[:-1]) & (nodes[:, None] < edges[1:])

            Take the edges from the breaks in ``rule.pieces``. A channel that got more
            nodes than its neighbors is wider than its edges say.
        nodes_nm: The nodes in nm, shape (Q,).
        windows_s: Start and stop of the light in seconds from the epoch of the scene.
        parents: Identities of the exposures.
        model_flux: Flux of the source at the nodes that the mean of the law already
            holds, shape (Q,), or None for no light of it.
        shared: What one unit of a named unknown adds to the frames, shape (E, ny, nx)
            each. It stays a coordinate of the result, without a prior, and **counts
            from the value that the mean of the law holds**: 0.1 for a background that
            the law has at 1 and the frames at 1.1. The law must not integrate over it
            as well.

    Returns:
        The spectrum. The coordinates are ``flux[0]`` and so on, then the shared ones.
        If the law cannot predict a recorded pixel, the constant of the factor is minus
        infinity.
    """
    require_float64("measure_spectrum")
    basis, shared = as_float_leaf(basis), shared or {}
    (frames, *shape), (nodes, count) = law.mean.shape, basis.shape
    shapes = [(one.axes, one.data.shape) for one in response]
    if shapes != [(("node",), (nodes, *shape))] * frames:
        raise ValueError(
            f"response needs {frames} images, one per exposure, with the axis 'node' "
            f"and the shape {(nodes, *shape)}, got {shapes}"
        )
    words = jnp.stack([jnp.bitwise_or.reduce(one.status, axis=0) for one in response])
    images = jnp.stack([one.data for one in response])
    columns = jnp.tensordot(images, basis, (1, 0))
    if shared:
        more = [jnp.asarray(image)[..., None] for image in shared.values()]
        columns = jnp.concatenate([columns, *more], axis=-1)
    names = (*(f"flux[{i}]" for i in range(count)), *shared)
    model = None if model_flux is None else jnp.asarray(model_flux)
    data, words = jnp.asarray(data), jnp.asarray(status) | words
    return Spectrum(
        *_fit(law, data, words, images, columns, model, names),
        nodes_nm=nodes_nm,
        windows_s=jnp.broadcast_to(as_float_leaf(windows_s), (len(names), 2)),
        parents=parents,
    )


@eqx.filter_jit
def _fit(law, data, status, response, columns, model, names) -> tuple[Factor, Array]:
    """Return the factor of the columns, and what a spectrum outside them does to it."""
    good = ~(is_unknown(status) | is_unknown(law.status))
    columns = jnp.where(good[..., None], columns, 0.0)
    response = jnp.where(good[:, None], response, 0.0)
    scored = law.given(data, status)
    weighed = scored.solve(columns)
    information = jnp.einsum("eyxi,eyxj->ij", weighed, columns)
    # Scaled to a unit diagonal, so that channels of any brightness are treated alike.
    size = jnp.sqrt(jnp.diagonal(information))
    scale = jnp.where(size > 0, 1 / jnp.where(size > 0, size, 1.0), 0.0)
    values, vectors = linalg.eigh(scale[:, None] * information * scale)
    # What no pixel tells apart stays open, and the factor says so.
    seen = values > len(names) * jnp.finfo(values.dtype).eps * values[-1]
    root = jnp.sqrt(jnp.where(seen, values, 1.0))
    solve = jnp.where(seen, vectors, 0.0).T / root[:, None] * scale
    miss = jnp.where(good, data - law.center, 0.0)
    pulled = jnp.einsum("eyxi,eyx->i", weighed, miss)
    rhs = solve @ pulled
    rows = jnp.where(seen, vectors * root, 0.0).T * size
    responses = solve.T @ (solve @ jnp.einsum("eyxi,eqyx->iq", weighed, response))
    point, change = jnp.zeros(len(names)), 0.0
    if model is not None:
        point = responses @ model
        # The part of the guess that no channel holds leaves the mean again, or the
        # constant would depend on the guess. It moves nothing else: no column sees it.
        rest = jnp.tensordot(response, model, (1, 0)) - columns @ point
        solved = scored.solve(rest[..., None])[..., 0]
        change = -jnp.sum(solved * miss) - jnp.sum(solved * rest) / 2
    constant = scored.log_prob + change + rhs @ rhs / 2
    return Factor(names, point, rows, rhs, constant), responses
