"""From a dispersed frame back to the spectrum of one source, with honest errors."""

import itertools
from collections.abc import Mapping, Sequence

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.precision import require_float64
from hwoutils.status import is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff.spectrum import Measurement, SourceResponse, Spectrum, at_nodes
from priorities import Factor, SetLaw

__all__ = ["measure_spectrum"]


def measure_spectrum(
    law: SetLaw,
    data: ArrayLike,
    status: ArrayLike,
    response: Sequence[SourceResponse],
    *,
    name: str,
    edges_nm: ArrayLike | None = None,
    held: Sequence[str] = (),
    shared: Mapping[str, ArrayLike] | None = None,
) -> Spectrum:
    """Return the spectrum of a source in the frames of a law.

    It fits the frames themselves by weighted least squares, all lenslets and channels
    at once, with the covariance of the law. Light that the spectrum shares pixels with
    is separated and not subtracted, bad pixels are left out, and whatever the law
    integrates over, such as a drift or a star image, is in the errors.

    **The levels of dust and sky are unknowns** that are measured with the channels,
    unless ``held`` names them. A level that is held wrong by a few percent changes the
    continuum and the depth of a line by much more, and the goodness of fit of the
    frames does not show it. Freeing them costs a few percent in the errors. A level
    that adds nothing to any pixel, such as the dust of a scene without dust, is left
    out.

    **The channels are only coordinates**, and a channel is not the mean of the spectrum
    in it: next to a deep line the two differ by several percent, whatever the noise.
    The result says what the data expect from any spectrum (``Spectrum.expected`` and
    ``Spectrum.likelihood``), so channels that are too wide lose detail and never bias a
    fit. Channels much narrower than a spot make each other uncertain, and the factor
    still holds the right likelihood. One channel per two pixels is a good choice.

    **The noise must not come from these data.** Take the law at the charge of a model:
    a variance read from the frame itself favors the pixels that came out low.

    Args:
        law: The law of the frames. Its mean and noise come from a model of everything
            in them, with the sky that the response was made from. The levels that are
            measured here may be shared values of it or not.
        data: Recorded frames, shape (E, ny, nx).
        status: Their status words, same shape.
        response: One per exposure, in the order of the law, as ``source_response`` of
            ``coronagraphoto.observation`` gives. A pixel that is unknown at any node is
            left out.
        name: Name of this measurement, such as ``"oxygen"``. The channels carry it,
            and two measurements of one name cannot be joined.
        edges_nm: Edges of the channels in nm, increasing, shape (C + 1,), inside the
            band. None takes the pieces of the wavelength rule.
        held: Levels that are known exactly, by their names in the response, such as
            ``"b.local_sky"``. They stay at the value of the sky.
        shared: What one unit of another unknown adds to the frames, shape (E, ny, nx)
            each. It stays a coordinate of the result, without a prior, and **counts
            from the value that the mean of the law holds**: 0.1 for a background that
            the law has at 1 and the frames at 1.1.

    Returns:
        The spectrum. The coordinates of its factor are ``name.flux[0]`` and so on, then
        the levels and the shared unknowns. If the law cannot predict a recorded pixel,
        the constant of the factor is minus infinity.
    """
    require_float64("measure_spectrum")
    response, shared = tuple(response), dict(shared or {})
    frames, *shape = law.mean.shape
    if len(response) != frames or any(
        one.image.data.shape[1:] != tuple(shape) for one in response
    ):
        raise ValueError(
            f"response needs {frames} entries, one per exposure, for frames of shape "
            f"{tuple(shape)}"
        )
    rule = response[0].rule
    if any(
        one.rule.pieces != rule.pieces
        or not np.array_equal(one.rule.nodes_nm, rule.nodes_nm)
        or list(one.levels) != list(response[0].levels)
        for one in response
    ):
        raise ValueError(
            "one spectrum comes from exposures of one instrument and target"
        )
    levels = list(response[0].levels)
    if unknown := sorted(set(held) - set(levels)):
        raise ValueError(f"no level {unknown}, only {levels}")
    free = [
        level
        for level in levels
        if level not in held and any(jnp.any(one.levels[level]) for one in response)
    ]
    if twice := sorted(set(free) & set(shared)):
        raise ValueError(f"{twice} is a level of the response already")
    if edges_nm is None:
        edges = np.array([rule.band.low_nm, *(piece[1] for piece in rule.pieces)])
    else:
        edges = np.asarray(edges_nm, float)
    basis = _channels(rule, edges)

    words = jnp.stack([jnp.bitwise_or.reduce(one.image.status, 0) for one in response])
    images = jnp.stack([one.image.data for one in response])
    columns = jnp.tensordot(images, basis, (1, 0))
    more = [jnp.stack([one.levels[level] for one in response]) for level in free]
    more += [jnp.asarray(image) for image in shared.values()]
    if more:
        columns = jnp.concatenate([columns, jnp.stack(more, axis=-1)], axis=-1)
    count = edges.size - 1
    names = (*(f"{name}.flux[{i}]" for i in range(count)), *free, *shared)
    held_flux = jnp.stack([one.held for one in response])
    data, words = jnp.asarray(data), jnp.asarray(status) | words
    factor, responses = _fit(law, data, words, images, columns, held_flux, names)
    one = Measurement(
        name,
        factor,
        rule,
        responses,
        edges,
        jnp.stack([each.window_s for each in response]),
        tuple(each.parent for each in response),
        jnp.mean(jnp.stack([each.star for each in response]), axis=0),
    )
    return Spectrum((one,))


def _channels(rule, edges) -> Array:
    """Return the values at the nodes of one unit of flux in each channel, (Q, C)."""
    low, high = rule.band.low_nm, rule.band.high_nm
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("edges_nm must increase, shape (C + 1,)")
    if edges[0] < low or edges[-1] > high:
        raise ValueError(f"the channels must lie in the band, {low:g} to {high:g} nm")
    return jnp.stack(
        [
            at_nodes(rule, _box(a, b), np.union1d(edges, [low, high]), degree=0)
            for a, b in itertools.pairwise(edges)
        ],
        axis=1,
    )


def _box(low, high):
    """Return a flux of one between two wavelengths."""
    return lambda nm: jnp.where((nm >= low) & (nm < high), 1.0, 0.0)


@eqx.filter_jit
def _fit(law, data, status, response, columns, held, names) -> tuple[Factor, Array]:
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
    # What the mean of the law holds of the source, exposure by exposure.
    mean = jnp.einsum("eqyx,eq->eyx", response, held)
    point = solve.T @ (solve @ jnp.einsum("eyxi,eyx->i", weighed, mean))
    # The part of it that no coordinate holds leaves the mean again, or the constant
    # would depend on the guess. It moves nothing else: no column sees it.
    rest = mean - columns @ point
    solved = scored.solve(rest[..., None])[..., 0]
    change = -jnp.sum(solved * miss) - jnp.sum(solved * rest) / 2
    constant = scored.log_prob + change + rhs @ rhs / 2
    return Factor(names, point, rows, rhs, constant), responses
