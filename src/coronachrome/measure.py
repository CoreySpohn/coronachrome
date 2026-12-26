"""From a dispersed frame back to the spectrum of one source, with honest errors."""

import itertools
from collections.abc import Mapping, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.leaves import is_concrete
from hwoutils.numerics import same
from hwoutils.precision import require_float64
from hwoutils.status import is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff.light import Passband
from optixstuff.spectrum import Measurement, SourceResponse, Spectrum, at_nodes
from priorities import Factor, SetLaw

__all__ = ["measure_spectrum"]

_SAME = 0.01  # tol: physical, share of a level that the spread of a law leaves out
"""A level that the law's own unknowns reproduce to this share is one of them."""

_OPEN = 1e-12  # tol: algorithm, information as a share of the largest, after scaling
"""A direction below it has an error a million times that of the best one, and a value
that is mostly rounding."""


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
    a variance read from the frame itself favors the pixels that came out low. A source
    much brighter than in the law gets errors that are too small: put the spectrum that
    was found into the sky, and measure once more.

    **The source is taken as constant** over the exposures of one call. The star that
    the result holds is that of the exposures, each counted as much as in the spectrum.
    Measure epochs apart and join them by ``Spectrum.add``. Give a fit the joined
    spectrum in one term: two terms would not know what they share.

    Args:
        law: The law of the frames, ``law(sky, observatory, exposures).pixels`` of
            ``coronagraphoto``. Its mean and noise come from a model of everything
            in them, with the sky that the response was made from. A level that is
            measured here must not be a shared value of it with a spread: hold that
            one, and the law's prior is used, or take it out of the law. If an
            exposure has no good pixel, take ``.for_status(status).pixels``.
        data: Recorded frames, shape (E, ny, nx), as ``ordered`` of that law gives them.
        status: Their status words, same shape, which it gives too.
        response: One per exposure, in the order of the law, as ``source_response`` of
            ``coronagraphoto.observation`` gives. A pixel that is unknown at any node is
            left out.
        name: Name of this measurement, such as ``"oxygen"``. The channels carry it,
            and two measurements of one name cannot be joined.
        edges_nm: Edges of the channels in nm, increasing, shape (C + 1,), inside the
            band. None takes the pieces of the wavelength rule.
        held: Levels that are known exactly, by their names in the response, such as
            ``"b.local_sky"``. They stay at the value of the sky, or, where the law
            shares one with a spread, the law integrates it out. Two measurements
            that hold a level share nothing of it.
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
    if not isinstance(law, SetLaw):
        raise TypeError(
            "expected the law of the pixels of one detector. With joint = law(sky, "
            "observatory, exposures) of coronagraphoto it is joint.pixels, and "
            "joint.ordered(frames) are the data and the status that go with it. Got "
            f"{type(law).__name__}"
        )
    response, shared = tuple(response), dict(shared or {})
    frames, *shape = law.mean.shape
    if len(response) != frames or any(
        one.image.data.shape[1:] != tuple(shape) for one in response
    ):
        raise ValueError(
            f"response needs {frames} entries, one per exposure, for frames of shape "
            f"{tuple(shape)}"
        )
    passband = response[0].passband
    if any(
        not _agree(one.passband, passband)
        or list(one.levels) != list(response[0].levels)
        or one.target != response[0].target
        for one in response
    ):
        raise ValueError(
            "one spectrum comes from exposures of one instrument, with one filter "
            "curve, and one target"
        )
    levels = list(response[0].levels)
    if unknown := sorted(set(held) - set(levels)):
        raise ValueError(f"no level {unknown}, only {levels}")
    # The levels and the law are numbers here, also where the frames are traced.
    with jax.ensure_compile_time_eval():
        words = [jnp.bitwise_or.reduce(one.image.status, 0) for one in response]
        words = jnp.stack(words)
        good = ~(is_unknown(words) | is_unknown(law.status))
        stacks = {n: jnp.stack([one.levels[n] for one in response]) for n in levels}
        # A level that no good pixel holds has nothing to say.
        lit = [n for n in levels if jnp.any(jnp.where(good, stacks[n], 0.0))]
    free = [level for level in lit if level not in held]
    if twice := sorted(set(free) & set(shared)):
        raise ValueError(f"{twice} is a level of the response already")
    if edges_nm is None:
        rule = passband.rule
        edges = np.array([rule.band.low_nm, *(piece[1] for piece in rule.pieces)])
    else:
        edges = np.asarray(edges_nm, float)
    basis = _channels(passband, edges)

    images = jnp.stack([one.image.data for one in response])
    columns = jnp.tensordot(images, basis, (1, 0))
    more = [stacks[level] for level in free]
    more += [jnp.asarray(image) for image in shared.values()]
    with jax.ensure_compile_time_eval():
        _refuse_integrated(law, good, dict(zip((*free, *shared), more, strict=True)))
    if more:
        columns = jnp.concatenate([columns, jnp.stack(more, axis=-1)], axis=-1)
    count = edges.size - 1
    names = (*(f"{name}.flux[{i}]" for i in range(count)), *free, *shared)
    held_flux = jnp.stack([one.held for one in response])
    stars = jnp.stack([one.star for one in response])
    data, words = jnp.asarray(data), jnp.asarray(status) | words
    factor, responses, star, misfit, pixels = _fit(
        law, data, words, images, columns, held_flux, stars, names, count
    )
    one = Measurement(
        name,
        factor,
        passband,
        responses,
        edges,
        jnp.stack([each.window_s for each in response]),
        tuple(each.parent for each in response),
        star,
        held=tuple(level for level in lit if level in held),
        misfit=misfit,
        pixels=pixels,
    )
    return Spectrum((one,))


def _refuse_integrated(law, good, unknowns) -> None:
    """Refuse an unknown that the law integrates over already, as it would count twice.

    It is one if the images that the spread of the law's belief adds to the frames
    reproduce it, whatever the law calls them.
    """
    at = jnp.asarray(law.reads, jnp.int32)
    spread = jnp.einsum("eyxk,ekm->eyxm", law.response, law.belief.root[at])
    spread = jnp.where(good[..., None], spread, 0.0).reshape(good.size, -1)
    if not spread.shape[1]:
        return
    peak = jnp.max(jnp.abs(spread), axis=0)
    basis, size, _ = linalg.svd(
        spread / jnp.where(peak > 0, peak, 1.0), full_matrices=False
    )
    rounding = 10 * max(spread.shape) * jnp.finfo(size.dtype).eps
    basis = jnp.where(size > rounding * size[0], basis, 0.0)
    for name, image in unknowns.items():
        column = jnp.where(good, image, 0.0).ravel()
        left = column - basis @ (basis.T @ column)
        if jnp.linalg.norm(left) < _SAME * jnp.linalg.norm(column):
            raise ValueError(
                f"the law integrates over what {name!r} adds already, as a shared "
                "value with a spread: hold it (or leave it out of shared), and the "
                "law's prior is used, or take it out of the law, and it is measured"
            )


def _agree(one: Passband, other: Passband) -> bool:
    """Return whether a value at a node means the same behind two passbands."""
    if (
        one.rule.pieces != other.rule.pieces
        or not np.array_equal(one.nodes_nm, other.nodes_nm)
        or one.breaks_nm != other.breaks_nm
    ):
        return False
    # The scale of the curve is in the images. Numbers that are traced are not compared.
    at = jnp.asarray(np.union1d(one.breaks_nm.values, one.nodes_nm))
    curves = [
        x.curve(at) if x.curve is not None else jnp.ones_like(at) for x in (one, other)
    ]
    if not is_concrete(curves):
        return True
    shapes = [np.asarray(curve) / np.max(curve) for curve in curves]
    return bool(np.all(same(shapes[0], shapes[-1])))


def _channels(passband, edges) -> Array:
    """Return the values at the nodes of one unit of flux in each channel, (Q, C)."""
    low, high = passband.rule.band.low_nm, passband.rule.band.high_nm
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("edges_nm must increase, shape (C + 1,)")
    if edges[0] < low or edges[-1] > high:
        raise ValueError(f"the channels must lie in the band, {low:g} to {high:g} nm")
    return jnp.stack(
        [
            at_nodes(passband, _box(a, b), np.union1d(edges, [low, high]), degree=0)
            for a, b in itertools.pairwise(edges)
        ],
        axis=1,
    )


def _box(low, high):
    """Return a flux of one between two wavelengths."""
    return lambda nm: jnp.where((nm >= low) & (nm < high), 1.0, 0.0)


@eqx.filter_jit
def _fit(law, data, status, response, columns, held, stars, names, count):
    """Return the factor of the columns and what a spectrum does to it.

    With them come the star of the exposures, the misfit that the columns leave, and the
    pixels that counted. The first ``count`` columns are the channels.
    """
    good = ~(is_unknown(status) | is_unknown(law.status))
    columns = jnp.where(good[..., None], columns, 0.0)
    response = jnp.where(good[:, None], response, 0.0)
    scored = law.given(data, status)
    weighed = scored.solve(columns)
    information = jnp.einsum("eyxi,eyxj->ij", weighed, columns)
    # Scaled to a unit diagonal, so that channels of any brightness are treated alike.
    size = jnp.sqrt(jnp.maximum(jnp.diagonal(information), 0.0))
    scale = jnp.where(size > 0, 1 / jnp.where(size > 0, size, 1.0), 0.0)
    values, vectors = linalg.eigh(scale[:, None] * information * scale)
    # What no pixel tells apart stays open, and the factor says so.
    seen = ~(values <= _OPEN * values[-1])  # a NaN stays in, and comes out as NaN
    root = jnp.sqrt(jnp.where(seen, values, 1.0))
    solve = jnp.where(seen, vectors, 0.0).T / root[:, None] * scale
    miss = jnp.where(good, data - law.center, 0.0)
    pulled = jnp.einsum("eyxi,eyx->i", weighed, miss)
    rhs = solve @ pulled
    rows = jnp.where(seen, vectors * root, 0.0).T * size
    responses = solve.T @ (solve @ jnp.einsum("eyxi,eqyx->iq", weighed, response))
    # The star is that of the light that was measured, so an exposure counts for it at
    # each node by what it says there of an even spectrum.
    even = jnp.sum(weighed[..., :count], axis=-1)
    share = jnp.einsum("eyx,eqyx->eq", even, response)
    share = jnp.where(jnp.sum(share, axis=0) > 0, share, 1.0)
    star = jnp.sum(share * stars, axis=0) / jnp.sum(share, axis=0)
    # What the mean of the law holds of the source, exposure by exposure.
    mean = jnp.einsum("eqyx,eq->eyx", response, held)
    point = solve.T @ (solve @ jnp.einsum("eyxi,eyx->i", weighed, mean))
    # The part of it that no coordinate holds leaves the mean again, or the constant
    # would depend on the guess. It moves nothing else: no column sees it.
    rest = mean - columns @ point
    solved, pull = jnp.moveaxis(scored.solve(jnp.stack([rest, miss], -1)), -1, 0)
    change = -jnp.sum(solved * miss) - jnp.sum(solved * rest) / 2
    constant = scored.log_prob + change + rhs @ rhs / 2
    # The weighted square of the frames less all that the columns hold of them.
    misfit = jnp.sum(pull * miss) + jnp.sum(solved * (2 * miss + rest)) - rhs @ rhs
    factor = Factor(names, point, rows, rhs, constant)
    return factor, responses, star, misfit, good.sum()
