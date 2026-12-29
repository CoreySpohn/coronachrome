"""The spectrum of every lenslet from one frame, with its errors."""

from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils import linalg
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.precision import require_float64
from hwoutils.status import PIXEL_UNKNOWN, as_status, is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff.light import BandRule, Image, Passband, as_passband
from priorities import SetLaw
from scipy.spatial import cKDTree

from coronachrome.lenslets import LensletSpectrograph
from coronachrome.measure import _channels

__all__ = [
    "LensletResponse",
    "PixelResponse",
    "SpectralCube",
    "extract_cube",
    "lenslet_response",
]

_SEEN = 1e-8  # tol: algorithm, a pixel is not known better than this over the peak
"""A pixel with a smaller share of the brightest one of its channel holds nothing."""
_SOLVED = 1e-12  # tol: algorithm, residual over the right side, in errors of a channel
_STEPS = 3000
"""Most steps of the solver. A whole frame takes 3 to 16, and 12 dead rows 15 to 900."""
_UNSOLVED = 1e-4  # tol: algorithm, a larger residual in errors makes a lenslet unknown
_OPEN = 1e10  # tol: algorithm, variance over that of a channel by itself
"""A channel beyond this is not measured: what is left of it is rounding."""
_ROUNDING = 1e-12  # tol: algorithm, share of the largest value that is none
_BATCH = 32
"""Lenslets whose pixels are in memory at one time."""


class PixelResponse(eqx.Module):
    """Integrated light in rectangular patches of one detector.

    Each row of boxes (L, C, h, w) is an independent input. Each column
    is a spectral channel for a lenslet, or a disjoint region of the
    same monochromatic image for a slicer. First (L, C, 2) gives the
    integer row and column of each upper left corner in science pixels.
    Regions may extend beyond the chip. There is no renormalization.
    """

    boxes: Array
    first: Array

    def __check_init__(self):
        """Require an integer detector origin for each patch."""
        if self.boxes.ndim != 4 or self.first.shape != (*self.boxes.shape[:2], 2):
            raise ValueError("give one row and column per response box")
        if not jnp.issubdtype(self.first.dtype, jnp.signedinteger):
            raise ValueError("pixel indices must be signed integers")

    def add(self, image: Array, flux: Array) -> Array:
        """Add the light of each input and region (L, C) to a 2D frame."""
        if (
            image.ndim != 2
            or not jnp.issubdtype(image.dtype, jnp.floating)
            or flux.shape != self.boxes.shape[:2]
        ):
            raise ValueError(
                "give a floating point frame and one flux per response box"
            )
        rows, columns = self._pixels(self.first)
        return image.at[rows[..., :, None], columns[..., None, :]].add(
            flux[..., None, None] * self.boxes,
            mode="drop",
            wrap_negative_indices=False,
        )

    def _pixels(self, first):
        """Return rows and columns of boxes, shapes (..., h) and (..., w)."""
        return tuple(
            first[..., axis, None] + jnp.arange(size, dtype=jnp.int32)
            for axis, size in enumerate(self.boxes.shape[-2:])
        )


class LensletResponse(eqx.Module):
    """What light on each lenslet adds to the record of a frame, channel by channel.

    Make it once with :func:`lenslet_response`. It does not depend on the data, so it
    serves every frame of an instrument that did not move.

    Attributes:
        boxes: Record in a box of pixels per photon/s/m^2/nm in one channel of one
            lenslet, shape (L, C, h, w).
        first: Row and column of the first pixel of each box in the frame, shape
            (L, C, 2). Boxes may reach beyond the frame.
        lenslets: Which lenslet of the raveled array each entry is, shape (L,). A
            lenslet that passes no light or whose light misses the frame has none.
        near: For each neighbor that shares pixels, its entry or -1, shape (L, M).
        steps: Way to these neighbors in the array, (j, i) each. The reverse of a step
            is as far from the other end.
        edges_nm: Edges of the channels, shape (C + 1,).
        n_lenslets: Lenslets along each side.
        shape: Shape of the frame.
        window: Pixels, rows and columns, that hold all boxes of any lenslet.
    """

    boxes: Array = eqx.field(converter=as_float_leaf)
    first: Array
    lenslets: Array
    near: Array
    steps: tuple[tuple[int, int], ...] = eqx.field(static=True)
    edges_nm: tuple[float, ...] = eqx.field(static=True)
    n_lenslets: int = eqx.field(static=True)
    shape: tuple[int, int] = eqx.field(static=True)
    window: tuple[int, int] = eqx.field(static=True)

    def frame(self, flux: ArrayLike) -> Array:
        """Return the record of a cube of spectra without noise, dark charge or offset.

        Args:
            flux: Flux in each channel and lenslet, shape (C, n, n). What is not finite
                counts as no light.

        Returns:
            The record, shape (ny, nx).
        """
        flux = jnp.asarray(flux)
        flux = flux.reshape(flux.shape[0], -1)[:, self.lenslets].T
        flux = jnp.where(jnp.isfinite(flux), flux, 0.0)
        return self.pixels.add(jnp.zeros(self.shape, self.boxes.dtype), flux)

    @property
    def pixels(self) -> PixelResponse:
        """Integrated patches without lenslet extraction metadata."""
        return PixelResponse(self.boxes, self.first)


class SpectralCube(eqx.Module):
    """The spectrum of every lenslet of a frame.

    ``flux[c, j, i]`` is the light that falls on lenslet ``[j, i]`` in channel ``c``,
    as a flux at the telescope: a source of flux ``F`` of which the lenslet gets the
    share ``p`` gives ``p * F``. The share of the light that the lenslet passes, the
    width of the spots and the light of its neighbors are taken out.

    **Neighboring channels of a lenslet are anticorrelated**, the more so the narrower
    they are against a spot. Whoever adds or compares channels needs ``covariance`` and
    not ``errors``.

    Attributes:
        flux: Photons/s/m^2/nm, shape (C, n, n), as images of the array (see
            :func:`~coronachrome.places.lattice`). NaN where ``status`` is unknown.
        covariance: Covariance of the channels of each lenslet, whatever its neighbors
            hold, shape (n, n, C, C). An unknown channel has an infinite variance.
        loss: Error of a channel over the error that it would have without neighbors,
            shape (C, n, n). For two spectra side by side whose round spots lie ``d``
            standard deviations apart it is ``1 / sqrt(1 - exp(-d**2 / 2))``.
        status: Status words, shape (C, n, n). Unknown is a channel without a good pixel
            and a lenslet whose channels no pixel tells apart, or that the fit did not
            get to in its steps.
        edges_nm: Edges of the channels in nm, shape (C + 1,).
    """

    flux: Array = eqx.field(converter=as_float_leaf)
    covariance: Array = eqx.field(converter=as_float_leaf)
    loss: Array = eqx.field(converter=as_float_leaf)
    status: Array = eqx.field(converter=as_status)
    edges_nm: tuple[float, ...] = eqx.field(static=True)

    @property
    def errors(self) -> Array:
        """Standard deviation of each channel by itself, shape (C, n, n)."""
        variance = jnp.diagonal(self.covariance, axis1=-2, axis2=-1)
        return jnp.sqrt(jnp.moveaxis(variance, -1, 0))


def lenslet_response(
    camera: LensletSpectrograph,
    detector,
    passband: Passband | BandRule,
    gain: ArrayLike,
    plan,
    *,
    edges_nm: ArrayLike | None = None,
    held: ArrayLike | None = None,
) -> LensletResponse:
    """Return what light on each lenslet adds to the frames of a spectrograph.

    The spots are those of ``camera.disperse`` and the pixels those of ``detector``, so
    a frame that both make is reproduced to the accuracy of its channels. Within a
    channel the spectrum is taken as flat.

    Args:
        camera: The spectrograph, with its calibration of the night.
        detector: The detector, an ``AbstractDetector`` of ``chargedup.integration``.
        passband: Passband of the instrument, or a rule for an ideal filter.
        gain: Electrons per photon/s/m^2/nm at each node, with the weight of the node
            and the time of the light in it, shape (Q,). In ``coronagraphoto`` this is
            ``instrument.response(telescope, detector) * rule.weights_nm *
            plan.live_time_s``.
        plan: Schedule of the read.
        edges_nm: Edges of the channels in nm, shape (C + 1,). None takes the pieces of
            the wavelength rule. One channel per two pixels is a good choice: a finer
            one makes neighbors uncertain and tells nothing new.
        held: Charge of the frame on ``detector.charge_grid``, for a detector whose
            record bends. None is a dark one.

    Returns:
        The response.
    """
    require_float64("lenslet_response")
    if not is_concrete(camera):
        raise TypeError("make the response outside of a compiled function")
    passband = as_passband(passband)
    rule = passband.rule
    camera.check_rule(rule)
    camera.check_detector(detector.array_grid)
    if edges_nm is None:
        edges_nm = [rule.band.low_nm, *(piece[1] for piece in rule.pieces)]
    edges = np.asarray(edges_nm, float)
    weights = np.asarray(_channels(passband, edges) * jnp.asarray(gain)[:, None])
    used = np.abs(weights) > _ROUNDING * np.abs(weights).max()
    # A channel that the instrument does not see has a place too, and no light there.
    used[0, ~used.any(axis=0)] = True
    n, count = camera.n_lenslets, edges.size - 1

    # Where the spots of each channel lie among the recorded pixels, rows first.
    at = [camera.spot_centers(nm) for nm in passband.nodes_nm]
    at = np.stack([np.stack(detector.grid.unit_to_pixel(*xy)[::-1]) for xy in at])
    reach = camera.spots.reach_px(camera.band) + detector.margin_px + 2
    low = np.stack([at[used[:, c]].min(axis=0) for c in range(count)]) - reach
    high = np.stack([at[used[:, c]].max(axis=0) for c in range(count)]) + reach
    first = np.floor(low).astype(np.int32)
    box = tuple(int(x) + 1 for x in np.ceil(high - first).max(axis=(0, 2, 3)))
    frame = detector.grid.shape
    on = [(first[:, a] < frame[a]) & (first[:, a] + box[a] > 0) for a in (0, 1)]
    seen = np.any(on[0] & on[1], axis=0)
    seen &= np.broadcast_to(np.asarray(camera.share) > 0, (n, n))
    if not seen.any():
        raise ValueError("no lenslet sends light to this detector")

    # Light in lenslets far from each other goes through the camera and the detector at
    # one time.
    every = 1
    while not _apart(first, seen, every, box):
        every += 1
    j, i = np.indices((n, n)) % every
    color = every * j + i
    light = np.stack([seen & (color == one) for one in range(every**2)]).astype(float)
    most = used.sum(axis=0).max()
    order = np.argsort(~used, axis=0, kind="stable")[:most].T
    nodes = np.asarray(passband.nodes_nm)[order]
    weights = np.where(used, weights, 0.0)[order, np.arange(count)[:, None]]
    held = jnp.zeros(detector.charge_grid.shape) if held is None else held
    lenslets = np.flatnonzero(seen)
    first = first.reshape(count, 2, -1)[:, :, lenslets].transpose(2, 0, 1)
    boxes = _boxes(
        camera,
        detector,
        plan,
        held,
        light,
        (jnp.asarray(nodes), jnp.asarray(weights), jnp.asarray(first).swapaxes(0, 1)),
        jnp.asarray(color.ravel()[lenslets]),
        box,
    )

    # Whatever pixels are bad later, two lenslets that share none now never will. So the
    # weak wings go here, and then every shared pixel counts.
    peak = jnp.max(jnp.abs(boxes), axis=(-2, -1), keepdims=True)
    boxes = jnp.where(jnp.abs(boxes) > _SEEN * peak, boxes, 0.0)
    start = first.min(axis=1)
    window = tuple(int(x) for x in (first.max(axis=1) - start).max(axis=0) + box)
    response = LensletResponse(
        boxes.swapaxes(0, 1),
        jnp.asarray(first),
        jnp.asarray(lenslets, jnp.int32),
        jnp.zeros((lenslets.size, 0), jnp.int32),
        (),
        tuple(edges.tolist()),
        n,
        frame,
        window,
    )
    return _with_neighbors(response, start)


def _apart(first, seen, every, box) -> bool:
    """Return whether the boxes of every so-many-th lenslet keep off each other."""
    rows, columns = np.nonzero(seen)
    color = every * (rows % every) + columns % every
    # Lenslets of two colors lie two boxes apart on a third axis.
    marked = (np.column_stack([channel[:, seen].T, color]) for channel in first)
    return not any(_overlaps(starts, (*box, 0.5)).size for starts in marked)


def _overlaps(starts, box):
    """Return the pairs of boxes that share a pixel, (P, 2), from their first ones."""
    # Whole numbers that differ by less than a box do so by one at least.
    reach = 1 - 0.5 / max(box)
    return cKDTree(starts / box).query_pairs(reach, p=np.inf, output_type="ndarray")


@eqx.filter_jit
def _boxes(camera, detector, plan, held, light, channels, color, box):
    """Return the record of each channel of each lenslet in its box, (C, L, h, w)."""
    cells, dark = detector.cells(), jnp.zeros(light.shape, jnp.int32)

    def one(channel):
        nodes, weights, first = channel

        def add(total, node):
            spots = camera.spread(light, dark, node[0], cells, ("source",))
            return total + node[1] * spots.data, None

        empty = jnp.zeros((light.shape[0], *cells.shape))
        total, _ = jax.lax.scan(add, empty, (nodes, weights))
        cutoff = camera.spots.finest_per_px(camera.band) / camera.pixel_arcsec
        image = Image(total, 0, cells, ("source",), "density", cutoff)
        charge = detector.gather(image).data
        record = jax.lax.map(lambda x: detector.push_forward(x, held, plan), charge)
        rows, columns = (first[:, a, None] + jnp.arange(box[a]) for a in (0, 1))
        at = color[:, None, None], rows[:, :, None], columns[:, None, :]
        inside = (rows >= 0)[:, :, None] & (columns >= 0)[:, None, :]
        return jnp.where(inside, record.at[at].get(mode="fill", fill_value=0.0), 0.0)

    return jax.lax.map(one, channels)


def _with_neighbors(response, start):
    """Find every step at which two lenslets share a pixel."""
    n, entry = response.n_lenslets, np.full((response.n_lenslets,) * 2, -1)
    lenslets = np.asarray(response.lenslets)
    entry.ravel()[lenslets] = np.arange(lenslets.size)
    j, i = np.divmod(lenslets, n)

    def entries(steps):
        """Return the entry of the lenslet a step away from each, or -1."""
        table = np.full((lenslets.size, len(steps)), -1, np.int32)
        for k, (dj, di) in enumerate(steps):
            to_j, to_i = j + dj, i + di
            on = (to_j >= 0) & (to_j < n) & (to_i >= 0) & (to_i < n)
            table[on, k] = entry[to_j[on], to_i[on]]
        return table

    # Every step on which two windows overlap for some pair, and its reverse. They are
    # sorted, so the reverse of a step is as far from the other end.
    one, two = _overlaps(start, response.window).T
    away = np.stack([j[two] - j[one], i[two] - i[one]], axis=1)
    steps = np.unique(np.concatenate([away, -away]), axis=0)
    if not steps.size:
        return response
    near = entries(steps)
    # One unusual pair can be the only overlap. Use support so that signed
    # responses cannot cancel, and bound the memory of the normal blocks.
    support = (response.boxes != 0).astype(response.boxes.dtype)
    trial = replace(response, boxes=support, near=jnp.asarray(near))
    close = np.zeros(len(steps), bool)
    for first in range(0, lenslets.size, 256):
        some = jnp.arange(first, min(first + 256, lenslets.size))
        blocks, _ = _normal(trial, jnp.ones(response.shape), None, some)
        close |= np.asarray(jnp.any(blocks[:, 1:] > 0, axis=(0, 2, 3)))
        if close.all():
            break
    close |= close[::-1]
    return replace(
        response,
        near=jnp.asarray(near[:, close]),
        steps=tuple(map(tuple, steps[close].tolist())),
    )


@eqx.filter_jit
def _normal(response, weights, data, which=None):
    """Return the products of each lenslet with itself and its neighbors.

    Args:
        response: The response.
        weights: Weight of each pixel, shape (ny, nx).
        data: What the pixels hold, or None.
        which: Entries to take, or None for all.

    Returns:
        ``sum(column * weight * column)``, shape (L, 1 + M, C, C), each lenslet itself
        first, and ``sum(column * weight * data)``, shape (L, C).
    """
    count, frame = len(response.edges_nm) - 1, response.shape
    weighted = jnp.zeros(frame) if data is None else weights * data

    def one(entry):
        start = response.first[entry].min(axis=0)
        rows, columns = (
            start[a] + jnp.arange(response.window[a], dtype=jnp.int32) for a in (0, 1)
        )
        inside = ((rows >= 0) & (rows < frame[0]))[:, None]
        inside = inside & (columns >= 0) & (columns < frame[1])

        def cut(image):
            """Return the pixels of an image in the window of this lenslet."""
            return jnp.where(inside, image[rows[:, None], columns], 0.0)

        def columns_of(other):
            """Return what each channel of a lenslet adds to this window, or nothing."""
            at = response.pixels._pixels(response.first[other] - start)
            at = jnp.arange(count)[:, None, None], at[0][:, :, None], at[1][:, None, :]
            boxes = jnp.where(other >= 0, response.boxes[other], 0.0)
            empty = jnp.zeros((count, *response.window))
            return empty.at[at].set(boxes, mode="drop", wrap_negative_indices=False)

        mine = columns_of(entry)
        weighed = mine * cut(weights)
        with_self = jnp.einsum("chw,dhw->cd", weighed, mine)
        with_near = jax.vmap(
            lambda other: jnp.einsum("chw,dhw->cd", weighed, columns_of(other))
        )(response.near[entry])
        blocks = jnp.concatenate([with_self[None], with_near])
        return blocks, jnp.einsum("chw,hw->c", mine, cut(weighted))

    if which is None:
        which = jnp.arange(response.lenslets.size)
    return jax.lax.map(one, which, batch_size=_BATCH)


@eqx.filter_jit
def extract_cube(
    law: SetLaw, data: ArrayLike, status: ArrayLike, response: LensletResponse
) -> SpectralCube:
    """Return the spectrum of every lenslet from one frame, by least squares.

    All lenslets and channels are fitted at once, each pixel weighted by one over its
    variance, so the light that a spectrum gets from its neighbors is separated and not
    counted twice. Bad pixels are left out, and the errors know it: they hold only what
    lies beyond the neighbors of a lenslet, and are within a hundredth of those of the
    whole frame beside a dead output of the detector. In an array with spectra 2.5
    pixels apart they were 8 percent too small beside 19 by 19 dead pixels. This is the
    extraction of CHARIS (Brandt et al. 2017, section 5.2) with the neighbors in the
    fit and not subtracted afterwards.

    **For the spectrum of one source take** :func:`~coronachrome.measure_spectrum` where
    the image of the source is known. It fits the frame itself, so the levels of dust
    and sky, a drift and a star image are in its errors. A cube knows of none of them.

    **The noise must not come from these data**: a variance read from the frame favors
    the pixels that came out low. Take the noise at the charge of a model. If there is
    none, extract once with ``law``, that of a dark frame, and once more with the noise
    of the light that came out and the same mean::

        share = detector.hardware.readout.effective_time_fraction
        model = detector.law(response.frame(cube.flux) / share, plan, 0)
        cube = extract_cube(replace(law, noise=model.noise), data, status, response)

    ``frame`` is what the pixels record, and a law takes the charge that they collect:
    a ramp of ``n`` single reads records ``1 - 1 / n`` of it.

    The noise of the pixels is taken as independent. Charge that couples to the
    neighbors makes the errors too small: by 2 percent where each of the four neighbors
    of a pixel gets 0.5 percent.

    Args:
        law: The law of the frame, from ``detector.law`` of ``chargedup``. Its mean is
            what the frame holds without the light of the lenslets, such as the dark
            charge and the offset. Light that the mean holds is missing in the cube.
        data: The recorded frame, shape (ny, nx).
        status: Its status words, same shape. An unknown pixel is left out.
        response: What :func:`lenslet_response` gives.

    Returns:
        The cube.
    """
    require_float64("extract_cube")
    if law.mean.shape != (1, *response.shape):
        raise ValueError(
            f"a cube comes from one frame of shape {response.shape}, and the law has "
            f"the shape {law.mean.shape}: extract each exposure by itself"
        )
    if law.image is not None or law.response.shape[-1] or law.noise.offsets is not None:
        raise ValueError(
            "the pixels of a cube are independent, and this law shares unknowns among "
            "them: take detector.law, or measure_spectrum for one source"
        )
    data, words = jnp.asarray(data), jnp.asarray(status) | law.status[0]
    variance = law.noise.variance[0]
    good = ~is_unknown(words) & jnp.isfinite(variance) & (variance > 0)
    weights = jnp.where(good, 1 / jnp.where(good, variance, 1.0), 0.0)
    miss = jnp.where(good, data - law.mean[0], 0.0)
    # A step and its reverse hold the same products, so half of them is all it takes.
    near = response.near
    half = near.shape[1] // 2
    blocks, pulled = _normal(replace(response, near=near[:, :half]), weights, miss)
    back = blocks[near[:, half:], half - jnp.arange(half)].swapaxes(-1, -2)
    blocks = jnp.concatenate([blocks, back], axis=1)

    # Scaled to a unit diagonal. A channel without light becomes one that knows nothing.
    count = pulled.shape[1]
    power = jnp.diagonal(blocks[:, 0], axis1=-2, axis2=-1)
    lit = power > _ROUNDING**2 * jnp.max(power)
    scale = jnp.where(lit, 1 / jnp.sqrt(jnp.where(lit, power, 1.0)), 0.0)
    own = scale[:, :, None] * blocks[:, 0] * scale[:, None, :]
    own = own + jnp.where(lit, 0.0, 1.0)[:, :, None] * jnp.eye(count)
    there = jnp.where(near[..., None] >= 0, scale[near], 0.0)
    shared = scale[:, None, :, None] * blocks[:, 1:] * there[:, :, None, :]
    # A masked lenslet can still contribute a measurable sum to a neighbor.
    # Fix only its null space to zero, leaving that sum free in the fit.
    values, vectors = linalg.eigh(jax.lax.stop_gradient(own))
    null = values <= _ROUNDING * values[:, -1:]
    unseen = jnp.where(null[:, None, :], vectors, 0.0)
    own = own + unseen @ unseen.swapaxes(-1, -2)
    root = jnp.linalg.cholesky(own)
    known = lit & ~jnp.any(null, axis=1)[:, None]

    def apply(x):
        others = jnp.einsum("lmcd,lmd->lc", shared, x[near])
        return jnp.einsum("lcd,ld->lc", own, x) + others

    def undo(root, x):
        """Solve for each lenslet by itself."""
        return jax.vmap(lambda r, b: jax.scipy.linalg.cho_solve((r, True), b))(root, x)

    # How the solver gets to its answer has no slope.
    guess = partial(undo, jax.lax.stop_gradient(root))
    right = jnp.where(lit, scale * pulled, 0.0)
    found, _ = jax.scipy.sparse.linalg.cg(
        apply, right, tol=_SOLVED, maxiter=_STEPS, M=guess
    )
    unsolved = jnp.abs(right - apply(found)) > _UNSOLVED

    alone = undo(root, jnp.broadcast_to(jnp.eye(count), own.shape))
    spread = _with_neighbors_free(response, own, shared)
    variance = jnp.diagonal(spread, axis1=-2, axis2=-1)
    known = known & (variance < _OPEN) & ~jnp.any(unsolved, axis=1)[:, None]
    loss = jnp.sqrt(variance / jnp.diagonal(alone, axis1=-2, axis2=-1))
    pair = known[:, :, None] & known[:, None, :]
    covariance = scale[:, :, None] * spread * scale[:, None, :]
    nothing = jnp.where(jnp.eye(count) > 0, jnp.inf, 0.0)
    covariance = jnp.where(pair, covariance, nothing)

    side = response.n_lenslets

    def lay(values, empty):
        """Put the values of the entries on the image of the array, (C, n, n)."""
        whole = jnp.full((side**2, count), empty)
        whole = whole.at[response.lenslets].set(jnp.where(known, values, empty))
        return whole.T.reshape(count, side, side)

    whole = jnp.broadcast_to(nothing, (side**2, count, count))
    return SpectralCube(
        lay(scale * found, jnp.nan),
        whole.at[response.lenslets].set(covariance).reshape(side, side, count, count),
        lay(loss, jnp.nan),
        lay(jnp.zeros(known.shape, jnp.int32), PIXEL_UNKNOWN),
        response.edges_nm,
    )


def _with_neighbors_free(response, own, shared):
    """Return the covariance of each lenslet with its neighbors free.

    What two spectra share is that of this frame: a dead pixel or a bright one can bring
    two close that hardly touch. What lies beyond the neighbors is held, which is off by
    the fourth power of what two spectra share.
    """
    # The lenslet itself comes last, so the last block of the root is all it takes.
    steps, count = np.array([*response.steps, (0, 0)]), own.shape[-1]
    place = {step: k for k, step in enumerate(map(tuple, steps.tolist()))}
    away = np.array([[place.get(tuple(b - a), -1) for b in steps] for a in steps])
    blocks, size = jnp.concatenate([shared, own[:, None]], axis=1), len(steps) * count

    def one(entry):
        who = jnp.append(response.near[entry], entry)
        here = who >= 0
        both = here[:, None] & here & (away >= 0)
        matrix = jnp.where(both[..., None, None], blocks[who[:, None], away], 0.0)
        # Two neighbors that no pixel tells apart leave a root.
        extra = jnp.repeat(jnp.where(here, _ROUNDING, 1.0), count)
        matrix = matrix.swapaxes(1, 2).reshape(size, size) + jnp.diag(extra)
        root = jnp.linalg.cholesky(matrix)[-count:, -count:]
        half = jax.scipy.linalg.solve_triangular(root, jnp.eye(count), lower=True)
        return half.T @ half

    return jax.lax.map(one, jnp.arange(own.shape[0]), batch_size=_BATCH)
