"""Integrated responses of independent sources behind a coherent image slicer."""

from collections.abc import Callable

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import refuse_if
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from jaxtyping import Array, ArrayLike
from optixstuff.spectral import _lagrange

from coronachrome.cube import PixelResponse
from coronachrome.slicer import SlicerTrain

_BATCH = 16  # fine bins resident together, independent of the stencil width


def _windows(row, col, box):
    """Give the union a continuous transmission and each pixel a single owner."""
    rays = jnp.stack((row, col), 1)
    rays = refuse_if(~jnp.isfinite(rays), rays, "invalid central ray")
    first = jnp.ceil(rays - jnp.asarray(box) / 2).astype(jnp.int32)

    # With disjoint second neighbors a pixel sees at most two windows.
    # Sort afresh at each color. A single ordering can miss a crossing.
    order = jnp.argsort(row)
    rank = jnp.argsort(order)
    crowd = row[order[2:]] - row[order[:-2]] < box[0]
    first = refuse_if(crowd, first, "three trace windows overlap in height")
    near = rank[:, None] + jnp.arange(-1, 2)
    which = order[jnp.clip(near, 0, len(row) - 1)]

    def edge(start, centers, width):
        pixels = start + jnp.arange(width, dtype=jnp.int32)
        distance = width / 2 - abs(pixels[..., None] - centers[which][:, None])
        return jnp.sin(jnp.pi * jnp.clip(distance, 0, 0.5)) ** 2

    y = edge(first[:, :1], row, box[0])
    x = edge(first[:, 1:], col, box[1])
    cover = y[:, :, None] * x[:, None]
    cover *= ((near >= 0) & (near < len(row)))[:, None, None]
    before, own, after = jnp.moveaxis(cover, -1, 0)
    other = before + after
    return first, jnp.where((own > before) & (own >= after), own + (1 - own) * other, 0)


def _centers(geometry, nm):
    """Chief rays in science coordinates, including the wheel rotation."""
    return jax.vmap(lambda i: geometry.detector(i, 0.0, 0.0, nm))(
        jnp.arange(len(geometry.incident))
    )


def _coordinates(g, nm, shape, samples):
    """Fit the inverse and its area locally on six Chebyshev points per axis."""
    x, y = _centers(g, nm)
    axes = []
    for n in shape:
        d = (np.arange(n) - n // 2) / samples
        nodes = np.polynomial.chebyshev.chebpts1(6) * max(abs(d))
        axes.append((nodes, _lagrange(nodes, d)))
    (v, wy), (u, wx) = axes
    p, q, area = g.inverse(x[:, None, None] + u, y[:, None, None] + v[:, None], nm)
    return tuple(wy.T @ a @ wx for a in (p, q, area * g.pixel_arcsec**2))


@eqx.filter_jit
def slicer_response(
    train: SlicerTrain,
    fields: Array,
    wavelength_nm: ArrayLike,
    *,
    box: tuple[int, int] = (51, 29),
    samples: int = 5,
) -> tuple[Array, Array]:
    """Hold the moving irradiance and transmitted slit power at one optical node.

    Fields are unit-power complex amplitudes per arcsec on train.cells(),
    shape (points, rows, columns). The output table has axes strip, point,
    row offset and column offset, centered on each chief ray. Every patch
    contains *all* strips of one point added as waves. Filter the squared
    modulus once for subsequent pixel integration. The second return value
    gives the power of each point at the exit openings, before the grating.

    The grating sampling is for G395H, 2.87 to 5.27 microns. Resolve the
    intensity on both detector axes below 0.34 cycles per sample. Increase
    samples per pixel, box and density of optical nodes to check convergence.
    """
    require_float64("sliced response", train, fields)
    if len(box) != 2 or any(type(k) is not int or k < 1 for k in (*box, samples)):
        raise ValueError("give positive pixel counts and sampling")
    g = train.geometry
    nm = refuse_if(
        ~((wavelength_nm >= g.band_nm[0]) & (wavelength_nm <= g.band_nm[1])),
        jnp.asarray(wavelength_nm),
        "outside the calibrated band",
    )
    prepared = train.prepare(fields, nm)
    nodes = train._nodes(nm)
    centers = train.slits.centers_arcsec
    registration = g.registration(nodes, centers)
    # Allow 6.72 arcsec in height per strip and one spare at each end.
    # The actual coverage is checked at both deposition and readout.
    shape = (168 * (len(centers) + 2), 240)
    dx, dy = 0.02, 0.04
    stencil = ShortRead(0.29, (112, 40), margin=8)
    read = ShortRead(0.29, (224, shape[1]), margin=8)
    origin = jnp.rint(centers[:, 1] / dy).astype(jnp.int32)
    start = jnp.clip(
        origin + (shape[0] - read.count[0]) // 2, 0, shape[0] - read.count[0]
    )
    pixel = _sampling(box, samples)
    # The field has half the bandwidth of its squared modulus. Read
    # the curved camera on the coarser mesh and refine before squaring.
    rate = (samples + 1) // 2
    mesh = ShortRead(
        0.29,
        tuple(2 * int(np.ceil(n / 2 * rate / samples)) + 17 for n in pixel.count),
        points=12,
        margin=8,
    )
    up, across = (
        mesh.weights(m // 2 + (np.arange(n) - n // 2) * (rate / samples), axis)
        for axis, (m, n) in enumerate(zip(mesh.count, pixel.count, strict=True))
    )
    p, q, area = _coordinates(g, nm, mesh.count, rate)
    u = p / dx + shape[1] // 2
    v = q / dy + shape[0] // 2 - start[:, None, None]
    area = refuse_if(~read.holds(u, v), area, "enlarge the grating sampling region")

    def point(image):
        wave = train.relay.grating_grid(
            image, nodes, registration, nm, shape, (dx, dy), stencil
        )

        def patch(args):
            first, x, y, weight = args
            table = jax.lax.dynamic_slice_in_dim(wave, first, read.count[0])
            field = read.at(read.filtered(table), x, y)
            return pixel.filtered(abs(up @ (field * jnp.sqrt(weight)) @ across.T) ** 2)

        return jax.lax.map(jax.checkpoint(patch), (start, u, v, area))

    profiles = jax.lax.map(jax.checkpoint(point), prepared.swapaxes(0, 1))
    return profiles.swapaxes(0, 1), (abs(prepared) ** 2).sum((0, 2, 3))


def _sampling(box, samples):
    """Leave a full pixel for the subpixel shift plus the filter margin."""
    shape = tuple(2 * (((n + 1) * samples + 1) // 2 + 9) + 1 for n in box)
    return ShortRead(0.34, shape, points=14, margin=9)


def _integral(read, axis, offset, length, samples):
    """Integrate a translated profile at a common phase on a row of pixels."""
    q, w = gauss_legendre_rule(-0.5, 0.5, 8)
    n = read.count[axis]
    first, weight = read.near(n // 2 + samples * (offset + q), axis)
    index = first[:, None] + jnp.arange(read.points, dtype=jnp.int32)
    one = jnp.zeros(n).at[index].add(w[:, None] * weight)
    # Only zeros wrap. Every read is inside the filter margin.
    return one[(jnp.arange(n) - samples * jnp.arange(length)[:, None]) % n]


@eqx.filter_jit
def _project(g, profiles, weights, nm, counts, box, samples):
    """Integrate each moving patch in detector coordinates before scattering."""
    read = _sampling(box, samples)
    x, y = jax.vmap(lambda wave: _centers(g, wave))(nm)
    first, window = jax.lax.map(lambda p: _windows(*p, box), (y, x))
    delta = first - jnp.stack((y, x), -1)

    def strip(args):
        stack, shift = args
        fine = jnp.einsum("bn,nshw->bshw", weights, stack)
        up, across = (
            jax.vmap(
                lambda d, axis=axis, length=length: _integral(
                    read, axis, d, length, samples
                )
            )(shift[:, axis])
            for axis, length in enumerate(box)
        )
        patches = up[:, None] @ (fine @ across[:, None].swapaxes(-1, -2))
        # Truncate interpolation undershoots on unit responses only.
        return jnp.einsum("bs,bshw->bhw", counts, jnp.maximum(0, patches))

    result = jax.lax.map(jax.checkpoint(strip), (profiles, delta.swapaxes(0, 1)))
    return PixelResponse(result.swapaxes(0, 1) * window, first)


def slicer_image(
    train: SlicerTrain,
    field_at: Callable[[Array], Array],
    nodes_nm: np.ndarray,
    wavelengths_nm: np.ndarray,
    photons: Array,
    *,
    box: tuple[int, int] = (51, 29),
    samples: int = 5,
) -> tuple[Array, Array]:
    """Disperse fine bins and return the chip and power through the exit slits.

    The two fixed wavelength grids are host arrays in nm. Give integrated
    counts (bins, points), including exposure, efficiency and bin width
    exactly once. An unresolved line can have its own wavelength and count.
    Each call to field_at(nm) supplies all independent complex entrance fields.
    Use six or more increasing optical nodes covering every bin. For a few
    discrete lines use the lines themselves as nodes. Interpolate the
    optics in reciprocal wavelength on up to six neighboring nodes,
    translating to the calibrated ray of each actual bin. No spectral
    smoothness or monotonic detector dispersion is required.

    The host streams a rolling stencil through compiled kernels. For reverse
    mode split long observations into sections with the full stencil around
    every bin. Sum disjoint sets of bins. Optical undershoots are clipped
    per point and bin before multiplying by the spectrum. The window tapers
    over the outer half pixel and admits at most two traces at each row.
    """
    nodes, bins = (np.asarray(v, dtype=np.float64) for v in (nodes_nm, wavelengths_nm))
    if (
        nodes.ndim != 1
        or not nodes.size
        or not np.all(np.diff(nodes) > 0)
        or not np.isfinite(nodes).all()
        or nodes[0] <= 0
    ):
        raise ValueError("give increasing optical wavelengths")
    if (
        photons.ndim != 2
        or bins.shape != (len(photons),)
        or not photons.size
        or not np.all((bins >= nodes[0]) & (bins <= nodes[-1]))
    ):
        raise ValueError("give one count per bin and point within the node range")
    photons = refuse_if(
        ~jnp.isfinite(photons) | (photons < 0), photons, "invalid photon counts"
    )
    g = train.geometry
    image = jnp.zeros(g.chip_shape, g.camera.dtype)
    through = jnp.zeros((), g.camera.dtype)
    width = min(len(nodes), 6)
    left = np.clip(np.searchsorted(nodes, bins) - width // 2, 0, len(nodes) - width)
    cache = {}
    for start in np.unique(left):
        indices = range(start, start + width)
        cache = {i: cache[i] for i in indices if i in cache}
        for i in indices:
            if i not in cache:
                nm = jnp.asarray(nodes[i], dtype=g.camera.dtype)
                cache[i] = slicer_response(
                    train, field_at(nm), nm, box=box, samples=samples
                )
        tables, powers = zip(*(cache[i] for i in indices), strict=True)
        if powers[0].shape != photons.shape[1:]:
            raise ValueError("give one entrance field per point")
        ix = np.flatnonzero(left == start)
        basis = _lagrange(1 / nodes[indices], 1 / bins[ix]).T
        through += jnp.sum((basis @ jnp.stack(powers)) * photons[ix])
        profiles = jnp.stack(tables, 1)
        # Pad the last batch with zero response, never extra light.
        n = min(_BATCH, len(bins))
        for j in range(0, len(ix), n):
            part = ix[j : j + n]
            pad = n - len(part)
            take = np.pad(part, (0, pad), mode="edge")
            weights = np.pad(basis[j : j + n], ((0, pad), (0, 0)))
            pixels = _project(
                g,
                profiles,
                jnp.asarray(weights),
                jnp.asarray(bins[take]),
                photons[take],
                box,
                samples,
            )
            image = pixels.add(image, jnp.ones(pixels.boxes.shape[:2]))
    return image, through
