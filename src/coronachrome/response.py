"""Integrated responses of independent sources behind a coherent image slicer."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import refuse_if
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from jaxtyping import Array, ArrayLike

from coronachrome.cube import PixelResponse
from coronachrome.grating import GratingGeometry
from coronachrome.slicer import SlicerTrain


def slicer_response(
    train: SlicerTrain,
    prepared: Array,
    wavelength_nm: ArrayLike,
    *,
    box: tuple[int, int] = (51, 21),
    order: int = 6,
) -> PixelResponse:
    """Tabulate monochromatic point images on one G395H detector.

    Give train.prepare(fields, wavelength_nm) for independent entrance
    fields (points, rows, columns). The same openings serve both chips.
    Each box contains the interference of *all* beams. Assign rows to
    the nearest trace at this color, then limit the columns to the box.
    Flux outside these patches is discarded, including diffracted wings.
    Increase the window and the pixel Gauss order to check convergence.

    The projected pitch and extent accommodate a 16.6 by 7.9 m grating
    at 2.87 to 5.27 microns. The origin and orientation follow the chip.
    Multiply each row of boxes by that point's photons in the wavelength
    bin with PixelResponse.add. Mask bad pixels after adding the spectrum.
    Changing the wavefront, pointing or wheel requires a new table.
    """
    g = train.geometry
    require_float64("sliced response", train, prepared)
    if not isinstance(g, GratingGeometry):
        raise TypeError("use a calibrated grating geometry")
    if min(*box, order) < 1:
        raise ValueError("give positive pixel counts and integration order")
    nm = refuse_if(
        ~((wavelength_nm >= g.band_nm[0]) & (wavelength_nm <= g.band_nm[1])),
        jnp.asarray(wavelength_nm),
        "outside the calibrated band",
    )
    slits = train._nodes(nm)
    center = train.slits.centers_arcsec
    registration = g.registration(slits, center)
    # The highest field frequency is half the intensity cutoff.
    shape = (5120, 192)
    dx, dy = 0.02, 0.04
    stencil = ShortRead(0.29, (112, 40), margin=8)
    read = ShortRead(0.29, (192, 144), margin=8)
    h, w = box
    offset, weight = gauss_legendre_rule(-0.5, 0.5, order)
    weights = jnp.asarray(np.outer(weight, weight).ravel())
    idx = jnp.arange(len(center), dtype=jnp.int32)
    col, row = jax.vmap(lambda i: g.detector(i, 0.0, 0.0, nm))(idx)
    first = jnp.rint(jnp.stack((row, col), 1)).astype(jnp.int32) - jnp.array(
        [h // 2, w // 2], jnp.int32
    )
    rows = first[:, :1] + jnp.arange(h, dtype=jnp.int32)
    owner = jnp.argmin(abs(rows[:, :, None] - row), axis=2)
    start = jnp.rint(center[:, ::-1] / jnp.array([dy, dx])).astype(jnp.int32)
    room = jnp.array(shape, jnp.int32) - jnp.array(read.count, jnp.int32)
    start = jnp.clip(start + room // 2, 0, room)

    def point(image):
        wave = train.relay.grating_grid(
            image, slits, registration, nm, shape, (dx, dy), stencil
        )

        def patch(i):
            y0, x0 = start[i]
            table = jax.lax.dynamic_slice(wave, (y0, x0), read.count)
            x = first[i, 1] + jnp.arange(w, dtype=jnp.int32)
            y = rows[i]
            good = (owner[i] == i) & (y >= 0) & (y < g.chip_shape[0])
            valid = good[:, None] & ((x >= 0) & (x < g.chip_shape[1]))
            # Do not evaluate the camera beyond its calibrated domain.
            a = jnp.where(valid, x, 0)[..., None] + np.tile(offset, order)
            b = jnp.where(valid, y[:, None], 0)[..., None] + np.repeat(offset, order)
            p, q, area = g.inverse(a, b, nm)
            u = p / dx + (shape[1] // 2 - x0)
            v = q / dy + (shape[0] // 2 - y0)
            intensity = abs(read.at(read.filtered(table), u, v)) ** 2
            counts = (intensity * area * weights).sum(-1) * g.pixel_arcsec**2
            return jnp.where(valid, counts, 0.0), jnp.any(
                valid[..., None] & ~read.holds(u, v)
            )

        values, bad = jax.lax.map(jax.checkpoint(patch), idx)
        return refuse_if(bad, values, "box extends beyond the grating samples")

    boxes = jax.lax.map(jax.checkpoint(point), jnp.swapaxes(prepared, 0, 1))
    return PixelResponse(boxes, jnp.broadcast_to(first, (*boxes.shape[:2], 2)))


def slicer_image(
    train: SlicerTrain,
    field_at: Callable[[Array], Array],
    wavelengths_nm: Array,
    photons: Array,
    bad: Array,
    *,
    box: tuple[int, int] = (51, 21),
    order: int = 6,
) -> Array:
    """Stream one chip, integrating independent sources and colors.

    field_at(nm) supplies complex unit fields (points, rows, columns)
    sampled on train.cells() in the rectified entrance frame. Give
    wavelengths (colors,) and detected photons before modeled stops
    (colors, points), including spectral integration weights exactly
    once. For a continuum check spacing against train.largest_gap_nm
    and refine further for narrow spectral features. A discrete line
    needs only its own wavelength. Bad is a boolean mask in science
    orientation, True where the returned image should be NaN.
    """
    shape = train.geometry.chip_shape
    if bad.shape != shape or bad.dtype != jnp.bool_:
        raise ValueError("give a boolean bad pixel mask for this chip")
    if photons.ndim != 2 or wavelengths_nm.shape != (len(photons),) or not photons.size:
        raise ValueError("give one photon count per wavelength and point")

    def add(image, sample):
        nm, counts = sample
        fields = field_at(nm)
        if fields.shape != (len(counts), *train.cells().shape):
            raise ValueError("give one entrance field per point")
        prepared = train.prepare(fields, nm)
        table = slicer_response(train, prepared, nm, box=box, order=order)
        per_box = jnp.broadcast_to(counts[:, None], table.boxes.shape[:2])
        return table.add(image, per_box), None

    blank = jnp.zeros(shape, train.geometry.camera.dtype)
    image, _ = jax.lax.scan(jax.checkpoint(add), blank, (wavelengths_nm, photons))
    return jnp.where(bad, jnp.nan, image)
