"""Coherent slice diffraction and integration along moving spectral traces."""

from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
from math import ceil

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import as_float64, refuse_if
from hwoutils.numerics import eps
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from hwoutils.status import PIXEL_UNKNOWN
from jaxtyping import Array, ArrayLike
from optixstuff.camera import AbstractCamera
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image
from optixstuff.spectral import Band, SpectralBreaks, lagrange_basis

from coronachrome.cube import _pixels, _scatter
from coronachrome.traces import TraceGeometry, _plane

_POWER = 1e-6  # tol: algorithm, unit power on the entrance grid
_ROUND = 1e-10  # tol: algorithm, scatter sum relative to incident power


class Openings(eqx.Module):
    """Disjoint rectangles with centers and full sizes (N,2) in arcsec.

    Give Gauss orders (along, across) for the local rectangle.
    """

    centers_arcsec: Array = eqx.field(converter=as_float64)
    size_arcsec: Array = eqx.field(converter=as_float64)
    quadrature_order: tuple[int, int] = eqx.field(static=True, converter=tuple)

    def __check_init__(self):
        """Reject an invalid layout before fitting."""
        n = len(self.centers_arcsec)
        if (
            not n
            or self.centers_arcsec.shape != (n, 2)
            or self.size_arcsec.shape != (n, 2)
        ):
            raise ValueError("give a center and two dimensions per aperture")
        if len(self.quadrature_order) != 2 or any(
            type(k) is not int or k < 1 for k in self.quadrature_order
        ):
            raise ValueError("give two positive integer orders")
        self._sizes()

    def _sizes(self):
        """Check both pairs of separating axes again after any fit update."""
        size, center = self.size_arcsec, self.centers_arcsec
        delta = center[:, None] - center
        reach = (size[:, None] + size) / 2
        slack = 32 * eps(size) * reach
        apart = (abs(delta) + slack >= reach).any(-1)
        valid = jnp.all(apart | apart.T | jnp.eye(len(size), dtype=bool))
        return refuse_if(
            ~valid | ~jnp.isfinite(size + center) | (size <= 0),
            size,
            "overlap or invalid aperture dimensions",
        )

    def quadrature(self, bandwidth: Array) -> tuple[Array, Array, Array]:
        """Return local x, y and square roots of area on the clear rectangles.

        Bound the quadrature error of the Fourier sampling Gram matrix
        by one double precision spacing. Bandwidth gives full widths in
        cycles per arcsec, projected onto the two local axes.
        """
        size = self._sizes()
        # Reserve two thirds of the mantissa for the local coordinate.
        # Otherwise adding a large origin can merge distinct Gauss nodes.
        size = refuse_if(
            abs(self.centers_arcsec) * bandwidth > eps(size) ** (-1 / 3),
            size,
            "recenter unresolved aperture coordinates",
        )
        volume = jnp.prod(size * bandwidth, axis=1).sum()
        exponent = np.pi * np.sinh(1.0) * size * bandwidth - 2 * jnp.asarray(
            self.quadrature_order[::-1]
        )
        bound = 8 * volume * jnp.exp(exponent).sum(axis=1)
        size = refuse_if(
            ~(bound <= eps(size)), size, "increase aperture quadrature order"
        )
        (v, wy), (u, wx) = (
            gauss_legendre_rule(-0.5, 0.5, n) for n in self.quadrature_order
        )
        root = jnp.sqrt(jnp.prod(size, 1)[:, None, None] * np.outer(wy, wx))
        return size[:, :1] * u, size[:, 1:] * v, root * (1 - eps(size))


class SlicerSpectrograph(AbstractCamera):
    """A coherent camera with one shared grating and one or more chips.

    Pass a relay made by physicaloptix.SlicerRelay. Its reimage method
    supplies the weighted fields at the slits and grating_field propagates
    each coherent sum onto a regular grid. Rectangles, paths and pupil
    displacements use the same slice order throughout.

    The single-wavelength camera views chip_index. band_image returns all
    chips together. Shapes, window and Gauss orders are (rows, columns).
    Pitch and projected widths are (x, y). The table budget in bytes
    controls optical batching. Allow separately for FFTs and the frames.
    """

    slices: Openings
    slits: Openings
    grid: PixelGrid = eqx.field(static=True)
    geometry: TraceGeometry
    relay: eqx.Module
    grating_shape: tuple[int, int] = eqx.field(static=True)
    pitch_arcsec: tuple[float, float] = eqx.field(static=True)
    deposit: ShortRead
    read: ShortRead
    box: tuple[int, int] = eqx.field(static=True)
    samples: int = eqx.field(static=True)
    pupil_m: float = eqx.field(static=True)
    tolerance: float = eqx.field(static=True, default=0.001)
    table_bytes: int = eqx.field(static=True, default=590 << 20)
    chip_index: int = eqx.field(static=True, default=0)
    _intervals: int = eqx.field(static=True, default=0)
    _cutoff: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        """Check entrance sampling and requested resolution."""
        if self.grid.unit != "arcsec" or self.grid.step <= 0:
            raise ValueError("the entrance needs upright square samples in arcsec")
        if (
            not 0 < self.tolerance < 1
            or min(*self.box, self.samples, self.table_bytes) <= 0
        ):
            raise ValueError("give positive sampling and fractional error below one")
        if len(self.slits.size_arcsec) != len(self.relay.slice_piston_nm):
            raise ValueError("give one mirror per slice")

    @classmethod
    def from_geometry(
        cls,
        geometry: TraceGeometry,
        relay: eqx.Module,
        grid: PixelGrid,
        slice_quadrature: tuple[int, int],
        slit_quadrature: tuple[int, int],
        **sampling,
    ):
        """Rectify adjacent sky slices and pass their geometric widths at the slits."""
        center, size, exit_center = geometry._layout()
        camera = cls(
            Openings(center, size, slice_quadrature),
            Openings(exit_center, size, slit_quadrature),
            grid,
            geometry,
            relay,
            **sampling,
        )
        intervals, cutoff = _design(camera)
        return replace(camera, _intervals=intervals, _cutoff=cutoff)

    def cells(self) -> PixelGrid:
        """Return the common focal sampling in arcsec."""
        return self.grid

    def check_detector(self, grid: PixelGrid) -> None:
        """Check the calibrated pixel frame. band_image accounts for missing silicon."""
        chip = self.geometry.chips[self.chip_index]
        if (
            grid.unit != "arcsec"
            or grid.shape != chip.shape
            or grid.step != chip.pixel_arcsec
            or grid.center_x
            or grid.center_y
        ):
            raise ValueError(
                f"expected zero-based {chip.shape} detector at "
                f"{chip.pixel_arcsec} arcsec per pixel"
            )

    def sky_to_slicer(self, offset_arcsec: ArrayLike, nm: ArrayLike) -> Array:
        """Rectify a V2,V3 offset from the IFU reference at midband, in arcsec.

        Positive offsets move the source. Subtract a positive pointing.
        Interpolate the scale at the physical slice centers for continuity.
        """
        g = self.geometry
        delta = g._sky_origin(g.band.center_nm) - g._sky_origin(nm)
        x, y = _plane(g.sky_coefficients[1], *(jnp.asarray(offset_arcsec) + delta))
        cx, _, w, h = g.apertures_m.T
        i = jnp.argsort(cx)
        size = self.slices.size_arcsec
        if len(cx) == 1:
            return jnp.array([(x - cx[0]) * size[0, 0] / w[0], y * size[0, 1] / h[0]])
        frac = jnp.interp(
            x,
            cx[i],
            self.slices.centers_arcsec[i, 0],
            left="extrapolate",
            right="extrapolate",
        )
        return jnp.stack((frac, y * jnp.interp(x, cx[i], (size[:, 1] / h)[i])))

    def _delay_nm(self):
        r = self.relay
        walk = (arcsec_to_lambda_d(self.slits.size_arcsec, 1.0, 1) * abs(r.walk_m)).sum(
            1
        ) / 2
        change = abs(r.slice_ramp_nm).sum((1, 2)) + walk
        return (r.slice_piston_nm + change).max() - (r.slice_piston_nm - change).min()

    def largest_gap_nm(self, nm: ArrayLike) -> Array:
        """Half a cycle of spectral motion and differential delay, in nm."""
        g = self.geometry
        _, scale = g._frame(g._sizes())
        speed = 2 * abs(g.order * g.groove_density_per_nm / scale[0])
        rate = arcsec_to_lambda_d(speed, jnp.asarray(nm), g.grating_width_m[0])
        return 0.5 / (rate + self._delay_nm() / jnp.asarray(nm) ** 2)

    def rule(self, band: Band, *models: SpectralBreaks, order: int = 4) -> BandRule:
        """Size logarithmic panels directly for the blue end of the band.

        The allowed fractional gap increases with wavelength. Bound even
        the gap across two adjacent panels using the larger panel width.
        """
        x, _ = gauss_legendre_rule(0.0, 1.0, order)
        gap = max(np.diff(x, prepend=x[-1] - 1))
        relative = float(self.largest_gap_nm(band.low_nm)) / band.low_nm
        n = ceil(np.log(band.high_nm / band.low_nm) / np.log1p(relative / gap))
        edges = np.geomspace(band.low_nm, band.high_nm, n + 1)
        rule = BandRule.from_band(band, *models, order=order, breaks_nm=edges[1:-1])
        self.check_rule(rule)
        return rule

    def _prepare(self, data, nm):
        """Integrate the focal field and propagate through the two openings."""
        r, g = self.relay, self.geometry
        scale = arcsec_to_lambda_d(1, nm, 1)
        width = r.mirror_width_m + 2 * abs(r.mirror_center_m)
        u, v, root = self.slices.quadrature(
            jnp.maximum(width * scale, 1 / self.grid.step)
        )
        cx, cy = self.slices.centers_arcsec.T
        x, _ = self.grid.unit_to_pixel(u + cx[:, None], jnp.zeros_like(u))
        _, y = self.grid.unit_to_pixel(jnp.zeros_like(v), v + cy[:, None])
        read = ShortRead(0.2, self.grid.shape, points=14, margin=9)
        data = refuse_if(
            ~jnp.all(read.holds(x, read.margin)) | ~jnp.all(read.holds(read.margin, y)),
            data,
            "enlarge the entrance grid",
        )
        cut = jax.lax.map(
            lambda pair: read.weights(pair[1], 0) @ data @ read.weights(pair[0], 1).T,
            (x, y),
        )
        center = self.slits.centers_arcsec
        band = g._bounds(center, self.slits.size_arcsec, g.grating_width_m * scale)
        width = r.mirror_width_m + 2 * abs(r.mirror_center_m + r.walk_m)
        nodes = self.slits.quadrature(jnp.maximum(width * scale, band))
        slit = r.reimage(cut * root[:, None], (u, v, root), nodes, nm)
        return slit, nodes, g._registration(nodes, center)

    def _waves(self, field, nm):
        slit, nodes, registration = self._prepare(field.data, nm)

        def point(image):
            return self.relay.grating_field(
                image,
                nodes,
                registration,
                nm,
                self.geometry.grating_width_m,
                self.grating_shape,
                self.pitch_arcsec,
                self.deposit,
            )

        wave, passed, finite = jax.lax.map(jax.checkpoint(point), slit.swapaxes(0, 1))
        return wave, jnp.stack(
            [(abs(slit) ** 2).sum((0, 2, 3)), passed, finite], axis=1
        )

    def _read(self, wave, p, q):
        """Read curved coordinates on overlapping local pieces of the same wave."""
        h, w = self.grating_shape
        dx, dy = self.pitch_arcsec
        rh, rw = self.read.count
        origin = jnp.rint(
            self.slits.centers_arcsec[:, ::-1] / jnp.array([dy, dx])
        ).astype(jnp.int32)
        start = jnp.clip(
            origin + jnp.array([(h - rh) // 2, (w - rw) // 2], jnp.int32),
            0,
            jnp.array([h - rh, w - rw], jnp.int32),
        )
        u = p / dx + w // 2 - start[:, 1, None, None]
        v = q / dy + h // 2 - start[:, 0, None, None]
        u = refuse_if(~self.read.holds(u, v), u, "enlarge read.count or grating_shape")

        def patch(args):
            corner, x, y = args
            table = jax.lax.dynamic_slice(wave, tuple(corner), self.read.count)
            return self.read.at(self.read.filtered(table), x, y)

        return jax.lax.map(jax.checkpoint(patch), (start, u, v))

    def disperse(self, field: FocalField, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Sample one wavelength directly on an upright detector grid.

        The density is per square arcsec. Every path can interfere, so a
        marked entrance conservatively marks the union of the patches.
        """
        if not isinstance(field, FocalField):
            raise TypeError("give a FocalField")
        chip = self.geometry.chips[self.chip_index]
        data, nm = self._accept(field, nm, grid, chip.band, 0.2)
        wave, _ = self._waves(eqx.tree_at(lambda f: f.data, field, data), nm)
        scale = chip.pixel_arcsec / grid.step
        x, y = self.geometry._centers(chip, nm)
        shape = tuple(ceil(n * scale) for n in self.box)
        first, window = _windows(
            grid.center_y + y * scale, grid.center_x + x * scale, shape, scale
        )
        i, j = _pixels(first, shape)
        a, b = grid.pixel_to_unit(j[:, None, :], i[:, :, None])
        p, q, area, _ = self.geometry._inverse(
            chip, a / chip.pixel_arcsec, b / chip.pixel_arcsec, nm
        )
        amplitude = jax.lax.map(lambda w: self._read(w, p, q), wave)
        power = jnp.einsum("c,csij->sij", field.weights, abs(amplitude) ** 2)
        density = _scatter(
            jnp.zeros(grid.shape), first, power * window * area / chip.pixel_arcsec**2
        )
        words = field.status | jnp.where(
            jnp.isfinite(field.data).all(0), 0, PIXEL_UNKNOWN
        )
        lit = _scatter(jnp.zeros(grid.shape), first, window) > 0
        marks = jnp.where(lit, jnp.bitwise_or.reduce(words, axis=None), 0)
        return Image(
            density,
            marks | jnp.where(density < 0, PIXEL_UNKNOWN, 0),
            grid,
            (),
            "density",
            self._cutoff,
        )

    def band_image(
        self,
        field_at: Callable,
        rule: BandRule | np.ndarray,
        counts: Array,
        *,
        lines: bool = False,
    ):
        """Integrate independent bin counts, returning frames in chip order and losses.

        A BandRule describes a continuum. Use lines=True and a fixed increasing
        array in nm for discrete lines. The counts already include each bin
        width and have shape (bins, sources). field_at(nm) supplies a FocalField
        with one unmarked unit wave per source. For a finite entrance return
        (field, tail) with the missing power per source. Keep the spectra in
        counts. Use disperse for signed quadrature or marked light.

        The residual includes diffraction beyond the finite grating grid.
        The clip gain enters with a minus sign in a sum of losses.
        midpoint_fraction is the phase model estimate at the first
        half step, dimensionless and separate from the charge balance.
        """
        if not lines:
            if not isinstance(rule, BandRule):
                raise TypeError("use camera.rule for a continuum or lines=True")
            counts = self.check_rule(rule, values=counts)
            rule = rule.nodes_nm
        bins = np.asarray(rule, dtype=np.float64)
        if (
            counts.ndim != 2
            or bins.shape != (len(counts),)
            or not counts.size
            or not np.all(np.diff(bins) > 0)
        ):
            raise ValueError(
                "give increasing wavelengths and one count per bin and source"
            )
        counts = refuse_if(
            ~jnp.isfinite(counts) | (counts < 0), counts, "invalid counts"
        )
        chips = self.geometry.chips
        if not self._intervals:
            raise ValueError("build the camera with from_geometry")
        requirements = []
        for chip in chips:
            _, required = _resolution(self, chip)
            requirements.append(required)
            counts = refuse_if(
                required > self._intervals,
                counts,
                "optical delay changed. Rebuild with from_geometry",
            )
        images = [jnp.zeros(c.shape) for c in chips]
        sums = jnp.zeros(7)
        midpoint = jnp.zeros(())
        for which, ix, plan in _plans(self, bins):
            if plan[0].shape[1] == 6:
                # At the first midpoint the six distances have product
                # 0.5 * 0.5 * 1.5 * 2.5 * 3.5 * 4.5 in interval units.
                for i in which:
                    band = chips[i].band
                    step = abs(np.diff(1 / plan[0][0, :2])[0])
                    relative = (
                        step * requirements[i] / (1 / band.low_nm - 1 / band.high_nm)
                    )
                    midpoint = jnp.maximum(
                        midpoint, self.tolerance * relative**6 * 14.765625 / 17
                    )
            parts, book = _integrate(
                self, tuple(chips[i] for i in which), field_at, counts[ix], *plan
            )
            for i, part in zip(which, parts, strict=True):
                images[i] += part
            sums += book
        through, passed, finite, window, beside, clip, landed = sums
        total = counts.sum()
        recorded = sum(a.sum() for a in images)
        balance = passed - (finite - window) - beside + clip - recorded
        bad = (through > total * (1 + _POWER)) | (
            passed > through + total * self.tolerance
        )
        bad |= (abs(balance) > total * self.tolerance) | (
            abs(recorded - landed) > total * _ROUND
        )
        bad |= abs(window + clip - beside - landed) > total * _ROUND
        images = refuse_if(
            bad | ~jnp.isfinite(balance), tuple(images), "slicer light budget failed"
        )
        return images, dict(
            openings=total - through,
            grating=through - passed,
            outside_window=finite - window,
            beside_chip=beside,
            clipped=clip,
            balance=balance,
            midpoint_fraction=midpoint,
        )


def _design(camera):
    """Estimate the phase range of the moving intensity in reciprocal nm.

    Add pupil motion at the field edge, diffraction at the window corner
    and differential trace speed times wavelength squared. The six-point
    remainder for a sinusoid is bounded by 17*(2*pi*cycles)^6/720,
    including the outermost interval. Round up to groups of 16 intervals
    and use the most demanding chip for a common table shape.
    """
    intervals = cutoff = 0
    rate = (camera.samples + 1) // 2
    for chip in camera.geometry.chips:
        scale, required = _resolution(camera, chip)
        cutoff = max(cutoff, float(scale) / chip.pixel_arcsec)
        if scale > min(0.34 * camera.samples, 0.58 * rate):
            raise ValueError(
                f"detector has {float(scale):.5g} cycles/pixel, "
                f"{float(scale / camera.samples):.5g} cycles/intensity sample and "
                f"{float(scale / (2 * rate)):.5g} cycles/field sample."
                " Increase samples"
            )
        intervals = max(intervals, ceil(float(required)))
    return max(16, 16 * ceil(intervals / 16)), cutoff


def _resolution(camera, chip):
    band = chip.band
    wave = jnp.linspace(band.low_nm, band.high_nm, 9)
    scale, delay = _motion(camera.geometry, chip, camera.box, wave)
    radius = jnp.linalg.norm(
        abs(camera.slices.centers_arcsec) + camera.slices.size_arcsec / 2, axis=1
    ).max()
    pupil = arcsec_to_lambda_d(radius, 1, camera.pupil_m)
    cycles = (720 * camera.tolerance / 17) ** (1 / 6) / (2 * np.pi)
    span = 1 / band.low_nm - 1 / band.high_nm
    return scale, (delay + pupil + camera._delay_nm()) * span / cycles


@eqx.filter_jit
def _motion(g, chip, box, wave):
    def at(nm):
        (x, y), velocity = jax.jvp(
            lambda w: g._centers(chip, w), (nm,), (jnp.ones_like(nm),)
        )
        # A local affine bound on each axis over the patch and its center.
        u, v = np.meshgrid(
            [-box[1] / 2, 0.0, box[1] / 2], [-box[0] / 2, 0.0, box[0] / 2]
        )
        freq = g._inverse(chip, x[:, None] + u.ravel(), y[:, None] + v.ravel(), nm)[
            3
        ].max((1, 2))
        order = jnp.argsort(y)
        near = jnp.diff(y[order]) < box[0]
        speed = jnp.stack(
            [
                jnp.max(jnp.where(near, abs(jnp.diff(a[order])), 0), initial=0)
                for a in velocity
            ]
        )
        delay = freq @ (jnp.array(box[::-1]) / 2 + speed * nm)
        return arcsec_to_lambda_d(freq.max(), nm, 1), arcsec_to_lambda_d(delay, 1, 1)

    return tuple(a.max() for a in jax.vmap(at)(wave))


def _windows(row, col, box, pixel=1.0):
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
        return jnp.sin(jnp.pi / 2 * jnp.clip(distance / pixel, 0, 1)) ** 2

    y = edge(first[:, :1], row, box[0])
    x = edge(first[:, 1:], col, box[1])
    cover = y[:, :, None] * x[:, None]
    cover *= ((near >= 0) & (near < len(row)))[:, None, None]
    before, own, after = jnp.moveaxis(cover, -1, 0)
    other = before + after
    return first, jnp.where((own > before) & (own >= after), own + (1 - own) * other, 0)


def _profiles(camera, chip, wave, nm):
    """Interpolate the inverse map on a Chebyshev mesh, then square the field."""
    box, samples = camera.box, camera.samples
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
    g = camera.geometry
    x, y = g._centers(chip, nm)
    axes = []
    for n in mesh.count:
        d = (np.arange(n) - n // 2) / rate
        knots = np.polynomial.chebyshev.chebpts1(6) * max(abs(d))
        axes.append((knots, lagrange_basis(knots, d)))
    (v, wy), (u, wx) = axes
    p, q, area, freq = g._inverse(
        chip, x[:, None, None] + u, y[:, None, None] + v[:, None], nm
    )
    limit = min(0.34 * samples, 0.58 * rate)
    area = refuse_if(
        arcsec_to_lambda_d(freq, nm, 1) > limit,
        area,
        "increase samples beyond the detector bandwidth",
    )
    p, q, area = (wy.T @ a @ wx for a in (p, q, area))

    def point(w):
        field = camera._read(w, p, q)
        return pixel.filtered(abs(up @ (field * jnp.sqrt(area)) @ across.T) ** 2)

    return jax.lax.map(jax.checkpoint(point), wave).swapaxes(0, 1)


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


def _project(g, chip, profiles, weights, nm, counts, box, samples):
    """Integrate each moving patch before windowing or dropping off-chip light."""
    read = _sampling(box, samples)
    x, y = jax.vmap(lambda w: g._centers(chip, w))(nm)
    first, window = jax.vmap(lambda a, b: _windows(a, b, box))(y, x)
    delta = first - jnp.stack((y, x), -1)

    def patch(args):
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
        signed = jnp.einsum("bs,bshw->bhw", counts, patches)
        gain = jnp.einsum("bs,bshw->bhw", counts, jnp.maximum(0, -patches))
        return signed, gain

    signed, gain = jax.lax.map(jax.checkpoint(patch), (profiles, delta.swapaxes(0, 1)))
    return first, signed.swapaxes(0, 1) * window, gain.swapaxes(0, 1) * window


def _plans(camera, bins):
    """Partition the spectrum where the set of chips changes."""
    bands = [chip.band for chip in camera.geometry.chips]
    edges = sorted({x for b in bands for x in (b.low_nm, b.high_nm)})
    used = np.zeros(len(bins), bool)
    for lo, hi in pairwise(edges):
        which = tuple(
            i for i, b in enumerate(bands) if b.low_nm <= lo and hi <= b.high_nm
        )
        ix = np.flatnonzero((bins >= lo) & (bins <= hi) & ~used)
        if not which or not len(ix):
            continue
        used[ix] = True
        # Inside an overlap anchor the table on actual bins. A common
        # boundary must never call the grating twice at the same wavelength.
        if len(which) > 1:
            lo, hi = bins[ix[0]], bins[ix[-1]]
        elif lo in bins and bins[ix[0]] > lo:
            lo = bins[ix[0]]
        width = min(1 / bands[i].low_nm - 1 / bands[i].high_nm for i in which)
        if len(ix) < 6:
            yield which, ix, _stencils(bins[ix], bins[ix])
            continue
        n = max(5, ceil(camera._intervals * (1 / lo - 1 / hi) / width))
        nodes = 1 / np.linspace(1 / lo, 1 / hi, n + 1)
        nodes[0], nodes[-1] = lo, hi
        yield which, ix, _stencils(nodes, bins[ix])
    if not used.all():
        raise ValueError("wavelength outside the calibrated chip bands")


def _stencils(nodes, bins):
    """Pad groups to a common shape. Only exact lines may use a single sample."""
    if len(nodes) < 6 and not np.isin(bins, nodes).all():
        raise ValueError("interpolating a bin requires six optical samples")
    if len(bins) <= 5 or len(nodes) < 6:
        return (
            bins[:, None],
            bins[:, None],
            np.arange(len(bins))[:, None],
            np.ones((len(bins), 1, 1)),
        )
    left = np.clip(np.searchsorted(nodes, bins) - 3, 0, len(nodes) - 6)
    starts = np.arange(left.min(), left.max() + 1)
    count = np.bincount(left)[starts]
    take = np.arange(count.max())[None, :]
    indices = np.minimum(count.cumsum()[:, None] - count[:, None] + take, len(bins) - 1)
    knots = nodes[starts[:, None] + np.arange(6)]
    weights = np.stack(
        [
            lagrange_basis(1 / k, 1 / bins[i]).T
            for k, i in zip(knots, indices, strict=True)
        ]
    )
    return knots, bins[indices], indices, weights * (take < count[:, None])[..., None]


@eqx.filter_jit
def _integrate(camera, chips, field_at, counts, knots, bins, indices, weights):
    """Stream a rolling stencil. Retain the common five samples on the device."""
    g = camera.geometry
    shape = _sampling(camera.box, camera.samples).count
    points = counts.shape[1]
    table = (len(camera.slices.size_arcsec), points, *shape)
    rows, width = knots.shape
    keep = width - 1
    capacity = camera.table_bytes // (8 * np.prod(table) * len(chips)) - keep
    if capacity < 1:
        raise ValueError("increase table_bytes for one optical stencil")
    # Use the largest complete batch that fits. Repeating the final
    # sample would waste a grating propagation for every padded row.
    batch = next(n for n in range(min(rows, int(capacity)), 0, -1) if rows % n == 0)

    def sample(nm):
        result = field_at(nm)
        field, tail = result if isinstance(result, tuple) else (result, 0.0)
        _, nm = camera._accept(field, nm, camera.grid, g.band, 0.2)
        if len(field.weights) != points:
            raise ValueError("give one entrance wave per source")
        power = (abs(field.data) ** 2).sum((1, 2)) * camera.grid.pixel_area
        bad = jnp.any(field.status != 0) | jnp.any(field.weights != 1)
        bad |= jnp.any((tail < 0) | ~(abs(power + tail - 1) <= _POWER))
        nm = refuse_if(bad, nm, "expected unmarked unit power per source")
        wave, book = camera._waves(field, nm)
        profiles = tuple(_profiles(camera, c, wave, nm) for c in chips)
        return profiles, book

    def integrate(state, row):
        frames, totals = state
        tables, powers, nm, ix, basis = row
        flux = counts[ix]
        energy = jnp.einsum("bn,nsj,bs->j", basis, powers, flux)
        totals = totals.at[:3].add(energy)
        patches = [
            _project(
                g, c, t.swapaxes(0, 1), basis, nm, flux, camera.box, camera.samples
            )
            for c, t in zip(chips, tables, strict=True)
        ]
        hits = jnp.stack(
            [
                (
                    (first + jnp.array(camera.box) > 0) & (first < jnp.array(c.shape))
                ).all(-1)
                for c, (first, _, _) in zip(chips, patches, strict=True)
            ]
        )
        # Each slice illuminates at most one chip. Use the first image for a gap.
        owner = refuse_if(hits.sum(0) > 1, hits.argmax(0), "a window reaches two chips")
        updated = []
        for i, (first, signed, gain) in enumerate(patches):
            h, w = frames[i].shape
            y, x = _pixels(first, camera.box)
            inside = ((y >= 0) & (y < h))[..., None] & ((x >= 0) & (x < w))[
                ..., None, :
            ]
            use = (owner == i)[..., None, None]
            light = (signed + gain) * use
            updated.append(_scatter(frames[i], first, light))
            losses = jnp.stack(
                [
                    (signed * use).sum(),
                    jnp.where(~inside, light, 0).sum(),
                    (gain * use).sum(),
                    jnp.where(inside, light, 0).sum(),
                ]
            )
            totals = totals.at[3:].add(losses)
        return (tuple(updated), totals), None

    def advance(carry, part):
        state, history = carry
        nodes, nm, ix, basis = part
        new = jax.vmap(sample)(nodes) if batch > 1 else jax.lax.map(sample, nodes)
        stack = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), history, new)

        def one(state, row):
            i, *args = row
            current = jax.tree.map(
                lambda a: jax.lax.dynamic_slice_in_dim(a, i, width), stack
            )
            return integrate(state, (*current, *args))

        state, _ = jax.lax.scan(
            jax.checkpoint(one), state, (jnp.arange(batch), nm, ix, basis)
        )
        return (state, jax.tree.map(lambda a: a[batch:], stack)), None

    state = tuple(jnp.zeros(c.shape) for c in chips), jnp.zeros(7)
    history = jax.lax.map(jax.checkpoint(sample), knots[0, :keep])
    parts = tuple(
        a.reshape((-1, batch, *a.shape[1:]))
        for a in (knots[:, -1], bins, indices, weights)
    )
    return jax.lax.scan(jax.checkpoint(advance), (state, history), parts)[0][0]
