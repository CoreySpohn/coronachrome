"""Coherent slice diffraction and integration along moving spectral traces."""

from collections.abc import Callable
from dataclasses import replace
from math import ceil, prod
from typing import Protocol

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import arcsec_to_lambda_d
from hwoutils.leaves import HostTable, as_bulk_leaf, as_float64, canonical, refuse_if
from hwoutils.memory import DEFAULT_MAX_BYTES, admit
from hwoutils.numerics import eps
from hwoutils.precision import like
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.short_read import ShortRead
from hwoutils.status import PIXEL_UNKNOWN
from jaxtyping import Array, ArrayLike, PyTree
from optixstuff.camera import AbstractCamera
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image
from optixstuff.spectral import lagrange_basis

from coronachrome.cube import _pixels, _scatter
from coronachrome.traces import TraceGeometry, _plane

_POWER = 1e-6  # tol: algorithm, incident pupil power
_ROUND = 1e-10  # tol: algorithm, independent sums relative to incident power
_CLIP = 1e-8  # tol: algorithm, maximum fractional charge added after integration


class Relay(Protocol):
    """A pupil mirror per slice and one coherent grating transform."""

    mirror_width_m: Array
    mirror_center_m: Array
    walk_m: Array
    slice_piston_nm: Array
    slice_ramp_nm: Array

    def reimage(self, incident, entrance_rule, exit_rule, wavelength_nm) -> Array:
        """Propagate weighted entrance amplitudes to the exit quadrature."""

    def grating_field(
        self,
        image,
        exit_rule,
        registration,
        wavelength_nm,
        grating_width_m,
        shape,
        pitch_arcsec,
        stencil,
        *,
        batch_size,
    ) -> tuple[Array, Array, Array]:
        """Return wave, projected power and power on the finite grid."""


class Sampling(eqx.Module):
    """Sampling of the focal, slit and detector planes. Shapes are (y,x).

    The grating pitch is (x,y) in sky-equivalent arcsec of beam direction.
    The work allowance covers rolling tables and simultaneous transforms.
    spectral_tolerance bounds the error of interpolating a unit sinusoid
    between optical colors. power_tolerance is the largest unexplained
    fraction of the incident electrons. The number of colors falls as the
    sixth root of the first, so 64 times the tolerance halves the work.
    """

    grid: PixelGrid = eqx.field(static=True)
    slice_quadrature: tuple[int, int] = eqx.field(static=True)
    slit_quadrature: tuple[int, int] = eqx.field(static=True)
    grating_shape: tuple[int, int] = eqx.field(static=True)
    pitch_arcsec: tuple[float, float] = eqx.field(static=True)
    deposit: ShortRead
    read: ShortRead
    box: tuple[int, int] = eqx.field(static=True)
    samples: int = eqx.field(static=True)
    work_bytes: int = eqx.field(static=True, default=640 << 20)
    spectral_tolerance: float = eqx.field(static=True, default=0.001)
    power_tolerance: float = eqx.field(static=True, default=0.001)
    entrance_cycles: float = eqx.field(static=True, default=0.2)
    field_cycles: float = eqx.field(static=True, default=0.29)
    intensity_cycles: float = eqx.field(static=True, default=0.34)
    field_points: int = eqx.field(static=True, default=12)
    intensity_points: int = eqx.field(static=True, default=14)
    pixel_nodes: int = eqx.field(static=True, default=8)
    map_nodes: int = eqx.field(static=True, default=6)
    all_slits: bool = eqx.field(static=True, default=False)

    @property
    def cycles(self):
        """Six-point Lagrange remainder for a sinusoid, including the ends."""
        return (720 * self.spectral_tolerance / 17) ** (1 / 6) / (2 * np.pi)

    @property
    def workspace(self):
        """Ten complex planes allow two doubled FFTs and their transposes."""
        return 160 * prod(self.grating_shape)

    def __check_init__(self):
        """Require a physical grid and a fractional error target."""
        if self.grid.unit != "arcsec" or self.grid.step <= 0:
            raise ValueError("give upright entrance samples in arcsec")
        sizes = (*self.box, *self.slice_quadrature, *self.slit_quadrature)
        orders = self.samples, self.pixel_nodes, self.map_nodes
        if min(*sizes, *orders, self.work_bytes) <= 0:
            raise ValueError("give positive sampling")
        if not 0 < self.spectral_tolerance < 1 or not 0 < self.power_tolerance < 1:
            raise ValueError("give positive fractional tolerances below one")

    def pixel(self):
        """Leave a pixel of shift and the filter margin on each side."""
        margin = self.intensity_points // 2 + 2
        shape = tuple(
            2 * (((n + 1) * self.samples + 1) // 2 + margin) + 1 for n in self.box
        )
        return ShortRead(
            self.intensity_cycles, shape, points=self.intensity_points, margin=margin
        )

    @property
    def limit(self):
        """Intensity cycles per pixel supported by both camera meshes."""
        return min(
            self.intensity_cycles * self.samples,
            2 * self.field_cycles * ((self.samples + 1) // 2),
        )

    def batch(self, items, bytes_per_item):
        """Independent items that fit in the available workspace."""
        return min(items, max(1, int(self.work_bytes // bytes_per_item)))


def _quadrature(size, center, bandwidth, counts):
    """Local Gauss axes and square roots of area for aligned rectangles.

    Bound the Fourier Gram error on an ellipse and leave two thirds
    of the mantissa for the local coordinates.
    """
    size = refuse_if(
        ~jnp.isfinite(size + center)
        | (size <= 0)
        | (abs(center) * bandwidth > eps(size) ** (-1 / 3)),
        size,
        "invalid or unresolved apertures",
    )
    exponent = np.pi * np.sinh(1.0) * size * bandwidth - 2 * jnp.asarray(counts[::-1])
    bound = 8 * jnp.prod(size * bandwidth, 1).sum() * jnp.exp(exponent).sum(1)
    size = refuse_if(~(bound <= eps(size)), size, "increase aperture quadrature order")
    (v, wy), (u, wx) = (gauss_legendre_rule(-0.5, 0.5, n) for n in counts)
    root = jnp.sqrt(jnp.prod(size, 1)[:, None, None] * np.outer(wy, wx))
    return size[:, :1] * u, size[:, 1:] * v, root


class SlicerSpectrograph(AbstractCamera):
    """Coherent rectangular image slicer. The relay can be physicaloptix.SlicerRelay."""

    geometry: TraceGeometry
    relay: Relay
    sampling: Sampling
    chip_index: int | None = eqx.field(static=True, default=None)

    def __check_init__(self):
        """Check the mirror count and the selected chip."""
        if self.chip_index is not None and not 0 <= self.chip_index < len(
            self.geometry.chips
        ):
            raise ValueError(f"no chip at index {self.chip_index}")
        if len(self.geometry.apertures_m) != len(self.relay.slice_piston_nm):
            raise ValueError("give one mirror per slice")

    def on(self, chip: int) -> "SlicerSpectrograph":
        """Select a zero-based chip for disperse. band_image still uses all chips."""
        return replace(self, chip_index=chip)

    @property
    def _chip(self):
        chips = self.geometry.chips
        if self.chip_index is None:
            if len(chips) != 1:
                raise ValueError("choose a chip with camera.on(index)")
            return chips[0]
        return chips[self.chip_index]

    def cells(self) -> PixelGrid:
        """Upright rectified focal samples in arcsec."""
        return self.sampling.grid

    def check_detector(self, grid: PixelGrid) -> None:
        """Check the calibrated pixel frame. band_image accounts for missing silicon."""
        chip = self._chip
        expected = PixelGrid.regular(
            chip.shape, chip.pixel_arcsec, "arcsec", center=(0.0, 0.0)
        )
        if grid != expected:
            raise ValueError(
                f"expected {chip.shape} at {chip.pixel_arcsec} arcsec/pixel"
            )

    def sky_to_slicer(self, offset_arcsec: ArrayLike, nm: ArrayLike) -> Array:
        """Rectify a V2,V3 offset from the IFU reference at midband, in arcsec.

        Return pre-magnification coordinates for the incident field.
        Positive offsets move the source. Subtract a positive pointing.
        Interpolate the scale at the physical slice centers for continuity.
        """
        g = self.geometry
        delta = g._sky_origin(g.band.center_nm) - g._sky_origin(nm)
        x, y = _plane(g.sky_coefficients[1], *(jnp.asarray(offset_arcsec) + delta))
        cx, _, w, h = g.apertures_m.T
        i = jnp.argsort(cx)
        centers, size, _ = g._layout()
        if len(cx) == 1:
            return jnp.array([(x - cx[0]) * size[0, 0] / w[0], y * size[0, 1] / h[0]])
        frac = jnp.interp(
            x, cx[i], centers[i, 0], left="extrapolate", right="extrapolate"
        )
        return jnp.stack((frac, y * jnp.interp(x, cx[i], (size[:, 1] / h)[i])))

    def pupil_extent_arcsec(self, positions_arcsec: Array) -> Array:
        """Angular spans for the pupil delay, including chromatic source motion."""
        b = self.geometry.band
        centers, size, _ = self.geometry._layout()

        def source(nm):
            return jax.vmap(lambda xy: self.sky_to_slicer(xy, nm))(positions_arcsec)

        def reach(nm):
            at, speed = jax.jvp(source, (nm,), (jnp.ones_like(nm),))
            return abs(at - nm * speed).max(0)

        extent = (abs(centers) + size / 2).max(0) / self.geometry.image_scale.factors
        return extent + jax.vmap(reach)(jnp.linspace(b.low_nm, b.high_nm, 65)).max(0)

    def _delay_nm(self):
        r = self.relay
        size = self.geometry._sizes()
        walk = (arcsec_to_lambda_d(size, 1.0, 1) * abs(r.walk_m)).sum(1) / 2
        change = abs(r.slice_ramp_nm).sum((1, 2)) + walk
        return (r.slice_piston_nm + change).max() - (r.slice_piston_nm - change).min()

    def largest_gap_nm(self, nm: ArrayLike) -> Array:
        """Half a cycle of dispersion and relative path, for continuum counts."""
        g = self.geometry
        _, tangent_per_arcsec = g._frame(g._sizes())
        speed = 2 * abs(
            g.diffraction_order * g.groove_density_per_nm / tangent_per_arcsec[0]
        )
        cycles_per_nm = arcsec_to_lambda_d(speed, jnp.asarray(nm), g.grating_width_m[0])
        return 0.5 / (cycles_per_nm + self._delay_nm() / jnp.asarray(nm) ** 2)

    def _prepare(self, data, nm):
        """Integrate the focal field through the entrance and exit apertures."""
        r, g, s = self.relay, self.geometry, self.sampling
        grid = s.grid
        entrance, size, exit_center = g._layout()
        frequency = arcsec_to_lambda_d(1, nm, 1)
        width = r.mirror_width_m + 2 * abs(r.mirror_center_m)
        needed = jnp.maximum(width * frequency, 1 / (grid.step * g.image_scale.factors))
        u, v, root = _quadrature(size, entrance, needed, s.slice_quadrature)
        a, b, amplitude = g.image_scale.incident(
            u + entrance[:, :1], v + entrance[:, 1:]
        )
        x, _ = grid.unit_to_pixel(a, jnp.zeros_like(u))
        _, y = grid.unit_to_pixel(jnp.zeros_like(v), b)
        margin = s.intensity_points // 2 + 2
        read = ShortRead(
            s.entrance_cycles, grid.shape, points=s.intensity_points, margin=margin
        )
        data = refuse_if(
            ~jnp.all(read.holds(x, margin)) | ~jnp.all(read.holds(margin, y)),
            data,
            "enlarge the entrance grid",
        )

        def cut(pair):
            a, b = pair
            return read.weights(b, 0) @ (data @ read.weights(a, 1).T)

        batch = s.batch(len(x), 16 * read.points * len(y[0]) * grid.shape[0])
        incident = jax.lax.map(cut, (x, y), batch_size=batch)
        bandwidth = g._bounds(exit_center, size, g.grating_width_m * frequency)
        width = r.mirror_width_m + 2 * abs(r.mirror_center_m + r.walk_m)
        needed = jnp.maximum(width * frequency, bandwidth)
        exit_rule = _quadrature(size, exit_center, needed, s.slit_quadrature)
        slit = r.reimage(
            incident * root[:, None] * amplitude, (u, v, root), exit_rule, nm
        )
        return slit, exit_rule, g._registration(exit_rule, exit_center)

    def _waves(self, field, nm):
        s, g = self.sampling, self.geometry
        slit, exit_rule, registration = self._prepare(field.data, nm)
        pitch = jnp.array(s.pitch_arcsec)
        cycles = arcsec_to_lambda_d(pitch, nm, g.grating_width_m) / 2
        coarse = cycles > jnp.array(s.read.cycles[::-1])
        slit = refuse_if(coarse, slit, "refine grating pitch for read cutoff")
        scratch = (
            32 * prod(s.slit_quadrature) * s.deposit.points**2 * len(field.weights)
        )

        grating = g.grating_width_m, s.grating_shape, s.pitch_arcsec, s.deposit
        per_batch = s.batch(len(slit), scratch)

        def point(image):
            return self.relay.grating_field(
                image, exit_rule, registration, nm, *grating, batch_size=per_batch
            )

        batch = s.batch(len(field.weights), s.workspace)
        wave, passed, finite = jax.lax.map(point, slit.swapaxes(0, 1), batch_size=batch)
        return wave, jnp.stack(
            [(abs(slit) ** 2).sum((0, 2, 3)), passed, finite], axis=1
        )

    def _read(self, wave, p, q, copies):
        """Read curved coordinates on overlapping local pieces of the same wave."""
        s = self.sampling
        h, w = s.grating_shape
        dx, dy = s.pitch_arcsec
        rh, rw = s.read.count
        origin = jnp.rint(
            self.geometry._layout()[2][:, ::-1] / jnp.array([dy, dx])
        ).astype(jnp.int32)
        start = jnp.clip(
            origin + jnp.array([(h - rh) // 2, (w - rw) // 2], jnp.int32),
            0,
            jnp.array([h - rh, w - rw], jnp.int32),
        )
        u = p / dx + w // 2 - start[:, 1, None, None]
        v = q / dy + h // 2 - start[:, 0, None, None]
        u = refuse_if(~s.read.holds(u, v), u, "enlarge read.count or grating_shape")

        def patch(args):
            corner, x, y = args
            table = jax.lax.dynamic_slice(wave, tuple(corner), s.read.count)
            return s.read.at(s.read.filtered(table), x, y)

        return jax.lax.map(
            jax.checkpoint(patch, prevent_cse=False),
            (start, u, v),
            batch_size=s.batch(
                len(start), copies * 80 * s.read.points**2 * prod(p.shape[1:])
            ),
        )

    def disperse(
        self,
        field: FocalField,
        nm: ArrayLike,
        grid: PixelGrid,
        *,
        offset_px=(0.0, 0.0),
    ) -> Image:
        """Sample one wavelength directly on an upright detector grid.

        With several chips, select one with ``on`` first.
        The density is per square arcsec. Every path can interfere, so a
        marked entrance conservatively marks the union of the patches.
        For pixel quadrature use (x,y) offset_px in units of grid steps.
        The taper belongs to the pixel center throughout its integration.
        """
        if not isinstance(field, FocalField):
            raise TypeError("give a FocalField")
        s = self.sampling
        chip = self._chip
        data, nm = self.accept(field, nm, grid, self.geometry.band, s.entrance_cycles)
        wave, _ = self._waves(eqx.tree_at(lambda f: f.data, field, data), nm)
        magnification = chip.pixel_arcsec / grid.step
        x, y = self.geometry._centers(chip, nm)
        shape = tuple(ceil(n * magnification) for n in s.box)
        first, window, _ = _windows(
            grid.center_y + y * magnification,
            grid.center_x + x * magnification,
            shape,
            magnification,
        )
        i, j = _pixels(first, shape)
        a, b = grid.pixel_to_unit(
            j[:, None, :] + offset_px[0], i[:, :, None] + offset_px[1]
        )
        p, q, area, freq = self.geometry._inverse(
            chip, a / chip.pixel_arcsec, b / chip.pixel_arcsec, nm
        )
        area = refuse_if(
            arcsec_to_lambda_d(freq, nm, 1) > s.limit, area, "detector cutoff exceeded"
        )
        batch = s.batch(len(wave), s.workspace)
        amplitude = jax.lax.map(
            lambda w: self._read(w, p, q, batch), wave, batch_size=batch
        )
        power = jnp.einsum("c,csij->sij", field.weights, abs(amplitude) ** 2)
        density = _scatter(
            jnp.zeros(grid.shape), first, power * window * area / chip.pixel_arcsec**2
        )
        words = field.status | jnp.where(
            jnp.isfinite(field.data).all(0), 0, PIXEL_UNKNOWN
        )
        lit = _scatter(jnp.zeros(grid.shape), first, window) > 0
        marks = jnp.where(lit, jnp.bitwise_or.reduce(words, axis=None), 0)
        marks |= jnp.where(density < 0, PIXEL_UNKNOWN, 0)
        return Image(density, marks, grid, (), "density", s.limit / chip.pixel_arcsec)

    def design(self, pupil_delay_nm=0.0):
        """Differential paths in nm for a patch following its chief ray.

        Resolve the neighboring slit on either side. More distant sinc
        wings still enter every wave. all_slits=True includes the additional
        reach if even their faintest interference must be resolved.
        """
        r, g = self.relay, self.geometry
        _, size, center = g._layout()
        mirror = (r.mirror_width_m + 2 * abs(r.mirror_center_m)) * size
        offsets, _ = g._offsets()
        radius = abs(offsets[:, 1:]) * jnp.array([0.5, 0.5, 0.25, 0.25])[:, None]
        ends = radius.sum(1)
        sep = abs(center[:, None] - center) + ends[None]
        reach = arcsec_to_lambda_d(sep @ g.grating_width_m, 1.0, 1.0)
        separation = abs(center[:, None, 1] - center[:, 1])
        adjacent = separation <= 2 * jnp.max(size[:, 1])
        near = jnp.where(adjacent, reach, 0.0).max()
        return dict(
            pupil_nm=pupil_delay_nm,
            mirror_nm=arcsec_to_lambda_d(mirror.sum(1).max(), 1.0, 1.0),
            path_nm=self._delay_nm(),
            window_nm=_motion(g, self.sampling),
            slit_nm=near,
            distant_nm=reach.max() - near if self.sampling.all_slits else 0.0,
        )

    def plan(self, bins, pupil_delay_nm=0.0):
        """Static (chip indices, stop, intervals) for each run of illuminated chips."""
        bins = np.asarray(bins)
        hits = np.asarray(_hits(self.geometry, self.sampling.box, bins)).any(-1).T
        hits[~hits.any(1), 0] = True
        stops = np.flatnonzero(np.r_[np.any(hits[1:] != hits[:-1], axis=1), True]) + 1
        density = (
            float(sum(self.design(pupil_delay_nm).values())) / self.sampling.cycles
        )
        return tuple(
            (
                tuple(np.flatnonzero(hits[a]).tolist()),
                int(b),
                max(5, ceil(density * (1 / bins[a] - 1 / bins[b - 1]))),
            )
            for a, b in zip(np.r_[0, stops[:-1]], stops, strict=True)
        )

    def band_image(
        self,
        field_at: Callable,
        rule: BandRule | np.ndarray,
        counts: Array,
        *,
        lines=False,
        pupil_delay_nm=0.0,
        plan=None,
    ):
        """Return integrated chip images in electrons and the common loss budget.

        Give increasing wavelengths in nm with lines=True for discrete lines.
        counts has shape (bins, sources). field_at(nm) gives one unmarked
        unit FocalField per source, optionally paired with the missing power
        measured independently for each finite entrance. Supply the pupil
        delay for wavelength-dependent fields. Keep changing array leaves
        in an eqx.Module or eqx.Partial(function, arrays), with a stable
        function and shapes. A new lambda at each step forces compilation.
        For traced geometry pass a fixed plan from plan() before fitting.
        """
        bins, counts, plan = self._spectrum(rule, counts, lines, pupil_delay_nm, plan)
        plans = _plans(self, bins, plan, pupil_delay_nm)
        frames, sums = self._signed(field_at, counts, plans)
        return _finish(frames, counts.sum(), sums, self.sampling.power_tolerance)

    def _signed(self, field_at, counts, plans):
        """Accumulate all regions before differentiating the final clip."""
        images = [jnp.zeros(c.shape) for c in self.geometry.chips]
        sums = jnp.zeros(7)
        for which, ix, stencil in plans:
            parts, book = _integrate(self, which, field_at, counts[ix], *stencil)
            for i, part in zip(which, parts, strict=True):
                images[i] += part
            sums += book
        return tuple(images), sums

    def _spectrum(self, rule, counts, lines, pupil_delay_nm, plan):
        """Validate spectral support before propagation or reuse."""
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
        return bins, counts, self.plan(bins, pupil_delay_nm) if plan is None else plan


@eqx.filter_jit
def _finish(signed, total, sums, tolerance):
    """Compare finite grating power with the sum of untapered detector patches."""
    entrance, through, passed, finite, patch, window, beside = sums
    images = tuple(jnp.maximum(a, 0) for a in signed)
    gain = sum(jnp.maximum(-a, 0).sum() for a in signed)
    recorded = sum(a.sum() for a in images)
    losses = dict(
        entrance_grid=total - entrance,
        openings=entrance - through,
        grating=through - passed,
        grating_grid=passed - finite,
        window=patch - window,
        beside_chips=beside,
    )
    balance = finite - patch
    bad = jnp.min(jnp.stack(list(losses.values()))) < -_ROUND * total
    bad |= (abs(balance) > tolerance * total) | (gain > _CLIP * total)
    bad |= abs(recorded - gain + beside - window) > _ROUND * total
    bad |= ~jnp.isfinite(sums.sum() + recorded)
    book = dict(**losses, clipped=gain, balance=balance)
    return refuse_if(bad, (images, book), "slicer light budget failed")


@eqx.filter_jit
def _motion(g, s, steps=9, width=3):
    """Projected cutoff and phase slope at fixed offsets from moving traces."""
    # Include half a pixel on each side of the outermost tapered center.
    x, y = np.meshgrid(*(np.linspace(-0.5, 0.5, width) * (k + 1) for k in s.box[::-1]))

    def at(chip, nm):
        def offset(w):
            u, v = g._centers(chip, w)
            p, q, _, freq = g._inverse(
                chip, u[:, None] + x.ravel(), v[:, None] + y.ravel(), w
            )
            return jnp.stack((p, q), -1) - g._layout()[2][:, None], freq

        delta, slope, freq = jax.jvp(offset, (nm,), (jnp.ones_like(nm),), has_aux=True)
        delay = (abs(delta - nm * slope) @ g.grating_width_m).max()
        return arcsec_to_lambda_d(freq.max(), nm, 1), arcsec_to_lambda_d(delay, 1.0, 1)

    waves = jnp.linspace(g.band.low_nm, g.band.high_nm, steps)
    results = [jax.vmap(lambda nm, c=c: at(c, nm))(waves) for c in g.chips]
    cutoff, delay = (jnp.max(jnp.stack(a)) for a in zip(*results, strict=True))
    return refuse_if(
        ~(cutoff <= s.limit),
        1.01 * delay,
        "increase samples for detector cycles per pixel",
    )


@eqx.filter_jit
def _hits(g, box, bins):
    def hits(c, nm):
        xy = jnp.stack(g._centers(c, nm)[::-1], -1)
        start = jnp.ceil(xy - jnp.array(box) / 2)
        return ((start + jnp.array(box) > 0) & (start < jnp.array(c.shape))).all(-1)

    return jnp.stack([jax.vmap(lambda nm, c=c: hits(c, nm))(bins) for c in g.chips])


def _plans(camera, bins, plan, pupil_delay_nm):
    """Recheck the spacing of a static plan after any change of geometry."""
    g = camera.geometry
    if bins[0] < g.band.low_nm or bins[-1] > g.band.high_nm or plan[-1][1] != len(bins):
        raise ValueError("wavelengths outside the band or plan")
    density = sum(camera.design(pupil_delay_nm).values()) / camera.sampling.cycles
    start = 0
    for which, stop, n in plan:
        part = bins[start:stop]
        if len(part) < 6:
            nodes = part
        else:
            nodes = 1 / np.linspace(1 / part[0], 1 / part[-1], n + 1)
            nodes[0], nodes[-1] = part[0], part[-1]
        knots, at, ix, basis = _stencils(nodes, part)
        if knots.shape[1] > 1:
            basis = refuse_if(
                density * (1 / part[0] - 1 / part[-1]) > n,
                jnp.asarray(basis),
                "optical delay exceeds plan",
            )
        yield which, slice(start, stop), (knots, at, ix, basis)
        start = stop


def _windows(row, col, box, pixel=1.0):
    """Each box reads the coherent sum, so give their union one owner per pixel."""
    rays = jnp.stack((row, col), 1)
    rays = refuse_if(~jnp.isfinite(rays), rays, "invalid central ray")
    first = jnp.ceil(rays - jnp.asarray(box) / 2).astype(jnp.int32)

    # With disjoint second neighbors a pixel sees at most two windows.
    # Sort afresh at each color. A single ordering can miss a crossing.
    permutation = jnp.argsort(row)
    rank = jnp.argsort(permutation)
    crowd = row[permutation[2:]] - row[permutation[:-2]] < box[0]
    first = refuse_if(crowd, first, "three trace windows overlap in height")
    near = rank[:, None] + jnp.arange(-1, 2)
    which = permutation[jnp.clip(near, 0, len(row) - 1)]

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
    owner = (own > before) & (own >= after)
    return first, jnp.where(owner, own + (1 - own) * other, 0), owner


def _profiles(camera, chip, wave, nm):
    """Interpolate the inverse map on a Chebyshev mesh, then square the field."""
    s = camera.sampling
    samples, pixel = s.samples, s.pixel()
    # The field has half the bandwidth of its squared modulus. Read
    # the curved camera on the coarser mesh and refine before squaring.
    density = (samples + 1) // 2
    mesh = ShortRead(
        s.field_cycles,
        tuple(
            2 * int(np.ceil(n / 2 * density / samples)) + s.field_points + 5
            for n in pixel.count
        ),
        points=s.field_points,
        margin=s.field_points // 2 + 2,
    )
    up, across = (
        mesh.weights(m // 2 + (np.arange(n) - n // 2) * (density / samples), axis)
        for axis, (m, n) in enumerate(zip(mesh.count, pixel.count, strict=True))
    )
    g = camera.geometry
    x, y = g._centers(chip, nm)
    axes = []
    for n in mesh.count:
        d = (np.arange(n) - n // 2) / density
        knots = np.polynomial.chebyshev.chebpts1(s.map_nodes) * max(abs(d))
        axes.append((knots, lagrange_basis(knots, d)))
    (v, wy), (u, wx) = axes
    p, q, area, freq = g._inverse(
        chip, x[:, None, None] + u, y[:, None, None] + v[:, None], nm
    )
    limit = s.limit
    area = refuse_if(
        arcsec_to_lambda_d(freq, nm, 1) > limit,
        area,
        "increase samples beyond the detector bandwidth",
    )
    p, q, area = (wy.T @ a @ wx for a in (p, q, area))

    batch = s.batch(len(wave), s.workspace)

    def point(w):
        # All three interpolations have real kernels. Apply them once
        # to each quadrature instead of multiplying by complex zeros.
        parts = jnp.stack((w.real, w.imag))
        field = jax.vmap(lambda a: camera._read(a, p, q, batch))(parts)
        refined = up @ (field * jnp.sqrt(area)) @ across.T
        return pixel.filtered(jnp.sum(refined**2, axis=0))

    return jax.lax.map(point, wave, batch_size=batch).swapaxes(0, 1)


def _integral(read, axis, offset, length, s):
    """Integrate a translated profile at a common phase on a row of pixels."""
    q, w = gauss_legendre_rule(-0.5, 0.5, s.pixel_nodes)
    n = read.count[axis]
    first, weight = read.near(n // 2 + s.samples * (offset + q), axis)
    index = first[:, None] + jnp.arange(read.points, dtype=jnp.int32)
    one = jnp.zeros(n).at[index].add(w[:, None] * weight)
    # Only zeros wrap. Every read is inside the filter margin.
    return one[(jnp.arange(n) - s.samples * jnp.arange(length)[:, None]) % n]


def _project(g, chip, profiles, weights, nm, counts, s):
    """Integrate each moving patch before windowing or dropping off-chip light."""
    read = s.pixel()
    box = s.box
    x, y = jax.vmap(lambda w: g._centers(chip, w))(nm)
    first, window, owner = jax.vmap(lambda a, b: _windows(a, b, box))(y, x)
    delta = first - jnp.stack((y, x), -1)

    size = len(nm) if len(nm) <= 10 else 8

    def group(index):
        def patch(args):
            stack, shift = args
            # All sources share the same pixel integrals. Only a reusable
            # response needs a separate projection per source.
            if counts is None:
                fine = jnp.einsum("bn,nshw->bshw", weights[index], stack)
            else:
                factors = weights[index, :, None] * counts[index, None, :]
                fine = jnp.einsum("bns,nshw->bhw", factors, stack)[:, None]
            up, across = (
                jax.vmap(
                    lambda d, axis=axis, length=length: _integral(
                        read, axis, d, length, s
                    )
                )(shift[:, axis])
                for axis, length in enumerate(box)
            )
            return up[:, None] @ (fine @ across[:, None].swapaxes(-1, -2))

        memory = 24 * prod(read.count) * size * profiles.shape[2]
        return jax.lax.map(
            patch,
            (profiles, delta[index].swapaxes(0, 1)),
            batch_size=s.batch(len(profiles), memory),
        ).swapaxes(0, 1)

    # End stencils can contain several times the usual number of bins.
    # Skip full groups of padding, never a bin with a free zero count.
    if size == len(nm):
        signed = group(slice(None))
    else:
        groups = jnp.arange(ceil(len(nm) / size) * size).reshape(-1, size)
        sources = profiles.shape[2] if counts is None else 1
        empty = jnp.zeros((size, len(profiles), sources, *box))

        def active(ix):
            return jax.lax.cond(jnp.any(weights[ix]), group, lambda _: empty, ix)

        signed = jax.lax.map(active, groups).reshape(-1, *empty.shape[1:])[: len(nm)]
    return first, signed * owner[:, :, None], window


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


def _sample(camera, which, field_at, sources, nm):
    s = camera.sampling
    result = field_at(nm)
    field, tail = result if isinstance(result, tuple) else (result, 0.0)
    _, nm = camera.accept(field, nm, s.grid, camera.geometry.band, s.entrance_cycles)
    if len(field.weights) != sources:
        raise ValueError("give one entrance wave per source")
    power = (abs(field.data) ** 2).sum((1, 2)) * s.grid.pixel_area
    bad = jnp.any(field.status != 0) | jnp.any(field.weights != 1)
    bad |= jnp.any((tail < 0) | (tail > 0.05) | ~(abs(power + tail - 1) <= _POWER))
    nm = refuse_if(bad, nm, "expected unmarked unit power per source")
    wave, book = camera._waves(field, nm)
    tables = tuple(_profiles(camera, camera.geometry.chips[i], wave, nm) for i in which)
    return tables, jnp.column_stack((power, book))


def _deposit(frame, first, light):
    """Add tapered patches and count their light on both sides of the chip edge."""
    h, w = frame.shape
    y, x = _pixels(first, light.shape[-2:])
    inside = ((y >= 0) & (y < h))[..., None] & ((x >= 0) & (x < w))[..., None, :]
    return _scatter(frame, first, light), light.sum(), jnp.where(inside, 0, light).sum()


def _row(camera, which, state, stack, nm, flux, basis, save=None):
    """Assign a slice once, including a slice that falls into the gap."""
    g, s = camera.geometry, camera.sampling
    frames, totals = state
    tables, powers = stack
    book = jnp.einsum("bn,nsj->bsj", basis, powers)
    if save is None:
        totals = totals.at[:4].add(jnp.einsum("bsj,bs->j", book, flux))
    else:
        # Skip padded entries even if they repeat a valid bin.
        at = jnp.where(jnp.any(basis != 0, axis=1), save, len(totals))
        totals = totals.at[at, :, :4].set(book, mode="drop")

        def store(table, samples):
            return table.at[at].set(samples, mode="drop")

    hits = _hits(g, s.box, nm)
    active = hits[jnp.array(which)]
    bad = (hits.sum(0) > 1) | (hits.sum(0) != active.sum(0))
    owner = refuse_if(bad, active.argmax(0), "window on two chips or outside chip plan")
    updated = []
    for i, (index, table, frame) in enumerate(zip(which, tables, frames, strict=True)):
        first, raw, window = _project(
            g, g.chips[index], table.swapaxes(0, 1), basis, nm, flux, s
        )
        patch = raw * (owner == i)[..., None, None, None]
        light = patch * window[:, :, None]
        if save is None:
            frame, windowed, beside = _deposit(frame, first, light[:, :, 0])
            updated.append(frame)
            totals = totals.at[4:].add(jnp.stack([patch.sum(), windowed, beside]))
        else:
            updated.append(jax.tree.map(store, frame, (first, light)))
            area = patch.sum((1, 3, 4))
            totals = totals.at[at, :, 4].add(area, mode="drop")
    return tuple(updated), totals


@eqx.filter_jit
def _integrate(
    camera, which, field_at, counts, knots, bins, indices, weights, *, store=False
):
    """Each row adds one new sample to the five retained from the last row."""
    s = camera.sampling
    sources = counts.shape[1]
    rows, width = knots.shape
    keep = width - 1
    shape = (len(camera.geometry.apertures_m), sources, *s.pixel().count)
    table = 8 * prod(shape) * len(which)
    capacity = s.work_bytes - 2 * keep * table
    if capacity < s.workspace + table:
        raise ValueError("increase work_bytes to hold a stencil and grating transform")
    # A single scan produces the initial colors and every subsequent batch.
    # A row is ready when the last of its six wavelengths arrives.
    colors = jnp.concatenate((knots[0, :keep], knots[:, -1]))
    batch = min(len(colors), int(capacity // (s.workspace * sources + table)) or 1)
    padded = jnp.pad(colors, (0, (-len(colors)) % batch), mode="edge").reshape(
        -1, batch
    )
    local = replace(camera, sampling=replace(s, work_bytes=capacity // batch))
    history = (
        tuple(jnp.zeros((keep, *shape)) for _ in which),
        jnp.zeros((keep, sources, 4)),
    )
    if store:
        rows_shape = len(counts), shape[0]
        first = jnp.zeros((*rows_shape, 2), jnp.int32)
        patch = first, jnp.zeros((*rows_shape, sources, *s.box))
        state = (patch,) * len(which), jnp.zeros((len(counts), sources, 5))
    else:
        frames = tuple(jnp.zeros(camera.geometry.chips[i].shape) for i in which)
        state = frames, jnp.zeros(7)

    def sample(nm):
        return _sample(local, which, field_at, sources, nm)

    def project(state, stack, row):
        ix = indices[row]
        flux, save = (None, ix) if store else (counts[ix], None)
        return _row(camera, which, state, stack, bins[row], flux, weights[row], save)

    if rows == 1:
        stack = jax.lax.map(jax.checkpoint(sample), colors, batch_size=batch)
        return project(state, stack, 0)

    def advance(carry, part):
        state, history = carry
        start, wavelengths = part
        new = jax.vmap(sample)(wavelengths)
        stack = jax.tree.map(lambda a, b: jnp.concatenate((a, b)), history, new)

        def one(state, i):
            row = start + i - keep

            def integrate(state):
                current = jax.tree.map(
                    lambda a: jax.lax.dynamic_slice_in_dim(a, i, width), stack
                )
                return project(state, current, row)

            return jax.lax.cond(
                (row >= 0) & (row < rows), integrate, lambda x: x, state
            ), None

        state, _ = jax.lax.scan(one, state, jnp.arange(batch))
        return (state, jax.tree.map(lambda a: a[batch:], stack)), None

    parts = (jnp.arange(len(padded)) * batch, padded)
    step = jax.checkpoint(advance, prevent_cse=False)
    (result, _), _ = jax.lax.scan(step, (state, history), parts)
    return result


@eqx.filter_jit
def _pullback(build, parameters, which, counts, stencil, adjoint):
    """Transpose a signed region one optical color at a time.

    At color k the row starting at k is the last to contribute to its
    adjoint. The transpose of that row needs no optical values. The row
    ending at k now has all its values for the count and trace derivatives.
    Neither window carries a differentiation tape.
    """
    camera, _ = build(parameters)
    g, s = camera.geometry, camera.sampling
    knots, bins, indices, weights = stencil
    rows, width = knots.shape
    keep = width - 1
    colors = jnp.concatenate((knots[0, :keep], knots[:, -1]))
    shape = (width, len(g.apertures_m), 1, *s.pixel().count)
    zeros = tuple(jnp.zeros(shape) for _ in which)
    blank = (jax.tree.map(jnp.zeros_like, adjoint), jnp.zeros(7))

    def project(tables, model, flux, i):
        stack = (tables, jnp.zeros((width, 1, 4)))
        return _row(model, which, blank, stack, bins[i], flux, weights[i])[0]

    def one(carry, k):
        past, pending, gradients, motion, spectrum = carry

        def start():
            # At fixed geometry the image is linear in the optical tables.
            _, back = jax.vjp(
                lambda t: project(t, camera, counts[indices[k]], k), zeros
            )
            return back(adjoint)[0]

        new = jax.lax.cond(k < rows, start, lambda: zeros)
        pending = jax.tree.map(lambda a, b: b.at[:keep].add(a), pending, new)

        def sample(p):
            model, field = build(p)
            return _sample(model, which, field, 1, colors[k])[0]

        value, back = jax.vjp(sample, parameters)
        update = back(jax.tree.map(lambda a: a[0], pending))[0]
        gradients = jax.tree.map(jnp.add, gradients, update)
        stack = jax.tree.map(lambda a, b: jnp.concatenate((a, b[None])), past, value)

        def end():
            i = k - keep
            ix = indices[i]
            _, back = jax.vjp(
                lambda p, f: project(stack, build(p)[0], f, i), parameters, counts[ix]
            )
            dp, df = back(adjoint)
            return jax.tree.map(jnp.add, motion, dp), spectrum.at[ix].add(df)

        motion, spectrum = jax.lax.cond(k >= keep, end, lambda: (motion, spectrum))
        past, pending = jax.tree.map(lambda a: a[1:], (stack, pending))
        return (past, pending, gradients, motion, spectrum), None

    history = jax.tree.map(lambda a: a[1:], zeros)
    zero = jax.tree.map(jnp.zeros_like, parameters)
    init = history, history, zero, zero, jnp.zeros_like(counts)
    (_, _, gradients, motion, spectrum), _ = jax.lax.scan(
        one, init, jnp.arange(len(colors))
    )
    return jax.tree.map(jnp.add, gradients, motion), spectrum


class _Patches(eqx.Module):
    """Detector samples per incident electron on one chip, before clipping."""

    first: Array
    values: Array = eqx.field(converter=as_bulk_leaf)


@eqx.filter_jit
def _apply(patches, counts, shape):
    """Weight and scatter in small groups, including the off-chip accounting."""
    first, values = patches.first, patches.values
    n = len(counts)
    batch = min(n, 32)

    def add(state, i):
        frame, total, beside = state
        ix = i * batch + jnp.arange(batch)
        flux = jnp.where((ix < n)[:, None], counts[ix], 0)
        light = jnp.einsum("bs,bkshw->bkhw", flux, like(values[ix], counts))
        frame, window, outside = _deposit(frame, first[ix], light)
        return (frame, total + window, beside + outside), None

    init = jnp.zeros(shape), jnp.zeros(()), jnp.zeros(())
    return jax.lax.scan(
        jax.checkpoint(add, prevent_cse=False), init, jnp.arange(ceil(n / batch))
    )[0]


def _fields(field_at, positions, nm):
    """One coherent wave per source, sharing a single status plane."""
    result = eqx.filter_vmap(lambda xy: field_at(xy, nm))(positions)
    fields, tail = result if isinstance(result, tuple) else (result, 0.0)
    if fields.data.shape[1] != 1:
        raise ValueError("supply a scalar telescope path per point")
    return FocalField(
        fields.data[:, 0],
        fields.weights[:, 0],
        jnp.bitwise_or.reduce(fields.status, 0),
        fields.grid,
        fields.cutoff,
    ), tail


def _build(build, positions, parameters):
    camera, field_at = build(parameters)
    return camera, eqx.Partial(_fields, field_at, positions)


class SlicerResponse(eqx.Module):
    """Signed unit patches and their directional derivatives at one optical state."""

    reference: "SlicerFit"
    bins_nm: HostTable = eqx.field(static=True)
    continuum: BandRule | None
    plan: tuple = eqx.field(static=True)
    directions: tuple
    sections: tuple


class SlicerFit(eqx.Module):
    """A camera and its point fields as functions of the same real parameters.

    build(parameters) returns a camera and field_at(position_arcsec, nm).
    Each field is one unit FocalField, optionally paired with off-grid power.
    Pass fixed arrays as leaves of an eqx.Partial or module. Positions have
    shape (sources, 2). Counts are incident electrons of shape (bins, sources).
    """

    build: Callable
    parameters: PyTree = eqx.field(converter=lambda p: jax.tree.map(as_float64, p))
    positions_arcsec: Array = eqx.field(converter=as_float64)
    pupil_delay_nm: Array = eqx.field(default=0.0, converter=as_float64)

    def _prepare(self, rule, counts, lines, plan):
        camera, fields = _build(self.build, self.positions_arcsec, self.parameters)
        bins, counts, plan = camera._spectrum(
            rule, as_float64(counts), lines, self.pupil_delay_nm, plan
        )
        if self.positions_arcsec.shape != (counts.shape[1], 2):
            raise ValueError("give one position per count column")
        return camera, fields, counts, bins, plan

    def image(self, rule, counts, *, lines=False, plan=None, response=None, steps=None):
        """Return finished frames in chip order and their shared loss budget.

        With a response only counts may change. Each step coefficient
        multiplies one stored direction. trial_sigma estimates the largest
        quadratic correction in photon noise units without mixed terms.
        """
        if response is not None and plan is None:
            plan = response.plan
        camera, fields, counts, bins, plan = self._prepare(rule, counts, lines, plan)
        if response is not None:
            if plan != response.plan or HostTable(bins) != response.bins_nm:
                raise ValueError("stale spectral grid or plan")
            same = eqx.tree_equal(response.reference, self)
            same &= eqx.tree_equal(response.continuum, None if lines else rule)
            counts = refuse_if(jnp.logical_not(same), counts, "stale optical response")
            return _reuse(camera, response, counts, steps)
        if steps is not None:
            raise ValueError("trial steps require a response")
        plans = _plans(camera, bins, plan, self.pupil_delay_nm)
        frames, sums = camera._signed(fields, counts, plans)
        return _finish(frames, counts.sum(), sums, camera.sampling.power_tolerance)

    def _sources(self, plans, counts):
        for which, ix, stencil in plans:
            for j in range(counts.shape[1]):
                col = slice(j, j + 1)
                build = eqx.Partial(_build, self.build, self.positions_arcsec[col])
                args = build, self.parameters, which, counts[ix, col], stencil
                yield (ix, col), which, args

    def value_and_grad(self, loss: Callable, rule, counts, *, lines=False, plan=None):
        """Return (loss, frames, budget) and (parameter slopes, count slopes).

        The scalar loss sees the tuple of finished frames. Both the field
        and the moving projection contribute at fixed wavelengths and plan.
        """
        camera, fields, counts, bins, plan = self._prepare(rule, counts, lines, plan)
        plans = tuple(_plans(camera, bins, plan, self.pupil_delay_nm))
        signed, sums = camera._signed(fields, counts, plans)

        def objective(frames):
            result = _finish(
                frames, counts.sum(), sums, camera.sampling.power_tolerance
            )
            return loss(result[0]), result

        (value, result), adj = jax.value_and_grad(objective, has_aux=True)(signed)
        total = jax.tree.map(jnp.zeros_like, self.parameters)
        spectrum = jnp.zeros_like(counts)
        for index, which, region in self._sources(plans, counts):
            cotangent = tuple(adj[i] for i in which)
            update, flux = _pullback(*region, cotangent)
            total = jax.tree.map(jnp.add, total, update)
            spectrum = spectrum.at[index].set(flux)
        return (value, *result), (total, spectrum)

    def response(
        self,
        rule,
        counts,
        *,
        lines=False,
        plan=None,
        directions=(),
        storage="float64",
        max_bytes=DEFAULT_MAX_BYTES,
    ) -> SlicerResponse:
        """Store unit responses. Each parameter direction adds a slope and curvature.

        max_bytes bounds stored patches and power sums, excluding work space.
        Only the projected samples may be rounded to float32.
        """
        camera, _, counts, bins, plan = self._prepare(rule, counts, lines, plan)
        if storage not in ("float32", "float64"):
            raise ValueError("store patches in float32 or float64")
        patch = len(camera.geometry.apertures_m) * (
            8 + prod(camera.sampling.box) * np.dtype(storage).itemsize
        )
        start = size = 0
        for which, stop, _ in plan:
            size += (stop - start) * (40 + len(which) * patch)
            start = stop
        copies = counts.shape[1] * (1 + 2 * len(directions))
        admit(size * copies, max_bytes, "spectral response")
        directions = jax.tree.map(as_float64, tuple(directions))
        plans = _plans(camera, bins, plan, self.pupil_delay_nm)
        sections = tuple(
            _section(*region, directions, storage)
            for _, _, region in self._sources(plans, counts)
        )
        # Copy the parameter containers, sharing immutable array leaves.
        reference = jax.tree.map(lambda x: x, self)
        continuum = None if lines else rule
        return SlicerResponse(
            reference, HostTable(bins), continuum, plan, directions, sections
        )


def _section(build, parameters, which, counts, stencil, directions, storage):
    def tables(p):
        model, field = build(p)
        return _integrate(model, which, field, counts, *stencil, store=True)

    derivatives = []
    for d in directions:

        def first(p, d=d):
            return jax.jvp(tables, (p,), (d,))

        (base, slope), (_, curvature) = jax.jvp(first, (parameters,), (d,))
        derivatives.extend((slope, curvature))
    if not directions:
        base = tables(parameters)
    parts = []
    for frames, book in (base, *derivatives):
        patches = tuple(
            _Patches(start, canonical(value, precision=storage))
            for (start, _), (_, value) in zip(base[0], frames, strict=True)
        )
        parts.append((patches, book))
    return tuple(parts)


def _reuse(camera, response, counts, steps):
    """Accumulate signed patches before applying the single exposure clip."""
    chips = camera.geometry.chips
    frames = [jnp.zeros(c.shape) for c in chips]
    totals = jnp.zeros(7)
    terms = len(response.directions)
    if steps is not None:
        steps = as_float64(steps)
        if steps.shape != (terms,) or not terms:
            raise ValueError("give a coefficient per response direction")
        errors = [jnp.zeros_like(a) for a in frames]
    sections = iter(response.sections)
    start = 0
    for which, stop, _ in response.plan:
        for j in range(counts.shape[1]):
            flux = counts[start:stop, j : j + 1]
            for k, (patches, book) in enumerate(next(sections)):
                if k and steps is None:
                    break
                scale = 1 if not k else steps[(k - 1) // 2]
                curvature = k > 0 and k % 2 == 0
                if not curvature:
                    totals = totals.at[:5].add(
                        scale * jnp.einsum("bs,bsj->j", flux, book)
                    )
                for i, patch in zip(which, patches, strict=True):
                    image, window, beside = _apply(patch, flux, chips[i].shape)
                    if curvature:
                        errors[i] += 0.5 * scale**2 * abs(image)
                    else:
                        frames[i] += scale * image
                        totals = totals.at[5:].add(scale * jnp.stack([window, beside]))
        start = stop
    frames, budget = _finish(
        tuple(frames), counts.sum(), totals, camera.sampling.power_tolerance
    )
    if steps is not None:
        ratios = jax.tree.map(
            lambda e, a: (e / jnp.sqrt(jnp.maximum(a, 1))).max(), tuple(errors), frames
        )
        budget["trial_sigma"] = jnp.max(jnp.stack(ratios))
    return frames, budget
