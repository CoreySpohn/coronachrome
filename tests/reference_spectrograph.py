"""Reference camera for checking curved and affine slit calculations."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, nm2m
from hwoutils.interpolation import interp_linear
from hwoutils.leaves import as_float64, refuse_if, require_range
from hwoutils.numerics import same
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.status import PIXEL_UNKNOWN
from jaxtyping import Array, ArrayLike
from optixstuff.camera import AbstractCamera
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image
from optixstuff.spectral import Band, _lagrange

from coronachrome.grating import GratingGeometry
from coronachrome.places import rotate
from coronachrome.slicer import SlicerTrain


class LinearGratingGeometry(eqx.Module):
    """An affine wavelength solution shared by the whole object plane.

    At the reference wavelength and zero wheel setting the optical axis
    lands at (0,0). Signed scales give parity. Shear is columns per row.
    Detector arcsec are units of length with one pixel spanning the
    absolute along scale. Only the wheel shift varies in a fit.
    """

    reference_nm: float = eqx.field(static=True, converter=float)
    wavelength_nm_per_px: float = eqx.field(static=True, converter=float)
    across_arcsec_per_px: float = eqx.field(static=True, converter=float)
    along_arcsec_per_px: float = eqx.field(static=True, converter=float)
    shear: float = eqx.field(static=True, default=0.0, converter=float)
    wheel_px: Array = eqx.field(converter=as_float64, default=0.0)

    def __check_init__(self):
        """Require a nonsingular calibration."""
        require_range("reference_nm", self.reference_nm, 0, open_low=True)
        for step in (self.wavelength_nm_per_px, *self.scales):
            require_range("absolute scale", abs(step), 0, open_low=True)
        require_range("shear", self.shear)
        require_range("wheel_px", self.wheel_px)
        if self.wheel_px.shape:
            raise ValueError("give a scalar wheel shift")

    @property
    def scales(self):
        """Signed angular scales in arcsec per pixel."""
        return self.across_arcsec_per_px, self.along_arcsec_per_px

    @property
    def pixel_arcsec(self):
        """Length of a physical pixel on the detector."""
        return abs(self.along_arcsec_per_px)

    def forward(self, u_arcsec, v_arcsec, wavelength_nm):
        """Map object position to column and row from the detector origin."""
        a, b = self.scales
        y = v_arcsec / b
        shift = (wavelength_nm - self.reference_nm) / self.wavelength_nm_per_px
        return u_arcsec / a + self.shear * y + shift + self.wheel_px, y

    def inverse(self, x_px, y_px, wavelength_nm):
        """Return object x,y in arcsec and object area per detector area."""
        a, b = self.scales
        shift = (wavelength_nm - self.reference_nm) / self.wavelength_nm_per_px
        u = a * (x_px - self.shear * y_px - shift - self.wheel_px)
        return u, b * y_px, abs(a / b)

    def drift_per_nm(self, nm):
        """A linear prism moves at a constant angular speed."""
        return abs(self.across_arcsec_per_px / self.wavelength_nm_per_px)

    def bounds(self, centers_arcsec, size_arcsec, frequency):
        """Translation leaves the bandwidth and size unchanged."""
        return frequency, size_arcsec / 2

    def registration(self, nodes, centers_arcsec):
        """The rectangular plane already has the grating coordinates."""
        return None

    def wavelength(self, x_px, y_px, u_arcsec):
        """Resolve wavelength in nm given the otherwise degenerate across angle."""
        origin, _ = self.forward(
            u_arcsec, y_px * self.along_arcsec_per_px, self.reference_nm
        )
        return self.reference_nm + (x_px - origin) * self.wavelength_nm_per_px


class Spectrograph(AbstractCamera):
    """A detector view of the optical train at one or many wavelengths."""

    band: Band = eqx.field(static=True)
    train: eqx.Module

    def cells(self) -> PixelGrid:
        """Return the fixed entrance samples required by the train."""
        return self.train.cells()

    def largest_gap_nm(self, nm: ArrayLike) -> Array:
        """Limit the spectral step for a smooth continuum near the traces."""
        return self.train.largest_gap_nm(nm)

    def check_detector(self, grid: PixelGrid) -> None:
        """Check one physical science array or a full affine mosaic."""
        g = self.train.geometry
        if grid.unit != "arcsec" or not same(grid.step, g.pixel_arcsec):
            raise ValueError("detector pitch must match the calibration")
        if isinstance(g, GratingGeometry):
            if not g.matches(grid):
                raise ValueError("expected a registered full science chip")
            return
        x, y = grid.centered_axes()
        ends = np.asarray(self.train._extent_px(self.band))
        if np.any(ends < [x[0] - 0.5, y[0] - 0.5]) or np.any(
            ends > [x[-1] + 0.5, y[-1] + 0.5]
        ):
            raise ValueError("spectrum ends outside the detector footprint")

    def _prepare(self, field, nm, grid):
        if not isinstance(field, FocalField):
            raise TypeError("expected a FocalField of complex amplitudes")
        require_float64("coherent spectroscopy", self, field)
        data, nm = self._accept(field, nm, grid, self.band, self.train.cycles)
        return self.train.prepare(data, nm), nm

    def disperse(self, field: FocalField, nm: ArrayLike, grid: PixelGrid) -> Image:
        """Return monochromatic density per square detector arcsec."""
        prepared, nm = self._prepare(field, nm, grid)
        return self.train.render(
            prepared, nm, grid, field.weights, field.status, self.band
        )

    def band_image(
        self, field_at, rule: BandRule, flux_per_nm: Array, grid: PixelGrid, panels: int
    ) -> Image:
        """Integrate independent spectra on fine nodes using a coarse field table.

        field_at(nm) returns unit-weight copies in a fixed phase convention.
        Supply the spectrum including throughput per nm (nodes, copies).
        The rule supplies bin widths once. Ten Gauss colors per panel in
        reciprocal wavelength sample the slowly varying complex field.
        Increase panels for rapidly changing optics and verify against
        disperse. Resolve lines with the fine rule independently.

        The incident budget per copy varies linearly between the sampled
        powers, constant out to panel edges. Reject any interpolant that
        overdraws this budget. Only one panel is retained in the forward pass.
        """
        if (
            not 1 <= panels <= len(rule.nodes_nm)
            or rule.band != self.band
            or flux_per_nm.shape[0] != len(rule.nodes_nm)
        ):
            raise ValueError("expected positive panels and one spectrum per band node")
        nodes = rule.nodes_nm
        stops = np.r_[self.band.low_nm, nodes, self.band.high_nm]
        gaps = self.largest_gap_nm((stops[1:] + stops[:-1]) / 2)
        flux = refuse_if(
            jnp.diff(jnp.asarray(stops)) > gaps, flux_per_nm, "refine wavelength rule"
        )
        photons = flux * jnp.asarray(rule.weights_nm[:, None])
        # Balance work by number of evaluations, padding at most one per panel.
        groups = np.array_split(np.arange(len(nodes)), panels)
        cuts = np.array([g[0] for g in groups[1:]], dtype=int)
        joins = (nodes[cuts - 1] + nodes[cuts]) / 2
        edges = 1 / np.r_[self.band.low_nm, joins, self.band.high_nm][::-1]
        t, _ = gauss_legendre_rule(0, 1, 10)
        colors = 1 / (edges[:-1, None] + t * np.diff(edges)[:, None])
        count = max(map(len, groups))
        indices = np.stack([np.resize(g, count) for g in groups[::-1]])
        valid = np.arange(count) < np.array([len(g) for g in groups[::-1]])[:, None]
        points = (1 / nodes[indices] - edges[:-1, None]) / np.diff(edges)[:, None]
        basis = _lagrange(t, points.ravel()).T.reshape(panels, count, len(t))

        def sample(nm):
            field = field_at(nm)
            if field.weights.shape != flux.shape[1:]:
                raise ValueError("one spectrum per independent copy is required")
            values, _ = self._prepare(field, nm, grid)
            values = refuse_if(
                field.weights != 1, values, "put copy weights in flux_per_nm"
            )
            budget = (
                jnp.sum(abs(field.data) ** 2, axis=(-2, -1)) * field.grid.pixel_area
            )
            return values, field.status, budget

        def integrate(total, block):
            colors, indices, valid, basis = block
            table, marks, power = jax.lax.map(sample, colors)
            status = jnp.bitwise_or.reduce(marks, axis=0)

            def add(acc, item):
                index, use, coefficients = item
                nm = jnp.asarray(nodes)[index]
                value = jnp.tensordot(coefficients, table, axes=1)
                budget = interp_linear(
                    nm, colors[::-1], power[::-1], axis=0, tail="clamp"
                )
                value = self.train.check_power(value, budget)
                frame = self.train.render(
                    value, nm, grid, photons[index], status, self.band
                )
                data, bits = acc
                return (
                    data + jnp.where(use, frame.data, 0),
                    bits | jnp.where(use, frame.status, 0),
                ), None

            return jax.lax.scan(add, total, (indices, valid, basis))[0], None

        initial = (
            jnp.zeros(grid.shape, dtype=photons.dtype),
            jnp.zeros(grid.shape, jnp.int32),
        )
        (data, words), _ = jax.lax.scan(
            integrate, initial, (colors, indices, valid, basis)
        )
        return Image(data, words, grid, (), "density", self.train.cutoff(self.band))


class ReferenceTrain(SlicerTrain):
    """Direct pixel densities, input status propagation and affine controls."""

    geometry: GratingGeometry | LinearGratingGeometry

    def _coordinates(self, nm, grid):
        """The affine test camera uses separable diffraction on rectangular grids."""
        x, y, area = super()._coordinates(nm, grid)
        if isinstance(self.geometry, LinearGratingGeometry):
            return x if self.geometry.shear else x[:1], y[:, 0], area
        return x, y, area

    def _extent_px(self, band):
        """Bound the affine image over the band for the detector size check."""
        g = self.geometry
        center = jnp.stack(g.forward(*self.slits.centers_arcsec.T, g.reference_nm), 1)
        dx, dy = self.slits.size_arcsec.T / (2 * abs(jnp.asarray(g.scales))[:, None])
        radius = jnp.stack((dx + abs(g.shear) * dy, dy), 1)
        shift = (
            jnp.asarray([band.low_nm, band.high_nm]) - g.reference_nm
        ) / g.wavelength_nm_per_px
        return jnp.stack((center - radius, center + radius))[:, :, None] + jnp.stack(
            (shift, shift * 0), 1
        )

    def _marks(self, status, nm, grid):
        """Propagate flags within 40 input samples and 40 grating lobes.

        This finite neighborhood only limits flags. All diffraction
        tails still contribute to the complex field.
        """
        f, cells = self.slicer.facets, self.cells()
        a, b = cells.regular_axes()
        x, y, _ = super()._coordinates(nm, grid)
        radius = f.size_arcsec / 2
        if f.angle_rad is not None:
            c, s = rotate(1, 0, f.angle_rad[:, None])
            radius = abs(c) * radius + abs(s) * radius[:, ::-1]
        radius += 40 * cells.step
        frequency = jnp.asarray(self.relay.grating_m) * arcsec2rad / (nm * nm2m)
        _, radius_slit = self.geometry.bounds(
            self.slits.centers_arcsec, self.slits.size_arcsec, frequency
        )
        reach = radius_slit + 40 / frequency

        def mark(i, words):
            cx, cy = f.centers_arcsec[i]
            hit = (abs(a - cx) <= radius[i, 0]) & (abs(b[:, None] - cy) <= radius[i, 1])
            bits = jnp.bitwise_or.reduce(jnp.where(hit, status, 0), axis=None)
            u, v = self.slits.centers_arcsec[i]
            near = (abs(x - u) <= reach[i, 0]) & (abs(y - v) <= reach[i, 1])
            return words | jnp.where(near, bits, 0)

        return jax.lax.fori_loop(
            0, len(radius), mark, jnp.zeros(grid.shape, status.dtype)
        )

    def render(self, prepared, nm, grid, weights, status, band):
        """Combine paths coherently, then weight independent intensities."""
        waves = self.waves(prepared, nm, grid)
        r = self.relay
        total = jnp.einsum("s,scyx->cyx", r.phase(nm), waves)
        density = jnp.einsum("c,cyx->yx", weights, total.real**2 + total.imag**2)
        words = self._marks(status, nm, grid)
        words |= jnp.where(density < 0, PIXEL_UNKNOWN, 0)
        return Image(density, words, grid, (), "density", self.cutoff(band))

    def cutoff(self, band):
        """Enclose the blue grating difference set on both detector axes."""
        g = self.geometry
        fx, fy = self.relay.grating_m
        if isinstance(g, GratingGeometry):
            return 2 * max(fx, fy) * arcsec2rad / (band.low_nm * nm2m)
        fx *= abs(g.across_arcsec_per_px / g.along_arcsec_per_px)
        return max(fx, fy + abs(g.shear) * fx) * arcsec2rad / (band.low_nm * nm2m)

    def check_power(self, images, budget):
        """Reject spectral interpolation outside the passive domain."""
        used = jnp.sum(abs(images) ** 2, axis=(0, 2, 3))
        return refuse_if(
            ~(used <= budget), images, "interpolated power exceeds input, refine table"
        )
