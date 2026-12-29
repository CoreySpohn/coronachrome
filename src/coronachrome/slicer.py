"""Moving rectangular facets and the disjoint openings of a virtual slit."""

from typing import TYPE_CHECKING, ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, nm2m
from hwoutils.leaves import as_float64, optional, refuse_if
from hwoutils.numerics import eps
from hwoutils.precision import require_float64
from hwoutils.quadrature import gauss_legendre_rule
from hwoutils.status import PIXEL_UNKNOWN
from jaxtyping import Array
from optixstuff.grids import PixelGrid
from optixstuff.light import Image

from coronachrome.grating import GratingGeometry
from coronachrome.places import rotate
from coronachrome.spectrograph import LinearGratingGeometry

if TYPE_CHECKING:
    from physicaloptix import SlicerRelay


class Openings(eqx.Module):
    """Disjoint rectangles with centers and full sizes (N,2) in arcsec.

    Give Gauss orders (along, across). Set angle_rad to one rotation
    per entrance facet or omit for parallel facets. Exit rectangles
    are aligned with the coordinates of the virtual slit.
    """

    centers_arcsec: Array = eqx.field(converter=as_float64)
    size_arcsec: Array = eqx.field(converter=as_float64)
    order: tuple[int, int] = eqx.field(static=True, converter=tuple)
    angle_rad: Array | None = eqx.field(converter=optional(as_float64), default=None)

    def __check_init__(self):
        """Reject an invalid layout before fitting."""
        n = len(self.centers_arcsec)
        if (
            not n
            or self.centers_arcsec.shape != (n, 2)
            or self.size_arcsec.shape != (n, 2)
        ):
            raise ValueError("give a center and two dimensions per aperture")
        if self.angle_rad is not None and self.angle_rad.shape != (n,):
            raise ValueError("give one angle per aperture")
        if len(self.order) != 2 or any(type(k) is not int or k < 1 for k in self.order):
            raise ValueError("give two positive integer orders")
        self._sizes()

    def _sizes(self):
        """Check both pairs of separating axes again after any fit update."""
        size, center = self.size_arcsec, self.centers_arcsec
        delta = center[:, None] - center
        reach = (size[:, None] + size) / 2
        if self.angle_rad is not None:
            angle = self.angle_rad[:, None]
            delta = jnp.stack(rotate(*jnp.moveaxis(delta, 2, 0), -angle), -1)
            ca, sa = rotate(1, 0, angle)
            c, s = ca * ca.T + sa * sa.T, sa * ca.T - ca * sa.T
            reach = (
                size[:, None]
                + abs(c)[..., None] * size
                + abs(s)[..., None] * size[:, ::-1]
            ) / 2
        slack = 32 * eps(size) * reach
        apart = (abs(delta) + slack >= reach).any(-1)
        valid = jnp.all(apart | apart.T | jnp.eye(len(size), dtype=bool))
        return refuse_if(
            ~valid | ~jnp.isfinite(size + center) | (size <= 0),
            size,
            "overlap or invalid aperture dimensions",
        )

    def nodes(self, bandwidth: Array) -> tuple[Array, Array, Array]:
        """Return local x, y and square roots of area on the clear rectangles.

        Bound the quadrature error of the Fourier sampling Gram matrix
        by one double precision spacing. Bandwidth gives full widths in
        cycles per arcsec, projected onto the two local axes.
        """
        require_float64("aperture quadrature", self)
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
            self.order[::-1]
        )
        bound = 8 * volume * jnp.exp(exponent).sum(axis=1)
        size = refuse_if(
            ~(bound <= eps(size)), size, "increase aperture quadrature order"
        )
        (v, wy), (u, wx) = (gauss_legendre_rule(-0.5, 0.5, n) for n in self.order)
        root = jnp.sqrt(jnp.prod(size, 1)[:, None, None] * np.outer(wy, wx))
        return size[:, :1] * u, size[:, 1:] * v, root * (1 - eps(size))


class ImageSlicer(eqx.Module):
    """Rectangular entrance facets and fixed samples of the incident field."""

    facets: Openings
    grid: PixelGrid = eqx.field(static=True)

    def __check_init__(self):
        """Require an upright square sampling grid in arcsec."""
        if self.grid.unit != "arcsec" or self.grid.step <= 0:
            raise ValueError("the entrance needs upright square samples in arcsec")

    def cut(self, data: Array, bandwidth: Array):
        """Return weighted facet waves and the nodes used to integrate them.

        The sinc product has a flat passband to 0.2 cycles per sample.
        Keep the grid at least 40 samples beyond important light for
        accuracy. Outside the grid samples are zero.
        """
        f, grid = self.facets, self.grid
        projection = 1
        if f.angle_rad is not None:
            projection = abs(jnp.cos(f.angle_rad)) + abs(jnp.sin(f.angle_rad))
            projection = projection[:, None]
        nodes = f.nodes(jnp.maximum(bandwidth, projection / grid.step))
        u, v, root = nodes
        x, y = grid.regular_axes()

        if max(abs(grid.center_x), abs(grid.center_y)) > eps(u) ** (-1 / 3):
            raise ValueError("recenter unresolved entrance samples")

        def kernel(t):
            return 0.7 * jnp.sinc(0.7 * t) * jnp.sinc(t / 40) ** 12

        def read(i):
            cx, cy = f.centers_arcsec[i]
            if f.angle_rad is None:
                a, b = u[i], v[i]
            else:
                a, b = rotate(u[i], v[i, :, None], f.angle_rad[i])
            kx = kernel((a[..., None] + cx - x) / grid.step)
            ky = kernel((b[..., None] + cy - y) / grid.step)
            if f.angle_rad is None:
                return ky @ data @ kx.T
            return jnp.einsum("vuh,chw,vuw->cvu", ky, data, kx)

        wave = jax.lax.map(read, jnp.arange(len(u)))
        return wave * root[:, None], nodes


class SlicerTrain(eqx.Module):
    """An image slicer, pupil mirrors, exit openings and a common camera.

    The same strip ordering applies throughout. Set opening centers in
    slit coordinates, independent of the order of traces on the detector.
    Use a physicaloptix version providing SlicerRelay.reimage.
    """

    slicer: ImageSlicer
    relay: "SlicerRelay"
    slits: Openings
    geometry: LinearGratingGeometry | GratingGeometry
    cycles: ClassVar[float] = 0.2

    def __check_init__(self):
        """Require a registered opening for each beam."""
        n = len(self.slits.size_arcsec)
        if (
            self.slits.angle_rad is not None
            or len(self.slicer.facets.size_arcsec) != n
            or self.relay.path_nm.shape != (n,)
            or (
                isinstance(self.geometry, GratingGeometry)
                and len(self.geometry.incident) != n
            )
        ):
            raise ValueError("give one aligned opening per pupil mirror and facet")

    @classmethod
    def from_calibration(
        cls,
        geometry: GratingGeometry,
        relay: "SlicerRelay",
        grid: PixelGrid,
        facet_order: tuple[int, int],
        slit_order: tuple[int, int],
    ):
        """Build one chip view. Share the relay and entrance grid between chips.

        Use a rectified field in the local strip axes. In the absence of a
        clear-aperture measurement the slit passes one geometric strip.
        Both orders are (along, across).
        """
        center, size, exit_center = geometry.layout()
        facets = Openings(center, size, facet_order)
        slits = Openings(exit_center, size, slit_order)
        return cls(ImageSlicer(facets, grid), relay, slits, geometry)

    def cells(self):
        """Fixed entrance grid shared by all wavelengths."""
        return self.slicer.grid

    def largest_gap_nm(self, nm):
        """Half a cycle of combined dispersion and differential optical path."""
        g, r = self.geometry, self.relay
        cycles = r.grating_m[0] * arcsec2rad / (jnp.asarray(nm) * nm2m)
        if isinstance(g, GratingGeometry):
            rate = cycles * g.drift_per_nm(nm)
        else:
            rate = cycles * abs(g.across_arcsec_per_px / g.wavelength_nm_per_px)
        return 0.5 / (
            rate + r.delay_span_nm(self.slits.size_arcsec) / jnp.asarray(nm) ** 2
        )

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

    def _bounds(self, frequency):
        if isinstance(self.geometry, GratingGeometry):
            return self.geometry.bounds(
                self.slits.centers_arcsec, self.slits.size_arcsec, frequency
            )
        return frequency, self.slits.size_arcsec / 2

    def _nodes(self, nm):
        r = self.relay
        width = r.stop_m + 2 * abs(r.stop_center_m + r.walk_m)
        scale = arcsec2rad / (nm * nm2m)
        band, _ = self._bounds(jnp.asarray(r.grating_m) * scale)
        return self.slits.nodes(jnp.maximum(width * scale, band))

    def prepare(self, data, nm):
        """Tabulate complex images at the openings before adding piston."""
        r = self.relay
        bandwidth = (r.stop_m + 2 * abs(r.stop_center_m)) * arcsec2rad / (nm * nm2m)
        cut, facets = self.slicer.cut(data, bandwidth)
        return r.reimage(cut, facets, self._nodes(nm), nm)

    def _coordinates(self, nm, grid):
        g = self.geometry
        if max(abs(grid.center_x), abs(grid.center_y)) > eps(float) ** (-1 / 2):
            raise ValueError("recenter unresolved detector samples")
        a, b = (jnp.asarray(t / g.pixel_arcsec) for t in grid.regular_axes())
        return g.inverse(a[None], b[:, None], nm)

    def waves(self, prepared: Array, nm: Array, grid: PixelGrid) -> Array:
        """Fields before piston, indexed by slice, copy, row and column.

        The squared modulus is a density per square detector arcsec.
        Cache these responses only for fixed illumination and optics.
        """
        g, r = self.geometry, self.relay
        x, y, area = self._coordinates(nm, grid)
        nodes = self._nodes(nm)
        registration = None
        if isinstance(g, GratingGeometry):
            registration = g.registration(nodes, self.slits.centers_arcsec)
        else:
            if not g.shear:
                x = x[:1]
            y = y[:, 0]
        waves = r.diffract(
            prepared,
            nodes,
            self.slits.centers_arcsec,
            x,
            y,
            nm,
            registration=registration,
        )
        return waves * jnp.sqrt(area)

    def _marks(self, status, nm, grid):
        """Propagate flags within 40 input samples and 40 grating lobes.

        This finite neighborhood only limits flags. All diffraction
        tails still contribute to the complex field.
        """
        f, cells = self.slicer.facets, self.cells()
        a, b = cells.regular_axes()
        x, y, _ = self._coordinates(nm, grid)
        radius = f.size_arcsec / 2
        if f.angle_rad is not None:
            c, s = rotate(1, 0, f.angle_rad[:, None])
            radius = abs(c) * radius + abs(s) * radius[:, ::-1]
        radius += 40 * cells.step
        frequency = jnp.asarray(self.relay.grating_m) * arcsec2rad / (nm * nm2m)
        reach = self._bounds(frequency)[1] + 40 / frequency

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
