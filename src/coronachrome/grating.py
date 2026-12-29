"""Slit, sky and pixel coordinates of a reflective disperser."""

from math import isqrt

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float64, optional, refuse_if, require_range
from jaxtyping import Array, ArrayLike

from coronachrome.places import rotate


def _plane(coefficients, x, y):
    """Two polynomials in ascending total degree with x before y."""
    x, y = jnp.broadcast_arrays(x, y)
    if coefficients.shape[0] == 5:
        # A long slit needs curvature along its length and a varying
        # magnification across its width. It is locally linear across.
        powers = jnp.stack([jnp.ones_like(x), x, y, x * y, y * y])
        return jnp.einsum("k...,ki->i...", powers, coefficients)
    degree = (isqrt(8 * coefficients.shape[0] + 1) - 3) // 2
    powers = jnp.stack(
        [x ** (k - j) * y**j for k in range(degree + 1) for j in range(k + 1)]
    )
    return jnp.einsum("k...,ki->i...", powers, coefficients)


def _wheel(angles_rad, x, y, z, *, inverse=False):
    """Rotate ray coordinates to or from the disperser frame, in x,y,z,y order."""
    pitch, yaw, roll, tilt = angles_rad
    if inverse:
        x, z = rotate(x, z, -tilt)
        x, y = rotate(x, y, roll)
        x, z = rotate(x, z, -yaw)
        y, z = rotate(y, z, pitch)
    else:
        y, z = rotate(y, z, -pitch)
        x, z = rotate(x, z, yaw)
        x, y = rotate(x, y, -roll)
        x, z = rotate(x, z, tilt)
    return x, y, z


def _direction(angles_rad, x, y):
    """Convert unrotated tangents to the first two wheel direction cosines."""
    z = 1 / jnp.sqrt(1 + x * x + y * y)
    return _wheel(angles_rad, x * z, y * z, z)[:2]


def _tangents(angles_rad, a, b):
    """The positive normal selects the instrument-facing half-space."""
    x, y, z = _wheel(angles_rad, a, b, jnp.sqrt(1 - a * a - b * b), inverse=True)
    return x / z, y / z


class GratingGeometry(eqx.Module):
    """One calibrated chip, sharing the wheel and entrance with other chips.

    The reference defines the pixel origin. Use one slice index per call
    and vmap over slices. Within a slice u and v are fractions of the
    full width and length measured from the center. Angular offsets in
    local use the midband edge-to-edge scales.

    * apertures_m (s,4) contains x, y, width, length in the entrance plane.
    * band_nm (2,) contains the low and high wavelengths.
    * angles_rad (4,) contains x,y,z wheel angles and a final y tilt.
    * incident (s,5,2) gives the incident tangents at midband, in the
      basis 1, u, v, u*v, v*v.
    * camera (2,k,2) maps pixels to tangents and separately back again.
    * field (2,k,2) maps entrance meters to sky offsets in arcsec and back.
      drift_arcsec (d,2) gives the sky origin in ascending powers of
      wavelength relative to midband, in half bands.
    * dispersion_per_nm is minus order times ruling density. A reflective
      prism instead takes prism_rad and a differentiable glass function
      mapping a vector of wavelengths in nm to refractive indices.

    Each k-axis runs as 1,x,y,x*x,x*y,y*y,... in total degree. The two
    directions can be independently calibrated. Callers select the chip
    and check the chip, band and slit bounds. There is no clipping.
    """

    apertures_m: Array = eqx.field(converter=as_float64)
    band_nm: Array = eqx.field(converter=as_float64)
    angles_rad: Array = eqx.field(converter=as_float64)
    incident: Array = eqx.field(converter=as_float64)
    camera: Array = eqx.field(converter=as_float64)
    field: Array = eqx.field(converter=as_float64)
    drift_arcsec: Array = eqx.field(converter=as_float64)
    dispersion_per_nm: Array | None = eqx.field(
        converter=optional(as_float64), default=None
    )
    prism_rad: Array | None = eqx.field(
        converter=optional(as_float64), default=None, kw_only=True
    )
    glass: eqx.Partial | None = eqx.field(default=None, kw_only=True)
    pixel_arcsec: float = eqx.field(static=True, default=0.1)
    chip_shape: tuple[int, int] = eqx.field(static=True, default=(2048, 2048))

    def __check_init__(self):
        """Reject malformed coefficient sets before tracing any rays."""
        require_range("pixel scale", self.pixel_arcsec, 0, open_low=True)
        if self.apertures_m.ndim != 2 or self.apertures_m.shape[1] != 4:
            raise ValueError("each aperture needs a center and two sizes")
        if self.band_nm.shape != (2,) or self.angles_rad.shape != (4,):
            raise ValueError("expected two band limits and four wheel angles")
        if (
            self.drift_arcsec.ndim != 2
            or self.drift_arcsec.shape[1] != 2
            or not self.drift_arcsec.size
        ):
            raise ValueError("sky origin needs two coordinates")
        require_range("apertures", self.apertures_m)
        require_range("size", self.apertures_m[:, 2:], 0, open_low=True)
        require_range("wavelength", self.band_nm, 0, open_low=True)
        require_range("bandwidth", self.band_nm[1] - self.band_nm[0], 0, open_low=True)
        for p in (
            self.angles_rad,
            self.incident,
            self.camera,
            self.field,
            self.drift_arcsec,
        ):
            require_range("plane", p)
        if self.incident.shape != (len(self.apertures_m), 5, 2):
            raise ValueError("each slit needs five incident tangent pairs")
        for p in (self.camera, self.field):
            if (
                p.shape[:-2] != (2,)
                or p.shape[-1] != 2
                or p.shape[-2] < 3
                or isqrt(8 * p.shape[-2] + 1) ** 2 != 8 * p.shape[-2] + 1
            ):
                raise ValueError("incomplete polynomial plane")
        if self.glass is None:
            if (
                self.prism_rad is not None
                or self.dispersion_per_nm is None
                or self.dispersion_per_nm.shape
            ):
                raise ValueError("expected grating dispersion or a reflective prism")
            require_range("dispersion", abs(self.dispersion_per_nm), 0, open_low=True)
        else:
            if (
                self.prism_rad is None
                or self.prism_rad.shape
                or self.dispersion_per_nm is not None
            ):
                raise ValueError("a prism needs glass and an apex angle")
            require_range(
                "prism angle", abs(jnp.sin(2 * self.prism_rad)), 0, open_low=True
            )

    def _fraction(self, nm):
        return (2 * nm - self.band_nm.sum()) / (self.band_nm[1] - self.band_nm[0])

    def _sky_origin(self, nm):
        t = self._fraction(nm)
        return jax.vmap(lambda c: jnp.polyval(c[::-1], t), in_axes=1)(self.drift_arcsec)

    def sky(
        self, index: ArrayLike, u: ArrayLike, v: ArrayLike, nm: ArrayLike
    ) -> tuple[Array, Array]:
        """Map a point on a calibrated slit to two telescope angles in arcsec."""
        x, y, w, h = self.apertures_m[index]
        p, q = _plane(self.field[0], x + w * u, y + h * v)
        a, b = self._sky_origin(nm)
        return p + a, q + b

    def project(
        self, index: ArrayLike, x_arcsec: ArrayLike, y_arcsec: ArrayLike, nm: ArrayLike
    ) -> tuple[Array, Array]:
        """Project telescope angles at known wavelength through a specified slice."""
        a, b = self._sky_origin(nm)
        x, y = _plane(self.field[1], x_arcsec - a, y_arcsec - b)
        cx, cy, w, h = self.apertures_m[index]
        return self.detector(index, (x - cx) / w, (y - cy) / h, nm)

    def _index(self, nm):
        return self.glass(jnp.ravel(nm)).reshape(jnp.shape(nm))

    def _glass_wavelength(self, n):
        # Start in the correct part of a monotone dispersion curve. Smooth
        # Newton refinement removes the interpolation error and knot slopes.
        grid = jnp.geomspace(self.band_nm[0], self.band_nm[1], 12)
        guess = jnp.interp(n, self.glass(grid)[::-1], grid[::-1])

        def refine(_, nm):
            value, slope = jax.jvp(self._index, (nm,), (jnp.ones_like(nm),))
            return nm + (n - value) / slope

        return jax.lax.fori_loop(0, 3, refine, guess)

    def _diffract(self, a, b, nm):
        if self.glass is None:
            return self.dispersion_per_nm * nm - a, -b
        # Enter and leave through the same face after reflection at the back.
        z = jnp.sqrt(self._index(nm) ** 2 - a * a - b * b)
        return z * jnp.sin(2 * self.prism_rad) - a * jnp.cos(2 * self.prism_rad), -b

    def _incoming(self, index, u, v):
        a, b = _plane(self.incident[index], u, v)
        return _direction(self.angles_rad, a, b)

    def detector(
        self, index: ArrayLike, u: ArrayLike, v: ArrayLike, nm: ArrayLike
    ) -> tuple[Array, Array]:
        """Return column and row for a calibrated slit fraction and wavelength."""
        a, b = self._incoming(index, u, v)
        x, y = _tangents(self.angles_rad, *self._diffract(a, b, nm))
        return tuple(_plane(self.camera[1], x, y))

    def _outgoing(self, x_px, y_px):
        return _direction(self.angles_rad, *_plane(self.camera[0], x_px, y_px))

    def slit(
        self, index: ArrayLike, x_px: ArrayLike, y_px: ArrayLike, u: ArrayLike = 0.0
    ) -> tuple[Array, Array]:
        """Return fractional length and nm under the midband incident-ray convention.

        A pixel cannot determine the across fraction u. The usual extracted
        spectrum assumes the center line. At fixed u the transverse direction
        cosine determines v, then the dispersion law gives wavelength.
        """
        a, b = self._outgoing(x_px, y_px)

        def refine(_, v):
            (_, beta), (_, slope) = jax.jvp(
                lambda s: self._incoming(index, u, s), (v,), (jnp.ones_like(v),)
            )
            return v - (b + beta) / slope

        v = jax.lax.fori_loop(0, 4, refine, jnp.zeros_like(b + u))
        alpha, beta = self._incoming(index, u, v)
        if self.glass is None:
            nm = (a + alpha) / self.dispersion_per_nm
        else:
            z = (a + alpha * jnp.cos(2 * self.prism_rad)) / jnp.sin(2 * self.prism_rad)
            nm = self._glass_wavelength(jnp.sqrt(z * z + alpha * alpha + beta * beta))
        return v, nm

    def at_pixel(
        self, index: ArrayLike, x_px: ArrayLike, y_px: ArrayLike
    ) -> tuple[Array, Array, Array]:
        """Return two telescope angles in arcsec and center-line wavelength in nm."""
        v, nm = self.slit(index, x_px, y_px)
        return (*self.sky(index, 0.0, v, nm), nm)

    def _scales(self, index):
        x, y, w, h = self.apertures_m[index]

        def span(dx, dy):
            p = _plane(self.field[0], x + dx / 2, y + dy / 2)
            q = _plane(self.field[0], x - dx / 2, y - dy / 2)
            return jnp.linalg.norm(p - q)

        return span(w, 0.0), span(0.0, h)

    def _incident_tangents(self, x_px, y_px, nm):
        # At known wavelength invert the actual projection. A pair of
        # separately calibrated camera maps can miss by a small fraction
        # of a pixel, so compensate that displacement at the detector.
        a, b = _plane(self.camera[0], x_px, y_px)
        x0, y0 = _plane(self.camera[1], a, b)
        a, b = self._outgoing(2 * x_px - x0, 2 * y_px - y0)
        # Reflection is reciprocal. Recover the incident tangents, then
        # correct the affine slit solution for the small field curvature.
        return _tangents(self.angles_rad, *self._diffract(a, b, nm))

    def local(
        self, index: ArrayLike, x_px: ArrayLike, y_px: ArrayLike, nm: ArrayLike
    ) -> tuple[Array, Array]:
        """Invert a known wavelength near a specified slit, in local arcsec."""
        p, q = self._incident_tangents(x_px, y_px, nm)
        c = self.incident[index]
        ax, ay = c[1]
        bx, by = c[2]
        det = ax * by - ay * bx

        def refine(_, uv):
            u, v = uv
            x, y = _plane(c, u, v)
            return u + ((p - x) * by - (q - y) * bx) / det, v + (
                (q - y) * ax - (p - x) * ay
            ) / det

        z = jnp.zeros_like(p + q)
        u, v = jax.lax.fori_loop(0, 4, refine, (z, z))
        w, h = self._scales(index)
        return u * w, v * h

    def layout(self) -> tuple[Array, Array, Array]:
        """Rectified facet centers, full sizes and exit centers, all in arcsec.

        Join contiguous sky widths in entrance x order. The common origin
        bisects the array. Retain individual offsets along the slices.
        """
        x, y, _, h = self.apertures_m.T
        size = self._sizes()
        order = jnp.argsort(x)
        widths = size[order, 0]
        across = jnp.cumsum(widths) - (widths.sum() + widths) / 2
        centers = jnp.stack([across[jnp.argsort(order)], y * size[:, 1] / h], 1)
        origin, scale = self._frame(size)
        return centers, size, (self.incident[:, 0] - origin) / scale

    def _sizes(self):
        return jnp.stack(jax.vmap(self._scales)(jnp.arange(len(self.incident))), 1)

    def _frame(self, size):
        # Express both planes in the same pair of projected angular units.
        diagonal = jnp.stack((self.incident[:, 1, 0], self.incident[:, 2, 1]), 1)
        return self.incident[:, 0].mean(0), (diagonal / size).mean(0)

    def drift_per_nm(self, nm: ArrayLike) -> Array:
        """Twice the axial dispersion in slit arcsec per nm for sampling margins."""
        _, scale = self._frame(self._sizes())
        nm = jnp.asarray(nm)
        _, slope = jax.jvp(
            lambda w: self._diffract(0.0, 0.0, w)[0], (nm,), (jnp.ones_like(nm),)
        )
        return 2 * abs(slope / scale[0])

    def matches(self, grid) -> bool:
        """Science indices start at the center of the first pixel."""
        return (
            grid.shape == self.chip_shape
            and grid.center_x == grid.center_y == 0
            and grid.step == self.pixel_arcsec
        )

    def inverse(self, x_px: Array, y_px: Array, wavelength_nm: ArrayLike):
        """Map every science pixel once into the common incident tangent plane.

        Return x, y and the inverse area ratio in detector arcsec units.
        """
        origin, scale = self._frame(self._sizes())

        def position(x, y):
            p, q = self._incident_tangents(x, y, wavelength_nm)
            return (p - origin[0]) / scale[0], (q - origin[1]) / scale[1]

        x, y, area = _mapped_area(position, *jnp.broadcast_arrays(x_px, y_px))
        return x, y, area / self.pixel_arcsec**2

    def _offsets(self):
        size = self._sizes()
        _, scale = self._frame(size)
        return self.incident.at[:, 0].set(0) / scale, size

    def bounds(self, centers_arcsec: Array, size_arcsec: Array, frequency: Array):
        """Return the transformed bandwidth and bounding box radii in arcsec.

        Each partial derivative is affine on the rectangle. Bound its
        variation even on the complex ellipse used for Gauss integration.
        Strict diagonal dominance on real nodes makes the map injective.
        """
        c, size = self._offsets()
        _, a, b, m, k = jnp.moveaxis(c, 1, 0)
        u, v = (size_arcsec / size).T[:, :, None] / 2
        am, bm = abs(a), abs(b)
        da, db = abs(m) * v, abs(m) * u + 2 * abs(k) * v
        radius = u * (am + da) + v * (bm + abs(k) * v)
        overlap = (
            abs(centers_arcsec[:, None] - centers_arcsec) < radius[:, None] + radius
        ).all(-1)
        margin = jnp.diagonal(jnp.stack([am - da, bm - db], 1), axis1=1, axis2=2)
        cross = jnp.stack([(bm + db)[:, 0], (am + da)[:, 1]], 1)
        bad = jnp.any(overlap & ~jnp.eye(len(c), dtype=bool)) | jnp.any(margin <= cross)
        axes = jnp.stack([am + 2 * da, bm + 2 * db], 1)
        band = refuse_if(
            bad, axes @ frequency / size, "folded or overlapping curved slits"
        )
        return band, radius

    def registration(self, nodes: tuple, centers_arcsec: Array):
        """Place curved openings at a common grating, conserving field power."""
        u, v, _ = nodes
        offsets, size = self._offsets()

        def place(c, wh, center, x, y):
            def position(a, b):
                p, q = _plane(c, a / wh[0], b / wh[1])
                return p + center[0], q + center[1]

            return _mapped_area(position, x, y)

        x, y, area = jax.vmap(place)(
            offsets, size, centers_arcsec, u[:, None], v[:, :, None]
        )
        return x, y, jnp.sqrt(area)


def _mapped_area(position, x, y):
    """Coordinates and absolute Jacobian of a pointwise two-dimensional map."""
    (p, q), tangent = jax.linearize(position, x, y)
    a, b = tangent(jnp.ones_like(x), jnp.zeros_like(y))
    c, d = tangent(jnp.zeros_like(x), jnp.ones_like(y))
    return p, q, abs(a * d - b * c)
