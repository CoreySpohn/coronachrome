"""Slit, sky and pixel coordinates of a reflective disperser."""

from math import isqrt

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float64, as_float_leaf, refuse_if, require_range
from jaxtyping import Array, ArrayLike
from optixstuff.spectral import Band

from coronachrome.places import _terms, rotate


class SlicerScale(eqx.Module):
    """Magnification of the incident image about the rectified origin.

    Positive dimensionless factors are ordered across and along the slices.
    Unity retains the calibration. Record the origin of the pair in source.
    Both point offsets and diffraction widths grow with magnification.
    The slit, relay and detector stay fixed.
    """

    factors: Array = eqx.field(converter=as_float_leaf, default=(1.0, 1.0))
    source: str = eqx.field(static=True, default="nominal")

    def __check_init__(self):
        """Require one positive magnification per axis."""
        if self.factors.shape != (2,):
            raise ValueError("give across and along magnifications")
        require_range("image scale", self.factors, 0, open_low=True)

    def incident(self, x_arcsec: Array, y_arcsec: Array) -> tuple[Array, Array, Array]:
        """Return input coordinates and field multiplier for slit samples.

        Multiply the complex amplitude by the inverse square root of the
        area change to conserve incident power before aperture clipping.
        """
        across, along = self.factors
        return x_arcsec / across, y_arcsec / along, 1 / jnp.sqrt(across * along)


def _plane(coefficients, x, y):
    """Both outputs use lamsol order except the sparse incident map."""
    x, y = jnp.broadcast_arrays(x, y)
    if coefficients.shape[0] == 5:
        # A long slit needs curvature along its length and a varying
        # magnification across its width. It is locally linear across.
        powers = jnp.stack([jnp.ones_like(x), x, y, x * y, y * y])
        return jnp.einsum("k...,ki->i...", powers, coefficients)
    degree = (isqrt(8 * coefficients.shape[0] + 1) - 3) // 2
    powers = jnp.stack([x**m * y**n for m, n in _terms(degree)])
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


def _check_plane(p):
    n = p.shape[-2]
    if p.shape != (2, n, 2) or n < 3 or isqrt(8 * n + 1) ** 2 != 8 * n + 1:
        raise ValueError("incomplete polynomial plane")
    require_range("plane", p)


class Chip(eqx.Module):
    """Bidirectional map between science pixels and tangents, on one detector.

    camera_coefficients[0] maps zero-based column and row to tangents,
    [1] goes back. The terms follow read_lamsol.
    """

    camera_coefficients: Array = eqx.field(converter=as_float64)
    pixel_arcsec: float = eqx.field(static=True)
    shape: tuple[int, int] = eqx.field(static=True)

    def __check_init__(self):
        """Require a complete camera model and positive scale."""
        _check_plane(self.camera_coefficients)
        require_range("pixel scale", self.pixel_arcsec, 0, open_low=True)


class TraceGeometry(eqx.Module):
    """The entrance, curved slits and wheel shared by all detectors.

    Aperture rows are x, y, width and length in meters. The incident
    tangents multiply 1, u, v, uv and vv for fractions u and v of each
    full dimension from the center. Sky coefficients map meters to
    arcsec and back in read_lamsol order. The sky origin is a polynomial
    in half bands from midband, constant first. Wheel angles are pitch,
    yaw, roll and tilt, in that order. The grating order carries its sign.
    """

    apertures_m: Array = eqx.field(converter=as_float64)
    band: Band = eqx.field(static=True)
    wheel_rad: Array = eqx.field(converter=as_float64)
    incident_coefficients: Array = eqx.field(converter=as_float64)
    sky_coefficients: Array = eqx.field(converter=as_float64)
    chromatic_offset_arcsec: Array = eqx.field(converter=as_float64)
    groove_density_per_nm: Array = eqx.field(converter=as_float64)
    diffraction_order: int = eqx.field(static=True)
    grating_width_m: Array = eqx.field(converter=as_float64)
    chips: tuple[Chip, ...]
    image_scale: SlicerScale = eqx.field(default_factory=SlicerScale)

    def __check_init__(self):
        """Check shape and units before tracing rays."""
        n = len(self.apertures_m)
        if (
            not n
            or self.apertures_m.shape != (n, 4)
            or self.incident_coefficients.shape != (n, 5, 2)
        ):
            raise ValueError("give one aperture and five tangent pairs per slice")
        if (
            self.wheel_rad.shape != (4,)
            or self.grating_width_m.shape != (2,)
            or not self.chips
        ):
            raise ValueError("give four angles, two widths and at least one chip")
        if (
            self.chromatic_offset_arcsec.ndim != 2
            or self.chromatic_offset_arcsec.shape[1] != 2
        ):
            raise ValueError("give two chromatic offsets")
        _check_plane(self.sky_coefficients)
        require_range("size", self.apertures_m[:, 2:], 0, open_low=True)
        require_range("groove density", self.groove_density_per_nm, 0, open_low=True)
        require_range("grating width", self.grating_width_m, 0, open_low=True)
        for a in jax.tree.leaves(eqx.filter(self, eqx.is_array)):
            require_range("optical parameters", a)

    def _sky_origin(self, nm):
        t = (nm - self.band.center_nm) * 2 / self.band.width_nm
        return jnp.polyval(self.chromatic_offset_arcsec[::-1], t)

    def _diffract(self, a, b, nm):
        return -self.diffraction_order * self.groove_density_per_nm * nm - a, -b

    def slit_to_pixel(
        self, chip: Chip, index: ArrayLike, u: ArrayLike, v: ArrayLike, nm: ArrayLike
    ):
        """Return zero-based science column and row for fractions of one slice."""
        a, b = _direction(
            self.wheel_rad, *_plane(self.incident_coefficients[index], u, v)
        )
        x, y = _tangents(self.wheel_rad, *self._diffract(a, b, nm))
        return tuple(_plane(chip.camera_coefficients[1], x, y))

    def _centers(self, chip, nm):
        return jax.vmap(lambda i: self.slit_to_pixel(chip, i, 0.0, 0.0, nm))(
            jnp.arange(len(self.apertures_m))
        )

    def _scales(self, index):
        x, y, w, h = self.apertures_m[index]

        def span(dx, dy):
            p = _plane(self.sky_coefficients[0], x + dx / 2, y + dy / 2)
            q = _plane(self.sky_coefficients[0], x - dx / 2, y - dy / 2)
            return jnp.linalg.norm(p - q)

        return span(w, 0.0), span(0.0, h)

    def _layout(self) -> tuple[Array, Array, Array]:
        """Rectified slice centers, full sizes and exit centers, all in arcsec.

        Join contiguous sky widths in entrance x order. The common origin
        bisects the array. Retain individual offsets along the slices.
        """
        x, y, _, h = self.apertures_m.T
        size = self._sizes()
        permutation = jnp.argsort(x)
        widths = size[permutation, 0]
        across = jnp.cumsum(widths) - (widths.sum() + widths) / 2
        centers = jnp.stack([across[jnp.argsort(permutation)], y * size[:, 1] / h], 1)
        origin, tangent_per_arcsec = self._frame(size)
        return (
            centers,
            size,
            (self.incident_coefficients[:, 0] - origin) / tangent_per_arcsec,
        )

    def _sizes(self):
        return jnp.stack(
            jax.vmap(self._scales)(jnp.arange(len(self.incident_coefficients))), 1
        )

    def _frame(self, size):
        # Express both planes in the same pair of projected angular units.
        diagonal = jnp.stack(
            (self.incident_coefficients[:, 1, 0], self.incident_coefficients[:, 2, 1]),
            1,
        )
        return self.incident_coefficients[:, 0].mean(0), (diagonal / size).mean(0)

    def _inverse(self, chip, x_px, y_px, nm):
        """Invert the reflection and compensate the camera round trip in pixels."""
        origin, tangent_per_arcsec = self._frame(self._sizes())
        forward, back = chip.camera_coefficients

        def position(x, y):
            x0, y0 = _plane(back, *_plane(forward, x, y))
            a, b = _direction(self.wheel_rad, *_plane(forward, 2 * x - x0, 2 * y - y0))
            p, q = _tangents(self.wheel_rad, *self._diffract(a, b, nm))
            return (p - origin[0]) / tangent_per_arcsec[0], (
                q - origin[1]
            ) / tangent_per_arcsec[1]

        return _mapped_area(
            position, *jnp.broadcast_arrays(x_px, y_px), self.grating_width_m
        )

    def _offsets(self):
        size = self._sizes()
        _, tangent_per_arcsec = self._frame(size)
        return self.incident_coefficients.at[:, 0].set(0) / tangent_per_arcsec, size

    def _bounds(self, centers_arcsec: Array, size_arcsec: Array, frequency: Array):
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
        return refuse_if(
            bad, axes @ frequency / size, "folded or overlapping curved slits"
        )

    def _registration(self, exit_rule: tuple, centers_arcsec: Array):
        """Place curved openings at a common grating, conserving field power."""
        u, v, _ = exit_rule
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


def _mapped_area(position, x, y, width=None):
    """Coordinates and absolute Jacobian of a pointwise two-dimensional map."""
    (p, q), tangent = jax.linearize(position, x, y)
    a, b = tangent(jnp.ones_like(x), jnp.zeros_like(y))
    c, d = tangent(jnp.zeros_like(x), jnp.ones_like(y))
    area = abs(a * d - b * c)
    if width is None:
        return p, q, area
    fx, fy = width
    return p, q, area, jnp.stack([fx * abs(a) + fy * abs(b), fx * abs(c) + fy * abs(d)])
