"""Where the light of a lenslet falls on the detector: the wavelength solution."""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, require_range
from jaxtyping import Array, ArrayLike

__all__ = ["SpotPlaces", "fit_plane", "lattice", "read_lamsol"]

_SHORTEST_NM = 30.0  # tol: physical, below it a wavelength was given in micrometers


def _fit(columns, values, rcond=None):
    scale = np.linalg.norm(columns, axis=0)
    fit, _, rank, _ = np.linalg.lstsq(
        columns / np.where(scale, scale, 1), values, rcond=rcond
    )
    if rank < len(scale):
        raise ValueError("coefficients open: measure more spots or use a lower order")
    return fit / scale[:, None]


def _terms(order):
    return [(m, n) for m in range(order + 1) for n in range(order + 1 - m)]


def fit_plane(x: ArrayLike, y: ArrayLike, values: tuple, degree: int) -> np.ndarray:
    """Fit a pair of optical coordinates in the term order of read_lamsol."""
    columns = np.stack([x**m * y**n for m, n in _terms(degree)], axis=1)
    return _fit(columns, np.column_stack(values))


def rotate(x, y, angle, *, xp=jnp):
    """Turn points about the origin by an angle in radians, from x toward y."""
    cos, sin = xp.cos(angle), xp.sin(angle)
    return cos * x - sin * y, sin * x + cos * y


def lattice(n_lenslets: int, angle_rad: ArrayLike, *, xp=jnp) -> tuple[Array, Array]:
    """Return the centers of a square array of lenslets in pitches from its middle.

    Every array with one value per lenslet is an image of the array: lenslet ``[j, i]``
    is the ``i``-th along x and the ``j``-th along y before the array is turned.

    Args:
        n_lenslets: Lenslets along each side.
        angle_rad: Angle by which the array is turned, from x toward y.
        xp: Array backend.

    Returns:
        x and y, shape (n, n) each.
    """
    along = xp.arange(n_lenslets) - (n_lenslets - 1) / 2
    x, y = xp.meshgrid(along, along)
    return rotate(x, y, angle_rad, xp=xp)


class SpotPlaces(eqx.Module):
    """Where each lenslet and wavelength falls on the detector, in pixels.

    The light of a lenslet at ``(x, y)`` pitches falls, from the optical axis of the
    detector, at::

        turned(pitch_px * (x, y) + bend(x, y, u), turn_rad) + shift_px
        bend[a] = sum_kmn bend_px[a, k, m, n] * u**k * x**m * y**n
        u = log(nm / reference_nm)

    ``(x, y)`` is the place of the lenslet in the focal plane, turned with the array. So
    ``bend_px`` is a fact of what stands behind the array, prism and lenses, and an
    array that turns in its mount takes the spots along. A square array and straight
    spectra along x bend by a polynomial in ``u`` alone: :meth:`straight`. The places of
    a real instrument come from flat fields at many wavelengths:
    :meth:`from_centroids`.

    **What changes from night to night** is ``shift_px`` and ``turn_rad``, three numbers
    that one flat field at one wavelength gives. CHARIS measures them each night and saw
    the rest stay as it was over several cooling cycles (Brandt et al. 2017, section 4).

    The three arrays are free in a fit. Spots alone do not tell ``turn_rad`` from the
    angle of the array, nor ``shift_px`` from the constant of ``bend_px``.

    Attributes:
        pitch_px: Nominal distance between the spots of two neighboring lenslets.
        reference_nm: Wavelength at which ``u`` is zero.
        bend_px: Departure from a square array of spots, shape (2, K, M, M): x and y of
            the detector, then the powers of ``u``, ``x`` and ``y``. K is at least 2,
            because a spectrum needs a slope in ``u``.
        shift_px: Where the middle of the array lands, (x, y).
        turn_rad: Turn of all spots about the optical axis of the detector.
    """

    pitch_px: float = eqx.field(static=True, converter=float)
    reference_nm: float = eqx.field(static=True, converter=float)
    bend_px: Array = eqx.field(converter=as_float_leaf)
    shift_px: Array = eqx.field(default=(0.0, 0.0), converter=as_float_leaf)
    turn_rad: Array = eqx.field(default=0.0, converter=as_float_leaf)

    def __check_init__(self):
        """Refuse sizes and shapes without sense."""
        for name in ("pitch_px", "reference_nm"):
            require_range(name, getattr(self, name), 0.0, open_low=True)
        shape = self.bend_px.shape
        if len(shape) != 4 or shape[0] != 2 or shape[1] < 2 or shape[2] != shape[3]:
            raise ValueError(
                "bend_px has the shape (2, K, M, M), with a slope in log(wavelength)"
            )
        if self.shift_px.shape != (2,) or self.turn_rad.shape != ():
            raise ValueError("shift_px is (x, y) and turn_rad is one number")

    @classmethod
    def straight(
        cls, pitch_px: float, dispersion_px: ArrayLike, reference_nm: float, **tonight
    ) -> "SpotPlaces":
        """Return the places behind a square array with straight spectra along x.

        Args:
            pitch_px: Distance between the spots of neighboring lenslets.
            dispersion_px: Way of a spot along x as the coefficients of ``u**0``,
                ``u**1`` and so on, at least these two. ``(0, 100)`` puts a resolving
                power of 50 on two pixels.
            reference_nm: Wavelength at which ``u`` is zero.
            **tonight: ``shift_px`` and ``turn_rad``.
        """
        way = as_float_leaf(dispersion_px)
        if way.ndim != 1:
            raise ValueError("dispersion_px is a constant, a slope and so on")
        bend = jnp.stack([way, jnp.zeros_like(way)])[:, :, None, None]
        return cls(pitch_px, reference_nm, bend, **tonight)

    @classmethod
    def from_centroids(
        cls,
        nm: ArrayLike,
        x_px: ArrayLike,
        y_px: ArrayLike,
        *,
        angle_rad: float,
        order: int = 3,
    ) -> "SpotPlaces":
        """Fit the places to spots that were measured in flat fields of one color each.

        It takes all products of powers up to ``order`` in ``u``, and in ``x`` and ``y``
        together, by least squares. CHARIS and CRISPY fit the same terms.

        Args:
            nm: Wavelengths of the flat fields, shape (W,), more than ``order``.
            x_px: Measured places along x from the optical axis of the detector, shape
                (W, n, n), as images of the array (see :func:`lattice`). NaN where a
                spot was not measured.
            y_px: The same along y.
            angle_rad: Angle of the array in the focal plane, as the spectrograph has
                it. The flat fields do not tell it: a star that moves does.
            order: Highest power.

        Returns:
            The places. Compare them with the measured ones before use.
        """
        nm = np.asarray(nm, float)
        seen = np.stack([np.asarray(x_px, float), np.asarray(y_px, float)])
        if nm.ndim != 1 or seen.shape != (2, nm.size, *2 * seen.shape[-1:]):
            raise ValueError("x_px and y_px have the shape (W, n, n), one per nm")
        require_range("nm, and not in micrometers,", nm, _SHORTEST_NM)
        x, y = lattice(seen.shape[-1], angle_rad, xp=np)
        reference_nm = float(np.exp(np.mean(np.log(nm))))
        u = np.log(nm / reference_nm)
        powers = [(k, m, n) for k in range(order + 1) for m, n in _terms(order)]
        # Scaled to one at the ends, or the cubes would swamp the constant.
        size, wide = np.abs(x).max() or 1.0, np.abs(u).max() or 1.0
        columns = np.stack(
            [
                np.multiply.outer((u / wide) ** k, (x / size) ** m * (y / size) ** n)
                for k, m, n in powers
            ],
            axis=-1,
        )
        good = np.isfinite(seen).all(axis=0)
        found = _fit(columns[good], seen[:, good].T, 1e-10)
        bend = np.zeros((2, *3 * (order + 1,)))
        for (k, m, n), pair in zip(powers, found, strict=True):
            bend[:, k, m, n] = pair / (wide**k * size ** (m + n))
        slopes = np.stack([bend[:, 0, 1, 0], bend[:, 0, 0, 1]])
        pitch = math.sqrt(abs(np.linalg.det(slopes)))
        bend[0, 0, 1, 0] -= pitch
        bend[1, 0, 0, 1] -= pitch
        return cls(pitch, reference_nm, bend)

    def at(self, x: Array, y: Array, nm: ArrayLike) -> tuple[Array, Array]:
        """Return where light of one wavelength falls, in pixels from the axis.

        Args:
            x: Places of lenslets in pitches, of any shape.
            y: The same along y.
            nm: One wavelength.
        """
        return self._at(x, y, jnp.log(nm / self.reference_nm))

    def _at(self, x, y, u):
        _, colors, sides, _ = self.bend_px.shape
        by_u = jnp.tensordot(self.bend_px, u ** jnp.arange(colors), (1, 0))
        up_x, up_y = (v[..., None] ** jnp.arange(sides) for v in (x, y))
        bend_x, bend_y = jnp.einsum("amn,...m,...n->a...", by_u, up_x, up_y)
        x, y = self.pitch_px * x + bend_x, self.pitch_px * y + bend_y
        x, y = rotate(x, y, self.turn_rad)
        return x + self.shift_px[0], y + self.shift_px[1]

    def speed(self, x: Array, y: Array, nm: ArrayLike) -> tuple[Array, Array]:
        """Return how fast a spot moves with ``u``, in pixels, as (x, y).

        Two pixels hold a resolving power of half of its length.
        """
        u = jnp.log(jnp.asarray(nm) / self.reference_nm)
        return jax.jvp(lambda u: self._at(x, y, u), (u,), (jnp.ones_like(u),))[1]


def read_lamsol(
    path, n_lenslets: int, axis_px: tuple[float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read the file ``lamsol.dat`` of CHARIS or CRISPY as measured places of spots.

    Each row holds a wavelength and, for x and then for y, the coefficients of a
    polynomial in the numbers ``(i, j)`` of a lenslet, counted from lenslet ``n // 2``,
    ``j`` running fastest::

        x_px = sum(a[m, l] * i**m * j**l for m in range(4) for l in range(4 - m))

    Give the places to :meth:`SpotPlaces.from_centroids`, with NaN for lenslets beside
    the detector: there the polynomial was never fitted.

    Args:
        path: The file.
        n_lenslets: Lenslets along each side.
        axis_px: Optical axis of the detector as (column, row) from its first pixel. The
            middle of the detector is ``((nx - 1) / 2, (ny - 1) / 2)``.

    Returns:
        Wavelengths in nm, shape (W,), and places along x and y from the axis, shape
        (W, n, n), as images of the array.
    """
    table = np.loadtxt(path, ndmin=2)
    count = (table.shape[1] - 1) // 2
    order = round(math.sqrt(2 * count + 0.25) - 1.5)
    if (order + 1) * (order + 2) != table.shape[1] - 1:
        raise ValueError(f"{table.shape[1]} columns do not make two polynomials")
    j, i = np.indices((n_lenslets, n_lenslets)) - n_lenslets // 2
    terms = np.stack([i**m * j**k for m, k in _terms(order)])
    x, y = (
        np.tensordot(table[:, at], terms, 1) for at in np.s_[1 : count + 1, count + 1 :]
    )
    return table[:, 0], x - axis_px[0], y - axis_px[1]
