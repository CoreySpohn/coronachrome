"""A lenslet array and a prism between the optics and the detector.

``LensletSpectrograph`` keeps the contract of ``optixstuff.camera.AbstractCamera``: each
lenslet collects the light of a turned square of the focal plane and sends every
wavelength to a spot on the detector, so its light becomes a short spectrum. The design
is that of CRISPY and CHARIS (Rizzo et al. 2017, Brandt et al. 2017).

This is an ideal spectrograph. A real one differs from it in these ways, the largest
first:

- **Lenslets pass different shares of the light.** In CHARIS they vary by about 20
  percent across the array (Brandt et al. 2017). Here each one passes all of it.
- **The shape of a spot depends on the light in the lenslet**, because the spot is an
  image of the pupil. For a point source it changes by 2 to 7 percent of the light
  between bright lenslets, and by half where a lenslet lies on a dark ring (wave optics
  of a square lenslet). Here all spots have one shape.
- **Spots have spikes, and their focus changes across the field.** Here they are round
  Gaussians as wide as the wavelength is long. Shapes measured for 25 parts of the
  detector still leave 5 percent of the light in the residuals of CHARIS.
- **The array is distorted, and spectra are tilted and curved.** CHARIS fits x and y
  with cubic polynomials in the place of the lenslet and in log(wavelength). Here the
  array is a turned square and every spectrum lies along x.
- **Light falls between the spectra.** With a pinhole behind each lenslet 0.03 to 0.2
  percent of a spectrum reaches the next one, 6 pixels away, without one 3 percent (wave
  optics), and here 0.02 percent. Ghosts and light that is not dispersed come on top.
"""

import math

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.numerics import same
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.camera import AbstractCamera, mark_spots, require_on_detector
from optixstuff.grids import PixelGrid
from optixstuff.light import Image
from optixstuff.spectral import Band

from coronachrome.grids import rotate, square_grid

__all__ = ["LensletSpectrograph"]

_TAPS = 8
"""Samples on each axis that a point between them is read from."""
_CYCLES = 0.25
"""Highest frequency in the light, in cycles per sample. The light of a lenslet is then
right to 2e-4 of the brightest one for a point behind a round pupil or a ring, and to
5e-4 of the mean for a fringe at this frequency."""
_REACH = 5.0
"""Half the width of the window of a spot, in standard deviations."""
_GAP = 1.2
"""Largest gap between nodes in standard deviations of the spot. A flat spectrum is then
smooth to 1e-3 of its height, and a line of any width is right to 4e-3."""


def _read_weight(t):
    """Return the weight of a sample ``t`` samples away: a sinc in a Kaiser window."""
    beta = math.pi * _TAPS / 2 * (1 - 2 * _CYCLES)
    left = 1 - (2 * t / _TAPS) ** 2
    inside = left > 0
    window = jnp.i0(beta * jnp.sqrt(jnp.where(inside, left, 1.0))) / np.i0(beta)
    return jnp.where(inside, jnp.sinc(t) * window, 0.0)


class LensletSpectrograph(AbstractCamera):
    """A square array of square lenslets that a prism spreads along x of the detector.

    Lenslet ``(i, j)``, counted from the center of the array, collects the light of a
    square of ``pitch_arcsec`` about ``turn(i, j) * pitch_arcsec``, where ``turn`` is
    the rotation by ``angle_rad`` from x toward y. Its light of wavelength ``nm`` falls
    at::

        turn(i, j) * pitch_um + (polyval(dispersion_um, log(nm / reference_nm)), 0)
        + shift_um

    on the detector, from its optical axis. The spot is a round Gaussian whose width
    grows with the wavelength.

    **Scale of the detector.** Lengths there count in arcsec by the rule that a pitch of
    the spots is a pitch on the sky. So the detector gets its pixels from here, and
    :meth:`check_detector` refuses others::

        Hardware(pixel_scale_arcsec=spectrograph.pixel_arcsec, ...)

    A spot with a width of two pixels at half its height needs ``oversample=2`` in the
    detector, and then a pixel is right to 1e-8 of the peak.

    The angle, the dispersion and the shift are arrays, so a fit can free them.

    Attributes:
        band: Wavelengths that the spectrograph accepts.
        n_lenslets: Lenslets along each side.
        pitch_arcsec: Side of a lenslet on the sky.
        pitch_um: Distance between the spots of neighboring lenslets on the detector.
        angle_rad: Angle by which the array is turned. ``arctan(1 / 2)`` puts
            ``sqrt(5)`` pitches between two spectra on one row.
        dispersion_um: Way of a spot along x as a polynomial in
            ``log(nm / reference_nm)``, the highest power first. It must not stop or
            turn back within the band.
        reference_nm: Wavelength at which ``spot_um`` holds.
        spot_um: Standard deviation of a spot.
        pixel_um: Side of a pixel of the detector.
        shift_um: Where the center of the array lands on the detector, (x, y).
        samples: Samples of the focal plane along the side of a lenslet, at least four
            per lambda/D at the shortest wavelength. Two allow lenslets of up to half a
            lambda/D there.
    """

    band: Band = eqx.field(static=True)
    n_lenslets: int = eqx.field(static=True)
    pitch_arcsec: float = eqx.field(static=True)
    pitch_um: float = eqx.field(static=True)
    angle_rad: Array = eqx.field(converter=as_float_leaf)
    dispersion_um: Array = eqx.field(converter=as_float_leaf)
    reference_nm: float = eqx.field(static=True)
    spot_um: float = eqx.field(static=True)
    pixel_um: float = eqx.field(static=True)
    shift_um: Array = eqx.field(default=(0.0, 0.0), converter=as_float_leaf)
    samples: int = eqx.field(static=True, default=2)

    def __check_init__(self):
        """Refuse sizes and shapes without sense, and spectra that overlap.

        They do when a spot of one comes closer to the other than its width at half its
        height.
        """
        require_float64("a lenslet spectrograph")
        for name in ("n_lenslets", "samples"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        sizes = "pitch_arcsec", "pitch_um", "reference_nm", "spot_um", "pixel_um"
        for name in sizes:
            require_range(name, getattr(self, name), 0.0, open_low=True)
        if self.angle_rad.shape != () or self.shift_um.shape != (2,):
            raise ValueError("angle_rad is one number and shift_um is (x, y)")
        if self.dispersion_um.ndim != 1 or self.dispersion_um.size < 2:
            raise ValueError("dispersion_um needs a slope and a constant at least")
        if not is_concrete(self):
            return
        way, n = np.asarray(self.dispersion_um), self.n_lenslets
        ends = np.log(
            np.array([self.band.low_nm, self.band.high_nm]) / self.reference_nm
        )
        slope = np.polyval(np.polyder(way), np.linspace(*ends, 1001))
        if not (np.all(slope > 0) or np.all(slope < 0)):
            raise ValueError(
                "dispersion_um must be finite and must not stop or turn back within "
                "the band, where a spectrum would fold onto itself"
            )
        steps = np.meshgrid(np.arange(1 - n, n), np.arange(1 - n, n))
        x, y = rotate(*steps, float(self.angle_rad))
        length = abs(np.diff(np.polyval(way, ends)))
        apart = np.hypot(
            np.maximum(self.pitch_um * abs(x) - length, 0), self.pitch_um * y
        )
        apart[n - 1, n - 1] = np.inf
        width = math.sqrt(8 * math.log(2)) * self.spot_um * self.band.high_nm
        width /= self.reference_nm
        if apart.min() < width:
            raise ValueError(
                f"two spectra come within {apart.min():.1f} um of each other, and a "
                f"spot is {width:.1f} um wide: take a larger pitch_um, a shorter band "
                "or dispersion_um, or another angle_rad"
            )

    @property
    def _arcsec_per_um(self) -> float:
        """Length in arcsec of a micrometer on the detector."""
        return self.pitch_arcsec / self.pitch_um

    @property
    def pixel_arcsec(self) -> float:
        """Side of a pixel in arcsec on the detector, for its hardware."""
        return self.pixel_um * self._arcsec_per_um

    def _spread_arcsec(self, nm):
        """Return the standard deviation of a spot on the detector."""
        return self._arcsec_per_um * self.spot_um * nm / self.reference_nm

    def _lenslets(self) -> tuple[Array, Array]:
        """Return the centers of the lenslets in pitches, shape (L,) each."""
        i, j = square_grid(self.n_lenslets).T
        return rotate(i, j, self.angle_rad)

    def spot_centers(self, nm: ArrayLike) -> tuple[Array, Array]:
        """Return where the light of one wavelength falls: the wavelength solution.

        Args:
            nm: A wavelength in nm.

        Returns:
            The centers x and y in arcsec on the detector, shape (L,) each, with the
            second index of the array running fastest.
        """
        x, y = self._lenslets()
        along = jnp.polyval(self.dispersion_um, jnp.log(nm / self.reference_nm))
        shift_x, shift_y = self.shift_um
        x = self.pitch_arcsec * x + self._arcsec_per_um * (shift_x + along)
        return x, self.pitch_arcsec * y + self._arcsec_per_um * shift_y

    def cells(self) -> PixelGrid:
        """Return upright samples that hold the array at any angle, and a margin."""
        half = self.n_lenslets / math.sqrt(2) + (_TAPS / 2 + 1) / self.samples
        side = 2 * math.ceil(half * self.samples)
        return PixelGrid.regular(
            (side, side), self.pitch_arcsec / self.samples, "arcsec"
        )

    def largest_gap_nm(self, nm) -> Array:
        """Return the wavelengths that a spot passes in 1.2 standard deviations."""
        slope = jnp.polyval(
            jnp.polyder(self.dispersion_um), jnp.log(nm / self.reference_nm)
        )
        return _GAP * self.spot_um * nm**2 / self.reference_nm / abs(slope)

    def check_detector(self, grid) -> None:
        """Refuse pixels of another size than ``pixel_um``, and spectra beyond them."""
        if not same(grid.step, self.pixel_arcsec):
            raise ValueError(
                f"the detector has pixels of {grid.step:.6g} arcsec, and this "
                f"spectrograph has {self.pixel_arcsec:.6g}: build the detector with "
                "pixel_scale_arcsec=spectrograph.pixel_arcsec"
            )
        ends = [self.spot_centers(nm) for nm in (self.band.low_nm, self.band.high_nm)]
        x, y = map(jnp.stack, zip(*ends, strict=True))
        reach_arcsec = _REACH * self._spread_arcsec(self.band.high_nm)
        require_on_detector(x, y, reach_arcsec, grid)

    def _collect(self, data, status) -> tuple[Array, Array]:
        """Return the light in every lenslet, and the marks of all samples it reads.

        The density between the samples is a windowed sinc series. Four by four points
        integrate it over a lenslet, to 5e-6 of the mean for a fringe at ``_CYCLES``.
        """
        cells = self.cells()
        points, shares = np.polynomial.legendre.leggauss(4)
        shares = np.outer(shares, shares).ravel()
        u, v = (axis.ravel() / 2 for axis in np.meshgrid(points, points))
        inner = rotate(u, v, self.angle_rad)
        diagonal = math.sqrt(2) * self.samples
        wide = jnp.arange(_TAPS + math.ceil(diagonal), dtype=jnp.int32)

        def read(center, inner):
            """Return which samples along one axis, and their weights at each point."""
            first = jnp.ceil(center - (diagonal + _TAPS) / 2).astype(jnp.int32)
            at = first[:, None] + wide
            away = center[:, None, None] + self.samples * inner[:, None] - at[:, None]
            return at, _read_weight(away)

        x, y = self._lenslets()
        columns, along = read(cells.center_x + self.samples * x, inner[0])
        rows, across = read(cells.center_y + self.samples * y, inner[1])
        weights = jnp.einsum("p,lpj,lpi->lji", shares, across, along)
        # An even sky gives every lenslet its area, to roundoff.
        whole = jnp.sum(weights, axis=(1, 2), keepdims=True)
        weights = weights * self.pitch_arcsec**2 / whole
        at = (..., rows[:, :, None], columns[:, None, :])
        words = jnp.bitwise_or.reduce(status[at], axis=(-2, -1))
        return jnp.einsum("...lji,lji->...l", data[at], weights), words

    def disperse(self, light, nm, grid) -> Image:
        """Return the spots of one wavelength on the detector.

        Light beside the array is lost, and so are spots beside ``grid``. See
        :class:`~optixstuff.camera.AbstractCamera` for the arguments.
        """
        data, nm = self._accept(light, nm, grid, self.band, _CYCLES)
        fluxes, words = self._collect(data, light.status)
        spread, step = self._spread_arcsec(nm), grid.step
        reach_arcsec = _REACH * self._spread_arcsec(self.band.high_nm)
        half = math.ceil(reach_arcsec / step)
        wide = jnp.arange(-half, half + 1, dtype=jnp.int32)

        def spots(center):
            """Return which samples along one axis, and the density there."""
            at = jnp.round(center).astype(jnp.int32)[:, None] + wide
            away = (at - center[:, None]) * step / spread
            return at, jnp.exp(-(away**2) / 2) / (math.sqrt(2 * math.pi) * spread)

        x, y = self.spot_centers(nm)
        (columns, along), (rows, across) = map(spots, grid.unit_to_pixel(x, y))
        patches = jnp.einsum("...l,lj,li->...lji", fluxes, across, along)
        empty = jnp.zeros((*fluxes.shape[:-1], *grid.shape))
        spread_out = empty.at[..., rows[:, :, None], columns[:, None, :]].add(
            patches, mode="drop", wrap_negative_indices=False
        )
        marks = mark_spots(words, x, y, reach_arcsec, grid)
        # Beyond this frequency the Gaussian holds 1e-4 of its height at zero.
        cutoff = 0.683 / self._spread_arcsec(self.band.low_nm)
        return Image(spread_out, marks, grid, light.axes, "density", cutoff)
