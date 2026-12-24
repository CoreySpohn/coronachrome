"""A lenslet array and a prism between the optics and the detector.

``LensletSpectrograph`` keeps the contract of ``optixstuff.camera.AbstractCamera``: each
lenslet collects the light of a turned square of the focal plane and sends every
wavelength to a spot on the detector, so its light becomes a short spectrum. The design
is that of CRISPY and CHARIS (Rizzo et al. 2017, Brandt et al. 2017).

It is an ideal spectrograph with round spots on a square grid until it is given what was
measured of a real one:

- **Where the spots fall** (``places``): the array is distorted, and spectra are tilted
  and curved. In the testbed PISCES the spots lie up to 33 pixels beside a square
  grid.
- **The shape of the spots** (``spots``): they have spikes from the square lenslets, and
  their focus changes over the detector. Templates for 25 parts of the detector still
  leave 5 percent of the light in the residuals of CHARIS.
- **The share of the light that each lenslet passes** (``share``): it varies by 20
  percent over the array of CHARIS and by 8 percent over that of PISCES.

Two things stay out:

- **The shape of a spot depends on the light in the lenslet**, because the spot is an
  image of the pupil. For a point source it changes by 2 to 7 percent of the light
  between bright lenslets, and by half where a lenslet lies on a dark ring (wave optics
  of a square lenslet). Here it depends on the wavelength and the place alone.
- **Ghosts and light that is not dispersed.** CHARIS fits an even level under each
  spectrum.
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.kernels import kaiser_sinc
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.numerics import same
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.camera import AbstractCamera, mark_spots, require_on_detector
from optixstuff.grids import PixelGrid
from optixstuff.light import Image
from optixstuff.spectral import Band

from coronachrome.places import SpotPlaces, lattice, rotate
from coronachrome.spots import AbstractSpots

__all__ = ["LensletSpectrograph"]

_TAPS = 8
"""Samples on each axis that a point between them is read from."""
_CYCLES = 0.25
"""Highest frequency in the light, in cycles per sample. The light of a lenslet is then
right to 2e-4 of the brightest one for a point behind a round pupil or a ring, and to
5e-4 of the mean for a fringe at this frequency."""
_SHAPE = math.pi * _TAPS / 2 * (1 - 2 * _CYCLES)
"""Shape of the window under which they are read."""
_GAP = 0.82
"""Largest gap between nodes, in periods of the finest detail of a spot. A flat spectrum
is then smooth to 1e-3 of its height, and a line of any width is right to 4e-3."""


class LensletSpectrograph(AbstractCamera):
    """A square array of square lenslets, each with a spectrum on the detector.

    A design with round spots and straight spectra, two pixels to a resolving power of
    50 and to the width of a spot::

        LensletSpectrograph(
            Band(600.0, 720.0),
            n_lenslets=16,
            pitch_arcsec=0.01,
            angle_rad=math.atan(1 / 2),
            places=SpotPlaces.straight(13.4, (0.0, 100.0), 660.0),
            spots=RoundSpots(0.85, 660.0),
        )

    Lenslet ``[j, i]`` collects the light of a square of ``pitch_arcsec`` about
    ``turned(i, j) * pitch_arcsec``, counted from the middle of the array. Its light of
    one wavelength falls where ``places`` says, in the shape that ``spots`` gives.

    **Scale of the detector.** Lengths there count in arcsec by the rule that a pitch of
    the spots is a pitch on the sky. So the detector gets its pixels from here, and
    :meth:`check_detector` refuses others::

        Hardware(pixel_scale_arcsec=spectrograph.pixel_arcsec, ...)

    A spot with a width of two pixels at half its height needs ``oversample=2`` in the
    detector, and then a pixel is right to 1e-8 of the peak.

    The angle, the shares and the arrays in ``places`` and ``spots`` are free in a fit.

    Attributes:
        band: Wavelengths that the spectrograph accepts.
        n_lenslets: Lenslets along each side.
        pitch_arcsec: Side of a lenslet on the sky.
        angle_rad: Angle by which the array is turned in the focal plane, and the spots
            with it. ``arctan(1 / 2)`` puts ``sqrt(5)`` pitches between two spectra on
            one row.
        places: Where the light of each lenslet and wavelength falls.
        spots: The shape of a spot.
        share: Share of its light that each lenslet passes, one number or an image of
            the array, shape (n, n). A flat field gives it relative to its mean, and
            then the mean belongs to the gain of the instrument. A lenslet that passes
            nothing may have its spectrum beside the detector or on another one.
        samples: Samples of the focal plane along the side of a lenslet, at least four
            per lambda/D at the shortest wavelength. Two allow lenslets of up to half a
            lambda/D there.
    """

    band: Band = eqx.field(static=True)
    n_lenslets: int = eqx.field(static=True)
    pitch_arcsec: float = eqx.field(static=True)
    angle_rad: Array = eqx.field(converter=as_float_leaf)
    places: SpotPlaces
    spots: AbstractSpots
    share: Array = eqx.field(default=1.0, converter=as_float_leaf)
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
        require_range("pitch_arcsec", self.pitch_arcsec, 0.0, open_low=True)
        if self.angle_rad.shape != ():
            raise ValueError("angle_rad is one number")
        if self.share.shape not in ((), 2 * (self.n_lenslets,)):
            raise ValueError("share is one number or has the shape (n, n) of the array")
        self.spots.check_band(self.band)
        if is_concrete(self):
            if not np.all(np.isfinite(self.share) & (np.asarray(self.share) >= 0)):
                raise ValueError("share must be finite and not negative")
            self._refuse_crowds()

    def _refuse_crowds(self):
        """Refuse a spectrum that folds onto itself or comes too close to the next."""
        nm = np.geomspace(self.band.low_nm, self.band.high_nm, 33)
        with jax.ensure_compile_time_eval():
            way = np.stack([np.stack(self._places(one)) for one in nm])
            live = np.asarray(jnp.broadcast_to(self.share, way.shape[2:]) > 0)
            width = self.spots.width_px(self.band)
        along = way[-1] - way[0]
        steps = np.sum(np.diff(way, axis=0) * along, axis=1)
        if not np.all((steps > 0) | ~live):
            raise ValueError(
                "the places must be finite, and a spot must not stop or turn back "
                "within the band, where a spectrum would fold onto itself"
            )
        # Places change slowly over the array, so some pairs speak for all.
        length = np.hypot(*along)[live].max(initial=0.0)
        far = math.ceil(1.2 * (length + width) / self.places.pitch_px)
        some = np.unique(np.linspace(0, self.n_lenslets - 1, 24).astype(int))
        some = np.stack(np.meshgrid(some, some), axis=-1).reshape(-1, 2)
        apart = np.inf
        for dj in range(far + 1):
            for di in range(-far if dj else 1, far + 1):
                to = some + np.array([dj, di])
                here = np.all((to >= 0) & (to < self.n_lenslets), axis=1)
                here &= live[*some.T]
                here[here] = live[*to[here].T]
                if here.any():
                    one, two = way[:, :, *some[here].T], way[:, :, *to[here].T]
                    apart = min(apart, _closest(one, two))
        if apart < width:
            raise ValueError(
                f"two spectra come within {apart:.2f} pixels of each other, and a spot "
                f"is {width:.2f} pixels wide: take a larger pitch, a shorter band or "
                "dispersion, or another angle_rad"
            )

    @property
    def pixel_arcsec(self) -> float:
        """Side of a pixel in arcsec on the detector, for its hardware."""
        return self.pitch_arcsec / self.places.pitch_px

    def _places(self, nm) -> tuple[Array, Array]:
        """Return where light of one wavelength falls in pixels, shape (n, n) each."""
        return self.places.at(*lattice(self.n_lenslets, self.angle_rad), nm)

    def spot_centers(self, nm: ArrayLike) -> tuple[Array, Array]:
        """Return where the light of one wavelength falls: the wavelength solution.

        Args:
            nm: A wavelength in nm.

        Returns:
            The centers x and y in arcsec on the detector, shape (n, n) each, as images
            of the array.
        """
        x, y = self._places(nm)
        return self.pixel_arcsec * x, self.pixel_arcsec * y

    def cells(self) -> PixelGrid:
        """Return upright samples that hold the array at any angle, and a margin."""
        half = self.n_lenslets / math.sqrt(2) + (_TAPS / 2 + 1) / self.samples
        side = 2 * math.ceil(half * self.samples)
        return PixelGrid.regular(
            (side, side), self.pitch_arcsec / self.samples, "arcsec"
        )

    def largest_gap_nm(self, nm) -> Array:
        """Return the wavelengths that a spot passes in 0.82 periods of its detail."""
        x, y = lattice(self.n_lenslets, self.angle_rad)
        # A speed is a polynomial of few terms, and lines between 33 values follow it.
        some = jnp.geomspace(self.band.low_nm, self.band.high_nm, 33)
        speed = jax.vmap(lambda one: jnp.hypot(*self.places.speed(x, y, one)).max())
        gap_px = _GAP / self.spots.finest_per_px(self.band)
        return nm * gap_px / jnp.interp(jnp.asarray(nm), some, speed(some))

    def check_detector(self, grid) -> None:
        """Refuse pixels of another size, and spectra beyond them."""
        if not same(grid.step, self.pixel_arcsec):
            raise ValueError(
                f"the detector has pixels of {grid.step:.6g} arcsec, and this "
                f"spectrograph has {self.pixel_arcsec:.6g}: build the detector with "
                "pixel_scale_arcsec=spectrograph.pixel_arcsec"
            )
        nm = np.geomspace(self.band.low_nm, self.band.high_nm, 5)
        x, y = np.moveaxis([self.spot_centers(one) for one in nm], 1, 0)
        live = np.broadcast_to(self.share, x.shape[1:]) > 0
        reach_arcsec = self.pixel_arcsec * self.spots.reach_px(self.band)
        require_on_detector(x[:, live], y[:, live], reach_arcsec, grid)

    def collect(self, data: Array, status: Array) -> tuple[Array, Array]:
        """Return the light that falls on every lenslet, and the marks of what it read.

        The density between the samples is a windowed sinc series. Four by four points
        integrate it over a lenslet, to 5e-6 of the mean for a fringe at ``_CYCLES``.

        Args:
            data: Density per square arcsec on ``cells()``, shape (..., ny, nx).
            status: Its status words, same shape.

        Returns:
            Light on the lenslets, before ``share``, and words, shape (..., n, n) each.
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
            return at, kaiser_sinc(away, _TAPS // 2, _SHAPE)

        x, y = map(jnp.ravel, lattice(self.n_lenslets, self.angle_rad))
        columns, along = read(cells.center_x + self.samples * x, inner[0])
        rows, across = read(cells.center_y + self.samples * y, inner[1])
        weights = jnp.einsum("p,lpj,lpi->lji", shares, across, along)
        # An even sky gives every lenslet its area, to roundoff.
        whole = jnp.sum(weights, axis=(1, 2), keepdims=True)
        weights = weights * self.pitch_arcsec**2 / whole
        at = (..., rows[:, :, None], columns[:, None, :])
        words = jnp.bitwise_or.reduce(status[at], axis=(-2, -1))
        light = jnp.einsum("...lji,lji->...l", data[at], weights)
        shape = *data.shape[:-2], self.n_lenslets, self.n_lenslets
        return light.reshape(shape), words.reshape(shape)

    def spread(
        self,
        light: Array,
        status: Array,
        nm: ArrayLike,
        grid: PixelGrid,
        axes: tuple[str, ...] = (),
    ) -> Image:
        """Return the spots that light of one wavelength on the lenslets makes.

        It is the second half of :meth:`disperse`, and what a cube of spectra is
        measured with.

        Args:
            light: Light on the lenslets, shape (..., n, n). Each passes its share.
            status: Its status words, same shape.
            nm: The wavelength in nm, inside of the band.
            grid: Samples on the detector in arcsec. Spots beside it are lost.
            axes: Names of the axes left of the lenslets.

        Returns:
            A density per square arcsec on ``grid`` with a cutoff.
        """
        lead, step_px = light.shape[:-2], grid.step / self.pixel_arcsec
        fluxes = (light * self.share).reshape(*lead, -1)
        reach_px = self.spots.reach_px(self.band)
        half = math.ceil(reach_px / step_px)
        wide = jnp.arange(-half, half + 1, dtype=jnp.int32)
        x_px, y_px = map(jnp.ravel, self._places(nm))

        def samples(center):
            """Return which samples along one axis, and the way to them in pixels."""
            at = jnp.round(center).astype(jnp.int32)[:, None] + wide
            return at, (at - center[:, None]) * step_px

        x, y = self.pixel_arcsec * x_px, self.pixel_arcsec * y_px
        (columns, to_x), (rows, to_y) = map(samples, grid.unit_to_pixel(x, y))
        spots = self.spots.draw(x_px, y_px, nm, to_x, to_y) / self.pixel_arcsec**2
        empty = jnp.zeros((*lead, *grid.shape))
        data = empty.at[..., rows[:, :, None], columns[:, None, :]].add(
            fluxes[..., None, None] * spots, mode="drop", wrap_negative_indices=False
        )
        words = jnp.where(self.share > 0, status, 0).reshape(*lead, -1)
        marks = mark_spots(words, x, y, self.pixel_arcsec * reach_px, grid)
        cutoff = self.spots.finest_per_px(self.band) / self.pixel_arcsec
        return Image(data, marks, grid, axes, "density", cutoff)

    def disperse(self, light, nm, grid) -> Image:
        """Return the spots of one wavelength on the detector.

        Light beside the array is lost, and so are spots beside ``grid``. See
        :class:`~optixstuff.camera.AbstractCamera` for the arguments.
        """
        data, nm = self._accept(light, nm, grid, self.band, _CYCLES)
        on_lenslets, words = self.collect(data, light.status)
        return self.spread(on_lenslets, words, nm, grid, light.axes)


def _closest(points, path) -> float:
    """Minimum segment distance with a second-difference allowance for curvature.

    Each trace has shape (wavelength, coordinate, pair). For smooth paths
    the midpoint chord error is about an eighth of the second difference.
    """

    def sag(trace):
        return (
            np.hypot(*np.diff(trace, n=2, axis=0).transpose(1, 0, 2)).max(
                axis=0, initial=0.0
            )
            / 8
        )

    def distance(a, b):
        delta = np.diff(b, axis=0)
        away = a[:, None] - b[None, :-1]
        squared = np.sum(delta**2, axis=1)
        t = np.sum(away * delta, axis=2) / np.where(squared > 0, squared, 1.0)
        residual = away - np.clip(t, 0, 1)[:, :, None] * delta
        return np.sqrt(np.sum(residual**2, axis=2).min(axis=(0, 1)))

    def straddles(a, b):
        edge = np.diff(a, axis=0)
        away = b[None] - a[:-1, None]
        side = edge[:, None, 0] * away[:, :, 1] - edge[:, None, 1] * away[:, :, 0]
        return side[:, :-1] * side[:, 1:] < 0

    crosses = (straddles(points, path) & straddles(path, points).swapaxes(0, 1)).any(
        axis=(0, 1)
    )
    nearest = np.minimum(distance(points, path), distance(path, points))
    return float(
        np.maximum(0.0, np.where(crosses, 0.0, nearest) - sag(points) - sag(path)).min()
    )
