"""The spot that a lenslet makes of light of one wavelength: its shape, and no more.

Every shape holds all of its light within its window. How much light a lenslet passes is
a fact of the lenslet (``LensletSpectrograph.share``), and where the spot lies is one of
the places (:class:`~coronachrome.places.SpotPlaces`).
"""

import math
from abc import abstractmethod

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import GAUSSIAN_FWHM_FACTOR
from hwoutils.leaves import HostGrid, as_float_leaf, is_concrete, require_range
from hwoutils.short_read import ShortRead
from jaxtyping import Array, ArrayLike
from optixstuff.psflet_pack import PsfletPack
from optixstuff.spectral import Band, same_wavelength

__all__ = ["AbstractSpots", "MeasuredSpots", "RoundSpots"]

_CYCLES = 0.35
"""Finest detail that a template may have, in cycles per sample. It is then read to 1e-5
of its amplitude."""
_FINEST_PER_PX = 0.8
"""Finest detail that is taken from pixels, in cycles per pixel. A pixel leaves a
quarter of it, and nothing of one cycle. A Gaussian two pixels wide holds 1e-4 there."""
_BATCH = 512
"""Spots whose blended templates are in memory at one time."""


class AbstractSpots(eqx.Module):
    """The shape of the spots, against wavelength and place on the detector.

    The three sizes are for a whole band and not traced, because the samples of the
    detector, the nodes of a wavelength rule and the shape of arrays follow from them.
    """

    @abstractmethod
    def check_band(self, band: Band) -> None:
        """Refuse a band in which nobody knows the shape."""

    @abstractmethod
    def reach_px(self, band: Band) -> float:
        """Return half the width of the window that holds every spot of a band."""

    @abstractmethod
    def finest_per_px(self, band: Band) -> float:
        """Return the finest detail of a spot in cycles per pixel.

        Beyond it a spot holds next to nothing.
        """

    @abstractmethod
    def width_px(self, band: Band) -> float:
        """Return the largest width of a spot at half of its height."""

    @abstractmethod
    def draw(
        self, x_px: Array, y_px: Array, nm: ArrayLike, to_x: Array, to_y: Array
    ) -> Array:
        """Return the light per square pixel at samples about each spot.

        Args:
            x_px: Places of the spots from the optical axis of the detector, shape (L,).
            y_px: The same along y.
            nm: One wavelength.
            to_x: Way from each spot to its columns of samples, shape (L, K).
            to_y: The same to its rows.

        Returns:
            Densities of spots that hold one photon, shape (L, K, K), rows first.
        """


class RoundSpots(AbstractSpots):
    """Round Gaussians that are as wide as the wavelength is long.

    Attributes:
        sigma_px: Standard deviation. A spot that is two pixels wide at half of its
            height has 0.85.
        reference_nm: Wavelength at which ``sigma_px`` holds.
    """

    sigma_px: float = eqx.field(static=True, converter=float)
    reference_nm: float = eqx.field(static=True, converter=float)

    def __check_init__(self):
        """Refuse a size without sense."""
        for name in ("sigma_px", "reference_nm"):
            require_range(name, getattr(self, name), 0.0, open_low=True)

    def _sigma(self, nm):
        return self.sigma_px * nm / self.reference_nm

    def check_band(self, band):
        """Take any band."""

    def reach_px(self, band):
        """Return five standard deviations at the longest wavelength."""
        return 5.0 * self._sigma(band.high_nm)

    def finest_per_px(self, band):
        """Return where the transform of the Gaussian falls to 1e-4."""
        return 0.683 / self._sigma(band.low_nm)

    def width_px(self, band):
        """Return the width at the longest wavelength."""
        return GAUSSIAN_FWHM_FACTOR * self._sigma(band.high_nm)

    def draw(self, x_px, y_px, nm, to_x, to_y):
        """Return the product of two Gaussians."""
        sigma = self._sigma(nm)
        x, y = (jnp.exp(-((to / sigma) ** 2) / 2) for to in (to_x, to_y))
        return jnp.einsum("lj,li->lji", y, x) / (2 * math.pi * sigma**2)


class MeasuredSpots(AbstractSpots):
    """Templates of a spot, measured or propagated, by wavelength and place.

    A template is the density of light before the pixels, sampled finely about the place
    that :class:`~coronachrome.places.SpotPlaces` gives. That place is a convention of
    the calibration and need not be the center of the light. A real detector shows
    something else, the light in its pixels, and so do the measured templates of CHARIS
    and CRISPY: :meth:`from_pixels` takes the pixels out. Templates that hold the light
    before the pixels, such as the simulated ones of CRISPY, go to the class itself.

    Between the wavelengths and between the places the templates are mixed in
    proportion, and beyond the outermost places the outermost one holds, as in CHARIS
    (Brandt et al. 2017, section 4.1). Only the shape of a template counts: each is
    divided by the light in it.

    The templates are free in a fit.

    Attributes:
        templates: Densities, shape (W, Fy, Fx, N, N), rows (y) first both among the
            places and in a template.
        step_px: Distance between the samples of a template in pixels, at most
            ``0.35 / finest``: 0.4375 at the default ``finest`` of 0.8.
        wavelengths_nm: Wavelengths of the templates, increasing, shape (W,). They
            cover the band of the spectrograph. A single one holds at every wavelength.
        field_x_px: Places on the detector where the templates hold, from its optical
            axis along x, increasing, shape (Fx,).
        field_y_px: The same along y, shape (Fy,).
        finest: Finest detail in the templates, in cycles per pixel.
    """

    templates: Array = eqx.field(converter=as_float_leaf)
    step_px: float = eqx.field(static=True, converter=float)
    wavelengths_nm: HostGrid = eqx.field(static=True, converter=HostGrid)
    field_x_px: HostGrid = eqx.field(static=True, default=(0.0,), converter=HostGrid)
    field_y_px: HostGrid = eqx.field(static=True, default=(0.0,), converter=HostGrid)
    finest: float = eqx.field(static=True, default=_FINEST_PER_PX, kw_only=True)

    def __check_init__(self):
        """Refuse templates that do not fit their axes, are empty or too coarse."""
        axes = self.wavelengths_nm, self.field_y_px, self.field_x_px
        shape = tuple(axis.values.size for axis in axes)
        size = self.templates.shape[-1]
        if self.templates.shape != (*shape, size, size):
            raise ValueError(
                f"templates of shape {self.templates.shape} do not have the shape "
                f"(W, Fy, Fx, N, N) with {shape} for the first three"
            )
        for axis in axes:
            if not np.all(np.diff(axis.values) > 0):
                raise ValueError(
                    "wavelengths and places of the templates must increase"
                )
        for name in ("step_px", "finest"):
            require_range(name, getattr(self, name), 0.0, open_low=True)
        if self.finest * self.step_px > _CYCLES:
            raise ValueError(
                f"templates with a sample every {self.step_px:.3g} pixels do not hold "
                f"detail of {self.finest:.3g} cycles per pixel: take samples every "
                f"{_CYCLES / self.finest:.2g} pixels"
            )
        if is_concrete(self.templates):
            light = np.asarray(self.templates).sum((-2, -1))
            if not np.all(np.isfinite(light) & (light > 0)):
                raise ValueError("a template holds no light, or a value is not finite")

    @classmethod
    def from_pixels(
        cls,
        per_pixel: ArrayLike,
        step_px: float,
        wavelengths_nm: ArrayLike,
        field_x_px: ArrayLike = (0.0,),
        field_y_px: ArrayLike = (0.0,),
        *,
        center: float | None = None,
        moved_px: ArrayLike = 0.0,
        finest: float = _FINEST_PER_PX,
    ) -> "MeasuredSpots":
        """Take templates that say how much light a pixel gets, against its place.

        This is what a detector shows of spots at many places between its pixels, and
        what the measured templates of CHARIS and CRISPY and the packs of
        ``physicaloptix`` hold. The light before the pixels follows by a division in
        Fourier space, up to ``finest``, and nothing finer is taken from the templates.

        **Whatever else the detector did is in the templates too**, such as charge that
        spreads or couples between pixels. Leave it out of the hardware of the detector
        that reads the spots, or it counts twice.

        Args:
            per_pixel: Light in a pixel whose center is ``(k - center) * step_px`` from
                the place of the spot, shape (W, Fy, Fx, N, N), in any unit.
            step_px: Distance between these places of the pixel, in pixels, at most
                ``0.35 / finest``.
            wavelengths_nm: As for the class.
            field_x_px: As for the class.
            field_y_px: As for the class.
            center: Index along both axes that stands for the place of the spot. None is
                the middle, ``(N - 1) / 2``. CRISPY and CHARIS take ``N // 2``.
            moved_px: How far the spots lie beside the places that the spectrograph will
                give, as (x, y) in pixels, shape (W, Fy, Fx, 2), or one number.
            finest: Finest detail to take, in cycles per pixel, below one.
        """
        per_pixel = np.asarray(per_pixel, float)
        size = per_pixel.shape[-1]
        require_range("finest", finest, 0.0, 1.0, open_low=True, open_high=True)
        middle = (size - 1) / 2
        aside = 0.0 if center is None else (middle - center) * step_px
        moved = np.broadcast_to(moved_px, (*per_pixel.shape[:3], 2)) + aside
        cycles = np.fft.fftfreq(2 * size, step_px)
        light = np.fft.fft2(per_pixel, (2 * size, 2 * size))
        for axis, way in ((-1, moved[..., 0]), (-2, moved[..., 1])):
            undo = np.where(np.abs(cycles) <= finest, 1 / np.sinc(cycles), 0.0)
            turn = undo * np.exp(-2j * np.pi * cycles * way[..., None])
            light = light * np.expand_dims(turn, -2 if axis == -1 else -1)
        before = np.fft.ifft2(light).real[..., :size, :size]
        return cls(
            before, step_px, wavelengths_nm, field_x_px, field_y_px, finest=finest
        )

    def check_band(self, band):
        """Refuse a band that ends beyond the templates, unless there is only one."""
        known, ends = self.wavelengths_nm.values, (band.low_nm, band.high_nm)
        inside = known[0] <= ends[0] or same_wavelength(known[0], ends[0])
        inside &= ends[1] <= known[-1] or same_wavelength(known[-1], ends[1])
        if known.size > 1 and not inside:
            raise ValueError(
                f"the templates of the spots cover {known[0]:g} to {known[-1]:g} nm, "
                f"and the band is {ends[0]:g} to {ends[1]:g} nm"
            )

    def reach_px(self, band):
        """Return half the width of the templates."""
        return (self.templates.shape[-1] - 1) / 2 * self.step_px

    def finest_per_px(self, band):
        """Return the finest detail in the templates."""
        return self.finest

    def width_px(self, band):
        """Return the width of a round Gaussian that is as concentrated."""
        t = np.asarray(self.templates)
        area = t.sum((-2, -1)) ** 2 / np.sum(t**2, axis=(-2, -1)) * self.step_px**2
        return GAUSSIAN_FWHM_FACTOR * math.sqrt(area.max() / (4 * math.pi))

    def draw(self, x_px, y_px, nm, to_x, to_y):
        """Mix the templates about each spot, and read the mixture at its samples."""
        light = jnp.sum(self.templates, axis=(-2, -1), keepdims=True)
        shapes = self.templates / (light * self.step_px**2)
        shapes = jnp.tensordot(_shares(self.wavelengths_nm, nm), shapes, (0, 0))
        # A template holds all light of its spot, so there is none around it.
        margin, cycles = ShortRead.margin, self.finest * self.step_px
        shapes = jnp.pad(shapes, [(0, 0), (0, 0), (margin, margin), (margin, margin)])
        size = shapes.shape[-1]
        read = ShortRead(cycles, size)
        shapes = read.filtered(shapes)

        def along(rows, way):
            """Read the first axis of (N, M) at ways from its middle, shape (K, M)."""
            first, weights = read.near(way / self.step_px + (size - 1) / 2)
            near = rows[first[:, None] + jnp.arange(read.points)]
            return jnp.einsum("kt,ktm->km", weights, near)

        def one(spot):
            up, across, to_x, to_y = spot
            mixture = jnp.outer(up, across).ravel() @ shapes.reshape(-1, size**2)
            rows = along(mixture.reshape(size, size), to_y)
            return along(rows.T, to_x).T

        up = _shares(self.field_y_px, y_px)
        across = _shares(self.field_x_px, x_px)
        return jax.lax.map(one, (up, across, to_x, to_y), batch_size=_BATCH)

    @classmethod
    def from_pack(cls, pack: PsfletPack) -> "MeasuredSpots":
        """Take the templates of a pack, such as ``physicaloptix.psflet_pack`` makes.

        Args:
            pack: The pack, for one place in the field. The places of a pack count in
                lenslets of an array that is not turned: give those of several to
                :meth:`from_pixels` with their places on the detector.
        """
        if len(pack.field_xy) != 1:
            raise ValueError(
                f"the pack has templates for {len(pack.field_xy)} places in the array: "
                "give them to MeasuredSpots.from_pixels, with places on the detector"
            )
        offsets = np.asarray(pack.offsets, float)
        step_px = (offsets[-1] - offsets[0]) / (offsets.size - 1)
        moved = 0.0
        if pack.centroids is not None:
            moved = np.asarray(pack.centroids, float)[0][:, None, None]
        return cls.from_pixels(
            np.asarray(pack.templates, float)[0][:, None, None],
            step_px,
            pack.wavelengths_nm.values,
            center=-offsets[0] / step_px,
            moved_px=moved,
        )


def _shares(axis: HostGrid, at: ArrayLike) -> Array:
    """Return the share of each point of an axis in a value between them, (..., F).

    Beyond the ends the first or the last one holds.
    """
    count, at = len(axis), jnp.asarray(at)
    if count == 1:
        return jnp.ones((*at.shape, 1))
    values = axis.array()
    first = jnp.clip(jnp.searchsorted(values, at, side="right") - 1, 0, count - 2)
    part = (at - values[first]) / (values[first + 1] - values[first])
    part = jnp.clip(part, 0.0, 1.0)[..., None]
    left, right = (jax.nn.one_hot(first + i, count, dtype=part.dtype) for i in (0, 1))
    return left * (1 - part) + right * part
