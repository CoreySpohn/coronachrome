"""Lenslet layouts centred on their geometric centroid."""

import math
from dataclasses import dataclass
from operator import index

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.precision import float_dtype
from hwoutils.radial import get_center
from optixstuff.grids import PixelGrid


def rotate(x, y, angle):
    """Rotate points counterclockwise about the origin.

    Args:
        x: First coordinate, a number or an array.
        y: Second coordinate, matching ``x``.
        angle: Rotation angle [rad]; a JAX or NumPy array (possibly traced) or
            a number. A number uses ``math``, an array ``jnp``.

    Returns:
        The rotated ``(x, y)``.
    """
    cos, sin = (
        (jnp.cos, jnp.sin)
        if isinstance(angle, jax.Array | np.ndarray)
        else (math.cos, math.sin)
    )
    ca, sa = cos(angle), sin(angle)
    return ca * x - sa * y, sa * x + ca * y


def square_grid(n_lenslets, *, dtype=None):
    """Return (x, y) centers in x-major order, in lenslet pitches.

    Args:
        n_lenslets: Number of lenslets per side.
        dtype: Working real dtype. Defaults to the construction precision.

    Returns:
        Coordinates relative to the geometric center (n-1)/2.
    """
    dtype = float_dtype() if dtype is None else dtype
    idx = jnp.arange(n_lenslets, dtype=dtype) - get_center((n_lenslets, n_lenslets))[0]
    xx, yy = jnp.meshgrid(idx, idx, indexing="ij")
    return jnp.stack([xx.ravel(), yy.ravel()], axis=1)


@jax.tree_util.register_static
@dataclass(frozen=True)
class LensletLayout:
    """Square layout geometry independent of the disperser hardware.

    The centroid of the array is zero.

    Attributes:
        n_lenslets: Number of lenslets per side.
    """

    n_lenslets: int

    def __post_init__(self):
        """Reject invalid layout choices before building geometry."""
        if index(self.n_lenslets) < 1:
            raise ValueError("n_lenslets must be positive")

    def positions(self, *, dtype=None):
        """Return centers in the documented channel order.

        Args:
            dtype: Working real dtype. Defaults to the construction precision.

        Returns:
            Lenslet centers in pitch units.
        """
        return square_grid(self.n_lenslets, dtype=dtype)

    def image_geometry(self, pitch_arcsec, angle_rad, orientation):
        """Return an affine sky grid and channel-to-flat-pixel indices.

        Channels run along y first, and the pixels of an image along x.
        """
        n = self.n_lenslets
        (ax, ay), (bx, by) = (
            rotate(1.0, 0.0, float(angle_rad)),
            rotate(0.0, 1.0, float(angle_rad)),
        )
        basis = (
            (pitch_arcsec * ax, pitch_arcsec * bx),
            (pitch_arcsec * ay, pitch_arcsec * by),
        )
        origin = get_center((n, n))[0]
        grid = PixelGrid(
            (n, n), origin, origin, basis, "arcsec", orientation=orientation
        )
        return grid, jnp.arange(n * n).reshape(n, n).T.ravel()

    def collection_grids(self, pitch_arcsec, angle_rad, orientation):
        """Collection apertures of the lenslets.

        Args:
            pitch_arcsec: Lenslet pitch on the sky.
            angle_rad: Rotation of the array.
            orientation: Sky orientation of the focal grid.

        Returns:
            A single grid of disjoint square apertures.
        """
        return (self.image_geometry(pitch_arcsec, angle_rad, orientation)[0],)
