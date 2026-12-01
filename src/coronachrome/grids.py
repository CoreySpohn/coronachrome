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


def hex_grid(n_lenslets, *, dtype=None):
    """Return staggered-row (x, y) centers in row-major order, in lenslet pitches.

    Args:
        n_lenslets: Number of lenslets per side.
        dtype: Working real dtype. Defaults to the construction precision.

    Returns:
        Coordinates with zero centroid for both even and odd grid sizes.
    """
    dtype = float_dtype() if dtype is None else dtype
    origin = get_center((n_lenslets, n_lenslets))[0]
    row, col = jnp.indices((n_lenslets, n_lenslets), dtype=jnp.int32)
    stagger_mean = (n_lenslets // 2) / (2 * n_lenslets)
    x = col.astype(dtype) - origin + 0.5 * (row % 2).astype(dtype)
    x = x - stagger_mean
    y = (row.astype(dtype) - origin) * math.sqrt(3) / 2
    return jnp.stack([x.ravel(), y.ravel()], axis=1)


@jax.tree_util.register_static
@dataclass(frozen=True)
class LensletLayout:
    """Layout geometry independent of the disperser hardware.

    The centroid of the square or staggered hex array is zero.

    Attributes:
        n_lenslets: Number of lenslets per side.
        grid_kind: Square or staggered hex lattice.
    """

    n_lenslets: int
    grid_kind: str = "square"

    def __post_init__(self):
        """Reject invalid layout choices before building geometry."""
        if index(self.n_lenslets) < 1:
            raise ValueError("n_lenslets must be positive")
        if self.grid_kind not in ("square", "hex"):
            raise ValueError("grid_kind must be square or hex")

    def positions(self, *, dtype=None):
        """Return centers in the documented square or hex channel order.

        Args:
            dtype: Working real dtype. Defaults to the construction precision.

        Returns:
            Lenslet centers in pitch units.
        """
        fn = square_grid if self.grid_kind == "square" else hex_grid
        return fn(self.n_lenslets, dtype=dtype)

    def image_geometry(self, pitch_arcsec, angle_rad, orientation):
        """Return an affine sky grid and channel-to-flat-pixel indices.

        Hex offset rows are packed into an axial parallelogram grid; unused
        pixels are zero. This retains exact sky coordinates without claiming
        that staggered rows are a rectangular PixelGrid.
        """
        n = self.n_lenslets
        origin = get_center((n, n))[0]
        if self.grid_kind == "square":
            shape = (n, n)
            center = (origin, origin)
            basis = ((1.0, 0.0), (0.0, 1.0))
            indices = jnp.arange(n * n).reshape(n, n).T.ravel()
        else:
            pad = (n - 1) // 2
            shape = (n, n + pad)
            stagger = (n // 2) / (2 * n)
            center = (pad + origin / 2 + stagger, origin)
            basis = ((1.0, 0.5), (0.0, math.sqrt(3) / 2))
            row, col = jnp.indices((n, n))
            indices = (row * shape[1] + col - row // 2 + pad).ravel()
        (a, b), (c, d) = basis
        (ax, ay), (bx, by) = (
            rotate(a, c, float(angle_rad)),
            rotate(b, d, float(angle_rad)),
        )
        rotated = (
            (pitch_arcsec * ax, pitch_arcsec * bx),
            (pitch_arcsec * ay, pitch_arcsec * by),
        )
        return PixelGrid(
            shape, *center, rotated, "arcsec", orientation=orientation
        ), indices

    def collection_grids(self, pitch_arcsec, angle_rad, orientation):
        """Square collection-cell grids; hex centres retain square apertures.

        Square mode uses one grid. Hex mode describes each staggered row on its
        own rectangular grid, preserving the historical square collection
        cells (not hexagonal Voronoi apertures). The axial output grid only
        represents the sample centres and does not change the aperture area.
        """
        if self.grid_kind == "square":
            return (self.image_geometry(pitch_arcsec, angle_rad, orientation)[0],)
        n = self.n_lenslets
        origin = get_center((n, n))[0]
        stagger = (n // 2) / (2 * n)
        (ax, ay), (bx, by) = (
            rotate(1.0, 0.0, float(angle_rad)),
            rotate(0.0, 1.0, float(angle_rad)),
        )
        basis = (
            (pitch_arcsec * ax, pitch_arcsec * bx),
            (pitch_arcsec * ay, pitch_arcsec * by),
        )
        return tuple(
            PixelGrid(
                (1, n),
                origin - 0.5 * (row % 2) + stagger,
                -(row - origin) * math.sqrt(3) / 2,
                basis,
                "arcsec",
                orientation=orientation,
            )
            for row in range(n)
        )
