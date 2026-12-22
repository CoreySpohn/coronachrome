"""Independent origin anchors for even and odd lenslet arrays."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.testing import ulps

from coronachrome.grids import LensletLayout, rotate, square_grid


@pytest.mark.parametrize("n", [2, 3])
@vv.case("ifs-geometry", "code-verification")
def test_square_grid_count_and_centering(n):
    """Exact algebra: opposite endpoints average to zero with unit pitch."""
    axis = [i - (n - 1) / 2 for i in range(n)]
    expected = jnp.array([(x, y) for x in axis for y in axis])
    assert jnp.array_equal(square_grid(n), expected)
    assert jnp.array_equal(LensletLayout(n).positions(), expected)


def test_square_grid_integer_steps():
    """Fails if the origin changes the pitch; exact algebra."""
    pos = square_grid(4)
    assert jnp.array_equal(jnp.unique(pos[:, 0]), jnp.array([-1.5, -0.5, 0.5, 1.5]))


def test_rotate_accepts_a_numpy_array_angle():
    """A NumPy array angle rotates each point like the equivalent scalar angle."""
    angle = np.array([0.0, 0.3, -1.1])
    x, y = rotate(1.5, -0.5, angle)
    atol = float(ulps(4, x.dtype.type(1.6)))
    for i, a in enumerate(angle):
        want = rotate(1.5, -0.5, float(a))
        np.testing.assert_allclose([x[i], y[i]], want, rtol=0, atol=atol)
