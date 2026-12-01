"""Pin of the compiled operator leaves for three build fixtures.

The stored arrays are the CPU output of the builder, one set per precision
lane. Integer and boolean leaves must match exactly. Float leaves are held to
a few roundings of each leaf's peak magnitude: XLA vectorizes differently on
macOS and Linux, so the same build differs by round-off across platforms.
Set CORONACHROME_REGEN_GOLDEN=1 and run this file in each lane to rewrite the
lane's entries after an intended numerical change.
"""

import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import bands_at, sky_grid
from hwoutils.testing import ulps
from optixstuff.psflet_pack import TEMPLATE_ORIGIN, PsfletPack
from optixstuff.spectral import Band
from test_build import _disp

from coronachrome import LensletLayout, build_ir

GOLDEN = Path(__file__).parent / "data" / "build_ir_leaves.npz"


def _template_pack():
    stamps = jnp.linspace(0.1, 1.0, 3 * 4 * 5 * 5).reshape(3, 4, 5, 5)
    return PsfletPack(
        stamps,
        jnp.linspace(-2.0, 2.0, 5),
        [640.0, 650.0, 660.0, 670.0],
        jnp.array([[-2.0, 0.0], [0.0, 1.0], [2.0, 0.0]]),
        TEMPLATE_ORIGIN,
        centroids=jnp.linspace(-0.3, 0.4, 3 * 4 * 2).reshape(3, 4, 2),
    )


def _gaussian_square():
    disp = _disp(5, angle_rad=0.3, dispersion_coeffs=jnp.array([40.0, 0.2]))
    return build_ir(disp, bands_at([640, 660, 680]), sky_grid((24, 24)), half=2)


def _moffat_hex():
    disp = _disp(
        4,
        grid_kind="hex",
        angle_rad=-0.2,
        psflet_kind="moffat",
        psflet_params=jnp.array([1.4, 2.5]),
        dispersion_coeffs=jnp.array([30.0, 0.0]),
    )
    bands = (Band(630, 650), Band(650, 680))
    return build_ir(
        disp,
        bands,
        sky_grid((24, 24)),
        half=3,
        quadrature_order=3,
        layout=LensletLayout(4, "hex"),
    )


def _template():
    disp = _disp(
        4,
        psflet_kind="template",
        angle_rad=0.1,
        dispersion_coeffs=jnp.array([20.0, 0.0]),
    )
    bands = (Band(645, 655), Band(655, 665))
    return build_ir(
        disp, bands, sky_grid((24, 24)), half=2, psflet_pack=_template_pack()
    )


FIXTURES = {
    "gaussian_square": _gaussian_square,
    "moffat_hex": _moffat_hex,
    "template": _template,
}


def _leaves(ir):
    flat = jax.tree_util.tree_flatten_with_path(ir)[0]
    return {
        jax.tree_util.keystr(path): np.asarray(leaf)
        for path, leaf in flat
        if hasattr(leaf, "dtype") or isinstance(leaf, (int, float, bool))
    }


# Roundings allowed per float leaf, at the leaf's peak magnitude. Basis:
# floating-point (a cross-platform change in summation order).
_ROUNDINGS = 64


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_build_ir_leaves_match_stored(name):
    """Every operator leaf equals the stored CPU output, floats to round-off."""
    if jax.default_backend() != "cpu":
        pytest.skip("the stored leaves are CPU output")
    lane = "f64" if jax.config.jax_enable_x64 else "f32"
    leaves = _leaves(FIXTURES[name]())
    assert leaves
    prefix = f"{lane}/{name}/"
    if os.environ.get("CORONACHROME_REGEN_GOLDEN"):
        old = dict(np.load(GOLDEN)) if GOLDEN.exists() else {}
        old = {k: v for k, v in old.items() if not k.startswith(prefix)}
        old.update({prefix + k: v for k, v in leaves.items()})
        np.savez_compressed(GOLDEN, **old)
    stored = np.load(GOLDEN)
    keys = sorted(k[len(prefix) :] for k in stored.files if k.startswith(prefix))
    assert keys == sorted(leaves)
    for key in keys:
        want, got = stored[prefix + key], leaves[key]
        assert got.dtype == want.dtype and got.shape == want.shape, key
        if np.issubdtype(want.dtype, np.inexact):
            atol = float(ulps(_ROUNDINGS, np.abs(want).max(initial=0.0)))
            np.testing.assert_allclose(got, want, rtol=0, atol=atol, err_msg=key)
        else:
            np.testing.assert_array_equal(got, want, err_msg=key)
