"""Pin of the extracted cubes and covariances for the extraction fixtures.

The stored arrays are the CPU output of ``lstsq``, ``spectrum_covariance``,
``marginal_covariance`` and ``unmodeled_covariance`` on the fixtures of
``test_extract.py`` and ``test_marginal.py``, one set per precision lane (the
covariance cases exist in the float64 lane only). Every entry is held to a
relative tolerance of its own peak magnitude: the solves stop at a tolerance of
1e-6, and two runs of one iteration with a different association of the same
sums differ by round-off only. Set CORONACHROME_REGEN_GOLDEN=1 and run this file
in each lane to rewrite the lane's entries after an intended numerical change.
"""

import os
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import focal_image
from test_extract import _renderer
from test_marginal import _blob, _nuisance_basis
from test_marginal import _renderer as _marginal_renderer

from coronachrome.extract import (
    amplitude_basis,
    lstsq,
    marginal_covariance,
    spectrum_covariance,
    spectrum_errorbars,
    unmodeled_covariance,
)

GOLDEN = Path(__file__).parent / "data" / "extract_reference.npz"

# Relative to the entry's peak magnitude. Basis: both runs converge to the same
# normal-equation solution, so they differ by round-off carried through the
# iteration. In the float64 lane that is three orders below the 1e-6 solver
# tolerance; in the float32 lane it is a few units of the 1.2e-7 epsilon, where
# 1e-6 is the solver tolerance itself.
_RTOL = {"f64": 1e-9, "f32": 1e-6}


def _removed_column(renderer):
    """The renderer with the first spectral column carrying no signal."""
    ir = renderer.ir
    return eqx.tree_at(
        lambda m: m.ir.det_vals, renderer, ir.det_vals.at[0, 0, :].set(0.0)
    )


def _detector(renderer, seed):
    """A noisy, deterministic detector Image for the renderer."""
    ir = renderer.ir
    rng = np.random.default_rng(seed)
    z = jnp.asarray(rng.uniform(0.5, 2.0, ir.n_channels * ir.n_bands))
    clean = renderer.H_mono @ z.astype(ir.det_vals.dtype)
    noise = jnp.asarray(0.01 * rng.standard_normal(clean.shape), clean.dtype)
    return renderer.detector_image(clean + noise, "e")


def _weights(renderer, seed):
    rng = np.random.default_rng(seed)
    n_det = renderer.ir.det_shape[0] * renderer.ir.det_shape[1]
    return jnp.asarray(rng.uniform(0.2, 3.0, n_det), renderer.ir.det_vals.dtype)


def _lstsq_case(removed=False, weighted=False, damping=0.0):
    def run():
        r, _ = _renderer()
        r = _removed_column(r) if removed else r
        weights = _weights(r, 5) if weighted else None
        cube = lstsq(r, _detector(r, 4), weights=weights, damping=damping)
        return np.asarray(cube.data)

    return run


def _covariance_case(removed=False, weighted=False, errorbars=False):
    def run():
        r, _ = _renderer()
        r = _removed_column(r) if removed else r
        weights = _weights(r, 6) if weighted else None
        entry = spectrum_errorbars if errorbars else spectrum_covariance
        return np.asarray(entry(r, weights=weights, channels=jnp.array([0, 3])))

    return run


def _marginal_case(kind):
    def run():
        r, n_bands = _marginal_renderer()
        template = _blob(r.ir.fp_shape, n_bands, (7.0, 9.0))
        science = amplitude_basis(focal_image(template, r.ir.fp_grid), r.ir)
        nuisance = _nuisance_basis(r, n_bands)
        prior = jnp.diag(jnp.linspace(4.0, 1.0, nuisance.shape[0]))
        weights = _weights(r, 8)
        if kind == "conditional":
            return np.asarray(marginal_covariance(r, science))
        if kind == "marginal":
            return np.asarray(
                marginal_covariance(
                    r, science, nuisance, weights=weights, nuisance_cov=prior
                )
            )
        if kind == "flat":
            return np.asarray(marginal_covariance(r, science, nuisance))
        return np.asarray(
            unmodeled_covariance(
                r, science, nuisance, weights=weights, nuisance_cov=prior
            )
        )

    return run


_ONLY_F64 = pytest.mark.float64_only(reason="covariance requires float64")

CASES = [
    pytest.param("lstsq_plain", _lstsq_case(), id="lstsq_plain"),
    pytest.param("lstsq_weighted", _lstsq_case(weighted=True), id="lstsq_weighted"),
    pytest.param("lstsq_damped", _lstsq_case(damping=1e-2), id="lstsq_damped"),
    pytest.param("lstsq_removed", _lstsq_case(removed=True), id="lstsq_removed"),
    pytest.param(
        "lstsq_removed_damped",
        _lstsq_case(removed=True, weighted=True, damping=1e-1),
        id="lstsq_removed_damped",
    ),
    pytest.param(
        "covariance_plain", _covariance_case(), marks=_ONLY_F64, id="covariance_plain"
    ),
    pytest.param(
        "covariance_weighted",
        _covariance_case(weighted=True),
        marks=_ONLY_F64,
        id="covariance_weighted",
    ),
    pytest.param(
        "covariance_removed",
        _covariance_case(removed=True, weighted=True),
        marks=_ONLY_F64,
        id="covariance_removed",
    ),
    pytest.param(
        "errorbars",
        _covariance_case(weighted=True, errorbars=True),
        marks=_ONLY_F64,
        id="errorbars",
    ),
    pytest.param(
        "marginal_conditional",
        _marginal_case("conditional"),
        marks=_ONLY_F64,
        id="marginal_conditional",
    ),
    pytest.param(
        "marginal_proper",
        _marginal_case("marginal"),
        marks=_ONLY_F64,
        id="marginal_proper",
    ),
    pytest.param(
        "marginal_flat",
        _marginal_case("flat"),
        marks=_ONLY_F64,
        id="marginal_flat",
    ),
    pytest.param(
        "unmodeled",
        _marginal_case("unmodeled"),
        marks=_ONLY_F64,
        id="unmodeled",
    ),
]


@pytest.mark.parametrize(("name", "case"), CASES)
def test_extraction_matches_stored(name, case):
    """Each extracted cube or covariance equals the stored CPU output."""
    if jax.default_backend() != "cpu":
        pytest.skip("the stored arrays are CPU output")
    lane = "f64" if jax.config.jax_enable_x64 else "f32"
    got = case()
    key = f"{lane}/{name}"
    assert np.all(np.isfinite(got[np.isfinite(got)]))
    if os.environ.get("CORONACHROME_REGEN_GOLDEN"):
        old = dict(np.load(GOLDEN)) if GOLDEN.exists() else {}
        old[key] = got
        np.savez_compressed(GOLDEN, **old)
    want = np.load(GOLDEN)[key]
    assert got.dtype == want.dtype and got.shape == want.shape
    finite = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), finite)
    np.testing.assert_array_equal(got[~finite], want[~finite])
    peak = np.abs(want[finite]).max(initial=0.0)
    np.testing.assert_allclose(
        got[finite], want[finite], rtol=0, atol=_RTOL[lane] * peak
    )
