"""Pin of the extracted cubes and covariances for the extraction fixtures.

The stored arrays are the CPU output of ``extract_spectra`` and
``spectrum_covariance`` on the fixtures of ``test_extract.py``. Every entry
is held to a number of roundings of its own peak magnitude, set at ``_BOUND``
with its basis. Set CORONACHROME_REGEN_GOLDEN=1 and run this file to
rewrite the entries after an intended numerical change.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_renderer
from hwoutils.testing import PeakUlps, stored_reference

from coronachrome.extract import (
    extract_spectra,
    spectrum_covariance,
)

GOLDEN = Path(__file__).parent / "data" / "extract_reference.npz"

# Roundings allowed per entry, at the entry's peak magnitude. Basis: both runs
# stop at the same CG tolerance, so they differ only by round-off carried through
# the iteration. Mac, against the stored arrays (repeat runs agree exactly; the
# oversampled case is measured against the previous solver, from which the
# restructured solver was stored): at most 1.63 roundings for the original cases,
# 12.4 for the oversampled case, and zero with the current sibling heads.
# The Linux runner reported no failure at 64, and its maxima are not recorded.
_BOUND = PeakUlps(64)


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
    clean = renderer.dispersion_operator @ z.astype(ir.det_vals.dtype)
    noise = jnp.asarray(0.01 * rng.standard_normal(clean.shape), clean.dtype)
    return renderer.detector_image(clean + noise, "e")


def _weights(renderer, seed):
    rng = np.random.default_rng(seed)
    n_det = renderer.ir.det_shape[0] * renderer.ir.det_shape[1]
    return jnp.asarray(rng.uniform(0.2, 3.0, n_det), renderer.ir.det_vals.dtype)


def _lstsq_case(removed=False, weighted=False, damping=0.0):
    def run():
        r, _ = make_renderer()
        r = _removed_column(r) if removed else r
        weights = _weights(r, 5) if weighted else None
        cube = extract_spectra(r, _detector(r, 4), weights=weights, damping=damping)
        return np.asarray(cube.data)

    return run


def _oversampled_case():
    """Sixteen bands over 120 nm, damped.

    The columns are near duplicates, so the CG iteration count depends on its
    tolerance and the pin sees a change of ``_CG_TOL``.
    """

    def run():
        r, _ = make_renderer(n_bands=16, lam_nm=(600.0, 720.0))
        return np.asarray(extract_spectra(r, _detector(r, 4), damping=1e-4).data)

    return run


def _covariance_case(removed=False, weighted=False):
    def run():
        r, _ = make_renderer()
        r = _removed_column(r) if removed else r
        weights = _weights(r, 6) if weighted else None
        channels = jnp.array([0, 3])
        return np.asarray(spectrum_covariance(r, weights=weights, channels=channels))

    return run


CASES = {
    "lstsq_oversampled": _oversampled_case(),
    "covariance_plain": _covariance_case(),
    "covariance_weighted": _covariance_case(weighted=True),
    "covariance_removed": _covariance_case(removed=True, weighted=True),
    "lstsq_plain": _lstsq_case(),
    "lstsq_weighted": _lstsq_case(weighted=True),
    "lstsq_damped": _lstsq_case(damping=1e-2),
    "lstsq_removed": _lstsq_case(removed=True),
    "lstsq_removed_damped": _lstsq_case(removed=True, weighted=True, damping=1e-1),
}


def compute():
    """Return every case, by name.

    A case with non-finite entries (a removed column has an infinite variance)
    is split into its finite part with zeros in place, and a boolean ``_finite``
    mask that is compared exactly. The non-finite entries must all be +inf.
    """
    values = {}
    for name, case in CASES.items():
        got = case()
        finite = np.isfinite(got)
        if finite.all():
            values[name] = got
        else:
            assert np.all(got[~finite] == np.inf), name
            values[name] = np.where(finite, got, 0.0)
            values[f"{name}_finite"] = finite
    return values


# One test holds every case, because the stored file is checked as a whole; the
# solver processes them all in about 5 s, so it is a medium test.
@pytest.mark.medium
def test_extraction_matches_stored(precision):
    """Each extracted cube or covariance equals the stored CPU output."""
    if jax.default_backend() != "cpu":
        pytest.skip("the stored arrays are CPU output")
    values = compute()
    stored_reference(GOLDEN, precision, values, _BOUND, "CORONACHROME_REGEN_GOLDEN")
