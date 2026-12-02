"""Pin of the extracted cubes and covariances for the extraction fixtures.

The stored arrays are the CPU output of ``extract_spectra``, ``spectrum_covariance``,
``marginal_covariance`` and ``unmodeled_covariance`` on the fixtures of
``test_extract.py`` and ``test_marginal.py``, one set per precision lane (the
covariance and oversampled cases exist in the float64 lane only). Every entry
is held to a number of roundings of its own peak magnitude, set at ``_BOUND``
with its basis. Set CORONACHROME_REGEN_GOLDEN=1 and run this file in each lane
to rewrite the lane's entries after an intended numerical change.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import focal_image, make_renderer
from hwoutils.testing import PeakUlps, stored_reference
from test_marginal import RENDERER, _blob, _nuisance_basis

from coronachrome.extract import (
    amplitude_basis,
    extract_spectra,
    marginal_covariance,
    spectrum_covariance,
    spectrum_errorbars,
    unmodeled_covariance,
)

GOLDEN = Path(__file__).parent / "data" / "extract_reference.npz"

# Roundings allowed per entry, at the entry's peak magnitude. Basis: both runs
# stop at the same CG tolerance, so they differ only by round-off carried through
# the iteration. Mac, against the stored arrays (repeat runs agree exactly; the
# oversampled case is measured against the previous solver, from which the
# restructured solver was stored): at most 1.63 roundings in float64 and 1.49 in
# float32 for the original cases, 12.4 for the oversampled case in float64, and
# exactly zero for every key with the current sibling heads. Linux runner: the
# float32 lane peaks at 2.0 roundings (``lstsq_damped``), inside 64. In float64
# the four marginal keys, whose peaks are 1e13 to 1e14 because the nuisance
# block is nearly singular, carry the round-off of that conditioning: the worst
# (``marginal_flat``) was 39.9 roundings on one runner build and 65.7 on the
# next, with no change on the Mac, so the Linux maximum is taken as 65.7 and
# four times it, 264, bounds those keys. The other float64 keys stay at 64: the
# runner reported no failure for them, and none of their Linux maxima is
# recorded separately.
_BOUND = PeakUlps(64)
_MARGINAL_BOUND = PeakUlps(264)  # tol: algorithm, 4x the Linux maximum of marginal_flat


def _bound(key):
    """Roundings allowed for a key: the marginal family is looser than the rest."""
    if key.startswith(("marginal", "unmodeled")):
        return _MARGINAL_BOUND
    return _BOUND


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


def _covariance_case(removed=False, weighted=False, errorbars=False):
    def run():
        r, _ = make_renderer()
        r = _removed_column(r) if removed else r
        weights = _weights(r, 6) if weighted else None
        entry = spectrum_errorbars if errorbars else spectrum_covariance
        return np.asarray(entry(r, weights=weights, channels=jnp.array([0, 3])))

    return run


def _marginal_case(kind):
    def run():
        r, n_bands = make_renderer(**RENDERER)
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


_F64_ONLY = {
    "lstsq_oversampled": _oversampled_case(),
    "covariance_plain": _covariance_case(),
    "covariance_weighted": _covariance_case(weighted=True),
    "covariance_removed": _covariance_case(removed=True, weighted=True),
    "errorbars": _covariance_case(weighted=True, errorbars=True),
    "marginal_conditional": _marginal_case("conditional"),
    "marginal_proper": _marginal_case("marginal"),
    "marginal_flat": _marginal_case("flat"),
    "unmodeled": _marginal_case("unmodeled"),
}

CASES = {
    "lstsq_plain": _lstsq_case(),
    "lstsq_weighted": _lstsq_case(weighted=True),
    "lstsq_damped": _lstsq_case(damping=1e-2),
    "lstsq_removed": _lstsq_case(removed=True),
    "lstsq_removed_damped": _lstsq_case(removed=True, weighted=True, damping=1e-1),
}


def compute(lane):
    """Return every case that exists in the lane, by name.

    A case with non-finite entries (a removed column has an infinite variance)
    is split into its finite part with zeros in place, and a boolean ``_finite``
    mask that is compared exactly. The non-finite entries must all be +inf.
    """
    cases = dict(CASES)
    if lane == "float64":
        cases.update(_F64_ONLY)
    values = {}
    for name, case in cases.items():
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
# float64 lane solves them all in about 5 s, so it is a medium test.
@pytest.mark.medium
def test_extraction_matches_stored(precision):
    """Each extracted cube or covariance equals the stored CPU output."""
    if jax.default_backend() != "cpu":
        pytest.skip("the stored arrays are CPU output")
    values = compute(np.dtype(precision).name)
    stored_reference(GOLDEN, precision, values, _bound, "CORONACHROME_REGEN_GOLDEN")
