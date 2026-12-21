"""Spectral extraction from a dispersed IFS detector image.

Inverts the dispersion operator (a matrix view of ir.det_vals; detector ->
per-lenslet spectra z, shape (n_channels, n_bands)). Linear tier: a matched filter,
a noise-weighted least-squares solve (a lineax conjugate-gradient solve on the normal
equations, matrix-free, with stable gradients), and the
GLS covariance of that solve for per-wavelength error bars. The regularized
positivity + total-variation extractor is a possible extension.

The module also carries the parametric face of the same operator: when the
scene is described by a few basis functions (a planet template with one free
amplitude per wavelength, plus a residual-speckle mode basis) rather than by a
free spectrum per spaxel, the measurement covariance follows from the Fisher
matrix of those basis functions, with the nuisance block marginalized. See
:func:`marginal_covariance`.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
from hwoutils.leaves import is_traced, require_range
from hwoutils.numerics import COARSEST
from hwoutils.precision import require_float64
from hwoutils.quadratic import Quadratic
from optixstuff.grids import Image

from coronachrome.render import spatial_sample

_MIN_COLUMN_NORM = jnp.finfo(COARSEST).tiny ** 0.5

# Relative and absolute tolerance of every conjugate-gradient solve; also the default
# ``rtol`` and ``atol`` of ``extract_spectra``, ``spectrum_covariance`` and
# ``spectrum_errorbars``.
_CG_TOL = 1e-6  # tol: algorithm, CG stop: residual norm, relative and absolute bound


def detector_statistics(renderer, detector, electron_rates, plan):
    """Detector count mean/variance Images using the shared FramePlan contract.

    Source bands illuminate the same physical pixels. Sum the signal over bands
    before applying detector noise once per pixel.

    Args:
        renderer: Renderer defining the detector grid.
        detector: Detector providing the count mean and variance.
        electron_rates: Band-integrated per-pixel electron rates with shape
            (band, detector_y, detector_x). Supply fully supported raw rates
            with zero status. Bare detector images cannot retain trial flags.
        plan: FramePlan specifying exposure time and number of reads.

    Returns:
        Detector Images of the count mean in electrons and variance in
        electrons squared.

    Raises:
        ValueError: Rates have the wrong carrier, are spectral, carry aperture
            weights, or disagree with detector geometry.
    """
    from optixstuff.rates import Rates
    from optixstuff.spectral import Band

    if electron_rates.carrier != "electron":
        raise ValueError(
            f"expected electron rates, got carrier {electron_rates.carrier!r}"
        )
    if electron_rates.spectral:
        raise ValueError("spectral electron rates: integrate over the bands first")
    if electron_rates.n_pix is not None or electron_rates.variance is not None:
        raise ValueError("n_pix is undefined for per-pixel detector statistics")
    if electron_rates.frame != "raw":
        raise ValueError(
            "detector statistics require raw rates; supply rates before the "
            "detector frame is applied"
        )
    if (
        electron_rates.supported is not None
        or electron_rates.static_supported is not None
    ):
        raise ValueError(
            "detector statistics cannot retain support masks; use a fully "
            "covered detector grid with unmasked rates"
        )
    status = electron_rates.status
    message = "nonzero rate status; resolve the failed trial before extraction"
    if not is_traced(status) and int(status):
        raise ValueError(message)
    shape = electron_rates.total().shape
    if len(shape) != 3 or shape[1:] != renderer.ir.det_shape:
        raise ValueError("electron_rates must have shape (band,detector_y,detector_x)")
    if detector.shape != renderer.ir.det_shape:
        raise ValueError("detector shape must match the IR")
    bands = electron_rates.bands
    passband = (Band(min(b.low_nm for b in bands), max(b.high_nm for b in bands)),)

    collapsed = Rates(
        passband,
        electron_rates.carrier,
        status=status,
        frame=electron_rates.frame,
        **{
            name: jnp.broadcast_to(getattr(electron_rates, name), shape).sum(
                axis=0, keepdims=True
            )
            for name in electron_rates.component_names()
        },
    )
    mean, variance = detector.mean_and_variance(collapsed, plan)
    if is_traced(status):
        mean, variance = eqx.error_if((mean, variance), status != 0, message)
    return renderer.detector_image(mean[0], "e"), renderer.detector_image(
        variance[0], "e^2"
    )


def extraction_weights(renderer, detector, electron_rates, plan):
    """Inverse count-variance Image from detector.mean_and_variance.

    Pixels with zero variance have zero weight, avoiding infinite weights in
    noiseless/dark-free regions. An ideal noiseless fit can use uniform weights.
    """
    _, variance = detector_statistics(renderer, detector, electron_rates, plan)
    safe = jnp.where(variance.data > 0, variance.data, 1.0)
    return renderer.detector_image(jnp.where(variance.data > 0, 1 / safe, 0.0), "1/e^2")


def _weight_data(renderer, weights):
    return renderer._detector_data(weights) if isinstance(weights, Image) else weights


def matched_filter(renderer, detector):
    """Matched-filter lenslet Image, shape (n_bands, y, x).

    Returns ``(H^T y)`` normalized by the per-(channel, wavelength) column
    sum of squares. Columns below the minimum normal float32 squared norm
    have zero output in both lanes. Fast and differentiable, but biased by
    cross-talk between overlapping traces.
    """
    values = renderer.ir.det_vals
    scale = _column_scale(values)
    scaled = values / scale[..., None]
    power = (scaled**2).sum(axis=2)
    supported = _supported(values)
    y = renderer._detector_data(detector).ravel()
    terms = scaled * y[renderer.ir.det_rows]
    # Reserve room for every tap and one rounding bit in the sparse adjoint.
    # Columns with faint signals retain the full exponent range.
    headroom = jnp.finfo(terms.dtype).max / (2 * max(1, terms.shape[-1]))
    peak = jnp.max(jnp.abs(terms), axis=2, initial=0)
    divisor = jax.lax.stop_gradient(jnp.maximum(1.0, peak / headroom))
    num = (terms / divisor[..., None]).sum(axis=2)
    spectra = (
        jnp.where(supported, num, 0.0)
        / jnp.where(supported, power, 1.0)
        / jnp.where(supported, scale, 1.0)
    ) * divisor
    return renderer.channel_cube(spectra, detector.quantity)


def _column_scale(values):
    """Largest tap magnitude per column, held fixed as it cancels algebraically."""
    scale = jnp.max(jnp.abs(values), axis=2, initial=0)
    return jax.lax.stop_gradient(jnp.where(scale > 0, scale, 1.0))


def _supported(values, weights=None):
    """Decide support on the float32 grid, including the weighting arithmetic."""
    taps = jnp.abs(values.astype(COARSEST))
    if weights is not None:
        w = weights.astype(COARSEST)
        taps = jnp.where((taps == 0) | (w == 0), 0.0, taps * jnp.sqrt(w))
    # One tap at the inclusive floor suffices. Saturation keeps the norm
    # representable, and scaling preserves contributions below the floor.
    taps = jnp.minimum(taps, _MIN_COLUMN_NORM)
    scale = _column_scale(taps)
    power = ((taps / scale[..., None]) ** 2).sum(axis=2)
    return scale * jnp.sqrt(power) >= _MIN_COLUMN_NORM


def _pixel_weights(renderer, weights):
    """Flattened per-detector-pixel weights, uniform when none are given."""
    if weights is None:
        n_det = renderer.ir.det_shape[0] * renderer.ir.det_shape[1]
        return jnp.ones(n_det, dtype=renderer.ir.det_vals.dtype)
    return jnp.asarray(_weight_data(renderer, weights)).reshape(-1)


def _equilibrated_normal(h, w, d, damping=0.0):
    """Matrix-free equilibrated normal operator ``v -> D H^T W H D v + R v``.

    ``R`` is the diagonal of the ridge: ``damping`` on a supported column and
    one on a removed column (``d = 0``), which keeps the operator nonsingular
    and solves that coefficient to zero.

    Args:
        h: Sparse dispersion operator ``H``.
        w: Per-detector-pixel weights.
        d: Column equilibration (ones for none).
        damping: Tikhonov weight on the equilibrated coordinates.

    Returns:
        The function applying the symmetric positive-semidefinite operator.
    """
    ridge = jnp.where(d == 0, 1.0, damping).astype(d.dtype)

    def apply(v):
        return d * (h.T @ (w * (h @ (d * v)))) + ridge * v

    return apply


def _normal_operator(h, w, d, damping=0.0):
    """The equilibrated normal operator as a tagged lineax operator."""
    return lx.FunctionLinearOperator(
        _equilibrated_normal(h, w, d, damping),
        jax.ShapeDtypeStruct(d.shape, d.dtype),
        tags=frozenset({lx.positive_semidefinite_tag, lx.symmetric_tag}),
    )


def _equilibration(renderer, weights):
    """Per-pixel weights ``w`` and weight-aware Jacobi equilibration ``d``.

    ``w`` is the flattened per-detector-pixel weight (inverse noise variance
    ``1/N``; default uniform). ``d = 1 / sqrt(diag(H^T W H))`` is the column
    equilibration that gives the weighted normal operator a unit diagonal, so
    the CG solves stay well-scaled and float32-safe (the det_vals
    are O(0.1), so without it the normal operator's smallest eigenvalue sits
    below lineax's float32 breakdown safeguard and the solver returns NaN).
    """
    ir = renderer.ir
    w = _pixel_weights(renderer, weights)
    tap_weights = w[ir.det_rows]
    supported = _supported(ir.det_vals, tap_weights)
    scale = _column_scale(ir.det_vals * jnp.sqrt(tap_weights))
    scaled = ir.det_vals / scale[..., None]
    # Weight the squared norm linearly so a zero-weight pixel has its
    # finite derivative. The square root above only chooses a fixed scale.
    power = (scaled * (tap_weights * scaled)).sum(axis=2)
    # Form the weighted norm without squaring its potentially faint scale.
    norm = scale * jnp.sqrt(jnp.where(supported, power, 1.0))
    d = jnp.where(supported, 1.0 / jnp.where(supported, norm, 1.0), 0.0)
    return w, d.reshape(-1)


def extract_spectra(
    renderer, detector, weights=None, damping=0.0, rtol=_CG_TOL, atol=_CG_TOL
):
    """Noise-weighted least-squares spectra via a lineax CG solve (matrix-free).

    Solves ``min_z || sqrt(w) * (H z - y) ||^2 + damping * || z_eq ||^2``
    where ``z`` is the flattened (n_channels, n_bands) spectra, ``y`` is the
    flattened detector, and ``z_eq`` is ``z`` in the column-equilibrated
    coordinates (so ``damping`` is relative to the unit-diagonal normal
    operator). ``weights`` is a per-detector-pixel weight (default uniform);
    pass ``1 / N`` (N the per-pixel noise variance) for noise-weighted
    extraction. Returns a cell-integrated lenslet Image of shape (n_bands, y, x).
    Differentiable through the solve with numerically stable gradients.
    A column with squared weighted norm below the minimum normal float32 value
    has no support and its coefficient is zero.

    Precision and conditioning: the forward model and this solve run in the
    stack's native precision (float32 by default). A well-sampled extraction
    (the number of wavelengths matched to the micro-spectrum's resolving power)
    is float32-safe even for large lenslet grids. An over-sampled spectrum makes
    neighbouring columns of ``H`` near-duplicate, so the normal equations become
    near-singular and the float32 solve can break down (non-finite); recover by
    reducing the wavelength count, enabling x64 (the global ``jax_enable_x64``
    flag), or raising ``damping``. The covariance path
    (:func:`spectrum_covariance`) requires x64 and a float64 dispersion operator.

    Args:
        renderer: An ``IFSRenderer`` holding the dispersion operator.
        detector: The cell-integrated detector Image.
        weights: Per-detector-pixel weight (inverse noise variance), default
            uniform.
        damping: Tikhonov regularization on the equilibrated spectra, relative
            to the unit-diagonal normal operator. ``0`` (default) is the plain
            least-squares estimate; a small positive value trades a little bias
            for stability on ill-conditioned (over-sampled) extractions. Must
            be non-negative: a concrete negative value raises ``ValueError``,
            and a traced value cannot be checked, so the caller guarantees it
            (a negative ridge can make the normal operator indefinite).
        rtol: CG relative tolerance.
        atol: CG absolute tolerance.

    Returns:
        Extracted Image on the lenslet sky grid, retaining detector.quantity.

    Raises:
        ValueError: If a concrete ``damping`` is negative or not finite.
    """
    require_range("damping", damping, 0.0)
    ir = renderer.ir
    y = renderer._detector_data(detector).reshape(-1)
    w, d = _equilibration(renderer, weights)
    z = _solve_weighted(
        renderer.dispersion_operator,
        w,
        d,
        y,
        jnp.asarray(damping, dtype=y.dtype),
        jnp.asarray(rtol, dtype=y.dtype),
        jnp.asarray(atol, dtype=y.dtype),
    )
    return renderer.channel_cube(
        (d * z).reshape(ir.n_channels, ir.n_bands), detector.quantity
    )


@eqx.filter_jit
def _solve_weighted(h, w, d, y, damping, rtol, atol):
    """Equilibrated coefficients of the damped weighted least-squares problem.

    Solves ``(D H^T W H D + R) z = D H^T W y`` by conjugate gradients. The
    operator closes over the arrays, so the solve is compiled here, once per
    shape, and a later call with other values reuses it.
    """
    operator = _normal_operator(h, w, d, damping)
    rhs = d * (h.T @ (w * y))
    return lx.linear_solve(operator, rhs, solver=lx.CG(rtol=rtol, atol=atol)).value


def spectrum_covariance(
    renderer, weights=None, channels=None, rtol=_CG_TOL, atol=_CG_TOL
):
    """Per-channel GLS covariance blocks of the extracted spectrum.

    For each requested lenslet ``channel``, returns the ``(n_bands, n_bands)``
    covariance block ``[(H^T W H)^-1]_kk`` of the noise-weighted least-squares
    spectrum (the same estimator as :func:`extract_spectra`),
    with ``W = diag(weights)``.
    This is the Gauss-Markov / Cramer-Rao covariance; it captures intra-spectrum
    wavelength correlations from trace cross-talk, and its diagonal gives the
    per-wavelength error bars (see :func:`spectrum_errorbars`). A column with no
    support (squared weighted norm below the minimum normal float32 value) has
    infinite variance and zero covariance with the others.

    Matrix-free: for each channel it runs ``n_bands`` symmetric-positive-definite
    CG solves against the same weight-equilibrated normal operator as
    :func:`extract_spectra`, so it never materializes ``H^T W H``
    and scales to large IFS grids when
    only a few spaxels are of interest. The channels and their unit
    columns are looped with ``lax.map`` (not ``vmap``): vmapping an iterative
    solver batches its whole while-loop into one program whose compile time and
    memory grow with the batch, so ``lax.map`` keeps compilation bounded.

    Precision: the normal operator squares the condition number. This operation
    requires x64 and a float64 dispersion operator.

    Args:
        renderer: An ``IFSRenderer``.
        weights: Per-detector-pixel inverse noise variance ``1/N`` (default
            uniform). For a true detector-noise covariance whose error bars
            scale with wavelength, use :func:`extraction_weights`, based on
            ``detector.mean_and_variance(electron_rates, plan)``
            evaluated on electron Rates of the total dispersed electrons/s and a
            FramePlan. Collapse source bands before this call so detector noise
            is paid once per physical detector pixel.
        channels: 1-D array of lenslet channel indices (the spaxels of interest).
        rtol: CG relative tolerance.
        atol: CG absolute tolerance.

    Returns:
        Covariance blocks of shape ``(len(channels), n_bands, n_bands)``.

    Raises:
        PrecisionError: x64 is unavailable or the dispersion operator is narrow.
    """
    require_float64("spectrum_covariance", renderer.ir.det_vals)
    dispersion_operator = renderer.dispersion_operator
    dtype = dispersion_operator.data.dtype
    w, d = _equilibration(renderer, weights)
    return _covariance_blocks(
        dispersion_operator,
        w,
        d,
        jnp.asarray(channels),
        renderer.ir.n_bands,
        jnp.asarray(rtol, dtype=dtype),
        jnp.asarray(atol, dtype=dtype),
    )


@eqx.filter_jit
def _covariance_blocks(h, w, d, channels, n_bands, rtol, atol):
    """GLS covariance blocks for the given channels, compiled once per shape."""
    removed = d == 0
    operator = _normal_operator(h, w, d)

    def solve_unit(col):
        e = jnp.zeros(d.shape, dtype=d.dtype).at[col].set(1.0)
        return lx.linear_solve(operator, e, solver=lx.CG(rtol=rtol, atol=atol)).value

    def block_for_channel(ch):
        cols = ch * n_bands + jnp.arange(n_bands)
        # xp[j] = (D H^T W H D)^-1 e_{cols[j]} ; (n_bands, ncw)
        xp = jax.lax.map(solve_unit, cols)
        # (equilibrated inverse) block [i, j] = xp[j][cols[i]]
        block_p = xp[:, cols].T
        dch = d[cols]
        # undo equilibration: Cov_z = D (.)^-1 D
        block = dch[:, None] * block_p * dch[None, :]
        # A removed column has no data support: infinite variance, no covariance.
        diag = jnp.where(removed[cols], jnp.inf, jnp.diagonal(block))
        return block.at[jnp.arange(n_bands), jnp.arange(n_bands)].set(diag)

    # lax.map (not vmap) over channels and unit columns: each block is an
    # iterative CG solve, and vmapping a solver batches its whole while-loop into
    # one program whose compile time and memory grow with the batch (minutes even
    # for one spaxel). lax.map compiles a single solve body and loops it, keeping
    # compilation O(1) and memory bounded, at the cost of running the solves
    # sequentially -- the right trade for an expensive, iterative body.
    return jax.lax.map(block_for_channel, channels)


def amplitude_basis(template, ir):
    """Channel-space basis for one free amplitude per wavelength.

    The characterization science block: a source whose spatial distribution is
    known at every wavelength (an off-axis PSF at the planet position, say) but
    whose brightness at each wavelength is the unknown. Column ``j`` carries the
    template's channel weights in wavelength slot ``j`` and zero elsewhere, so
    contracting the basis against a spectrum reproduces the spatially sampled,
    spectrally scaled template.

    Args:
        template: Focal-plane Image ``(n_bands, ny, nx)`` of the source's spatial
            distribution per wavelength, in the units the amplitudes are
            wanted in (normalize each plane to unit sum for amplitudes that
            mean "total rate at this wavelength").
        ir: The ``SpatialChannelIR`` whose spatial sampling defines the
            contraction.

    Returns:
        Basis of shape ``(n_bands, n_channels, n_bands)``.
    """
    z = spatial_sample(template, ir)  # (n_channels, n_bands)
    eye = jnp.eye(ir.n_bands, dtype=z.dtype)
    return z[None] * eye[:, None, :]


def _prior_precision(nuisance_cov, n_nuisance, dtype):
    """Prior precision block from a covariance, a diagonal, or None (flat)."""
    if nuisance_cov is None:
        return jnp.zeros((n_nuisance, n_nuisance), dtype=dtype)
    cov = jnp.asarray(nuisance_cov, dtype=dtype)
    if cov.ndim == 1:
        return jnp.diag(1.0 / cov)
    return jnp.linalg.inv(cov)


def _prior_covariance(nuisance_cov, dtype):
    """Dense prior covariance from a covariance or a diagonal."""
    if nuisance_cov is None:
        raise ValueError(
            "unmodeled_covariance needs a nuisance_cov: the inflation it "
            "reports is the prior spread of the unmodeled term, which is "
            "unbounded under a flat prior"
        )
    cov = jnp.asarray(nuisance_cov, dtype=dtype)
    return jnp.diag(cov) if cov.ndim == 1 else cov


def _basis_fisher(renderer, cols, weights):
    """Fisher matrix ``C^T H^T W H C`` for channel-space basis columns.

    Matrix-free in the detector dimension: each basis column is pushed through
    the weighted normal operator ``H^T W H`` (one forward and one adjoint spmv),
    so the largest array ever formed is ``(n_basis, n_channels * n_bands)`` rather
    than ``(n_detector_pixels, n_basis)``. The columns are looped with
    ``lax.map`` for the same bounded-memory reason as
    :func:`spectrum_covariance`.
    """
    w = _pixel_weights(renderer, weights)
    flat = jnp.asarray(cols).reshape(cols.shape[0], -1)  # (n_basis, ncw)
    pushed = _push_columns(renderer.dispersion_operator, w, flat)  # (n_basis, ncw)
    fisher = flat @ pushed.T
    return 0.5 * (fisher + fisher.T)


@eqx.filter_jit
def _push_columns(h, w, flat):
    """Each row of ``flat`` through ``H^T W H``, compiled once per shape."""
    normal = _equilibrated_normal(h, w, jnp.ones(flat.shape[1], dtype=flat.dtype))
    return jax.lax.map(normal, flat)


def _basis_model(renderer, science, nuisance, weights):
    """Retain the product form so detector memory stays independent of basis size."""
    cols = jnp.asarray(science)
    if nuisance is not None:
        cols = jnp.concatenate((cols, jnp.asarray(nuisance)), axis=0)
    return Quadratic.from_information(_basis_fisher(renderer, cols, weights))


def marginal_covariance(
    renderer, science, nuisance=None, weights=None, nuisance_cov=None
):
    """Covariance of the science amplitudes with the nuisance block marginalized.

    The honest measurement covariance when the scene is parameterized rather
    than extracted spaxel by spaxel. With a science basis ``S`` and a nuisance
    basis ``N`` (both in channel space), the joint Fisher matrix of the
    detector likelihood is ``F = [S N]^T H^T W H [S N]``, and marginalizing the
    nuisance leaves the Schur complement

    ``Cov = (F_ss - F_sn (F_nn + Sigma_nu^-1)^-1 F_ns)^-1``.

    This is what :func:`spectrum_covariance` cannot express. ``R_spec =
    (H^T W H)^-1`` is the covariance *conditional on a known residual speckle
    field*; pass a speckle mode basis here and the field's uncertainty enters
    the science error bars by construction. The two limits bracket it: with
    ``nuisance=None`` this returns the conditional covariance (speckle known
    exactly), and :func:`unmodeled_covariance` returns the covariance of an
    estimator that ignores the nuisance entirely. Conditional <= marginal <=
    unmodeled always, since ``F_nn - F_ns F_ss^-1 F_sn`` is positive
    semidefinite.

    Precision: the basis Fisher matrix squares the conditioning of ``H``.
    This operation requires x64 and a float64 dispersion operator.

    Args:
        renderer: An ``IFSRenderer`` holding the dispersion operator.
        science: Channel-space science basis ``(n_science, n_channels, n_bands)``,
            for example from :func:`amplitude_basis`.
        nuisance: Channel-space nuisance basis ``(n_nuisance, n_channels,
            n_bands)``, for example ``jax.vmap(spatial_sample, in_axes=(0, None))``
            over a speckle mode cube stack. ``None`` (default) returns the
            conditional covariance.
        weights: Per-detector-pixel inverse noise variance ``1 / N`` (default
            uniform), as for :func:`extract_spectra`.
        nuisance_cov: Prior covariance of the nuisance coefficients: a full
            ``(n_nuisance, n_nuisance)`` matrix, a 1-D per-mode variance (the
            generator PSD), or ``None`` for an improper flat prior, which needs
            a nonsingular ``F_nn``.

    Returns:
        Covariance of shape ``(n_science, n_science)``.

    Raises:
        PrecisionError: x64 is unavailable or the dispersion operator is narrow.
    """
    require_float64("marginal_covariance", renderer.ir.det_vals)
    model = _basis_model(renderer, science, nuisance, weights)
    if nuisance is None:
        return model.covariance()
    n = science.shape[0]
    if nuisance_cov is not None:
        precision = _prior_precision(nuisance_cov, model.g.size - n, model.g.dtype)
        model = Quadratic.from_information(model.H.at[n:, n:].add(precision))
    return model.marginalize(tuple(range(n))).covariance()


def unmodeled_covariance(renderer, science, nuisance, weights=None, nuisance_cov=None):
    """Covariance of a science estimator that ignores the nuisance block.

    The practiced pipeline: fit (or extract) the science amplitudes as if the
    residual speckle field were absent, then live with the fact that it is not.
    The estimator is unbiased only in the mean over the nuisance prior, and its
    covariance picks up a nuisance-projection term,

    ``Cov = C + S Sigma_nu S^T``,  ``C = F_ss^-1``,  ``S = C F_sn``,

    which is non-diagonal, correlated across wavelength, and therefore not
    recoverable by inflating per-wavelength error bars. The ratio of this to
    :func:`marginal_covariance` is what a joint fit buys; the ratio of this to
    the conditional covariance (``nuisance=None``) is how much a pipeline
    quoting ``R_spec`` underquotes its own error.

    Args:
        renderer: An ``IFSRenderer`` holding the dispersion operator.
        science: Channel-space science basis ``(n_science, n_channels, n_bands)``.
        nuisance: Channel-space nuisance basis ``(n_nuisance, n_channels,
            n_bands)``.
        weights: Per-detector-pixel inverse noise variance (default uniform).
        nuisance_cov: Prior covariance of the nuisance coefficients (matrix or
            1-D per-mode variance). Required: the inflation is unbounded under
            a flat prior.

    Returns:
        Covariance of shape ``(n_science, n_science)``.

    Raises:
        PrecisionError: x64 is unavailable or the dispersion operator is narrow.
    """
    require_float64("unmodeled_covariance", renderer.ir.det_vals)
    model = _basis_model(renderer, science, nuisance, weights)
    n = science.shape[0]
    prior_cov = _prior_covariance(nuisance_cov, model.g.dtype)
    conditional = model.condition(tuple(range(n))).covariance()
    sens = conditional @ model.H[:n, n:]
    return conditional + sens @ prior_cov @ sens.T


def spectrum_errorbars(
    renderer, weights=None, channels=None, rtol=_CG_TOL, atol=_CG_TOL
):
    """Per-wavelength 1-sigma error bars of the extracted spectrum.

    ``sqrt`` of the diagonal of :func:`spectrum_covariance`, shape
    ``(len(channels), n_bands)``. With ``weights = 1 / N`` these scale with
    wavelength through the detector noise: the shot term of ``N`` is
    proportional to the dispersed source rate at each wavelength.

    Raises:
        PrecisionError: x64 is unavailable or the dispersion operator is narrow.
    """
    require_float64("spectrum_errorbars", renderer.ir.det_vals)
    cov = spectrum_covariance(
        renderer, weights=weights, channels=channels, rtol=rtol, atol=atol
    )
    return jnp.sqrt(jnp.diagonal(cov, axis1=-2, axis2=-1))
