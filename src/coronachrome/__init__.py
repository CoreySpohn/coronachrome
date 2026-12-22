"""coronachrome: a JAX lenslet-IFS forward model for HWO."""

from coronachrome.build import build_ir
from coronachrome.extract import (
    amplitude_basis,
    detector_statistics,
    extract_spectra,
    extraction_weights,
    marginal_covariance,
    matched_filter,
    spectrum_covariance,
    spectrum_errorbars,
    unmodeled_covariance,
)
from coronachrome.grids import LensletLayout
from coronachrome.ir import SpatialChannelIR
from coronachrome.lenslets import LensletSpectrograph
from coronachrome.measure import measure_spectrum
from coronachrome.observation import observe
from coronachrome.render import IFSRenderer, spatial_sample
from coronachrome.spectral import (
    n_nyquist_channels,
    spectral_grid,
)
from coronachrome.templates import (
    analytic_psflet_pack,
    template_weights,
)

__all__ = [
    "IFSRenderer",
    "LensletLayout",
    "LensletSpectrograph",
    "SpatialChannelIR",
    "amplitude_basis",
    "analytic_psflet_pack",
    "build_ir",
    "detector_statistics",
    "extract_spectra",
    "extraction_weights",
    "marginal_covariance",
    "matched_filter",
    "measure_spectrum",
    "n_nyquist_channels",
    "observe",
    "spatial_sample",
    "spectral_grid",
    "spectrum_covariance",
    "spectrum_errorbars",
    "template_weights",
    "unmodeled_covariance",
]
