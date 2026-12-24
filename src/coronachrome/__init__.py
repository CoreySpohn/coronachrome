"""coronachrome: a JAX lenslet-IFS forward model for HWO."""

from coronachrome.build import build_ir
from coronachrome.extract import extract_spectra, spectrum_covariance
from coronachrome.grids import LensletLayout
from coronachrome.ir import SpatialChannelIR
from coronachrome.lenslets import LensletSpectrograph
from coronachrome.measure import measure_spectrum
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
    "analytic_psflet_pack",
    "build_ir",
    "extract_spectra",
    "measure_spectrum",
    "n_nyquist_channels",
    "spatial_sample",
    "spectral_grid",
    "spectrum_covariance",
    "template_weights",
]
