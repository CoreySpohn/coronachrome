# coronachrome

<p align="center">
  <a href="https://pypi.org/project/coronachrome/"><img src="https://img.shields.io/pypi/v/coronachrome.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://github.com/CoreySpohn/coronachrome/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/coronachrome/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/coronachrome/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/coronachrome/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

**coronachrome** is a JAX lenslet integral-field-spectrograph (IFS) forward
model and spectral extractor for high-contrast imaging, built for the
Habitable Worlds Observatory (HWO) simulation suite.

Given a band-integrated focal-plane datacube (for example from
`coronagraphoto`) and a hardware descriptor (an `optixstuff.LensletDisperser`),
coronachrome compiles the instrument geometry into a single sparse linear
operator, renders the dispersed IFS detector image of per-lenslet
micro-spectra, and inverts the same operator to recover per-spaxel spectra
with calibrated uncertainties. Everything is JAX-native: JIT-compilable,
GPU-capable, and differentiable end to end.

## Features

- **Compiled forward model**: the lenslet grid, dispersion polynomial, and
  pixel-integrated PSFlets (Gaussian, Moffat, or tabulated templates) become
  one sparse matrix-vector product, with no per-lenslet loops at runtime.
- **Derived spatial sampling**: the focal-plane pixels per lenslet follow from
  the descriptor's on-sky pitch and the cube plate scale, with build-time
  coverage and Nyquist diagnostics, rather than from a free knob.
- **Nyquist spectral grids**: helpers implement the
  `n = ceil(R ln(lam2 / lam1))` channel rule, log-spaced channel grids, and
  flux-conserving rebinning from an oversampled render grid.
- **PSFlet template packs**: a documented npz format carries pixel-integrated
  PSFlet templates (per field anchor and wavelength, with optional wavecal
  centroid corrections) from any generator, such as a wave-optics propagation
  of the lenslet train, into the forward model.
- **Linear extraction with error bars**: a matched filter, a matrix-free
  noise-weighted least-squares solve, and the per-spaxel Gauss-Markov
  covariance whose diagonal gives per-wavelength uncertainties.
- **One operator everywhere**: the extraction exports the same `H` the
  simulation used, so simulation studies and data reduction share a single
  forward model.

## Installation

```bash
pip install coronachrome
```

## Quick example

```python
import jax.numpy as jnp
from optixstuff.grids import Image, Measure, PixelGrid, SkyOrientation
from optixstuff import LensletDisperser

from coronachrome import IFSRenderer, build_ir, extract_spectra, spectral_grid

disperser = LensletDisperser(
    pitch_m=174e-6,
    pixsize_m=13e-6,
    angle_rad=0.4636,
    lam_ref_nm=660.0,
    pix_per_reselt=2.0,
    dispersion_coeffs=jnp.array([100.0, 0.0]),
    psflet_params=jnp.array([0.7]),
    psflet_ref_nm=660.0,
    grid_kind="square",
    n_lenslets=8,
    psflet_kind="gaussian",
    detector_shape=(256, 256),
    sky_pitch_arcsec=0.014,
)

bands = spectral_grid(resolving_power=50.0, low_nm=620.0, high_nm=700.0)
fp_grid = PixelGrid.regular(
    (64, 64), 0.007, "arcsec", orientation=SkyOrientation(pa_y_deg=0, parity=-1)
)
ir = build_ir(disperser, bands, fp_grid)
renderer = IFSRenderer(ir)

cube = Image(
    jnp.ones((len(bands), 64, 64)),
    fp_grid,
    ("band",),
    measure=Measure.integral(),
    quantity="phot/s",
    reconstruction="nearest",
)
detector = renderer.forward_spmv(cube)  # Image on a meter detector grid
spectra = extract_spectra(renderer, detector)  # Image on the lenslet sky grid
assert spectra.quantity == "phot/s"
```

`LensletLayout` centres every layout geometrically: square centres subtract
`(n-1)/2`; hex centres also remove the mean row stagger. Focal-plane centres
come from the input grid; detector centres come from `hwoutils.radial.get_center`.

Each cube plane integrates one `optixstuff.spectral.Band` interval. Its
reference wavelength is `Band.geometric_center_nm`, distinct from the
arithmetic `Band.center_nm`.
Lenslet collection exactly integrates piecewise-constant focal pixels by
cell/pixel overlap; smooth reconstructions, including band-limited images,
use that approximation (see the sampling contracts). An input in lambda/D must
convert its grid through its `Frame` before rendering. Extraction preserves
the detector quantity, so electron counts produce extracted electron counts.
Use `detector_statistics` and `extraction_weights` with electron `Rates` and a
`FramePlan` for count statistics; detector yield belongs in `detector.electrons`
before wavelength contributions are combined.

## Documentation

Full documentation, including the mathematical formulation, the sampling
contracts, the PSFlet template pack format, and the CRISPY heritage mapping,
lives at [coronachrome.readthedocs.io](https://coronachrome.readthedocs.io).

Upgrading from 2.x is covered in
[Moving from 2.x](https://coronachrome.readthedocs.io/en/latest/migration.html).

## Heritage and roadmap

coronachrome is a JAX reimplementation of the forward model in
[CRISPY](https://github.com/mjrfringes/crispy), the WFIRST/Roman CGI IFS
simulator, generalized to configurable dispersion laws and extended with
differentiability and an analytic extraction covariance. Planned directions
include an image-slicer geometry (a second `build_ir` registration), a
regularized positivity and total-variation extractor, and physically
propagated PSFlet template packs. See the documentation roadmap page for
detail.
