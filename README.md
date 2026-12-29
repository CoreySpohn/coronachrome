# coronachrome

<p align="center">
  <a href="https://pypi.org/project/coronachrome/"><img src="https://img.shields.io/pypi/v/coronachrome.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://github.com/CoreySpohn/coronachrome/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/coronachrome/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/coronachrome/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/coronachrome/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
</p>

**coronachrome** models spectrographs that take a spectrum of every place in an image, with an array
of lenslets or with an image slicer, in JAX. It is built for the simulation suite of the Habitable
Worlds Observatory (HWO). It makes the frames that such a spectrograph takes, and measures the
spectra in the frames of a lenslet array, with their errors.

- **The spectrograph.** `LensletSpectrograph` collects the light of a turned array of square
  lenslets and spreads it into one short spectrum per lenslet. It is a clean design, or a real
  instrument: places of the spots from a wavelength calibration, their shapes from measured
  templates, and the share of its light that each lenslet passes. It goes into an instrument of
  `coronagraphoto` as its `camera`.
- **The image slicer.** `SlicerSpectrograph` cuts the image into strips with narrow mirrors, sends
  each strip through its own slit and spreads the light of all slits with one grating. It follows
  the light as waves from the image to the detector. `NIRSpec` of `instrumentarium` supplies the
  calibration of one grating of JWST.
- **A cube.** `extract_cube` gives the spectrum of every lenslet of a frame with its covariance, by
  least squares over all lenslets at one time.
- **The spectrum of one source.** `measure_spectrum` fits it to the frames themselves, with the
  drift, the star image, the dust and the sky in its errors.

The spectrograph can be compiled and differentiated. `lenslet_response` cannot: it makes the
response once, outside of a compiled function.

## Installation

```bash
pip install coronachrome chargedup  # the quick example uses a detector
pip install 'coronachrome[viz]' chargedup  # the tutorial also draws plots
```

## Quick example

```python
import math

import jax
import jax.numpy as jnp
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.precision import enable_x64
from optixstuff import FramePlan
from optixstuff.spectral import Band

from coronachrome import (
    LensletSpectrograph,
    RoundSpots,
    SpotPlaces,
    extract_cube,
    lenslet_response,
)

enable_x64()  # the spectrograph and the fits need double precision

# Spots two pixels wide and 13.4 pixels apart, and a resolving power of 50 on two pixels.
camera = LensletSpectrograph(
    Band(600.0, 720.0),
    n_lenslets=8,
    pitch_arcsec=0.011,
    angle_rad=math.atan(1 / 2),
    places=SpotPlaces.straight(13.4, (0.0, 100.0), reference_nm=660.0),
    spots=RoundSpots(0.85, reference_nm=660.0),
)
hardware = DetectorHardware(
    pixel_scale_arcsec=camera.pixel_arcsec,
    shape=(180, 200),
    qe=0.9,
    read_noise_e_rms=2.0,
)
detector = IntegratingDetector(hardware, oversample=2)
plan = FramePlan(frame_time_s=1000.0, n_frames=1)

# What light on each lenslet adds to a frame, for a flux in photons/s/m^2/nm.
# Electrons per unit of flux at each node of the rule: 25 m^2 of mirror, 30 percent through the
# optics, 90 percent in the detector, the time, and the width in nm that the node stands for.
rule = camera.rule(camera.band)
gain = 25.0 * 0.3 * 0.9 * plan.live_time_s * rule.weights_nm
edges_nm = np.linspace(600.0, 720.0, 10)
response = lenslet_response(camera, detector, rule, gain, plan, edges_nm=edges_nm)

# A flux in each channel and lenslet, shape (channels, rows j, columns i): 9 channels between
# the 10 edges, and 8 by 8 lenslets.
charge = response.frame(1e-2 * jnp.ones((9, 8, 8)))
frame = detector.draw(jax.random.key(0), charge, plan)
law = detector.law(jnp.zeros(frame.shape), plan, 0)
cube = extract_cube(law, frame, jnp.zeros(frame.shape, int), response)
assert cube.flux.shape == cube.errors.shape == (9, 8, 8)
# The law of a dark frame has no photon noise. The tutorial extracts once more with the noise
# of the light that came out.
```

The [documentation](https://coronachrome.readthedocs.io) goes from a picture of a frame to a
spectrum with its error, says what the calibration of a real instrument has to hold, and compares
the cube with the fit of one source.

## Heritage

The design follows [CRISPY](https://github.com/mjrfringes/crispy), the simulator of the
spectrograph for the Roman coronagraph (Rizzo et al. 2017), and the extraction that of CHARIS
(Brandt et al. 2017).
