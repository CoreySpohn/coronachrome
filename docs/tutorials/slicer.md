# From an image slicer to two NIRSpec detectors

A strip mirror cuts a complex image. A pupil mirror refocuses that piece
through its own finite opening. The collimator maps all openings into one
plane. The common grating clips the transformed wave. At each detector
position add the complex contributions from one point before squaring.
Different points and wavelengths add as powers.

## A point at the seam between slices 0 and 2

Use the matching versions of physicaloptix and instrumentarium and install
stdatamodels with its JWST ASDF extensions. Download each basename returned
by `nirspec_files("G395H")` from the [CRDS reference directory](https://jwst-crds.stsci.edu/unchecked_get/references/jwst/)
into `refs/`. This example uses F290LP and context jwst_1584.pmap.
It makes a small pixel image around the central ray of slice 0 at a different
wavelength on each chip. Coordinates start at pixel zero in science orientation.

```python
from contextlib import ExitStack

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, nm2m
from hwoutils.precision import enable_x64
from instrumentarium.nirspec import nirspec_files, read_nirspec_geometry
from optixstuff.grids import Image, Measure, PixelGrid, footprint_overlap, integrate_footprints
from optixstuff.light import FocalField
from optixstuff.spectral import Band
from physicaloptix import SlicerRelay
from stdatamodels.jwst import datamodels

from coronachrome import GratingGeometry, SlicerTrain, Spectrograph

enable_x64()
mode = "G395H"
sky = PixelGrid.regular((226, 226), 0.025, "arcsec")
stop = (16.6, 7.9)
zero = np.zeros((30, 2))
relay = SlicerRelay([stop] * 30, zero, zero, stop, np.zeros((2, 2)),
                    np.zeros((30, 2, 2)), np.zeros(30))
disperse = eqx.filter_jit(Spectrograph.disperse)
images = {}
with ExitStack() as stack:
    refs = {n: stack.enter_context(datamodels.open("refs/" + n))
            for n in nirspec_files(mode).values()}
    for chip, nm in [("NRS1", 3440.), ("NRS2", 4630.)]:
        params, files = read_nirspec_geometry(refs, mode, chip)
        g = GratingGeometry(**params)
        train = SlicerTrain.from_calibration(g, relay, sky, (276, 40), (128, 40))
        camera = Spectrograph(Band(*g.band_nm), train)
        f = train.slicer.facets
        cx, cy = f.centers_arcsec[0]
        seam = cx + f.size_arcsec[0, 0] / 2
        x, y = sky.regular_axes()
        d = 6.5 * arcsec2rad / (nm * nm2m)
        wave = d * jnp.sinc(d * (x - seam)) * jnp.sinc(d * (y[:, None] - cy))
        field = FocalField(wave[None] + 0j, [1.], 0, sky, 12.)
        a, b = (round(float(z)) for z in g.detector(0, 0., 0., nm))
        tile = PixelGrid.regular((5, 5), g.pixel_arcsec, "arcsec", center=(2-a, 2-b))
        fine = tile.refined(8)
        result = disperse(camera, field, jnp.asarray(nm), fine)
        samples = Image(result.data, fine, (), Measure.density("grid"), "photons")
        images[chip] = integrate_footprints(samples, footprint_overlap(fine, tile))
```

## What the calculation assumes

The reference files give geometry. Here the source has a square 6.5 m
pupil, projected mirror and grating widths are 16.6 by 7.9 m, and paths
are equal. These are illustrative choices. The entrance is rectified in
local across and along arcsec with adjacent widths joined in sky order.
Each clear opening has the corresponding geometric strip size. Orders
are along then across. Increase them if the sampling check fails.

The detector arcsec is a length unit. Both the curved slit placement
and the inverse camera map include area factors. `disperse` gives density
per square detector arcsec. Refine the pixel grid until the integral
converges. Retain the returned status flags when handling bad inputs.
One positive pupil path slope moves the focus toward increasing position.
The first two wheel angles are shared pitch and yaw in radians.

For a spectrum, `band_image` interpolates the field at the openings and
keeps the grating and trace at each fine wavelength. Check against direct
samples. With fixed optics, `train.prepare(field.data, nm)` is reusable
across tiles and chips. `train.waves(prepared, nm, grid)` exposes each
complex response before piston. Multiply by `relay.phase(nm)` and sum
the slices before forming intensity templates for a linear fit.
