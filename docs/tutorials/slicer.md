# G395H, a star and companions on both detectors

Use matching versions of coronachrome, physicaloptix and instrumentarium,
plus stdatamodels with its JWST ASDF extensions. Put the files named by
`nirspec_files("G395H")` in `refs/` from the
[CRDS reference directory](https://jwst-crds.stsci.edu/unchecked_get/references/jwst/).
This example uses F290LP, context 1584, a square 6.5 m pupil and equal
optical paths. Two narrow lines make a small runnable example. Each
source has an across and along position in rectified arcsec and a
detected photon count per line before clipping by the modeled stops.

```python
from contextlib import ExitStack

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad, nm2m
from hwoutils.precision import enable_x64
from instrumentarium.nirspec import nirspec_files, read_nirspec_geometry
from optixstuff.grids import PixelGrid
from physicaloptix import SlicerRelay
from stdatamodels.jwst import datamodels
from coronachrome import GratingGeometry, SlicerTrain, slicer_image

enable_x64()
sky = PixelGrid.regular((226, 226), 0.025, "arcsec")
stop = (16.6, 7.9)
zero = np.zeros((30, 2))
relay = SlicerRelay([stop] * 30, zero, zero, stop, np.zeros((2, 2)),
                    np.zeros((30, 2, 2)), np.zeros(30))
xy = jnp.array([[0.02, 0.01], [0.18, 0.28]])
colors = jnp.array([3440., 4630.])
photons = jnp.array([[1.e6, 10.], [8.e5, 16.]])
bad = jnp.zeros((2048, 2048), bool)

@eqx.filter_jit
def expose(train, points, wavelengths, counts, mask):
    x, y = train.cells().regular_axes()
    a, b = points.T[:, :, None]

    def field(nm):
        d = 6.5 * arcsec2rad / (nm * nm2m)
        return d * jnp.sinc(d * (x-a))[:, None] * jnp.sinc(d * (y-b))[:, :, None] + 0j

    return slicer_image(train, field, wavelengths, counts, mask)

images = {}
with ExitStack() as stack:
    files = {n: stack.enter_context(datamodels.open("refs/" + n))
             for n in nirspec_files("G395H").values()}
    for chip in ("NRS1", "NRS2"):
        params, _ = read_nirspec_geometry(files, "G395H", chip)
        g = GratingGeometry(**params)
        train = SlicerTrain.from_calibration(g, relay, sky, (276, 40), (128, 40))
        images[chip] = expose(train, xy, colors, photons, bad)
```

Each array is in science order, row then column. Pass a separate boolean
mask for each chip to mark bad pixels with NaN. To add a disk, append its
sample positions and photon columns. Refine the spatial sampling until
the answer stabilizes. A fixed celestial direction needs the wavelength
dependent sky mapping. Supply complex telescope fields in place of the
sinc product for a measured pupil. Apply calibrated wheel offsets in
radians to the first two entries of `g.angles_rad` before building the train.

For a continuum, multiply spectral rates by elapsed time, throughput and
bin width once. Start at 0.12 nm for 2900 to 5200 nm and check convergence.
Process blocks and sum the images. A full recalculation is expensive.
For fixed fields cache `t = slicer_response(train, train.prepare(data, nm), nm)`
from `coronachrome`. Use `t.add(image, jnp.broadcast_to(counts[:, None],
t.boxes.shape[:2]))` with a vector of counts at that color. Mask last.
Each 51 by 21 patch includes every interfering beam. Wings beyond the
windows are lost. Compare `box=(51, 31)` before trusting faint structure.
