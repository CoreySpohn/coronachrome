# Fit an image slicer

Start with a calibrated `SlicerSpectrograph`. Its `TraceGeometry` maps the
sky to rectangular slices, the curved exit slits to the grating and rays
to each `Chip`. Its relay, for example `physicaloptix.SlicerRelay`, adds
the fields of the slices coherently. Its `Sampling` sets the diffraction
grids and the size of the moving boxes on the detector.

For a camera with several chips, select one by its zero-based index for
a single detector. For example, give an instrument `camera=camera.on(1)`
to use the second chip. The detector grid must match that chip.

Use `camera.on(1).disperse` for a density at one wavelength or `camera.band_image`
for integrated frames from a known field. For a fit, describe how the
parameters change the camera and the field together. `SlicerFit` uses
this same prescription for images, loss gradients and stored responses.
Enable double precision before building the model.

## Set the image scale

Set `TraceGeometry.image_scale` to a `SlicerScale` with positive,
dimensionless factors in (across, along) order and a source for the pair.
Both default to unity. For example, to use a lab calibration before
building the camera:

```python notest
from dataclasses import replace
from coronachrome import SlicerScale

scale = SlicerScale((1.05, 0.98), source="example bench calibration")
geometry = replace(geometry, image_scale=scale)
```

The camera magnifies both point offsets and diffraction widths about the
rectified origin as it samples the entrance field. Keep the input field
and `sky_to_slicer` offsets in their original units. The amplitude correction
preserves total power before clipping. A finite slit can still lose light.
The scale operation supports either precision. On a sampled Gaussian grid,
float32 coordinates and amplitude agreed with float64 to within three
float32 epsilons of each output peak. The full camera needs float64.

## Connect your optics

Suppose `camera` is your spectrograph and `optics` is a scalar
`physicaloptix.LiveOptics` aligned with its rectified axes. This example
fits a pointing offset and the groove density. Substitute any tree of
real array parameters. Put the fixed calibration in an `eqx.Partial` or
an Equinox module so the fit can see changes to its leaves.

```python notest
import equinox as eqx
import jax.numpy as jnp
import numpy as np
from coronachrome import SlicerFit
from hwoutils.precision import enable_x64

enable_x64()


def point(camera, optics, pointing_arcsec, position_arcsec, nm):
    offset = camera.sky_to_slicer(position_arcsec - pointing_arcsec, nm)
    return optics.slicer_field(offset, nm, camera.cells())


def build(camera, optics, p):
    model = eqx.tree_at(
        lambda c: c.geometry.groove_density_per_nm, camera, p["density_per_nm"]
    )
    return model, eqx.Partial(point, model, optics, p["pointing_arcsec"])


parameters = dict(
    pointing_arcsec=jnp.zeros(2), density_per_nm=camera.geometry.groove_density_per_nm
)
prescription = eqx.Partial(build, camera, optics)
```

The fit calls `prescription(parameters)` to get a camera and a function
of **one** position and wavelength. That function returns a `FocalField`
on `camera.cells()` with one unit-weight wave, optionally paired with
the independently measured power outside the grid. The camera checks
unit power including that loss. Upstream throughput belongs in the
counts. For another telescope replace `point` with your field calculation.
Keep both functions pure. Mutable globals and arrays hidden in closures
cannot be checked for changes.

## Fit the complete frames

The example uses two sources, two discrete wavelengths in nm and an
illustrative upper bound on the differential pupil delay in nm. Supply
your own delay over the range of positions and path changes. Include
the full entrance pupil and source motion with wavelength. Use
`camera.design(delay_nm)` to see the contributions. For a continuum
use `rule = camera.rule(band)`, pass `rule` instead of the array,
omit `lines=True` and form the plan at `rule.nodes_nm`.

```python notest
positions_arcsec = jnp.array([[0.5, 0.0], [-0.5, 0.0]])
nm = np.array([4810.0, 4890.0])
counts = jnp.array([[4000.0, 0.0], [3800.0, 500.0]])
delay_nm = 1e6
plan = camera.plan(nm, delay_nm)
fit = SlicerFit(prescription, parameters, positions_arcsec, delay_nm)
options = dict(lines=True, plan=plan)
frames, budget = fit.image(nm, counts, **options)


def loss(images):
    return sum(
        jnp.sum((image - data) ** 2 / (data + 25.0))
        for image, data in zip(images, observed, strict=True)
    )


(value, frames, budget), (dp, de) = fit.value_and_grad(loss, nm, counts, **options)
```

Here `observed` is a tuple of measured frames in chip order. Each column
of `counts` gives the incident electrons of one source. Include area,
duration, efficiency and bin width once, or the integrated line count.
`dp` follows the parameter tree. `de` follows the counts, including bins
of zero flux. Pass the integrated frames directly as charge to a detector
law to fit its log likelihood.

The loss sees all chips after a single clip at zero. Each optical color
contributes through both the coherent field and the moving projection
onto detector pixels. The reverse pass retains at most five previous
profiles and five pending derivatives per active chip for one source.
Keep the wavelengths, chip plan and sampling fixed. Derivatives are
local to the current discrete pixel assignments. If illumination leaves
the plan or the optical spacing becomes too coarse, rebuild the plan.

## Reuse spectra and try a displacement

```python notest
direction = dict(
    pointing_arcsec=jnp.array([0.0, 0.001]),
    density_per_nm=parameters["density_per_nm"] * 1e-5,
)
response = fit.response(nm, counts, directions=(direction,), **options)
brighter = counts.at[1, 1].multiply(1.2)
updated, losses = fit.image(nm, brighter, response=response, **options)
trial, diagnostics = fit.image(
    nm, brighter, response=response, steps=jnp.array([0.1]), **options
)
print(diagnostics["trial_sigma"])
```

Only the counts and trial coefficients may change. Keep the builder,
optical leaves, parameter values, source positions and order, delay,
wavelength rule and plan fixed. Use a new fit and response for new optics.
`storage="float32"` rounds projected patches only. The default is
float64. `max_bytes` limits stored arrays, excluding work space.

Each direction stores a first derivative and curvature. The prediction
is linear. In each pixel the error estimate adds absolute half-curvatures
times squared coefficients, separately by direction, source and region.
`trial_sigma` is the largest estimate divided by the square root of
the predicted electrons in that pixel, with a one-electron floor.
It omits mixed derivatives, higher orders and changes in box ownership.
Check an accepted step with a fresh image.
