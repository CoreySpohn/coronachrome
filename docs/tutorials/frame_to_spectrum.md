---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# From a frame to a spectrum with its error

A spectrograph with lenslets takes the spectrum of every place in an image at one time. This page
draws a frame of one, finds the spectra in it, and measures the spectrum of a planet with its
errors.

## The spectrograph

An array of small square lenses stands in the focal plane. Each lens, or **lenslet**, collects the
light of its square and makes one small **spot** of it. A prism behind the array moves the spot
along the rows of the detector, by an amount that depends on the wavelength. So the light of one
lenslet becomes a short spectrum.

```{code-cell} ipython3
import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.precision import enable_x64
from optixstuff import FramePlan
from optixstuff.light import FocalField
from optixstuff.spectral import Band

enable_x64()

from coronachrome import (
    LensletSpectrograph,
    RoundSpots,
    SpotPlaces,
    extract_cube,
    lenslet_response,
    viz,
)

camera = LensletSpectrograph(
    Band(600.0, 720.0),
    n_lenslets=11,
    pitch_arcsec=0.011,
    angle_rad=math.atan(1 / 2),
    places=SpotPlaces.straight(
        pitch_px=13.4, dispersion_px=(0.0, 100.0), reference_nm=660.0
    ),
    spots=RoundSpots(sigma_px=0.85, reference_nm=660.0),
)
hardware = Hardware(
    pixel_scale_arcsec=camera.pixel_arcsec, shape=(230, 250), qe=0.9, read_noise_e_rms=3.0
)
detector = IntegratingDetector(hardware, oversample=2)
camera.check_detector(detector.grid)
```

The spots of two neighboring lenslets are 13.4 pixels apart. The array is turned, or the spectrum
of one lenslet would run into the next one on its row. A spot is two pixels wide, and light whose
wavelength is 2 percent longer falls two pixels further on.

## The light that comes in

The light here is a planet with a dip in its spectrum at 665 nm, and an uneven glow around it that
is left of its star. `light` gives both at one wavelength, on the samples at which the spectrograph
wants it.

```{code-cell} ipython3
cells = camera.cells()
x, y = cells.coordinates()
planet_at = 0.012, -0.007


def blob(nm, at, width_arcsec=0.0095):
    """The image of a point, as wide as the wavelength is long, holding one photon."""
    width = width_arcsec * nm / 660
    away = (x - at[0]) ** 2 + (y - at[1]) ** 2
    return jnp.exp(-away / (2 * width**2)) / (2 * jnp.pi * width**2)


def planet_flux(nm):
    """Photons/s/m^2/nm of the planet."""
    return 2e-3 * (1 - 0.6 * jnp.exp(-((nm - 665) ** 2) / (2 * 8**2)))


rng = np.random.default_rng(0)
glow = [(*rng.uniform(-0.05, 0.05, 2), rng.exponential(2.5e-4)) for _ in range(40)]


def light(nm):
    """Independent Gaussian waves, each with a flat phase in this example."""
    points = [(*planet_at, planet_flux(nm)), *glow]
    data = jnp.stack([jnp.sqrt(blob(nm, at)) + 0j for *at, _ in points])
    weights = jnp.stack([flux for *_, flux in points])
    return FocalField(data, weights, 0, cells, 0.24 / cells.step)


figure, ax = plt.subplots()
half = 0.5 * cells.shape[0] * cells.step
picture = ax.imshow(light(660.0).intensity().data, origin="lower", extent=[-half, half] * 2)
figure.colorbar(picture, label="photons / s / m$^2$ / nm / arcsec$^2$")
ax.plot(*planet_at, "wo", mfc="none", ms=22)
ax.set(xlabel="x [arcsec]", ylabel="y [arcsec]", title="The planet is in the circle");
```

## The frame

`camera.disperse` puts the light of one wavelength on the detector. A frame is the sum over the
wavelengths of the band, and `camera.rule` gives as many of them as the spectra need to be smooth.
`gain` is the number of electrons that a flux of one gives: the area of the mirror, times what the
optics and the detector keep, times the time.

```{code-cell} ipython3
plan = FramePlan(frame_time_s=3600.0, n_frames=10)
rule = camera.rule(camera.band)
gain = 25.0 * 0.3 * 0.9 * plan.live_time_s * rule.weights_nm


def on_detector(nm, electrons):
    """The charge that light of one wavelength leaves in the pixels."""
    spots = camera.disperse(light(nm), nm, detector.cells())
    return electrons * detector.gather(spots).data


nodes = jnp.asarray(rule.nodes_nm), jnp.asarray(gain)
charge = jnp.sum(jax.lax.map(lambda node: on_detector(*node), nodes), axis=0)
frame = detector.draw(jax.random.key(0), charge, plan)

figure, axes = plt.subplots(1, 2, figsize=(12, 5))
one_color = on_detector(660.0, 3e6)
viz.plot_traces(camera, one_color, ax=axes[0])
axes[0].set_title("Light of 660 nm alone")
planet_lenslet = 4, 6
viz.plot_traces(camera, frame, lenslets=[planet_lenslet, (2, 3)], nm=[600, 660, 720], ax=axes[1])
axes[1].set(title="The whole band, with noise", xlim=(70, 170), ylim=(60, 130));
```

On the left each lenslet has one spot, as bright as the light in its square. On the right, closer up,
each has a streak. The lines are the **wavelength solution** of two lenslets: where the spectrograph says
that their light falls. The dots are at 600, 660 and 720 nm.

## All spectra at one time

The frame is a sum: each lenslet and each channel of wavelength adds its own small pattern of
pixels, once per unit of flux. `lenslet_response` makes these patterns, with the spectrograph and
the detector themselves. `extract_cube` then finds the fluxes with which the sum fits the frame
best, all lenslets and channels together, each pixel weighted by its noise.

```{code-cell} ipython3
edges_nm = np.geomspace(600.0, 720.0, 10)
edges_nm[[0, -1]] = 600.0, 720.0
response = lenslet_response(camera, detector, rule, gain, plan, edges_nm=edges_nm)

dark = jnp.zeros(frame.shape)
no_marks = np.zeros(frame.shape, np.int32)
first = extract_cube(detector.law(dark, plan, 0), frame, no_marks, response)
```

The noise of a pixel is made by its light, so the weights need the light, which is what is being
measured. **Do not take it from the frame itself.** A pixel that came out low by chance would get a
small noise and too much weight, and all fluxes would come out low. Take it from a smooth model: the
frame that the first cube predicts.

```{code-cell} ipython3
model = response.frame(first.flux)
law = replace(detector.law(model, plan, 0), mean=detector.read_out(dark, plan)[None])
cube = extract_cube(law, frame, no_marks, response)
print("channels, rows and columns of lenslets:", cube.flux.shape)

figure, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, channel in zip(axes, (1, 4, 7)):
    picture = ax.imshow(cube.flux[channel], origin="lower", vmin=0, vmax=6e-4)
    ax.set(title=f"{edges_nm[channel]:.0f} to {edges_nm[channel + 1]:.0f} nm")
    ax.plot(*planet_lenslet[::-1], "wo", mfc="none", ms=16)
figure.colorbar(picture, ax=axes, label="photons / s / m$^2$ / nm");
```

A slice of the cube is an image of the sky in one channel, with a pixel for each lenslet. Lenslet
`[j, i]` is the `i`-th along x and the `j`-th along y, before the array is turned. The planet
fades in the middle channel, where its spectrum has the dip.

```{code-cell} ipython3
viz.plot_spectra(cube, [planet_lenslet, (2, 3)], labels=["on the planet", "beside it"]);
```

## The errors go together

Two channels next to each other share pixels, because a spot is as wide as a channel is long. What
one gets too much, the other gets too little. Their errors are **anticorrelated**, and error bars
do not show it. The cube holds the covariance of the channels of each lenslet.

```{code-cell} ipython3
drawn = viz.plot_channel_covariance(cube.covariance[planet_lenslet], cube.edges_nm)
drawn.ax.set_title("Correlation of the errors");
```

The sum of two neighbors is known better than their error bars say, and a fit that takes the points
as independent gets a wrong error. Use `cube.covariance` in every fit.

## The planet

No lenslet holds the planet alone. Its light is spread over ten of them, together with the glow. To
get its spectrum you need two more things: how its light is shared out over the lenslets, which is
the image of a point at its place, and what the glow is there. With both known, the best spectrum is
the mean over the lenslets, each weighted by its share and its covariance.

```{code-cell} ipython3
def shared_out(light_of, channels=len(edges_nm) - 1):
    """The light on each lenslet in the middle of each channel, (n, n, C)."""
    nm = jnp.asarray((edges_nm[1:] + edges_nm[:-1]) / 2)
    marks = jnp.zeros(cells.shape, jnp.int32)
    on = jax.lax.map(lambda one: camera.collect(light_of(one), marks)[0], nm)
    return np.moveaxis(np.asarray(on), 0, -1)


share = shared_out(lambda nm: blob(nm, planet_at))
known_glow = shared_out(lambda nm: sum(f * blob(nm, at) for *at, f in glow))
left = np.moveaxis(np.asarray(cube.flux), 0, -1) - known_glow
weight = np.linalg.inv(cube.covariance)

information = np.einsum("jic,jicd,jid->cd", share, weight, share)
covariance = np.linalg.inv(information)
flux = covariance @ np.einsum("jic,jicd,jid->c", share, weight, left)
error = np.sqrt(np.diag(covariance))

middle = (edges_nm[1:] + edges_nm[:-1]) / 2
fine = np.linspace(600, 720, 400)
figure, ax = plt.subplots()
ax.plot(fine, planet_flux(fine), color="gray", label="the planet that was put in")
ax.errorbar(middle, flux, error, np.diff(edges_nm) / 2, fmt="o", label="measured")
ax.set(xlabel="wavelength [nm]", ylabel="photons / s / m$^2$ / nm", ylim=(0, None))
ax.legend();
```

This works because the glow is known here exactly. The glow of a real star is known to some percent
only, and then every lenslet is wrong in the same direction. A cube does not hold that error. For
the spectrum of one source take {func}`~coronachrome.measure_spectrum`: it fits the frame itself, and
the errors of the starlight, the dust and the sky are in its result. How much this matters is on the
page about [the source and the cube](../explanation/measurement_covariance).
