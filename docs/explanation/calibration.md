---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
---

# The calibration of a real instrument

A design has round spots on a square grid. A real spectrograph does not, and three facts about it
have to be measured before its frames can be read: where the spots fall, what they look like, and
how much light each lenslet passes. A {class}`~coronachrome.LensletSpectrograph` has a part for
each of them.

| Part | What it says | In a design | From a calibration |
|---|---|---|---|
| `places` | where the light of a lenslet and a wavelength falls | `SpotPlaces.straight` | `SpotPlaces.from_centroids` |
| `spots` | the shape of a spot | `RoundSpots` | `MeasuredSpots.from_pixels` |
| `share` | the share of its light that a lenslet passes | `1` | a flat field, an array (n, n) |

In `places` and `spots` all lengths on the detector are in pixels, because pixels are what a
calibration measures. The spectrograph itself counts them in arcsec, with `pixel_arcsec` arcsec to
a pixel.

## Where the spots fall

The lenses behind the array distort its image, and the prism bends the spectra. The places are a
polynomial in the place of the lenslet and in the logarithm of the wavelength, added to a square
grid:

$$
\text{place} = R(\text{turn}) \left[ p\,(x, y) + \sum_{kmn} b_{kmn}\, u^k x^m y^n \right] +
\text{shift}, \qquad u = \ln(\lambda / \lambda_0),
$$

with $p$ the pitch in pixels and $(x, y)$ the place of the lenslet in the focal plane, in pitches
from the middle of the array and turned with it by `angle_rad` (`coronachrome.places.lattice`). The
coefficient $b_{kmn}$ is `bend_px[:, k, m, n]`, x first and y second, in pixels. For
straight spectra on a square grid only the terms with $m = n = 0$ are left.

The testbed PISCES of the Roman coronagraph shows how much this matters. Its lenslets lie up to 33
pixels beside a square grid, two and a half times the distance between two lenslets. A polynomial of
third order follows them to 0.03 pixels.

```{code-cell} ipython3
import math

import matplotlib.pyplot as plt
import numpy as np
from hwoutils.precision import enable_x64

enable_x64()

from coronachrome import SpotPlaces
from coronachrome.places import lattice

n, angle = 13, math.atan(1 / 2)
bend = np.zeros((2, 3, 4, 4))
bend[:, 1, 0, 0] = 100.0, 4.0  # spectra along x that climb a little
bend[:, 2, 0, 0] = -30.0, 25.0  # and curve
bend[0, 0, 3, 0] = bend[0, 0, 1, 2] = 0.04  # corners that are pulled outward
bend[1, 0, 0, 3] = bend[1, 0, 2, 1] = 0.04
real = SpotPlaces(13.4, 660.0, bend)
square = SpotPlaces.straight(13.4, (0.0, 100.0), 660.0)
x, y = lattice(n, angle)

figure, ax = plt.subplots(figsize=(6, 6))
for places, color in ((square, "0.6"), (real, "tab:blue")):
    way = np.array([np.stack(places.at(x, y, nm)) for nm in np.linspace(600, 720, 9)])
    ax.plot(way[:, 0].reshape(9, -1), way[:, 1].reshape(9, -1), color=color, lw=1.5)
ax.set(xlabel="column from the axis [pixels]", ylabel="row [pixels]", aspect="equal")
ax.set_title("Spectra of a square array (gray) and of a distorted one");
```

## What the spots look like

A spot is an image of the pupil with spikes from the edges of the square lenslet, and its focus
changes over the detector. {class}`~coronachrome.MeasuredSpots` holds a template for each of some
wavelengths and places, and mixes the nearest ones. Their wavelengths must cover the band of the
spectrograph, or it refuses them, unless there is a single template, which then holds at every
wavelength.

**A detector never shows the spot itself.** It shows the light in its pixels. When the same spot
falls at many places between the pixels, the values together make up the light in a pixel against its
distance from the spot. That is what the measured templates of CHARIS and CRISPY hold.
`MeasuredSpots.from_pixels` takes the pixel out again, because the detector of the simulation puts it
back. Whatever else the detector did, such as charge that spreads, stays in the template. Leave it
out of the hardware that reads the spots, or it counts twice.

## How much light each lenslet passes

A flat field shows every lenslet the same light, so its cube shows the shares: build the
spectrograph with `share=1`, extract the cube of the flat field with its `lenslet_response`, and
divide by the mean. In CHARIS the shares vary by 20 percent, and in PISCES by 8
percent. Average several flat fields: two of PISCES at different wavelengths differ by 6 percent from
lenslet to lenslet, because the templates and the pixels are not known better. The shares are one
number per lenslet and not one per wavelength, because CHARIS found them the same at all wavelengths
of a mode. What the prism and the filter pass at each wavelength belongs to the
gain of the instrument.

A lenslet with a share of zero is dark. Its spectrum may lie beside the detector, as those of the
corners of CRISPY do, and its channels come out as unknown.

## What stays, what moves, and what a fit may free

| Fact | Where it lives | How long it holds |
|---|---|---|
| distortion and dispersion | `places.bend_px` | CHARIS found no change over several cooling cycles |
| shape of the spots | `spots` | the same |
| share of each lenslet | `share` | one mode of the instrument has one |
| shift and turn of all spots | `places.shift_px`, `places.turn_rad` | one night. One flat field of one color gives them |
| angle of the array in the focal plane | `angle_rad` | as long as the array sits in its mount. A star that is moved over the array gives it |

All of them are arrays that a fit can free. Of the spots, these are the templates of
`MeasuredSpots`: `RoundSpots.sigma_px` is a fixed number. Two pairs look the same to a flat field:
`turn_rad` and `angle_rad` both turn the spots, and `shift_px` and the constant of `bend_px` both move them. Hold one
of each pair, or give it a prior.

## What a file has to hold

The software of CHARIS and CRISPY keeps most of this. For CRISPY the parts are:

| Fact | File | Shape and convention |
|---|---|---|
| places | `lamsol.dat` | one row per wavelength in nm: 10 coefficients of $i^m j^l$ for x, 10 for y, with $i$ and $j$ counted from lenslet `n // 2` |
| spots | `hires_psflets_lam*.fits` | (regions in y, regions in x, 42, 42), three samples per pixel, the place of the spot at sample `N // 2` |
| shares | `lenslet_flat.fits` | (108, 108), lenslet `[i, j]`: transpose it |

% Not run: it reads the files of an instrument.
```python notest
import numpy as np
from astropy.io import fits  # pip install astropy
from coronachrome import MeasuredSpots, SpotPlaces
from coronachrome.places import read_lamsol

# Supply waves, the wavelengths in nm of the spot files, and the measured angle in radians.
# The numbers are those of a detector of 1056 columns and 1032 rows, with the axis in its middle.
nm, x_px, y_px = read_lamsol("lamsol.dat", n_lenslets=108, axis_px=(527.5, 515.5))
# 520 and 508 pixels from the axis are 8 pixels inside the edges of that detector.
beside = (abs(x_px) > 520) | (abs(y_px) > 508)  # lenslets that the detector never saw
places = SpotPlaces.from_centroids(
    nm, np.where(beside, np.nan, x_px), np.where(beside, np.nan, y_px), angle_rad=angle
)
files = [f"hires_psflets_lam{int(one)}.fits" for one in waves]
middles = (np.arange(4) + 0.5) / 4 - 0.5  # of the four regions along each axis
spots = MeasuredSpots.from_pixels(
    np.stack([fits.getdata(one) for one in files]),
    step_px=1 / 3,
    wavelengths_nm=waves,
    field_x_px=1056 * middles,
    field_y_px=1032 * middles,
    center=21,
)
share = fits.getdata("lenslet_flat.fits").T  # the file has lenslet [i, j]
```

Read like this, the files of PISCES, which have the form of those of CRISPY, reproduce one of its
own flat fields at 660 nm, with 5,770 spots:
19 percent of the light is left over, summed as absolute differences over the pixels of the spots. The
noise of the pixels makes 5 of these. Round spots with a standard deviation of 1 pixel leave 34 percent. The places agree with the table of centroids that CRISPY keeps to
2e-4 pixels in the median and 5e-3 at most.

Four facts are **not** in these files, and a file of an instrument should state them:

- the pitch of a lenslet on the sky, and the angle of the array in the focal plane;
- where the optical axis lies on the detector, and whether the first pixel counts from 0 or from 1;
- whether a template holds the light in a pixel or the light before it. In CRISPY the measured ones
  hold the first, and the simulated ones the second;
- the wavelengths at which the places were measured and those at which the polynomial was smoothed.

Templates from the wave optics of a lenslet come from `physicaloptix.psflet_pack`.
`MeasuredSpots.from_pack` reads a pack for one place in the field. The templates of a pack for
several places go to `MeasuredSpots.from_pixels`, with their places on the detector.
