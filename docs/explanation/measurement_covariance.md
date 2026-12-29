# The spectrum of one source, or a cube of all

A frame of a spectrograph with lenslets answers two questions, and each has its own function.

**What is the spectrum of every lenslet?** {func}`~coronachrome.extract_cube` answers it. It knows
nothing about what is in the sky. It takes one frame at a time, with a law whose pixels are
independent, such as `detector.law` of `chargedup`. It refuses a law of several frames, and one
with unknowns that the pixels share. This is what an instrument team delivers, and what you want
for a first look, for a disk, or when you do not know where a planet is.

**What is the spectrum of this planet?** {func}`~coronachrome.measure_spectrum` answers it. It needs to
know where the planet is and what the image of a point looks like. It fits the frames themselves, with
one free flux in each channel.

This page says what the cube holds, what it does not hold, and what you lose on the way over it.

## The cube and its errors

The frame is linear in the light: $y = H z + \text{noise}$, with $z$ the flux in each channel of each
lenslet, and $H$ the pattern of pixels that one unit of it makes. The cube is the $z$ that fits best,

$$
\hat z = \left(H^\top W H\right)^{-1} H^\top W y, \qquad
\operatorname{Cov}[\hat z] = \left(H^\top W H\right)^{-1},
$$

with $W$ one over the variance of each pixel. All lenslets are in one fit. So the light that a
spectrum gets from its neighbors is separated from its own, and what this costs is in the errors.

`cube.covariance[j, i]` is the covariance of the channels of one lenslet, with its neighbors free and
the lenslets beyond them held fixed. It differs from the block of this matrix by the fourth power of
the overlap $r$ of two spectra (see below). Over 200 simulated frames of a crowded array the scatter
agrees with it, for a bright lenslet, a dim one, and a dim one beside a bright one.

## When two spectra cannot be told apart

Two spectra side by side share pixels. Let $r$ be the overlap of their spots: the sum of their product
over the pixels, divided by that of a spot with itself. Under even noise the error of each spectrum is
$1 / \sqrt{1 - r^2}$ times what it would be alone. For round spots with a standard deviation of $\sigma$
at a distance $d$, $r = \exp(-d^2 / 4 \sigma^2)$. For spots that are 2 pixels wide at half of their
height, to which the pixels add a little width:

| Distance in pixels | 6 | 3 | 2.2 | 1.5 | 1 | 0.5 |
|---|---|---|---|---|---|---|
| Error over the error alone | 1.00 | 1.002 | 1.03 | 1.15 | 1.5 | 2.6 |

At a distance of zero the two are one spectrum, and no frame tells them apart. A
{class}`~coronachrome.LensletSpectrograph` refuses a design in which two spectra come closer than the
width of a spot. `cube.loss` gives this ratio for every channel, with all neighbors at one time. A
channel that no pixel holds, such as one on a bad column, is marked in `cube.status`. Its flux is NaN
and its variance infinite.

## What the way over the cube costs

One planet was measured in 1,000 simulated frames in both ways. The numbers are the scatter of a
channel over that of `measure_spectrum`, in the median of nine channels. The planet has a width of
two lenslets, and its brightest lenslet gets a fifth of its light.

| What makes the noise | S/N in a channel | Cube, best weights | Cube, sum of 12 lenslets | Cube, brightest lenslet |
|---|---|---|---|---|
| read noise | 3.5 | 1.00 | 1.15 | 1.8 |
| an even sky and photons | 7 | 1.00 | 1.09 | 1.9 |
| read noise, spectra 2.2 pixels apart and not 6 | 3.4 | 1.02 | 1.15 | 1.8 |
| starlight as bright as the planet, known to 10 percent | 7 | 1.4 | 2.3 | 2.0 |
| the same | 40 | 5.9 | 11 | 3.4 |

**Where each pixel has its own noise and nothing else is unknown, the cube loses nothing.** The best
weights are the shares of the planet's light in each lenslet and the covariance of the cube, as in the
[tutorial](../tutorials/frame_to_spectrum). A plain sum over the lenslets costs 9 to 15 percent, and
the brightest lenslet alone costs a factor of two.

**Where the lenslets share an error, the cube loses a lot, and its errors do not say so.** Starlight
that is 10 percent brighter than believed is so in all lenslets. `measure_spectrum` has this in its
law. It tells the starlight from the planet by its pattern, and what it cannot tell apart is in the
errors. The cube does not know of it. In the last two rows the real scatter of a channel is 1.4 and 6
times what the cube quotes, and that of the mean over all channels 5 and 13 times.

So take the cube to look, and `measure_spectrum` to measure. Whoever starts from a cube has to fit the
starlight and the planet to it together, and needs a model for what the starlight does.

## What `measure_spectrum` puts into the errors

It fits the spectrum of one source to the frames, all lenslets and wavelengths at once, with
the covariance of a `priorities.SetLaw`. A law gives the mean and the noise of
every pixel, and unknowns that the pixels share, each with a spread. The law
integrates over these: their spread is in the covariance of the pixels.
Whatever that law integrates over, a drift of the wavefront, a star image that
several rolls of the telescope share or a calibration, is in the errors,
correlations between the channels included. A background that
must stay a coordinate of the result, because other data know it too, goes in
through `shared`. Nothing that is measured may also be integrated over by
the law: the call refuses it, so that it does not count twice.

The law and the responses come from the maker of the frames, such as
`coronagraphoto`, which is not installed with `coronachrome`. There the law is
`joint.pixels` of `joint = law(sky, observatory, exposures)`, and
`joint.ordered(frames)` gives the data and their status words in its order.
`source_response` of `coronagraphoto.observation` gives one response per
exposure, in the same order, with the wavelength rule, the time of the
light, the star and the levels of dust and sky. Those levels are unknowns of the
result unless the call names them in `held`. The caller names the measurement
once, and two measurements of one name cannot be joined.

The result is an `optixstuff` `Spectrum`. A fit of an atmosphere asks it what the
data expect from a model spectrum, with `spectrum.expected` or
`spectrum.likelihood`, and compares neither the values of the model at single
wavelengths nor its band means.

## A detector that counts photons

The planet spreads over some thirty pixels of a spectrograph, so each holds a hundredth
of an electron or less in a frame, and a camera that adds a read noise to every frame drowns it. In
the case below ten hours of an Earth twin give all nine channels together a signal to noise
ratio of 0.8 with a read noise of 3 electrons, 7 with 0.3, and 16 where frames are counted.
But two electrons in one frame count once, so the record of a counting detector bends: the
brighter a pixel, the less one more electron adds.

Nothing in the call changes. `source_response` gives the slope of the counts at the light of
the sky that it is made from, and the law of the visit takes its mean and its noise at the
same light. The measurement is then a line about that sky, and right near it:

| Sky of the law and the response | Brightest pixel, electrons in a frame | Spectrum over truth | Real over quoted error |
|---|---|---|---|
| the true one | 0.01 (an Earth twin) | 0.98 to 1.02 | 0.97 to 1.02 |
| the true one | 0.4 | 1.00 | 0.97 to 1.02 |
| without the planet | 0.01 | 0.98 to 1.02 | 1.3 to 1.4 |
| without the planet | 0.4 | 0.90 to 0.93 | 4.2 to 4.3 |
| with the spectrum that this gave in the same visit | 0.4 | 0.99 to 1.01 | 1.04 |

The rows are 800 simulated visits of ten hours each in frames of 100 s, with nine channels
at a resolving power of 140 around 620 nm behind a mirror of 7.2 m and one zodi of dust, a design
other than that of the tutorial. The last column is uncertain by 0.03. The last row is 14
visits, each with its own spectrum in its sky, over all channels and uncertain by 0.06. Its third column is that of the bright
channels, as in the second and the fourth row. So put the spectrum that was found into the sky,
and measure once more until it stays. The errors are too small without the planet for any
detector, because its own photons are missing in the noise.

A cube of such a detector needs the same: give `lenslet_response` the charge of the frame as
`held`, on `detector.charge_grid`, and the response holds near that charge.

## Precision

The spectrograph, `lenslet_response`, `extract_cube` and `measure_spectrum` need double precision.
Call `hwoutils.precision.enable_x64()` before you build the spectrograph, or they raise
`hwoutils.precision.PrecisionError`.
