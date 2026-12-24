# coronachrome

A spectrograph with lenslets for coronagraphs, in JAX: the frames that it takes, and the spectra
that are in them.

An array of small lenses in the focal plane takes the light of every place in an image, and a prism
spreads the light of each lens into a short spectrum on the detector. `coronachrome` has

- **the spectrograph**, {class}`~coronachrome.LensletSpectrograph`. It takes the light of any optic of
  the suite and gives a detector of `chargedup` its charge, one wavelength at a time, with status
  words and with derivatives. It is a clean design, or a real instrument with measured places and
  shapes of its spots;
- **the cube**, {func}`~coronachrome.extract_cube`: the spectrum of every lenslet from one frame, with
  its covariance;
- **the spectrum of one source**, {func}`~coronachrome.measure_spectrum`: straight from the frames, with
  the errors that a drift, a star image, dust and sky leave in it.

Start with [a frame and the spectra in it](tutorials/frame_to_spectrum).

## Where it sits

Scenes come from `skyscapes`, optics from `physicaloptix`, `yippy` or the toys of `optixstuff`, and
detectors from `chargedup`. `coronagraphoto` puts them together: give an instrument of an
observatory `camera=spectrograph`, and its exposures are dispersed.

## Heritage

The design follows [CRISPY](https://github.com/mjrfringes/crispy), the simulator of the spectrograph
for the Roman coronagraph (Rizzo et al. 2017), and the extraction that of CHARIS (Brandt et al.
2017). The files of both can be read: see [the calibration](explanation/calibration).

```{toctree}
:maxdepth: 1
:caption: Tutorial
:hidden:

tutorials/frame_to_spectrum
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/calibration
explanation/measurement_covariance
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
