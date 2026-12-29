# coronachrome

Model images and spectra from a lenslet array or an image slicer in JAX.

An image slicer cuts the image into strips with narrow mirrors. Each strip goes through its own slit,
and one grating spreads the light of all slits. {class}`~coronachrome.SlicerSpectrograph` follows the
light as waves from the image to the detector. For several chips, use `camera.on(0).disperse` for
one wavelength on the first chip. `band_image` integrates lines or a continuum on all chips. [Fit an image slicer](tutorials/slicer) shows
how to get the slopes of a fit and how to use a computed response again. The page on NIRSpec in
`instrumentarium` shows how to supply the light at the entrance and the calibration.

An array of small lenses in the focal plane takes the light of every place in an image, and a prism
spreads the light of each lens into a short spectrum on the detector. `coronachrome` has

- **the spectrograph**, {class}`~coronachrome.LensletSpectrograph`. It takes a complex
  focal field and sends a density to a detector of `chargedup`, one wavelength at a time, with
  status words and derivatives. It is a clean design, or a real instrument with measured places and
  shapes of its spots;
- **the cube**, {func}`~coronachrome.extract_cube`: the spectrum of every lenslet from one frame, with
  its covariance;
- **the spectrum of one source**, {func}`~coronachrome.measure_spectrum`: straight from the frames, with
  the errors that a drift, a star image, dust and sky leave in it.

Start with [a frame and the spectra in it](tutorials/frame_to_spectrum).

## Where it sits

Scenes come from `skyscapes`, waves from `physicaloptix` or the toys of `optixstuff`, and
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
tutorials/slicer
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
