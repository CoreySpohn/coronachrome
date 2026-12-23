# Measurement covariance and nuisance marginalization

An IFS measurement is only as good as the error bar attached to it, and the
error bar depends on what the analysis is willing to assume. This page states
what coronachrome's extraction covariance means, why it is optimistic whenever
a residual speckle field is present, and which function accounts for that field
instead of conditioning on it.

## Two faces of the same operator

The forward model is linear, $y = H x$, where $x$ is the spatially sampled
focal-plane cube in channel space and $y$ is the dispersed detector image. That
single operator supports two different questions.

The **reduction** question is: given a detector image, what is the spectrum in
every spaxel? The unknown is a free spectrum per lenslet, the estimator is the
noise-weighted least squares of {func}`~coronachrome.extract_spectra`, and its covariance
is the Gauss-Markov matrix computed by
{func}`~coronachrome.spectrum_covariance`,

$$
R_\text{spec} = \left(H^\top W H\right)^{-1}, \qquad W = \operatorname{diag}(1 / N).
$$

The **characterization** question is: given the detector images, how bright is
the planet at each wavelength? Here the unknown is not a free spectrum per spaxel.
The planet's spatial distribution is known at every wavelength, from the
off-axis PSF at its position, and only its brightness per wavelength is
unknown. The scene is parameterized, not extracted, and the residual speckle
field has a place in the model.

## What $R_\text{spec}$ assumes

$R_\text{spec}$ is the covariance of the extracted spectrum **conditional on a
known residual speckle field**. It propagates detector noise through the
inverse operator and nothing else. In an observation where the speckle field is
uncertain, and it always is, the honest covariance of the same extraction picks
up a second term,

$$
\operatorname{Cov}[\hat{s}] = R_\text{spec} + S \, \Sigma_\nu \, S^\top,
\qquad S = \frac{\partial \hat{s}}{\partial \nu},
$$

where $\nu$ are the coefficients of the residual field in some mode basis and
$\Sigma_\nu$ is their prior covariance. The added term is not diagonal, is
correlated over long wavelength baselines, and is correlated with the planet's
own extraction. Inflating per-wavelength error bars cannot reproduce it.

## The covariance that contains the field

{func}`~coronachrome.measure_spectrum` answers the second question. It fits the
spectrum of one source to the frames, all lenslets and wavelengths at once, with
the covariance of a `priorities.SetLaw`. Whatever that law integrates over, a
drift of the wavefront, a star image that several rolls share or a calibration,
is in the errors, correlations between the channels included. A background that
must stay a coordinate of the result, because other data know it too, goes in
through `shared`. Nothing that is measured may also be integrated over by
the law: the call refuses it, so that it does not count twice.

The response of each exposure comes from the maker of the frames, such as
`source_response` of `coronagraphoto`, with the wavelength rule, the time of the
light, the star and the levels of dust and sky. Those levels are unknowns of the
result unless the call names them in `held`. The caller names the measurement
once, and two measurements of one name cannot be joined.

The result is an `optixstuff` `Spectrum`. A fit of an atmosphere asks it what the
data expect from a model spectrum, with `spectrum.expected` or
`spectrum.likelihood`, and compares neither the values of the model at single
wavelengths nor its band means.

## Precision

{func}`~coronachrome.measure_spectrum` and
{func}`~coronachrome.spectrum_covariance` need double precision. Call
`hwoutils.precision.enable_x64()` before you build the renderer and its inputs.
Otherwise they raise `hwoutils.precision.PrecisionError`.
