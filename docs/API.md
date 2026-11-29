# General APIs and assumptions

The complete [generated API reference](API_REFERENCE.md) documents every public
definition and method. The [user manual](USER_MANUAL.md) supplies formulas,
assumptions and the comprehensive workflow tutorial.

`qnoisefit.stats.registry` fits named bounded laws. Use `cdf` and `ppf` for
all registered laws; inspect capabilities before calling `logpdf`. Point
masses are handled explicitly. Failed fits/fallbacks remain in fit records.

`qnoisefit.noise` defines `Channel`, `NoiseLocation`, `execute`, `trajectory`
and `density_channel`. Bit zero is the least significant bit. Channel names
are explicit: `phase_flip` and `phase_damping` are different maps.

`qnoisefit.errors.ERRORS` holds error definitions; scalar fidelity change
and total variation differ from component-wise amplitude error. Declare the
sampling unit before pooling image components or repeated trajectories.

`qnoisefit.applications.images.pipeline.simulate` returns the ideal state,
sampled noisy trajectories and errors from a user-supplied nonnegative 2-D
image with power-of-two pixel count. Column-major flattening preserves the
author's amplitude convention. Global-phase conventions are explicit in the
error module. The HDF5 reader and image validation helpers accept file paths
from the caller; they do not distribute reference archives.

`qnoisefit.calibration.calibrate_score` accepts finite real-valued arrays;
strict `>` or `<` comparison and a held-out calibration split are explicit.
`qnoisefit.scoring.tail.calibrate_upper_tail` supports bounded scores and
conformal/tolerance ranks with `target_rate`; no model is fitted on test data.
Mapping scores through a strictly increasing CDF cannot improve their ranks.

`qnoisefit.scoring.response.ThresholdCrossingModel` estimates conditional
signed changes and crossing probabilities. `RegistryCrossingModel` in
`scoring.registry_response` extends this to all registered noise laws.
They take paired bounded score arrays and explicit thresholds. Sparse cells
borrow the nearest reference-score observations; this is a modeling choice,
not an independence guarantee. Interpolation/extrapolation clips to support.

`scoring.ranking` has reflected KDE, marginal-likelihood and logistic rankers.
Inputs are arbitrary feature matrices and binary labels; no fixed dimensionality
is assumed. Logistic ranking and `scoring.metrics.binary_metrics` use the `ml`
extra. `stats.intervals` provides generic binomial and paired-mean intervals.

Reproducible extension: register a new fit factory, supply normalization/CDF
and inverse checks, serialize the fitted law, freeze comparison data/seeds,
and evaluate against empirical/KDE on held-out observations. Keep application
code in a separate consuming project. No feature-selection module is shipped.
