# QNoiseFit 0.3.0 User Manual

Ola Al-Ta'ani | Version 0.3.0

This manual takes you from a pair of ideal and noisy outputs to a fitted error
distribution and an assessment of how well it describes new observations.
Start with the installation instructions and tutorial in sections 3 and 4.
Later sections explain the model families, diagnostics and assumptions in detail.
For function signatures, parameters, return values and exceptions, use the
[API reference](API_REFERENCE.md). The included example checks that the software
behaves as expected; it does not establish that one model predicts better than
another in general.

Contents: 1 Purpose; 2 Concepts; 3 Installation; 4 Tutorial; 5 Model families;
6 Errors; 7 Channels; 8 Diagnostics; 9 Strength models; 10 Scoring; 11 CLI;
12 Reproducibility; 13 Limitations; 14 Troubleshooting; 15 Citation; 16 References.

## 1. Purpose and scope

QNoiseFit helps you model quantum-noise errors whose values lie in [0, 1].
You choose what the error measures. The toolkit then provides separate tools
for noise execution, error calculation, distribution fitting, diagnostics and
optional score calibration. You can use them with your own model, dataset and
workflow, without adopting a particular quantum SDK. Amplitude-encoded images
provide a worked application of these tools.

The model registry brings together eight continuous parametric families and
two nonparametric baselines. It provides a common way to fit a law, evaluate
its cumulative distribution function (CDF), obtain quantiles, and inspect its
support, parameter count and available capabilities. Some capabilities depend
on the model: an empirical law, for example, has no continuous density.
Always check the returned fit status. If the sample cannot support the requested
family, the toolkit may return an explicitly labeled empirical fallback.

You can use QNoiseFit to compare error distributions, examine tail quantiles,
study how sample size affects a fit, or estimate distributions between observed
noise strengths. In each case, keep calibration observations separate from
held-out observations used for evaluation, and state what counts as one
independent observation.

## 2. Core concepts

Choose an error with a physical or mathematical bound before you inspect
held-out results. Dividing by the largest value in a test set would make the
definition depend on those results. Record the meaning and units of the original
outputs in the run metadata so that the error remains interpretable.

Analytic density execution applies the channel to a density matrix and returns
the mixed output, up to floating-point precision. That mixed state generally
cannot be represented by a single amplitude vector. In particular, taking
square roots of the diagonal does not recover noisy amplitudes.

Trajectory execution follows one sampled Kraus branch at each affected qubit
and renormalizes the resulting pure state. Repeating this process gives samples
for the chosen channel unravelling. Coordinates from the same trajectory are
dependent. Also, a different Kraus unravelling can produce a different
amplitude-error distribution even when it represents the same mixed-state channel.

Finite-shot execution draws measurement outcomes from the returned Born
probabilities. With density execution, these probabilities describe the full
channel output. With trajectory execution, they describe only that sampled
trajectory. Keep this distinction in mind when choosing an experiment, and use
independent seeds for channel sampling and measurement shots.

`noise.NoiseLocation(after_operation=k)` inserts the channel after k ideal
unitary operations. Zero means immediately after state preparation. The
location must not exceed the number of supplied operations. Channels act on
all wires unless an explicit unique wire sequence is supplied. Qubit zero is
the least significant bit. Dense analytic execution is limited to dimension
256 (eight qubits); trajectories can handle larger statevectors, subject to RAM.

## 3. Installation

The package declares Python 3.10 through 3.14 support and requires NumPy,
SciPy, pandas and Matplotlib. The reported acceptance tests used Windows 11
with Python 3.12; they do not establish compatibility on every declared platform.
No MATLAB runtime or quantum SDK is required. Installing dependencies may need
an internet connection; the example generates its own data and runs locally.

To install from a source checkout or unpacked source distribution, open a
terminal in its root directory and run:

```sh
python -m venv .venv
# Activate the environment using the command for your operating system.
python -m pip install .
python -m qnoisefit models
```

If you already have the wheel file, install it with:

```sh
python -m pip install ./qnoisefit-0.3.0-py3-none-any.whl
```

For development use `python -m pip install -e ".[dev,ml,matlab]"`.
The `ml` extra supplies scikit-learn for logistic controls and binary metrics.
The `matlab` extra supplies h5py for caller-owned v7.3 reference archives.
The `docs` extra supplies ReportLab and pypdf for rebuilding this manual.
Development extras are not needed to run the comprehensive example.

The wheel is enough to use the package in your own code. Choose the source
distribution (sdist) if you also want the tests, manual, API reference, example
inputs, expected outputs and build tools. You will need those files to reproduce
the comprehensive test run.

## 4. Step-by-step workflow tutorial

Here we encode a gradient image, apply amplitude damping, fit Beta to calibration
errors and check its q99 on held-out errors. Each sample uses one uniformly chosen
coordinate from an independent trajectory, so dependent coordinates are not
counted as separate experiments. The final calls demonstrate analytic and
finite-shot density execution.

```python
import numpy as np
from qnoisefit.applications.images.pipeline import amplitude_encode
from qnoisefit.noise import Channel, trajectory, execute
from qnoisefit.errors import phase_aligned_amplitude_stable
from qnoisefit.stats import registry
from qnoisefit.stats.tails import TailReference

yy, xx = np.mgrid[:16, :16]
image = (xx + yy) / 30.0
ideal = amplitude_encode(image)
channel = Channel("amplitude_damping", 0.12)
rng = np.random.default_rng(420)
states = np.stack([trajectory(ideal, channel, rng=rng)
                   for _ in range(180)])
errors = phase_aligned_amplitude_stable(
    np.broadcast_to(ideal, states.shape), states)
coordinates = np.random.default_rng(421).integers(256, size=180)
sample = errors[np.arange(180), coordinates]
sample[sample <= 1e-14] = 0.0  # Explicit numerical-zero convention.
calibration, held_out = sample[:60], sample[60:]
law = registry.fit("beta", calibration)
print(law.status, law.capabilities)
bound = float(law.ppf(0.99))
print(bound, TailReference.build(held_out).metrics(bound))

analytic = execute(ideal, channel=channel, representation="density")
measured = execute(ideal, channel=channel, representation="density",
                   shots=4096, shot_seed=422)
```

`amplitude_encode` implements column-major encoding:

```text
psi = vec_F(image) / ||vec_F(image)||_2
```

Supply a finite, nonnegative 2-D image with a power-of-two pixel count and a
nonzero norm. Resize the image or convert it to grayscale before encoding, if
needed. The numerical-zero convention in this example is chosen explicitly by
the calling code; it is not a default imposed by the fitter.

For the complete example, from the source root run:

```sh
python examples/test_run/run.py
```

This command checks the stored SHA-256 hashes, regenerates the inputs, runs the
workflow and compares the numerical results with the expected outputs. It then
prints PASS or FAIL, the runtime and the machine details.
It verifies 220 fits (four synthetic laws plus 18 image/channel/strength
conditions, each with ten models), ten predictions at a withheld intermediate
strength, and one finite-shot example. The recorded local reference run took
29.23 seconds on the Windows/Intel machine recorded in
`examples/test_run/expected/provenance.json`; runtime is not a portable guarantee.
The target budget is five minutes. No reference data is changed by verification.

Add `--output ../qnoisefit-test-output` if you want to inspect the newly generated
files. Reserve `--write-reference` for an intentional update to the expected
results, and review the manifest and comparison tests as part of that update.

## 5. Reference for the ten registered families

All continuous formulas below apply to 0 < x < 1. CDFs extend as zero below
zero and one above one. Boundary density limits can be infinite without a
boundary atom. For parametric formulas, the implementing methods are
`stats.distributions.BoundedDistribution.pdf`, `.logpdf`, `.cdf` and `.ppf`.
Beta and RMK delegate to `stats.models.BoundedModel` methods of the same names.
The tests independently integrate the printed densities and compare them with
the code's CDF and inverse-CDF evaluations.

### 5.1 Beta (`beta`)

The Beta density and parameterization are defined in Johnson, Kotz and
Balakrishnan [R1], in the chapter "Beta Distributions".

Parameters alpha > 0, beta > 0; two continuous parameters. B is the Euler beta
function and I_x is the regularized incomplete beta function.

```text
f(x) = x^(alpha-1) (1-x)^(beta-1) / B(alpha,beta)
F(x) = I_x(alpha,beta)
```

`stats.models.fit_model` uses four Nelder-Mead starts in log parameters and
fixed [0,1] support. It rejects invalid candidates and reports convergence.
It does not estimate location or scale parameters. Retain its boundary audit.

### 5.2 Reflected modified Kumaraswamy (`rmk`)

Sagrillo, Guerra and Bayer [R4] introduce both MK and reflected MK (RMK).
Their RMK CDF, Eq. (4), is the formula below with alpha=a and beta=b.
RMK is the published reflection X = 1 - Y of their MK variable Y, so
F_RMK(x) = 1 - F_MK(1-x).

Parameters a > 0 and b > 0; two continuous parameters.

```text
t = exp(-a*x/(1-x))
f(x) = a*b*t*(1-t)^(b-1)/(1-x)^2
F(x) = (1-t)^b
```

`stats.models.fit_model` profiles b analytically, with
`b(a) = -1 / mean(log(1-exp(-a*x/(1-x))))`, then minimizes over log(a).
Four bounded search intervals cover [-25,35]; an optimum at the outer search
boundary is rejected. Log differences use `stats.models.log1mexp`.

### 5.3 Ola (`ola`)

Al-Ta'ani and Gharaibeh [R14] define Ola on (0, infinity) as a mixture of
Exp(beta), Gamma(4,beta) and Gamma(8,beta), using beta as the common rate.
Their Eq. (1) gives its density and Eq. (2) its CDF. QNoiseFit's `ola` is
the bounded transformation X = Z/(1+Z), where Z follows that Ola law.
Thus z = x/(1-x) and dz/dx = 1/(1-x)^2. The density below includes this
Jacobian; its CDF is the paper's CDF evaluated at z, expressed through the
equivalent gamma mixture.

One positive rate beta. Define D = beta^7 + 6*beta^4 + 5040.
P(k,t) is the regularized lower incomplete gamma function.

```text
f(x) = beta^8*(1+z^3+z^7)*exp(-beta*z) / (D*(1-x)^2)
(w1,w4,w8) = (beta^7, 6*beta^4, 5040)/D
F(x) = w1*P(1,beta*z) + w4*P(4,beta*z) + w8*P(8,beta*z)
```

`stats.distributions.ola_weights` implements the weights using log-sum-exp.
`stats.distributions.fit_distribution` uses the paper's Section 10 likelihood
equation with z in place of x. The transformation's Jacobian is independent
of beta, so it does not change the score. Written per observation, the score
equation and its equivalent log-rate form are:

```text
8/beta - (7*beta^6 + 24*beta^3)/D - mean(z) = 0
w1 + 4*w4 + 8*w8 - beta*mean(z) = 0
```

`fit_distribution` solves the latter. The rate is bracketed between
`1/mean(z)` and `8/mean(z)`. This avoids a fixed linear-rate search cap.
The PPF uses scalar root finding on the equivalent gamma-mixture CDF.

### 5.4 Power (`power`)

This is the common Beta(alpha, 1) and Kumaraswamy(alpha, 1) special case
discussed by Jones [R13].

One positive shape alpha.

```text
f(x) = alpha*x^(alpha-1)
F(x) = x^alpha
alpha_hat = -1/mean(log(x))
```

`fit_distribution` implements the closed-form MLE. This family has limited
shape flexibility and should be compared with a nonparametric baseline.

### 5.5 Topp-Leone (`topp_leone`)

The family originates with Topp and Leone [R2].

One positive shape alpha.

```text
f(x) = 2*alpha*(1-x)*[x*(2-x)]^(alpha-1)
F(x) = [x*(2-x)]^alpha
alpha_hat = -1/mean(log(x) + log(2-x))
```

The estimator is the closed-form MLE in `fit_distribution`.

### 5.6 Kumaraswamy (`kumaraswamy`)

The original bounded family is due to Kumaraswamy [R3]; see also Jones [R13].

Positive shapes a and b; two continuous parameters.

```text
f(x) = a*b*x^(a-1)*(1-x^a)^(b-1)
F(x) = 1-(1-x^a)^b
b(a) = -1/mean(log(1-x^a))
```

`fit_distribution` profiles b and searches log(a) across four intervals
covering [-25,35]. A boundary optimum or failed fit is not silently accepted.

### 5.7 Modified Kumaraswamy (`mk`)

Sagrillo, Guerra and Bayer [R4] define Y = 1/(1-log(U)), with U following
the Kumaraswamy law. Their Eq. (2) is `F(y)=1-(1-exp(alpha-alpha/y))^beta`.
Since `alpha-alpha/y = -alpha*(1-y)/y`, setting alpha=a and beta=b gives
exactly `F(x)=1-(1-exp(-a*(1-x)/x))^b`, as implemented below.

Positive a and b; two continuous parameters. This is the unreflected family,
so it must not be substituted for RMK merely by changing the name.

```text
t = exp(-a*(1-x)/x)
f(x) = a*b*t*(1-t)^(b-1)/x^2
F(x) = 1-(1-t)^b
b(a) = -1/mean(log(1-t))
```

`fit_distribution` searches five log(a) intervals covering [-40,35]. The
extra interval accommodates small MK rates. Profile failures are recorded.

### 5.8 Logit-normal (`logit_normal`)

This is the univariate logistic-normal construction of Aitchison and Shen [R5].

Location mu is any real number; scale sigma > 0. Phi is the standard normal CDF.

```text
z = log(x/(1-x))
f(x) = exp(-0.5*((z-mu)/sigma)^2) / (sigma*sqrt(2*pi)*x*(1-x))
F(x) = Phi((z-mu)/sigma)
mu_hat = mean(z); sigma_hat = std(z, ddof=0)
```

`fit_distribution` implements normal MLE on the logit observations. It is
not a Gaussian fit to the original bounded x values.

### 5.9 Empirical (`empirical`)

The inverted empirical CDF quantile is Definition 1 of Hyndman and Fan [R6].
For 0 < q <= 1 it selects the order statistic x_(ceil(n*q)), with ties retained.
This matches NumPy's inverted_cdf method; the q=0 convention below is explicit.
An empirical q99 estimate alone is not a tolerance guarantee.

There are no continuous shape parameters and no Lebesgue density. Each distinct
sample value has probability equal to its multiplicity divided by n.
`stats.baselines.MagnitudeLaw.cdf` and `.ppf` implement:

```text
F_n(x) = count(y_i <= x)/n
Q_n(q) = inf{x : F_n(x) >= q}
```

The endpoint convention for q=0 returns the sample minimum. The PPF uses
NumPy's `inverted_cdf` order-statistic method, not linear interpolation.
`stats.registry.RegisteredLaw.logmass` returns the log probability at a sample
atom. `.logpdf` raises `UnsupportedCapability`. Do not invent a density or
compare empirical discrete likelihoods with continuous AIC/BIC.

### 5.10 Reflected grid KDE (`kde`)

Kernel estimation, bandwidth selection and boundary treatment are covered by
Silverman [R7]. The grid discretization and endpoint mixture specified below
are QNoiseFit implementation choices, not a claim to reproduce an exact
continuous estimator from that reference.

This baseline is a numerical histogram-smoothed Gaussian KDE, not an exact
continuous sum of Gaussian kernels. `MagnitudeLaw.fit` separates endpoints,
chooses bandwidth from the interior sample and smooths 4,096 histogram bins.

```text
s = min(sample_std, IQR/1.349) when IQR > 0; otherwise sample_std
h0 = max(0.9*s*n_interior^(-1/5), 1e-10)
L = min(1, max(interior) + 8*h0)
bin_width = L/4096; h = max(h0, bin_width)
```

The discrete Gaussian filter uses reflected boundaries and truncation at eight
bandwidths. Normalized smoothed bin masses define a piecewise-linear CDF on
[0,L]. `MagnitudeLaw.cdf` linearly interpolates that CDF. Its PPF inversely
interpolates the stored CDF. `RegisteredLaw.logpdf` returns the logarithm of
the constant within-bin density `mass_j/bin_width`. This exact grid density
integrates to one before endpoint mixing. The score-ranking KDE in section 10
uses a different full-support grid and a small uniform mixture; do not conflate
the two implementations.

### 5.11 Endpoint atoms and shared fallback rules

`stats.api.NoiseModel.fit` and `MagnitudeLaw.fit` estimate endpoint masses
`p0 = count(x=0)/n` and `p1 = count(x=1)/n`; the interior weight is
`w = 1-p0-p1`. `NoiseModel.cdf` / `MagnitudeLaw.cdf` implement, for 0 <= x < 1,
`F(x) = p0 + w*F_cont(x)`. At one the right CDF is one; the left limit is
`1-p1`. `RegisteredLaw.logpdf` implements `log(w)+log(f_cont(x))` in the
interior, while `.logmass` handles atoms. The mixed likelihood chooses the
appropriate measure for each observation. An interior density integrates to w,
not one, if endpoint atoms are present; total mass including atoms is one.

The low-level continuous fitter has explicit clip/reject policies. The registry
first separates exact endpoint atoms and clips only continuous fitting values
at epsilon=1e-12. It falls back to an empirical law when there are fewer than
eight observations or interior observations, near-constant samples (range below
1e-14), or an expected optimization failure. Status strings distinguish the
small/constant, boundary and failed-fit cases. The requested family identifier
can therefore differ from the effective estimator kind. Always report both.

Continuous `BoundedDistribution.n_params` counts shape/location/scale parameters.
`RegisteredLaw.n_params` additionally counts two endpoint-mixture weights even
when a fitted weight is zero. Empirical and KDE return None. Information criteria
are descriptive when observations are dependent or fitted weights are on a boundary.

## 6. Error definitions

`errors.phase_aligned_amplitude` implements, for normalized pure states a,b:

```text
phi = arg(sum_j conjugate(a_j)*b_j)
e_j = abs(exp(-i*phi)*b_j - a_j)/2
```

At exactly zero overlap it retains the input phase. Near-zero overlap can make
the result phase-sensitive. `errors.phase_aligned_amplitude_stable` uses the
same formula above its overlap tolerance (default 1e-12). At/below it, each state
is independently rotated so its first component within a relative 1e-12 of the
maximum magnitude is real nonnegative; errors are half the componentwise
absolute difference of these canonical states. This extension has registry key
`phase_aligned_amplitude_stable_v1`; record that version explicitly.

`errors.fidelity_change` takes already computed real fidelities, not states:

```text
e = abs(F_noisy - F_ideal)
```

For a pure target psi and density rho, the example's `workflow` computes
`F = real(conjugate(psi) @ rho @ psi)`, clips floating-point roundoff to [0,1],
then calls `fidelity_change`. Mixed-state amplitude errors are never fabricated.

`errors.total_variation` requires normalized real nonnegative probability vectors:

```text
e = 0.5*sum_j abs(p_j - q_j)
```

`stats.api.absolute_errors` is a general paired-output helper:

```text
e = abs(observed - reference)/bound
```

The bound must be positive and fixed independently. Invalid outputs exceeding
the declared bound are rejected. These functions return values on [0,1].
Register an additional error using `errors.register_error`; specify scalar or
component output and supply matching finite ideal/noisy inputs.

## 7. Noise channels and Kraus operators

The operator-sum representation and standard channel forms are described by
Nielsen and Chuang [R12], chapter 8. Kraus representations are not unique.
`noise.Channel.kraus` uses the explicit probability conventions below; in
particular, depolarizing p is total nonidentity Pauli probability, rather than
the coefficient of mixing with the maximally mixed state. No convention is
changed by this citation.

`noise.Channel.kraus` implements the following one-qubit operators for
0 <= p <= 1. I, X, Y, Z are the identity and Pauli matrices.
`noise.density_channel` applies `rho' = sum_k K_k*rho*K_k^H` on each selected
wire. Every listed set satisfies `sum_k K_k^H*K_k = I`, checked numerically at
interior strengths and both endpoints in `tests/test_manual_formulas.py`.

Amplitude damping (`amplitude_damping`):

```text
K0 = [[1, 0], [0, sqrt(1-p)]]
K1 = [[0, sqrt(p)], [0, 0]]
```

Phase damping (`phase_damping`):

```text
K0 = [[1, 0], [0, sqrt(1-p)]]
K1 = [[0, 0], [0, sqrt(p)]]
```

Phase flip (`phase_flip`):

```text
K0 = sqrt(1-p)*I; K1 = sqrt(p)*Z
```

Depolarizing (`depolarizing`), using total Pauli-error probability p:

```text
K0 = sqrt(1-p)*I
K1 = sqrt(p/3)*X; K2 = sqrt(p/3)*Y; K3 = sqrt(p/3)*Z
```

When comparing with another simulator, check how it defines depolarizing p:
its value may refer to replacement by the maximally mixed state instead.
Also distinguish phase damping from phase flip. The legacy image alias PD means
phase_flip; new examples use the full channel names and include phase_damping.

`noise.trajectory` chooses branch k with probability `||K_k*psi||^2` and returns
`K_k*psi/||K_k*psi||`; branch normalization is state-dependent for damping.
`noise.sample_probabilities` draws counts with `Multinomial(shots,p)` and returns
frequencies `counts/shots`. There is no hardware backend in this release.

## 8. Diagnostics and their interpretation

### 8.1 Wasserstein distance, W1

`stats.diagnostics.w1_distance` and `CDFReference.w1` compute an approximation to:

```text
W1(F,G) = integral_0^1 abs(F(x)-G(x)) dx
```

Here G is the empirical CDF of the held-out sample. A smaller W1 means a closer
overall fit, but a small value can still hide an important error in a rare tail.
The numerical integration combines uniform, logarithmic boundary and
sample-quantile grids. Keep the grid settings fixed when comparing methods,
because refinement affects the approximation.

### 8.2 Coverage, bound size and pinball loss

For a fitted q99 bound b and held-out observations y, `stats.tails.TailReference.metrics`
computes these formulas (q=0.99 by default):

```text
coverage(b) = mean(y_i <= b)
pinball_q(b) = mean((q - indicator(y_i < b))*(y_i-b))
undercoverage = max(q - coverage(b), 0)
excess_bound = b - held_out_inverse_CDF(q)
```

Ties have zero pinball residual. `examples/test_run/run.py:diagnostic_row`
also computes `bound_q99_ratio = b/held_out_inverse_CDF(0.99)`, recording null
when the denominator is zero. Ratios above one indicate overestimation.
The comprehensive example consistently uses the generalized-inverse held-out
quantile. Analyses that use linear interpolation for the held-out quantile must
say so, and should not be compared as though the two definitions were identical.

Read coverage together with bound size and pinball loss. A bound of one covers
every observation on [0,1], so high coverage alone says little about how accurately
a model estimates the tail. An estimated q99 also does not, by itself, provide
a population tolerance guarantee.

### 8.3 Reliability across calibration repetitions

Reliability means the fraction of independently fitted bounds whose population
coverage reaches the target. With a finite held-out reference, the observable
estimate is `mean(held_out_coverage_r >= target)` (implemented with `numpy.mean`);
it is subject to held-out sampling error. This is different from averaging
coverage over repetitions. `stats.intervals.wilson_interval(successes,total)`
provides a binomial interval when those success indicators are independent.
For proportion p_hat, sample size n and normal quantile z, it computes:

```text
center = (p_hat + z^2/(2*n))/(1 + z^2/n)
half = z*sqrt(p_hat*(1-p_hat)/n + z^2/(4*n^2))/(1 + z^2/n)
```

Shared held-out groups can induce dependence; ordinary Wilson intervals then
do not account for all uncertainty. Use an appropriate hierarchical design.
There is no dedicated population-reliability estimator that bypasses this issue.

### 8.4 Prediction bounds and tolerance bounds

`stats.prediction_bounds.prediction_upper` uses rank
`k = ceil((n+1)*coverage)` and returns the kth order statistic, or the known
upper support one if k > n. Its exchangeability guarantee is marginal over
calibration samples and one future observation.

`stats.tails.tolerance_order` chooses the smallest k satisfying
`P(Binomial(n,content) <= k-1) >= confidence`. `tolerance_upper` returns that
order statistic, or support one when no sample order suffices. This is a
population-content statement under IID sampling, conservative with atoms.
At content 0.99 and confidence 0.95, even the maximum needs at least 299 IID
observations; ten observations cannot provide a useful distribution-free 99/95
upper tolerance bound below the known support. These meanings must not be mixed.

### 8.5 Bootstrap intervals and paired comparisons

`stats.resampling.bootstrap_ci` resamples whole groups with replacement,
evaluates a statistic and takes percentile endpoints at `(1-confidence)/2`
and `(1+confidence)/2`. It requires at least two groups and 20 repetitions.
The user supplies the independent sampling unit. Unequal groups are pooled,
so the scalar statistic weights their component counts unless otherwise defined.

`bootstrap_refit` refits each replicate and describes calibration uncertainty.
`bootstrap_diagnostics` holds the fitted model fixed and resamples held-out
groups: it describes test uncertainty conditional on that fit.
`TailReference.coverage_intervals` gives pointwise 95% group-bootstrap coverage
intervals. `stats.tails.mean_interval` bootstraps independent repeat means.

`stats.intervals.paired_mean_interval` implements the paired Student-t interval:
`mean(d) +/- t_(0.975,n-1)*std(d,ddof=1)/sqrt(n)`, with d=treatment-control.
Lower loss is better, so an interval entirely below zero supports improvement.
These are pointwise intervals unless a separate multiplicity correction is used.
The example uses only a few dozen bootstrap replicates to exercise the code.
That is too few to establish the numerical precision of the interval endpoints.

### 8.6 Other diagnostic outputs

`stats.diagnostics.fit_diagnostics` bins observations and implements:

```text
KL = sum_j empirical_j*log(empirical_j/model_j)
MAE = mean_j abs(empirical_j-model_j)
AIC = -2*log_likelihood + 2*k
BIC = -2*log_likelihood + k*log(n)
```

A bin with observed mass but zero model mass makes KL infinite; the result
records an explicit status. These bin metrics depend on the chosen binning.
The low-level fit uses continuous parameter count k. It is not the same count
as a registry law with two endpoint weights. Do not compare information criteria
across incompatible measures or treat correlated amplitude coordinates as IID.

`stats.efficiency.independent_draws` selects one random component per group,
with nested sample budgets. `compare_sample` retains every failure and fallback
and compares paired W1 scores to empirical/KDE controls. `summarize_efficiency`
reports repeat-block summaries, ties, genuine parametric fits and win intervals.
`small_sample_efficiency` instead uses complete groups; identify which estimand
and budget definition is used before interpreting either result.

## 9. Noise-strength interpolation and transport

`stats.scaling.QuantileScaling.fit` fits source-level laws on a common probability
grid. `.predict` uses neighboring strengths p0,p1 and target p:

```text
t = (p-p0)/(p1-p0)
Q_target(u) = clip((1-t)*Q0(u) + t*Q1(u), 0, 1)
```

The default implementation sorts transported quantiles on a uniform probability
grid to restore monotonicity. `QuantileGridLaw` inverts piecewise-linear
quantiles and preserves flat-quantile atoms. The example fits strengths 0.02
and 0.12 and evaluates at 0.07 using separately generated held-out trajectories.
The target outcomes never enter fitting or grid construction.

`stats.quantile_precision.source_quantile_pair` builds a source-resolved grid
including atom boundaries. `transport_from_pair` uses exact rank transport for
equal-sized empirical samples. Otherwise `RearrangedGridLaw.build` computes
the distribution of the clipped piecewise-linear transported quantile function,
weighted by actual probability-interval widths. Sorting values alone on an
uneven grid would change those weights and is not valid.

`stats.noise_strength.ReferenceScaling.predict` assumes
`Y_target = min(1, (p_target/p_reference)*Y_reference)`.
`ScaledLaw` preserves the atom created by saturation at one and reports both
saturation and strict-overflow probabilities. This is an assumption to test,
not a channel identity.

`LogStrengthRegression.fit` jointly estimates Beta or Ola parameter trends.
For x=(1, log(p)-mean(log(source_levels))), Beta uses
`mu=expit(x*a); phi=exp(x*b); alpha=mu*phi; beta=(1-mu)*phi`;
Ola uses `rate=exp(x*c)`. `continuous_objective` implements the likelihood and
gradient. Active endpoint/interior masses follow multinomial logistic trends.
Boundary-hit flags must be reported. RMK joint regression is not implemented.
At p=0 these predictors return zero error, an assumption valid only for
channel-only errors that vanish ideally; it does not model shot noise at p=0.

Treat predictions outside the observed strength range with particular care.
A transported CDF can be mathematically valid without accurately describing
how the physical noise process changes with strength.

## 10. Optional scoring utilities

Use these utilities when your application produces scores that you want to
calibrate or compare. They accept ordinary arrays and do not require a particular
model architecture. Detector selection and quantum-circuit training remain part
of your application. Keep model fitting, threshold calibration and final testing
separate.

`calibration.calibrate_score` sets a reference empirical quantile. Upper-tail
decisions use strict `score > threshold`; lower-tail decisions use strict `<`.
This utility has no distribution-free future-rate guarantee.

`scoring.tail.calibrate_upper_tail` applies `order_statistic_rank` to a bounded
score. Without family_confidence it uses marginal conformal calibration.
With confidence and m declared conditions it chooses the smallest k with
`P(Binomial(n,1-target_rate) >= k) <= (1-confidence)/m`.
Strictly monotone fitted-CDF transformations preserve ranks, so a corrected
Beta/RMK threshold equals the corresponding empirical order statistic; a
better density fit does not automatically improve decisions.

`scoring.tail.binomial_upper_bound` gives the one-sided Clopper-Pearson upper
test-rate bound `BetaPPF(confidence, successes+1, n-successes)`, or one when
all trials succeed. Use this only for a frozen rule on independent test rows.
`paired_rate_difference` bootstraps paired binary differences using their
multinomial counts, preserving pairing without constructing large row arrays.

`scoring.response.ThresholdCrossingModel` fits positive/negative score-change
magnitudes within ideal-score bins, with explicit nearest-score borrowing for
sparse cells. `.predict` uses sign mass times the appropriate magnitude-tail
probability to predict crossing and exceedance. Downward crossings include
equality because a strict upper-tail decision turns off at the threshold.
`RegistryCrossingModel` extends the magnitude fits to all registered families.
`transfer_scores` linearly transfers paired scores between source strengths.

`scoring.ranking.MarginalLikelihoodRanker` sums per-feature class log-density
ratios; Beta, RMK and a separate reflected ranking KDE are supported. The
conditional-independence assumption can be wrong. `LogisticRanker` is a balanced
linear/quadratic control with fixed regularization, requiring the ml extra.
`bound_rank_score` maps a real score r to `0.5 + atan(r)/pi`. This preserves
ranking but is not probability calibration. `score_saved_density` and
`score_saved_logistic` evaluate serialized rankers.

`scoring.metrics.binary_metrics` reports strict-threshold FPR, recall,
precision, F1, MCC and average precision using the ml extra.
`noise_margin` divides median class score separation by median absolute
reference-class score change; a zero denominator yields None, not infinity.
To establish an improvement in your application, evaluate it on independent
test data after the model and decision rule have been fixed.

## 11. Command-line interface

The command-line interface, implemented by `cli.main`, lets you list the available
models or fit a saved sample:

```sh
python -m qnoisefit models
python -m qnoisefit fit --samples errors.npy --model ola --output fit.json
```

You can also use the installed `qnoisefit` command in place of
`python -m qnoisefit`. Save your sample as a local, one-dimensional NumPy .npy
file containing finite bounded errors; pickle loading is disabled. Choose a new
output filename, because the command will not overwrite an existing file.
The result records the requested family, effective estimator kind, endpoint
masses, fit metadata and status.

To run the comprehensive example, use `python examples/test_run/run.py` from
the source distribution. For help with the package commands, run
`python -m qnoisefit --help`.

## 12. Reproducibility, versions and provenance

Record enough detail for someone else to understand and repeat your run:
the package and dependency versions, input hashes, random-number generator
(RNG) seeds, channel definitions, wire ordering, noise location, shot count,
error definition and independent sampling unit. `io.environment_versions`
records dependency versions, and `io.fingerprint` computes SHA-256 hashes.
These records help with reproduction, although floating-point output may still
differ slightly between platforms.

`records.PairedRecord` contains input_id, application, condition,
ideal_output_summary, noisy_output_summary, error and metadata. Error holds a
definition plus inline values, or a relative NPZ artifact reference with path,
key, index and SHA-256. `write_records` creates a new JSON-lines file;
`read_records` validates its schema; `ErrorArtifactReader` verifies artifacts
and prevents references escaping their declared root directory.

The test run uses seed 2026112701, three 16x16 procedural images, and synthetic
Beta(2,20), RMK(25,1.5), Ola(rate=15), and a 97.5% Beta(2,30) plus 2.5%
Beta(12,2) mixture. Synthetic calibration/held-out sizes are 128/512; image
sizes are 48/128 independent trajectories, with one random coordinate per draw.
Interpolation uses 256 additional independent target trajectories.

Every stored test asset is listed with its size, origin and SHA-256 in
`examples/test_run/MANIFEST.json`. `tools/audit_release.py` checks a fixed
whitelist and each manifest hash in source checkouts and archives independently.
The manual PDF has a separate checksum record tied to this Markdown source.
The sdist includes these assets; the wheel does not include the test run.

Numeric comparisons use relative tolerance 5e-4 and absolute tolerance 2e-8.
Coverage allows one observation at the smallest held-out budget (1/128) near a
tied boundary. W1 allows an absolute difference of 1e-4, because it integrates
a step-function empirical CDF and last-bit floating-point differences between
platforms moved it by up to 5e-5 in CI runs on Linux, macOS and Windows. A
failing run lists every mismatched column, not only the first.
Strings, shapes, identifiers and fit statuses must match exactly.
PNG hashes protect stored reference figures; regenerated figures are checked
for successful rendering and their numerical source tables are compared.
Raster bytes and runtime are not compared across library/platform versions.

## 13. Known limitations and scope of claims

QNoiseFit does not guarantee that a parametric family predicts unseen errors
better than the nonparametric baselines. In the two simulation studies reported
with version 0.3.0, the parametric families gave no general advantage. For
procedural images, Beta, RMK and Ola had higher 0.99-quantile pinball loss than
the empirical and KDE baselines at n = 100 in every channel, and their few
small-budget gains came with coverage below 0.99. Beta and RMK gave modest gains
when extrapolating to unseen noise strengths. In a finite-shot total-variation
study, Beta improved slightly on empirical transport, Beta and KDE gave similar
tail bounds, and Ola reached full coverage only by overestimating the tail.
These results are specific to the tested inputs, error definitions and budgets.

The bundled procedural example checks software behavior and implementation
consistency. It is not evidence that one family dominates. There is no
hardware validation.
Finite-shot examples are simulated; measurement shots do not expose unobserved
trajectory amplitudes. The trajectory unravelling and global-phase convention
are part of the estimand, not merely implementation details.

Density-matrix execution is limited to eight qubits; use trajectory execution
for larger registers. Extremely concentrated samples
can challenge optimizers and quadrature. Small/constant samples trigger explicit
fallbacks. KDE resolution and probability-grid approximation affect tail estimates.
Neither a good global fit nor a correct confidence-interval implementation
guarantees accurate extreme tails under misspecification or distribution shift.

## 14. Troubleshooting

- Import failure: activate the intended environment, install the package, and
  check `python -m pip show qnoisefit`. Avoid relying on a source-path override
  when validating a wheel installation.
- Unknown model: use `python -m qnoisefit models`; identifiers are case-sensitive.
- Invalid sample: check dimensionality, finite values and the fixed [0,1] bound.
  Do not drop invalid rows silently or normalize by a test maximum.
- Constant/boundary sample: inspect status and kind. An empirical fallback is
  expected behavior and must not be described as a successful parametric fit.
- Missing log density: empirical and transport-grid laws intentionally support
  CDF/quantile diagnostics only; use W1 or coverage rather than AIC.
- Image failure: ensure nonnegative grayscale values, nonzero norm and a
  power-of-two pixel count. Specify preprocessing independently.
- Analytic memory/size failure: use a smaller state or trajectories; never
  reinterpret a trajectory as the complete mixed-state output.
- Unexpected phase result: verify phase_flip versus phase_damping, full channel
  names, orthogonal alignment convention, wire ordering and noise location.
- Checksum mismatch: inspect the changed asset. Do not regenerate references
  just to hide a regression. Keep candidate and expected outputs separate.
- Numerical comparison failure: retain generated outputs with --output,
  compare versions and inspect the failing column before changing tolerances.
- Long runtime: the example fixes BLAS/OpenMP thread counts to one before
  importing NumPy. Record machine, versions and timing; five minutes is a target.
- Optional dependency failure: install the corresponding ml, matlab or docs
  extra. The standard noise/modeling example needs none of them.

## 15. Citation, licence and development

Author: Ola Al-Ta'ani. Version: 0.3.0. Licence: MIT,
Copyright (c) 2026 Ola Al-Ta'ani. The source archive includes the
[README](../README.md), [general notebook](../examples/QNoiseFit_general.ipynb),
[API reference](API_REFERENCE.md) and [data inventory](DATA_INVENTORY.md).
Unpack that archive alongside a wheel installation to access these files.

Software citation: Ola Al-Ta'ani. QNoiseFit: a general toolkit for
modeling bounded quantum-noise errors. Version 0.3.0. If you use an archived release,
cite its DOI. Use [CITATION.cff](../CITATION.cff) for machine-readable citation
metadata. Cite the software version used and its accompanying paper separately
when an archived version and paper are available.

To extend QNoiseFit, implement a fitted-law factory and register it with
`stats.registry.ModelRegistry.register`. Validate support, CDF monotonicity,
normalization, PPF consistency and explicit density/mass capabilities. Error
plugins use `errors.register_error`. Add independent tests and document changes.
Never silently change a published version's scientific conventions.

Run `python tools/generate_api.py` after editing public docstrings. Rebuild this
manual with `python tools/render_manual.py` in a docs-enabled environment.
Run the full tests, test-run verification, manifest audit and packaging checks
before creating a release. All of these commands operate locally.

## 16. References

These references identify the mathematical constructions; the exact fitting,
endpoint, fallback and discretization conventions are documented in sections
5-10 and implemented by the functions named there. Bibliographic details and
DOIs were checked against publisher records on 2026-11-27. A citation does not
extend the empirical claims in section 13.

- [R1] N. L. Johnson, S. Kotz and N. Balakrishnan (1995).
  *Continuous Univariate Distributions*, Volume 2, second edition. John Wiley
  & Sons. Chapter "Beta Distributions". ISBN: 978-0-471-58494-0.
  [Publisher record](https://www.wiley-vch.de/en/areas-interest/mathematics-statistics/continuous-univariate-distributions-978-0-471-58494-0).
  No DOI has been verified for this edition; the ISBN identifies the cited book.
  Standard reference for the Beta distribution in section 5.1.

- [R2] C. W. Topp and F. C. Leone (1955). A Family of J-Shaped Frequency
  Functions. *Journal of the American Statistical Association*, 50(269),
  209-219. DOI: [10.1080/01621459.1955.10501259](https://doi.org/10.1080/01621459.1955.10501259).
  Source for Topp-Leone (section 5.5).

- [R3] P. Kumaraswamy (1980). A generalized probability density function for
  double-bounded random processes. *Journal of Hydrology*, 46(1-2), 79-88.
  DOI: [10.1016/0022-1694(80)90036-0](https://doi.org/10.1016/0022-1694(80)90036-0).
  Source for Kumaraswamy (section 5.6).

- [R4] M. Sagrillo, R. R. Guerra and F. M. Bayer (2021). Modified Kumaraswamy
  distributions for double bounded hydro-environmental data. *Journal of
  Hydrology*, 603, Article 127021.
  DOI: [10.1016/j.jhydrol.2021.127021](https://doi.org/10.1016/j.jhydrol.2021.127021).
  Source for both MK and RMK (sections 5.7 and 5.2); their CDFs are Eqs. (2)
  and (4), respectively, with alpha=a and beta=b in this manual.

- [R5] J. Aitchison and S. M. Shen (1980). Logistic-normal distributions:
  Some properties and uses. *Biometrika*, 67(2), 261-272.
  DOI: [10.1093/biomet/67.2.261](https://doi.org/10.1093/biomet/67.2.261).
  Source for the logistic-normal construction (section 5.8).

- [R6] R. J. Hyndman and Y. Fan (1996). Sample Quantiles in Statistical
  Packages. *The American Statistician*, 50(4), 361-365.
  DOI: [10.1080/00031305.1996.10473566](https://doi.org/10.1080/00031305.1996.10473566).
  Definition 1 is the inverse empirical CDF quantile used in section 5.9.
  Citing that definition does not imply that the paper recommends it over
  the other quantile definitions it compares.

- [R7] B. W. Silverman (1986). *Density Estimation for Statistics and Data
  Analysis*. Chapman and Hall.
  DOI: [10.1201/9781315140919](https://doi.org/10.1201/9781315140919).
  Background for KDE, bandwidths and boundary treatment (section 5.10);
  the DOI identifies the publisher's electronic edition.

- [R8] E. B. Wilson (1927). Probable Inference, the Law of Succession, and
  Statistical Inference. *Journal of the American Statistical Association*,
  22(158), 209-212.
  DOI: [10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953).
  Source for the Wilson interval in `stats.intervals.wilson_interval`.

- [R9] C. J. Clopper and E. S. Pearson (1934). The Use of Confidence or
  Fiducial Limits Illustrated in the Case of the Binomial. *Biometrika*,
  26(4), 404-413.
  DOI: [10.1093/biomet/26.4.404](https://doi.org/10.1093/biomet/26.4.404).
  Source for the exact binomial inversion used by the one-sided
  `scoring.tail.binomial_upper_bound`.

- [R10] J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani and L. Wasserman
  (2018). Distribution-Free Predictive Inference for Regression.
  *Journal of the American Statistical Association*, 113(523), 1094-1111.
  DOI: [10.1080/01621459.2017.1307116](https://doi.org/10.1080/01621459.2017.1307116).
  Reference for split conformal calibration: `stats.prediction_bounds.prediction_upper`
  and `scoring.tail.order_statistic_rank` with family_confidence=None use the
  corresponding one-sided exchangeable rank argument for a fixed score.

- [R11] S. S. Wilks (1941). Determination of Sample Sizes for Setting
  Tolerance Limits. *The Annals of Mathematical Statistics*, 12(1), 91-96.
  DOI: [10.1214/aoms/1177731788](https://doi.org/10.1214/aoms/1177731788).
  Reference for distribution-free order-statistic tolerance limits:
  `stats.tails.tolerance_order`, `stats.tails.tolerance_upper` and the
  tolerance option in `scoring.tail.order_statistic_rank`.

- [R12] M. A. Nielsen and I. L. Chuang (2010). *Quantum Computation and
  Quantum Information*, 10th Anniversary Edition. Cambridge University Press.
  DOI: [10.1017/CBO9780511976667](https://doi.org/10.1017/CBO9780511976667).
  Chapter 8 covers the operator-sum representation and channel forms used by
  `noise.Channel.kraus` (section 7).

- [R13] M. C. Jones (2009). Kumaraswamy's distribution: A beta-type distribution
  with some tractability advantages. *Statistical Methodology*, 6(1), 70-81.
  DOI: [10.1016/j.stamet.2008.04.001](https://doi.org/10.1016/j.stamet.2008.04.001).
  Used for the Kumaraswamy discussion and the common Power special case
  (sections 5.6 and 5.4), rather than as the Beta reference.

- [R14] O. Al-Ta'ani and M. M. Gharaibeh (2023). Ola Distribution: A New One
  Parameter Model with Applications to Engineering and Covid-19 Data.
  *Applied Mathematics & Information Sciences*, 17(2), 243-252.
  DOI: [10.18576/amis/170207](https://doi.org/10.18576/amis/170207).
  Source for the positive-support Ola law: Eq. (1) density, Eq. (2) CDF and
  Section 10 likelihood equation. Section 5.3 documents QNoiseFit's bounded
  transformation X=Z/(1+Z) and the same score equation applied to z=x/(1-x).
