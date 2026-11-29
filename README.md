# QNoiseFit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24662260.svg)](https://doi.org/10.5281/zenodo.24662260)

QNoiseFit is Ola Al-Ta'ani's general Python toolkit for statistical modeling
of bounded quantum-noise errors. Version **0.3.0** is a research software release.
It separates physical noise, error definitions, fitted laws and evaluation.

## Installation

Tested on Windows 11 with Python 3.12 and on Linux with Python 3.13. The
package declares support for Python 3.10–3.14; the GitHub Actions workflow
runs the full checks for each of these versions on Linux, Windows and macOS.
From a source checkout: `python -m pip install .`
From a locally built wheel: `python -m pip install dist/qnoisefit-0.3.0-py3-none-any.whl`
For development: `python -m pip install -e ".[dev,ml,matlab]"`

The required libraries are NumPy, SciPy, pandas and Matplotlib. No quantum SDK
is needed: the small density/trajectory executor uses NumPy. Optional `ml`
provides scikit-learn rankers and binary metrics; optional `matlab` reads
user-supplied HDF5 reference files. No MATLAB runtime is required.
The source archive includes the documentation, examples and tests. If you
install the wheel, unpack the accompanying source archive to read those files
and run the comprehensive example. Links below are relative to that archive.

## Quick start

```python
import numpy as np
from qnoisefit.stats import registry

rng = np.random.default_rng(42)
errors = rng.beta(2, 20, size=200)  # synthetic errors on [0, 1]
law = registry.fit("beta", errors)
print(law.ppf(0.99))
print(law.cdf([0.01, 0.05, 0.1]))
```

Use `python -m qnoisefit models` to list the ten registered families/baselines:
Beta, reflected modified Kumaraswamy (RMK), Ola, power, Topp–Leone, Kumaraswamy,
modified Kumaraswamy, logit-normal, empirical and reflected KDE.
`python -m qnoisefit fit --samples errors.npy --model ola --output fit.json`
fits a user-supplied one-dimensional bounded sample without overwriting output.

## Scope

- Common fitted-law interface: fit, logpdf, cdf, ppf, support, parameter count
  and explicit capabilities. Empirical laws have no continuous log density;
  endpoint atoms are separate from the interior density.
- Diagnostics, grouped bootstrap intervals, small-sample comparisons, quantile
  bounds and noise-strength interpolation/transport with explicit assumptions.
- Named channels and noise locations; analytic density execution, trajectories
  and finite-shot measurements. Trajectory variability and shot noise differ.
- Phase-aligned amplitude errors, fidelity change, total variation and a
  registry for new definitions. Generic records store input, application,
  condition, ideal/noisy summaries, errors and metadata.
- Optional bounded-score calibration, class-conditional ranking and crossing
  predictions accept arrays; they do not prescribe a detector architecture.
- An amplitude-image application accepts **your own images**. The included
  notebook creates a small procedural image. The comprehensive example bundles
  only locally generated images and synthetic samples, with a checksum manifest.

See [the general notebook](examples/QNoiseFit_general.ipynb),
[API notes](docs/API.md)
and [data inventory](docs/DATA_INVENTORY.md).

## Where QNoiseFit can be used

QNoiseFit works with any error that lies between 0 and 1. It can simulate the
noise with its built-in channels, or work from paired ideal and noisy outputs,
or from a bounded error sample produced by your own simulator or quantum
hardware. Examples:

- **Quantum image processing:** errors in amplitude-encoded images under
  amplitude damping, phase damping, phase flip and depolarizing noise
  (built-in application).
- **Quantum machine learning:** how the outputs or scores of quantum
  classifiers, kernels and autoencoders change under noise. The calibration,
  ranking and crossing-probability tools accept bounded scores, for example in
  anomaly or fraud detection.
- **State preparation and data encoding:** fidelity loss of encoding circuits
  at different noise strengths.
- **Variational and sampling algorithms:** total-variation distance between
  ideal and noisy or finite-shot measurement distributions, for example in VQE,
  QAOA or sampling circuits.
- **Noise-model and device studies:** comparing channels, noise locations and
  strengths, and predicting error distributions at strengths that were not
  simulated or measured.
- **Error-mitigation assessment:** comparing error distributions, including
  their upper tails, before and after mitigation.
- **Quantum communication:** fidelity of states sent through damping,
  dephasing or depolarizing channels.
- **Reliability statements:** 99% prediction bounds, tolerance bounds and
  bootstrap intervals, for claims such as "the error stays below x for 99% of
  inputs".
- **Teaching:** showing how noise type and strength change error
  distributions.
- **Beyond quantum computing:** the statistical part accepts any
  one-dimensional sample on [0, 1], such as normalized errors, proportions or
  similarity scores.

No single fitted family is best in every application. Compare the candidate
laws on your own held-out data.

## Comprehensive test run

From the checkout or unpacked sdist, with QNoiseFit installed:

```sh
python examples/test_run/run.py
```

Expected console summary:

```text
PASS: 220 fits; 18 image/channel/strength conditions; 10 interpolated laws;
analytic, trajectory and 4096-shot execution; <runtime> seconds.
Machine: <operating system>; <processor>; Python <version>.
```

The recorded local reference run took **29.23 seconds** on Windows 11, Intel64
Family 6 Model 140, Python 3.12.16, with one BLAS thread. The target is under
five minutes on an ordinary laptop, not a runtime guarantee. Exact versions
and timing are in `examples/test_run/expected/provenance.json`.

This command verifies SHA-256 hashes, regenerates all inputs, compares numeric
CSV/JSON results within the [stated tolerances](examples/test_run/README.md),
and renders three figures. It never overwrites expected outputs in verification
mode. Use `--output ../qnoisefit-example-output` to retain a new run. Test data
is included in the sdist, not the wheel. The CI workflow runs this command
against an installed base wheel.

## User manual and API

Read the [user manual](docs/USER_MANUAL.md), its [PDF edition](docs/USER_MANUAL.pdf),
and the generated [API reference](docs/API_REFERENCE.md). The manual explains
all ten families, errors, Kraus channels, diagnostics, scoring utilities,
assumptions, fallbacks and a worked workflow.

To rebuild the documentation locally:

```sh
python -m pip install ".[docs]"
python tools/generate_api.py
python tools/render_manual.py
```

## Repository structure

The table lists every maintained top-level entry and every Python subpackage.
Generated `.git`, `dist`, `build`, virtual environments, caches and sdist
`PKG-INFO` and setuptools' minimal generated `setup.cfg` metadata are not
maintained source entries. Tests verify this list and recognize only that exact
generated configuration in an unpacked sdist.

<!-- repository-structure:start -->
| Path | Description |
|---|---|
| `.gitattributes` | Text normalization rules for reproducible checkouts. |
| `.github/` | Read-only, test-only cross-platform CI workflow. |
| `.gitignore` | Exclusions for environments, caches and build products. |
| `CHANGELOG.md` | Version history. |
| `CITATION.cff` | Machine-readable software authorship and citation metadata. |
| `LICENSE` | MIT licence, copyright Ola Al-Ta'ani. |
| `MANIFEST.in` | Source-distribution inclusion rules for documentation and examples. |
| `README.md` | Installation, execution, scope and repository map. |
| `RELEASE_STATUS.md` | Verification status and limits of scientific claims. |
| `docs/` | User manual, API reference, data inventory and release procedures. |
| `examples/` | General notebook/script and the comprehensive reproducible test run. |
| `pyproject.toml` | Package metadata, dependency bounds and build configuration. |
| `src/` | Importable Python package source. |
| `tests/` | Unit, numerical-formula, documentation and release-audit tests. |
| `tools/` | Build, audit, documentation and isolated acceptance tools. |
| `src/qnoisefit/` | Package entry points, generic calibration, I/O and paired records. |
| `src/qnoisefit/applications/` | Optional application adapters using the general core. |
| `src/qnoisefit/applications/images/` | Amplitude-image encoding, simulation and user-supplied reference checks. |
| `src/qnoisefit/errors/` | Bounded error definitions and error-plugin registry. |
| `src/qnoisefit/noise/` | Named Kraus channels, locations, analytic/trajectory/shot execution. |
| `src/qnoisefit/scoring/` | Optional generic ranking, threshold and score-response utilities. |
| `src/qnoisefit/stats/` | Distributions, registry, diagnostics, uncertainty and strength models. |
<!-- repository-structure:end -->

## What the results do and do not establish

The software provides reproducible comparisons, not a guarantee that a chosen
family matches unseen noise. In the two simulation studies reported with
version 0.3.0, the parametric families gave no general advantage. For
procedural images, Beta, RMK and Ola had higher 0.99-quantile pinball loss
than the empirical and KDE baselines at n = 100 in every channel, although Beta
and RMK gave modest gains when extrapolating to unseen noise strengths. In a
finite-shot total-variation study, Beta improved slightly on empirical
transport, Beta and KDE gave similar tail bounds, and Ola reached full coverage
only by overestimating the tail. The study data are archived separately from
this package. The bundled procedural test run is a software regression check,
not new evidence of predictive performance.

Use held-out coverage **and** bound size **and** proper scores such as pinball
loss. Respect the independent sampling unit when bootstrapping. A good marginal
fit does not establish better task performance, optimized feature selection,
robust hardware behavior or a future exceedance-rate guarantee. Calibrated
order-statistic bounds require their stated exchangeability/IID assumptions.

## Validation and license

For ordinary development, install the development extras above, then run
`python -m pytest tests` in an environment without PennyLane. Bytecode and
pytest caches can remain enabled.

For release verification, run these commands from the checkout, using new
work directories outside it:

```sh
python tools/ci_checks.py --work-dir ../qnoisefit-check
python tools/check_packaging.py --work-dir ../qnoisefit-package-check
```

The first builds a wheel, installs it into separate base-only and full-test
environments, checks dependencies and executes the general notebook in both.
The full environment also runs the complete test suite. The second validates
citation metadata, builds wheel/sdist archives, checks their README metadata
with Twine, and audits their contents. The checkout audit ignores only untracked
generated files; distribution members and tracked files are always inspected.
The CI workflow runs tests and package checks only, with read-only permissions.
See [release verification](docs/RELEASE_CHECKS.md).

## Citing

If you use QNoiseFit in your work, please cite it:

Ola Al-Ta'ani (2026). **QNoiseFit: a general toolkit for modeling bounded
quantum-noise errors**, version 0.3.0. Zenodo.
https://doi.org/10.5281/zenodo.24662260

```bibtex
@software{altaani_qnoisefit_2026,
  author    = {Al-Ta'ani, Ola},
  title     = {{QNoiseFit}: a general toolkit for modeling bounded quantum-noise errors},
  version   = {0.3.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24662260},
  url       = {https://github.com/olataani/qnoisefit}
}
```

When the accompanying paper is published, please cite it as well. Citation
metadata is also in [CITATION.cff](CITATION.cff) (the "Cite this repository"
button).

MIT © 2026 Ola Al-Ta'ani.
