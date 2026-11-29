# Comprehensive QNoiseFit 0.3.0 test run

Install QNoiseFit, then run from the source root:

```sh
python examples/test_run/run.py
```

The default command never replaces reference files. It verifies MANIFEST.json,
regenerates all inputs in a temporary directory, reruns the installed package,
compares tables/JSON, renders figures and prints PASS/FAIL plus runtime and machine.
`--output ../test-run-output` preserves new outputs in a new directory.
The developer-only `--write-reference` command deliberately replaces reference
assets; review its changes rather than using it to dismiss a regression.

## Inputs and estimands

- Seed 2026112701; NumPy default_rng, independent streams for each image
  condition and split, separate coordinate and measurement seeds.
- Synthetic laws: Beta(2,20), RMK(25,1.5), Ola(rate=15), and a mixture with
  97.5% Beta(2,30) and 2.5% Beta(12,2). Each has 128 calibration and 512 held-out
  observations. Input identities and split labels are stored in synthetic.csv.
- Three original 16x16 images: a normalized x+y gradient, 2x2 checkerboard
  squares, and a centered disk of radius 5.5 pixels. No external data is used.
- Amplitude damping, depolarizing (total Pauli probability), and phase damping
  at 0.02 and 0.12, on all eight wires immediately after preparation.
- Each image condition has 48 calibration and 128 held-out trajectories.
  One uniformly selected coordinate per independent trajectory defines the
  scalar fitting sample. Phase alignment uses stable_v1. Values <=1e-14 are
  declared numerical zeros. This is distinct from pooling dependent coordinates.
- Analytic outputs use density matrices, compared by fidelity change and TV.
  No amplitude vector is inferred from a mixed density matrix.
- Quantile interpolation fits only gradient/AD strengths 0.02 and 0.12;
  256 independent trajectories at 0.07 are held out. Finite shots use the full
  gradient/AD mixed output at 0.12 with 4,096 multinomial observations.

## Outputs and verification

- `expected/fits.csv`: 220 requested fits, W1, generalized-inverse held-out q99,
  predicted bound, coverage, bound/q99 ratio, pinball loss and fallback status.
- `expected/workflow.csv`: 18 analytic and trajectory condition summaries.
- `expected/interpolation.csv`: ten withheld-strength predictions and metrics.
- `expected/curves.csv`: numerical CDF plot sources for all synthetic fits.
- `expected/checks.json`: model counts/statuses, shots, prediction/tolerance
  bounds and an illustrative held-out mean bootstrap interval.
- `expected/records.json`: generic paired records for analytic conditions.
- `expected/provenance.json`: software versions, machine, seeds and runtime.
- Three PNG figures: procedural images, synthetic CDF fits, and the rare-tail
  mixture's coverage/size comparison. These visualize the stored tables.

Relative numeric tolerance is 5e-4, absolute tolerance 2e-8. Coverage permits
one observation at the smallest test budget (1/128) near ties. W1 permits an
absolute difference of 1e-4: it integrates a step-function empirical CDF, and
last-bit floating-point differences between platforms moved it by up to 5e-5 in
CI runs on Linux, macOS and Windows. Column layouts,
identifiers, counts, categorical values and fit statuses must match. Null ratios
are used when held-out q99 is zero. Raster bytes can vary by renderer: reference
PNG integrity is hash-checked, regenerated figures must render, and their numeric
source tables are compared. Runtime and machine strings are not equality-tested.

Reference generation took **29.23 seconds**, Windows 11, Intel64 Family 6 Model
140, Python 3.12.16, one BLAS thread. Target: under five minutes on an ordinary
laptop. The measured runtime and exact dependency versions are retained.
The example occupies under a few MB and is included in the sdist, never the wheel.

All ten families are requested in every fitting comparison. The initial
reference has 22 empirical fits, 171 successful other fits and 27 explicit
small/constant/boundary fallbacks. A fallback is tested behavior, not a successful
fit of the requested continuous family. This example does not establish
predictive superiority or hardware robustness.
