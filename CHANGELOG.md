# Changelog

## 0.3.0 — 2026-11-29

First public release.

- General bounded-error toolkit with ten registered laws: eight bounded
  families plus empirical and reflected-KDE baselines, with explicit endpoint
  atoms and labeled fallbacks.
- Named Kraus channels and noise locations with density, trajectory and
  finite-shot execution.
- Phase-aligned amplitude, fidelity-change and total-variation errors, a
  registry for new error definitions, and generic paired records.
- Diagnostics (W1, held-out coverage, bound ratio and pinball loss), grouped
  bootstrap intervals, prediction and tolerance bounds, and noise-strength
  interpolation and transport.
- Optional score calibration, ranking and crossing-probability utilities.
- An amplitude-image application for user-supplied images.
- A comprehensive reproducible test run (220 fits) with expected outputs and
  SHA-256 manifests, included in the source archive only.
- User manual (Markdown and PDF), generated API reference, 177 tests, a
  release-content audit and a CI workflow for Python 3.10–3.14 on Linux,
  Windows and macOS.
