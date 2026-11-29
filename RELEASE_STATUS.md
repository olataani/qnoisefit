# QNoiseFit 0.3.0 release status

## Verification

- The 177 tests and the comprehensive example pass on Windows 11 with
  Python 3.12 and on Linux with Python 3.13.
- The GitHub Actions workflow runs the build, the comprehensive example and
  the full test suite for Python 3.10–3.14 on Linux, Windows and macOS. Results
  are shown on the repository's Actions page.
- The recorded reference run of the comprehensive example took 29.23 seconds;
  the machine and versions are in `examples/test_run/expected/provenance.json`.

## Scope of claims

The bundled procedural test run checks software behavior and numerical
consistency. It is not evidence that any family predicts unseen errors better
than another. In the two simulation studies reported with version 0.3.0, the
parametric families gave no general advantage over the empirical and KDE
baselines; see the README and the accompanying paper for details. There is no
hardware validation. Coverage must be read together with bound size, proper
scores, independent sampling units and the stated assumptions.
