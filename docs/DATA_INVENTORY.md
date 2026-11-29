# Public data and provenance inventory

All bundled scientific inputs and outputs are original procedural or synthetic
fixtures generated locally by `examples/test_run/run.py`. No external images,
toolbox assets, experimental archives, learned weights or third-party datasets
are included. Reference outputs test software behavior, not predictive superiority.

| File | Bytes | Origin and content |
|---|---:|---|
| `examples/test_run/inputs/synthetic.csv` | 151,291 | Seeded Beta(2,20), RMK(25,1.5), Ola(15), and rare-tail mixture; explicit calibration/held-out labels. |
| `examples/test_run/inputs/gradient.csv` | 4,816 | Original 16x16 image: pixel (x+y)/30 for x,y=0..15. |
| `examples/test_run/inputs/checkerboard.csv` | 512 | Original 16x16 image: alternating 2x2 binary squares. |
| `examples/test_run/inputs/disk.csv` | 512 | Original 16x16 binary disk centered at (7.5,7.5), radius 5.5. |
| `examples/test_run/expected/fits.csv` | 34,392 | 220 requested fits of original synthetic and procedural trajectory samples; statuses and held-out metrics. |
| `examples/test_run/expected/workflow.csv` | 2,910 | 18 analytic/trajectory condition summaries computed from procedural images. |
| `examples/test_run/expected/interpolation.csv` | 1,762 | Ten held-out strength predictions using gradient/AD source strengths only. |
| `examples/test_run/expected/curves.csv` | 234,386 | CDF plot source values computed from the synthetic calibration fits. |
| `examples/test_run/expected/procedural_images.png` | 6,969 | Original visualization of the three generated image arrays. |
| `examples/test_run/expected/distribution_fits.png` | 71,084 | Original visualization of the generated synthetic CDF tables. |
| `examples/test_run/expected/tail_diagnostics.png` | 37,207 | Original visualization of rare-tail mixture coverage and bound ratios. |
| `examples/test_run/expected/records.json` | 15,097 | 18 generic paired analytic records from procedural image conditions. |
| `examples/test_run/expected/checks.json` | 1,199 | Generated execution counts, fallback counts, shot and interval checks. |
| `examples/test_run/expected/provenance.json` | 570 | Recorded reference runtime, processor, operating system, versions and tolerances; no personal paths. |
| `docs/USER_MANUAL.pdf` | 52,253 | Original manual rendered locally from USER_MANUAL.md with tools/render_manual.py. |

## Supporting source and metadata

| File | Origin |
|---|---|
| `examples/test_run/MANIFEST.json` | SHA-256/size/origin inventory generated from every declared test asset. |
| `tools/release_assets.json` | Manual PDF SHA-256, page count and source Markdown SHA-256. |
| `examples/test_run/run.py` | Original generation, execution, comparison and plotting code. |
| `examples/QNoiseFit_general.ipynb` | Original notebook with empty outputs; generates a 4x4 image and seeded Beta samples. |
| `examples/general.py` | Original executable counterpart of the general notebook. |
| `tests/*.py` | Original tests; remaining fixtures are generated in memory or temporary directories. |
| `CITATION.cff` | Author-supplied attribution metadata, not scientific data. |

The fixed test-asset whitelist is enforced against each manifest independently
in the checkout and each sdist. Hash mismatches, omitted assets and added paths
fail the audit. The wheel contains package code and licence/metadata only;
the comprehensive inputs, expected outputs and manual are source-distribution assets.

Test-run assets total **562,707 bytes**.
The image pipeline, Kraus executor and error definitions remain independent
NumPy/SciPy implementations. Standard mathematical definitions and installed
dependencies are not vendored copies. Users can also supply their own licensed
images; no automatic downloads are enabled.
