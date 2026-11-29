# Release verification

Run `python tools/ci_checks.py --work-dir ../qnoisefit-check` from a source
checkout. Use a new work directory outside the checkout on each attempt; the
helper refuses to overwrite an existing run. It builds a source distribution,
then builds a wheel from that source distribution, before testing two fresh
environments:

- Base: runtime dependencies only; no test, ML, HDF5 or notebook extras. Check
  core imports and the model-list CLI, then execute every notebook code cell
  and the comprehensive `examples/test_run/run.py` verification against the wheel.
- Full: install `dev`, `ml` and `matlab` extras; run the complete suite and
  validate and execute the general notebook.

Both environments run `pip check` and reject an installed PennyLane package.
Tests are not configured to prepend the source directory. The validator rejects
package imports resolving inside a source checkout or outside its virtual
environment. Bytecode and pytest caches remain enabled. Logs, resolved
dependency versions, test XML, notebook output and the wheel hash are saved
under the work directory. `--wheel PATH` reuses a previously built wheel for
additional interpreter checks.

For normal editable development, install `.[dev,ml,matlab]` in a virtual
environment and run `python -m pytest tests`; no cache suppression is needed.

Run `python tools/check_packaging.py --work-dir ../qnoisefit-package-check`
for separate CFF validation, a fresh wheel/sdist build, `twine check --strict`,
archive-content auditing, member inventories and SHA-256 hashes. The tooling
environment is isolated from the runtime environments. Both helpers may
download build/test dependencies but have no publishing operation.

The audit has two modes. Checkout mode scans public files and paths except Git
internals and untracked generated caches, bytecode, virtual environments, build
trees and package metadata. If any such file is tracked, it is still checked.
Export mode scans everything except the root Git database. Wheel and source
archive members are strict in both modes: generated caches, links, unsafe paths
and excluded data are rejected. Standard sdist metadata is allowed but scanned.
Use `python tools/audit_release.py dist --mode export` for final artifacts.

The audit also checks an encoded denylist of excluded datasets and personal
paths. The denylist is represented by character codes solely to avoid a
self-match inside the auditor. Additional private terms can be supplied for a
local audit through the comma-separated `QNOISEFIT_AUDIT_EXTRA` environment
variable, without adding them to the repository. Canary tests verify every
forbidden token is detected.
No content under test is hidden or transformed to evade this scan.

The test-only GitHub Actions workflow uses Python 3.10–3.14 across Linux,
Windows and macOS. Its separate packaging job validates the citation and both
archives. It requests read-only repository access and neither publishes nor
uploads artifacts. Configuring the workflow is not evidence that remote jobs
have run: local execution certifies only the interpreter/platform combinations
recorded in the local acceptance files. Passing tests establishes software
behavior, not broad scientific superiority or dataset/licensing rights.

## CPiP documentation and assets

`python tools/generate_api.py --check` rejects a stale API reference. The full
suite checks public parameter/return/error docstrings, the README repository
map, density/CDF/atom formulas, Kraus completeness and fixed asset manifests.
Rebuild the PDF with `python tools/render_manual.py` using the docs extra;
its checksum record also binds the PDF to the current Markdown source.

The example manifest contains only a fixed whitelist of original generated
inputs and expected outputs. The audit independently verifies the manifest
inside each source archive. A changed hash, missing asset or added whitelist
path fails. All text fixtures use LF line endings across operating systems.
Example assets are forbidden in wheels. Numeric comparisons, not raster-byte
equality or runtime equality, determine reproducibility across library versions.
