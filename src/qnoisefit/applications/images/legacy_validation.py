"""Validate fixed-parameter evaluations and refitting against saved MATLAB data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...stats.diagnostics import w1_distance
from .matlab_reference import MatlabReference, fingerprint
from ...stats.models import BoundedModel, fit_model
from ...io import save_json, environment_versions


def validate_matlab(data_file, results_file, output_dir, *, checkpoint_file=None,
                    pooled_file=None, all_conditions=True, refit=True, progress=print):
    """Compare Beta/RMK evaluations with caller-supplied reference archives.

    Parameters
    ----------
    data_file : path-like
        Caller-supplied MATLAB v7.3 fit-data archive.
    results_file : path-like
        Caller-supplied MATLAB v7.3 fit-summary archive.
    output_dir : path-like
        New or empty directory for validation tables and provenance.
    checkpoint_file : path-like or None
        Optional checkpoint archive checked against merged results.
    pooled_file : path-like or None
        Optional pooled summary archive; no fitted parameters are assumed.
    all_conditions : bool
        Evaluate every archive condition rather than only the first.
    refit : bool
        Refit Beta/RMK for the first condition as an optimizer comparison.
    progress : callable or None
        Progress-message sink; None disables progress output.

    Returns
    -------
    dict
        Pass flags, tolerances, refits, archive hashes and version provenance; CSV/JSON reports are also written.

    Raises
    ------
    FileExistsError
        Validation output directory must be empty.
    OSError
        A local file cannot be accessed or written.
    """
    target = Path(output_dir)
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Validation output directory must be empty")
    target.mkdir(parents=True, exist_ok=True)
    rows, refits, consistency = [], [], {}
    with MatlabReference(data_file) as data, MatlabReference(results_file) as results:
        n_models, n_levels, n_channels, n_images = results.file["fit_summary"].shape
        if checkpoint_file:
            with MatlabReference(checkpoint_file) as checkpoint:
                for key in ("W1", "KL", "MAE", "m2LL", "AIC", "BIC", "success"):
                    consistency[key] = bool(np.array_equal(checkpoint.file[key+"_new"][()], results.file[key+"_all"][()][-2:]))
        if pooled_file:
            with MatlabReference(pooled_file) as pooled:
                consistency["pooled_record_count"] = int(pooled.file["success_pooled"].size)
                consistency["pooled_all_marked_successful"] = bool(np.all(pooled.file["success_pooled"][()]))
                consistency["pooled_note"] = "Summary metrics only; fitted parameters are not stored in this file"
        indices = [(i, c, e) for i in range(n_images) for c in range(n_channels) for e in range(n_levels)]
        if not all_conditions:
            indices = indices[:1]
        for index, (i, c, e) in enumerate(indices):
            condition = data.condition(i, c, e)
            y = condition["y"].ravel()
            for name in ("beta", "rmk"):
                saved = results.fit(name, i, c, e)
                parameters = tuple(saved["theta_hat"].ravel())
                model = BoundedModel(name, parameters)
                expected_ll = float(saved["minus2logL"].item())
                actual_ll = float(-2*np.sum(model.logpdf(np.clip(y, 1e-12, 1-1e-12))))
                expected_w1 = float(saved["W1"].item())
                actual_w1 = w1_distance(y, model, adaptive=False)
                ll_ok = bool(np.isclose(actual_ll, expected_ll, rtol=1e-10, atol=1e-6))
                w1_ok = bool(np.isclose(actual_w1, expected_w1, rtol=1e-8, atol=1e-10))
                rows.append({"image": condition["image"], "channel": condition["channel"],
                    "eta": float(condition["eta"].item()), "model": name, "n": len(y),
                    "saved_minus2logL": expected_ll, "python_minus2logL": actual_ll,
                    "ll_relative_error": abs(actual_ll-expected_ll)/max(1, abs(expected_ll)),
                    "saved_W1": expected_w1, "python_W1": actual_w1,
                    "w1_absolute_error": abs(actual_w1-expected_w1), "passed": ll_ok and w1_ok})
                if refit and index == 0:
                    fitted = fit_model(y, name)
                    # Parameter convergence can differ across equivalent optimizers.
                    # Compare both parameters and the likelihood at the recovered optimum.
                    param_ok = bool(np.allclose(fitted.model.parameters, parameters, rtol=2e-4, atol=1e-6))
                    loss_ok = bool(abs(-2*fitted.log_likelihood-expected_ll)/len(y) < 1e-7)
                    refits.append({"model": name, "saved_parameters": list(parameters),
                        "python_parameters": list(fitted.model.parameters), "passed": param_ok and loss_ok,
                        "minus2logL_difference_per_sample": (-2*fitted.log_likelihood-expected_ll)/len(y),
                        "fit": fitted.to_dict()})
            if progress and (index % 12 == 0 or index == len(indices)-1):
                progress(f"Validated {index+1}/{len(indices)} MATLAB conditions")
    table = pd.DataFrame(rows)
    table.to_csv(target/"matlab_comparison.csv", index=False)
    checks = [v for v in consistency.values() if isinstance(v, bool)]
    passed = bool(table.passed.all() and all(r["passed"] for r in refits) and all(checks))
    summary = {"passed": passed, "condition_count": len(rows)//2, "model_evaluations": len(rows),
               "fixed_parameter_passes": int(table.passed.sum()), "refits": refits,
               "file_consistency": consistency, "versions": environment_versions(),
               "tolerances": {"likelihood_relative": 1e-10, "likelihood_absolute": 1e-6,
                              "w1_relative": 1e-8, "w1_absolute": 1e-10, "refit_parameters_relative": 2e-4},
               "sources": [{"path": str(p), "sha256": fingerprint(p)}
                           for p in (data_file, results_file, checkpoint_file, pooled_file) if p]}
    save_json(target/"validation_summary.json", summary)
    return summary

