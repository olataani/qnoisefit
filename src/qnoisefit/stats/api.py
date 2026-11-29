"""General statistical modeling of bounded quantum-noise errors.

Inputs are explicitly defined one-dimensional error observations in [0,1].
Boundary atoms are modeled separately. No data-dependent normalization or
automatic model selection is performed.
"""
from dataclasses import dataclass
from pathlib import Path
import time

import numpy as np
import pandas as pd

from .diagnostics import w1_distance, CDFReference
from .distributions import BoundedDistribution, MODEL_INFO, NEW_FAMILIES, fit_distribution
from ..io import save_json
from .baselines import MagnitudeLaw


AVAILABLE_MODELS = ("empirical", "kde", "beta", "rmk")+NEW_FAMILIES


def absolute_errors(reference, observed, *, bound):
    """Absolute paired differences / a caller-specified physical error bound.

    The bound must be determined independently of the evaluation observations.
    The output retains its input shape; pooling/flattening is an explicit caller
    choice. Complex amplitudes are supported, but phase alignment is not inferred.

    Parameters
    ----------
    reference : array_like
        Finite ideal outputs with the same shape as observed.
    observed : array_like
        Noisy outputs with exactly the same shape as the reference.
    bound : float
        Positive physical upper bound fixed independently of evaluation data.

    Returns
    -------
    ndarray
        Bounded errors with the original shape preserved.

    Raises
    ------
    ValueError
        A finite positive error bound is required. Paired finite observations with matching shapes required. Observed error exceeds the declared bound; do not infer a new bound from test data.
    """
    if not np.isfinite(bound) or bound <= 0:
        raise ValueError("A finite positive error bound is required")
    clean, noisy = np.asarray(reference), np.asarray(observed)
    if clean.shape != noisy.shape or not clean.size or not np.isfinite(clean).all() or not np.isfinite(noisy).all():
        raise ValueError("Paired finite observations with matching shapes required")
    errors = np.abs(noisy-clean)/bound
    if np.max(errors) > 1+1e-12:
        raise ValueError("Observed error exceeds the declared bound; do not infer a new bound from test data")
    return np.clip(errors, 0, 1)


@dataclass
class NoiseModel(MagnitudeLaw):
    """General bounded law with endpoint atoms, serialization and explicit empirical fallback.

    Parameters
    ----------
    family : str
        Requested registered family identifier.
    record : dict
        Fitted estimator state inherited from MagnitudeLaw; normally created by fit.

    Returns
    -------
    NoiseModel
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    support = (0., 1.)

    @property
    def n_params(self):
        """Report the declared number of free fitted parameters.

        Returns
        -------
        int or None
            Parameter count; None excludes empirical/KDE laws from parametric information criteria.
        """
        from .registry import RegisteredLaw
        return RegisteredLaw(self).n_params

    @property
    def capabilities(self):
        """Describe supported distribution operations.

        Returns
        -------
        dict
            Boolean flags for CDF, quantiles, density, masses and information criteria.
        """
        from .registry import RegisteredLaw
        return RegisteredLaw(self).capabilities

    def logpdf(self, values):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Log densities; unsupported empirical/grid laws raise a capability error.

        Raises
        ------
        UnsupportedCapability
            The fitted law is empirical (including an empirical fallback) and has no continuous density.
        """
        from .registry import RegisteredLaw
        return RegisteredLaw(self).logpdf(values)

    def logmass(self, values):
        """Evaluate discrete probability masses from CDF jumps.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Log atom probabilities; absent masses give negative infinity.
        """
        from .registry import RegisteredLaw
        return RegisteredLaw(self).logmass(values)

    def loglikelihood(self, values):
        """Sum the mixed-measure likelihood using endpoint masses and interior densities.

        Parameters
        ----------
        values : array_like
            Observed values for the summed mixed-measure log likelihood, with endpoints treated as atoms.

        Returns
        -------
        float
            Total log likelihood; empirical laws are deliberately excluded.

        Raises
        ------
        UnsupportedCapability
            The fitted law is empirical, so a continuous mixed-measure likelihood is unavailable.
        """
        from .registry import RegisteredLaw
        return RegisteredLaw(self).loglikelihood(values)

    @classmethod
    def fit(cls, values, family):
        """Fit NoiseModel from calibration inputs only.

        Parameters
        ----------
        values : array_like
            Nonempty finite bounded observations on [0, 1].
        family : str
            Distribution identifier supported by this fitter; core registry names are listed in the manual.

        Returns
        -------
        NoiseModel
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            The family is unknown or the sample is not a nonempty finite one-dimensional array on [0, 1]. Expected numerical fitting failures are recorded as empirical fallbacks.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        if family in ("empirical", "kde", "beta", "rmk"):
            fitted = MagnitudeLaw.fit(values, family)
            return cls(family, fitted.record)
        if family not in NEW_FAMILIES:
            raise ValueError(f"Unknown noise model {family!r}; choose from {AVAILABLE_MODELS}")
        y = np.asarray(values, dtype=float)
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all() or np.any((y < 0)|(y > 1)):
            raise ValueError("Supply a nonempty 1-D finite error sample on [0,1]")
        interior = y[(y > 0)&(y < 1)]
        if len(y) < 8 or np.ptp(y) < 1e-14 or len(interior) < 8 or np.ptp(interior) < 1e-14:
            base = MagnitudeLaw.fit(y, "empirical")
            base.record.update(requested_family=family, status="shared_small_or_constant_fallback")
            return cls(family, base.record)
        record = {"n": len(y), "requested_family": family, "status": "ok", "kind": "extended_parametric",
                  "zero_mass": float(np.mean(y == 0)), "one_mass": float(np.mean(y == 1))}
        try:
            fitted = fit_distribution(interior, family, boundary_policy="clip")
            record["fit"] = fitted.to_dict()
        except (RuntimeError, ValueError, FloatingPointError) as exc:
            base = MagnitudeLaw.fit(y, "empirical")
            record = base.record | {"requested_family": family, "status": "fit_failure_empirical_fallback", "failure": str(exc)}
        return cls(family, record)

    def cdf(self, values, *, left=False):
        """Evaluate the cumulative distribution function.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.
        left : bool
            Use the left limit P(X < x) instead of the right-continuous CDF P(X <= x).

        Returns
        -------
        ndarray
            Cumulative probabilities with the input shape; left limits are supported only where declared.
        """
        if self.record["kind"] != "extended_parametric":
            return super().cdf(values, left=left)
        x = np.asarray(values, dtype=float)
        r = self.record
        saved = r["fit"]["model"]
        base = BoundedDistribution(saved["name"], tuple(saved["parameters"])).cdf(x)
        result = r["zero_mass"]+(1-r["zero_mass"]-r["one_mass"])*base
        result = np.where(x < 0, 0., np.where(x >= 1, 1., result))
        if left:
            result = np.where(x == 0, 0., np.where(x == 1, 1-r["one_mass"], result))
        return np.clip(result, 0, 1)

    def ppf(self, probabilities):
        """Evaluate the generalized inverse cumulative distribution.

        Parameters
        ----------
        probabilities : array_like
            Finite quantile probabilities in [0, 1].

        Returns
        -------
        ndarray
            Bounded quantiles with the input probability shape.

        Raises
        ------
        ValueError
            Quantile probabilities must lie on [0,1].
        """
        if self.record["kind"] != "extended_parametric":
            return super().ppf(probabilities)
        q = np.asarray(probabilities, dtype=float)
        if not np.isfinite(q).all() or np.any((q < 0)|(q > 1)):
            raise ValueError("Quantile probabilities must lie on [0,1]")
        r = self.record
        saved = r["fit"]["model"]
        z = np.clip((q-r["zero_mass"])/(1-r["zero_mass"]-r["one_mass"]), 0, 1)
        value = BoundedDistribution(saved["name"], tuple(saved["parameters"])).ppf(z)
        return np.where(q <= r["zero_mass"], 0., np.where(q > 1-r["one_mass"], 1., value))

    @classmethod
    def from_dict(cls, saved):
        """Restore an object from its serialized mapping.

        Parameters
        ----------
        saved : dict
            Serialized model mapping produced by to_dict.

        Returns
        -------
        object
            Reconstructed instance of this class; fitted parameters are not re-estimated.

        Raises
        ------
        KeyError
            The serialized mapping lacks family or record.
        ValueError
            The serialized family is not supported.
        """
        if saved["family"] not in AVAILABLE_MODELS:
            raise ValueError("Unknown serialized noise model")
        return cls(saved["family"], saved["record"])


def fit_noise_model(errors, family="beta"):
    """Fit a noise law including explicit zero/one boundary masses.

    Parameters
    ----------
    errors : array_like
        Explicitly defined bounded errors; no data-dependent rescaling is inferred.
    family : str
        Distribution identifier supported by this fitter; core registry names are listed in the manual.

    Returns
    -------
    NoiseModel
        Fitted law; inspect record['status'] before interpretation.

    Raises
    ------
    ValueError
        The family is unknown or errors are not a nonempty finite one-dimensional sample on [0, 1].

    Notes
    -----
    Registered bounded-law fits record expected optimization failures as empirical
    fallbacks. Low-level continuous fitters instead propagate fitting errors.
    """
    return NoiseModel.fit(errors, family)


@dataclass
class NoiseComparison:
    """Fitted laws, held-out diagnostic table and comparison metadata.

    Parameters
    ----------
    models : dict
        Mapping from family names to fitted models.
    metrics : DataFrame
        Per-family diagnostics and fitting-status records.
    metadata : dict or None
        Caller-supplied provenance, sampling-unit and application information.

    Returns
    -------
    NoiseComparison
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    models: dict
    metrics: pd.DataFrame
    metadata: dict

    def save(self, directory):
        """Write fitted models, metrics and metadata into a new directory.

        Parameters
        ----------
        directory : path-like
            Output directory or root directory for relative error artifacts.

        Returns
        -------
        None
            Local files are created; an existing destination is rejected.

        Raises
        ------
        OSError
            A local file cannot be accessed or written.
        """
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=False)
        save_json(path/"models.json", {name: model.to_dict() for name, model in self.models.items()})
        save_json(path/"metadata.json", self.metadata)
        self.metrics.to_csv(path/"comparison.csv", index=False)


def compare_noise_models(calibration_errors, validation_errors, *, families=AVAILABLE_MODELS, metadata=None):
    """Fit only calibration errors and evaluate supplied validation errors.

    Results are not automatically ranked or selected. If used for model selection,
    reserve a separate final test set. IDs/group independence remain caller duties.

    Parameters
    ----------
    calibration_errors : array_like
        Nonempty one-dimensional bounded sample used only for fitting.
    validation_errors : array_like
        Nonempty independent bounded sample used only for evaluating the fitted laws.
    families : sequence of str
        Nonempty unique family identifiers; defaults to all ten AVAILABLE_MODELS. None is not accepted.
    metadata : dict or None
        Caller-supplied provenance, sampling-unit and application information.

    Returns
    -------
    NoiseComparison
        Models, metrics table and provenance; no automatic winner selection.

    Raises
    ------
    ValueError
        Supply a nonempty unique model list. Calibration and validation must be nonempty 1-D errors on [0,1].
    """
    calibration, validation = np.asarray(calibration_errors, dtype=float), np.asarray(validation_errors, dtype=float)
    for values in (calibration, validation):
        if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any((values < 0)|(values > 1)):
            raise ValueError("Calibration and validation must be nonempty 1-D errors on [0,1]")
    if not families or len(set(families)) != len(families):
        raise ValueError("Supply a nonempty unique model list")
    models, rows = {}, []
    reference = CDFReference.from_samples(validation)
    for name in families:
        start = time.perf_counter()
        model = fit_noise_model(calibration, name)
        fit_seconds = time.perf_counter()-start
        q95, q99 = model.ppf([.95, .99])
        models[name] = model
        rows.append({"family": name, "status": model.record["status"],
            "continuous_parameter_count": len(MODEL_INFO[name]) if name in MODEL_INFO else None,
            "calibration_n": len(calibration), "validation_n": len(validation),
            "validation_w1": reference.w1(model), "predicted_q95": q95, "predicted_q99": q99,
            "coverage95": np.mean(validation <= q95), "coverage99": np.mean(validation <= q99), "fit_seconds": fit_seconds})
    context = {"support": [0,1], "boundary_handling": "explicit masses; continuous component only on interior",
        "meaning": "user-defined error samples; no detector, class label or quantum model assumed",
        "selection": "none", "normalization": "none; caller supplies physically interpretable bounded errors",
        "user_metadata": metadata or {}}
    return NoiseComparison(models, pd.DataFrame(rows), context)
