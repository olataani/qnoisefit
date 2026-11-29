"""Distribution-free upper-tail correction for fixed scalar bounded scores.

A fitted, strictly increasing Beta/RMK CDF preserves score ranks. Calibrating
its PIT values and mapping the chosen order statistic back therefore gives
exactly the corresponding empirical score threshold. We use the original
score as the canonical threshold to avoid CDF saturation/inversion roundoff.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np
from scipy.stats import beta as beta_distribution, binom

from ..stats.models import BoundedModel


def _scores(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("Supply nonempty finite reference scores in [0, 1]")
    return values


def order_statistic_rank(n, *, target_rate=.01, family_confidence=None, conditions=1):
    """One-based rank for marginal conformal or a simultaneous tolerance bound.

    For tolerance control, choose the smallest k with
    P(Binomial(n, 1-alpha) >= k) <= (1-confidence)/conditions.
    Under IID reference scores, this gives P(exceedance rate > alpha) <= delta per
    condition; the union bound covers all declared conditions. Dependence
    between conditions is permitted. Temporal dependence among rows is not.
    Rank n+1 means the known upper support 1, i.e. flag no observations.

    Parameters
    ----------
    n : int
        Number of observations, or the stored calibration sample size.
    target_rate : float
        Requested reference exceedance rate in (0, 1).
    family_confidence : float or None
        Simultaneous tolerance confidence; None requests marginal conformal calibration.
    conditions : int
        Number of predeclared conditions for a union-bound tolerance correction.

    Returns
    -------
    int
        One-based rank; n+1 requests the known upper support.

    Raises
    ------
    ValueError
        Invalid sample size or target exceedance rate. conditions must be a positive integer. family_confidence must lie in (0, 1).
    """
    if not isinstance(n, (int, np.integer)) or n < 1 or not 0 < target_rate < 1:
        raise ValueError("Invalid sample size or target exceedance rate")
    if not isinstance(conditions, (int, np.integer)) or conditions < 1:
        raise ValueError("conditions must be a positive integer")
    if family_confidence is None:
        return min(n+1, int(math.ceil((n+1)*(1-target_rate))))
    if not 0 < family_confidence < 1:
        raise ValueError("family_confidence must lie in (0, 1)")
    delta = (1-family_confidence)/conditions
    low, high = 1, n+1
    while low < high:
        middle = (low+high)//2
        if binom.sf(middle-1, n, 1-target_rate) <= delta:
            high = middle
        else:
            low = middle+1
    return low


@dataclass(frozen=True)
class TailCalibration:
    """Order-statistic threshold and calibration-guarantee metadata.

    Parameters
    ----------
    threshold : float
        Decision boundary; scoring utilities use strict greater-than unless a lower tail is specified.
    n : int
        Number of observations, or the stored calibration sample size.
    rank : int
        One-based calibration order statistic; n+1 selects upper support.
    target_rate : float
        Requested reference exceedance rate in (0, 1).
    calibration_rate : float
        Observed strict exceedance fraction in the calibration sample.
    method : str
        Recorded estimation or calibration method.
    family_confidence : float or None
        Simultaneous tolerance confidence; None requests marginal conformal calibration.
    conditions : int
        Number of predeclared conditions for a union-bound tolerance correction.
    per_condition_failure_bound : float or None
        Binomial bound for exceeding the target population tail rate.
    calibration_rate_upper_bound : float or None
        Tolerance upper bound on population tail probability, not a post-selection test CI.
    model_name : str or None
        Name of the optional prefitted continuous score law.
    model_parameters : tuple or None
        Parameters of the optional prefitted score law.
    raw_model_threshold : float or None
        Uncorrected fitted quantile retained for comparison.
    calibrated_cdf_level : float or None
        Prefitted model CDF evaluated at the empirical order-statistic threshold.
    cdf_level_saturated : bool
        Whether the model CDF rounded to exactly zero or one at the threshold.

    Returns
    -------
    TailCalibration
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    threshold: float
    n: int
    rank: int
    target_rate: float
    calibration_rate: float
    method: str
    family_confidence: float | None
    conditions: int
    per_condition_failure_bound: float | None
    calibration_rate_upper_bound: float | None
    model_name: str | None
    model_parameters: tuple | None
    raw_model_threshold: float | None
    calibrated_cdf_level: float | None
    cdf_level_saturated: bool

    def predict(self, scores):
        """Apply the calibrated strict upper-tail decision rule.

        Parameters
        ----------
        scores : array_like
            Finite scores; bounded-score utilities require values on [0, 1].

        Returns
        -------
        ndarray of bool
            True exactly where a score exceeds the stored threshold.

        Raises
        ------
        ValueError
            Scores are empty, nonfinite, not one-dimensional or outside [0, 1].
        """
        return _scores(scores) > self.threshold

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return asdict(self)


def calibrate_upper_tail(reference_scores, *, model=None, target_rate=.01,
                         family_confidence=None, conditions=1):
    """Correct a pre-fitted model using an independent reference split.

    No fit occurs here. The caller must keep model-fitting and calibration
    data separate and supply scores from a fixed scoring function.

    Parameters
    ----------
    reference_scores : array_like
        Independent calibration scores from a fixed scoring function.
    model : fitted law
        Fitted model exposing the methods required by this operation; no refitting is implicit.
    target_rate : float
        Requested reference exceedance rate in (0, 1).
    family_confidence : float or None
        Simultaneous tolerance confidence; None requests marginal conformal calibration.
    conditions : int
        Number of predeclared conditions for a union-bound tolerance correction.

    Returns
    -------
    TailCalibration
        Order-statistic threshold and optional prefitted-model diagnostics.

    Raises
    ------
    ValueError
        Reference scores are invalid, target_rate or family_confidence is outside (0, 1), or conditions is not a positive integer.
    TypeError
        model is neither a prefitted BoundedModel nor None.
    """
    scores = _scores(reference_scores)
    if model is not None and not isinstance(model, BoundedModel):
        raise TypeError("model must be a pre-fitted BoundedModel or None")
    n = len(scores)
    rank = order_statistic_rank(n, target_rate=target_rate,
                               family_confidence=family_confidence, conditions=conditions)
    threshold = float(np.partition(scores, rank-1)[rank-1]) if rank <= n else 1.
    confidence = family_confidence
    failure = None if confidence is None else float(binom.sf(rank-1, n, 1-target_rate))
    # Distribution of the population tail beyond an order statistic; ties
    # with strict > are conservative. This is NOT a post-selection binomial CI.
    upper = None
    if confidence is not None:
        upper = (float(beta_distribution.ppf(1-(1-confidence)/conditions, n+1-rank, rank))
                 if rank <= n else 0.)
    cdf_level = float(model.cdf(threshold)) if model is not None else None
    return TailCalibration(threshold, n, rank, target_rate, float(np.mean(scores > threshold)),
        "tolerance_guard" if confidence is not None else "split_conformal",
        confidence, conditions, failure, upper,
        None if model is None else model.name, None if model is None else model.parameters,
        None if model is None else float(model.ppf(1-target_rate)), cdf_level,
        cdf_level is not None and cdf_level in (0., 1.))


def binomial_upper_bound(successes, n, *, confidence=.95):
    """One-sided Clopper-Pearson upper bound for a FROZEN rule on test rows.

    Parameters
    ----------
    successes : int
        Observed number of successes/exceedances.
    n : int
        Number of observations, or the stored calibration sample size.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.

    Returns
    -------
    float
        Upper confidence bound on the binomial event probability.

    Raises
    ------
    ValueError
        Invalid binomial count or confidence.
    """
    if not isinstance(n, (int, np.integer)) or n < 1 or not isinstance(successes, (int, np.integer)) or not 0 <= successes <= n or not 0 < confidence < 1:
        raise ValueError("Invalid binomial count or confidence")
    return 1. if successes == n else float(beta_distribution.ppf(confidence, successes+1, n-successes))


def paired_rate_difference(predictions, reference, *, repetitions=2000, seed=1742, confidence=.95):
    """Exact distribution of the ordinary paired bootstrap for a binary rate.

    Resample counts of delta=-1,0,+1 using a multinomial. This is identical
    in distribution to resampling paired rows but uses constant memory.

    Parameters
    ----------
    predictions : array_like
        Binary predictions paired with the reference predictions.
    reference : array_like
        Paired binary baseline predictions, with the same shape as predictions.
    repetitions : int
        Number of bootstrap replications; minimum is operation-specific.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.

    Returns
    -------
    dict
        Difference, confidence limits, discordant count and replication count.

    Raises
    ------
    ValueError
        Supply paired binary predictions. Invalid bootstrap settings.
    """
    a, b = np.asarray(predictions), np.asarray(reference)
    if a.ndim != 1 or a.shape != b.shape or not len(a) or not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("Supply paired binary predictions")
    if repetitions < 100 or not 0 < confidence < 1:
        raise ValueError("Invalid bootstrap settings")
    delta = a.astype(int)-b.astype(int)
    counts = np.bincount(delta+1, minlength=3)
    sampled = np.random.default_rng(seed).multinomial(len(a), counts/len(a), size=repetitions)
    boot = (sampled[:, 2]-sampled[:, 0])/len(a)
    low, high = np.quantile(boot, [(1-confidence)/2, (1+confidence)/2])
    return {"difference": float(delta.mean()), "ci_low": float(low), "ci_high": float(high),
            "discordant_n": int(np.count_nonzero(delta)), "bootstrap_repetitions": repetitions}
