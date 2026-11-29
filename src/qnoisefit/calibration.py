"""Optional reference-quantile thresholds for any real-valued score."""
from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class ScoreThreshold:
    """Empirical reference-quantile threshold for arbitrary real scores.

    Parameters
    ----------
    threshold : float
        Decision boundary; scoring utilities use strict greater-than unless a lower tail is specified.
    tail : str
        upper or lower; chooses strict greater-than or less-than decisions.
    target_rate : float
        Requested reference exceedance rate in (0, 1).
    reference_n : int
        Number of calibration observations used to choose the threshold.
    observed_reference_rate : float
        Measured exceedance fraction on the reference sample.

    Returns
    -------
    ScoreThreshold
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    threshold: float
    tail: str
    target_rate: float
    reference_n: int
    observed_reference_rate: float

    def predict(self, scores):
        """Apply the stored strict upper/lower-tail decision rule.

        Parameters
        ----------
        scores : array_like
            Finite scores; bounded-score utilities require values on [0, 1].

        Returns
        -------
        ndarray of bool
            One decision per supplied score.

        Raises
        ------
        ValueError
            Finite scores required.
        """
        x = np.asarray(scores, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError('Finite scores required')
        return x > self.threshold if self.tail == 'upper' else x < self.threshold

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {**asdict(self), 'comparison': '>' if self.tail == 'upper' else '<',
                'note': 'Reference quantile target; no guarantee of future exceedance rate'}


def calibrate_score(reference_scores, *, target_rate=.01, tail='upper'):
    """Choose an empirical reference quantile for a real-valued score.

    Parameters
    ----------
    reference_scores : array_like
        Independent calibration scores from a fixed scoring function.
    target_rate : float
        Requested reference exceedance rate in (0, 1).
    tail : str
        upper or lower; chooses strict greater-than or less-than decisions.

    Returns
    -------
    ScoreThreshold
        Strict upper/lower-tail rule; no future-rate guarantee is implied.

    Raises
    ------
    ValueError
        Finite nonempty reference scores, a valid tail and rate in (0,1) required.
    """
    x = np.asarray(reference_scores, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or tail not in ('upper','lower') or not 0 < target_rate < 1:
        raise ValueError('Finite nonempty reference scores, a valid tail and rate in (0,1) required')
    threshold = float(np.quantile(x, 1-target_rate if tail == 'upper' else target_rate,
                                 method='higher' if tail == 'upper' else 'lower'))
    rate = float(np.mean(x > threshold if tail == 'upper' else x < threshold))
    return ScoreThreshold(threshold, tail, target_rate, len(x), rate)

