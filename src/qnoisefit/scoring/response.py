"""Conditional signed changes and threshold-crossing probabilities."""
import numpy as np
from ..stats.baselines import MagnitudeLaw

def transfer_scores(anchor_levels, anchor_scores, target_level):
    """Piecewise-linear response transfer; final segment extrapolates above max.

    Each column is one calibration observation. Only source-level observations are
    accepted; the function never receives a target-level outcome.

    Parameters
    ----------
    anchor_levels : array_like
        Strictly increasing source strengths beginning at zero.
    anchor_scores : array_like
        Source-strength by observation matrix with paired columns.
    target_level : float
        Target noise strength in [0, 1].

    Returns
    -------
    tuple
        Target scores and number of clipped extrapolations.

    Raises
    ------
    ValueError
        Increasing source levels starting at zero required. Expected finite source-level by observation scores. Scores and noise levels must lie on [0,1].
    """
    p = np.asarray(anchor_levels, dtype=float)
    scores = np.asarray(anchor_scores, dtype=float)
    if p.ndim != 1 or len(p) < 2 or np.any(np.diff(p) <= 0) or p[0] != 0:
        raise ValueError("Increasing source levels starting at zero required")
    if scores.ndim != 2 or scores.shape[0] != len(p) or not np.isfinite(scores).all():
        raise ValueError("Expected finite source-level by observation scores")
    if not 0 <= target_level <= 1 or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Scores and noise levels must lie on [0,1]")
    j = int(np.clip(np.searchsorted(p, target_level, side="right")-1, 0, len(p)-2))
    fraction = (target_level-p[j])/(p[j+1]-p[j])
    raw = scores[j]+fraction*(scores[j+1]-scores[j])
    return np.clip(raw, 0, 1), int(np.sum((raw < 0) | (raw > 1)))

def score_bin_edges(threshold):
    """Construct deterministic threshold-focused score-bin edges.

    Parameters
    ----------
    threshold : float
        Decision boundary; scoring utilities use strict greater-than unless a lower tail is specified.

    Returns
    -------
    ndarray
        Unique sorted edges including zero and one.

    Raises
    ------
    ValueError
        Threshold must lie on [0,1].
    """
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must lie on [0,1]")
    return np.unique(np.clip([0., threshold/2, threshold-.05, threshold-.01, threshold, min(1., threshold+.01), 1.], 0, 1))

def bin_members(scores, edges):
    """Assign scores to bins using right-sided boundary membership.

    Parameters
    ----------
    scores : array_like
        Finite scores; bounded-score utilities require values on [0, 1].
    edges : array_like
        Increasing score-bin boundaries.

    Returns
    -------
    ndarray
        Integer bin indices clipped to the available cells.
    """
    return np.clip(np.searchsorted(edges, scores, side="right")-1, 0, len(edges)-2)

class ThresholdCrossingModel:
    """Conditional signed-change model for generic bounded scores.

    Parameters
    ----------
    family : str
        Magnitude-law family: empirical, kde, beta or rmk.
    threshold : float
        Decision boundary; scoring utilities use strict greater-than unless a lower tail is specified.
    conditional : bool
        Fit score-bin-specific signed change laws rather than a single global cell.
    min_cell : int
        Minimum desired cell count; sparse cells borrow nearest ideal-score rows.

    Returns
    -------
    ThresholdCrossingModel
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        A conditional model receives a nonfinite threshold or a threshold outside [0, 1].
    """
    def __init__(self, family, threshold, *, conditional=True, min_cell=40):
        """Initialize the object using the declared configuration.

        Parameters
        ----------
        family : str
            Magnitude-law family: empirical, kde, beta or rmk.
        threshold : float
            Decision boundary; scoring utilities use strict greater-than unless a lower tail is specified.
        conditional : bool
            Fit score-bin-specific signed change laws rather than a single global cell.
        min_cell : int
            Minimum desired cell count; sparse cells borrow nearest ideal-score rows.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.

        Raises
        ------
        ValueError
            A conditional model receives a nonfinite threshold or a threshold outside [0, 1].
        """
        self.family, self.threshold = family, float(threshold)
        self.conditional, self.min_cell = conditional, min_cell
        self.edges = score_bin_edges(threshold) if conditional else np.array([0., 1.])

    def fit(self, ideal_scores, transferred_scores):
        """Fit ThresholdCrossingModel from calibration inputs only.

        Parameters
        ----------
        ideal_scores : array_like
            One-dimensional bounded scores before perturbation.
        transferred_scores : array_like
            Paired bounded scores after perturbation or source-level transfer.

        Returns
        -------
        ThresholdCrossingModel
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            Scores are not matching nonempty finite vectors on [0, 1], or the magnitude family is unsupported.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        s0, s1 = np.asarray(ideal_scores), np.asarray(transferred_scores)
        if s0.ndim != 1 or s0.shape != s1.shape or not len(s0) or not np.isfinite([s0, s1]).all():
            raise ValueError("Paired finite scores required")
        if np.any((s0 < 0) | (s0 > 1) | (s1 < 0) | (s1 > 1)):
            raise ValueError("Scores outside [0,1]")
        delta = s1-s0
        delta[np.abs(delta) < 1e-14] = 0.
        memberships = bin_members(s0, self.edges)
        self.cells = []
        for j in range(len(self.edges)-1):
            selected = np.flatnonzero(memberships == j)
            native_n = len(selected)
            if native_n < min(self.min_cell, len(s0)):
                center = (self.edges[j]+self.edges[j+1])/2
                # Keep native-bin rows; fill from nearest clean scores outside it.
                outside = np.flatnonzero(memberships != j)
                order = outside[np.argsort(np.abs(s0[outside]-center), kind="stable")]
                selected = np.r_[selected, order[:min(self.min_cell, len(s0))-native_n]]
            d = delta[selected]
            cell = {"native_n": native_n, "fit_n": len(d), "fit_indices": selected.tolist(),
                    "positive_mass": float(np.mean(d > 0)), "negative_mass": float(np.mean(d < 0)),
                    "zero_mass": float(np.mean(d == 0))}
            for key, subset in (("positive", d[d > 0]), ("negative", -d[d < 0])):
                cell[key] = MagnitudeLaw.fit(subset, self.family) if len(subset) else None
            self.cells.append(cell)
        return self

    def predict(self, ideal_scores):
        """Predict decision changes and exceedance probabilities from clean scores.

        Parameters
        ----------
        ideal_scores : array_like
            One-dimensional bounded scores before perturbation.

        Returns
        -------
        tuple of ndarrays
            Probability of crossing the threshold and probability of exceeding it.

        Raises
        ------
        ValueError
            Finite clean scores on [0,1] required.
        AttributeError
            The object has not been fitted yet.
        """
        s0 = np.asarray(ideal_scores, dtype=float)
        if s0.ndim != 1 or not np.isfinite(s0).all() or np.any((s0 < 0) | (s0 > 1)):
            raise ValueError("Finite clean scores on [0,1] required")
        # Outcomes remain bounded even when a borrowed magnitude law assigns
        # positive probability to an overshoot. Strict > 1 is impossible.
        if self.threshold == 1.:
            return np.zeros(len(s0)), np.zeros(len(s0))
        bins = bin_members(s0, self.edges)
        pflip = np.zeros(len(s0))
        for j, cell in enumerate(self.cells):
            upward = (bins == j) & (s0 <= self.threshold)
            downward = (bins == j) & (s0 > self.threshold)
            if cell["positive"] is not None:
                pflip[upward] = cell["positive_mass"]*(1-cell["positive"].cdf(self.threshold-s0[upward]))
            if cell["negative"] is not None:
                # A negative shift equal to the margin switches a > threshold decision off.
                pflip[downward] = cell["negative_mass"]*(1-cell["negative"].cdf(s0[downward]-self.threshold, left=True))
        pflip = np.clip(pflip, 0, 1)
        pabove = np.where(s0 > self.threshold, 1-pflip, pflip)
        return pflip, pabove

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.

        Raises
        ------
        AttributeError
            The object has not been fitted yet.
        """
        cells = [{k: v.to_dict() if isinstance(v, MagnitudeLaw) else v for k, v in c.items()} for c in self.cells]
        return {"family": self.family, "threshold": self.threshold, "conditional": self.conditional,
                "min_cell": self.min_cell, "edges": self.edges.tolist(), "cells": cells}

    @classmethod
    def from_dict(cls, content):
        """Restore an object from its serialized mapping.

        Parameters
        ----------
        content : dict
            Serialized fitted-object mapping.

        Returns
        -------
        object
            Reconstructed instance of this class; fitted parameters are not re-estimated.

        Raises
        ------
        KeyError
            Required model or cell fields are missing.
        ValueError
            A conditional model has an invalid threshold.
        """
        obj = cls(content["family"], content["threshold"], conditional=content["conditional"], min_cell=content["min_cell"])
        obj.edges = np.asarray(content["edges"])
        obj.cells = []
        for saved in content["cells"]:
            cell = saved.copy()
            for key in ("positive", "negative"):
                if cell[key] is not None:
                    cell[key] = MagnitudeLaw(**cell[key])
            obj.cells.append(cell)
        return obj
