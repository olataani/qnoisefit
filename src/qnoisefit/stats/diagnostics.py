"""Distribution diagnostics; MATLAB-compatible and refined W1 grids."""
import numpy as np
from dataclasses import dataclass
from scipy.integrate import trapezoid


@dataclass(frozen=True)
class CDFReference:
    """Precompute the unchanged W1 quadrature once for a shared test sample.

    Parameters
    ----------
    grid : ndarray
        Sorted numerical integration or density-evaluation points.
    empirical_cdf : ndarray
        Held-out empirical cumulative probabilities at the grid points.

    Returns
    -------
    CDFReference
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    grid: np.ndarray
    empirical_cdf: np.ndarray

    @classmethod
    def from_samples(cls, y, *, n_grid=2001, adaptive=True):
        """Build a cached held-out empirical CDF and integration grid.

        Parameters
        ----------
        y : array_like
            One-dimensional bounded observations on [0, 1].
        n_grid : int
            Number of base integration-grid points; at least three.
        adaptive : bool
            Augment uniform integration points with boundary and sample-quantile points.

        Returns
        -------
        CDFReference
            Validated reference ready for repeated W1 comparisons.

        Raises
        ------
        ValueError
            W1 requires nonempty finite observations in [0, 1]. n_grid must be at least three.
        """
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or not y.size or not np.isfinite(y).all() or np.any((y < 0)|(y > 1)):
            raise ValueError('W1 requires nonempty finite observations in [0, 1]')
        if n_grid < 3:
            raise ValueError('n_grid must be at least three')
        grid = np.linspace(0, 1, n_grid)
        if adaptive:
            near_zero = np.geomspace(1e-12, 1, n_grid)
            grid = np.unique(np.concatenate([grid, near_zero, 1-near_zero,
                np.quantile(y, np.linspace(0, 1, min(n_grid, len(y))))]))
        empirical = np.searchsorted(np.sort(y), grid, side='right')/len(y)
        return cls(grid, empirical)

    def w1(self, model):
        """Integrate the absolute discrepancy from this cached empirical CDF.

        Parameters
        ----------
        model : fitted law
            Fitted model exposing the methods required by this operation; no refitting is implicit.

        Returns
        -------
        float
            Approximate Wasserstein-1 distance on [0, 1].
        """
        return float(trapezoid(np.abs(self.empirical_cdf-model.cdf(self.grid)), self.grid))


def w1_distance(y, model, *, n_grid=2001, adaptive=True):
    """Approximate the one-dimensional Wasserstein distance by CDF quadrature.

    Parameters
    ----------
    y : array_like
        One-dimensional bounded observations on [0, 1].
    model : fitted law
        Fitted model exposing the methods required by this operation; no refitting is implicit.
    n_grid : int
        Number of base integration-grid points; at least three.
    adaptive : bool
        Augment uniform integration points with boundary and sample-quantile points.

    Returns
    -------
    float
        Integral of the absolute CDF discrepancy over [0, 1].

    Raises
    ------
    ValueError
        W1 requires nonempty finite observations in [0, 1]. n_grid must be at least three.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not y.size or not np.all(np.isfinite(y)) or np.any((y < 0) | (y > 1)):
        raise ValueError("W1 requires nonempty finite observations in [0, 1]")
    if n_grid < 3:
        raise ValueError("n_grid must be at least three")
    grid = np.linspace(0, 1, n_grid)
    if adaptive:
        near_zero = np.geomspace(1e-12, 1, n_grid)
        grid = np.unique(np.concatenate([grid, near_zero, 1-near_zero,
                                         np.quantile(y, np.linspace(0, 1, min(n_grid, len(y))))]))
    empirical = np.searchsorted(np.sort(y), grid, side="right")/len(y)
    return float(trapezoid(np.abs(empirical-model.cdf(grid)), grid))


def fit_diagnostics(y, fit, *, bins=40):
    """Compute continuous-fit W1, binned KL/MAE and information criteria.

    Parameters
    ----------
    y : array_like
        One-dimensional bounded observations on [0, 1].
    fit : FitResult
        Completed continuous fit, including model, likelihood and boundary audit.
    bins : int
        Requested quantile-bin count for descriptive goodness-of-fit diagnostics.

    Returns
    -------
    dict
        Metrics, bin probabilities and interpretation notes.

    Raises
    ------
    ValueError
        The working sample is empty, nonfinite or outside [0, 1], or the bin count cannot form valid quantile bins.
    KeyError
        The fit boundary audit lacks epsilon or policy.

    Notes
    -----
    Registered bounded-law fits record expected optimization failures as empirical
    fallbacks. Low-level continuous fitters instead propagate fitting errors.
    """
    raw = np.asarray(y, dtype=float)
    epsilon = fit.boundary_audit["epsilon"]
    working = np.clip(raw, epsilon, 1-epsilon) if fit.boundary_audit["policy"] == "clip" else raw
    edges = np.unique(np.r_[0., np.quantile(working, np.linspace(0, 1, bins+1)[1:-1], method="hazen"), 1.])
    counts, _ = np.histogram(working, bins=edges)
    empirical = counts/counts.sum()
    probabilities = np.maximum(np.diff(fit.model.cdf(edges)), 0)
    positive = empirical > 0
    bad = np.any(probabilities[positive] <= 0)
    kl = None if bad else float(np.sum(empirical[positive]*np.log(empirical[positive]/probabilities[positive])))
    m2ll = -2*fit.log_likelihood
    k = len(fit.model.parameters)
    return {"w1": w1_distance(working, fit.model), "w1_grid": "uniform + logarithmic + sample quantiles",
            "kl_bins": kl, "kl_status": "infinite: zero model probability" if bad else "finite",
            "mae_bins": float(np.mean(np.abs(empirical-probabilities))),
            "minus2logL": m2ll, "aic": m2ll+2*k, "bic": m2ll+k*np.log(len(working)),
            "information_criteria_note": "Descriptive if observations are dependent",
            "bin_edges": edges.tolist(), "empirical_probabilities": empirical.tolist(),
            "model_probabilities": probabilities.tolist()}
