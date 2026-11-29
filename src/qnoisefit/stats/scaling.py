"""Shared quantile transport baseline for unseen noise levels; not a physical law."""
from dataclasses import dataclass
import numpy as np
from .registry import registry


@dataclass
class QuantileScaling:
    """Source-level quantile interpolation/extrapolation model.

    Parameters
    ----------
    family : str
        Distribution identifier supported by this fitter; core registry names are listed in the manual.
    levels : ndarray
        Sorted source noise strengths.
    quantiles : ndarray
        Quantile values paired with a probability grid; rows correspond to source strengths when applicable.
    probabilities : array_like
        Finite quantile probabilities in [0, 1].
    rule : str
        Human-readable record of the interpolation convention.

    Returns
    -------
    QuantileScaling
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    family: str
    levels: np.ndarray
    quantiles: np.ndarray
    probabilities: np.ndarray
    rule: str = 'linear quantile interpolation/extrapolation; clipped [0,1]; monotone rearrangement'

    @classmethod
    def fit(cls, samples_by_level, family, *, grid_size=1001):
        """Fit QuantileScaling from calibration inputs only.

        Parameters
        ----------
        samples_by_level : mapping
            Noise strength to bounded calibration sample; at least two distinct source strengths.
        family : str
            Distribution identifier supported by this fitter; core registry names are listed in the manual.
        grid_size : int
            Number of numerical grid points/bins; each implementation checks its minimum.

        Returns
        -------
        QuantileScaling
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            At least two noise levels on [0,1] and grid_size>=101 required.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        levels = np.array(sorted(samples_by_level), dtype=float)
        if len(levels) < 2 or grid_size < 101 or not np.isfinite(levels).all() or np.any((levels < 0)|(levels > 1)):
            raise ValueError('At least two noise levels on [0,1] and grid_size>=101 required')
        probabilities = np.linspace(0,1,grid_size)
        quantiles = np.array([registry.fit(family, samples_by_level[p]).ppf(probabilities) for p in levels])
        return cls(family, levels, quantiles, probabilities)

    def predict(self, level):
        """Predict the bounded error distribution at a requested noise strength.

        Parameters
        ----------
        level : float
            Target noise strength in [0, 1].

        Returns
        -------
        fitted law
            Predicted distribution supporting CDF and quantile diagnostics.

        Raises
        ------
        ValueError
            Noise level must lie on [0,1].
        """
        if not np.isfinite(level) or not 0 <= level <= 1:
            raise ValueError('Noise level must lie on [0,1]')
        right = int(np.clip(np.searchsorted(self.levels, level, side='right'), 1, len(self.levels)-1))
        left = right-1
        fraction = (level-self.levels[left])/(self.levels[right]-self.levels[left])
        q = np.sort(np.clip((1-fraction)*self.quantiles[left]+fraction*self.quantiles[right], 0, 1))
        return QuantileGridLaw(q, self.probabilities)


@dataclass
class QuantileGridLaw:
    """Piecewise-linear quantile distribution with correct plateau atoms.

    Parameters
    ----------
    quantiles : ndarray
        Quantile values paired with a probability grid; rows correspond to source strengths when applicable.
    probabilities : array_like
        Finite quantile probabilities in [0, 1].

    Returns
    -------
    QuantileGridLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    quantiles: np.ndarray
    probabilities: np.ndarray
    support = (0., 1.)
    n_params = None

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
            Probabilities must lie on [0,1].
        """
        p = np.asarray(probabilities, dtype=float)
        if not np.isfinite(p).all() or np.any((p < 0)|(p > 1)):
            raise ValueError('Probabilities must lie on [0,1]')
        return np.interp(p, self.probabilities, self.quantiles)

    def cdf(self, values):
        """Evaluate the cumulative distribution function.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Cumulative probabilities with the input shape; left limits are supported only where declared.
        """
        x = np.asarray(values, dtype=float)
        # Invert the piecewise-linear quantile function. At a plateau, the CDF
        # jumps from its first to its last probability. Interpolating only the
        # last probabilities would incorrectly smear that atom into its left interval.
        upper = np.searchsorted(self.quantiles, x, side='right')
        right = np.clip(upper, 1, len(self.quantiles)-1)
        left = right-1
        width = self.quantiles[right]-self.quantiles[left]
        fraction = np.divide(x-self.quantiles[left], width, out=np.zeros_like(x), where=width > 0)
        value = self.probabilities[left]+fraction*(self.probabilities[right]-self.probabilities[left])
        value = np.where(upper == 0, 0., np.where(upper == len(self.quantiles), 1., value))
        return np.where(np.isnan(x), np.nan, np.clip(value, 0, 1))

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
        NotImplementedError
            Scaling grid supports CDF/quantile diagnostics only.
        """
        raise NotImplementedError('Scaling grid supports CDF/quantile diagnostics only')
