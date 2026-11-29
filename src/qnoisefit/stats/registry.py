"""Extensible fitted-law contract; capabilities are explicit, not fabricated."""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable
import numpy as np
from .api import AVAILABLE_MODELS, NoiseModel
from .distributions import MODEL_INFO, BoundedDistribution


@runtime_checkable
class FittedLaw(Protocol):
    """Runtime-checkable structural contract for fitted bounded distributions.

    Returns
    -------
    FittedLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    support: tuple
    n_params: int | None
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

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        ...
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

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        ...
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

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        ...


class UnsupportedCapability(NotImplementedError):
    """Raised when a law has no meaningful continuous-density operation.

    Returns
    -------
    UnsupportedCapability
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    pass


@dataclass
class RegisteredLaw:
    """logpdf is the continuous density; atom probabilities use logmass.

    A density at a boundary atom is not its probability. Mixed log-likelihood
    uses logmass at 0/1 and logpdf in the interior. Empirical likelihoods are
    intentionally excluded from continuous likelihood/AIC comparisons.

    Parameters
    ----------
    model : fitted law
        Fitted model exposing the methods required by this operation; no refitting is implicit.

    Returns
    -------
    RegisteredLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    model: NoiseModel
    support = (0., 1.)

    @property
    def n_params(self):
        """Report the declared number of free fitted parameters.

        Returns
        -------
        int or None
            Parameter count; None excludes empirical/KDE laws from parametric information criteria.
        """
        if self.model.record['kind'] == 'empirical' or self.model.family == 'kde':
            return None
        # A prespecified three-component mixture has two free atom weights,
        # including when their fitted values lie on the simplex boundary.
        return len(MODEL_INFO[self.model.family])+2

    @property
    def capabilities(self):
        """Describe supported distribution operations.

        Returns
        -------
        dict
            Boolean flags for CDF, quantiles, density, masses and information criteria.
        """
        empirical = self.model.record['kind'] == 'empirical'
        return {'cdf': True, 'ppf': True, 'logpdf': not empirical,
                'logmass': True, 'parametric_information_criteria': self.n_params is not None}

    @property
    def status(self):
        """Report fitting and fallback status.

        Returns
        -------
        str
            Recorded estimator status; inspect it before comparing families.
        """
        return self.model.record['status']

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
        return self.model.cdf(values, left=left)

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
            Any quantile probability is nonfinite or outside [0, 1].
        """
        return self.model.ppf(probabilities)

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
        with np.errstate(divide='ignore'):
            return np.log(np.maximum(0., self.cdf(values)-self.cdf(values, left=True)))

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
            An empirical CDF has no continuous density; use CDF diagnostics.
        """
        r = self.model.record
        if r['kind'] == 'empirical':
            raise UnsupportedCapability('An empirical CDF has no continuous density; use CDF diagnostics')
        x = np.asarray(values, dtype=float)
        if r['kind'] == 'kde':
            grid, cdf = np.asarray(r['grid']), np.asarray(r['cdf'])
            bins = np.clip(np.searchsorted(grid, x, side='right')-1, 0, len(grid)-2)
            density = np.diff(cdf)[bins]/np.diff(grid)[bins]
            density = np.where((x >= grid[0]) & (x < grid[-1]), density, 0.)
            with np.errstate(divide='ignore'):
                base = np.log(density)
        else:
            saved = r['fit']['model']
            base = BoundedDistribution(saved['name'], tuple(saved['parameters'])).logpdf(x)
        with np.errstate(divide='ignore'):
            result = base+np.log(1-r['zero_mass']-r['one_mass'])
        return np.where((x > 0)&(x < 1), result, -np.inf)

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
            Empirical and continuous likelihoods are not comparable.
        """
        if not self.capabilities['logpdf']:
            raise UnsupportedCapability('Empirical and continuous likelihoods are not comparable')
        x = np.asarray(values, dtype=float)
        return float(np.sum(np.where((x == 0)|(x == 1), self.logmass(x), self.logpdf(x))))

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return self.model.to_dict()


class ModelRegistry:
    """Application-independent mapping of names to fitting factories.

    Returns
    -------
    ModelRegistry
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    def __init__(self):
        """Initialize the object using the declared configuration.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.
        """
        self._factories = {}

    def register(self, name, fit, *, replace=False):
        """Register a fitting factory under a unique name.

        Parameters
        ----------
        name : str
            Distribution identifier in this model registry.
        fit : callable
            Factory accepting a bounded observation array and returning a FittedLaw instance.
        replace : bool
            Permit replacement of an existing registered identifier.

        Returns
        -------
        None
            The registry is updated.

        Raises
        ------
        ValueError
            The name is empty, fit is not callable, or the name is already registered and replace is False.
        """
        if not isinstance(name, str) or not name or not callable(fit):
            raise ValueError('A nonempty name and fitting callable are required')
        if name in self._factories and not replace:
            raise ValueError(f'Model {name!r} already registered')
        self._factories[name] = fit

    def fit(self, name, values):
        """Fit the named factory on calibration inputs and validate its contract.

        Parameters
        ----------
        name : str
            Distribution identifier in this model registry.
        values : array_like
            Nonempty finite bounded observations on [0, 1].

        Returns
        -------
        FittedLaw
            Factory result implementing the fitted-law protocol; inspect its
            fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            The model name is unregistered, or its fitting factory rejects the sample.
        TypeError
            The factory result does not implement support, n_params, logpdf, cdf and ppf.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        if name not in self._factories:
            raise ValueError(f'Unknown model {name!r}; available: {self.names}')
        result = self._factories[name](values)
        if not isinstance(result, FittedLaw):
            raise TypeError('Model must implement support, n_params, logpdf, cdf and ppf')
        return result

    @property
    def names(self):
        """List registered fitting factories in registration order.

        Returns
        -------
        tuple of str
            Available model identifiers.
        """
        return tuple(self._factories)


registry = ModelRegistry()
for _name in AVAILABLE_MODELS:
    registry.register(_name, lambda y, name=_name: RegisteredLaw(NoiseModel.fit(y, name)))
