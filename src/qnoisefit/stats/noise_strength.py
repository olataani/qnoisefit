"""Bounded reference scaling and joint log-noise-strength likelihood models.

No application/observable assumptions are made here. The p=0 point prediction
assumes a channel-only error definition that vanishes for an ideal execution.
"""
from dataclasses import dataclass
import numpy as np
from scipy import optimize, special
from .distributions import BoundedDistribution
from .registry import registry


def _level(p):
    if not np.isfinite(p) or not 0 <= p <= 1:
        raise ValueError('Noise strength must be finite and lie on [0,1]')
    return float(p)


@dataclass
class ScaledLaw:
    """Distribution of a reference error multiplied by a ratio and clipped to [0, 1].

    Parameters
    ----------
    base : fitted law
        Source distribution used by the transformation.
    ratio : float
        Nonnegative multiplicative error scale; values exceeding one saturate at the support boundary.

    Returns
    -------
    ScaledLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    base: object
    ratio: float
    support = (0., 1.)

    @property
    def n_params(self):
        """Report the declared number of free fitted parameters.

        Returns
        -------
        int or None
            Parameter count; None excludes empirical/KDE laws from parametric information criteria.
        """
        return self.base.n_params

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
        x = np.asarray(values, dtype=float)
        if self.ratio == 0:
            return np.where(np.isnan(x), np.nan, (x > 0 if left else x >= 0).astype(float))
        z = x/self.ratio
        # Registered laws expose left limits; generic continuous laws do not.
        if left:
            try: result = self.base.cdf(z, left=True)
            except TypeError: result = self.base.cdf(np.nextafter(z, -np.inf))
        else: result = self.base.cdf(z)
        return np.where(x < 0, 0., np.where(x > 1 if left else x >= 1, 1., result))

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
            Invalid probabilities.
        """
        q = np.asarray(probabilities, dtype=float)
        if not np.isfinite(q).all() or np.any((q < 0)|(q > 1)):
            raise ValueError('Invalid probabilities')
        return np.minimum(1., self.ratio*self.base.ppf(q))

    def logpdf(self, values):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Continuous log densities with the input shape; discrete atom masses are excluded.

        Raises
        ------
        NotImplementedError
            The underlying law does not support a continuous density (including empirical laws).
        """
        x = np.asarray(values, dtype=float)
        if not self.ratio: return np.full_like(x, -np.inf)
        return np.where((x > 0)&(x < 1), self.base.logpdf(x/self.ratio)-np.log(self.ratio), -np.inf)

    @property
    def saturation_mass(self):
        """Measure the probability mass at the upper support after scaling.

        Returns
        -------
        float
            Probability of the clipped output being exactly one.
        """
        return float(1-self.cdf(1., left=True))

    @property
    def overflow_mass(self):
        """Measure strict overflow beyond one before clipping.

        Returns
        -------
        float
            Probability that the scaled source error exceeds one.
        """
        return 0. if not self.ratio else float(1-self.base.cdf(1/self.ratio))


@dataclass
class ReferenceScaling:
    """One-source proportional error-scaling model; an assumption, not a physical law.

    Parameters
    ----------
    base : fitted law
        Source distribution used by the transformation.
    reference_level : float
        Strictly positive source noise strength in (0, 1].
    family : str
        Distribution identifier supported by this fitter; core registry names are listed in the manual.

    Returns
    -------
    ReferenceScaling
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    base: object
    reference_level: float
    family: str

    @classmethod
    def fit(cls, samples, reference_level, family):
        """Fit ReferenceScaling from calibration inputs only.

        Parameters
        ----------
        samples : array_like
            Calibration observations; independent held-out outcomes must be supplied separately.
        reference_level : float
            Strictly positive source noise strength in (0, 1].
        family : str
            Distribution identifier supported by this fitter; core registry names are listed in the manual.

        Returns
        -------
        ReferenceScaling
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            reference_level is not in (0, 1], the family is unknown, or samples are not a nonempty finite one-dimensional array on [0, 1].

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        if _level(reference_level) <= 0: raise ValueError('Positive reference required')
        return cls(registry.fit(family, samples), float(reference_level), family)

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
            The target noise strength is nonfinite or outside [0, 1].
        """
        return ScaledLaw(self.base, _level(level)/self.reference_level)


@dataclass
class EndpointLaw:
    """Mixture of endpoint atoms and a bounded continuous law.

    Parameters
    ----------
    continuous : BoundedDistribution
        Interior continuous distribution for an endpoint mixture.
    masses : ndarray
        Probabilities of zero, the continuous interior, and one, in that order.

    Returns
    -------
    EndpointLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    continuous: BoundedDistribution
    masses: np.ndarray  # zero, interior, one
    support = (0., 1.)

    @property
    def n_params(self):
        """Report the declared number of free fitted parameters.

        Returns
        -------
        int or None
            Parameter count; None excludes empirical/KDE laws from parametric information criteria.
        """
        return self.continuous.n_params+2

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
        x = np.asarray(values, dtype=float)
        z, w, o = self.masses
        r = z+w*self.continuous.cdf(x)
        r = np.where(x < 0, 0., np.where(x >= 1, 1., r))
        if left: r = np.where(x == 0, 0., np.where(x == 1, 1-o, r))
        return r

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
            Invalid probabilities.
        """
        q = np.asarray(probabilities, dtype=float)
        if not np.isfinite(q).all() or np.any((q < 0)|(q > 1)): raise ValueError('Invalid probabilities')
        z, w, o = self.masses
        if w == 0: return np.where(q <= z, 0., 1.)
        r = self.continuous.ppf(np.clip((q-z)/w, 0, 1))
        return np.where(q <= z, 0., np.where(q > 1-o, 1., r))

    def logpdf(self, values):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Continuous log densities with the input shape; discrete atom masses are excluded.
        """
        x = np.asarray(values, dtype=float)
        with np.errstate(divide='ignore'):
            return np.where((x > 0)&(x < 1), np.log(self.masses[1])+self.continuous.logpdf(x), -np.inf)


def sufficient_statistics(values):
    """Collect endpoint counts and continuous sufficient statistics.

    Parameters
    ----------
    values : array_like
        Nonempty finite bounded observations on [0, 1].

    Returns
    -------
    ndarray
        Counts of zero/interior/one, sum log(y), sum log(1-y), and sum odds.

    Raises
    ------
    ValueError
        Nonempty bounded errors required.
    """
    y = np.asarray(values, dtype=float).ravel()
    if not y.size or not np.isfinite(y).all() or np.any((y < 0)|(y > 1)):
        raise ValueError('Nonempty bounded errors required')
    interior = np.clip(y[(y > 0)&(y < 1)], 1e-12, 1-1e-12)
    return np.array([sum(y == 0), len(interior), sum(y == 1),
        np.log(interior).sum(), np.log1p(-interior).sum(), (interior/(1-interior)).sum()])


def continuous_objective(theta, design, stats, family):
    """Mean negative log likelihood up to parameter-independent constants.

    Parameters
    ----------
    theta : ndarray
        Candidate regression coefficients in the documented parameterization.
    design : ndarray
        Two-column regression design: intercept and centered log strength.
    stats : ndarray
        Per-strength sufficient-statistic rows from sufficient_statistics.
    family : str
        Continuous response family: beta or ola.

    Returns
    -------
    tuple
        Mean negative log likelihood (up to constants) and coefficient gradient.
    """
    n = stats[:, 1]; scale = n.sum()
    if family == 'beta':
        mu = special.expit(design@theta[:2]); phi = np.exp(design@theta[2:])
        a, b = mu*phi, (1-mu)*phi
        loss = (n*special.betaln(a,b)-(a-1)*stats[:,3]-(b-1)*stats[:,4]).sum()/scale
        ga = n*(special.digamma(a)-special.digamma(phi))-stats[:,3]
        gb = n*(special.digamma(b)-special.digamma(phi))-stats[:,4]
        grad = np.r_[design.T@(phi*mu*(1-mu)*(ga-gb)), design.T@(a*ga+b*gb)]/scale
    else:
        lograte = design@theta; rate = np.exp(lograte)
        terms = np.stack([7*lograte, np.log(6)+4*lograte, np.full_like(lograte,np.log(5040))],axis=1)
        norm = special.logsumexp(terms,axis=1)
        weights = np.exp(terms-norm[:,None])
        expected_shape = weights@np.array([1.,4.,8.])
        loss = (n*(norm-8*lograte)+rate*stats[:,5]).sum()/scale
        grad = design.T@(rate*stats[:,5]-n*expected_shape)/scale
    return float(loss), grad


@dataclass
class LogStrengthRegression:
    """Joint Beta/Ola likelihood with parameter trends in log noise strength.

    Parameters
    ----------
    family : str
        Continuous response family: beta or ola.
    coefficients : ndarray
        Fitted continuous-response coefficients in centered log noise strength.
    log_center : float
        Mean source log strength used to center the design.
    mass_coefficients : ndarray
        Multinomial-logit coefficients for active endpoint/interior categories.
    active_categories : ndarray
        Observed category indices: zero=0, interior=1, one=2.
    fit_info : dict
        Optimization status, source levels and boundary diagnostics.

    Returns
    -------
    LogStrengthRegression
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    family: str
    coefficients: np.ndarray
    log_center: float
    mass_coefficients: np.ndarray
    active_categories: np.ndarray
    fit_info: dict

    @classmethod
    def fit(cls, samples_by_level, family):
        """Fit LogStrengthRegression from calibration inputs only.

        Parameters
        ----------
        samples_by_level : mapping
            Noise strength to bounded calibration sample; at least two distinct source strengths.
        family : str
            Continuous response family: beta or ola.

        Returns
        -------
        LogStrengthRegression
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            Two positive source levels required. Joint regression supports Beta and Ola. At least eight interior errors required.
        RuntimeError
            Joint continuous MLE did not converge. Endpoint MLE did not converge.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        levels = np.array(sorted(samples_by_level),dtype=float)
        if len(levels) < 2 or np.any(levels <= 0): raise ValueError('Two positive source levels required')
        for p in levels: _level(p)
        if family not in ('beta','ola'): raise ValueError('Joint regression supports Beta and Ola')
        stats = np.array([sufficient_statistics(samples_by_level[p]) for p in levels])
        if stats[:,1].sum() < 8: raise ValueError('At least eight interior errors required')
        center = np.log(levels).mean(); design = np.column_stack([np.ones(len(levels)),np.log(levels)-center])
        if family == 'beta':
            starts = [np.array([m,0.,phi,0.]) for m,phi in [(-4,5),(-2,3),(-6,7)]]
            bounds = [(-20,20),(-8,8),(-15,25),(-8,8)]
        else:
            rate = max(stats[:,1].sum()/max(stats[:,5].sum(),1e-30),1e-10)
            starts = [np.array([np.log(rate)+d,0.]) for d in (0.,1.5)]
            bounds = [(-20,30),(-8,8)]
        trials = [optimize.minimize(continuous_objective,x,args=(design,stats,family),jac=True,
            method='L-BFGS-B',bounds=bounds,options={'maxiter':2000,'ftol':1e-12,'gtol':1e-7}) for x in starts]
        good = [r for r in trials if r.success and np.isfinite(r.fun)]
        if not good: raise RuntimeError('Joint continuous MLE did not converge')
        best = min(good,key=lambda r:r.fun)
        active = np.flatnonzero(stats[:,:3].sum(axis=0)>0)
        counts = stats[:,active]; total=counts.sum()
        if len(active)>1:
            def mass_objective(v):
                coef=v.reshape(len(active)-1,2)
                logits=np.column_stack([np.zeros(len(levels)),design@coef.T])
                logprob=logits-special.logsumexp(logits,axis=1)[:,None]
                loss=-np.sum(counts*logprob)/total
                grad=((np.exp(logprob)*counts.sum(axis=1)[:,None]-counts)[:,1:].T@design)/total
                return float(loss),grad.ravel()
            result=optimize.minimize(mass_objective,np.zeros((len(active)-1)*2),jac=True,method='L-BFGS-B',
                bounds=[(-30,30)]*((len(active)-1)*2),options={'ftol':1e-12,'gtol':1e-8,'maxiter':2000})
            if not result.success: raise RuntimeError('Endpoint MLE did not converge')
            masscoef=result.x.reshape(len(active)-1,2)
            mass_bound=bool(np.any(np.abs(result.x)>29.999))
        else: masscoef=np.zeros((0,2)); mass_bound=False
        hit=bool(any(abs(x-a)<1e-4 or abs(x-b)<1e-4 for x,(a,b) in zip(best.x,bounds)))
        info={'source_levels':levels.tolist(),'objective':float(best.fun),'converged':True,
            'continuous_bound_hit':hit,'mass_bound_hit':mass_bound,'n_scalar':int(stats[:,:3].sum()),
            'n_coefficients':len(best.x)+masscoef.size,'interior_clip':1e-12}
        return cls(family,best.x,center,masscoef,active,info)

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
            The target noise strength is nonfinite or outside [0, 1], or predicted continuous parameters are nonfinite/nonpositive.
        """
        p=_level(level)
        if p==0: return ScaledLaw(BoundedDistribution('beta',(1.,1.)),0.)
        x=np.array([1.,np.log(p)-self.log_center])
        if self.family=='beta':
            mu=special.expit(x@self.coefficients[:2]); phi=np.exp(x@self.coefficients[2:])
            parameters=(mu*phi,(1-mu)*phi)
        else: parameters=(np.exp(x@self.coefficients),)
        probs=special.softmax(np.r_[0.,self.mass_coefficients@x])
        masses=np.zeros(3); masses[self.active_categories]=probs
        return EndpointLaw(BoundedDistribution(self.family,tuple(parameters)),masses)

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {'family':self.family,'coefficients':self.coefficients.tolist(),'log_center':float(self.log_center),
            'mass_coefficients':self.mass_coefficients.tolist(),'active_categories':self.active_categories.tolist(),
            'fit_info':self.fit_info}
