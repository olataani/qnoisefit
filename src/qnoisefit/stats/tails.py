"""Tail diagnostics distinguish quantile estimates from tolerance guarantees."""
from dataclasses import dataclass
import numpy as np
from scipy.stats import binom


def tolerance_order(n, *, content=.99, confidence=.95):
    """Smallest one-based order with a distribution-free IID content guarantee.

    None means even the sample maximum is insufficient. With atoms this is
    conservative. Independence and identical distribution are caller assumptions.

    Parameters
    ----------
    n : int
        Number of observations, or the stored calibration sample size.
    content : float
        Requested population coverage in (0, 1) for the tolerance bound.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.

    Returns
    -------
    int or None
        One-based rank; None means support-only protection is necessary.

    Raises
    ------
    ValueError
        Positive integer sample size required. Content and confidence must lie strictly between 0 and 1.
    """
    if isinstance(n, bool) or int(n)!=n or n<1:
        raise ValueError('Positive integer sample size required')
    if not 0<content<1 or not 0<confidence<1:
        raise ValueError('Content and confidence must lie strictly between 0 and 1')
    k=int(binom.ppf(confidence,int(n),content))+1
    return k if k<=n else None


def tolerance_upper(values, *, content=.99, confidence=.95):
    """Construct an IID one-sided population-content tolerance bound.

    Parameters
    ----------
    values : array_like
        Nonempty finite bounded observations on [0, 1].
    content : float
        Requested population coverage in (0, 1) for the tolerance bound.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.

    Returns
    -------
    dict
        Bound, order, support-only flag, content and confidence.

    Raises
    ------
    ValueError
        The sample is empty, nonfinite or outside [0, 1], or content/confidence is outside (0, 1).
    """
    x=np.asarray(values,float).ravel()
    if not x.size or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('Nonempty finite bounded observations required')
    k=tolerance_order(len(x),content=content,confidence=confidence)
    return {'bound':1. if k is None else float(np.partition(x,k-1)[k-1]),
            'order':k,'support_only':k is None,'content':content,'confidence':confidence}


@dataclass
class TailReference:
    """Equal-size held-out groups: exact marginal coverage and pinball loss.

    Group bootstrap resamples whole groups, never individual components. Its
    intervals condition on the calibration fit; they are not tolerance bounds.

    Parameters
    ----------
    groups : array_like
        Equal-size independent held-out groups; build accepts a vector as singleton groups.
    values : ndarray
        Sorted flattened held-out observations corresponding to groups.
    prefix_sum : ndarray
        Prefix sums of sorted held-out values, beginning with zero.

    Returns
    -------
    TailReference
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    groups: np.ndarray
    values: np.ndarray
    prefix_sum: np.ndarray

    @classmethod
    def build(cls,groups):
        """Cache sorted equal-sized held-out groups and prefix sums.

        Parameters
        ----------
        groups : array_like
            Equal-size independent held-out groups; build accepts a vector as singleton groups.

        Returns
        -------
        TailReference
            Exact empirical coverage/pinball reference.

        Raises
        ------
        ValueError
            Finite equal-size bounded groups required.
        """
        y=np.asarray(groups,float)
        if y.ndim==1: y=y[:,None]
        if y.ndim!=2 or not y.size or not np.isfinite(y).all() or np.any((y<0)|(y>1)):
            raise ValueError('Finite equal-size bounded groups required')
        v=np.sort(y.ravel())
        return cls(np.sort(y,axis=1),v,np.r_[0.,np.cumsum(v)])

    def metrics(self,bounds,*,probability=.99):
        """Evaluate coverage, pinball loss and sharpness for supplied bounds.

        Parameters
        ----------
        bounds : array_like
            Finite candidate upper bounds in [0, 1].
        probability : float
            Tail quantile level in (0, 1), used for pinball loss, undercoverage and the held-out reference quantile.

        Returns
        -------
        dict
            Coverage, pinball loss, undercoverage, excess bound and held-out inverse-CDF quantile.

        Raises
        ------
        ValueError
            Finite bounds and an interior probability required.
        """
        b=np.asarray(bounds,float)
        if not 0<probability<1 or not np.isfinite(b).all() or np.any((b<0)|(b>1)):
            raise ValueError('Finite bounds and an interior probability required')
        n=len(self.values); indices=np.searchsorted(self.values,b,side='right')
        coverage=indices/n
        loss=probability*(self.values.mean()-b)+b*coverage-self.prefix_sum[indices]/n
        oracle=float(np.quantile(self.values,probability,method='inverted_cdf'))
        return {'coverage':coverage,'pinball':np.maximum(loss,0.),
                'undercoverage':np.maximum(probability-coverage,0.),
                'excess_bound':b-oracle,'oracle_q':oracle}

    def coverage_intervals(self,bounds,*,repeats=200,seed=0):
        """Bootstrap complete held-out groups with a frozen fitted bound.

        Parameters
        ----------
        bounds : array_like
            Finite candidate upper bounds in [0, 1].
        repeats : int
            Number of independent draws or bootstrap replications.
        seed : int
            Seed for a local NumPy random generator; does not alter global RNG state.

        Returns
        -------
        ndarray
            Lower/upper 95% coverage endpoints for each requested bound.

        Raises
        ------
        ValueError
            There are fewer than two replicates, or bounds are nonfinite or outside [0, 1].
        """
        b=np.asarray(bounds,float).ravel()
        if repeats<2: raise ValueError('At least two bootstrap replicates required')
        self.metrics(b)
        cdf=np.array([np.searchsorted(g,b,side='right')/len(g) for g in self.groups])
        m=len(cdf); weights=np.random.default_rng(seed).multinomial(m,np.full(m,1/m),size=repeats)/m
        return np.quantile(weights@cdf,[.025,.975],axis=0)


def mean_interval(values, *, repeats=1000,seed=0):
    """Pointwise bootstrap over independent calibration-repeat blocks.

    Parameters
    ----------
    values : array_like
        One finite repeat-level metric per independent calibration-repeat block.
    repeats : int
        Number of independent draws or bootstrap replications.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    tuple
        Mean, lower endpoint and upper endpoint of the pointwise 95% interval.

    Raises
    ------
    ValueError
        Finite repeat-level metrics required.
    """
    x=np.asarray(values,float)
    if x.ndim!=1 or not len(x) or not np.isfinite(x).all():
        raise ValueError('Finite repeat-level metrics required')
    rng=np.random.default_rng(seed)
    means=x[rng.integers(len(x),size=(repeats,len(x)))].mean(axis=1)
    return float(x.mean()),*np.quantile(means,[.025,.975]).tolist()
