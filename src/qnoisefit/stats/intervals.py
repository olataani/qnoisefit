"""Intervals for binomial counts and paired repeated estimates."""
import numpy as np
from scipy.stats import norm, t

def wilson_interval(successes,total,confidence=.95):
    """Compute a Wilson score interval for a binomial proportion.

    Parameters
    ----------
    successes : int
        Observed number of successes/exceedances.
    total : int
        Positive number of binomial trials.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.

    Returns
    -------
    tuple of float
        Lower and upper confidence limits clipped to [0, 1].

    Raises
    ------
    ValueError
        Invalid binomial counts.
    """
    if total<=0 or not 0<=successes<=total: raise ValueError('Invalid binomial counts')
    z=norm.ppf((1+confidence)/2);p=successes/total;d=1+z*z/total
    middle=(p+z*z/(2*total))/d
    half=z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/d
    return max(0.,float(middle-half)),min(1.,float(middle+half))

def paired_mean_interval(treatment,control):
    """Compute a paired Student-t interval for the mean metric difference.

    Parameters
    ----------
    treatment : array_like
        First vector of paired repeat-level metric values.
    control : array_like
        Second vector of paired repeat-level metric values.

    Returns
    -------
    dict
        Mean treatment-minus-control difference, 95% limits and pair count; nonfinite inputs yield None estimates.

    Raises
    ------
    ValueError
        At least two paired observations required.
    """
    a=np.asarray(treatment,dtype=float);b=np.asarray(control,dtype=float)
    if a.shape!=b.shape or a.ndim!=1 or len(a)<2: raise ValueError('At least two paired observations required')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {'difference':None,'lower':None,'upper':None,'n_pairs':len(a)}
    delta=a-b;mean=float(delta.mean());half=float(t.ppf(.975,len(a)-1)*delta.std(ddof=1)/np.sqrt(len(a)))
    return {'difference':mean,'lower':mean-half,'upper':mean+half,'n_pairs':len(a)}
