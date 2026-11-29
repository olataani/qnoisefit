"""Marginal IID prediction bounds, distinct from population tolerance bounds."""
import math
import numpy as np


def prediction_upper(values, *, coverage=.99):
    """One-sided order-statistic prediction bound for a new exchangeable scalar.

    The guarantee averages over calibration samples and the next observation.
    It is not a statement that 95% of fitted bounds cover 99% of a population.
    The known upper support is used when the required rank exceeds n.

    Parameters
    ----------
    values : array_like
        Nonempty finite bounded observations on [0, 1].
    coverage : float
        Requested marginal predictive coverage, strictly between zero and one.

    Returns
    -------
    dict
        Bound, order, support-only flag and marginal guarantee description.

    Raises
    ------
    ValueError
        Nonempty finite bounded observations required. Coverage must lie strictly between 0 and 1.
    """
    x=np.asarray(values,float).ravel()
    if not len(x) or not np.isfinite(x).all() or np.any((x<0)|(x>1)):
        raise ValueError('Nonempty finite bounded observations required')
    if not np.isfinite(coverage) or not 0<coverage<1:
        raise ValueError('Coverage must lie strictly between 0 and 1')
    rank=math.ceil((len(x)+1)*coverage)
    support_only=rank>len(x)
    return {'bound':1. if support_only else float(np.partition(x,rank-1)[rank-1]),
            'order':None if support_only else rank,'support_only':support_only,
            'coverage':coverage,'guarantee':'marginal exchangeable prediction'}
