"""Paired few-observation studies with one scalar per independent group."""
from dataclasses import dataclass
import time
import numpy as np
from .diagnostics import CDFReference
from .registry import registry


@dataclass
class HeldOutReference:
    """Frozen scalar held-out sample and cached CDF diagnostics.

    Parameters
    ----------
    values : ndarray
        Sorted held-out observations; use build to construct the cache.
    cdf : CDFReference
        Cached held-out CDF quadrature.

    Returns
    -------
    HeldOutReference
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    values: np.ndarray
    cdf: CDFReference

    @classmethod
    def build(cls, values, *, n_grid=2001):
        """Cache sorted held-out observations and a W1 quadrature grid.

        Parameters
        ----------
        values : array_like
            Nonempty finite bounded observations on [0, 1].
        n_grid : int
            Number of base integration-grid points; at least three.

        Returns
        -------
        HeldOutReference
            Reusable reference for paired efficiency comparisons.

        Raises
        ------
        ValueError
            The flattened sample is empty, nonfinite or outside [0, 1], or n_grid is below three.
        """
        values = np.asarray(values, dtype=float).reshape(-1)
        return cls(np.sort(values), CDFReference.from_samples(values, n_grid=n_grid))

    def metrics(self, law):
        """Evaluate W1 and quantile coverage on the frozen held-out sample.

        Parameters
        ----------
        law : fitted law
            Frozen distribution with cdf and ppf methods.

        Returns
        -------
        dict
            W1, q95, q99 and empirical coverages.
        """
        q = np.asarray(law.ppf([.95, .99]), dtype=float)
        covered = np.searchsorted(self.values, q, side='right')/len(self.values)
        return {'w1': self.cdf.w1(law), 'q95': float(q[0]), 'q99': float(q[1]),
                'coverage95': float(covered[0]), 'coverage99': float(covered[1])}


def independent_draws(groups, *, maximum_n, repeats, seed):
    """Nested budgets share a random permutation and one component/group.

    Groups may have different sizes. Each group's component is uniform within
    that group, so the estimand gives groups equal weight. Repeats independently
    redraw both the group order and components, conditional on this finite pool.

    Parameters
    ----------
    groups : sequence of array_like
        Nonempty finite bounded component arrays, one per independent replicate.
    maximum_n : int
        Largest feasible independent-group sample budget.
    repeats : int
        Number of independent draws or bootstrap replications.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    tuple of ndarrays
        Drawn values, selected group indices and component indices.

    Raises
    ------
    ValueError
        Feasible group budget and positive repeats required. Nonempty finite bounded groups required.
    """
    values = tuple(np.asarray(v, dtype=float).reshape(-1) for v in groups)
    if not 1 <= maximum_n <= len(values) or repeats < 1:
        raise ValueError('Feasible group budget and positive repeats required')
    if any(not len(v) or not np.isfinite(v).all() or np.any((v < 0)|(v > 1)) for v in values):
        raise ValueError('Nonempty finite bounded groups required')
    rng = np.random.default_rng(seed)
    indices, pixels, samples = [], [], []
    for _ in range(repeats):
        selected = rng.permutation(len(values))[:maximum_n]
        component = np.array([rng.integers(len(values[i])) for i in selected])
        indices.append(selected); pixels.append(component)
        samples.append([values[i][j] for i,j in zip(selected, component)])
    return np.asarray(samples), np.asarray(indices), np.asarray(pixels)


def compare_sample(sample, reference, *, families=None, tie_tolerance=1e-12):
    """Fit each requested law once; retain failures and baseline fallbacks.

    Parameters
    ----------
    sample : array_like
        Bounded calibration sample for this paired comparison.
    reference : HeldOutReference
        Frozen held-out reference used to evaluate every fitted candidate.
    families : sequence of str or None
        Unique family identifiers; None uses the registered defaults.
    tie_tolerance : float
        Absolute W1 difference counted as a tie against a baseline.

    Returns
    -------
    list of dict
        Metrics, parameters, failures, fallbacks and baseline win/tie flags.

    Raises
    ------
    ValueError
        The family list omits empirical or KDE controls.
    RuntimeError
        Either control fails to produce a finite W1; individual candidate failures are instead recorded in result rows.
    """
    families = registry.names if families is None else tuple(families)
    if not {'empirical','kde'}.issubset(families):
        raise ValueError('Paired empirical and KDE controls are required')
    rows = []
    for family in families:
        start = time.perf_counter()
        try:
            law = registry.fit(family, sample)
            content = law.to_dict() if callable(getattr(law,'to_dict',None)) else {}
            record = content.get('record',{})
            metrics = reference.metrics(law)
            if not np.isfinite(list(metrics.values())).all():
                raise ArithmeticError('Nonfinite diagnostic')
            rows.append({'family':family, **metrics, 'status':getattr(law,'status','ok'),
                         'kind':record.get('kind','plugin'), 'failure':'',
                         'parameters':record.get('fit',{}).get('model',{}).get('parameters',[]),
                         'zero_mass':record.get('zero_mass',float(np.mean(sample == 0))),
                         'one_mass':record.get('one_mass',float(np.mean(sample == 1))),
                         'fit_seconds':time.perf_counter()-start})
        except (ValueError, RuntimeError, FloatingPointError, ArithmeticError) as exc:
            rows.append({'family':family, **{k:np.nan for k in ['w1','q95','q99','coverage95','coverage99']},
                         'status':'unhandled_fit_failure','kind':'failed','failure':str(exc),
                         'parameters':[], 'zero_mass':np.nan, 'one_mass':np.nan,
                         'fit_seconds':time.perf_counter()-start})
    control = {r['family']:r for r in rows if r['family'] in ('empirical','kde')}
    if not all(np.isfinite(v['w1']) for v in control.values()):
        raise RuntimeError('Baseline failure invalidates this paired comparison')
    for r in rows:
        r['fallback'] = 'fallback' in r['status']
        r['failed'] = r['kind'] == 'failed' or 'failure' in r['status']
        r['w1_empirical'] = control['empirical']['w1']
        r['w1_kde'] = control['kde']['w1']
        r['relative_w1'] = r['w1']/r['w1_empirical'] if r['w1_empirical'] > 0 else np.nan
        r['zero_empirical_denominator'] = r['w1_empirical'] == 0
        for name in ('empirical','kde'):
            r['beats_'+name] = bool(np.isfinite(r['w1']) and r['w1'] < control[name]['w1']-tie_tolerance)
            r['ties_'+name] = bool(np.isfinite(r['w1']) and abs(r['w1']-control[name]['w1']) <= tie_tolerance)
    return rows
