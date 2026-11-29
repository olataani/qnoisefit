"""Group bootstrap and sample efficiency; correlated components stay together."""
from dataclasses import dataclass
import time
import numpy as np
import pandas as pd
from .registry import registry
from .diagnostics import w1_distance, CDFReference


@dataclass
class GroupedErrors:
    """Validated independent groups with explicit identities and sampling unit.

    Parameters
    ----------
    values : tuple of arrays
        Nonempty component arrays, one per independent group.
    group_ids : sequence of str
        Unique identifiers for the independent replicate groups.
    unit : str
        Declared independent sampling unit, such as one trajectory.

    Returns
    -------
    GroupedErrors
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        Distinct group IDs and a declared sampling unit required. Groups must contain finite bounded errors.
    """
    values: tuple
    group_ids: tuple
    unit: str

    def __post_init__(self):
        self.values = tuple(np.asarray(v, dtype=float).reshape(-1) for v in self.values)
        self.group_ids = tuple(map(str, self.group_ids))
        if not self.unit or not self.values or len(self.values) != len(self.group_ids) or len(set(self.group_ids)) != len(self.group_ids):
            raise ValueError('Distinct group IDs and a declared sampling unit required')
        if any(not v.size or not np.isfinite(v).all() or np.any((v < 0)|(v > 1)) for v in self.values):
            raise ValueError('Groups must contain finite bounded errors')

    def pool(self, indices=None):
        """Concatenate observations from the selected groups.

        Parameters
        ----------
        indices : sequence of int or None
            Group positions to pool/subset; None pools all groups where supported.

        Returns
        -------
        ndarray
            Flattened observations; group independence is not inferred.

        Raises
        ------
        IndexError
            A requested group index is out of range.
        ValueError
            An empty index sequence leaves no arrays to concatenate.
        """
        return np.concatenate(self.values if indices is None else [self.values[i] for i in indices])

    def subset(self, indices):
        """Select complete independent groups by position.

        Parameters
        ----------
        indices : sequence of int or None
            Group positions to pool/subset; None pools all groups where supported.

        Returns
        -------
        GroupedErrors
            New grouped sample retaining identifiers and the sampling unit.

        Raises
        ------
        IndexError
            A requested group index is out of range.
        ValueError
            The selected groups are empty or repeat an identifier.
        """
        return GroupedErrors(tuple(self.values[i] for i in indices), tuple(self.group_ids[i] for i in indices), self.unit)


def bootstrap_ci(groups, statistic, *, repetitions=200, confidence=.95, seed=0):
    """Resample complete independent groups and evaluate a statistic.

    Parameters
    ----------
    groups : GroupedErrors
        Independent replicate groups whose component arrays are resampled together.
    statistic : callable
        Finite scalar/vector statistic of pooled resampled observations.
    repetitions : int
        Number of bootstrap replications; minimum is operation-specific.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    dict
        Point estimate, percentile interval and sampling provenance.

    Raises
    ------
    ValueError
        At least two groups, 20 repetitions and confidence in (0,1) required. Bootstrap statistic returned nonfinite values.
    """
    if len(groups.values) < 2 or repetitions < 20 or not 0 < confidence < 1:
        raise ValueError('At least two groups, 20 repetitions and confidence in (0,1) required')
    rng = np.random.default_rng(seed)
    estimates = np.array([statistic(groups.pool(rng.integers(0, len(groups.values), len(groups.values)))) for _ in range(repetitions)])
    if not np.isfinite(estimates).all():
        raise ValueError('Bootstrap statistic returned nonfinite values')
    lo, hi = np.quantile(estimates, [(1-confidence)/2, (1+confidence)/2], axis=0)
    return {'estimate': np.asarray(statistic(groups.pool())).tolist(), 'lower': lo.tolist(), 'upper': hi.tolist(),
            'confidence': confidence, 'repetitions': repetitions, 'groups': len(groups.values),
            'sampling_unit': groups.unit, 'method': 'group percentile bootstrap', 'seed': seed}


def bootstrap_refit(groups, family, *, probabilities=(.5,.95,.99), repetitions=200, confidence=.95, seed=0):
    """Quantile intervals including calibration uncertainty by refitting.

    Parameters
    ----------
    groups : GroupedErrors
        Independent replicate groups whose component arrays are resampled together.
    family : str
        Distribution identifier supported by this fitter; core registry names are listed in the manual.
    probabilities : array_like
        Finite quantile probabilities in [0, 1].
    repetitions : int
        Number of bootstrap replications; minimum is operation-specific.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    dict
        Quantile intervals, uncertainty description and fit-status counts.

    Raises
    ------
    ValueError
        There are fewer than two groups or 20 replicates, confidence is outside (0, 1), the family or quantile levels are invalid, or bootstrap estimates are nonfinite.
    TypeError
        A registered fitting factory returns an object that does not implement FittedLaw.

    Notes
    -----
    Registered bounded-law fits record expected optimization failures as empirical
    fallbacks. Low-level continuous fitters instead propagate fitting errors.
    """
    statuses = []
    def statistic(values):
        fitted = registry.fit(family, values)
        statuses.append(getattr(fitted, 'status', 'plugin'))
        return fitted.ppf(probabilities)
    result = bootstrap_ci(groups, statistic, repetitions=repetitions, confidence=confidence, seed=seed)
    result.update(family=family, probabilities=list(probabilities), uncertainty='calibration groups; every replicate refitted',
                  fit_status_counts={status: statuses.count(status) for status in set(statuses)})
    return result


def bootstrap_diagnostics(groups, model, *, repetitions=200, confidence=.95, seed=0):
    """Held-out group uncertainty, conditional on a frozen calibration fit.

    Parameters
    ----------
    groups : GroupedErrors
        Independent replicate groups whose component arrays are resampled together.
    model : fitted law
        Fitted model exposing the methods required by this operation; no refitting is implicit.
    repetitions : int
        Number of bootstrap replications; minimum is operation-specific.
    confidence : float
        Requested confidence probability, normally strictly between zero and one.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    dict
        W1, mean-error and coverage intervals with group provenance.

    Raises
    ------
    ValueError
        At least two groups, 20 repetitions and confidence in (0,1) required.
    """
    if repetitions < 20 or len(groups.values) < 2 or not 0 < confidence < 1:
        raise ValueError('At least two groups, 20 repetitions and confidence in (0,1) required')
    pooled = groups.pool()
    grid = np.unique(np.r_[np.linspace(0, 1, 1001), np.geomspace(1e-12, 1, 1001), np.quantile(pooled, np.linspace(0, 1, 1001))])
    # Counts remain exact integers below 2**53, stored as float64 to use BLAS
    # rather than slow integer matrix multiplication for group resampling.
    counts = np.array([np.searchsorted(np.sort(v), grid, side='right') for v in groups.values], dtype=float)
    sizes = np.array([v.size for v in groups.values])
    sums = np.array([v.sum() for v in groups.values])
    q99 = float(model.ppf(.99))
    covered = np.array([np.sum(v <= q99) for v in groups.values])
    cdf = model.cdf(grid)
    def metric(weights):
        n = weights@sizes
        empirical = weights@counts/n[:, None]
        return np.column_stack([np.trapezoid(np.abs(empirical-cdf), grid, axis=1), weights@sums/n, weights@covered/n])
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(sizes), np.full(len(sizes), 1/len(sizes)), size=repetitions).astype(float)
    samples = metric(weights)
    point = metric(np.ones((1, len(sizes))))[0]
    bounds = np.quantile(samples, [(1-confidence)/2, (1+confidence)/2], axis=0)
    return {name: {'estimate': float(point[i]), 'lower': float(bounds[0,i]), 'upper': float(bounds[1,i])}
            for i, name in enumerate(('w1','mean_error','coverage99'))} | {
        'confidence': confidence, 'repetitions': repetitions, 'groups': len(sizes), 'sampling_unit': groups.unit,
        'uncertainty': 'test groups conditional on frozen fitted law', 'seed': seed}


def small_sample_efficiency(calibration, test, *, budgets=(5,20,80), families=None, repeats=3, seed=0):
    """Compare laws using nested calibration-group budgets and a fixed test set.

    Parameters
    ----------
    calibration : GroupedErrors
        Calibration groups, disjoint by identifier from held-out groups.
    test : GroupedErrors
        Frozen held-out groups used only for diagnostics.
    budgets : sequence of int
        Numbers of calibration groups to draw, each within the available pool.
    families : sequence of str or None
        Unique family identifiers; None uses the registered defaults.
    repeats : int
        Number of independent draws or bootstrap replications.
    seed : int
        Seed for a local NumPy random generator; does not alter global RNG state.

    Returns
    -------
    DataFrame
        Per-repeat, per-budget, per-family held-out metrics and statuses.

    Raises
    ------
    ValueError
        Calibration and test groups overlap. Positive feasible group budgets and repeats required.
    """
    if set(calibration.group_ids)&set(test.group_ids):
        raise ValueError('Calibration and test groups overlap')
    if repeats < 1 or not budgets or any(not isinstance(n, int) or n < 1 or n > len(calibration.values) for n in budgets):
        raise ValueError('Positive feasible group budgets and repeats required')
    families = registry.names if families is None else tuple(families)
    rng = np.random.default_rng(seed)
    held = test.pool()
    reference = CDFReference.from_samples(held)
    held_q99 = float(np.quantile(held, .99))
    rows = []
    for repeat in range(repeats):
        order = rng.permutation(len(calibration.values))
        for budget in budgets:
            sample = calibration.pool(order[:budget])
            for family in families:
                start = time.perf_counter()
                model = registry.fit(family, sample)
                seconds = time.perf_counter()-start
                q99 = float(model.ppf(.99))
                rows.append({'family': family, 'repeat': repeat, 'calibration_groups': budget, 'calibration_observations': len(sample),
                    'test_groups': len(test.values), 'test_observations': len(held), 'sampling_unit': calibration.unit,
                    'w1': reference.w1(model), 'coverage99': float(np.mean(held <= q99)),
                    'q99_absolute_error': abs(q99-held_q99), 'fit_seconds': seconds,
                    'status': getattr(model,'status','plugin')})
    return pd.DataFrame(rows)
