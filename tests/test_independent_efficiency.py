import numpy as np
from qnoisefit.stats.efficiency import independent_draws, HeldOutReference, compare_sample


def test_distinct_groups_uniform_pixels_and_paired_prefixes():
    groups=np.arange(40*8).reshape(40,8)/320
    values,ids,pixels=independent_draws(groups,maximum_n=20,repeats=200,seed=12)
    assert all(len(set(row))==20 for row in ids)
    np.testing.assert_array_equal(values,groups[ids,pixels])
    assert set(pixels.ravel())==set(range(8))
    # Independent draws repeat observations across repeats, never within a subset.
    assert len(np.unique(ids[:,0]))>30
    assert np.all(np.abs(np.bincount(pixels.ravel(),minlength=8)/pixels.size-1/8)<.03)


def test_coverage_preserves_atoms_and_matches_direct_test_counts():
    from qnoisefit.stats import registry
    train=np.array([0]*10+[.2]*30+[.6]*59+[1.])
    held=np.array([0]*5+[.2]*40+[.7]*50+[1.]*5)
    law=registry.fit('empirical',train)
    ref=HeldOutReference.build(held)
    m=ref.metrics(law)
    for q in (95,99):
        assert m[f'coverage{q}']==np.mean(held<=law.ppf(q/100))


def test_zero_denominator_is_not_fabricated_and_fallback_is_disclosed():
    sample=np.zeros(10)
    rows=compare_sample(sample,HeldOutReference.build(np.zeros(30)),families=('empirical','kde','ola'))
    assert all(np.isnan(r['relative_w1']) and r['zero_empirical_denominator'] for r in rows)
    assert all(not r['beats_empirical'] and r['ties_empirical'] for r in rows)
    assert next(r for r in rows if r['family']=='ola')['fallback']


def test_quantile_coverage_and_pairing_for_real_fits():
    rng=np.random.default_rng(7)
    rows=compare_sample(rng.beta(2,8,30),HeldOutReference.build(rng.beta(2,8,2000)),
                        families=('empirical','kde','beta','ola'))
    assert all(not r['failed'] for r in rows)
    assert all(0<=r['coverage95']<=r['coverage99']<=1 for r in rows)
    control=next(r for r in rows if r['family']=='empirical')
    assert control['relative_w1']==1 and not control['beats_empirical']
    assert all(r['w1_empirical']==control['w1'] for r in rows)


def test_win_interval_matches_independent_scipy_reference(monkeypatch):
    from scipy.stats import binomtest
    from qnoisefit.stats.intervals import wilson_interval as wilson
    for wins in (0,1,100,199,200):
        expected=binomtest(wins,200).proportion_ci(method='wilson')
        np.testing.assert_allclose(wilson(wins,200),[expected.low,expected.high],atol=1e-15)


def _win_rows(conditions=1, always=False):
    import pandas as pd
    rows=[]
    for c in range(conditions):
        for r in range(200):
            win=always or r<100
            rows.append({'application':'synthetic','input':f'condition_{c}','channel':'channel','probability':.1,
                'family':'beta','n':20,'repeat':r,'beats_empirical':win,'beats_kde':win,'ties_empirical':False,
                'ties_kde':False,'relative_w1':.8 if win else 1.2,'w1':.008 if win else .012,
                'coverage95':.95,'coverage99':.99,'fallback':False,'failed':False,'kind':'parametric',
                'zero_empirical_denominator':False})
    return pd.DataFrame(rows)


def test_bootstrap_pairing_does_not_treat_duplicate_conditions_as_new_trials(monkeypatch):
    from qnoisefit.stats.efficiency_summary import summarize_efficiency as summary
    single,_=summary(_win_rows())
    duplicated,_=summary(_win_rows(conditions=6))
    for column in ['win_empirical_lower','win_empirical_upper','win_kde_lower','win_kde_upper']:
        assert single.iloc[0][column]==duplicated.iloc[0][column]
    assert not duplicated.iloc[0].supported_vs_empirical


def test_always_wins_supports_budget_and_retains_coverage(monkeypatch):
    from qnoisefit.stats.efficiency_summary import summarize_efficiency as summary
    aggregate,conditions=summary(_win_rows(always=True))
    assert aggregate.iloc[0].supported_vs_empirical
    assert aggregate.iloc[0].relative_w1_median==.8
    assert conditions.iloc[0].win_empirical_lower>.98
