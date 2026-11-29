import numpy as np
import pytest
from scipy.stats import binom
from qnoisefit.stats.tails import TailReference,tolerance_order,tolerance_upper


def test_99_95_tolerance_budget_and_minimal_order():
    assert tolerance_order(298) is None
    assert tolerance_order(299)==299
    k=tolerance_order(1000)
    assert binom.cdf(k-1,1000,.99)>=.95
    assert binom.cdf(k-2,1000,.99)<.95
    assert tolerance_upper(np.linspace(0,.1,20))['bound']==1
    assert tolerance_upper(np.linspace(0,.1,299))['bound']==.1


def test_tail_scores_match_direct_definition_with_atoms():
    y=np.array([[0,0,.2],[.3,.8,1.]])
    b=np.array([0,.2,.5,1.])
    r=TailReference.build(y);m=r.metrics(b)
    direct=np.array([np.mean(np.maximum(.99*(y-q),-.01*(y-q))) for q in b])
    np.testing.assert_allclose(m['pinball'],direct,atol=1e-15)
    np.testing.assert_allclose(m['coverage'],[(y<=q).mean() for q in b])
    assert m['oracle_q']==1


def test_group_bootstrap_preserves_cluster_dependence():
    r=TailReference.build(np.array([[0]*100,[1]*100]))
    ci=r.coverage_intervals([.5],repeats=1000,seed=42)
    np.testing.assert_array_equal(ci[:,0],[0,1])
    with pytest.raises(ValueError): r.metrics([1.1])
    with pytest.raises(ValueError): tolerance_order(0)
