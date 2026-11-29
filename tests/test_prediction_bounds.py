import numpy as np
import pytest
from qnoisefit.stats.prediction_bounds import prediction_upper
from qnoisefit.stats.tails import tolerance_upper


def test_marginal_99_differs_from_99_95_tolerance():
    assert prediction_upper(np.linspace(0,.1,98))['support_only']
    assert prediction_upper(np.linspace(0,.1,99))['bound']==.1
    x=np.linspace(0,.1,100)
    assert prediction_upper(x)['order']==100
    assert prediction_upper(x)['bound']==.1
    assert tolerance_upper(x)['bound']==1


def test_prediction_order_has_correct_exact_rank_coverage():
    for n in (10,20,50,99,100,200,299,1000):
        for q in (.8,.9,.95,.99):
            result=prediction_upper(np.linspace(0,.5,n),coverage=q)
            k=result['order']
            if k is not None:
                assert k/(n+1)>=q
                assert (k-1)/(n+1)<q
    with pytest.raises(ValueError):prediction_upper([np.nan])
    with pytest.raises(ValueError):prediction_upper([.2],coverage=1)
