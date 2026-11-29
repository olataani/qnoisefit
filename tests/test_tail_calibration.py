import numpy as np
import pytest
from scipy.stats import binom

from qnoisefit.stats.models import BoundedModel
from qnoisefit.scoring.tail import (calibrate_upper_tail, order_statistic_rank,
    binomial_upper_bound, paired_rate_difference)


def test_small_sample_has_no_nontrivial_one_percent_rule():
    scores = np.linspace(.1, .9, 40)
    result = calibrate_upper_tail(scores)
    assert result.rank == 41 and result.threshold == 1
    assert not result.predict([0., .5, 1.]).any()


def test_tolerance_order_is_smallest_valid_rank():
    for n in (600, 20000):
        k = order_statistic_rank(n, family_confidence=.95, conditions=13)
        assert binom.sf(k-1, n, .99) <= .05/13
        assert binom.sf(k-2, n, .99) > .05/13
        result = calibrate_upper_tail(np.linspace(0, 1, n), family_confidence=.95, conditions=13)
        assert result.calibration_rate_upper_bound <= .01


@pytest.mark.parametrize("model", [BoundedModel("beta", (.8, 2.)), BoundedModel("rmk", (2., .8)), BoundedModel("rmk", (1000., 1.))])
def test_rank_correction_equivalence_even_when_cdf_saturates(model):
    scores = np.random.default_rng(923).beta(2, 5, 1000)
    for confidence in (None, .95):
        empirical = calibrate_upper_tail(scores, family_confidence=confidence, conditions=13)
        corrected = calibrate_upper_tail(scores, model=model, family_confidence=confidence, conditions=13)
        assert corrected.threshold == empirical.threshold
        assert np.array_equal(corrected.predict(scores), empirical.predict(scores))
    if model.parameters[0] == 1000:
        assert corrected.cdf_level_saturated


def test_ties_are_not_randomly_flagged():
    result = calibrate_upper_tail(np.ones(1000)*.5)
    assert result.calibration_rate == 0
    assert result.predict([.5, .6]).tolist() == [False, True]


def test_test_upper_bound_and_paired_uncertainty():
    assert binomial_upper_bound(0, 600) == pytest.approx(1-.05**(1/600))
    assert binomial_upper_bound(600, 600) == 1
    result = paired_rate_difference([1, 1, 0, 0], [1, 1, 0, 0], repetitions=200)
    assert result["difference"] == result["ci_low"] == result["ci_high"] == 0
    result = paired_rate_difference(np.ones(100), np.zeros(100), repetitions=200)
    assert result["difference"] == result["ci_low"] == result["ci_high"] == 1
    with pytest.raises(ValueError):
        calibrate_upper_tail([np.nan])
    with pytest.raises(ValueError):
        order_statistic_rank(100, conditions=0)
