import json

import numpy as np
import pytest

from qnoisefit.stats.baselines import MagnitudeLaw
from qnoisefit.scoring.response import ThresholdCrossingModel as CrossingModel, transfer_scores


def test_transfer_interpolates_extrapolates_and_clips():
    levels = [0, .01, .05, .1]
    scores = np.array([[.2, .8], [.21, .79], [.25, .75], [.3, .7]])
    np.testing.assert_allclose(transfer_scores(levels, scores, .025)[0], [.225, .775])
    np.testing.assert_allclose(transfer_scores(levels, scores, .2)[0], [.4, .6])
    result, clipped = transfer_scores(levels, scores, 1.)
    np.testing.assert_allclose(result, [1, 0])
    assert clipped == 2


def test_empirical_ties_and_zero_boundary():
    law = MagnitudeLaw.fit([0, .1, .1, .3], "empirical")
    assert law.cdf(.1) == .75
    assert law.cdf(.1, left=True) == .25
    np.testing.assert_allclose(law.ppf([0, .5, 1]), [0, .1, .3])


@pytest.mark.parametrize("family", ["beta", "rmk", "kde"])
def test_law_cdf_quantile_and_boundary_atoms(family):
    rng = np.random.default_rng(11)
    y = np.r_[np.zeros(20), rng.beta(2, 20, 300), np.ones(10)]
    law = MagnitudeLaw.fit(y, family)
    assert law.record["status"] == "ok"
    x = np.linspace(-.1, 1.1, 500)
    assert np.min(np.diff(law.cdf(x))) >= -1e-12
    assert law.cdf(-.1) == 0 and law.cdf(1.1) == 1
    assert law.cdf(0) == pytest.approx(20/330)
    assert law.cdf(1, left=True) == pytest.approx(320/330)
    np.testing.assert_allclose(law.cdf(law.ppf([.2, .5, .8])), [.2, .5, .8], atol=2e-5)


def test_crossing_direction_equality_and_serialization():
    # Constant +.125 shifts: positive shift equal to a below-threshold margin does not cross.
    fitted = CrossingModel("empirical", .5, conditional=False).fit(np.full(20, .25), np.full(20, .375))
    flip, above = fitted.predict(np.array([.25, .375, .4375, .5, .75]))
    np.testing.assert_array_equal(flip, [0, 0, 1, 1, 0])
    np.testing.assert_array_equal(above, [0, 0, 1, 1, 1])
    loaded = CrossingModel.from_dict(json.loads(json.dumps(fitted.to_dict())))
    np.testing.assert_array_equal(loaded.predict(np.array([.25, .4375]))[0], [0, 1])
    down = CrossingModel("empirical", .5, conditional=False).fit(np.full(20, .75), np.full(20, .625))
    np.testing.assert_array_equal(down.predict(np.array([.5, .5625, .625, .75]))[0], [0, 1, 1, 0])


def test_small_cells_keep_native_rows_and_are_prediction_independent():
    s0 = np.r_[np.linspace(.01, .3, 95), [.79, .795, .805, .81, .95]]
    s1 = np.clip(s0+.01, 0, 1)
    model = CrossingModel("empirical", .8).fit(s0, s1)
    before = json.dumps(model.to_dict(), sort_keys=True)
    model.predict(np.array([.01, .795, .805, .999]))
    assert json.dumps(model.to_dict(), sort_keys=True) == before
    for cell in model.cells:
        assert cell["fit_n"] >= 40
        assert len(cell["fit_indices"]) == len(set(cell["fit_indices"]))
        assert cell["positive_mass"]+cell["negative_mass"]+cell["zero_mass"] == pytest.approx(1)


def test_constant_zero_all_families():
    for family in ("empirical", "kde", "beta", "rmk"):
        law = MagnitudeLaw.fit(np.zeros(20), family)
        assert law.ppf(.99) == 0 and law.cdf(0) == 1
        model = CrossingModel(family, .8).fit(np.linspace(0, 1, 20), np.linspace(0, 1, 20))
        flip, above = model.predict(np.array([.79, .8, .81]))
        np.testing.assert_array_equal(flip, [0, 0, 0])
        np.testing.assert_array_equal(above, [0, 0, 1])


def test_kde_adapts_resolution_to_small_noise_scale():
    y = np.random.default_rng(14).beta(2, 10, 500)*1e-4
    law = MagnitudeLaw.fit(y, "kde")
    assert law.record["grid"][-1] < 2e-4
    assert 0 < law.ppf(.99) < 1e-4
