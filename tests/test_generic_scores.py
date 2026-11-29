import numpy as np
import pytest
from qnoisefit.scoring.metrics import binary_metrics, noise_margin
from qnoisefit.scoring.ranking import MarginalLikelihoodRanker, LogisticRanker
from qnoisefit.scoring.response import ThresholdCrossingModel
from qnoisefit.stats.intervals import wilson_interval, paired_mean_interval
from qnoisefit.applications.images.pipeline import simulate, amplitude_encode


@pytest.mark.parametrize('dimension',[1,3,7])
def test_rankers_accept_arbitrary_feature_dimensions(dimension):
    rng=np.random.default_rng(42)
    x=np.r_[rng.beta(2,8,(40,dimension)),rng.beta(8,2,(40,dimension))]
    labels=np.repeat([0,1],40)
    for model in [MarginalLikelihoodRanker('beta'),LogisticRanker(degree=1)]:
        scores=model.fit(x,labels).score(x)
        assert scores.shape==(80,)
        assert np.all((scores>0)&(scores<1))
        assert scores[labels==1].mean()>scores[labels==0].mean()


@pytest.mark.parametrize('threshold',[0.,.001,.04,.5,.995,1.])
def test_crossing_models_cover_the_whole_bounded_support(threshold):
    x=np.linspace(0,1,100)
    model=ThresholdCrossingModel('empirical',threshold).fit(x,np.minimum(x+.1,1))
    flip,above=model.predict(x)
    assert np.isfinite(flip).all() and np.all((above>=0)&(above<=1))
    if threshold==1:assert np.all(above==0)


def test_binary_metrics_and_intervals_are_generic():
    result=binary_metrics([0,0,1,1],[.1,.2,.8,.9],.5)
    assert result['recall']==result['precision']==1
    assert result['positive_prevalence']==.5
    assert noise_margin([.1,.3],[0,1],[.1,.2])['noise_margin']==pytest.approx(2)
    assert paired_mean_interval([2,3,4],[1,2,3])['difference']==1
    lo,hi=wilson_interval(1,100)
    assert lo<.01<hi


def test_procedural_image_pipeline_end_to_end():
    image=np.arange(1,17).reshape(4,4)
    ideal,noisy,errors=simulate(image,'amplitude_damping',.2,repetitions=10,rng=np.random.default_rng(1))
    assert np.linalg.norm(ideal)==pytest.approx(1)
    assert noisy.shape==errors.shape==(10,16)
    assert np.all((errors>=0)&(errors<=1))
    np.testing.assert_allclose(ideal,amplitude_encode(image))
