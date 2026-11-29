import numpy as np
import pytest
from scipy.optimize import check_grad
from qnoisefit.stats.noise_strength import (ReferenceScaling, ScaledLaw, LogStrengthRegression,
    continuous_objective, sufficient_statistics)
from qnoisefit.stats.distributions import BoundedDistribution


@pytest.mark.parametrize('family,theta',[('beta',[-2,.2,3,-.1]),('ola',[3,-.7])])
def test_likelihood_gradient(family,theta):
    rng=np.random.default_rng(12)
    stats=np.array([sufficient_statistics(rng.beta(2,15,300)) for _ in range(3)])
    design=np.column_stack([np.ones(3),[-1.,0.,1.]])
    f=lambda t: continuous_objective(t,design,stats,family)
    assert check_grad(lambda t:f(t)[0],lambda t:f(t)[1],np.array(theta))<2e-5


def test_reference_saturation_and_zero():
    law=ScaledLaw(BoundedDistribution('beta',(1.,1.)),2.)
    assert law.cdf(.5)==pytest.approx(.25)
    assert law.cdf(1)==1 and law.cdf(1,left=True)==pytest.approx(.5)
    assert law.saturation_mass==pytest.approx(.5) and law.overflow_mass==pytest.approx(.5)
    np.testing.assert_allclose(law.ppf([.1,.8]),[.2,1])
    zero=ScaledLaw(law.base,0.)
    assert zero.cdf(0)==1 and zero.cdf(0,left=True)==0


@pytest.mark.parametrize('family',['beta','ola'])
def test_joint_recovers_unseen_distribution(family):
    rng=np.random.default_rng(73)
    def truth(p):
        if family=='beta': return BoundedDistribution('beta',(2.,2./p-2.))
        return BoundedDistribution('ola',(10/p,))
    samples={p:truth(p).ppf(rng.uniform(size=2000)) for p in (.03,.08,.2)}
    fit=LogStrengthRegression.fit(samples,family)
    # Beta mean exactly p; precision 2/p is log-linear, while logit(p) is only
    # approximately log-linear in this range. Compare distribution, not coefficients.
    x=np.linspace(0,.5,200)
    assert np.max(np.abs(fit.predict(.05).cdf(x)-truth(.05).cdf(x)))<.06
    assert fit.predict(0).cdf(0)==1


def test_atoms_and_generic_registry():
    y=np.r_[np.zeros(30),np.linspace(.01,.2,100),np.ones(4)]
    fit=LogStrengthRegression.fit({.1:y,.2:y},'beta')
    law=fit.predict(.15)
    assert law.cdf(0)==pytest.approx(30/134,abs=1e-6)
    assert 1-law.cdf(1,left=True)==pytest.approx(4/134,abs=1e-6)
    for family in ('empirical','beta','rmk','ola','kde'):
        scaled=ReferenceScaling.fit(y,.1,family).predict(.2)
        assert np.all(np.diff(scaled.cdf(np.linspace(-.1,1.1,100)))>=-1e-12)


def test_rejects_invalid_source_levels():
    with pytest.raises(ValueError): LogStrengthRegression.fit({0:[.1]*10,.2:[.2]*10},'beta')
    with pytest.raises(ValueError): ReferenceScaling.fit([.1]*10,0,'beta')
