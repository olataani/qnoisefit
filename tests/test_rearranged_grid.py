import numpy as np
from qnoisefit.stats.quantile_precision import RearrangedGridLaw
from qnoisefit.stats.quantile_precision import source_resolved_probabilities,grid_quantiles,source_quantile_pair,transport_from_pair
from qnoisefit.stats.registry import registry
from qnoisefit.stats.registry import RegisteredLaw
from qnoisefit.stats.api import NoiseModel


def test_nonuniform_triangle_rearranges_to_uniform():
    law=RearrangedGridLaw.build([0,1,0],[0,.1,1])
    x=np.linspace(0,1,101)
    np.testing.assert_allclose(law.cdf(x),x,atol=1e-14)
    np.testing.assert_allclose(law.ppf(x),x,atol=1e-14)


def test_clipping_retains_exact_boundary_atoms():
    law=RearrangedGridLaw.build([0,2,0],[0,.1,1])
    assert law.cdf(.5)==.25
    assert law.cdf(1)==1 and law.ppf(.99)==1
    law=RearrangedGridLaw.build([-1,1],[0,1])
    assert law.cdf(0)==.5 and law.ppf(.25)==0
    np.testing.assert_allclose(law.cdf([.1,.5,.9]),[.55,.75,.95])


def test_density_sweep_preserves_small_terms_after_large_cancellation():
    v=np.array([0,1,1e-16,2e-16,.8]);p=np.array([0,.2,.5,.9,1])
    law=RearrangedGridLaw.build(v,p);x=np.array([.01,.2,.7])
    lo=np.minimum(v[:-1],v[1:]);hi=np.maximum(v[:-1],v[1:])
    brute=(np.diff(p)[:,None]*np.clip((x-lo[:,None])/(hi-lo)[:,None],0,1)).sum(axis=0)
    np.testing.assert_allclose(law.cdf(x),brute,atol=1e-14)
    assert np.all(np.diff(law.cdf(np.linspace(0,1,1000)))>=0)


def test_empirical_step_anchors_preserve_boundary_atom():
    base=registry.fit('empirical',np.r_[np.full(5,.1),np.ones(5)])
    p=source_resolved_probabilities([base])
    law=RearrangedGridLaw.build(grid_quantiles(base,p),p)
    np.testing.assert_allclose(law.cdf([.1,.3,.9,1.]),[.5,.5,.5,1.],atol=1e-14)


def test_clipped_constant_has_correct_actual_quantile_endpoints():
    for values,point in [([-1,-2],0.),([2,3],1.)]:
        law=RearrangedGridLaw.build(values,[0,1])
        np.testing.assert_array_equal(law.ppf([0,.5,1]),np.full(3,point))
        np.testing.assert_array_equal(law.cdf([-np.inf,np.inf]),[0,1])


def test_pair_grid_requires_only_provided_source_laws():
    left=registry.fit('empirical',[0,0,.1,.2,.3,.4,.5,.6,.7,.8])
    right=registry.fit('empirical',np.linspace(.1,.9,10))
    p,a,b=source_quantile_pair(left,right)
    np.testing.assert_array_equal(a,grid_quantiles(left,p))
    np.testing.assert_array_equal(b,grid_quantiles(right,p))
    assert .2 in p and np.nextafter(.2,1.) in p


def test_exact_empirical_transport_preserves_rank_probabilities():
    a=registry.fit('empirical',[0,.2,.6,1.])
    b=registry.fit('empirical',[0,.1,.5,.9])
    law=transport_from_pair(a,b,2.)
    np.testing.assert_allclose(law.cdf([0,.3,.41,.9]),[.5,.5,.75,1.])
    assert law.ppf(.99)==.8
    rng=np.random.default_rng(9)
    x=np.sort(rng.beta(2,40,100));y=np.sort(rng.beta(2,20,100))
    law=transport_from_pair(registry.fit('empirical',x),registry.fit('empirical',y),-.5)
    assert law.cdf(.0261)==.74


def test_empirical_inverse_uses_cdf_steps_without_probability_times_n_rounding():
    law=registry.fit('empirical',np.linspace(0,.5,100))
    cuts=np.arange(1,100)/100
    q=np.unique(np.r_[cuts,np.nextafter(cuts,0),np.nextafter(cuts,1)])
    values=grid_quantiles(law,q)
    assert np.all(law.cdf(values)>=q)
    assert np.all(law.cdf(np.nextafter(values,-np.inf))<q)


def test_kde_plateau_grid_reconstructs_disconnected_density():
    law=RegisteredLaw(NoiseModel('kde',{'kind':'kde','grid':[0,.1,.2,.8,.9,1.],
        'cdf':[0,.5,.5,.5,1.,1.],'zero_mass':0.,'one_mass':0.,'status':'ok'}))
    p=source_resolved_probabilities([law]);mapped=RearrangedGridLaw.build(grid_quantiles(law,p),p)
    x=np.linspace(0,1,1001)
    np.testing.assert_allclose(mapped.cdf(x),law.cdf(x),atol=1e-10)
