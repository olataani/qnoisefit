import numpy as np
from scipy.integrate import trapezoid
from qnoisefit.stats.api import NoiseModel
from qnoisefit.stats.registry import RegisteredLaw,registry
from qnoisefit.stats.distributions import BoundedDistribution
from qnoisefit.stats.scaling import QuantileGridLaw
from qnoisefit.stats.quantile_precision import grid_quantiles,tail_resolved_probabilities


def test_ola_grid_inverse_matches_existing_with_endpoint_masses():
    q=np.unique(np.r_[np.linspace(0,1,101),1e-12,.2,.9,1-1e-12])
    for rate in (.01,1.,80.,1000.):
        for z,o in [(0.,0.),(.2,.1)]:
            law=RegisteredLaw(NoiseModel('ola',{'kind':'extended_parametric','zero_mass':z,'one_mass':o,
                'fit':{'model':{'name':'ola','parameters':[rate]}}}))
            a=grid_quantiles(law,q)
            central=(q>z+1e-6)&(q<1-o-1e-6)
            np.testing.assert_allclose(a[central],law.ppf(q[central]),rtol=1e-8,atol=1e-10)
            np.testing.assert_array_equal(a[q<=z],0.)
            np.testing.assert_array_equal(a[q>=1-o],1.)
            assert np.all(np.diff(a)>=0)


def test_tail_resolved_grid_removes_artificial_support_tail():
    coarse=np.unique(np.r_[np.linspace(0,1,201),.001,.005,.95,.99,.995,.999])
    fine=tail_resolved_probabilities()
    grid=np.unique(np.r_[np.linspace(0,1,10001),np.geomspace(1e-12,1,10001)])
    for name,params in [('beta',(2.,200.)),('rmk',(100.,2.)),('ola',(200.,))]:
        law=BoundedDistribution(name,params)
        if name=='ola':
            registered=RegisteredLaw(NoiseModel('ola',{'kind':'extended_parametric','zero_mass':0.,'one_mass':0.,'fit':{'model':law.to_dict()}}))
        else:registered=law
        truth=law.cdf(grid)
        errors=[trapezoid(abs(QuantileGridLaw(grid_quantiles(registered,q),q).cdf(grid)-truth),grid) for q in (coarse,fine)]
        assert errors[0]>1e-4
        assert errors[1]<1e-6 and errors[1]<errors[0]/50


def test_other_families_and_fallbacks_keep_native_quantiles():
    for name,y in [('empirical',np.linspace(.01,.1,10)),('ola',np.zeros(10)),('beta',np.linspace(.01,.1,10))]:
        law=registry.fit(name,y);q=np.linspace(0,1,201)
        np.testing.assert_array_equal(grid_quantiles(law,q),law.ppf(q))
