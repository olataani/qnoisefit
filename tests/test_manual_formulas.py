"""Independent formulas from the user manual, not snapshots of implementation."""
import math
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta as beta_function, gammainc, ndtr
from scipy.stats import binom

from qnoisefit.stats.distributions import BoundedDistribution
from qnoisefit.stats.registry import registry, UnsupportedCapability
from qnoisefit.noise import Channel, execute
from qnoisefit.errors import (phase_aligned_amplitude, phase_aligned_amplitude_stable,
                              fidelity_change, total_variation)
from qnoisefit.stats.api import absolute_errors
from qnoisefit.stats.tails import TailReference, tolerance_order
from qnoisefit.stats.prediction_bounds import prediction_upper
from qnoisefit.stats.diagnostics import w1_distance
from qnoisefit.stats.resampling import GroupedErrors, bootstrap_ci
from qnoisefit.stats.scaling import QuantileScaling
from qnoisefit.scoring.ranking import bound_rank_score


PARAMETERS = {'beta': (2.3, 4.1), 'rmk': (3., 1.7), 'ola': (2.5,),
    'power': (1.7,), 'topp_leone': (1.7,), 'kumaraswamy': (2.3, 1.7),
    'mk': (1.2, 2.3), 'logit_normal': (-.8, .7)}


def manual_formula(name, x, parameters):
    a = parameters[0]
    if name == 'beta':
        b = parameters[1]
        return x**(a-1)*(1-x)**(b-1)/beta_function(a, b)
    if name == 'rmk':
        b = parameters[1]; t = math.exp(-a*x/(1-x))
        return a*b*t*(1-t)**(b-1)/(1-x)**2
    if name == 'ola':
        z = x/(1-x)
        return a**8*(1+z**3+z**7)*math.exp(-a*z)/((a**7+6*a**4+5040)*(1-x)**2)
    if name == 'power': return a*x**(a-1)
    if name == 'topp_leone': return 2*a*(1-x)*(x*(2-x))**(a-1)
    if name == 'kumaraswamy':
        b = parameters[1]; return a*b*x**(a-1)*(1-x**a)**(b-1)
    if name == 'mk':
        b = parameters[1]; t = math.exp(-a*(1-x)/x)
        return a*b*t*(1-t)**(b-1)/x**2
    mu, sigma = parameters
    return math.exp(-.5*((math.log(x/(1-x))-mu)/sigma)**2)/(sigma*math.sqrt(2*math.pi)*x*(1-x))


@pytest.mark.parametrize('name', PARAMETERS)
def test_manual_density_normalization_cdf_and_inverse(name):
    parameters = PARAMETERS[name]
    law = BoundedDistribution(name, parameters)
    density = lambda x: manual_formula(name, x, parameters)
    assert quad(density, 0, 1, epsabs=1e-10)[0] == pytest.approx(1., abs=2e-8)
    for x in (.07, .3, .72, .93):
        assert law.pdf(x) == pytest.approx(density(x), rel=2e-10, abs=1e-12)
        assert law.cdf(x) == pytest.approx(quad(density, 0, x, epsabs=1e-10)[0], abs=2e-8)
    q = np.array([.001, .1, .5, .99, .999])
    np.testing.assert_allclose(law.cdf(law.ppf(q)), q, atol=2e-10)


def test_empirical_is_discrete_and_kde_density_has_unit_mass():
    y = np.random.default_rng(90).beta(2, 5, 100)
    law = registry.fit('empirical', y)
    np.testing.assert_allclose(law.cdf([.1, .3]), [(y <= .1).mean(), (y <= .3).mean()])
    assert np.exp(law.logmass(y)).sum() == pytest.approx(1.)
    with pytest.raises(UnsupportedCapability): law.logpdf(y)
    kde = registry.fit('kde', y)
    r = kde.model.record
    edges = np.asarray(r['grid']); width = np.diff(edges)
    mid = (edges[:-1]+edges[1:])/2
    masses = np.exp(kde.logpdf(mid))*width
    assert masses.sum() == pytest.approx(1., abs=1e-12)
    np.testing.assert_allclose(np.r_[0, np.cumsum(masses)], kde.cdf(edges), atol=2e-12)
    np.testing.assert_allclose(kde.cdf(mid), np.cumsum(masses)-masses/2, atol=2e-12)


@pytest.mark.parametrize('family', registry.names)
def test_endpoint_atom_accounting(family):
    y = np.r_[np.zeros(10), np.ones(5), np.random.default_rng(91).beta(2, 5, 60)]
    law = registry.fit(family, y)
    assert law.cdf(0) == pytest.approx(10/75)
    assert 1-law.cdf(1, left=True) == pytest.approx(5/75)
    if family == 'empirical':
        assert np.exp(law.logmass(np.unique(y))).sum() == pytest.approx(1.)
    elif family == 'kde':
        e = np.asarray(law.model.record['grid'])
        integral = np.sum(np.exp(law.logpdf((e[:-1]+e[1:])/2))*np.diff(e))
        assert integral+15/75 == pytest.approx(1., abs=1e-10)
    else:
        integral = quad(lambda x: float(np.exp(law.logpdf(x))), 0, 1, epsabs=1e-8)[0]
        assert integral+15/75 == pytest.approx(1., abs=1e-7)


@pytest.mark.parametrize('name', ['amplitude_damping', 'phase_damping', 'phase_flip', 'depolarizing'])
@pytest.mark.parametrize('p', [0., .02, .3, 1.])
def test_manual_kraus_sets_are_trace_preserving(name, p):
    I = np.eye(2); X = np.array([[0, 1], [1, 0]])
    Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1])
    expected = {
        'amplitude_damping': [np.diag([1, np.sqrt(1-p)]), np.array([[0, np.sqrt(p)], [0, 0]])],
        'phase_damping': [np.diag([1, np.sqrt(1-p)]), np.diag([0, np.sqrt(p)])],
        'phase_flip': [np.sqrt(1-p)*I, np.sqrt(p)*Z],
        'depolarizing': [np.sqrt(1-p)*I, np.sqrt(p/3)*X, np.sqrt(p/3)*Y, np.sqrt(p/3)*Z]}[name]
    actual = Channel(name, p).kraus()
    np.testing.assert_allclose(actual, expected, atol=1e-14)
    np.testing.assert_allclose(sum(k.conj().T@k for k in actual), I, atol=1e-14)
    psi = np.array([1, 1j])/np.sqrt(2)
    rho = np.outer(psi, psi.conj())
    np.testing.assert_allclose(execute(psi, channel=Channel(name, p))['output'],
                              sum(k@rho@k.conj().T for k in expected), atol=1e-13)


def test_manual_errors_and_scoring_formula():
    a = np.array([1, 1j])/np.sqrt(2); b = np.array([.6, .8j])*np.exp(.7j)
    expected = np.abs(b*np.exp(-1j*np.angle(np.vdot(a, b)))-a)/2
    np.testing.assert_allclose(phase_aligned_amplitude(a, b), expected)
    np.testing.assert_allclose(phase_aligned_amplitude_stable(a, b), expected)
    np.testing.assert_allclose(phase_aligned_amplitude_stable(np.array([1j, 0]), np.array([0, -1j])), [.5, .5])
    assert total_variation([.1, .9], [.4, .6]) == pytest.approx(.3)
    assert fidelity_change(.9, .6) == pytest.approx(.3)
    np.testing.assert_allclose(absolute_errors([0, 1], [.2, .6], bound=2), [.1, .2])
    np.testing.assert_allclose(bound_rank_score([-1, 0, 1]), [.25, .5, .75])


def test_manual_tail_diagnostics_and_orders():
    y = np.linspace(.01, .95, 100)
    bound = .8; residual = y-bound
    metrics = TailReference.build(y).metrics(bound)
    assert metrics['coverage'] == pytest.approx((y <= bound).mean())
    assert metrics['pinball'] == pytest.approx(np.mean(np.maximum(.99*residual, -.01*residual)))
    assert prediction_upper(y)['order'] == math.ceil(101*.99)
    assert tolerance_order(10) is None
    k = tolerance_order(1000)
    assert binom.cdf(k-1, 1000, .99) >= .95
    assert binom.cdf(k-2, 1000, .99) < .95
    # W1 between a point mass at 0 and a Uniform(0,1) is exactly 1/2.
    assert w1_distance(np.zeros(30), BoundedDistribution('beta', (1, 1))) == pytest.approx(.5, abs=1e-8)


def test_manual_bootstrap_and_interpolation():
    values = np.array([.1, .2, .3, .5])
    groups = GroupedErrors(tuple(values[:, None]), tuple(map(str, range(4))), 'draw')
    result = bootstrap_ci(groups, np.mean, repetitions=40, seed=25)
    indices = np.random.default_rng(25).integers(4, size=(40, 4))
    expected = np.quantile(values[indices].mean(axis=1), [.025, .975])
    np.testing.assert_allclose([result['lower'], result['upper']], expected)
    scaling = QuantileScaling.fit({.1: values, .3: values+.1}, 'empirical')
    q = np.array([.2, .4, .7, .9])
    np.testing.assert_allclose(scaling.predict(.2).ppf(q),
                              (scaling.predict(.1).ppf(q)+scaling.predict(.3).ppf(q))/2)
