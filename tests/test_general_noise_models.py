import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.integrate import quad

from qnoisefit.stats.distributions import BoundedDistribution, NEW_FAMILIES, fit_distribution
from qnoisefit.stats.api import NoiseModel, absolute_errors, compare_noise_models
from qnoisefit.scoring.response import ThresholdCrossingModel as CrossingModel
from qnoisefit.scoring.registry_response import RegistryCrossingModel as GeneralCrossingModel


CASES = [("power", (.7,)), ("topp_leone", (.7,)), ("kumaraswamy", (.8, 3.)),
         ("mk", (.8, 2.)), ("ola", (12.,)), ("logit_normal", (-2., 1.2))]


@pytest.mark.parametrize("name,parameters", CASES)
def test_distribution_normalization_cdf_and_inverse(name, parameters):
    model = BoundedDistribution(name, parameters)
    total, _ = quad(lambda x: float(model.pdf(x)), 0, 1, epsabs=2e-9, limit=300)
    assert total == pytest.approx(1., abs=2e-7)
    for x in (.03, .2, .7):
        integrated, _ = quad(lambda y: float(model.pdf(y)), 0, x, epsabs=2e-9, limit=300)
        assert model.cdf(x) == pytest.approx(integrated, abs=2e-7)
    q = np.array([1e-6, .01, .1, .5, .9, .99, 1-1e-6])
    np.testing.assert_allclose(model.cdf(model.ppf(q)), q, rtol=2e-6, atol=1e-9)
    np.testing.assert_array_equal(model.cdf([-1, 0, 1, 2]), [0, 0, 1, 1])


@pytest.mark.parametrize("name,parameters", CASES)
def test_mle_recovers_quantile_sample(name, parameters):
    model = BoundedDistribution(name, parameters)
    observations = model.ppf((np.arange(2048)+.5)/2048)
    fitted = fit_distribution(observations, name)
    assert fitted.converged
    np.testing.assert_allclose(fitted.model.parameters, parameters, rtol=.025, atol=.015)
    # Recovered optimum must be at least as likely as the generating parameters.
    assert fitted.log_likelihood >= model.logpdf(observations).sum()-1e-7


@pytest.mark.parametrize("name", NEW_FAMILIES)
def test_atoms_and_serialized_noise_laws(name):
    y = np.r_[np.zeros(20), np.random.default_rng(4).beta(1, 20, 250), np.ones(10)]
    fitted = NoiseModel.fit(y, name)
    assert fitted.record["status"] == "ok"
    restored = NoiseModel.from_dict(json.loads(json.dumps(fitted.to_dict())))
    grid = np.linspace(0, 1, 100)
    np.testing.assert_array_equal(fitted.cdf(grid), restored.cdf(grid))
    assert fitted.cdf(0) == pytest.approx(20/280)
    assert fitted.cdf(1, left=True) == pytest.approx(270/280)
    np.testing.assert_allclose(fitted.cdf(fitted.ppf([.2, .8])), [.2, .8], atol=1e-8)


def test_original_noise_and_crossing_models_unchanged():
    x = np.linspace(.02, .98, 101)
    y = np.clip(x+.03*np.sin(4*x), 0, 1)
    for family in ("empirical", "kde", "beta", "rmk"):
        old = CrossingModel(family, .8).fit(x, y)
        new = GeneralCrossingModel(family, .8).fit(x, y)
        np.testing.assert_allclose(old.predict(x), new.predict(x), atol=0, rtol=0)
        restored = GeneralCrossingModel.from_dict(json.loads(json.dumps(new.to_dict())))
        np.testing.assert_allclose(restored.predict(x), new.predict(x), atol=0, rtol=0)


def test_general_api_has_no_implicit_normalization_or_test_refit(tmp_path):
    cal = np.random.default_rng(2).beta(1, 10, 100)
    a = compare_noise_models(cal, np.array([.01, .02, .03]), families=("ola", "logit_normal"))
    b = compare_noise_models(cal, np.array([.8, .9]), families=("ola", "logit_normal"))
    for name in a.models:
        np.testing.assert_array_equal(a.models[name].ppf([.5, .99]), b.models[name].ppf([.5, .99]))
    a.save(tmp_path/"comparison")
    assert (tmp_path/"comparison/models.json").is_file()
    with pytest.raises(ValueError, match=r"on \[0,1\]"):
        compare_noise_models(cal, np.array([2.]), families=("ola",))
    with pytest.raises(ValueError, match="bound"):
        absolute_errors([0.], [.5], bound=.1)
    np.testing.assert_allclose(absolute_errors([1+0j], [1j], bound=2), [np.sqrt(2)/2])


def test_general_api_imports_without_quantum_or_sklearn():
    code = '''
import sys
from importlib.abc import MetaPathFinder
class BlockOptional(MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('pennylane','sklearn','h5py'):
            raise ModuleNotFoundError('Optional dependency deliberately unavailable: '+fullname)
sys.meta_path.insert(0, BlockOptional())
from qnoisefit.stats.api import compare_noise_models
result = compare_noise_models([.01,.02,.03,.04,.05,.06,.07,.08], [.02,.07], families=('ola','logit_normal'))
assert len(result.metrics) == 2
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_continuous_fit_rejects_unmodeled_boundary_atoms():
    for name in NEW_FAMILIES:
        with pytest.raises(ValueError, match="boundary"):
            fit_distribution([0., .1, .2, .3], name)


def test_mk_near_zero_rate_matches_matlab_parameter_regime():
    # Saved phase-flip MK fits have rates below exp(-25), the old search limit.
    model = BoundedDistribution('mk', (2.8278e-13, 1.5))
    values = model.ppf((np.arange(4096)+.5)/4096)
    fit = fit_distribution(values, 'mk', boundary_policy='reject')
    np.testing.assert_allclose(fit.model.parameters, model.parameters, rtol=.03, atol=0)
