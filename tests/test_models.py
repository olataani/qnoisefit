import numpy as np
import pytest
from scipy.integrate import quad

from qnoisefit.stats.models import BoundedModel, fit_model
from qnoisefit.stats.diagnostics import fit_diagnostics, w1_distance


@pytest.mark.parametrize("name,params", [("beta", (2., 4.)), ("rmk", (2., .7)), ("rmk", (.3, 3.))])
def test_distribution_integral_quantiles_and_derivative(name, params):
    model = BoundedModel(name, params)
    integral, _ = quad(lambda x: float(model.pdf(x)), 0, 1, epsabs=1e-8)
    assert integral == pytest.approx(1, abs=1e-7)
    quantiles = np.array([0., 1e-7, .01, .2, .8, 1-1e-7, 1.])
    np.testing.assert_allclose(model.cdf(model.ppf(quantiles)), quantiles, atol=2e-9)
    x = np.linspace(.1, .8, 30)
    numerical_pdf = (model.cdf(x+1e-6)-model.cdf(x-1e-6))/(2e-6)
    np.testing.assert_allclose(numerical_pdf, model.pdf(x), rtol=1e-5, atol=1e-8)
    assert float(model.cdf(-.1)) == 0
    assert float(model.cdf(1.1)) == 1


@pytest.mark.parametrize("name,params", [("beta", (1.2, 4.)), ("rmk", (12., .8))])
def test_recover_parameters_from_distribution_quantiles(name, params):
    model = BoundedModel(name, params)
    y = model.ppf((np.arange(2000)+.5)/2000)
    result = fit_model(y, name)
    assert result.converged
    np.testing.assert_allclose(result.model.parameters, params, rtol=.01)
    assert w1_distance(y, result.model) < .001
    assert fit_diagnostics(y, result)["kl_status"] == "finite"


@pytest.mark.parametrize("values", [[], [0, 0], [1, 1], [.2, np.nan], [-.1, .2], [.2, 1.1], [[.2, .3]]])
def test_invalid_and_degenerate_samples_rejected(values):
    with pytest.raises(ValueError):
        fit_model(values)


def test_boundary_policy_audited_and_raw_input_unchanged():
    y = np.array([0., .1, .3, .8, 1.])
    original = y.copy()
    fit = fit_model(y)
    assert fit.boundary_audit["zeros"] == 1
    assert fit.boundary_audit["ones"] == 1
    np.testing.assert_array_equal(y, original)
    with pytest.raises(ValueError):
        fit_model(y, boundary_policy="reject")

