"""Application-independent continuous distributions with fixed support [0,1].

Power, Topp-Leone, Kumaraswamy, MK and Ola use the parameterizations
documented in the user manual, section 5. Logit-normal means
logit(Y) is normally distributed. These models have no detector dependency.

Ola source: O. Al-Ta'ani and M. M. Gharaibeh (2023), "Ola Distribution: A
New One Parameter Model with Applications to Engineering and Covid-19 Data",
Applied Mathematics & Information Sciences 17(2), 243-252,
doi:10.18576/amis/170207. The paper defines the positive-support law as an
Exp(beta)/Gamma(4,beta)/Gamma(8,beta) mixture (rate beta): Eq. (1) density,
Eq. (2) CDF and Section 10 likelihood equation. Here ``ola`` models
X = Z/(1+Z), Z ~ Ola(beta), so z = x/(1-x) and dz/dx = 1/(1-x)^2.
``fit_distribution`` solves the Section 10 score equation with z in place
of x; the Jacobian does not depend on beta.
"""
from dataclasses import dataclass
import time

import numpy as np
from scipy import optimize, special

from .models import BoundedModel, FitResult, fit_model, log1mexp, prepare_samples


MODEL_INFO = {
    "beta": ("alpha", "beta"), "rmk": ("a", "b"),
    "power": ("alpha",), "topp_leone": ("alpha",),
    "kumaraswamy": ("a", "b"), "mk": ("a", "b"),
    "ola": ("beta",), "logit_normal": ("mu", "sigma"),
}
NEW_FAMILIES = ("ola", "power", "topp_leone", "kumaraswamy", "mk", "logit_normal")


def ola_weights(beta):
    """Compute the Gamma(1,4,8) mixture weights of the Ola odds law.

    Parameters
    ----------
    beta : float
        Positive Ola rate parameter; unrelated to the Beta distribution name.

    Returns
    -------
    ndarray
        Three nonnegative weights summing to one.
    """
    logs = np.array([7*np.log(beta), np.log(6)+4*np.log(beta), np.log(5040)])
    return np.exp(logs-special.logsumexp(logs))


@dataclass(frozen=True)
class BoundedDistribution:
    """Immutable continuous law from the eight supported parametric families.

    Parameters
    ----------
    name : str
        Continuous family identifier from MODEL_INFO; see manual section 5.
    parameters : tuple of float
        Ordered distribution parameters; positive shapes/scales, with an unrestricted logit-normal location.

    Returns
    -------
    BoundedDistribution
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        The family or parameter count is invalid, parameters are nonfinite, or a shape/scale is nonpositive.
    """
    name: str
    parameters: tuple
    support = (0., 1.)

    @property
    def n_params(self):
        """Report the declared number of free fitted parameters.

        Returns
        -------
        int
            Number of continuous parameters in this distribution.
        """
        return len(self.parameters)

    def __post_init__(self):
        if self.name not in MODEL_INFO or len(self.parameters) != len(MODEL_INFO[self.name]):
            raise ValueError("Unknown distribution or incorrect parameter count")
        p = np.asarray(self.parameters, dtype=float)
        if not np.isfinite(p).all():
            raise ValueError("Finite parameters required")
        positive = p[1:] if self.name == "logit_normal" else p
        if np.any(positive <= 0):
            raise ValueError("Scale and shape parameters must be positive")

    def logpdf(self, values):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Continuous log densities with the input shape; discrete atom masses are excluded.
        """
        if self.name in ("beta", "rmk"):
            return BoundedModel(self.name, self.parameters).logpdf(values)
        x = np.asarray(values, dtype=float)
        out = np.full_like(x, -np.inf)
        inside = (x > 0)&(x < 1)
        y = x[inside]
        l, m = np.log(y), np.log1p(-y)
        a = self.parameters[0]
        if self.name == "power":
            out[inside] = np.log(a)+(a-1)*l
            out[x == 0] = np.inf if a < 1 else (0. if a == 1 else -np.inf)
            out[x == 1] = np.log(a)
        elif self.name == "topp_leone":
            out[inside] = np.log(2*a)+m+(a-1)*(l+np.log(2-y))
            out[x == 0] = np.inf if a < 1 else (np.log(2.) if a == 1 else -np.inf)
        elif self.name == "kumaraswamy":
            b = self.parameters[1]
            out[inside] = np.log(a)+np.log(b)+(a-1)*l+(b-1)*log1mexp(a*l)
            out[x == 0] = np.inf if a < 1 else (np.log(b) if a == 1 else -np.inf)
            out[x == 1] = np.inf if b < 1 else (np.log(a) if b == 1 else -np.inf)
        elif self.name == "mk":
            b = self.parameters[1]
            t = -a*(1-y)/y
            out[inside] = np.log(a)+np.log(b)-2*l+t+(b-1)*log1mexp(t)
            out[x == 1] = np.inf if b < 1 else (np.log(a) if b == 1 else -np.inf)
        elif self.name == "ola":
            logz = l-m
            logpoly = special.logsumexp(np.stack([7*logz, 3*logz, np.zeros_like(logz)]), axis=0)
            logden = special.logsumexp([7*np.log(a), np.log(6)+4*np.log(a), np.log(5040)])
            out[inside] = 8*np.log(a)+logpoly-a*y/(1-y)-logden-2*m
            out[x == 0] = 8*np.log(a)-logden
        else:
            mu, sigma = self.parameters
            z = (l-m-mu)/sigma
            out[inside] = -.5*z*z-np.log(sigma)-.5*np.log(2*np.pi)-l-m
        out[np.isnan(x)] = np.nan
        return out

    def pdf(self, values):
        """Evaluate the continuous probability density.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Nonnegative densities; endpoint limits may be infinite.
        """
        return np.exp(self.logpdf(values))

    def cdf(self, values):
        """Evaluate the cumulative distribution function.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Cumulative probabilities with the input shape; left limits are supported only where declared.
        """
        if self.name in ("beta", "rmk"):
            return BoundedModel(self.name, self.parameters).cdf(values)
        x = np.asarray(values, dtype=float)
        out = np.zeros_like(x)
        out[x >= 1] = 1.
        inside = (x > 0)&(x < 1)
        y = x[inside]
        a = self.parameters[0]
        if self.name == "power":
            out[inside] = np.exp(a*np.log(y))
        elif self.name == "topp_leone":
            out[inside] = np.exp(a*(np.log(y)+np.log(2-y)))
        elif self.name == "kumaraswamy":
            out[inside] = -np.expm1(self.parameters[1]*log1mexp(a*np.log(y)))
        elif self.name == "mk":
            out[inside] = -np.expm1(self.parameters[1]*log1mexp(-a*(1-y)/y))
        elif self.name == "ola":
            z = a*y/(1-y)
            out[inside] = sum(w*special.gammainc(k, z) for k, w in zip((1, 4, 8), ola_weights(a)))
        else:
            mu, sigma = self.parameters
            out[inside] = special.ndtr((np.log(y)-np.log1p(-y)-mu)/sigma)
        out[np.isnan(x)] = np.nan
        return np.clip(out, 0, 1)

    def ppf(self, probabilities):
        """Evaluate the generalized inverse cumulative distribution.

        Parameters
        ----------
        probabilities : array_like
            Finite quantile probabilities in [0, 1].

        Returns
        -------
        ndarray
            Bounded quantiles with the input probability shape.

        Raises
        ------
        ValueError
            Quantile probabilities must lie on [0,1].
        """
        q = np.asarray(probabilities, dtype=float)
        if not np.isfinite(q).all() or np.any((q < 0)|(q > 1)):
            raise ValueError("Quantile probabilities must lie on [0,1]")
        if self.name in ("beta", "rmk"):
            return BoundedModel(self.name, self.parameters).ppf(q)
        out = np.zeros_like(q)
        out[q == 1] = 1.
        inside = (q > 0)&(q < 1)
        z = q[inside]
        a = self.parameters[0]
        if self.name == "power":
            out[inside] = np.exp(np.log(z)/a)
        elif self.name == "topp_leone":
            out[inside] = -np.expm1(.5*log1mexp(np.log(z)/a))
        elif self.name == "kumaraswamy":
            out[inside] = np.exp(log1mexp(np.log1p(-z)/self.parameters[1])/a)
        elif self.name == "mk":
            w = -log1mexp(np.log1p(-z)/self.parameters[1])/a
            out[inside] = 1/(1+w)
        elif self.name == "ola":
            weights = ola_weights(a)
            def quantile(prob):
                upper = float(special.gammaincinv(8, prob))
                root = optimize.brentq(lambda t: sum(w*special.gammainc(k, t) for k, w in zip((1,4,8), weights))-prob,
                                       0., upper*(1+1e-12), xtol=1e-13)
                return root/(a+root)
            out[inside] = [quantile(v) for v in z]
        else:
            mu, sigma = self.parameters
            out[inside] = special.expit(mu+sigma*special.ndtri(z))
        return out

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {"name": self.name, "parameters": list(self.parameters), "parameter_names": list(MODEL_INFO[self.name])}


def _profile_fit(objective, *, extend_lower=False):
    attempts, candidates = [], []
    brackets = ((-25, -10), (-10, 5), (5, 20), (20, 35))
    if extend_lower:
        brackets = ((-40, -25),)+brackets
    for bounds in brackets:
        result = optimize.minimize_scalar(objective, bounds=bounds, method="bounded", options={"xatol": 1e-9, "maxiter": 1000})
        valid = bool(result.success and np.isfinite(result.fun) and result.fun < 1e99)
        attempts.append({"bounds": bounds, "success": valid, "objective": float(result.fun) if np.isfinite(result.fun) else None})
        if valid:
            candidates.append(result)
    if not candidates:
        raise RuntimeError("No profile optimum converged")
    best = min(candidates, key=lambda item: item.fun)
    lower = -40 if extend_lower else -25
    if not lower+1e-4 < best.x < 35-1e-4:
        raise RuntimeError("Profile optimum reached search boundary")
    return best.x, attempts


def fit_distribution(values, name, *, epsilon=1e-12, boundary_policy="reject"):
    """Fit a continuous family; callers must explicitly handle boundary atoms.

    Use qnoisefit.stats.fit_noise_model for automatic explicit atom masses.

    Parameters
    ----------
    values : array_like
        Nonempty finite bounded observations on [0, 1].
    name : str
        Continuous family identifier from MODEL_INFO; see manual section 5.
    epsilon : float
        Interior clipping floor, strictly between zero and one half.
    boundary_policy : str
        clip applies epsilon clipping; reject rejects exact zero/one observations.

    Returns
    -------
    FitResult
        Continuous fitted model and optimization metadata.

    Raises
    ------
    ValueError
        The family is unknown or sample preparation rejects its shape, support, degeneracy, clipping epsilon or boundary policy.
    RuntimeError
        Optimization or profile search fails, reaches its boundary, or yields a nonfinite fitted likelihood.

    Notes
    -----
    Registered bounded-law fits record expected optimization failures as empirical
    fallbacks. Low-level continuous fitters instead propagate fitting errors.
    """
    if name in ("beta", "rmk"):
        return fit_model(values, name, epsilon=epsilon, boundary_policy=boundary_policy)
    if name not in NEW_FAMILIES:
        raise ValueError("Unknown distribution")
    started = time.perf_counter()
    y, audit = prepare_samples(values, epsilon=epsilon, boundary_policy=boundary_policy)
    logy, log1my = np.log(y), np.log1p(-y)
    attempts = []
    if name == "power":
        params, method = (-1/np.mean(logy),), "closed-form MLE"
    elif name == "topp_leone":
        params, method = (-1/np.mean(logy+np.log(2-y)),), "closed-form MLE"
    elif name == "logit_normal":
        logits = logy-log1my
        params, method = (np.mean(logits), np.std(logits, ddof=0)), "normal MLE on logit observations"
    elif name == "ola":
        mean_odds = np.mean(y/(1-y))
        # The log-rate score is E[Gamma shape] - beta*mean(X), with shape in [1,8].
        lower = -np.log(mean_odds)
        upper = np.log(8)-np.log(mean_odds)
        score = lambda t: float(np.dot(ola_weights(np.exp(t)), [1,4,8])-np.exp(t)*mean_odds)
        root = optimize.brentq(score, lower-1e-10, upper+1e-10, xtol=1e-12)
        params, method = (np.exp(root),), "unique log-rate score root in analytic bracket"
        attempts = [{"score_residual": score(root), "success": True}]
    else:
        if name == "mk":
            odds = (1-y)/y
            constant = -2*np.mean(logy)
            def sufficient(a):
                return np.mean(log1mexp(-a*odds)), constant-a*np.mean(odds)
        else:
            def sufficient(a):
                return np.mean(log1mexp(a*logy)), (a-1)*np.mean(logy)
        def profile(t, return_b=False):
            a = np.exp(t)
            mean_log, remainder = sufficient(a)
            if not np.isfinite(mean_log) or mean_log >= 0:
                return np.nan if return_b else 1e100
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                b = -1/mean_log
                objective = -(t+np.log(b)+remainder+(b-1)*mean_log)
            if return_b:
                return b
            return float(objective) if np.isfinite(objective) else 1e100
        root, attempts = _profile_fit(profile, extend_lower=name == 'mk')
        params = (np.exp(root), profile(root, True))
        method = "profile MLE with five log-shape brackets; includes near-zero MK rates" if name == 'mk' else "profile MLE with four log-shape brackets"
    model = BoundedDistribution(name, tuple(float(p) for p in params))
    ll = float(np.sum(model.logpdf(y)))
    if not np.isfinite(ll):
        raise RuntimeError("Nonfinite fitted likelihood")
    return FitResult(model, len(y), ll, True, method, audit, time.perf_counter()-started, attempts)
