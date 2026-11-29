"""Beta and reflected modified Kumaraswamy models on [0, 1]."""
from dataclasses import asdict, dataclass, field
import time

import numpy as np
from scipy import optimize, special, stats


def log1mexp(t):
    """Stable log(1-exp(t)) for nonpositive t.

    Parameters
    ----------
    t : array_like
        Nonpositive values whose log(1-exp(t)) is evaluated stably.

    Returns
    -------
    ndarray
        Stable elementwise log differences; log(0) is negative infinity.

    Raises
    ------
    ValueError
        log1mexp requires nonpositive inputs.
    """
    t = np.asarray(t, dtype=float)
    if np.any(t > 0):
        raise ValueError("log1mexp requires nonpositive inputs")
    out = np.empty_like(t)
    mask = t < -np.log(2.0)
    with np.errstate(divide="ignore", under="ignore", invalid="ignore"):
        out[mask] = np.log1p(-np.exp(t[mask]))
        out[~mask] = np.log(-np.expm1(t[~mask]))
    return out


@dataclass(frozen=True)
class BoundedModel:
    """Immutable continuous Beta/RMK distribution on [0, 1].

    Parameters
    ----------
    name : str
        Continuous family identifier: beta or rmk.
    parameters : tuple of float
        Two finite positive parameters: (alpha, beta) for Beta, or (a, b) for RMK.

    Returns
    -------
    BoundedModel
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        The name is not beta or rmk, or parameters are not exactly two finite positive numbers.
    """
    name: str
    parameters: tuple[float, float]
    support = (0., 1.)
    n_params = 2

    def __post_init__(self):
        if self.name not in ("beta", "rmk"):
            raise ValueError("Supported models are beta and rmk")
        p = np.asarray(self.parameters)
        if p.shape != (2,) or not np.all(np.isfinite(p)) or np.any(p <= 0):
            raise ValueError("Two finite positive parameters are required")

    def logpdf(self, x):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        x : array_like
            Evaluation points, with scalar or array shape preserved.

        Returns
        -------
        ndarray
            Continuous log densities with the input shape; discrete atom masses are excluded.
        """
        x = np.asarray(x, dtype=float)
        a, b = self.parameters
        if self.name == "beta":
            return stats.beta.logpdf(x, a, b)
        out = np.full_like(x, -np.inf)
        inside = (x > 0) & (x < 1)
        y = x[inside]
        t = -a * y / (1 - y)
        out[inside] = np.log(a) + np.log(b) - 2*np.log1p(-y) + t + (b-1)*log1mexp(t)
        out[x == 0] = np.inf if b < 1 else (np.log(a) if b == 1 else -np.inf)
        out[np.isnan(x)] = np.nan
        return out

    def pdf(self, x):
        """Evaluate the continuous probability density.

        Parameters
        ----------
        x : array_like
            Evaluation points, with scalar or array shape preserved.

        Returns
        -------
        ndarray
            Nonnegative densities; endpoint limits may be infinite.
        """
        with np.errstate(over="ignore", under="ignore"):
            return np.exp(self.logpdf(x))

    def cdf(self, x):
        """Evaluate the cumulative distribution function.

        Parameters
        ----------
        x : array_like
            Evaluation points, with scalar or array shape preserved.

        Returns
        -------
        ndarray
            Cumulative probabilities with the input shape; left limits are supported only where declared.
        """
        x = np.asarray(x, dtype=float)
        a, b = self.parameters
        if self.name == "beta":
            return stats.beta.cdf(x, a, b)
        out = np.zeros_like(x)
        out[x >= 1] = 1
        inside = (x > 0) & (x < 1)
        y = x[inside]
        out[inside] = np.exp(b * log1mexp(-a*y/(1-y)))
        out[np.isnan(x)] = np.nan
        return out

    def ppf(self, q):
        """Evaluate the generalized inverse cumulative distribution.

        Parameters
        ----------
        q : array_like
            Finite quantile probabilities in [0, 1].

        Returns
        -------
        ndarray
            Bounded quantiles with the input probability shape.

        Raises
        ------
        ValueError
            Any quantile probability is nonfinite or outside [0, 1].
        """
        q = np.asarray(q, dtype=float)
        if np.any(~np.isfinite(q)) or np.any((q < 0) | (q > 1)):
            raise ValueError("Quantiles must be finite and in [0, 1]")
        a, b = self.parameters
        if self.name == "beta":
            return stats.beta.ppf(q, a, b)
        out = np.zeros_like(q)
        out[q == 1] = 1
        inside = (q > 0) & (q < 1)
        z = -log1mexp(np.log(q[inside])/b)/a
        out[inside] = z/(1+z)
        return out

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {"name": self.name, "parameters": list(self.parameters),
                "parameter_names": ["alpha", "beta"] if self.name == "beta" else ["a", "b"]}


@dataclass
class FitResult:
    """Continuous maximum-likelihood result with optimizer and boundary provenance.

    Parameters
    ----------
    model : fitted law
        Fitted model exposing the methods required by this operation; no refitting is implicit.
    n : int
        Number of observations, or the stored calibration sample size.
    log_likelihood : float
        Summed fitted log density on the working continuous sample.
    converged : bool
        Whether the numerical fitting procedure converged.
    method : str
        Recorded estimation or calibration method.
    boundary_audit : dict
        Endpoint counts, clipping policy and epsilon used for the fit.
    runtime_seconds : float
        Measured fitting wall-clock time; not a deterministic scientific result.
    attempts : list
        Recorded optimizer starts, convergence flags and objective values.

    Returns
    -------
    FitResult
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    model: BoundedModel
    n: int
    log_likelihood: float
    converged: bool
    method: str
    boundary_audit: dict
    runtime_seconds: float
    attempts: list = field(default_factory=list)

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        result = asdict(self)
        result["model"] = self.model.to_dict()
        return result


def prepare_samples(values, *, epsilon=1e-12, boundary_policy="clip"):
    """Validate a continuous-fit sample and explicitly handle endpoints.

    Parameters
    ----------
    values : array_like
        Nonempty finite bounded observations on [0, 1].
    epsilon : float
        Interior clipping floor, strictly between zero and one half.
    boundary_policy : str
        clip applies epsilon clipping; reject rejects exact zero/one observations.

    Returns
    -------
    tuple
        Working observations and boundary audit dictionary.

    Raises
    ------
    ValueError
        At least two one-dimensional observations are required. Observations must be finite and in [0, 1]; invalid rows are not dropped. epsilon must lie in (0, 0.5). boundary_policy must be clip or reject. Continuous model cannot fit boundary atoms with policy=reject. Constant observations are a degenerate distribution, not a continuous fit.
    """
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or y.size < 2:
        raise ValueError("At least two one-dimensional observations are required")
    if not np.all(np.isfinite(y)) or np.any((y < 0) | (y > 1)):
        raise ValueError("Observations must be finite and in [0, 1]; invalid rows are not dropped")
    if not 0 < epsilon < 0.5:
        raise ValueError("epsilon must lie in (0, 0.5)")
    if boundary_policy not in ("clip", "reject"):
        raise ValueError("boundary_policy must be clip or reject")
    audit = {"policy": boundary_policy, "epsilon": epsilon, "zeros": int(np.sum(y == 0)),
             "ones": int(np.sum(y == 1)), "clipped_low": int(np.sum(y < epsilon)),
             "clipped_high": int(np.sum(y > 1-epsilon))}
    if boundary_policy == "reject" and (audit["zeros"] or audit["ones"]):
        raise ValueError("Continuous model cannot fit boundary atoms with policy=reject")
    result = np.clip(y, epsilon, 1-epsilon) if boundary_policy == "clip" else y.copy()
    if np.ptp(result) == 0:
        raise ValueError("Constant observations are a degenerate distribution, not a continuous fit")
    return result, audit


def fit_model(values, name="beta", *, epsilon=1e-12, boundary_policy="clip"):
    """Fit Beta or RMK by fixed-support maximum likelihood.

    Parameters
    ----------
    values : array_like
        Nonempty finite bounded observations on [0, 1].
    name : str
        Continuous family identifier: beta or rmk.
    epsilon : float
        Interior clipping floor, strictly between zero and one half.
    boundary_policy : str
        clip applies epsilon clipping; reject rejects exact zero/one observations.

    Returns
    -------
    FitResult
        Fitted law, likelihood, convergence details and boundary audit.

    Raises
    ------
    ValueError
        The name is not beta/rmk, or prepare_samples rejects sample shape, support, degeneracy, clipping epsilon or boundary policy.
    RuntimeError
        No optimization attempt converges, or the RMK optimum lies on the outer search boundary.

    Notes
    -----
    Registered bounded-law fits record expected optimization failures as empirical
    fallbacks. Low-level continuous fitters instead propagate fitting errors.
    """
    started = time.perf_counter()
    y, audit = prepare_samples(values, epsilon=epsilon, boundary_policy=boundary_policy)
    attempts = []
    if name == "beta":
        # Same fixed-support likelihood as MATLAB; sufficient statistics avoid
        # scanning the entire sample on every optimizer evaluation.
        s1, s2 = np.mean(np.log(y)), np.mean(np.log1p(-y))
        mean, var = y.mean(), y.var()
        t = mean*(1-mean)/var-1
        initial = (max(mean*t, 1e-3), max((1-mean)*t, 1e-3)) if t > 0 else (1., 1.)
        def objective(u):
            if np.any(np.abs(u) > 40):
                return 1e100
            a, b = np.exp(u)
            return special.betaln(a, b) - (a-1)*s1 - (b-1)*s2
        results = []
        for start in (initial, (1, 1), (.5, .5), (2, 2)):
            r = optimize.minimize(objective, np.log(start), method="Nelder-Mead",
                                  options={"maxiter": 4000, "xatol": 1e-9, "fatol": 1e-12})
            attempts.append({"success": bool(r.success), "objective": float(r.fun), "evaluations": int(r.nfev)})
            if r.success and np.isfinite(r.fun):
                results.append(r)
        if not results:
            raise RuntimeError("No Beta optimization attempt converged")
        best = min(results, key=lambda r: r.fun)
        parameters = tuple(np.exp(best.x))
        method = "multistart Nelder-Mead in log parameters"
    elif name == "rmk":
        # Exact conditional MLE: b(a) = -1 / mean(log(1-exp(-a*y/(1-y)))).
        # Profiling removes one optimization dimension without changing the MLE.
        z = y/(1-y)
        zmean = z.mean()
        constant = -2*np.mean(np.log1p(-y))
        def profile(loga, return_b=False):
            a = np.exp(loga)
            mean_log = np.mean(log1mexp(-a*z))
            if not np.isfinite(mean_log) or mean_log >= 0:
                return 1e100 if not return_b else np.nan
            b = -1/mean_log
            if return_b:
                return b
            return -(loga + np.log(b) + constant - a*zmean + (b-1)*mean_log)
        results = []
        for bounds in ((-25, -10), (-10, 5), (5, 20), (20, 35)):
            r = optimize.minimize_scalar(profile, bounds=bounds, method="bounded",
                                         options={"xatol": 1e-9, "maxiter": 1000})
            valid = bool(r.success and np.isfinite(r.fun) and r.fun < 1e99)
            attempts.append({"log_a_bounds": list(bounds), "success": valid,
                             "objective": float(r.fun) if np.isfinite(r.fun) else None,
                             "evaluations": int(r.nfev)})
            if valid:
                results.append(r)
        if not results:
            raise RuntimeError("No RMK profile optimization attempt converged")
        best = min(results, key=lambda r: r.fun)
        if best.x < -25+1e-4 or best.x > 35-1e-4:
            raise RuntimeError("RMK optimum reached the search boundary; inspect the sample")
        parameters = (float(np.exp(best.x)), float(profile(best.x, return_b=True)))
        method = "profile MLE with four bounded log-a searches"
    else:
        raise ValueError("Supported models are beta and rmk")
    model = BoundedModel(name, parameters)
    return FitResult(model, len(y), float(np.sum(model.logpdf(y))), True, method,
                     audit, time.perf_counter()-started, attempts)

