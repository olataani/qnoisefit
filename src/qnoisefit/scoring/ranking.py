"""Generic bounded class-conditional ranks; scores are not probabilities."""
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter1d

from ..stats.models import fit_model, BoundedModel


def bound_rank_score(values):
    """Map a finite real ranking score monotonically to (0, 1).

    Parameters
    ----------
    values : array_like
        Finite real ranking scores to map monotonically into (0, 1).

    Returns
    -------
    ndarray
        0.5 + arctan(values)/pi; ranks, not calibrated probabilities.

    Raises
    ------
    ArithmeticError
        Nonfinite ranking score.
    """
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ArithmeticError("Nonfinite ranking score")
    return .5+np.arctan(values)/np.pi


class ReflectedKDE:
    """Fine-grid reflected Gaussian KDE, bandwidth selected on fit rows only.

    Parameters
    ----------
    samples : array_like
        Calibration observations; independent held-out outcomes must be supplied separately.
    grid_size : int
        Number of numerical grid points/bins; each implementation checks its minimum.
    uniform_mixture : float
        Positive uniform-density mixture weight preventing zero likelihoods.

    Returns
    -------
    ReflectedKDE
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        KDE needs at least three finite bounded observations. Invalid KDE grid or mixture.
    """
    def __init__(self, samples, *, grid_size=4096, uniform_mixture=1e-6):
        """Initialize the object using the declared configuration.

        Parameters
        ----------
        samples : array_like
            Calibration observations; independent held-out outcomes must be supplied separately.
        grid_size : int
            Number of numerical grid points/bins; each implementation checks its minimum.
        uniform_mixture : float
            Positive uniform-density mixture weight preventing zero likelihoods.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.

        Raises
        ------
        ValueError
            KDE needs at least three finite bounded observations. Invalid KDE grid or mixture.
        """
        y = np.asarray(samples, dtype=float)
        if y.ndim != 1 or len(y) < 3 or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
            raise ValueError("KDE needs at least three finite bounded observations")
        if grid_size < 32 or not 0 < uniform_mixture < 1:
            raise ValueError("Invalid KDE grid or mixture")
        sd = float(np.std(y, ddof=1))
        robust_sd = float(np.subtract(*np.percentile(y, [75, 25]))/1.34)
        scale = min(sd, robust_sd) if robust_sd > 0 else sd
        self.bandwidth = max(.9*scale*len(y)**(-.2), 1/grid_size)
        self.grid = (np.arange(grid_size)+.5)/grid_size
        counts = np.histogram(y, bins=grid_size, range=(0, 1))[0]
        density = gaussian_filter1d(counts.astype(float)*grid_size/len(y),
                                    self.bandwidth*grid_size, mode="reflect", truncate=5.)
        self.density = (1-uniform_mixture)*density+uniform_mixture
        self.n = len(y)

    def logpdf(self, values):
        """Evaluate the continuous log density, excluding discrete atom masses.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.

        Returns
        -------
        ndarray
            Log densities; unsupported empirical/grid laws raise a capability error.
        """
        return np.log(np.interp(values, self.grid, self.density))

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {"type": "reflected_gaussian_grid_kde", "n": self.n,
                "bandwidth": self.bandwidth, "grid": self.grid.tolist(), "density": self.density.tolist()}


class MarginalLikelihoodRanker:
    """Naive-Bayes log likelihood ratio, shared fitted marginals for ablations.

    Parameters
    ----------
    family : str
        Marginal density family: beta, rmk or kde.
    epsilon : float
        Interior clipping floor, strictly between zero and one half.

    Returns
    -------
    MarginalLikelihoodRanker
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        family is not beta, rmk or kde, or epsilon is outside (0, 0.5).
    """
    def __init__(self, family, *, epsilon=1e-8):
        """Initialize the object using the declared configuration.

        Parameters
        ----------
        family : str
            Marginal density family: beta, rmk or kde.
        epsilon : float
            Interior clipping floor, strictly between zero and one half.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.

        Raises
        ------
        ValueError
            Unknown family or invalid clipping epsilon.
        """
        if family not in ("beta", "rmk", "kde") or not 0 < epsilon < .5:
            raise ValueError("Unknown family or invalid clipping epsilon")
        self.family, self.epsilon = family, epsilon

    def fit(self, features, labels):
        """Fit MarginalLikelihoodRanker from calibration inputs only.

        Parameters
        ----------
        features : array_like
            Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.
        labels : array_like
            Paired binary class labels with both classes present when required.

        Returns
        -------
        MarginalLikelihoodRanker
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            Features are not finite bounded rows paired with both binary classes and at least three rows per class.
        RuntimeError
            A low-level parametric marginal fit fails.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        x, labels = np.asarray(features, dtype=float), np.asarray(labels)
        if x.ndim != 2 or labels.shape != (len(x),) or set(np.unique(labels)) != {0, 1} or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("Supply bounded features and paired binary labels")
        if min(np.sum(labels == 0), np.sum(labels == 1)) < 3:
            raise ValueError("At least three fit rows per class are required")
        self.n_features = x.shape[1]
        self.models, self.details = {}, {}
        for label in (0, 1):
            self.models[label], self.details[label] = [], []
            for j in range(self.n_features):
                values = x[labels == label, j]
                if self.family == "kde":
                    model = ReflectedKDE(values)
                    detail = model.to_dict()
                else:
                    # Invalid extreme RMK profile candidates can overflow;
                    # fit_model rejects these candidates and validates the winner.
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        fitted = fit_model(values, self.family, epsilon=self.epsilon)
                    model, detail = fitted.model, fitted.to_dict()
                self.models[label].append(model)
                self.details[label].append(detail)
        return self

    def log_ratio_components(self, features):
        """Evaluate one class log-likelihood ratio per feature.

        Parameters
        ----------
        features : array_like
            Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.

        Returns
        -------
        ndarray
            Row-by-feature log-density differences, positive-class minus reference-class.

        Raises
        ------
        ValueError
            Invalid prediction features.
        ArithmeticError
            Nonfinite likelihood ratio.
        AttributeError
            The object has not been fitted yet.
        """
        x = np.asarray(features, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_features or not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
            raise ValueError("Invalid prediction features")
        x = np.clip(x, self.epsilon, 1-self.epsilon)
        result = np.column_stack([self.models[1][j].logpdf(x[:, j])-self.models[0][j].logpdf(x[:, j])
                                  for j in range(self.n_features)])
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite likelihood ratio")
        return result

    def score(self, features, *, columns=None):
        """Evaluate the fitted monotone bounded ranking function.

        Parameters
        ----------
        features : array_like
            Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.
        columns : sequence of int or None
            Feature indices to sum; None uses every feature where supported.

        Returns
        -------
        ndarray
            One rank score per input row; these are not probabilities.

        Raises
        ------
        AttributeError
            The ranker has not been fitted.
        ValueError
            Prediction features have invalid values or a different feature count.
        IndexError
            A selected feature index is unavailable.
        ArithmeticError
            A likelihood-ratio component or summed ranking score is nonfinite.
        """
        components = self.log_ratio_components(features)
        return bound_rank_score(components.sum(axis=1) if columns is None else components[:, list(columns)].sum(axis=1))

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.

        Raises
        ------
        AttributeError
            The ranker has not been fitted.
        """
        return {"family": self.family, "epsilon": self.epsilon, "n_features": self.n_features,
                "score": "0.5 + atan(sum(log f_positive - log f_negative))/pi", "class_models": self.details}


class LogisticRanker:
    """Fixed-C balanced logistic control, optionally including quadratic terms.

    Parameters
    ----------
    degree : int
        Polynomial degree, one or two, for the logistic control.

    Returns
    -------
    LogisticRanker
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        degree is neither one nor two.
    """
    def __init__(self, *, degree=2):
        """Initialize the object using the declared configuration.

        Parameters
        ----------
        degree : int
            Polynomial degree, one or two, for the logistic control.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.

        Raises
        ------
        ValueError
            degree must be one or two.
        """
        if degree not in (1, 2):
            raise ValueError("degree must be one or two")
        self.degree = degree

    def fit(self, features, labels):
        """Fit LogisticRanker from calibration inputs only.

        Parameters
        ----------
        features : array_like
            Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.
        labels : array_like
            Paired binary class labels with both classes present when required.

        Returns
        -------
        LogisticRanker
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ImportError
            The optional scikit-learn dependency is unavailable.
        ValueError
            The feature/label arrays are incompatible with the scaler or classifier.
        ConvergenceWarning
            scikit-learn reports nonconvergence; this warning is promoted to an exception.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        from sklearn.preprocessing import StandardScaler, PolynomialFeatures
        from sklearn.linear_model import LogisticRegression
        from sklearn.exceptions import ConvergenceWarning
        self.scaler = StandardScaler().fit(features)
        z = self.scaler.transform(features)
        self.polynomial = PolynomialFeatures(degree=self.degree, include_bias=False).fit(z)
        design = self.polynomial.transform(z)
        self.model = LogisticRegression(C=1., class_weight="balanced", solver="lbfgs", max_iter=2000, tol=1e-7)
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            self.model.fit(design, labels)
        return self

    def score(self, features):
        """Evaluate the fitted monotone bounded ranking function.

        Parameters
        ----------
        features : array_like
            Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.

        Returns
        -------
        ndarray
            One rank score per input row; these are not probabilities.

        Raises
        ------
        AttributeError
            The ranker has not been fitted.
        ValueError
            Prediction features do not match the fitted preprocessing.
        ArithmeticError
            The decision score is nonfinite.
        """
        z = self.scaler.transform(features)
        return bound_rank_score(self.model.decision_function(self.polynomial.transform(z)))

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.

        Raises
        ------
        AttributeError
            The ranker has not been fitted.
        """
        return {"degree": self.degree, "C": 1., "class_weight": "balanced",
                "mean": self.scaler.mean_.tolist(), "scale": self.scaler.scale_.tolist(),
                "powers": self.polynomial.powers_.tolist(), "coef": self.model.coef_.tolist(),
                "intercept": self.model.intercept_.tolist(), "n_iter": self.model.n_iter_.tolist(),
                "score": "0.5 + atan(decision_function)/pi"}


