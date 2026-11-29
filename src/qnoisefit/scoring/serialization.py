"""Evaluate serialized generic likelihood and polynomial rankers."""
import numpy as np
from ..stats.models import BoundedModel
from .ranking import bound_rank_score

def score_saved_density(features, content, columns):
    """Evaluate a serialized marginal likelihood ranker.

    Parameters
    ----------
    features : array_like
        Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.
    content : dict
        Saved ranker mapping returned by its to_dict method.
    columns : sequence of int
        Feature indices whose marginal log likelihood ratios are summed; this argument is required.

    Returns
    -------
    ndarray
        Bounded monotone likelihood-ratio ranks for the requested columns.

    Raises
    ------
    KeyError
        Required fields are missing from the saved density model.
    IndexError
        A selected feature or saved marginal index is unavailable.
    ValueError
        Saved parametric distribution names or parameters are invalid.
    ArithmeticError
        The accumulated likelihood-ratio score is nonfinite.
    """
    features = np.clip(np.asarray(features, dtype=float), content["epsilon"], 1-content["epsilon"])
    ratio = np.zeros(len(features))
    for column in columns:
        values = features[:, column]
        for label, sign in (("0", -1), ("1", 1)):
            record = content["class_models"].get(label, content["class_models"].get(int(label)))[column]
            if content["family"] == "kde":
                log_density = np.log(np.interp(values, record["grid"], record["density"]))
            else:
                parameters = record["model"]
                log_density = BoundedModel(parameters["name"], tuple(parameters["parameters"])).logpdf(values)
            ratio += sign*log_density
    return bound_rank_score(ratio)

def score_saved_logistic(features, content):
    """Evaluate saved scaling, polynomial powers and logistic coefficients.

    Parameters
    ----------
    features : array_like
        Two-dimensional row-by-feature matrix; marginal density rankers require bounded features.
    content : dict
        Saved ranker mapping returned by its to_dict method.

    Returns
    -------
    ndarray
        Bounded decision ranks without importing the training library.

    Raises
    ------
    KeyError
        Required scaler, polynomial or coefficient fields are missing.
    ValueError
        Feature and saved coefficient dimensions are incompatible.
    ArithmeticError
        The computed decision score is nonfinite.
    """
    z = (np.asarray(features, dtype=float)-np.asarray(content["mean"]))/np.asarray(content["scale"])
    powers = np.asarray(content["powers"], dtype=int)
    # Columns follow sklearn PolynomialFeatures' saved powers, not an inferred ordering.
    design = np.column_stack([np.prod(z**power, axis=1) for power in powers])
    decision = design@np.asarray(content["coef"])[0]+content["intercept"][0]
    return bound_rank_score(decision)

