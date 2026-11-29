"""Generic score separation under perturbations."""
import numpy as np

def noise_margin(scores, labels, absolute_score_change):
    """Compare median class separation with median reference-class perturbation.

    Parameters
    ----------
    scores : array_like
        Finite scores; bounded-score utilities require values on [0, 1].
    labels : array_like
        Paired binary class labels with both classes present when required.
    absolute_score_change : array_like
        Nonnegative paired absolute score perturbations.

    Returns
    -------
    dict
        Ratio and constituent medians; ratio is None when the denominator is zero.

    Raises
    ------
    ValueError
        Paired scores, binary labels and errors from both classes required. Finite scores and nonnegative changes required.
    """
    scores=np.asarray(scores,dtype=float);labels=np.asarray(labels)
    delta=np.asarray(absolute_score_change,dtype=float)
    if scores.shape!=labels.shape or scores.shape!=delta.shape or set(np.unique(labels))!={0,1}:
        raise ValueError('Paired scores, binary labels and errors from both classes required')
    if not np.isfinite(scores).all() or not np.isfinite(delta).all() or np.any(delta<0):
        raise ValueError('Finite scores and nonnegative changes required')
    denominator=float(np.median(delta[labels==0]))
    numerator=float(np.median(scores[labels==1])-np.median(scores[labels==0]))
    return {'noise_margin':None if denominator==0 else numerator/denominator,
        'median_abs_change_reference':denominator,'median_score_separation':numerator}

def binary_metrics(labels, scores_input, threshold):
    """Evaluate a frozen strict score threshold and ranking metrics.

    Parameters
    ----------
    labels : array_like
        Paired binary class labels with both classes present when required.
    scores_input : array_like
        One-dimensional scores paired with binary labels.
    threshold : float
        Decision boundary; scoring utilities use strict greater-than unless a lower tail is specified.

    Returns
    -------
    dict
        Prevalence, FPR, recall, precision, F1, MCC and average precision; requires the ml extra.

    Raises
    ------
    ValueError
        Both classes are required, with paired one-dimensional labels and scores. Scores and threshold must be finite.
    """
    from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score, f1_score, matthews_corrcoef
    labels = np.asarray(labels)
    scores = np.asarray(scores_input, dtype=float)
    if labels.shape != scores.shape or labels.ndim != 1 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Both classes are required, with paired one-dimensional labels and scores")
    if not np.all(np.isfinite(scores)) or not np.isfinite(threshold):
        raise ValueError("Scores and threshold must be finite")
    predictions = scores > threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {"n": len(labels), "positive_prevalence": float(labels.mean()), "fpr": float(fp/(fp+tn)),
            "recall": float(recall_score(labels, predictions)),
            "precision": float(precision_score(labels, predictions, zero_division=0)),
            "f1": float(f1_score(labels, predictions, zero_division=0)),
            "mcc": float(matthews_corrcoef(labels, predictions)),
            "average_precision": float(average_precision_score(labels, scores)),
            "false_positives_per_10000_negative": float(10000*fp/(fp+tn))}
