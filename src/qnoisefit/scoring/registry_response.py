"""Optional scalar-threshold adapter for the general noise-model library."""
import numpy as np

from ..stats.api import NoiseModel
from .response import ThresholdCrossingModel


class RegistryCrossingModel(ThresholdCrossingModel):
    """Threshold-crossing model supporting every general registry family.

    Parameters
    ----------
    family : str
        Any of the ten registered built-in noise-model families.
    threshold : float
        Strict upper-tail decision boundary on [0, 1].
    conditional : bool
        Fit separate laws in ideal-score bins when True.
    min_cell : int
        Desired minimum rows per cell; sparse cells borrow nearest-score rows.

    Returns
    -------
    RegistryCrossingModel
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        A conditional model receives a nonfinite threshold or a threshold outside [0, 1].
    """
    def fit(self, ideal_scores, transferred_scores):
        # Use the same cell, borrowing and sign rules across all laws.
        """Fit RegistryCrossingModel from calibration inputs only.

        Parameters
        ----------
        ideal_scores : array_like
            One-dimensional bounded scores before perturbation.
        transferred_scores : array_like
            Paired bounded scores after perturbation or source-level transfer.

        Returns
        -------
        RegistryCrossingModel
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            Scores are not matching nonempty finite vectors on [0, 1], or the selected family is unsupported.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        empirical = ThresholdCrossingModel("empirical", self.threshold, conditional=self.conditional, min_cell=self.min_cell).fit(ideal_scores, transferred_scores)
        self.edges, self.cells = empirical.edges, empirical.cells
        delta = np.asarray(transferred_scores)-np.asarray(ideal_scores)
        delta[np.abs(delta) < 1e-14] = 0.
        for cell in self.cells:
            d = delta[np.asarray(cell["fit_indices"])]
            for key, values in (("positive", d[d > 0]), ("negative", -d[d < 0])):
                cell[key] = NoiseModel.fit(values, self.family) if len(values) else None
        return self

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.

        Raises
        ------
        AttributeError
            The crossing model has not been fitted.
        """
        cells = [{k: v.to_dict() if hasattr(v, "to_dict") else v for k, v in c.items()} for c in self.cells]
        return {"family": self.family, "threshold": self.threshold, "conditional": self.conditional,
                "min_cell": self.min_cell, "edges": self.edges.tolist(), "cells": cells}

    @classmethod
    def from_dict(cls, content):
        """Restore an object from its serialized mapping.

        Parameters
        ----------
        content : dict
            Serialized fitted-object mapping.

        Returns
        -------
        object
            Reconstructed instance of this class; fitted parameters are not re-estimated.

        Raises
        ------
        KeyError
            Required model, cell or fitted-law fields are missing.
        ValueError
            A conditional threshold or serialized noise-model family is invalid.
        """
        model = cls(content["family"], content["threshold"], conditional=content["conditional"], min_cell=content["min_cell"])
        model.edges = np.asarray(content["edges"])
        model.cells = []
        for saved in content["cells"]:
            cell = saved.copy()
            for key in ("positive", "negative"):
                if cell[key] is not None:
                    cell[key] = NoiseModel.from_dict(cell[key])
            model.cells.append(cell)
        return model
