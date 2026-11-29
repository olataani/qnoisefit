"""Bounded empirical, KDE and parametric laws with explicit boundary atoms."""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d
from .models import BoundedModel, fit_model

@dataclass
class MagnitudeLaw:
    """Empirical, grid-KDE or Beta/RMK law with explicit endpoint masses.

    Parameters
    ----------
    family : str
        Requested family: empirical, kde, beta or rmk; record stores the effective estimator.
    record : dict
        Serialized fitted-law state, including its estimator kind, atoms and fitting provenance.

    Returns
    -------
    MagnitudeLaw
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    family: str
    record: dict

    @classmethod
    def fit(cls, values, family):
        """Fit MagnitudeLaw from calibration inputs only.

        Parameters
        ----------
        values : array_like
            Nonempty finite bounded observations on [0, 1].
        family : str
            Requested family: empirical, kde, beta or rmk; record stores the effective estimator.

        Returns
        -------
        MagnitudeLaw
            Fitted object; inspect fit status and boundary/fallback metadata where available.

        Raises
        ------
        ValueError
            Unknown magnitude family. Magnitude observations must lie on [0,1].

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        y = np.asarray(values, dtype=float)
        if family not in ("empirical", "kde", "beta", "rmk"):
            raise ValueError("Unknown magnitude family")
        if y.ndim != 1 or not len(y) or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)):
            raise ValueError("Magnitude observations must lie on [0,1]")
        record = {"n": len(y), "requested_family": family, "status": "ok"}
        if family == "empirical" or len(y) < 8 or np.ptp(y) < 1e-14:
            record.update(kind="empirical", samples=np.sort(y).tolist(),
                          status="empirical" if family == "empirical" else "shared_small_or_constant_fallback")
            return cls(family, record)
        interior = y[(y > 0) & (y < 1)]
        if len(interior) < 8 or np.ptp(interior) < 1e-14:
            record.update(kind="empirical", samples=np.sort(y).tolist(), status="shared_boundary_fallback")
            return cls(family, record)
        record.update(zero_mass=float(np.mean(y == 0)), one_mass=float(np.mean(y == 1)))
        if family in ("beta", "rmk"):
            try:
                fitted = fit_model(interior, family)
                record.update(kind="parametric", fit=fitted.to_dict())
            except (RuntimeError, ValueError, FloatingPointError) as exc:
                record.update(kind="empirical", samples=np.sort(y).tolist(),
                              status="fit_failure_empirical_fallback", failure=str(exc))
        else:
            std = float(np.std(interior, ddof=1))
            iqr_scale = float(np.subtract(*np.quantile(interior, [.75, .25]))/1.349)
            scale = min(std, iqr_scale) if iqr_scale > 0 else std
            bandwidth = max(.9*scale*len(interior)**(-.2), 1e-10)
            limit = min(1., float(interior.max())+8*bandwidth)
            edges = np.linspace(0, limit, 4097)
            width = limit/4096
            bandwidth = max(bandwidth, width)
            counts = np.histogram(interior, edges)[0].astype(float)
            smoothed = gaussian_filter1d(counts, bandwidth/width, mode="reflect", truncate=8.)
            cdf = np.r_[0., np.cumsum(smoothed)/smoothed.sum()]
            cdf[-1] = 1.
            record.update(kind="kde", grid=edges.tolist(), cdf=cdf.tolist(), bandwidth=bandwidth,
                          method="4096-bin reflected Gaussian KDE; adaptive domain to max+8 bandwidths")
        return cls(family, record)

    def cdf(self, values, *, left=False):
        """Evaluate the cumulative distribution function.

        Parameters
        ----------
        values : array_like
            Evaluation points for the fitted law; scalar or array input.
        left : bool
            Use the left limit P(X < x) instead of the right-continuous CDF P(X <= x).

        Returns
        -------
        ndarray
            Cumulative probabilities with the input shape; left limits are supported only where declared.
        """
        x = np.asarray(values, dtype=float)
        r = self.record
        if r["kind"] == "empirical":
            return np.searchsorted(r["samples"], x, side="left" if left else "right")/r["n"]
        if r["kind"] == "parametric":
            saved = r["fit"]["model"]
            base = BoundedModel(saved["name"], tuple(saved["parameters"])).cdf(x)
        else:
            base = np.interp(x, r["grid"], r["cdf"], left=0., right=1.)
        answer = r["zero_mass"]+(1-r["zero_mass"]-r["one_mass"])*base
        answer = np.where(x < 0, 0., np.where(x >= 1, 1., answer))
        if left:
            answer = np.where(x == 0, 0., np.where(x == 1, 1-r["one_mass"], answer))
        return np.clip(answer, 0, 1)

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
            Invalid quantile probabilities.
        """
        q = np.asarray(probabilities, dtype=float)
        if np.any((q < 0) | (q > 1)) or not np.isfinite(q).all():
            raise ValueError("Invalid quantile probabilities")
        r = self.record
        if r["kind"] == "empirical":
            return np.quantile(r["samples"], q, method="inverted_cdf")
        z = np.clip((q-r["zero_mass"])/(1-r["zero_mass"]-r["one_mass"]), 0, 1)
        if r["kind"] == "parametric":
            saved = r["fit"]["model"]
            answer = BoundedModel(saved["name"], tuple(saved["parameters"])).ppf(z)
        else:
            answer = np.interp(z, r["cdf"], r["grid"])
        return np.where(q <= r["zero_mass"], 0., np.where(q > 1-r["one_mass"], 1., answer))

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {"family": self.family, "record": self.record}
