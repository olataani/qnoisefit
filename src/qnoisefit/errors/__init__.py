"""Explicit physical error definitions with fixed support [0,1]."""
from dataclasses import dataclass
import numpy as np


def _paired(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Matching nonempty finite outputs required')
    return a, b


def phase_aligned_amplitude(ideal, noisy):
    """Paper definition |exp(-i arg(<ideal|noisy>)) noisy - ideal| / 2.

    Each final axis is a normalized pure state. Mixed-state density matrices
    cannot be converted to amplitudes. Exactly orthogonal pairs retain the
    input phase (the MATLAB convention); near-orthogonal phases are sensitive.

    Parameters
    ----------
    ideal : array_like
        Finite normalized ideal pure states along the final axis; batch axes are retained.
    noisy : array_like
        Noisy values with the same representation and shape as ideal.

    Returns
    -------
    ndarray
        Absolute aligned amplitude differences divided by two, in [0, 1].

    Raises
    ------
    ValueError
        Outputs differ in shape, are empty/nonfinite, or are not normalized pure states along the final axis.
    """
    a, b = _paired(ideal, noisy)
    if a.ndim < 1 or not np.allclose(np.linalg.norm(a, axis=-1), 1, atol=1e-10, rtol=0) or not np.allclose(np.linalg.norm(b, axis=-1), 1, atol=1e-10, rtol=0):
        raise ValueError('Normalized pure state vectors required on the final axis')
    overlap = np.sum(np.conjugate(a)*b, axis=-1, keepdims=True)
    phase = np.where(np.abs(overlap) > 0, np.exp(-1j*np.angle(overlap)), 1.)
    return np.clip(np.abs(b*phase-a)/2, 0, 1)


def fidelity_change(ideal, noisy):
    """Compute absolute differences between supplied fidelity values.

    Parameters
    ----------
    ideal : array_like
        Real ideal fidelity values in [0, 1].
    noisy : array_like
        Noisy values with the same representation and shape as ideal.

    Returns
    -------
    ndarray
        Elementwise absolute changes in [0, 1]; this does not compute fidelity from states.

    Raises
    ------
    ValueError
        Outputs differ in shape, are empty/nonfinite, or contain complex values or values outside [0, 1].
    """
    a, b = _paired(ideal, noisy)
    if np.iscomplexobj(a) or np.iscomplexobj(b) or np.any((a < 0)|(a > 1)|(b < 0)|(b > 1)):
        raise ValueError('Fidelities must be real probabilities on [0,1]')
    return np.abs(b-a)


def phase_aligned_amplitude_stable(ideal, noisy, *, orthogonal_tolerance=1e-12):
    """Versioned extension for orthogonal states; distinct from MATLAB legacy.

    Above the declared tolerance use overlap alignment. At/below it, fix each
    vector's gauge by making its first near-maximum component real positive.
    This removes roundoff-driven arbitrary phases and is global-phase invariant.
    The orthogonal convention changes componentwise errors and must be recorded.

    Parameters
    ----------
    ideal : array_like
        Finite normalized ideal pure states along the final axis; batch axes are retained.
    noisy : array_like
        Noisy values with the same representation and shape as ideal.
    orthogonal_tolerance : float
        Overlap magnitude at/below which the stable canonical-gauge convention is used.

    Returns
    -------
    ndarray
        Componentwise bounded errors with a versioned orthogonal-state convention.

    Raises
    ------
    ValueError
        Outputs are not matching finite normalized pure states, or orthogonal_tolerance is outside (0, 1).
    """
    if not 0 < orthogonal_tolerance < 1:
        raise ValueError('Orthogonality tolerance must lie in (0,1)')
    a, b = _paired(ideal, noisy)
    original = phase_aligned_amplitude(a, b)
    overlap = np.sum(a.conj()*b, axis=-1)
    def canonical(v):
        magnitude = np.abs(v)
        anchor = np.argmax(magnitude >= magnitude.max(axis=-1, keepdims=True)*(1-1e-12), axis=-1)
        phase = np.take_along_axis(v, np.expand_dims(anchor, -1), axis=-1)
        return v*np.exp(-1j*np.angle(phase))
    stable = np.abs(canonical(b)-canonical(a))/2
    return np.clip(np.where(np.expand_dims(np.abs(overlap) <= orthogonal_tolerance, -1), stable, original), 0, 1)


def total_variation(ideal, noisy):
    """Compute half the L1 distance between probability vectors.

    Parameters
    ----------
    ideal : array_like
        Real nonnegative ideal probabilities normalized along the final axis.
    noisy : array_like
        Noisy values with the same representation and shape as ideal.

    Returns
    -------
    ndarray
        Total variation distances, reducing the final probability axis.

    Raises
    ------
    ValueError
        Outputs differ in shape, are empty/nonfinite, or are not real nonnegative probability vectors normalized along the final axis.
    """
    a, b = _paired(ideal, noisy)
    if np.iscomplexobj(a) or np.iscomplexobj(b) or a.ndim < 1 or np.any(a < 0) or np.any(b < 0) or not np.allclose(a.sum(axis=-1), 1, atol=1e-10, rtol=0) or not np.allclose(b.sum(axis=-1), 1, atol=1e-10, rtol=0):
        raise ValueError('Normalized probability vectors required on the final axis')
    return np.clip(.5*np.sum(np.abs(a-b), axis=-1), 0, 1)


@dataclass(frozen=True)
class ErrorDefinition:
    """Callable bounded-error plugin with declared output interpretation.

    Parameters
    ----------
    name : str
        Identifier for the bounded-error plugin.
    function : callable
        Error plugin taking ideal and noisy arrays and returning finite errors on [0, 1].
    output_kind : str
        scalar or components, declaring the plugin output interpretation.
    support : tuple
        Declared lower and upper support limits, normally (0, 1).

    Returns
    -------
    ErrorDefinition
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    name: str
    function: object
    output_kind: str
    support: tuple = (0., 1.)

    def __call__(self, ideal, noisy):
        """Evaluate the registered error plugin and validate its output.

        Parameters
        ----------
        ideal : array_like
            Ideal values matching noisy in shape: normalized states, fidelities or probability vectors as specified by the error definition.
        noisy : array_like
            Noisy values with the same representation and shape as ideal.

        Returns
        -------
        ndarray
            Finite values on the declared bounded support.

        Raises
        ------
        ValueError
            The plugin returns empty, nonfinite or out-of-support errors. Exceptions from the plugin itself propagate.
        """
        result = np.asarray(self.function(ideal, noisy), dtype=float)
        if not result.size or not np.isfinite(result).all() or np.any((result < 0)|(result > 1)):
            raise ValueError('Error plugin returned invalid bounded errors')
        return result


ERRORS = {}


def register_error(name, function, *, output_kind='scalar', replace=False):
    """Register a validated error-definition plugin.

    Parameters
    ----------
    name : str
        Identifier for the bounded-error plugin.
    function : callable
        Error plugin taking ideal and noisy arrays and returning finite errors on [0, 1].
    output_kind : str
        scalar or components, declaring the plugin output interpretation.
    replace : bool
        Permit replacement of an existing registered identifier.

    Returns
    -------
    None
        The module-level error registry is updated.

    Raises
    ------
    ValueError
        The identifier is already registered without replace=True, function is not callable, or output_kind is neither scalar nor components.
    """
    if name in ERRORS and not replace:
        raise ValueError(f'Error definition {name!r} already registered')
    if output_kind not in ('scalar', 'components') or not callable(function):
        raise ValueError('Specify a callable and scalar/components output kind')
    ERRORS[name] = ErrorDefinition(name, function, output_kind)


register_error('phase_aligned_amplitude', phase_aligned_amplitude, output_kind='components')
register_error('phase_aligned_amplitude_stable_v1', phase_aligned_amplitude_stable, output_kind='components')
register_error('fidelity_change', fidelity_change)
register_error('total_variation', total_variation)
