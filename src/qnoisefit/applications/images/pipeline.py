"""Amplitude-image application. Saved prepared images avoid ambiguous resizing."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat
from ...noise import Channel, trajectory
from ...errors import ERRORS

MATLAB_CHANNELS = {'AD': 'amplitude_damping', 'PD': 'phase_flip', 'DP': 'depolarizing'}


def amplitude_encode(image):
    """Normalize a nonnegative image in column-major pixel order.

    Parameters
    ----------
    image : array_like
        Finite nonnegative two-dimensional image with a nonzero norm and power-of-two pixel count.

    Returns
    -------
    ndarray
        Unit-norm real amplitude vector of length equal to pixel count.

    Raises
    ------
    ValueError
        Finite nonnegative grayscale image with power-of-two pixel count required. A zero image has no amplitude encoding.
    """
    pixels = np.asarray(image, dtype=float)
    if pixels.ndim != 2 or not np.isfinite(pixels).all() or np.any(pixels < 0) or pixels.size < 2 or pixels.size & (pixels.size-1):
        raise ValueError('Finite nonnegative grayscale image with power-of-two pixel count required')
    vector = pixels.ravel(order='F')
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError('A zero image has no amplitude encoding')
    return vector/norm


def load_prepared_image(path, *, include_trajectories=False):
    """Read caller-supplied prepared image arrays from a MATLAB file.

    Parameters
    ----------
    path : path-like
        Local input/output file path; no network access is performed.
    include_trajectories : bool
        Include stored cond_data arrays as well as prepared image metadata.

    Returns
    -------
    dict
        Requested image, seed and condition fields present in the archive.

    Raises
    ------
    OSError
        A local file cannot be accessed or written.
    """
    names = ['I', 'a_clean', 'rng_seed', 'img_name', 'channels', 'eta_levels', 'R']
    if include_trajectories:
        names.append('cond_data')
    return loadmat(Path(path), variable_names=names, simplify_cells=True)


def simulate(image, channel, probability, *, repetitions, rng, error_definition='phase_aligned_amplitude'):
    """Generate independent pure-state trajectories for an amplitude image.

    Parameters
    ----------
    image : array_like
        Finite nonnegative two-dimensional image with a nonzero norm and power-of-two pixel count.
    channel : str
        Explicit channel name, or the historical image aliases AD, PD and DP.
    probability : float
        Channel strength in [0, 1], using the named channel convention.
    repetitions : int
        Positive number of independent channel trajectories.
    rng : numpy.random.Generator or RandomState
        Caller-owned random generator for reproducible branch selection.
    error_definition : str
        Identifier in the error registry; component errors retain the trajectory axis.

    Returns
    -------
    tuple
        Ideal state, trajectory states, and errors retaining the trajectory axis.

    Raises
    ------
    ValueError
        The image, explicit channel, channel strength or positive integer trajectory count is invalid.
    KeyError
        error_definition is not registered.
    """
    if not isinstance(repetitions, int) or repetitions < 1:
        raise ValueError('Positive trajectory count required')
    ideal = amplitude_encode(image)
    spec = Channel(MATLAB_CHANNELS.get(channel, channel), float(probability))
    outputs = np.stack([trajectory(ideal, spec, rng=rng) for _ in range(repetitions)])
    # Do not pool trajectories until the statistical sampling unit is declared.
    errors = ERRORS[error_definition](np.broadcast_to(ideal, outputs.shape), outputs)
    return ideal, outputs, errors
