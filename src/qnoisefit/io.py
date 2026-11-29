"""Application-independent serialization, provenance and environment metadata."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np


def _default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def save_json(path, data):
    """Serialize JSON with NumPy/path support and reject nonfinite values.

    Parameters
    ----------
    path : path-like
        Local input/output file path; no network access is performed.
    data : JSON-compatible object
        Value to serialize; NumPy scalars/arrays and paths are supported.

    Returns
    -------
    None
        Creates parent directories and writes or replaces the specified file.

    Raises
    ------
    OSError
        The destination cannot be written.
    ValueError
        The value contains NaN or infinity, which strict JSON rejects.
    TypeError
        A value is not JSON-serializable or handled by the NumPy/path conversion helper.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=_default, allow_nan=False), encoding="utf-8")


def fingerprint(path):
    """Stream a local file into a SHA-256 digest.

    Parameters
    ----------
    path : path-like
        Local input/output file path; no network access is performed.

    Returns
    -------
    str
        Lowercase hexadecimal SHA-256 digest.

    Raises
    ------
    OSError
        A local file cannot be accessed or written.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def environment_versions():
    """Report Python, package and optional-library versions.

    Returns
    -------
    dict
        Version strings; unavailable optional packages have value None.
    """
    from . import __version__
    result = {"python": platform.python_version(), "qnoisefit_source": __version__}
    for name in ("qnoisefit", "numpy", "scipy", "pandas", "matplotlib", "h5py", "scikit-learn"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = None
    return result
