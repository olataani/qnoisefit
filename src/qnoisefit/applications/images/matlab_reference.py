"""Read MATLAB v7.3 reference files through HDF5, without MATLAB runtime."""
from pathlib import Path
import hashlib

import numpy as np


class MatlabReference:
    """Read-only MATLAB v7.3 archive decoder requiring the matlab optional extra.

    Parameters
    ----------
    path : path-like
        Local input/output file path; no network access is performed.

    Returns
    -------
    MatlabReference
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    def __init__(self, path):
        """Initialize the object using the declared configuration.

        Parameters
        ----------
        path : path-like
            Local input/output file path; no network access is performed.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.

        Raises
        ------
        ImportError
            The matlab optional dependency is unavailable.
        OSError
            The local HDF5 archive cannot be opened.
        """
        import h5py
        self.path = Path(path)
        self.file = h5py.File(self.path, "r")

    def close(self):
        """Close cached archive handles.

        Returns
        -------
        None
            Owned local file handles are released.
        """
        self.file.close()

    def __enter__(self):
        """Enter a read-only archive context.

        Returns
        -------
        MatlabReference
            This already opened archive reader.
        """
        return self

    def __exit__(self, *args):
        """Close the archive when leaving its context.

        Parameters
        ----------
        args : tuple
            Exception type, value and traceback supplied by the context manager.

        Returns
        -------
        None
            Exceptions in the context body are not suppressed.

        Raises
        ------
        OSError
            The underlying HDF5 handle cannot be closed.
        """
        self.close()

    def read(self, obj):
        """Decode a MATLAB HDF5 key, dataset or group recursively.

        Parameters
        ----------
        obj : str or HDF5 object
            Archive key, dataset or group to decode recursively.

        Returns
        -------
        object
            Dictionary, character string, list or NumPy array according to archive type.

        Raises
        ------
        KeyError
            A required serialized field or archive key is absent.
        """
        import h5py
        if isinstance(obj, (str, bytes)):
            obj = self.file[obj]
        if isinstance(obj, h5py.Group):
            return {key: self.read(value) for key, value in obj.items()}
        cls = obj.attrs.get("MATLAB_class", b"")
        if cls == b"char":
            return "".join(chr(int(v)) for v in obj[()].ravel())
        if h5py.check_dtype(ref=obj.dtype) is not None:
            return [self.read(self.file[ref]) if ref else None for ref in obj[()].ravel()]
        return np.asarray(obj[()])

    def condition(self, image=0, channel=0, level=0):
        """Read error observations and identity fields for an archived cell.

        Parameters
        ----------
        image : int
            Zero-based image index in the reference archive.
        channel : int
            Zero-based channel index in the reference archive.
        level : int
            Zero-based noise-level index in the reference archive.

        Returns
        -------
        dict
            y, image, channel and eta arrays for the selected cell.

        Raises
        ------
        KeyError
            Required condition fields or HDF5 references are absent.
        IndexError
            A requested archive index is out of range.
        """
        ref = self.file["fit_data"][level, channel, image]
        group = self.file[ref]
        # Load only y and the identity fields, not all stored trajectories.
        return {name: self.read(group[name]) for name in ("y", "image", "channel", "eta")}

    def fit(self, model, image=0, channel=0, level=0):
        """Read archived fitted parameters and diagnostics; do not refit.

        Parameters
        ----------
        model : str
            Archive model name; beta and rmk aliases are expanded to the stored names.
        image : int
            Zero-based image index in the reference archive.
        channel : int
            Zero-based channel index in the reference archive.
        level : int
            Zero-based noise-level index in the reference archive.

        Returns
        -------
        dict
            theta_hat, minus2logL, W1, model and status arrays.

        Raises
        ------
        ValueError
            The requested model name is absent from model_names.
        KeyError
            Required summary fields or HDF5 references are absent.
        IndexError
            A requested archive index is out of range.

        Notes
        -----
        Registered bounded-law fits record expected optimization failures as empirical
        fallbacks. Low-level continuous fitters instead propagate fitting errors.
        """
        names = self.read("model_names")
        canonical = {"beta": "Beta", "rmk": "Reflected Modified Kumaraswamy"}.get(model, model)
        index = names.index(canonical)
        ref = self.file["fit_summary"][index, level, channel, image]
        group = self.file[ref]
        return {name: self.read(group[name]) for name in ("theta_hat", "minus2logL", "W1", "model", "status")}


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
        The input file cannot be opened or read.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()

