"""One versioned paired-record schema; vectors may use an NPZ artifact reference."""
from dataclasses import dataclass, asdict, field
import json
from pathlib import Path
import numpy as np


@dataclass
class PairedRecord:
    """Versioned ideal/noisy record with inline or artifact-backed bounded errors.

    Parameters
    ----------
    input_id : str
        Stable input identifier, unique within the intended dataset.
    application : str
        Caller-defined application name; the core imposes no detector semantics.
    condition : dict
        Noise channel, strength, location, representation and sampling metadata.
    ideal_output_summary : dict
        Serializable summary of the ideal output.
    noisy_output_summary : dict
        Serializable summary of the corresponding noisy output.
    error : dict
        Error definition identifier plus values, or a relative checksummed artifact reference.
    metadata : dict or None
        Caller-supplied provenance, sampling-unit and application information.

    Returns
    -------
    PairedRecord
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        input_id/application is absent, inline errors are empty/nonfinite/outside [0, 1], or an error definition or required artifact field is missing.
    """
    input_id: str
    application: str
    condition: dict
    ideal_output_summary: dict
    noisy_output_summary: dict
    error: dict
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not str(self.input_id) or not self.application:
            raise ValueError('input_id and application are required')
        if 'definition' not in self.error or ('values' not in self.error and 'artifact' not in self.error):
            raise ValueError('Error needs definition plus values or an artifact reference')
        if 'values' in self.error:
            y = np.asarray(self.error['values'], dtype=float)
            if not y.size or not np.isfinite(y).all() or np.any((y < 0)|(y > 1)):
                raise ValueError('Error values must lie on [0,1]')
        if 'artifact' in self.error and not {'path', 'key', 'index', 'sha256'}.issubset(self.error['artifact']):
            raise ValueError('Error artifact needs path, key, index and sha256')

    def to_dict(self):
        """Serialize the current object and recorded provenance.

        Returns
        -------
        dict
            JSON-compatible representation, except for explicitly documented external array payloads.
        """
        return {'schema_version': '1.0', **asdict(self)}

    @classmethod
    def from_dict(cls, value):
        """Restore an object from its serialized mapping.

        Parameters
        ----------
        value : dict
            Serialized paired-record mapping with schema_version.

        Returns
        -------
        object
            Reconstructed instance of this class; fitted parameters are not re-estimated.

        Raises
        ------
        KeyError
            schema_version is absent.
        TypeError
            Required constructor fields are missing or unexpected fields are present.
        ValueError
            The schema version is unsupported or the reconstructed record fails validation.
        """
        value = dict(value)
        if value.pop('schema_version') != '1.0':
            raise ValueError('Unsupported paired-record schema version')
        return cls(**value)


def write_records(path, records):
    """Write versioned paired records to a new JSON-lines file.

    Parameters
    ----------
    path : path-like
        Local input/output file path; no network access is performed.
    records : iterable of PairedRecord
        Records written one per JSON line; existing files are not overwritten.

    Returns
    -------
    None
        Records are written locally; an existing file raises FileExistsError.

    Raises
    ------
    FileExistsError
        The destination already exists; records are never overwritten.
    OSError
        The output directory or file cannot be created or written.
    ValueError
        A record contains a nonfinite JSON number.
    TypeError
        A record contains a value that JSON cannot serialize.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        for record in records:
            stream.write(json.dumps(record.to_dict(), allow_nan=False)+'\n')


def read_records(path):
    """Iterate over versioned paired records in a JSON-lines file.

    Parameters
    ----------
    path : path-like
        Local input/output file path; no network access is performed.

    Returns
    -------
    iterator of PairedRecord
        Validated records in file order.

    Raises
    ------
    OSError
        The source file cannot be read.
    ValueError
        A line contains invalid JSON, an unsupported schema version or invalid record values.
    KeyError
        A parsed record lacks schema_version.
    TypeError
        The parsed record has missing or unexpected constructor fields.
    """
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            yield PairedRecord.from_dict(json.loads(line))


class ErrorArtifactReader:
    """Context manager verifying each relative NPZ artifact once per session.

    Parameters
    ----------
    directory : path-like
        Output directory or root directory for relative error artifacts.

    Returns
    -------
    ErrorArtifactReader
        Initialized object; dataclass containers retain the provided values without fitting.
    """
    def __init__(self, directory):
        """Initialize the object using the declared configuration.

        Parameters
        ----------
        directory : path-like
            Output directory or root directory for relative error artifacts.

        Returns
        -------
        None
            Instance state is initialized; fitting is separate unless stated otherwise.
        """
        self.directory = Path(directory).resolve()
        self._archives = {}
        self._last_array_key = None
        self._last_array = None

    def values(self, record):
        """Load and verify bounded error values from a paired record.

        Parameters
        ----------
        record : PairedRecord
            Validated paired record holding inline values or an artifact reference.

        Returns
        -------
        ndarray
            Inline or checksummed artifact errors; artifact paths cannot escape the root.

        Raises
        ------
        ValueError
            An artifact escapes the declared directory, fails its checksum, or contains invalid bounded values.
        OSError
            The referenced file cannot be read.
        KeyError
            The artifact key or required reference field is absent.
        IndexError
            The requested array index is out of range.
        """
        if 'values' in record.error:
            return np.asarray(record.error['values'], dtype=float)
        ref = record.error['artifact']
        path = (self.directory/ref['path']).resolve()
        if not path.is_relative_to(self.directory):
            raise ValueError('Artifact reference escapes its declared directory')
        key = (path, ref['sha256'])
        if key not in self._archives:
            from .io import fingerprint
            if fingerprint(path) != ref['sha256']:
                raise ValueError('Artifact checksum mismatch')
            self._archives[key] = np.load(path, allow_pickle=False)
        array_key = (key, ref['key'])
        if self._last_array_key != array_key:
            self._last_array = self._archives[key][ref['key']]
            self._last_array_key = array_key
        values = np.asarray(self._last_array[ref['index']], dtype=float)
        if not values.size or not np.isfinite(values).all() or np.any((values < 0)|(values > 1)):
            raise ValueError('Artifact contains invalid bounded errors')
        return values

    def close(self):
        """Close cached archive handles.

        Returns
        -------
        None
            Owned local file handles are released.
        """
        for archive in self._archives.values():
            archive.close()
        self._archives.clear()
        self._last_array_key = self._last_array = None

    def __enter__(self):
        """Enter the checksum-verifying artifact context.

        Returns
        -------
        ErrorArtifactReader
            This reader; arrays are opened lazily by values().
        """
        return self

    def __exit__(self, *args):
        """Close all cached NPZ archives on context exit.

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
            An underlying archive handle cannot be closed.
        """
        self.close()
