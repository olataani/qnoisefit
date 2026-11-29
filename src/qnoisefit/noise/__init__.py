"""Small SDK-independent channel executor with explicit location and sampling.

Qubit 0 is the least significant bit. Channel probabilities follow the named
Kraus maps: phase_flip is not phase_damping. Pure-state trajectories are an
unravelling of a channel, not the channel's mixed-state output.
"""
from dataclasses import dataclass, asdict
import numpy as np

I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1., -1.]).astype(complex)


@dataclass(frozen=True)
class Channel:
    """Named one-qubit noise channel with an explicit probability convention.

    Parameters
    ----------
    name : str
        One of amplitude_damping, phase_flip, phase_damping or depolarizing.
    probability : float
        Channel strength in [0, 1], using the named channel convention.

    Returns
    -------
    Channel
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        The name is not a supported explicit channel identifier, or probability is nonfinite or outside [0, 1].
    """
    name: str
    probability: float

    def __post_init__(self):
        if self.name not in ('amplitude_damping', 'phase_flip', 'phase_damping', 'depolarizing'):
            raise ValueError('Use an explicit channel name; ambiguous PD is not accepted')
        if not np.isfinite(self.probability) or not 0 <= self.probability <= 1:
            raise ValueError('Channel probability must lie on [0,1]')

    def kraus(self):
        """Return the named one-qubit channel Kraus operators.

        Returns
        -------
        tuple of ndarrays
            Operators K satisfying sum(K.H @ K) = I.
        """
        p = self.probability
        if self.name == 'amplitude_damping':
            return (np.diag([1., np.sqrt(1-p)]), np.array([[0., np.sqrt(p)], [0., 0.]]))
        if self.name == 'phase_damping':
            return (np.diag([1., np.sqrt(1-p)]), np.diag([0., np.sqrt(p)]))
        if self.name == 'phase_flip':
            return (np.sqrt(1-p)*I, np.sqrt(p)*Z)
        return (np.sqrt(1-p)*I, *(np.sqrt(p/3)*a for a in (X, Y, Z)))


@dataclass(frozen=True)
class NoiseLocation:
    """Insert a channel after this many ideal operations (0 = after preparation).

    Parameters
    ----------
    after_operation : int
        Number of ideal operations preceding the channel; zero means after preparation.
    description : str
        Human-readable label recorded with the insertion point.

    Returns
    -------
    NoiseLocation
        Initialized object; dataclass containers retain the provided values without fitting.

    Raises
    ------
    ValueError
        after_operation is not a nonnegative integer.
    """
    after_operation: int = 0
    description: str = 'after_preparation'

    def __post_init__(self):
        if not isinstance(self.after_operation, int) or self.after_operation < 0:
            raise ValueError('after_operation must be a nonnegative integer')


def _state(value):
    psi = np.asarray(value, dtype=complex)
    n = int(np.log2(psi.size)) if psi.size else -1
    if psi.ndim != 1 or n < 1 or 2**n != psi.size or not np.isfinite(psi).all() or not np.isclose(np.linalg.norm(psi), 1., atol=1e-10, rtol=0):
        raise ValueError('Normalized statevector with a power-of-two length required')
    return psi.copy(), n


def apply_1q(psi, operator, qubit):
    """Apply a one-qubit operator, preserving MATLAB's least-significant order.

    Parameters
    ----------
    psi : array_like
        Statevector in least-significant-qubit order.
    operator : array_like
        Finite 2 by 2 one-qubit operator.
    qubit : int
        Zero-based qubit index; zero is the least significant bit.

    Returns
    -------
    ndarray
        Transformed statevector; normalization is not imposed by this helper.

    Raises
    ------
    ValueError
        Invalid qubit. A finite 2x2 operator is required.
    """
    psi = np.asarray(psi)
    if not isinstance(qubit, (int, np.integer)) or qubit < 0 or 2**qubit >= psi.size:
        raise ValueError('Invalid qubit')
    op = np.asarray(operator)
    if op.shape != (2, 2) or not np.isfinite(op).all():
        raise ValueError('A finite 2x2 operator is required')
    block = psi.reshape(-1, 2, 2**qubit)
    result = np.empty_like(block, dtype=np.result_type(psi, op))
    result[:, 0, :] = op[0, 0]*block[:, 0, :]+op[0, 1]*block[:, 1, :]
    result[:, 1, :] = op[1, 0]*block[:, 0, :]+op[1, 1]*block[:, 1, :]
    return result.reshape(-1)


def trajectory(state, channel, *, rng, wires=None, return_branches=False):
    """One independent channel trajectory. rng accepts Generator/RandomState.

    The random-draw order is fixed for reproducibility. Depolarizing noise
    uses a second draw to choose X, Y or Z after selecting a nonidentity branch.

    Parameters
    ----------
    state : array_like
        Normalized one-dimensional complex statevector with power-of-two length.
    channel : Channel
        Channel object specifying its name and probability.
    rng : numpy.random.Generator or RandomState
        Caller-owned random generator for reproducible branch selection.
    wires : sequence of int or None
        Unique valid qubits receiving the channel; None selects every qubit.
    return_branches : bool
        Include the chosen Kraus/Pauli branch indices when True.

    Returns
    -------
    ndarray or tuple
        Pure state, optionally paired with selected branch indices.

    Raises
    ------
    ValueError
        The state is not a normalized finite power-of-two vector, or wires are repeated or invalid.
    """
    psi, n = _state(state)
    wires = tuple(range(n)) if wires is None else tuple(wires)
    if len(set(wires)) != len(wires) or any(q < 0 or q >= n for q in wires):
        raise ValueError('Unique valid wires required')
    psi /= np.linalg.norm(psi)
    branches = []
    p = channel.probability
    for q in wires:
        if channel.name == 'phase_flip':
            branch = int(rng.random() < p)
            if branch:
                psi = apply_1q(psi, Z, q)
        elif channel.name == 'depolarizing':
            branch = 0
            if rng.random() < p:
                branch = 1+min(2, int(rng.random()*3))
                psi = apply_1q(psi, (X, Y, Z)[branch-1], q)
        else:
            candidates = [apply_1q(psi, k, q) for k in channel.kraus()]
            weights = np.array([np.vdot(a, a).real for a in candidates])
            branch = 0 if rng.random()*weights.sum() < weights[0] else 1
            psi = candidates[branch]/np.sqrt(max(weights[branch], np.finfo(float).eps))
        branches.append(branch)
    psi /= np.linalg.norm(psi)
    return (psi, branches) if return_branches else psi


def density_channel(density, channel, *, wires=None):
    """Apply a trace-preserving channel analytically to selected qubits.

    Parameters
    ----------
    density : array_like
        Normalized positive-semidefinite Hermitian density matrix, dimension at most 256.
    channel : Channel
        Channel object specifying its name and probability.
    wires : sequence of int or None
        Unique valid qubits receiving the channel; None selects every qubit.

    Returns
    -------
    ndarray
        Mixed-state density matrix after the channel.

    Raises
    ------
    ValueError
        Dense analytic execution supports square matrices up to 256 dimensions. A normalized positive-semidefinite density matrix is required. Unique valid wires required.
    """
    rho = np.asarray(density, dtype=complex)
    if rho.ndim != 2 or rho.shape[0] != rho.shape[1] or rho.shape[0] > 256:
        raise ValueError('Dense analytic execution supports square matrices up to 256 dimensions')
    n = int(np.log2(len(rho)))
    if 2**n != len(rho) or not np.allclose(rho, rho.conj().T, atol=1e-10) or not np.isclose(np.trace(rho), 1., atol=1e-10) or np.linalg.eigvalsh(rho).min() < -1e-10:
        raise ValueError('A normalized positive-semidefinite density matrix is required')
    wires = tuple(range(n)) if wires is None else tuple(wires)
    if len(set(wires)) != len(wires) or any(q < 0 or q >= n for q in wires):
        raise ValueError('Unique valid wires required')
    basis = np.eye(len(rho), dtype=complex)
    for q in wires:
        operators = [np.column_stack([apply_1q(v, k, q) for v in basis.T]) for k in channel.kraus()]
        rho = sum(k@rho@k.conj().T for k in operators)
    return rho


def sample_probabilities(probabilities, *, shots, rng):
    """Draw multinomial counts from a normalized probability vector.

    Parameters
    ----------
    probabilities : array_like
        One-dimensional finite nonnegative outcome probabilities summing to one.
    shots : int or None
        Positive number of Born-measurement samples; None returns analytic probabilities.
    rng : numpy.random.Generator or RandomState
        Caller-owned random generator for reproducible branch selection.

    Returns
    -------
    tuple of ndarrays
        Relative frequencies and integer measurement counts.

    Raises
    ------
    ValueError
        Positive integer shots and normalized probabilities required.
    """
    p = np.asarray(probabilities, dtype=float)
    if not isinstance(shots, (int, np.integer)) or shots < 1 or p.ndim != 1 or np.any(p < -1e-12) or not np.isfinite(p).all() or not np.isclose(p.sum(), 1., atol=1e-10):
        raise ValueError('Positive integer shots and normalized probabilities required')
    p = np.maximum(p, 0.)
    counts = rng.multinomial(shots, p/p.sum())
    return counts/shots, counts


def execute(state, *, operations=(), channel=None, location=NoiseLocation(),
            representation='density', channel_seed=0, shots=None, shot_seed=1, wires=None):
    """Ideal unitaries with one explicit channel location; optional Born shots.

    For representation='trajectory', shot probabilities are conditional on that
    single trajectory. Use density for shots from the complete mixed channel.

    Parameters
    ----------
    state : array_like
        Normalized one-dimensional complex statevector with power-of-two length.
    operations : sequence of array_like
        Matching unitary matrices applied in order after preparation.
    channel : Channel or None
        Channel object specifying its name and probability. None applies no noise channel.
    location : NoiseLocation
        Explicit insertion point relative to the ideal operations.
    representation : str
        density for the mixed output or trajectory for one pure-state unravelling.
    channel_seed : int
        Independent seed used for channel trajectories.
    shots : int or None
        Positive number of Born-measurement samples; None returns analytic probabilities.
    shot_seed : int
        Independent seed used for multinomial measurement counts.
    wires : sequence of int or None
        Unique valid qubits receiving the channel; None selects every qubit.

    Returns
    -------
    dict
        State/density output, exact and observed probabilities, counts, and execution condition.

    Raises
    ------
    ValueError
        The state, representation, noise location, wires, unitary operations or shot count is invalid; dense execution also rejects more than eight qubits.
    """
    psi, _ = _state(state)
    if representation not in ('density', 'trajectory') or location.after_operation > len(operations):
        raise ValueError('Invalid representation or noise location')
    if representation == 'density' and psi.size > 256:
        raise ValueError('Use trajectories for more than eight qubits')
    value = np.outer(psi, psi.conj()) if representation == 'density' else psi
    rng = np.random.default_rng(channel_seed)
    for i in range(len(operations)+1):
        if i == location.after_operation and channel is not None:
            value = density_channel(value, channel, wires=wires) if representation == 'density' else trajectory(value, channel, rng=rng, wires=wires)
        if i < len(operations):
            u = np.asarray(operations[i], dtype=complex)
            if u.shape != (psi.size, psi.size) or not np.allclose(u.conj().T@u, np.eye(psi.size), atol=1e-10):
                raise ValueError('Operations must be matching unitary matrices')
            value = u@value@u.conj().T if representation == 'density' else u@value
    p = np.maximum(0., np.diag(value).real if representation == 'density' else np.abs(value)**2)
    p /= p.sum()
    observed, counts = (p.copy(), None) if shots is None else sample_probabilities(p, shots=shots, rng=np.random.default_rng(shot_seed))
    return {'output': value, 'probabilities': p, 'observed_probabilities': observed, 'counts': counts,
            'condition': {'channel': None if channel is None else asdict(channel), 'location': asdict(location),
                          'representation': representation, 'shots': shots, 'channel_seed': channel_seed,
                          'shot_seed': shot_seed, 'qubit_order': 'least_significant_first'}}
