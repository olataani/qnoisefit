import json
import subprocess
import sys
import numpy as np
import pytest
from qnoisefit.stats import registry, ModelRegistry, UnsupportedCapability
from qnoisefit.stats.resampling import GroupedErrors, bootstrap_ci, small_sample_efficiency
from qnoisefit.stats.scaling import QuantileScaling, QuantileGridLaw
from qnoisefit.noise import Channel, NoiseLocation, trajectory, density_channel, execute, X
from qnoisefit.errors import ERRORS, phase_aligned_amplitude, phase_aligned_amplitude_stable, total_variation
from qnoisefit.records import PairedRecord, read_records, write_records, ErrorArtifactReader
from qnoisefit.calibration import calibrate_score


def test_core_import_does_not_load_applications():
    code = '''
import sys
from importlib.abc import MetaPathFinder
class Block(MetaPathFinder):
 def find_spec(self, fullname, path=None, target=None):
  if fullname.startswith('qnoisefit.applications') or fullname.split('.')[0] in ('pennylane','sklearn','h5py'):
   raise RuntimeError('Core reached application/optional dependency: '+fullname)
sys.meta_path.insert(0, Block())
import qnoisefit
from qnoisefit import stats, noise, errors, records, calibration
assert len(qnoisefit.registry.names) == 10
'''
    done = subprocess.run([sys.executable,'-c',code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize('family', registry.names)
def test_registry_contract_atoms_and_likelihood(family):
    y = np.r_[np.zeros(10), np.linspace(.01,.8,100), np.ones(5)]
    fit = registry.fit(family, y)
    from qnoisefit.stats import fit_noise_model
    public = fit_noise_model(y, family)
    assert public.support == fit.support and public.n_params == fit.n_params
    assert public.capabilities == fit.capabilities
    assert fit.support == (0.,1.)
    assert fit.cdf(0) == pytest.approx(10/115)
    assert np.exp(fit.logmass(1)) == pytest.approx(5/115)
    if family == 'empirical':
        with pytest.raises(UnsupportedCapability):
            fit.logpdf([.1])
        assert fit.n_params is None
    else:
        assert np.isfinite(fit.loglikelihood(y))
        assert np.isneginf(fit.logpdf([0.,1.])).all()
        assert fit.n_params is None if family == 'kde' else fit.n_params >= 3


def test_registry_plugin_and_collision():
    custom = ModelRegistry()
    custom.register('custom', lambda x: registry.fit('empirical', x))
    assert custom.fit('custom', [.1,.2]).ppf(.5) == .1
    with pytest.raises(ValueError):
        custom.register('custom', lambda x: None)


def test_physical_errors_and_orthogonal_gauge():
    a = np.array([1., 1.])/np.sqrt(2)
    b = np.array([1.,-1.])/np.sqrt(2)
    np.testing.assert_allclose(phase_aligned_amplitude(a, 1j*a), 0, atol=1e-15)
    expected = phase_aligned_amplitude_stable(a,b)
    for angle in (.4, 1.7, -2.8):
        np.testing.assert_allclose(phase_aligned_amplitude_stable(a*np.exp(-.7j),b*np.exp(angle*1j)), expected, atol=1e-15)
    assert total_variation([.2,.8],[.5,.5]) == pytest.approx(.3)
    with pytest.raises(ValueError):
        phase_aligned_amplitude(np.eye(2)/2, np.eye(2)/2)
    assert ERRORS['fidelity_change'](.8,.6) == pytest.approx(.2)


@pytest.mark.parametrize('name', ['amplitude_damping','phase_flip','depolarizing','phase_damping'])
def test_channel_kraus_and_trajectory_ensemble(name):
    channel = Channel(name,.3)
    np.testing.assert_allclose(sum(k.conj().T@k for k in channel.kraus()), np.eye(2), atol=1e-15)
    state = np.array([np.sqrt(.3),np.sqrt(.7)])
    rho = density_channel(np.outer(state,state),channel)
    rng = np.random.default_rng(13)
    draws = np.array([trajectory(state,channel,rng=rng) for _ in range(4000)])
    sampled = np.einsum('ni,nj->ij',draws,draws.conj())/len(draws)
    np.testing.assert_allclose(sampled,rho,atol=.025,rtol=0)


def test_noise_location_and_shots_are_separate():
    channel = Channel('amplitude_damping',1.)
    before = execute([1.,0.],operations=[X],channel=channel,location=NoiseLocation(0))
    after = execute([1.,0.],operations=[X],channel=channel,location=NoiseLocation(1))
    np.testing.assert_array_equal(before['probabilities'],[0.,1.])
    np.testing.assert_array_equal(after['probabilities'],[1.,0.])
    shots = execute([1/np.sqrt(2)]*2, shots=10000, shot_seed=5)
    assert shots['counts'].sum() == 10000
    assert abs(shots['observed_probabilities'][0]-.5) < .02
    with pytest.raises(ValueError):
        Channel('PD',.1)


def test_group_bootstrap_keeps_correlated_components_together():
    groups = GroupedErrors((np.zeros(100), np.ones(100)), ('a','b'), 'trajectory')
    result = bootstrap_ci(groups,np.mean,repetitions=200,seed=4)
    assert result['lower'] == 0 and result['upper'] == 1
    with pytest.raises(ValueError, match='overlap'):
        small_sample_efficiency(groups, groups, budgets=(1,), families=('empirical',))


def test_scaling_learns_only_source_levels():
    fit = QuantileScaling.fit({.1: np.linspace(.01,.1,100), .3: np.linspace(.03,.3,100)}, 'empirical')
    np.testing.assert_allclose(fit.predict(.2).ppf([.5,.9]),
                               (fit.predict(.1).ppf([.5,.9])+fit.predict(.3).ppf([.5,.9]))/2)
    assert np.all(np.diff(fit.predict(.8).ppf(np.linspace(0,1,100))) >= 0)


def test_scaling_cdf_keeps_interior_and_endpoint_atoms():
    law = QuantileGridLaw(np.array([0.,.5,.5,1.]), np.array([0.,.25,.75,1.]))
    np.testing.assert_allclose(law.cdf([-.1,.25,.5,.75,1.]),[0.,.125,.75,.875,1.])
    endpoint = QuantileGridLaw(np.array([0.,0.,1.,1.]),np.array([0.,.2,.8,1.]))
    np.testing.assert_allclose(endpoint.cdf([-.1,0.,.5,.999,1.]),[0.,.2,.5,.7994,1.])


def test_record_and_generic_threshold(tmp_path):
    record = PairedRecord('x','new_application',{'shots':None},{'v':1.},{'v':.8},
                          {'definition':'fidelity_change','values':.2},{'group_id':'x'})
    write_records(tmp_path/'records.jsonl',[record])
    assert list(read_records(tmp_path/'records.jsonl'))[0].to_dict() == record.to_dict()
    upper = calibrate_score(np.arange(100)-50,target_rate=.01)
    lower = calibrate_score(np.arange(100)-50,target_rate=.01,tail='lower')
    assert upper.predict([50])[0] and lower.predict([-51])[0]


def test_record_artifact_verification(tmp_path):
    from qnoisefit.io import fingerprint
    path = tmp_path/'errors.npz'
    np.savez_compressed(path, errors=[[.1,.2],[.3,.4]])
    record = PairedRecord('x','images',{}, {}, {}, {'definition':'components',
        'artifact':{'path':path.name,'key':'errors','index':1,'sha256':fingerprint(path)}})
    with ErrorArtifactReader(tmp_path) as reader:
        np.testing.assert_array_equal(reader.values(record),[.3,.4])
    record.error['artifact']['sha256'] = 'wrong'
    with ErrorArtifactReader(tmp_path) as reader, pytest.raises(ValueError,match='checksum'):
        reader.values(record)
