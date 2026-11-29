"""Reproduce the CPiP example using the installed QNoiseFit distribution.

Default verification never updates reference files. Maintainers create a new
candidate with --write-reference; review and commit its changes explicitly.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ.setdefault('MPLBACKEND', 'Agg')

import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from qnoisefit.applications.images.pipeline import amplitude_encode
from qnoisefit.errors import phase_aligned_amplitude_stable, fidelity_change, total_variation
from qnoisefit.noise import Channel, NoiseLocation, execute, trajectory
from qnoisefit.records import PairedRecord
from qnoisefit.stats import registry
from qnoisefit.stats.distributions import BoundedDistribution
from qnoisefit.stats.diagnostics import CDFReference
from qnoisefit.stats.scaling import QuantileScaling
from qnoisefit.stats.tails import TailReference, tolerance_upper
from qnoisefit.stats.prediction_bounds import prediction_upper
from qnoisefit.stats.resampling import GroupedErrors, bootstrap_ci

ROOT = Path(__file__).resolve().parent
SEED = 2026112701
CHANNELS = ('amplitude_damping', 'depolarizing', 'phase_damping')
LEVELS = (.02, .12)
N_CAL, N_TEST = 48, 128
ZERO_TOL = 1e-14
RTOL, ATOL = 5e-4, 2e-8
# Column-specific absolute tolerances. Coverage can move by one held-out
# observation (1/128) near a tied bound. W1 integrates a step-function
# empirical CDF on a grid that contains sample quantiles, so last-bit
# floating-point differences between platforms can move a grid point across a
# step; cross-platform runs changed W1 by up to 5e-5.
COLUMN_ATOL = {'coverage99': 1/128+ATOL, 'w1': 1e-4}
INPUTS = ('inputs/synthetic.csv', 'inputs/gradient.csv',
          'inputs/checkerboard.csv', 'inputs/disk.csv')
TABLES = ('fits.csv', 'workflow.csv', 'interpolation.csv', 'curves.csv')
FIGURES = ('procedural_images.png', 'distribution_fits.png', 'tail_diagnostics.png')
ASSETS = INPUTS + tuple('expected/'+s for s in TABLES+FIGURES) + (
    'expected/records.json', 'expected/checks.json', 'expected/provenance.json')


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')


def generate_inputs(target):
    """Generate independently seeded laws and images without external inputs."""
    (target/'inputs').mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    rows = []
    laws = {'beta': BoundedDistribution('beta', (2., 20.)),
            'rmk': BoundedDistribution('rmk', (25., 1.5)),
            'ola': BoundedDistribution('ola', (15.,))}
    for name in (*laws, 'rare_tail_mixture'):
        for split, count in (('calibration', 128), ('held_out', 512)):
            u = rng.random(count)
            if name in laws:
                y = laws[name].ppf(u)
            else:
                # 2.5% high-error component: a deliberately misspecified family.
                y = np.where(u < .025, rng.beta(12., 2., count), rng.beta(2., 30., count))
            rows.extend({'law': name, 'split': split, 'input_id': f'{name}-{split}-{i}',
                         'error': float(v)} for i, v in enumerate(y))
    pd.DataFrame(rows).to_csv(target/INPUTS[0], index=False, float_format='%.17g', lineterminator='\n')
    yy, xx = np.mgrid[:16, :16]
    images = {'gradient': (xx+yy)/30., 'checkerboard': ((xx//2+yy//2) % 2).astype(float),
              'disk': (((xx-7.5)**2+(yy-7.5)**2) <= 5.5**2).astype(float)}
    for name, image in images.items():
        with (target/f'inputs/{name}.csv').open('w', newline='\n') as stream:
            np.savetxt(stream, image, delimiter=',', fmt='%.17g')
    return images


def diagnostic_row(law, held, *, dataset, family, calibration_n):
    reference = TailReference.build(held)
    bound = float(law.ppf(.99))
    metrics = reference.metrics(bound)
    q99 = float(metrics['oracle_q'])  # generalized inverse, not linear interpolation
    return {'dataset': dataset, 'family': family, 'calibration_n': calibration_n,
            'held_out_n': len(held), 'status': getattr(law, 'status', 'transport'),
            'w1': CDFReference.from_samples(held, n_grid=501).w1(law),
            'bound99': bound, 'held_out_q99': q99,
            'coverage99': float(metrics['coverage']),
            'bound_q99_ratio': bound/q99 if q99 > 0 else None,
            'pinball99': float(metrics['pinball'])}


def simulate_sample(psi, spec, seed, count):
    rng = np.random.default_rng(seed)
    output = np.stack([trajectory(psi, spec, rng=rng) for _ in range(count)])
    ideal = np.broadcast_to(psi, output.shape)
    component = phase_aligned_amplitude_stable(ideal, output)
    # One independently chosen coordinate per independent trajectory avoids
    # pretending that all 256 coordinates are independent repetitions.
    coordinates = np.random.default_rng(seed+10000).integers(psi.size, size=count)
    sample = component[np.arange(count), coordinates]
    sample[sample <= ZERO_TOL] = 0.
    fidelities = np.clip(np.abs(output@psi.conj())**2, 0, 1)
    return sample, component, fidelities


def workflow(inputs, destination):
    destination.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(inputs/'inputs/synthetic.csv')
    images = {name: np.loadtxt(inputs/f'inputs/{name}.csv', delimiter=',')
              for name in ('gradient', 'checkerboard', 'disk')}
    fit_rows, curves, physics, records = [], [], [], []
    datasets = {}
    for name, group in frame.groupby('law', sort=True):
        datasets['synthetic/'+name] = (group[group.split == 'calibration'].error.to_numpy(),
                                       group[group.split == 'held_out'].error.to_numpy())
    scale_samples = {}
    for image_index, (name, image) in enumerate(images.items()):
        psi = amplitude_encode(image)
        for channel_index, channel in enumerate(CHANNELS):
            for level_index, level in enumerate(LEVELS):
                dataset = f'{name}/{channel}/{level:.2f}'
                spec = Channel(channel, level)
                seed = SEED+100+image_index*100+channel_index*10+level_index*2
                cal, _, _ = simulate_sample(psi, spec, seed, N_CAL)
                held, components, fidelities = simulate_sample(psi, spec, seed+1, N_TEST)
                datasets[dataset] = (cal, held)
                analytic = execute(psi, channel=spec, location=NoiseLocation(), representation='density')
                rho = analytic['output']
                fidelity = float(np.clip(np.vdot(psi, rho@psi).real, 0, 1))
                row = {'dataset': dataset, 'image': name, 'channel': channel, 'strength': level,
                       'analytic_trace': float(np.trace(rho).real),
                       'analytic_fidelity_change': float(fidelity_change(1., fidelity)),
                       'analytic_tv': float(total_variation(np.abs(psi)**2, analytic['probabilities'])),
                       'trajectory_mean_amplitude_error': float(components.mean()),
                       'trajectory_mean_fidelity_change': float(fidelity_change(np.ones_like(fidelities), fidelities).mean())}
                physics.append(row)
                records.append(PairedRecord(input_id=name, application='procedural_images',
                    condition=analytic['condition'], ideal_output_summary={'fidelity': 1.},
                    noisy_output_summary={'fidelity': fidelity},
                    error={'definition': 'fidelity_change', 'values': [row['analytic_fidelity_change']]},
                    metadata={'error_definition': 'fidelity_change', 'dataset': dataset}).to_dict())
                if name == 'gradient' and channel == 'amplitude_damping':
                    scale_samples[level] = cal
    for dataset, (cal, held) in sorted(datasets.items()):
        for family in registry.names:
            fitted = registry.fit(family, cal)
            fit_rows.append(diagnostic_row(fitted, held, dataset=dataset, family=family, calibration_n=len(cal)))
            if dataset.startswith('synthetic/'):
                grid = np.linspace(0, 1, 101)
                curves.extend({'dataset': dataset, 'family': family, 'x': float(x), 'cdf': float(y)}
                              for x, y in zip(grid, fitted.cdf(grid)))
    # Withhold the middle noise strength completely from fitting.
    psi = amplitude_encode(images['gradient'])
    target, _, _ = simulate_sample(psi, Channel('amplitude_damping', .07), SEED+5000, 256)
    interpolated = [diagnostic_row(QuantileScaling.fit(scale_samples, family, grid_size=301).predict(.07),
        target, dataset='gradient/amplitude_damping/0.07', family=family,
        calibration_n=2*N_CAL) for family in registry.names]
    shot = execute(psi, channel=Channel('amplitude_damping', .12), shots=4096, shot_seed=SEED+6000)
    cal, held = datasets['synthetic/beta']
    groups = GroupedErrors(tuple(np.array([x]) for x in held),
                           tuple(f'held-{i}' for i in range(len(held))), 'independent synthetic draw')
    checks = {'seed': SEED, 'dataset_count': len(datasets), 'fit_count': len(fit_rows),
              'families': list(registry.names), 'workflow_conditions': len(physics),
              'interpolation_source_levels': list(LEVELS), 'interpolation_target': .07,
              'shot_count': int(shot['counts'].sum()),
              'shot_tv_to_analytic': float(total_variation(shot['probabilities'], shot['observed_probabilities'])),
              'prediction_bound': prediction_upper(cal), 'tolerance_bound': tolerance_upper(cal),
              'held_mean_bootstrap': bootstrap_ci(groups, np.mean, repetitions=40, seed=SEED+7000),
              'fit_status_counts': dict(Counter(row['status'] for row in fit_rows))}
    for filename, rows in zip(TABLES, (fit_rows, physics, interpolated, curves)):
        pd.DataFrame(rows).to_csv(destination/filename, index=False, float_format='%.17g', lineterminator='\n')
    write_json(destination/'checks.json', checks)
    write_json(destination/'records.json', records)
    figures(images, pd.DataFrame(curves), pd.DataFrame(fit_rows), destination)
    return checks


def figures(images, curves, fits, destination):
    plt.rcParams.update({'font.size': 9, 'figure.dpi': 120})
    fig, axes = plt.subplots(1, 3, figsize=(8, 2.8), layout='constrained')
    for ax, (name, image) in zip(axes, images.items()):
        ax.imshow(image, cmap='gray', vmin=0, vmax=1); ax.set_title(name); ax.set_axis_off()
    fig.savefig(destination/FIGURES[0]); plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(8, 6), layout='constrained')
    for ax, (dataset, group) in zip(axes.flat, curves.groupby('dataset')):
        for family in ('beta', 'rmk', 'ola', 'empirical', 'kde'):
            g = group[group.family == family]
            ax.plot(g.x, g.cdf, label=family)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), title=dataset.split('/')[-1], xlabel='Bounded error', ylabel='CDF')
    axes.flat[0].legend(fontsize=7)
    fig.savefig(destination/FIGURES[1]); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout='constrained')
    g = fits[fits.dataset == 'synthetic/rare_tail_mixture']
    for ax, column, title in zip(axes, ('coverage99', 'bound_q99_ratio'), ('Held-out coverage', 'Bound / held-out q99')):
        ax.bar(g.family, g[column]); ax.tick_params(axis='x', rotation=70)
        ax.axhline(.99 if column == 'coverage99' else 1., color='black', linestyle='--')
        ax.set_title(title)
    fig.savefig(destination/FIGURES[2]); plt.close(fig)


def verify_manifest(root=ROOT):
    manifest = json.loads((root/'MANIFEST.json').read_text(encoding='utf-8'))
    if set(manifest['files']) != set(ASSETS):
        raise AssertionError('Manifest asset list differs from the fixed whitelist')
    for name, info in manifest['files'].items():
        if hashlib.sha256((root/name).read_bytes()).hexdigest() != info['sha256']:
            raise AssertionError(f'Manifest mismatch: {name}')


def compare_json(expected, actual, path='root'):
    if isinstance(expected, dict):
        assert set(expected) == set(actual), path
        for key in expected: compare_json(expected[key], actual[key], path+'/'+key)
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i, (a, b) in enumerate(zip(expected, actual)): compare_json(a, b, f'{path}/{i}')
    elif isinstance(expected, int) and not isinstance(expected, bool):
        assert actual == expected, path
    elif isinstance(expected, float):
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, err_msg=path)
    else:
        assert actual == expected, path


def table_mismatches(expected, actual, label):
    """Compare every column and return the mismatches, so one run reports all."""
    assert list(expected.columns) == list(actual.columns), label
    assert expected.shape == actual.shape, label
    problems = []
    for column in expected:
        try:
            if pd.api.types.is_integer_dtype(expected[column]):
                np.testing.assert_array_equal(actual[column], expected[column], err_msg=column)
            elif pd.api.types.is_numeric_dtype(expected[column]):
                np.testing.assert_allclose(actual[column], expected[column], rtol=RTOL,
                                           atol=COLUMN_ATOL.get(column, ATOL), equal_nan=True, err_msg=column)
            else:
                assert expected[column].fillna('').tolist() == actual[column].fillna('').tolist(), column
        except AssertionError as exc:
            problems.append(f'{label}, column {column}: {str(exc).strip()}')
    return problems


def compare_tables(expected, actual, label='table'):
    problems = table_mismatches(expected, actual, label)
    assert not problems, '\n'.join(problems)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-reference', action='store_true', help='Explicit maintainer-only reference generation')
    parser.add_argument('--output', type=Path, help='New directory for regenerated outputs and runtime report')
    args = parser.parse_args()
    started = time.perf_counter()
    status = 'FAIL'
    try:
        if not args.write_reference: verify_manifest()
        with tempfile.TemporaryDirectory(prefix='qnoisefit-example-') as temporary:
            target = ROOT if args.write_reference else Path(temporary)
            generate_inputs(target)
            problems = []
            if not args.write_reference:
                for name in INPUTS:
                    problems += table_mismatches(pd.read_csv(ROOT/name), pd.read_csv(target/name), name)
            checks = workflow(target, target/'expected')
            if not args.write_reference:
                for name in TABLES:
                    problems += table_mismatches(pd.read_csv(ROOT/'expected'/name),
                                                 pd.read_csv(target/'expected'/name), 'expected/'+name)
                for name in ('checks.json', 'records.json'):
                    try:
                        compare_json(json.loads((ROOT/'expected'/name).read_text()),
                                     json.loads((target/'expected'/name).read_text()), name)
                    except AssertionError as exc:
                        problems.append(f'expected/{name}: {exc}')
                if problems:
                    raise AssertionError(f'{len(problems)} comparison(s) outside tolerance:\n'+'\n'.join(problems))
                for name in FIGURES:
                    # Renderers may change PNG bytes; numerical plot sources are
                    # checked above, while reference PNG integrity is SHA-checked.
                    assert (target/'expected'/name).stat().st_size > 1000
            elapsed = time.perf_counter()-started
            provenance = {'package_version': importlib.metadata.version('qnoisefit'), 'seed': SEED,
                'runtime_seconds': round(elapsed, 3), 'platform': platform.platform(),
                'processor': platform.processor(), 'logical_cpus': os.cpu_count(),
                'python': platform.python_version(), 'blas_threads': 1,
                'dependencies': {n: importlib.metadata.version(n) for n in ('numpy', 'scipy', 'pandas', 'matplotlib')},
                'tolerances': {'rtol': RTOL, 'atol': ATOL, 'coverage_atol': COLUMN_ATOL['coverage99'],
                               'w1_atol': COLUMN_ATOL['w1']},
                'purpose': 'Software regression example; not evidence of universal predictive superiority'}
            if args.write_reference:
                write_json(ROOT/'expected/provenance.json', provenance)
                write_json(ROOT/'MANIFEST.json', {'schema': 1, 'seed': SEED, 'files': {
                    name: {'sha256': hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),
                           'bytes': (ROOT/name).stat().st_size,
                           'origin': 'Generated locally by examples/test_run/run.py; no external data'} for name in ASSETS}})
            if args.output:
                import shutil
                args.output.mkdir(parents=True, exist_ok=False)
                shutil.copytree(target/'expected', args.output/'results')
                write_json(args.output/'verification.json', provenance | {'passed': True, 'checks': checks})
            status = 'PASS'
            print(f'PASS: {checks["fit_count"]} fits; {checks["workflow_conditions"]} image/channel/strength conditions; '
                  f'10 interpolated laws; analytic, trajectory and 4096-shot execution; {elapsed:.2f} seconds.')
            print(f'Machine: {provenance["platform"]}; {provenance["processor"]}; Python {provenance["python"]}.')
    except Exception as exc:
        print(f'FAIL: {type(exc).__name__}: {exc}; runtime {time.perf_counter()-started:.2f} seconds.')
        raise
    return 0 if status == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
