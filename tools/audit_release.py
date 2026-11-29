"""Audit source checkouts and strict distribution contents separately."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import zipfile

# Character codes avoid the denylist matching its own source. All tokens are
# exercised by a canary test. Never encode application code to bypass this check.
TOKEN_CODES = [[99, 114, 101, 100, 105, 116, 99, 97, 114, 100], [67, 58, 92, 85, 115, 101, 114, 115], [67, 58, 47, 85, 115, 101, 114, 115], [79, 110, 101, 68, 114, 105, 118, 101]]
# Maintainers may add private terms for a local audit, comma-separated, without
# publishing them: QNOISEFIT_AUDIT_EXTRA=term1,term2
EXTRA_TOKENS = tuple(term.strip() for term in os.environ.get('QNOISEFIT_AUDIT_EXTRA', '').split(',') if term.strip())
FORBIDDEN = tuple(''.join(map(chr, value)) for value in TOKEN_CODES) + EXTRA_TOKENS
DATA_SUFFIXES = {'.csv', '.tsv', '.npy', '.npz', '.mat', '.h5', '.hdf5', '.png',
                 '.jpg', '.jpeg', '.tif', '.tiff', '.gif', '.pdf', '.pkl', '.pickle', '.pyc'}
EXCLUDED_PARTS = {'runs', '.cache', '__pycache__', '.pytest_cache', '.venv', 'history', '.git', 'build'}
GENERATED_PARTS = {'__pycache__', '.pytest_cache', '.venv', 'build'}
TEST_ASSETS = {f'examples/test_run/{name}' for name in (
    'inputs/synthetic.csv', 'inputs/gradient.csv', 'inputs/checkerboard.csv', 'inputs/disk.csv',
    'expected/fits.csv', 'expected/workflow.csv', 'expected/interpolation.csv', 'expected/curves.csv',
    'expected/records.json', 'expected/checks.json', 'expected/provenance.json',
    'expected/procedural_images.png', 'expected/distribution_fits.png', 'expected/tail_diagnostics.png')}
TEST_SOURCE = {'examples/test_run/run.py', 'examples/test_run/README.md', 'examples/test_run/MANIFEST.json'}
DOCUMENT_ASSETS = {'docs/USER_MANUAL.pdf'}


def verified_assets(entries, violations, prefix=''):
    """Validate fixed manifest paths and hashes independently in each container."""
    permitted = set()
    for manifest, expected, base in (
        ('examples/test_run/MANIFEST.json', TEST_ASSETS, 'examples/test_run/'),
        ('tools/release_assets.json', DOCUMENT_ASSETS, ''),
    ):
        present = manifest in entries
        if not present and not expected.intersection(entries):
            continue
        try:
            record = json.loads(entries[manifest])
            declared = {base+k: v for k, v in record['files'].items()}
            if record['schema'] != 1 or set(declared) != expected:
                raise ValueError('manifest whitelist mismatch')
            for name, info in declared.items():
                payload = entries[name]
                if hashlib.sha256(payload).hexdigest() != info['sha256'] or len(payload) != info['bytes']:
                    raise ValueError('asset checksum or size mismatch: '+name)
            if manifest == 'tools/release_assets.json':
                if hashlib.sha256(entries['docs/USER_MANUAL.md']).hexdigest() != record['source_sha256']:
                    raise ValueError('manual source changed without rebuilding PDF')
            permitted.update(declared)
        except (KeyError, ValueError, TypeError) as exc:
            violations.append({'file': prefix+manifest, 'reason': 'invalid asset manifest: '+str(exc)})
    return permitted


def _generated(name, *, allow_source_metadata=False):
    return any(part in GENERATED_PARTS or (part.endswith('.egg-info') and not allow_source_metadata)
               for part in PurePosixPath(name).parts) or name.endswith('.pyc')


def _tracked_files(root):
    if not (root/'.git').exists():
        return set()
    result = subprocess.run(['git', '-C', str(root), 'ls-files', '-z'],
                            check=True, capture_output=True)
    return set(result.stdout.decode('utf-8').strip('\0').split('\0')) - {''}


def audit(root, *, mode='checkout'):
    """Ignore only untracked generated files in checkout mode.

    Export mode scans every file except the root Git database. Archive members
    are always strict, in either mode. Tracked generated files never escape
    inspection. The same behavior works in an unpacked source distribution.
    """
    if mode not in ('checkout', 'export'):
        raise ValueError('mode must be checkout or export')
    root = Path(root).resolve()
    violations, files, archive_members, ignored = [], [], [], []
    if not root.is_dir():
        raise ValueError('An existing source directory is required')
    tracked = _tracked_files(root) if mode == 'checkout' else set()

    # Inspect untracked files too; a manifest never broadens the fixed whitelist.
    source_entries = {}
    for name in TEST_ASSETS | DOCUMENT_ASSETS | {'examples/test_run/MANIFEST.json', 'tools/release_assets.json', 'docs/USER_MANUAL.md'}:
        candidate = root/name
        if candidate.is_file() and not candidate.is_symlink():
            source_entries[name] = candidate.read_bytes()
    source_assets = verified_assets(source_entries, violations)

    def inspect(name, payload=b'', *, member_path=None, allow_source_metadata=False, assets=None, is_file=True):
        normalized = (member_path if member_path is not None else name).replace('\\', '/')
        parts = PurePosixPath(normalized).parts
        if any(part in EXCLUDED_PARTS for part in parts) or _generated(normalized, allow_source_metadata=allow_source_metadata):
            violations.append({'file':name, 'reason':'excluded directory'})
        if '..' in parts or normalized.startswith('/') or (len(normalized)>1 and normalized[1]==':'):
            violations.append({'file':name, 'reason':'unsafe archive path'})
        permitted = source_assets if assets is None else assets
        if is_file and normalized.startswith('examples/test_run/') and normalized not in TEST_ASSETS | TEST_SOURCE:
            violations.append({'file':name, 'reason':'unexpected test-run file'})
        if Path(normalized).suffix.lower() in DATA_SUFFIXES and normalized not in permitted:
            violations.append({'file':name, 'reason':'excluded binary/data asset'})
        text = (name+'\n'+payload.decode('utf-8', errors='replace')).casefold()
        # Also detect JSON-escaped absolute Windows prefixes.
        text = text.replace('\\\\', '\\')
        for token in FORBIDDEN:
            if token.casefold() in text:
                violations.append({'file':name, 'reason':'forbidden token', 'token':token})

    def may_ignore(name):
        return mode == 'checkout' and _generated(name) and not any(
            item == name or item.startswith(name+'/') for item in tracked)

    for directory, dirs, names in os.walk(root, followlinks=False):
        for dirname in sorted(dirs.copy()):
            path = Path(directory)/dirname
            name = path.relative_to(root).as_posix()
            if name == '.git':
                dirs.remove(dirname)
            elif path.is_symlink():
                violations.append({'file':name, 'reason':'symlink not allowed'})
                dirs.remove(dirname)
            elif may_ignore(name):
                ignored.append(name+'/')
                dirs.remove(dirname)
            else:
                inspect(name, is_file=False)
        for filename in sorted(names):
            path = Path(directory)/filename
            name = path.relative_to(root).as_posix()
            if name == '.git':
                continue  # Git worktree pointer, never a release asset.
            if path.is_symlink():
                violations.append({'file':name, 'reason':'symlink not allowed'})
                continue
            if may_ignore(name):
                ignored.append(name)
                continue
            files.append(name)
            if path.suffix == '.whl':
                inspect(name)
                with zipfile.ZipFile(path) as archive:
                    entries = {i.filename: archive.read(i) for i in archive.infolist() if not i.is_dir()}
                    allowed = verified_assets(entries, violations, name+'!')
                    if TEST_ASSETS.intersection(entries):
                        violations.append({'file':name, 'reason':'test data must not be in wheel'})
                    for info in archive.infolist():
                        member = info.filename
                        if (info.external_attr >> 16) & 0o170000 == 0o120000:
                            violations.append({'file':name+'!'+member, 'reason':'archive symlink not allowed'})
                        archive_members.append(name+'!'+member)
                        inspect(name+'!'+member, b'' if info.is_dir() else archive.read(info),
                                member_path=member, assets=allowed, is_file=not info.is_dir())
            elif path.name.endswith('.tar.gz'):
                inspect(name)
                with tarfile.open(path, 'r:gz') as archive:
                    names = [m.name for m in archive.getmembers() if m.isfile()]
                    roots = {PurePosixPath(n).parts[0] for n in names if PurePosixPath(n).parts}
                    common = next(iter(roots))+'/' if len(roots) == 1 else ''
                    entries = {m.name.removeprefix(common): archive.extractfile(m).read()
                               for m in archive.getmembers() if m.isfile()}
                    allowed = verified_assets(entries, violations, name+'!')
                    for member in archive.getmembers():
                        if not member.isfile() and not member.isdir():
                            violations.append({'file':name+'!'+member.name, 'reason':'archive link/special entry not allowed'})
                        if member.isfile():
                            archive_members.append(name+'!'+member.name)
                        # Standard source metadata is allowed in an sdist, but
                        # caches, local environments and build trees are not.
                        inspect(name+'!'+member.name,
                                archive.extractfile(member).read() if member.isfile() else b'',
                                member_path=member.name, allow_source_metadata=True,
                                assets={common+x for x in allowed}, is_file=member.isfile())
                        relative = member.name.removeprefix(common)
                        if member.isfile() and relative.startswith('examples/test_run/') and relative not in TEST_ASSETS | TEST_SOURCE:
                            violations.append({'file':name+'!'+member.name, 'reason':'unexpected test-run file'})
            else:
                inspect(name, path.read_bytes())
    return {'passed':not violations,'mode':mode,'files':sorted(files),'archive_members':archive_members,
            'ignored_generated':sorted(ignored),
            'data_files':[f for f in files if Path(f).suffix.lower() in DATA_SUFFIXES],
            'violations':violations}


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('--mode', choices=('checkout', 'export'), default='checkout')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    result=audit(args.root, mode=args.mode)
    payload=json.dumps(result,indent=2)
    if args.output:args.output.write_text(payload,encoding='utf-8')
    print(json.dumps({'passed':result['passed'],'files':len(result['files']),
        'archive_members':len(result['archive_members']),'violations':result['violations']}))
    raise SystemExit(0 if result['passed'] else 1)
