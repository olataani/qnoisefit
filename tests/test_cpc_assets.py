"""The new example whitelist must not weaken source or archive release checks."""
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
AUDIT = runpy.run_path(str(ROOT/'tools/audit_release.py'))


def copy_example(destination):
    shutil.copytree(ROOT/'examples/test_run', destination/'examples/test_run',
                    ignore=shutil.ignore_patterns('__pycache__'))


def test_example_hash_mutation_is_rejected(tmp_path):
    copy_example(tmp_path)
    assert AUDIT['audit'](tmp_path)['passed']
    path = tmp_path/'examples/test_run/inputs/disk.csv'
    path.write_bytes(path.read_bytes()+b'\n')
    assert not AUDIT['audit'](tmp_path)['passed']


def test_manifest_cannot_whitelist_an_extra_asset(tmp_path):
    copy_example(tmp_path)
    path = tmp_path/'examples/test_run/expected/extra.json'
    path.write_text('{}')
    manifest = tmp_path/'examples/test_run/MANIFEST.json'
    record = json.loads(manifest.read_text())
    record['files']['expected/extra.json'] = {'sha256': hashlib.sha256(b'{}').hexdigest(), 'bytes': 2}
    manifest.write_text(json.dumps(record))
    result = AUDIT['audit'](tmp_path)
    assert not result['passed']
    assert any('whitelist' in v['reason'] for v in result['violations'])


def test_manifest_cannot_hide_missing_reference(tmp_path):
    copy_example(tmp_path)
    (tmp_path/'examples/test_run/expected/checks.json').unlink()
    assert not AUDIT['audit'](tmp_path)['passed']


def test_source_archive_validates_its_own_manifest(tmp_path):
    source = tmp_path/'source'; copy_example(source)
    artifacts = tmp_path/'artifacts'; artifacts.mkdir()
    path = artifacts/'example.tar.gz'
    def build():
        with tarfile.open(path, 'w:gz') as archive:
            for item in source.rglob('*'):
                if item.is_file(): archive.add(item, arcname='example/'+item.relative_to(source).as_posix())
    build()
    assert AUDIT['audit'](artifacts, mode='export')['passed']
    (source/'examples/test_run/expected/fits.csv').write_text('modified')
    build()
    assert not AUDIT['audit'](artifacts, mode='export')['passed']


def test_even_manifest_valid_example_is_excluded_from_wheel(tmp_path):
    with zipfile.ZipFile(tmp_path/'example.whl', 'w') as archive:
        for name in AUDIT['TEST_ASSETS'] | {'examples/test_run/MANIFEST.json'}:
            archive.write(ROOT/name, name)
    result = AUDIT['audit'](tmp_path)
    assert not result['passed']
    assert any('must not be in wheel' in v['reason'] for v in result['violations'])


def test_manual_source_and_pdf_are_checksum_linked(tmp_path):
    for name in ('docs/USER_MANUAL.md', 'docs/USER_MANUAL.pdf', 'tools/release_assets.json'):
        target = tmp_path/name; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    assert AUDIT['audit'](tmp_path)['passed']
    with (tmp_path/'docs/USER_MANUAL.md').open('a') as stream: stream.write('\nChanged.')
    assert not AUDIT['audit'](tmp_path)['passed']
