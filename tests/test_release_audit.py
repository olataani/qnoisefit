import importlib.util
from pathlib import Path
import runpy
import io
import tarfile
import zipfile

AUDIT=runpy.run_path(str(Path(__file__).resolve().parents[1]/'tools/audit_release.py'))


def test_full_environment_has_no_quantum_sdk():
    assert importlib.util.find_spec('pennylane') is None


def test_every_public_file_is_clean():
    result=AUDIT['audit'](Path(__file__).resolve().parents[1])
    assert result['passed'],result['violations']


def test_all_denied_terms_are_detected(tmp_path):
    tokens=AUDIT['FORBIDDEN']
    assert len(tokens)>=4
    path=tmp_path/'canary.txt'
    for token in tokens:
        path.write_text(token,encoding='utf-8')
        result=AUDIT['audit'](tmp_path)
        assert not result['passed']
        assert any(v.get('token')==token for v in result['violations'])


def test_unexpected_data_is_detected(tmp_path):
    (tmp_path/'sample.csv').write_text('x\n1\n')
    assert not AUDIT['audit'](tmp_path)['passed']


def test_generated_checkout_files_are_not_release_assets(tmp_path):
    for name in ('__pycache__/module.pyc', '.pytest_cache/state', '.venv/pyvenv.cfg',
                 'build/lib/module.py', 'src/example.egg-info/PKG-INFO'):
        path=tmp_path/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(AUDIT['FORBIDDEN'][0])
    result=AUDIT['audit'](tmp_path)
    assert result['passed'] and len(result['ignored_generated'])==5
    assert not AUDIT['audit'](tmp_path, mode='export')['passed']


def test_tracked_generated_content_is_never_ignored(tmp_path, monkeypatch):
    name='__pycache__/secret.py'
    path=tmp_path/name
    path.parent.mkdir()
    path.write_text(AUDIT['FORBIDDEN'][0])
    monkeypatch.setitem(AUDIT['audit'].__globals__, '_tracked_files', lambda root: {name})
    result=AUDIT['audit'](tmp_path)
    assert not result['passed'] and name in result['files']
    assert any(v.get('token')==AUDIT['FORBIDDEN'][0] for v in result['violations'])


def test_distribution_members_are_always_strict(tmp_path):
    path=tmp_path/'package.whl'
    with zipfile.ZipFile(path,'w') as archive:
        archive.writestr('package/__pycache__/module.pyc', b'bytes')
    for mode in ('checkout','export'):
        assert not AUDIT['audit'](tmp_path, mode=mode)['passed']


def test_source_metadata_is_allowed_but_scanned(tmp_path):
    path=tmp_path/'package.tar.gz'
    for payload,expected in [(b'Name: example',True), (AUDIT['FORBIDDEN'][0].encode(),False)]:
        with tarfile.open(path,'w:gz') as archive:
            info=tarfile.TarInfo('package/src/example.egg-info/PKG-INFO')
            info.size=len(payload)
            archive.addfile(info,io.BytesIO(payload))
        assert AUDIT['audit'](tmp_path)['passed'] is expected


def test_archive_links_are_rejected(tmp_path):
    with tarfile.open(tmp_path/'package.tar.gz','w:gz') as archive:
        info=tarfile.TarInfo('package/link')
        info.type=tarfile.SYMTYPE
        info.linkname='../external'
        archive.addfile(info)
    assert not AUDIT['audit'](tmp_path)['passed']


def test_archive_root_paths_are_checked_without_display_prefix(tmp_path):
    path=tmp_path/'package.whl'
    for name in ('.cache/state', '.venv/config', '../external', '/absolute', 'E:/absolute'):
        with zipfile.ZipFile(path,'w') as archive:
            archive.writestr(name, b'text')
        assert not AUDIT['audit'](tmp_path, mode='export')['passed'], name
