"""Release CI is limited to checkout, Python setup and local test commands."""
from pathlib import Path
import yaml


def test_ci_has_no_publishing_or_write_permissions():
    path=Path(__file__).resolve().parents[1]/'.github/workflows/tests.yml'
    workflow=yaml.load(path.read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
    assert set(workflow['on'])=={'push','pull_request','workflow_dispatch'}
    assert workflow['permissions']=={'contents':'read'}
    assert set(workflow['jobs'])=={'compatibility','packaging'}
    allowed_actions={'actions/checkout@v7','actions/setup-python@v7'}
    for job in workflow['jobs'].values():
        assert 'permissions' not in job and 'environment' not in job
        for step in job['steps']:
            if 'uses' in step:
                assert step['uses'] in allowed_actions
            else:
                assert step['run'].startswith('python tools/')
                assert step['run'].split()[1] in ('tools/ci_checks.py','tools/check_packaging.py')
    matrix=workflow['jobs']['compatibility']['strategy']['matrix']
    assert matrix['python']==['3.10','3.11','3.12','3.13','3.14']
    assert matrix['os']==['ubuntu-latest','windows-latest','macos-latest']
