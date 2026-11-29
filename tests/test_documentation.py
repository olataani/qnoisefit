"""Documentation contracts cover every defined public API and repository entry."""
import ast
import configparser
import importlib.util
from pathlib import Path
import re
import runpy

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = runpy.run_path(str(ROOT/'tools/generate_api.py'))


def test_every_public_object_documents_inputs_outputs_errors():
    checked = 0
    for path in (ROOT/'src/qnoisefit').rglob('*.py'):
        for name, node in GENERATOR['public_objects'](path.read_text(encoding='utf-8')):
            doc = ast.get_docstring(node, clean=True)
            assert doc and 'Returns\n' in doc, (path.name, name)
            for boilerplate in ('No additional exceptions are raised here', 'No explicit inputs',
                                'None explicitly', 'Invalid inputs rejected by the delegated fitter'):
                assert boilerplate not in doc, (path.name, name, boilerplate)
            if 'Raises\n' in doc:
                body = re.split(r'\n\w[^\n]*\n-+\n', doc.split('Raises\n------\n', 1)[1])[0]
                assert re.search(r'^\S[^\n]*\n    \S', body, re.M), (path.name, name)
            if isinstance(node, ast.FunctionDef):
                args = (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
                for arg in args:
                    if arg.arg not in ('self', 'cls'): assert arg.arg+' :' in doc, (name, arg.arg)
            checked += 1
    assert checked > 150  # Avoid an accidentally empty or partial traversal.


def test_api_reference_is_current():
    assert (ROOT/'docs/API_REFERENCE.md').read_text(encoding='utf-8') == GENERATOR['render'](ROOT)


def test_readme_structure_matches_repository():
    text = (ROOT/'README.md').read_text(encoding='utf-8')
    block = text.split('<!-- repository-structure:start -->')[1].split('<!-- repository-structure:end -->')[0]
    documented = set(re.findall(r'^\| `([^`]+)` \|', block, flags=re.M))
    generated = {'.git', 'dist', 'build', '.pytest_cache', '__pycache__', '.venv', 'PKG-INFO'}
    # Setuptools adds this minimal egg-info configuration to the sdist. Only
    # that exact generated configuration is excluded, never an arbitrary cfg.
    if (ROOT/'PKG-INFO').is_file() and (ROOT/'setup.cfg').is_file():
        config = configparser.ConfigParser()
        config.read(ROOT/'setup.cfg')
        if config.sections() == ['egg_info'] and dict(config['egg_info']) == {'tag_build': '', 'tag_date': '0'}:
            generated.add('setup.cfg')
    actual = {p.name+('/' if p.is_dir() else '') for p in ROOT.iterdir() if p.name not in generated}
    actual |= {p.parent.relative_to(ROOT).as_posix()+'/' for p in (ROOT/'src/qnoisefit').rglob('__init__.py')}
    assert documented == actual, {'missing': actual-documented, 'stale': documented-actual}


def test_ci_runs_comprehensive_example_in_installed_base_environment():
    source = (ROOT/'tools/ci_checks.py').read_text(encoding='utf-8')
    assert "source/'examples/test_run/run.py'" in source
    assert "if name == 'base':" in source


def test_test_run_manifest_and_independent_generation(tmp_path):
    example = runpy.run_path(str(ROOT/'examples/test_run/run.py'))
    example['verify_manifest']()
    example['generate_inputs'](tmp_path)
    import pandas as pd
    for name in example['INPUTS']:
        example['compare_tables'](pd.read_csv(ROOT/'examples/test_run'/name), pd.read_csv(tmp_path/name))
