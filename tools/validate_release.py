"""Full installed-wheel acceptance without a quantum SDK or source shadowing."""
import argparse
import contextlib
import importlib.util
import io
import json
import importlib.metadata
import platform
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--base-only',action='store_true',help='Check the wheel and notebook without any extras')
    args=parser.parse_args()
    source=args.source.resolve()
    args.output=args.output.resolve()
    if args.output.is_relative_to(source):
        raise ValueError('Keep validation output outside the source tree')
    assert importlib.util.find_spec('pennylane') is None, 'Use an environment without the optional quantum SDK'
    import qnoisefit
    package=Path(qnoisefit.__file__).resolve()
    assert not package.is_relative_to(source), 'Source checkout is shadowing the wheel'
    assert package.is_relative_to(Path(sys.prefix).resolve()), 'Package is not installed in this virtual environment'
    args.output.mkdir(parents=True,exist_ok=True)
    suite_returncode=None
    if args.base_only:
        for name in ('sklearn','h5py','nbformat','pytest'):
            assert importlib.util.find_spec(name) is None, f'Unexpected optional dependency: {name}'
        from qnoisefit import stats, noise, errors, records, calibration
        listed=subprocess.check_output([sys.executable,'-m','qnoisefit','models'],text=True)
        assert listed.splitlines()==list(stats.registry.names)
    else:
        suite=subprocess.run([sys.executable,'-m','pytest',str(source/'tests'),
            '--junitxml',str(args.output/'tests.xml')],cwd=args.output,capture_output=True,text=True)
        (args.output/'tests.log').write_text(suite.stdout+'\n'+suite.stderr,encoding='utf-8')
        assert suite.returncode==0, suite.stdout+suite.stderr
        suite_returncode=suite.returncode
        import nbformat
        nbformat.validate(nbformat.read(source/'examples/QNoiseFit_general.ipynb',as_version=4))
    notebook=json.loads((source/'examples/QNoiseFit_general.ipynb').read_text(encoding='utf-8'))
    assert notebook['nbformat']==4
    namespace={'__name__':'__main__'}
    output=io.StringIO()
    with contextlib.redirect_stdout(output):
        for index,cell in enumerate(notebook['cells']):
            if cell['cell_type']=='code':
                cell_source=''.join(cell['source']) if isinstance(cell['source'],list) else cell['source']
                exec(compile(cell_source,f'<general notebook cell {index}>','exec'),namespace)
    (args.output/'notebook.log').write_text(output.getvalue(),encoding='utf-8')
    result={'passed':True,'python':sys.version,'package_version':qnoisefit.__version__,
        'installed_package':str(package),'quantum_sdk_present':False,
        'base_only':args.base_only,'platform':platform.platform(),
        'dependencies':{name:importlib.metadata.version(name) for name in ('numpy','scipy','pandas','matplotlib')},
        'suite_returncode':suite_returncode,'notebook_executed':True,
        'notebook_cells':sum(c['cell_type']=='code' for c in notebook['cells'])}
    (args.output/'acceptance.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))


if __name__=='__main__':main()
