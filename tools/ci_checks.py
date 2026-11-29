"""Build a wheel and test separate minimal/full installations; never publish."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from _checks import command, prepare_work, make_environment, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--work-dir',type=Path,required=True)
    parser.add_argument('--wheel',type=Path,help='Use an already built wheel for a local compatibility matrix')
    args=parser.parse_args()
    source,work,env=prepare_work(args.source,args.work_dir)
    if args.wheel:
        wheel=args.wheel.resolve()
    else:
        builder=make_environment(work/'builder',work=work,env=env)
        command([builder,'-m','pip','install','build>=1,<2'],log=work/'build_install.log',env=env)
        command([builder,'-m','build',source,'--outdir',work/'dist'],log=work/'build.log',env=env)
        wheels=list((work/'dist').glob('*.whl'))
        if len(wheels)!=1:raise RuntimeError('Expected one built wheel')
        wheel=wheels[0]
    if not wheel.is_file():raise FileNotFoundError(wheel)
    results={}
    for name,extras in [('base',''),('full','[dev,ml,matlab]')]:
        interpreter=make_environment(work/name,work=work,env=env)
        command([interpreter,'-m','pip','install',str(wheel)+extras],log=work/(name+'_install.log'),env=env)
        command([interpreter,'-m','pip','check'],log=work/(name+'_dependency_check.log'),env=env)
        command([interpreter,'-m','pip','freeze'],log=work/(name+'_environment.txt'),env=env)
        call=[interpreter,source/'tools/validate_release.py','--source',source,'--output',work/(name+'_acceptance')]
        if name=='base':call.append('--base-only')
        command(call,log=work/(name+'_validation.log'),env=env)
        if name == 'base':
            command([interpreter, source/'examples/test_run/run.py', '--output', work/'comprehensive'],
                    log=work/'comprehensive.log', cwd=work, env=env)
        results[name]=json.loads((work/(name+'_acceptance')/'acceptance.json').read_text(encoding='utf-8'))
        print(f'{name} installation passed on Python {sys.version.split()[0]}',flush=True)
    command([sys.executable,source/'tools/audit_release.py',source,'--output',work/'audit.json'],
            log=work/'audit.log',env=env)
    write_json(work/'result.json',{'passed':True,'python':sys.version,'wheel':wheel.name,
        'wheel_sha256':hashlib.sha256(wheel.read_bytes()).hexdigest(),'checks':results})


if __name__=='__main__':main()
