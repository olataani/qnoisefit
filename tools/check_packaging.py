"""Local distribution, citation and README validation; no publishing commands."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tarfile
import zipfile
from _checks import command, prepare_work, make_environment, write_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--work-dir',type=Path,required=True)
    parser.add_argument('--use-current-environment',action='store_true')
    args=parser.parse_args()
    source,work,env=prepare_work(args.source,args.work_dir)
    tool_python=Path(sys.executable) if args.use_current_environment else make_environment(work/'tools',work=work,env=env)
    if not args.use_current_environment:
        command([tool_python,'-m','pip','install','build>=1,<2','twine>=6,<8','cffconvert>=2,<3'],
                log=work/'tools_install.log',env=env)
    command([tool_python,'-c','from cffconvert.cli.cli import cli; cli()',
             '--validate','--infile',source/'CITATION.cff'],
            log=work/'citation.log',env=env)
    command([tool_python,'-m','build',source,'--outdir',work/'dist'],log=work/'build.log',env=env)
    artifacts=sorted((work/'dist').iterdir())
    if len(artifacts)!=2 or {p.suffix for p in artifacts}!={'.whl','.gz'}:
        raise RuntimeError('Expected exactly one wheel and one source distribution')
    command([tool_python,'-m','twine','check','--strict',*artifacts],log=work/'twine.log',env=env)
    command([tool_python,source/'tools/audit_release.py',work/'dist','--mode','export','--output',work/'artifact_audit.json'],
            log=work/'artifact_audit.log',env=env)
    inventory={}
    for path in artifacts:
        if path.suffix=='.whl':
            with zipfile.ZipFile(path) as archive:members=archive.namelist()
        else:
            with tarfile.open(path) as archive:members=[m.name for m in archive.getmembers() if m.isfile()]
        inventory[path.name]={'bytes':path.stat().st_size,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'members':members}
    write_json(work/'result.json',{'passed':True,'citation_valid':True,'twine_strict_passed':True,'artifacts':inventory})
    print(json.dumps({'passed':True,'artifacts':list(inventory)}))


if __name__=='__main__':main()
