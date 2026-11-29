"""Shared subprocess helpers for local-only build and test jobs."""
import json
import os
from pathlib import Path
import subprocess
import sys


def command(args, *, log, cwd=None, env=None):
    result=subprocess.run([str(x) for x in args],cwd=cwd,env=env,capture_output=True,text=True)
    Path(log).write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'Command failed ({result.returncode}); see {log}\n'+result.stdout[-5000:]+result.stderr[-5000:])
    return result


def prepare_work(source, work):
    source=Path(source).resolve();work=Path(work).resolve()
    if work.is_relative_to(source):
        raise ValueError('Work directory must be outside the source tree')
    work.mkdir(parents=True,exist_ok=False)
    temporary=work/'temp';temporary.mkdir()
    env={**os.environ,'TEMP':str(temporary),'TMP':str(temporary),'TMPDIR':str(temporary),
         'PIP_DISABLE_PIP_VERSION_CHECK':'1','PIP_NO_INPUT':'1',
         'PIP_CACHE_DIR':os.environ.get('PIP_CACHE_DIR',str(work/'pip-cache')),
         'MPLCONFIGDIR':str(work/'matplotlib')}
    # Exercise ordinary Python bytecode and pytest caching behavior.
    env.pop('PYTHONDONTWRITEBYTECODE',None)
    return source,work,env


def make_environment(path, *, work, env):
    command([sys.executable,'-m','venv',path],log=work/(path.name+'_create.log'),env=env)
    return path/('Scripts/python.exe' if os.name=='nt' else 'bin/python')


def write_json(path, content):
    Path(path).write_text(json.dumps(content,indent=2),encoding='utf-8')
