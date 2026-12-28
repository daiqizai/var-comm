"""Install before importing imaging or numerical libraries."""
import os
import sys

ROOT = os.path.realpath(os.path.dirname(__file__))
assert os.getcwd() == ROOT
CACHE = ROOT + '/.cache'
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8',
                  MKL_NUM_THREADS='8', XDG_CACHE_HOME=CACHE, TMPDIR=CACHE,
                  MPLCONFIGDIR=CACHE, NUMBA_CACHE_DIR=CACHE)
sys.dont_write_bytecode = True
PATTERNS = ('LOCKED', 'CONFIRM', 'oi_r6_confirm128', 'MIDD2014-Q-CONFIRM4',
            'MIDD2006-CONFIRM5', 'UCIHAR-CONFIRM9', 'FSDD-HOLD-2SPK',
            'CORD-V2-TEST100', 'FUNSD-TE50', 'CLINC150-CONFIRM', 'BBH-*-CONFIRM100',
            'OSCD-RGB-CONFIRM10', 'LEVIRCD256-CONFIRM2048', 'CELEBA20K-CONFIRM2440',
            'CHARTQA-TBL-CONFIRM1508')
TOKENS = tuple(x.upper().replace('_','-') for x in PATTERNS)
count = 0
violations = []


def audit(event, args):
    global count
    if event not in ('open','os.listdir','os.scandir','os.chdir','os.remove','os.mkdir',
                     'os.rename','os.link','os.symlink','os.truncate','os.rmdir','os.walk'):
        return
    count += 1
    for arg in args[:2 if event in ('os.rename','os.link','os.symlink') else 1]:
        if not isinstance(arg, (str,bytes)):
            continue
        path = os.fsdecode(arg)
        for name in (path, os.path.realpath(path)):
            if any(t in name.upper().replace('_','-') for t in TOKENS):
                violations.append([event,path])
                raise PermissionError('protected path')
    if event == 'open' and isinstance(args[0], (str,bytes)):
        if args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
            if not os.path.realpath(os.fsdecode(args[0])).startswith(ROOT + '/'):
                raise PermissionError('outside experiment')


sys.addaudithook(audit)
import atexit
import hashlib
import json
from pathlib import Path

OUT = Path('results')
OUT.mkdir(exist_ok=True)
Path(CACHE).mkdir(exist_ok=True)
FILES = {k: Path('../../rounds/R6/manifests/oi_r6_'+k+'128.json') for k in ('fit','dev')}
FILES['usc'] = Path('../../rounds/R8/manifests/usc_sipi_textures_grouped.json')


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def sha(data):
    return hashlib.sha256(data).hexdigest()


@atexit.register
def receipt():
    name = 'holdout_guard_log.json'
    log = json.loads((OUT/name).read_text()) if (OUT/name).exists() else dict(
        patterns=PATTERNS, violations=0, runs={})
    log['violations'] += len(violations)
    log['runs'][Path(sys.argv[0]).name] = dict(events=count, denied=violations,
        python=sys.executable, CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
        OMP_NUM_THREADS=os.environ['OMP_NUM_THREADS'])
    save(name, log)
