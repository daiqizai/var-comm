import sys

DENY = tuple(s.lower() for s in (
    'LOCKED confirm Playroom Recycle Teddy Vintage CORD-V2-TEST100 FUNSD-TE50 '
    'FSDD-HOLD-2SPK CLINC150-CONFIRM BBH-SHUFF7-CONFIRM100 BBH-ARITH2-CONFIRM100 '
    'OSCD-RGB-CONFIRM10 LEVIRCD256-CONFIRM2048 CELEBA20K-CONFIRM2440 CHARTQA-TBL-CONFIRM1508'
).split())
blocked = 0


def audit(event, args):
    global blocked
    if event == 'open' or event.startswith(('os.', 'shutil.', 'pathlib.', 'glob.', 'subprocess.')):
        for p in args:
            if isinstance(p, (str, bytes)) and any(s in str(p).lower() for s in DENY):
                blocked += 1
                raise PermissionError('denied by DEV isolation policy')


sys.addaudithook(audit)
import atexit
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT
CACHE = ROOT / '.cache'
OUT = ROOT / 'results'
for p in (CACHE, OUT):
    p.mkdir(exist_ok=True)
for key in ('TMPDIR', 'XDG_CACHE_HOME', 'HF_HOME', 'MPLCONFIGDIR', 'CUDA_CACHE_PATH',
            'NUMBA_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'TRITON_CACHE_DIR'):
    os.environ[key] = str(CACHE)
BASE = Path('$SEMCOM_DATA_ROOT')
os.environ.update(CUDA_VISIBLE_DEVICES='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                  TORCH_HOME=str(BASE/'code/.semcom_lead_cache/torch'), OPENBLAS_NUM_THREADS='4',
                  OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', CUBLAS_WORKSPACE_CONFIG=':4096:8')
sys.path.append(str(Path(sys.executable).parents[3] / 'assets/frozen_namespace_v1/VAR_COMM/outputs/PRIOR-AWARE-UEP-20261004-V1/ldpc_environment/lib/python3.11/site-packages'))


def dump(name, obj):
    tmp = CACHE / (name+'.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(OUT/name)


@atexit.register
def guard_log():
    import fcntl
    with (CACHE/'audit.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        p = OUT/'holdout_guard_log.json'
        log = json.loads(p.read_text()) if p.exists() else dict(blocked_attempts=0, runs=[])
        log['blocked_attempts'] += blocked
        log['runs'].append([Path(sys.argv[0]).name, blocked])
        dump(p.name, log)
