"""Install before scientific imports. This experiment uses no external programs."""
import sys
import os

DENY = ('locked', 'confirm', 'middlebury_eval3_q_confirm4', 'oi_r6_confirm128',
        'cord-v2-test100', 'funsd-te50', 'fsdd-hold-2spk', 'clinc150-confirm',
        'bbh-*-confirm100', 'oscd-rgb-confirm10', 'levircd256-confirm2048',
        'celeba20k-confirm2440', 'chartqa-tbl-confirm1508')
violations = []
events = 0

def audit(event, args):
    global events
    if event == 'open' or event.startswith(('os.', 'shutil.', 'pathlib.', 'glob.', 'ctypes.dlopen', 'subprocess.')):
        events += 1
        for arg in args:
            if isinstance(arg, (str, bytes)):
                path = os.fsdecode(arg).lower()
                if any(pattern in path for pattern in DENY):
                    violations.append(event)
                    raise PermissionError("Excluded dataset")

sys.addaudithook(audit)
ROOT = os.path.dirname(os.path.abspath(__file__))
assert os.getcwd() == ROOT
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', HOME=ROOT+'/.cache',
                  TMPDIR=ROOT+'/.cache', XDG_CACHE_HOME=ROOT+'/.cache')
sys.dont_write_bytecode = True
os.makedirs('.cache', exist_ok=True)
os.makedirs('results', exist_ok=True)
import json
import fcntl

def record(label):
    path = 'results/holdout_guard_log.json'
    with open(path, 'a+') as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.seek(0)
        log = json.loads(out.read() or '{}')
        log.setdefault('runs', {})[label] = dict(audited_events=events, violations=len(violations))
        log.update(blocked=list(DENY), violations=sum(d['violations'] for d in log['runs'].values()),
                   scope='Python audit events for experiment processes, including worker checkpoints')
        out.seek(0)
        out.truncate()
        json.dump(log, out, indent=2)
    assert not violations
