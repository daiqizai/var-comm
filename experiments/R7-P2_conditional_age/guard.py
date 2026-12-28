import sys

DENY = ('locked', 'confirm', 'test/inertial signals', 'subject_test.txt', 'fsdd-hold-2spk',
        'fsdd_holdout_2spk', 'theo', 'yweweler', 'cord-v2-test100', 'funsd-te50')
# 'confirm' also covers every named CONFIRM split and all BBH variants.
events = 0
violations = 0


def audit(event, args):
    global events, violations
    if event == 'open' or event.startswith(('os.', 'pathlib.', 'shutil.', 'glob.')):
        events += 1
        for value in args[:2]:
            if isinstance(value, (str, bytes)):
                path = (value.decode(errors='replace') if isinstance(value, bytes) else value)
                path = path.lower().replace('\\', '/')
                if any(d in path for d in DENY) or '/test/' in '/' + path + '/':
                    violations += 1
                    raise PermissionError('sealed path denied')
    if event == "open" and isinstance(args[0], (str,bytes)) and args[2] & 3:
        path = os.path.abspath(os.fsdecode(args[0]))
        if not path.startswith(str(ROOT)+os.sep):
            raise PermissionError("outside write")
    if event in ('os.system', 'subprocess.Popen', 'os.exec', 'os.posix_spawn'):
        raise PermissionError('no subprocesses')


sys.addaudithook(audit)
import os
import json
import atexit
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert os.environ['OMP_NUM_THREADS'] == '8' and os.environ['TMPDIR'] == str(ROOT / '.cache')
OUT = ROOT / 'results'
LOG = OUT / 'holdout_guard_log.json'
HAR = ROOT.parents[1] / 'rounds/R7/manifests/ucihar_dev21.json'
CACHE = ROOT.parents[2] / '.semcom_lead_cache'
FSDD = CACHE / 'external_datasets/fsdd'
program = Path(sys.argv[0]).name
done = False


def save(name, obj):
    (OUT / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


@atexit.register
def record():
    log = json.loads(LOG.read_text()) if LOG.exists() else {'runs': [], 'violations': 0}
    log['runs'].append(dict(program=program, audited_events=events,
                            violations=violations, completed=done))
    log['violations'] += violations
    log['denied_fragments'] = list(DENY) + ['/test/']
    save(LOG.name, log)
