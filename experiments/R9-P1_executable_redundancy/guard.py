"""Import first. Audit the Python filesystem boundary in every entry point."""
import sys
import os

ROOT = os.path.dirname(os.path.realpath(__file__))
BASE = '$SEMCOM_DATA_ROOT/code'
MANIFEST = BASE + '/var-comm-semcom-lead-20261227/rounds/R9/manifests/bfcl_v3_mt_base_dev120.json'
DATA = BASE + '/.semcom_lead_cache/datasets_r9/bfcl_v3/bfcl_v3_mt_base_dev120.jsonl'
BLOCK = ('locked', 'confirm', 'bfcl_v3_multi_turn_base.json',
         'possible_answer_multi_turn_base.json', 'fsdd-hold-2spk',
         'cord-v2-test100', 'funsd-te50')
LOG = ROOT + '/results/holdout_guard_log.json'
reads = set()
failures = []
events = {'open': (0,), 'os.listdir': (0,), 'os.scandir': (0,), 'os.chdir': (0,),
          'os.remove': (0,), 'os.rename': (0, 1), 'os.mkdir': (0,), 'os.rmdir': (0,),
          'os.link': (0, 1), 'os.symlink': (0, 1), 'os.truncate': (0,),
          'os.walk': (0,), 'glob.glob': (0,), 'pathlib.Path.glob': (0, 1)}


def audit(event, args):
    for i in events.get(event, ()):
        if args[i] is None or isinstance(args[i], int):
            continue
        path = os.fsdecode(args[i])
        real = os.path.realpath(path)
        name = (path + '\n' + real).lower()
        write = (event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        outside = not (real == ROOT or real.startswith(ROOT + '/'))
        if (any(key in name for key in BLOCK) or
                (outside and ('bfcl' in name or '/datasets_r9/' in name)
                 and (real not in (MANIFEST, DATA) or not sys.argv[0].endswith('run_stage_c_bfcl.py'))) or
                (outside and (write or event in ('os.remove', 'os.rename', 'os.mkdir',
                                                 'os.rmdir', 'os.link', 'os.symlink', 'os.truncate')))):
            failures.append([event, path])
            raise PermissionError('Restricted path')
        if real in (MANIFEST, DATA) and event == 'open':
            reads.add(real)


sys.addaudithook(audit)
import atexit
import json


def record():
    log = {'violations': 0, 'denied': [], 'blocked_substrings': BLOCK,
           'scope': 'Python audit events of importing processes', 'processes': {}}
    if os.path.exists(LOG):
        with open(LOG) as f:
            log = json.load(f)
    log['violations'] += len(failures)
    log['denied'].extend(failures)
    log['processes'][os.path.basename(sys.argv[0])] = dict(
        dev_reads=sorted(reads), cuda=os.environ['CUDA_VISIBLE_DEVICES'],
        omp=os.environ['OMP_NUM_THREADS'], python=sys.executable)
    with open(LOG + '.tmp', 'w') as f:
        json.dump(log, f, indent=2)
    os.replace(LOG + '.tmp', LOG)


atexit.register(record)
assert os.getcwd() == ROOT and os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert os.environ['OMP_NUM_THREADS'] == '8'
assert os.environ['XDG_CACHE_HOME'] == ROOT + '/.cache'
