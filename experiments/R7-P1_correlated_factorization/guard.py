import sys
sys.addaudithook(lambda event, args: audit(event, args) if 'audit' in globals() else None)

DENY = tuple(s.lower() for s in (
    "LOCKED CONFIRM middlebury_eval3_q_confirm4 Playroom Recycle Teddy Vintage "
    "MIDD2006-CONFIRM UCIHAR-CONFIRM9 oi_r6_confirm128 CORD-V2-TEST100 FUNSD-TE50 "
    "FSDD-HOLD-2SPK CLINC150-CONFIRM BBH-*-CONFIRM100 OSCD-RGB-CONFIRM10 "
    "LEVIRCD256-CONFIRM2048 CELEBA20K-CONFIRM2440 CHARTQA-TBL-CONFIRM1508"
).split())
violations = []
reads = set()
allowed = set()


def audit(event, args):
    if event != 'open' and not event.startswith(('os.', 'shutil.', 'pathlib.', 'glob.', 'subprocess.')):
        return
    for value in args[:2]:
        if isinstance(value, bytes):
            value = value.decode(errors='replace')
        if not isinstance(value, str):
            continue
        path = value.lower()
        dataset = '/.semcom_lead_cache/' in path
        if any(word in path for word in DENY) or (dataset and value not in allowed):
            violations.append([event, value])
            if 'log' in globals():
                log('blocked')
            raise PermissionError(value)
        if dataset and event == 'open':
            reads.add(value)


import hashlib
import json
import os
from pathlib import Path

ROOT = Path.cwd()
assert ROOT == Path(__file__).resolve().parent
assert os.environ['CUDA_VISIBLE_DEVICES'] == '' and os.environ['OMP_NUM_THREADS'] == '8'
assert os.environ['TMPDIR'] == str(ROOT / '.cache')
sys.dont_write_bytecode = True
OUT = ROOT / 'results'
MANIFEST = ROOT.parents[1] / 'rounds/R7/manifests/stereo_r7_dev.json'
SHA = '9f2c67626ce322e7d8673317f8b152db29994e6f96a319ee92455e6ddd1f42cf'


def manifest():
    raw = MANIFEST.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == SHA
    records = json.loads(raw)['records']
    assert len(records) == len({r['physical_scene_id'] for r in records}) == 14
    for r in records:
        for key in ['imL', 'imR', 'dispL_path', 'mask_nocc_path']:
            path = r[key]
            if path:
                audit('open', (str(path).replace('/.semcom_lead_cache/', '/checked/'),))
                assert os.path.realpath(path) == path
                allowed.add(path)
    return records


def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def log(stage):
    path = OUT/'holdout_guard_log.json'
    data = json.loads(path.read_text()) if path.exists() else {}
    data[stage] = dict(hook='sys.addaudithook', violations=violations, dev_files=sorted(reads),
                       python=sys.executable, cuda=os.environ['CUDA_VISIBLE_DEVICES'],
                       omp=os.environ['OMP_NUM_THREADS'], manifest_sha256=SHA)
    data['violations'] = sum(len(x['violations']) for x in data.values() if isinstance(x, dict))
    dump(path.name, data)
