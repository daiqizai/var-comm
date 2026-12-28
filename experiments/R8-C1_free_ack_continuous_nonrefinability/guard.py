"""Import before numerical libraries or any experiment I/O."""
import os
import sys
import re
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
assert Path.cwd() == ROOT
CACHE = ROOT / '.cache'
OUT = ROOT / 'results'
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
                  XDG_CACHE_HOME=str(CACHE), TORCH_HOME=str(CACHE),
                  TMPDIR=str(CACHE), MPLCONFIGDIR=str(CACHE))
MANIFEST = ROOT.parents[1] / 'rounds/R7/manifests/ucihar_dev21.json'
# All named confirmation sets contain CONFIRM. Include other names explicitly.
DENY = re.compile(r'locked|confirm|test/inertial signals|subject_test\.txt|fsdd-hold-2spk|cord-v2-test100|funsd-te50|(?:^|/)test(?:/|$)', re.I)
violations = []
reads = {}
def audit(event, args):
    if event not in ('open','os.listdir','os.scandir','os.remove','os.rename',
                     'os.link','os.symlink','os.mkdir','os.rmdir','os.chdir',
                     'os.truncate','glob.glob','pathlib.Path.glob','shutil.copyfile',
                     'os.chmod','os.walk','os.readlink','os.access','os.stat'):
        return
    for item in args[:2 if event in ('os.rename','os.link','os.symlink','shutil.copyfile') else 1]:
        if not isinstance(item, (str, bytes, os.PathLike)):
            continue
        p = os.fsdecode(item).replace('\\','/')
        if any(DENY.search(q) for q in (p, os.path.abspath(p), os.path.realpath(p))):
            violations.append([event,p])
            with open(OUT/'guard_failures.jsonl','a') as f:
                print(json.dumps(violations[-1]),file=f)
            raise PermissionError(p)
sys.addaudithook(audit)
CACHE.mkdir(exist_ok=True)
OUT.mkdir(exist_ok=True)

def read_dev(path):
    path = Path(path)
    data = path.read_bytes()
    reads[str(path)] = hashlib.sha256(data).hexdigest()
    return data

def save(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')

def certify(stage):
    assert not violations and not (OUT/'guard_failures.jsonl').exists()
    log = OUT/'holdout_guard_log.json'
    rec = json.loads(log.read_text()) if log.exists() else {}
    rec[stage] = dict(hook='sys.addaudithook', denied=DENY.pattern, violations=0,
                      sha256=reads)
    save(log.name,rec)
