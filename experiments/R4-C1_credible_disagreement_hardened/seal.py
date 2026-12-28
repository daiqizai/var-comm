"""Dev-only allowlist. Install before scientific imports and before any dataset IO."""
import sys, os, re, json, hashlib, atexit, time
from pathlib import Path
ROOT=Path.cwd()
BASE=ROOT.parents[2]/'.semcom_lead_cache/external_datasets'
R3=ROOT.parent/'R3-P2_credible_disagreement'
TRAIN=BASE/'clinc150/clinc150_train_clean_v2.json'
DEV=BASE/'clinc150/clinc150_dev_val_clean.json'
META=BASE/'clinc150/clinc150_v2_overlap_manifest.json'
SPEECH=BASE/'fsdd/fsdd_dev_4spk_manifest.json'
WAV=BASE/'fsdd/free-spoken-digit-dataset-master/recordings'
SPK=['george','jackson','lucas','nicolas']
allowed={str(p) for p in [TRAIN,DEV,META,SPEECH,R3/'theory.py',R3/'policy.py',R3/'summary.json']}
log=[]
def sha(p):
    with open(p,'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()
def write(p,d):
    with open(p,'w') as f:
        json.dump(d,f,indent=2,default=lambda z:z.tolist(),allow_nan=False)
        f.write('\n')
def check(path,mode='read'):
    if isinstance(path,int) or path is None:return
    p=os.path.abspath(os.fsdecode(path))
    if re.search(r'clinc150_confirm_test|fsdd_holdout|(?:theo|yweweler).*\.wav',p,re.I) or (
        ('external_datasets/' in p or str(R3)+'/' in p or p.endswith('.wav')) and p not in allowed):
        log.append([p,'DENIED'])
        raise PermissionError(p)
    if p in allowed and mode!='read':raise PermissionError(p)
def hook(event,args):
    if event=='open':
        path,m,flags=args
        if not isinstance(path,(str,bytes)):return
        wr=flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)
        check(path,'write' if wr else 'read')
        p=os.path.abspath(os.fsdecode(path))
        if wr and not p.startswith(str(ROOT)+'/') and p!='/dev/null':raise PermissionError(p)
        log.append([p,m or flags])
    elif event in ('os.listdir','os.scandir'):check(args[0])
def guarded(fn):
    def wrapped(path,*a,**kw):
        check(path)
        return fn(path,*a,**kw)
    return wrapped
def install(name):
    sys.addaudithook(hook)
    os.stat=guarded(os.stat)
    os.lstat=guarded(os.lstat)
    atexit.register(lambda:write(name,log.copy()))
def permit(filename):
    assert re.fullmatch(r'[0-9]_(george|jackson|lucas|nicolas)_[0-9]+\.wav',filename)
    p=WAV/filename
    allowed.add(str(p))
    assert not p.is_symlink() and p.resolve()==p
    return p
