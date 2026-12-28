import sys,os,json,atexit,time
from pathlib import Path
ROOT=Path.cwd()
BASE=Path('$SEMCOM_DATA_ROOT')
BB=BASE/'code/.semcom_lead_cache/external_datasets/bbh'
R2=ROOT.parent/'R2-P3_speculative_trees'
CK=BASE/'external_l1_l2_parallel_verify_20261226/checkpoints'
dev=[BB/f'bbh_{name}_dev150.json' for name in ('shuffled7','arith2')]
allowed=set(map(str,dev+[R2/n for n in ('scheduler.py','gpu_latency_profile.json','summary.json','fidelity_cache.csv')]))
record=dict(argv=sys.argv,opens=[],seeds=[],blocked=[],start=time.time())
def check(path):
    if isinstance(path,(str,bytes,os.PathLike)):
        s=os.path.abspath(os.fsdecode(path))
        if 'confirm100' in s.lower() or ('_locked.json' in s.lower()) or (s.startswith((str(BB)+'/',str(R2)+'/')) and s not in allowed):
            record['blocked'].append(s)
            raise PermissionError(s)
def hook(event,args):
    if event=='open':
        record['opens'].append([str(args[0]),args[1],args[2]])
        check(args[0])
sys.addaudithook(hook)
def wrap(f):
    def checked(path,*a,**kw):
        check(path)
        return f(path,*a,**kw)
    return checked
os.stat,os.lstat=wrap(os.stat),wrap(os.lstat)
def audit():
    file=Path('audit_access.json')
    rows=json.loads(file.read_text()) if file.exists() else []
    with open(file,'w') as out:
        record['end']=time.time()
        json.dump(rows+[record],out)
atexit.register(audit)
def seed(n):
    if n not in range(48): raise ValueError('non-dev diffusion seed')
    record['seeds'].append(int(n))
    return n
sys.path.append(str(BASE/'var_comm_runtime_20261010/assets/frozen_namespace_v1/VAR_COMM/outputs/PRIOR-AWARE-UEP-20261004-V1/ldpc_environment/lib/python3.11/site-packages'))
sys.modules['guard']=sys.modules[__name__]
if __name__=='__main__':
    import argparse,runpy
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['dev','confirm'],required=True)
    p.add_argument('--authorization')
    p.add_argument('stage',nargs='?',default='live')
    a=p.parse_args()
    if a.mode!='dev':
        if not a.authorization: p.error('external SHA-256 authorization required')
        from auth import authorize
        authorize(a.authorization)
    if a.stage=='inspect':
        for f in dev:
            d=json.loads(f.read_text())
            print(type(d),len(d),str(d)[:3400])
        print(list((CK/'sd15_fp16').iterdir()))
    else:
        if a.stage not in ['live','analysis','test','report','verify','fresh','supplemental','audit']: p.error('stage')
        runpy.run_path(a.stage+'.py',run_name='__main__')
