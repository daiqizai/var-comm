"""Install before importing scientific packages or accessing inputs."""
import sys, os
ROOT = os.path.dirname(os.path.abspath(__file__))
assert os.getcwd() == ROOT
os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=ROOT+'/.cache', XDG_CACHE_HOME=ROOT+'/.cache',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
sys.dont_write_bytecode=True
BASE='$SEMCOM_CACHE_DIR/external_datasets/'
FILES=[BASE+x for x in ('chartqa_tables/chartqa_tables_dev_manifest.json',
    'celeba_attr/celeba20k_val_dev.parquet','clinc150/clinc150_dev_val_clean.json',
    'clinc150/clinc150_train_clean_v2.json')]
TABLES=BASE+'chartqa_tables/repo/ChartQA Dataset/val/tables/'
allow=set(FILES)
events=[]
def audit(event,args):
    if event!='open': return
    path,mode,flags=args
    if isinstance(path,int):
        events.append([path,mode,flags,True])
        return
    p=os.path.abspath(os.fsdecode(path))
    deny=any(x in p.lower() for x in ('confirm','/test/','locked.parquet'))
    if '/external_datasets/' in p or '.semcom_lead_cache/' in p:
        deny |= p not in allow
    if flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC):
        deny |= not (p.startswith(ROOT+'/') or p=='/dev/null')
    events.append([p,mode,flags,not deny])
    if deny: raise PermissionError(p)
sys.addaudithook(audit)
import atexit, json, hashlib, io, time
def flush():
    name='audit_access.json'
    runs=[]
    if os.path.exists(name):
        with open(name) as f: runs=json.load(f)
    with open(name,'w') as f:
        runs.append(dict(argv=sys.argv,utc=time.time(),fields=['path','mode','flags','allowed'],opens=events))
        json.dump(runs,f,indent=1)
atexit.register(flush)
def read(path):
    with open(path,'rb') as f: return f.read()
def digest(b): return hashlib.sha256(b).hexdigest()
