import sys
if sys.flags.optimize: raise RuntimeError('Assertions must be enabled')
import os

ROOT = os.getcwd()
BASE = '$SEMCOM_CACHE_DIR/external_datasets/'
DEV = {'levir': (BASE+'levir_cd256/levircd256_val_dev.parquet', '886b6225acb0df21', 1024),
       'oscd': (BASE+'oscd_rgb/oscd_rgb_train_dev.parquet', '60efd69874d38517', 14)}
allowed = {x[0] for x in DEV.values()}
events = []


def check(path, write=False):
    if isinstance(path, int):
        return
    path = os.path.abspath(os.fsdecode(path))
    if ('_confirm_locked' in path.lower() or
            ((path.startswith(BASE) or path.endswith('.parquet')) and path not in allowed)
            or (write and not path.startswith(ROOT + '/'))):
        raise PermissionError('sealed path or out-of-scope access')


def guard(event, args):
    if event in ('open','os.listdir','os.scandir','os.remove','os.mkdir','os.rename','os.rmdir',
                 'os.link','os.symlink','os.chdir','subprocess.Popen','os.system','os.exec'):
        events.append([event, *map(str,args)])
        if event in ('os.chdir','os.symlink','os.link','os.system','os.exec','subprocess.Popen'):
            raise PermissionError(event)
        if args and args[0] is not None:
            write = (bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
                     if event == 'open' else event not in ('os.listdir','os.scandir'))
            check(args[0],write)
            if event == 'os.rename':
                check(args[1],True)


sys.addaudithook(guard)
for key in ('TMPDIR','TEMP','TMP','XDG_CACHE_HOME','HOME','MPLCONFIGDIR','NUMBA_CACHE_DIR'):
    os.environ[key] = ROOT+'/.cache'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
sys.dont_write_bytecode = True


def guarded(fn):
    def wrapped(path,*args,**kwargs):
        events.append([fn.__name__, str(path)])
        check(path)
        return fn(path,*args,**kwargs)
    return wrapped


os.stat,os.lstat = guarded(os.stat),guarded(os.lstat)
import json
import argparse
import hashlib
import io
import time


def save(path,obj):
    with open(path,'w') as f:
        json.dump(obj,f,indent=2,allow_nan=False,default=lambda x:x.tolist())
        f.write('\n')


def digest(path):
    with open(path,'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(key):
    import pyarrow.parquet as pq
    path,prefix,count=DEV[key]
    with open(path,'rb') as f:
        buf=f.read()
    sha=hashlib.sha256(buf).hexdigest()
    if not sha.startswith(prefix):
        raise ValueError('unexpected input')
    table=pq.ParquetFile(io.BytesIO(buf)).read(use_threads=False)
    assert len(table)==count
    return table,sha


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--mode',required=True,choices=['dev','confirm'])
    ap.add_argument('--authorization')
    ap.add_argument('--sanity',action='store_true')
    args=ap.parse_args()
    if args.mode!='dev':
        if not args.authorization:
            ap.error('external authorization required')
        check(args.authorization)
        if not os.path.isabs(args.authorization) or args.authorization.startswith(ROOT+'/') or not os.path.isfile(args.authorization):
            ap.error('external authorization file required')
        ap.error('confirmation disabled in sealed development build pending independent verification')
    import experiment
    experiment.run(args.sanity,load,save,digest)


if __name__=='__main__':
    try:
        main()
    finally:
        save('sanity_access.json' if '--sanity' in sys.argv else 'dev_access.json',events)
