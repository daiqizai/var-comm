"""MHEALTH. Rebuild limb inputs. Observed chest movement is held out for audit."""
import csv,hashlib,io,re,zipfile,sys
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
def chest(a):return np.linalg.norm(a,axis=-1).std(axis=1)
def source(a):
    m=np.linalg.norm(a.reshape(len(a),a.shape[1],2,3),axis=-1).std(axis=1)
    return np.column_stack((a.mean(1),m))
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for v in iter(lambda:f.read(2**20),b''):h.update(v)
    return h.hexdigest()
def main(path):
    h=digest(path)
    assert h=='16ad0ce709f3f00df18f348610d15bce0884b79e2143f57f446493673f02b8e0'
    data=[]
    with zipfile.ZipFile(path) as z:
        files={int(s[1]):name for name in z.namelist() if (s:=re.search(r'mHealth_subject(\d+)\.log$',name,re.I))}
        assert sorted(files)==list(range(1,11))
        for pid,k in sorted(files.items()):
            a=np.loadtxt(io.BytesIO(z.read(k)),usecols=(5,6,7,14,15,16,0,1,2,23))
            assert np.isfinite(a).all()
            t=np.arange(19,len(a),10)
            w=a[t[:,None]-np.arange(19,-1,-1)]
            data.append(np.c_[np.full(len(t),pid),t,a[t,-1]-1,source(w[:,:,:6].copy()),chest(w[:,:,6:9].copy())])
    v=np.vstack(data);e=R/'evidence';e.mkdir(exist_ok=True)
    f=dict(person=v[:,0].astype('i8'),tick=v[:,1].astype('i8'),label=v[:,2].astype('i8'),features=v[:,3:11],target=v[:,11])
    prev=R.parent/'external73/evidence/motion.npz'
    if prev.exists():
        with np.load(prev) as old:
            for k in old.files:
                if k in f:assert np.array_equal(f[k],old[k]),k
    assert v.shape==(121560,12)
    np.savez_compressed(e/'series.npz',**f,seq=f['person'])
    (e/'input.sha256').write_text(h+'  mhealth.zip\n')
    print('MHEALTH',v.shape,h)
if __name__=='__main__':main(Path(sys.argv[1]) if len(sys.argv)>1 else R/'raw/mhealth.zip')
