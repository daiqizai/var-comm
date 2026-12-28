import guard
import io
import json
import numpy as np

SEEDS = (11,29,47)
TASKS = ('equal','four','resid')
RATES = (128,256)

def load():
    m = json.loads(guard.read_dev(guard.MANIFEST))
    assert m['dataset_id']=='UCIHAR-DEV21' and m['participant_overlap_with_confirm9']==0
    def read(path, name, digest=None):
        assert path.endswith('/train/'+name)
        raw = guard.read_dev(path)
        if digest:
            assert guard.reads[path]==digest
        return np.loadtxt(io.BytesIO(raw))
    ids = read(m['subject_file'],'subject_train.txt').astype(int)
    assert np.unique(ids).tolist()==m['participants'] and len(ids)==7352
    folds = np.array([m['fold_assignment_7fold_lopo'][str(i)] for i in ids])
    assert all(len(np.unique(ids[folds==f]))==3 for f in range(7))
    keys = ['body_'+kind+'_'+ax for kind in ('acc','gyro') for ax in 'xyz']
    x = np.stack([read(m['inertial_files'][k],'Inertial Signals/'+k+'_train.txt',
                       m['inertial_sha256'][k]) for k in keys],axis=1)
    assert x.shape==(7352,6,128)
    power = abs(np.fft.rfft(x,axis=2)[:,:,1:])**2/128
    energy = np.log(1e-10+power.reshape(-1,6,8,8).sum(-1))
    return ids,folds,x.reshape(-1,768),energy.reshape(-1,48)

def fold(dataset, f):
    ids,folds,a,b = dataset
    mask = folds!=f
    def scale(x):
        y = x-x[mask].mean(0)
        return y/np.sqrt(np.mean(y[mask]**2))
    a,b = scale(a),scale(b)
    def remove(x,y):
        beta = np.linalg.lstsq(x[mask],y[mask],rcond=None)[0]
        z = y-x@beta
        assert np.max(abs(x[mask].T@z[mask])) < 1e-5
        return scale(z)
    ar,br = remove(b,a),remove(a,b)
    def split(x,y):
        z = np.column_stack((x,y)).astype('f')
        return z[mask],z[~mask]
    return ids[~mask],dict(equal=split(a,b),four=split(a,b),resid=split(ar,br))

def errors(y,pred):
    d = (y.astype('d')-pred)**2
    return np.stack([d[:,:768].mean(1),d[:,768:].mean(1)],axis=1)

def aggregate(ids,states):
    # Each state is [window, endpoint, task]. Preserve all four channel cells.
    d = np.stack(states,1)
    assert d.shape==(len(ids),2,2,2) and np.isfinite(d).all()
    return np.stack([d[ids==i].mean(0) for i in np.unique(ids)])

def ledger(raw, nbits):
    assert raw.dtype==np.uint8 and raw.ndim==2 and raw.shape[1]*8==nbits
    assert np.array_equal(np.packbits(np.unpackbits(raw,axis=1),axis=1),raw)
    return int(len(raw))

def write_cache(key, **arrays):
    path = guard.CACHE/(key+'.npz')
    temp = path.with_suffix('.partial.npz')
    np.savez(temp, **arrays)
    temp.replace(path)
