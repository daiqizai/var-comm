import json
from datetime import date
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
C = json.loads((ROOT/'configs/design.json').read_text())
N = C['n']
SEED = C['seed']
LEVEL = np.arange(4) - 1.5


def sources(local):
    manifest = local/'splits/R009/dev_only/exp2_dev_manifest.json'
    m = json.loads(manifest.read_text())
    assert m['split']=='dev_only' and m['experiment']=='R009-EXP2'
    rel = Path(m['rel_table_txt'])
    assert rel.name=='LD2011_2014.txt' and not rel.is_absolute() and '..' not in rel.parts
    groups = [m[f'dev_{s}_clients'] for s in ('train','cal','eval')]
    cols = [a['col_index'] for g in groups for a in g]
    assert len(cols)==len(set(cols))==216 and min(cols)>0
    pairs = m['dev_eval_pairs']
    assert sorted(a[k] for a in pairs for k in ('col_a','col_b'))==sorted(cols[116:])
    assert list(map(len,groups))==[85,31,100]
    # No timestamp or customer names are selected. First reading is 2011-01-01 00:15.
    df = pd.read_csv(local/rel, header=None, skiprows=1+365*96-1, sep=';',
                     usecols=sorted(cols), nrows=m['total_steps_2012_2014'],
                     decimal=',', dtype=np.float64)
    assert df.shape==(105216,216)
    x = np.ascontiguousarray(df[cols].values.T)
    del df
    assert np.isfinite(x).all()
    assert np.array_equal(np.round((x!=0).mean(1),6),
                          [a['active_frac_2012_2014'] for g in groups for a in g])
    cut = 96*C['warmup_days']
    mu,sd = x[:,:cut].mean(1),x[:,:cut].std(1)
    assert sd.min()>0
    z = (x-mu[:,None])/sd[:,None]
    # One pooled OLS fit, training clients only, after normalization prefix.
    lags = C['lags']
    gram = np.zeros((len(lags)+1,len(lags)+1))
    for row in z[:85]:
        mat = np.array([row[cut-i:len(row)-i] for i in lags+[0]])
        gram += mat @ mat.T
    coef = np.linalg.solve(gram[:-1,:-1],gram[:-1,-1])
    def residual(row, start, length):
        return row[start:start+length]-sum(w*row[start-i:start+length-i]
                                           for i,w in zip(lags,coef))
    r = np.array([residual(row,cut,len(row)-cut) for row in z[:85]])
    q = np.quantile(r,[.25,.5,.75])
    sym = np.searchsorted(q,r)
    mean = LEVEL[sym].mean()
    reps = np.array([r[sym==i].mean() for i in range(4)])
    starts = [(date.fromisoformat(t)-date(2012,1,1)).days*96 for t in C['calendar']]
    assert min(np.diff(starts))>=N and starts[0]>=cut+max(lags)
    def windows(i):
        blocks = []
        for j,t in enumerate(starts):
            y = x[i,t:t+N]
            err = residual(z[i],t,N)
            blocks.append((np.searchsorted(q,err).astype('u1'),y,err,sd[i],mu[i],j))
        return blocks
    W = {c:windows(i) for i,c in enumerate(cols) if i>=85}
    def track(ids, sync):
        data = []
        for a,b in ids:
            for j,k in enumerate(range(8) if sync else C['offset_index']):
                v = [W[a][j],W[b][k]]
                data.append(tuple(np.array(u) for u in zip(*v)))
        return data
    # Odd calibration client is used as a second partner of the first client.
    cal = cols[85:116]
    calids = list(zip(cal[::2],cal[1::2]+cal[:1]))
    ids = [(p['col_a'],p['col_b']) for p in pairs]
    chunks = x[:85,:len(x[0])//cut*cut].reshape(-1,cut)
    stats = np.stack([chunks.mean(1),chunks.std(1)],1)
    scale_book = np.exp(MiniBatchKMeans(256,random_state=SEED,n_init=3,batch_size=512).fit(np.log(stats[stats.min(1)>0])).cluster_centers_)
    info = dict(scale_book=scale_book.tolist(),ols=coef.tolist(),quartiles=q.tolist(),centroids=reps.tolist(),
                symbol_mean=mean,train_clients=85,cal_clients=31,eval_clients=100)
    return (sym.astype('u1'), info, track(calids,False), [track(ids,s) for s in (False,True)],
            [p['pair_id'] for p in pairs])


def digits(i,bits=8):
    return ((np.asarray(i)[...,None] >> (2*np.arange(bits)[::-1]))&3).astype('u1')


def books(train):
    rng = np.random.default_rng(SEED)
    vectors = train.reshape(-1,8)
    def sample():
        return LEVEL[vectors[rng.integers(len(vectors),size=C['kmeans_samples'])]]
    X = sample()
    universe = LEVEL[digits(np.arange(65536))]
    code = {}
    for b in [2,4,8]:
        centers = MiniBatchKMeans(2**b,n_init=3,batch_size=4096,random_state=SEED,
                                  max_iter=75).fit(X).cluster_centers_
        # Balanced cells give fixed-length exact refinement for EVERY input.
        # Assign most confident vectors first, respecting equal cell capacity.
        dist = cdist(universe,centers,'sqeuclidean').astype('f')
        order = np.argsort(dist,axis=1)
        margin = np.take_along_axis(dist,order[:,:2],axis=1)
        capacity = 1<<(16-b)
        used = [0]*len(centers)
        perm = np.empty(65536,dtype='i')
        for i in np.argsort(margin[:,0]-margin[:,1],kind='stable'):
            for j in order[i].tolist():
                if used[j]<capacity:
                    perm[i] = j*capacity + used[j]
                    used[j] += 1
                    break
        assert min(used)==max(used)==capacity
        code[b] = centers,perm,np.argsort(perm)
    code['joint'] = MiniBatchKMeans(256,n_init=3,batch_size=4096,random_state=SEED,
                                    max_iter=75).fit(np.hstack([X,sample()])).cluster_centers_
    return code
