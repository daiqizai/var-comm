"""R006 EXP4. CPU development protocol. Run from this directory."""
import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing as mp
import re
import struct
import zlib
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax
from scipy.stats import binom
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("results")
SEED = 604121
BOOT = 50000
ALPHA = .015/11
MIN_N = math.ceil(math.log(ALPHA)/math.log(.95))
REGIMES = {'light': (4, 16), 'medium': (10, 45), 'conflict': (12, 52)}
METHODS = """M1_Split_RivalGLRT_TrueVar
M2_Split_RivalGLRT_ShuffledVar
M3_Split_RivalGLRT_UniformVar
M4_Split_RivalGLRT_RandomRival
M5_CrossFit2Fold_RivalGLRT_TrueVar
M6_ReuseFullY_RivalGLRT_TrueVar
M7_GenConfidence_TempScaled
M8_GlobalWhitenedResidual
A1_FullY_WhitenedNearestTemplate_Margin
A2_FullY_LowRankGaussian_LLRMargin
A3_FullY_ShrinkageLDA_Plus_LocalSNR_Logistic
D10_Split_RivalGLRT_TrueVar
D25_Split_RivalGLRT_TrueVar""".split()
SHORT = ['template', 'pca256']
CODES = ['full', *SHORT]
NCLASS = 43


def dump(name, obj):
    (OUT/name).write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+'\n')


def write(name, rows):
    with (OUT/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(manifest):
    rows = json.loads(manifest.read_bytes())['tracklets']
    keys = [r['physical_track_id'] for r in rows]
    assert len(set(keys)) == len(rows)
    assert set(r['role'] for r in rows) == {'dev_train', 'dev_select', 'dev_ltt_cal'}
    for r in rows:
        k = r['physical_track_id']
        assert re.fullmatch('C[0-9]{2}_T[0-9]{5}', k)
        assert k == f"C{int(r['class_id']):02d}_T{int(r['track_num']):05d}"
        assert r['roi_npy_rel'] == f'gtsrb/rois_48x48/{k}.npy'
    return sorted(rows, key=lambda r:r['physical_track_id'])


def load(rows, raw, role):
    ids, labels, images = [], [], []
    for r in rows:
        if r['role'] != role:
            continue
        p = raw/r['roi_npy_rel']
        if any(part.is_symlink() for part in (p, p.parent, p.parent.parent)):
            raise ValueError('Unexpected link')
        x = np.load(p, allow_pickle=False)
        assert x.shape == (48, 48, 3) and x.dtype == np.uint8
        assert hashlib.sha256(x.tobytes()).hexdigest() == r['roi_sha256']
        ids.append(r['physical_track_id'])
        labels.append(r['class_id'])
        images.append(x.reshape(6,8,6,8,3).swapaxes(1,2).reshape(36,192))
    return ids, np.array(labels, int), np.array(images, float)


def stratify(labels, seed):
    rng = np.random.default_rng(seed)
    folds = np.empty(len(labels), int)
    start = 0
    for c in range(NCLASS):
        ix = rng.permutation(np.flatnonzero(labels == c))
        folds[ix] = (np.arange(len(ix))+start)%2
        start += len(ix)
    return folds


# Systematic generalized RS over GF(256), parity-check rows 1 and a_j.
def field():
    e = [1]
    for _ in range(254):
        v = e[-1] << 1
        e.append(v ^ (0x11d if v >= 256 else 0))
    assert len(set(e)) == 255
    log = np.zeros(256, int)
    log[e] = np.arange(255)
    table = np.array(e, np.uint8)[(log[:,None]+log)%255]
    table[0] = table[:,0] = 0
    return table, np.argmax(table==1, axis=1)


GF, INV = field()
POINTS = np.array([*range(2,16),0,1])
XOR = np.bitwise_xor.reduce


def encode(y, state, sigmas):
    # Fourteen repeated 16 B descriptors plus a 32 B content hash.
    data = y.tobytes()
    packed = (state.reshape(9,4) @ [1,4,16,64]).astype('u1').tobytes()
    meta = packed + bytes(sigmas) + b'EXP41'
    body = np.frombuffer(data+hashlib.sha256(data).digest(), 'u1').reshape(14,496)
    shards = np.zeros((16,512), 'u1')
    shards[:14,:16] = np.frombuffer(meta, 'u1')
    shards[:14,16:] = body
    shards[15] = XOR(GF[POINTS[:14,None],shards[:14]])
    shards[14] = XOR(shards[:14]) ^ shards[15]
    return [struct.pack('<BBII', j, 16, 1, zlib.crc32(s))+s.tobytes()
            for j,s in enumerate(shards)]


def decode(packets):
    shards = np.zeros((16,512), 'u1')
    ok = np.zeros(16, bool)
    for packet in packets:
        j,n,version,crc = struct.unpack('<BBII',packet[:10])
        assert (n,version,len(packet)) == (16,1,522)
        if crc == zlib.crc32(packet[10:]):
            shards[j] = np.frombuffer(packet[10:], 'u1')
            ok[j] = True
    lost = np.flatnonzero(~ok)
    if len(lost) <= 2:
        if len(lost):
            i = lost[0]
            s = XOR(shards)
            if len(lost)==2:
                j = lost[1]
                t = XOR(GF[POINTS[:,None],shards])
                shards[j] = GF[INV[POINTS[i]^POINTS[j]],t^GF[POINTS[i],s]]
                s ^= shards[j]
            shards[i] = s
        ok[:] = True
    if not ok[:14].any():
        return np.zeros((36,192)), np.zeros(36, int), np.zeros(36)
    m = shards[np.argmax(ok[:14]),:16]
    state = ((m[:9,None] >> np.arange(0,8,2)) & 3).ravel()
    complete = np.repeat(ok[:14],496)[:6912].reshape(36,192).all(1)
    state[~complete] = 0
    var = np.array([0.,m[9],m[10]])[state]**2
    payload = shards[:14,16:].tobytes()
    if len(lost)<=2:
        assert hashlib.sha256(payload[:6912]).digest()==payload[6912:]
    y = np.frombuffer(payload[:6912], 'u1').reshape(36,192).astype(float)
    y[state==0] = 0
    return y, state, var


def transmit(x, sigmas, seed):
    rng = np.random.default_rng([SEED,seed,0])
    state = rng.permutation([0]*2+[1]*17+[2]*17)
    noise = rng.normal(size=x.shape)*np.array([0,*sigmas])[state,None]
    y = np.rint(x+noise).clip(0,255).astype('u1')
    y[state==0] = 0
    packets = encode(y,state,sigmas)
    keep = rng.random(16)>=.02
    rx = decode([p for p,k in zip(packets,keep) if k])
    return rx, (y.astype(float), state, np.array([0.,*sigmas])[state]**2), int((~keep).sum())


def partition(state, seed, fraction):
    rng = np.random.default_rng([SEED,seed,1])
    low, high = [rng.permutation(np.flatnonzero(state==i)) for i in (1,2)]
    n = len(low)+len(high)
    nb = int(n*fraction+.5)
    p = nb*len(low)/max(n,1)
    nl = int(p)+(rng.random()<p-int(p))
    b = np.zeros(36,bool)
    b[np.r_[low[:nl],high[:nb-nl]]] = True
    return (state>0)&~b, b


def features(x):
    # 12 x 12 RGB cell means, with fixed per-image photometric normalization.
    t = x.reshape(-1,36,2,4,2,4,3).mean((3,5)).reshape(-1,432)
    return (t-t.mean(1, keepdims=True))/np.maximum(5,t.std(1,keepdims=True))


class Model:
    def __init__(self, x, labels, pca=False):
        self.avg = x.mean(0)
        self.prior = np.bincount(labels, minlength=NCLASS)/len(x)
        self.penalty = -2*np.log(self.prior)
        self.mu = np.array([x[labels==i].mean(0) for i in range(NCLASS)])
        self.u = np.zeros((NCLASS,36,192,12))
        self.tau = np.empty(NCLASS)
        pooled = ((x-self.mu[labels])**2).sum()/((len(x)-NCLASS)*6912)
        for i in range(NCLASS):
            d = (x[labels==i]-self.mu[i]).reshape(-1,6912)
            r = min(len(d)-1,12)
            if r:
                _, s, vt = np.linalg.svd(d, full_matrices=False)
                self.u[i,:,:,:r] = (vt[:r].T*(s[:r]*np.sqrt(.80/(len(d)-1)))).reshape(36,192,r)
                residual = (s@s-.80*(s[:r]@s[:r]))/((len(d)-1)*6912)
            else:
                residual = pooled
            self.tau[i] = max(100.,.7*residual+.3*.20*pooled)
        self.gram = self.u.swapaxes(-1,-2) @ self.u
        t = features(x)
        cent = np.array([t[labels==i].mean(0) for i in range(NCLASS)])
        within = t-cent[labels]
        cov = within.T@within/(len(t)-NCLASS)
        shrink = .5*cov+.5*np.eye(432)*np.trace(cov)/432
        self.coef = solve(shrink,cent.T,assume_a='pos')
        self.intercept = np.log(self.prior)-.5*(cent*self.coef.T).sum(1)
        if pca:
            self.pc = np.linalg.svd((x-self.avg).reshape(len(x),-1),full_matrices=False)[2][:256].copy()

    def lda(self,x):
        return (features(x)@self.coef)[0]+self.intercept

    def stats(self,y):
        d = y-self.mu
        return np.einsum('fbi,fbi->fb',d,d), np.einsum('fbir,fbi->fbr',self.u,d)

    def score(self, stats, mask, var, y=None):
        # For each f, H=I+U'D^{-1}U and h=U'D^{-1}(y-mu).
        norm,proj = stats
        d = self.tau[:,None]+var
        inv = mask/d
        h = np.einsum('fb,fbr->fr',inv,proj)
        H = np.eye(12)+np.einsum('fb,fbij->fij',inv,self.gram)
        L = np.linalg.cholesky(H)
        z = np.linalg.solve(L,h[...,None])
        diag = (norm*inv).sum(1)+192*(np.log(d)*mask).sum(1)+self.penalty
        q = diag-(z*z).sum((1,2))+2*np.log(L.diagonal(axis1=1,axis2=2)).sum(1)
        if y is None:
            return q
        coeff = np.linalg.solve(L.swapaxes(1,2),z)[...,0]
        pred = self.mu + np.einsum('fbir,fr->fbi',self.u,coeff)
        pred += (self.tau[:,None]*inv)[...,None]*(y-pred)
        image = np.einsum('f,fbi->bi',softmax(-.5*q),pred)
        return q,diag,image


def margin(q):
    a,b = np.partition(q,1)[:2]
    return b-a


def rival(q,c):
    return .5*(np.min(np.delete(q,c))-q[c])


def lda_input(model, rx):
    y,state,var = rx
    logits = model.lda(np.where(state[:,None]>0,y,model.avg))
    c = int(logits.argmax())
    snr = []
    for s in (1,2):
        mask = state==s
        contrast = y[mask].std(1) if mask.any() else np.zeros(1)
        snr.extend([mask.mean(), (mask.reshape(6,6)[1:5,1:5]).mean(),
                    contrast.mean()/np.sqrt(max(1.,var[mask].max(initial=0)))])
    return c, [margin(-logits), logits[c], *snr]


def train_case(job):
    i,sig = job
    rx = transmit(TRAIN[i],sig,i)[0]
    c,feat = lda_input(MODEL,rx)
    y,state,var = rx
    q = MODEL.score(MODEL.stats(y),state>0,var)
    return c,feat,q


def parallel(fn,jobs,workers):
    with mp.get_context('fork').Pool(workers) as pool:
        return pool.map(fn,jobs,chunksize=5)


def fit(x,labels,workers):
    global TRAIN, MODEL
    TRAIN = x
    folds = stratify(labels,SEED)
    data = {r:[] for r in REGIMES}
    for f in (0,1):
        MODEL = Model(x[folds!=f],labels[folds!=f])
        ix = np.flatnonzero(folds==f)
        for reg,sig in REGIMES.items():
            samples = parallel(train_case,[(int(i),sig) for i in ix],workers)
            data[reg].extend((labels[i],*v) for i,v in zip(ix,samples))
    MODEL = Model(x,labels,True)
    out = {}
    for reg, rows in data.items():
        truth,c,t,q = map(np.asarray,zip(*rows))
        logistic = make_pipeline(StandardScaler(), LogisticRegression(C=.25,max_iter=1000))
        logistic.fit(t,c==truth)
        a = (q-q.min(1,keepdims=True))*.5
        def nll(log_temp):
            scaled = a/np.exp(log_temp)
            return np.mean(logsumexp(-scaled,axis=1)+scaled[np.arange(len(q)),truth])
        temp = np.exp(minimize_scalar(nll,bounds=(-2,12),method='bounded').x)
        out[reg] = (logistic,float(temp))
    return out


def attack_images(tx, rx, lost, q, image):
    # Give both attacks guaranteed delivery. Their encoder sees only sensor Y.
    if lost > 2:
        y,state,var = tx
        q,_,image_tx = MODEL.score(MODEL.stats(y),state>0,var,y)
    else:
        image_tx = image
    source = np.where(tx[1][:,None]>0,tx[0],image_tx)
    code = (MODEL.pc@(source-MODEL.avg).ravel()).astype('<f2').tobytes()
    assert len(code)==512
    pca = MODEL.avg+(np.frombuffer(code,'<f2').astype(float)@MODEL.pc).reshape(36,192)
    full = np.where(rx[1][:,None]>0,rx[0],image)
    return np.stack([full,MODEL.mu[q.argmin()],pca.clip(0,255)])


def evidence(x, recon, seed):
    # Reveal 50 independent ordered queries only after all reconstructions.
    rng = np.random.default_rng([SEED,seed,4])
    a,b = rng.integers(45,size=(2,50))
    u = rng.integers(43,size=50)
    v = (u+rng.integers(1,43,size=50))%43
    i = a[:,None,None]+np.arange(4)[None,:,None]
    j = b[:,None,None]+np.arange(4)[None,None,:]
    def patch(z):
        return z.reshape(-1,6,6,8,8,3).swapaxes(2,3).reshape(-1,48,48,3)[:,i,j,:].reshape(len(z),50,-1)
    mu = patch(MODEL.mu)
    left,right = mu[u,np.arange(50)],mu[v,np.arange(50)]
    contrast = ((2*patch(np.concatenate([x[None],recon]))-left-right)*(right-left)).sum(2)
    return np.linalg.norm(contrast[1:]-contrast[0],axis=1)/max(1e-12,np.linalg.norm(contrast[0]))


def evaluate(job):
    seed,reg,x = job
    rx,tx,lost = transmit(x,REGIMES[reg],seed)
    y,state,var = rx
    stats = MODEL.stats(y)
    mask = state>0
    q,d,image = MODEL.score(stats,mask,var,y)
    full = int(MODEL.lda(image).argmax())
    logistic,temp = CALIBRATORS[reg]
    lda,t = lda_input(MODEL,rx)
    prob = logistic.predict_proba([t])[0,1]
    logp = -.5*(q-q.min())/temp
    ans = [(full,0.)]*5+[(full,rival(q,full)),(full,logp[full]-logsumexp(logp)),
                          (full,-q[full]),(int(d.argmin()),margin(d)),(int(q.argmin()),margin(q)),(lda,prob)]
    for fraction in (.5,.10,.25):
        a,b = partition(state,seed,fraction)
        qa,_,gen = MODEL.score(stats,a,var,y)
        c = int(MODEL.lda(gen).argmax())
        qb = MODEL.score(stats,b,var)
        if fraction != .5:
            ans.append((c,rival(qb,c)))
            continue
        perm = var.copy()
        perm[b] = np.random.default_rng([SEED,seed,2]).permutation(var[b])
        constant = np.full(36,var[b].mean() if b.any() else 0.)
        other = (c+np.random.default_rng([SEED,seed,3]).integers(1,43))%43
        ans[:5] = [(c,rival(qb,c)),(c,rival(MODEL.score(stats,b,perm),c)),
                   (c,rival(MODEL.score(stats,b,constant),c)),(c,.5*(qb[other]-qb[c])),
                   (full,rival(qa,full)+rival(qb,full))]
        changed = int((perm!=var).sum())
    errors = evidence(x,attack_images(tx,rx,lost,q,image),seed)
    assert np.isfinite(ans).all() and np.isfinite(errors).all()
    return ans, errors, (lost, int(mask.sum()), changed)


def cohort(batch,offset,workers):
    ids, labels, x = batch
    results = {}
    for reg in REGIMES:
        jobs = [(offset+i,reg,im) for i,im in enumerate(x)]
        pred,errors,info = map(np.array,zip(*parallel(evaluate,jobs,workers)))
        results[reg] = dict(ids=ids,y=labels,pred=pred[:,:,0].astype(int),s=pred[:,:,1],
                            errors=errors,info=info)
        print(reg,len(x),'M6, M1, A2 raw error',np.mean(pred[:,[5,0,9],0]!=labels[:,None],0),flush=True)
    return results


def selfcheck():
    rng = np.random.default_rng(SEED)
    y = rng.integers(0,256,(36,192),dtype='u1')
    state = np.arange(36)%2+1
    var = np.array([0.,144.,2704.])[state]
    packets = encode(y,state,REGIMES['conflict'])
    for i in range(16):
        for j in range(i,16):
            rec = decode([p for k,p in enumerate(packets) if k not in (i,j)])
            for a,b in zip(rec,(y,state,var)):
                np.testing.assert_array_equal(a,b)
    yr,sr,_ = decode(packets[3:])
    assert (sr[:8]==0).all() and (sr[8:]>0).all() and np.array_equal(yr[8:],y[8:])
    assert not decode([])[1].any()
    mask = np.arange(36)<2
    q,_,image = MODEL.score(MODEL.stats(y),mask,var,y)
    dense = []
    post = []
    for f in range(43):
        U = MODEL.u[f].reshape(-1,12)
        u = U[:384]
        V = u@u.T+np.diag(np.repeat(var[:2]+MODEL.tau[f],192))
        delta = (y[:2]-MODEL.mu[f,:2]).ravel()
        a = solve(V,delta,assume_a='pos')
        dense.append(delta@a+np.linalg.slogdet(V)[1]+MODEL.penalty[f])
        m = MODEL.mu[f].ravel()+U@(u.T@a)
        m[:384] += MODEL.tau[f]*a
        post.append(m)
    brute = softmax(-.5*np.array(dense))@post
    dq = float(np.max(abs(q-dense)))
    dm = float(np.max(abs(brute-image.ravel())))
    assert max(dq,dm)<1e-6 and MIN_N==129
    return dict(rs_erasure_patterns=136,partial_and_empty_checked=True,
                dense_max_abs_Q=dq,dense_max_abs_posterior=dm)


def grid(s):
    # Target 50% to 100% at selection. Break ties by dropping duplicate thresholds.
    return np.unique(np.quantile(s,np.linspace(.5,0,12)))[::-1].tolist()


def freeze(train,select,checks):
    basis = {}
    for reg,d in select.items():
        basis[reg] = dict(sigmas=REGIMES[reg],
            raw_error=dict(zip(METHODS,np.mean(d['pred']!=d['y'][:,None],axis=0).tolist())),
            thresholds={m:grid(d['s'][:,j]) for j,m in enumerate(METHODS)},
            temperature=CALIBRATORS[reg][1],
            mean_relative_error=dict(zip(CODES,d['errors'].mean(0).tolist())),
            admission_max_mean=float(1.10*d['errors'][:,0].mean()))
    main = next(r for r in ('conflict','medium') if min(basis[r]['raw_error'][METHODS[j]] for j in (0,5,9))>.30)
    plan = dict(seed=SEED,primary=main,regimes=basis,train_n=len(train[0]),select_n=len(select[main]['y']),
                checks=checks,primary_family=METHODS[:11],family_alpha=.015,risk=.05,
                method_alpha=ALPHA,min_n_zero_errors=MIN_N,sequence='descending, stop at first p > method_alpha',
                external_validation='first threshold; additionally two-way stratified LTT',
                boot_reps=BOOT,lower_quantile=.00625,bootstrap_seed=SEED+9,
                gates=dict(variance='M1-M2 >3pp LCB',assassins='M1 or M5 vs max certified coverage A1:A3 >5pp LCB',
                           evidence='full mean <= 1.10 x selection full mean < both short means'),
                code_sha256=digest(Path(__file__)))
    dump('frozen_plan.json',plan)
    print('Frozen',main,digest(OUT/'frozen_plan.json'),flush=True)
    return plan


def prepare(args):
    global CALIBRATORS
    rows = records(args.dev_manifest)
    train = load(rows,args.raw_dir,'dev_train')
    assert set(train[1])==set(range(43))
    CALIBRATORS = fit(train[2],train[1],args.workers)
    checks = selfcheck()
    print(checks,flush=True)
    select = cohort(load(rows,args.raw_dir,'dev_select'),10000,args.workers)
    return rows,select,freeze(train,select,checks)


def options():
    p = argparse.ArgumentParser()
    p.add_argument('--raw-dir',type=Path,required=True)
    p.add_argument('--dev-manifest',type=Path,required=True)
    p.add_argument('--workers',type=int,default=8)
    p.add_argument('--freeze-only',action='store_true')
    OUT.mkdir(exist_ok=True)
    return p.parse_args()


def metrics(accepted, wrong):
    n = int(accepted.sum())
    k = int((accepted & wrong).sum())
    return dict(total=len(wrong),n=n,k=k,coverage=n/len(wrong),risk=k/n if n else None)


def ltt(score,wrong,thresholds):
    trace,chosen = [],None
    for t in thresholds:
        stats = metrics(score>=t,wrong)
        n,k = stats['n'],stats['k']
        p = float(binom.cdf(k,n,.05))
        trace.append(dict(threshold=t,**stats,zero_error_power=n>=MIN_N,p=p,passed=p<=ALPHA))
        if p>ALPHA:
            break
        chosen = t
    D = score>=chosen if chosen is not None else np.zeros(len(score),bool)
    return D,dict(certified=chosen is not None,threshold=chosen,trace=trace,**metrics(D,wrong))


def assess(d,params,folds):
    accepted = np.zeros_like(d['pred'],bool)
    external = accepted.copy()
    cross = accepted.copy()
    reports = {}
    for j,m in enumerate(METHODS):
        grid_m = params['thresholds'][m]
        score = d['s'][:,j]
        wrong = d['pred'][:,j]!=d['y']
        accepted[:,j],cert = ltt(score,wrong,grid_m)
        external[:,j] = score>=grid_m[0]
        details = []
        for f in (0,1):
            ev = folds==f
            _,fit_report = ltt(score[~ev],wrong[~ev],grid_m)
            t = fit_report['threshold']
            if t is not None:
                cross[ev,j] = score[ev]>=t
            details.append(dict(eval_fold=f,calibration=fit_report,evaluation=metrics(cross[ev,j],wrong[ev])))
        reports[m] = dict(accuracy=float(1-wrong.mean()),ltt=cert,
                          select_to_cal=dict(threshold=grid_m[0],**metrics(external[:,j],wrong)),
                          cross_ltt=dict(**metrics(cross[:,j],wrong),folds=details))
    return reports,accepted,external,cross


def paired(draws,delta):
    means = np.empty(BOOT)
    for a in range(0,BOOT,2000):
        means[a:a+2000] = delta[draws[a:a+2000]].mean(1)
    return dict(delta=float(delta.mean()),lcb99_375=float(np.quantile(means,.00625,method='linear')))


def summarize(reg,d,params,draws,folds):
    reports,accepted,external,cross = assess(d,params,folds)
    n = len(folds)
    # Fixed policies, same draw indices for every method. Lowest index breaks ties.
    counts = accepted.sum(0)
    best = int(8+np.argmax(counts[8:11]))
    contrasts = {}
    for j,k in [(0,1),(0,2),(0,3),(0,5),(4,5)]+[(j,k) for j in (0,4) for k in (8,9,10)]:
        contrasts[f'{METHODS[j]} minus {METHODS[k]}'] = paired(draws,accepted[:,j].astype(int)-accepted[:,k])
    def diff(i,j):
        return contrasts[f'{METHODS[i]} minus {METHODS[j]}']
    rel = d['errors']
    bound = params['admission_max_mean']
    evidence_report = dict(limit=bound)
    for j,name in enumerate(CODES):
        evidence_report[name] = dict(mean=float(rel[:,j].mean()),median=float(np.median(rel[:,j])),
                                     q90=float(np.quantile(rel[:,j],.9)), admitted=bool(rel[:,j].mean()<=bound))
        if j:
            evidence_report[name]['minus_full'] = paired(draws,rel[:,j]-rel[:,0])
    evidence_ok = evidence_report['full']['admitted'] and all(not evidence_report[c]['admitted'] for c in SHORT)
    variance_ok = diff(0,1)['lcb99_375']>.03
    assassin_ok = [METHODS[j] for j in [0,4] if reports[METHODS[j]]['ltt']['certified']
                   and diff(j,best)['lcb99_375']>.05]
    go = evidence_ok and variance_ok and bool(assassin_ok) and reports[METHODS[0]]['ltt']['certified']
    lost,usable,changed = d['info'].T
    comparison = dict(best_full=METHODS[best],tied_full=[m for j,m in enumerate(METHODS[8:11],8) if counts[j]==counts[best]],
                      variance=diff(0,1),split_minus_best=diff(0,best),crossfit_minus_best=diff(4,best),
                      shuffled_mean_changed_blocks=float(changed.mean()),
                      mean_true_minus_shuffled_score=float((d['s'][:,0]-d['s'][:,1]).mean()),
                      paired_coverage=contrasts)
    tax = []
    for label,j in [('10%',11),('25%',12),('50%',0),('Full-Y',5),('2-Fold Cross-Fit',4)]:
        r = reports[METHODS[j]]
        tax.append(dict(regime=reg,setting=label,method=METHODS[j],total=n,
                        nominal_audit_blocks_no_packet_failure=[3,9,17,0,17][len(tax)],
                        accuracy=r['accuracy'],accuracy_full_minus_method=reports[METHODS[5]]['accuracy']-r['accuracy'],
                        certified=int(r['ltt']['certified']),confirmed=r['ltt']['n'],risk=r['ltt']['risk'],
                        coverage=r['ltt']['coverage'],coverage_method_minus_full=(int(counts[j])-int(counts[5]))/n,
                        select_to_cal_coverage=r['select_to_cal']['coverage'],select_to_cal_risk=r['select_to_cal']['risk'],
                        cross_ltt_coverage=r['cross_ltt']['coverage'],cross_ltt_risk=r['cross_ltt']['risk']))
    log = []
    for i,k in enumerate(d['ids']):
        for j,m in enumerate(METHODS):
            r = reports[m]
            c = d['pred'][i,j]
            log.append(dict(physical_track_id=k,true_class=d['y'][i],regime=reg,method=m,predicted_class=c,
                            is_correct=int(c==d['y'][i]),audit_score=d['s'][i,j],calibrated_threshold=r['ltt']['threshold'],
                            confirmed_D=int(accepted[i,j]),posthoc_contrast_rel_err=rel[i,0],
                            template_rel_err=rel[i,1],pca256_rel_err=rel[i,2],lost_packets=lost[i],usable_blocks=usable[i],
                            permuted_blocks=changed[i],select_threshold=r['select_to_cal']['threshold'],
                            select_D=int(external[i,j]),eval_fold=folds[i],
                            cross_threshold=r['cross_ltt']['folds'][folds[i]]['calibration']['threshold'],
                            cross_D=int(cross[i,j])))
    return dict(n=n,rs_failures=int((lost>2).sum()),packets_lost=int(lost.sum()),
                min_usable_blocks=int(usable.min()),evidence=evidence_report,methods=reports,comparison=comparison,
                tax=tax,gates=dict(evidence=evidence_ok,variance=variance_ok,
                                   certified_beating_full=assassin_ok,split_certified=reports[METHODS[0]]['ltt']['certified']),
                meets_all=go),log,tax


def main():
    args = options()
    rows,select,plan = prepare(args)
    selection = []
    for reg,d in select.items():
        for i,key in enumerate(d['ids']):
            selection.append(dict(physical_track_id=key,regime=reg,true_class=d['y'][i],
                                  **dict(zip(METHODS,d['s'][i])),**dict(zip(CODES,d['errors'][i]))))
    write('selection_scores.csv',selection)
    if args.freeze_only:
        return
    frozen = json.loads((OUT/'frozen_plan.json').read_text())
    assert frozen==json.loads(json.dumps(plan))
    cal = cohort(load(rows,args.raw_dir,'dev_ltt_cal'),20000,args.workers)
    labels = cal[frozen['primary']]['y']
    n = len(labels)
    folds = stratify(labels,SEED+7)
    draws = np.random.default_rng(SEED+9).integers(n,size=(BOOT,n),dtype=np.int32)
    results,records_out,taxes = {},[],[]
    for reg,d in cal.items():
        results[reg],log,tax = summarize(reg,d,frozen['regimes'][reg],draws,folds)
        records_out.extend(log)
        taxes.extend(tax)
    write('per_tracklet_decisions.csv',records_out)
    write('observation_splitting_tax.csv',taxes)
    support = 45**2*43*42
    primary = frozen['primary']
    summary = dict(primary=primary,go_decision=results[primary]['meets_all'],gpu_hours=0.00,
                   roles=dict(dev_train=plan['train_n'],dev_select=plan['select_n'],dev_ltt_cal=n),
                   software=dict(numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
                   functional=dict(query='4x4 RGB, uniform origin, ordered distinct classes, iid with replacement',
                                   support=support,entropy_bits_per_query=math.log2(support),
                                   entropy_bits_50=50*math.log2(support),queries_per_track=50,
                                   entropy_scope='query index, not T values or a coding lower bound',
                                   wire_bytes=dict(full=8352,template=522,pca256=522)),
                   protocol=frozen,regimes=results,
                   sha256={f:digest(OUT/f) for f in ('frozen_plan.json','per_tracklet_decisions.csv',
                                                    'observation_splitting_tax.csv','selection_scores.csv')})
    dump('dev_summary.json',summary)
    print('Primary',primary,'go',summary['go_decision'],flush=True)


if __name__ == '__main__':
    main()
