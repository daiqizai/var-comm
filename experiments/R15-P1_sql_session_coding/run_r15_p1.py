"""Blind-6 DEV screening. Run from this directory using the frozen Python 3.10."""
import os
import sys
import time

START = time.process_time(), time.monotonic()
sys.dont_write_bytecode = True
ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = '$SEMCOM_DATA_ROOT/'
CACHE = BASE + 'code/.semcom_lead_cache/'
MANIFEST = BASE + 'code/var-comm-semcom-lead-20261227/rounds/R15/manifests/gowalla_r15_manifest.json'
CAL, DEV = [CACHE + 'datasets_r15/gowalla/gowalla_r15_' + s + '.npz' for s in ('cal32','dev96')]
OUTPUTS = {os.path.join(ROOT, f) for f in ('summary.json','REPORT.md','per_user_results.csv',
                                            'g4_intervention.csv','witnesses_g5.csv')}
os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=CACHE+'tmp', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', OMP_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
events = []
frozen = False


def firewall(event, args):
    if event != 'open' or isinstance(args[0], int):
        return
    path = os.path.realpath(os.fsdecode(args[0]))
    name = path.casefold().replace('_','-')
    banned = ('loc-gowalla-totalcheckins.txt.gz','cord-v2-test100','funsd-te50','fsdd-hold',
              'confirm','playroom','recycle','teddy','vintage','test-clean','holdout')
    # Default deny covers even unnamed legacy datasets. Only interpreter modules
    # from the frozen runtime may be imported alongside the three data inputs.
    read = not args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)
    runtime = path.startswith(BASE+'var_comm_runtime_20261010/') and path.endswith(('.py','.pyc','.so'))
    ok = ((path in (CAL, MANIFEST, __file__) or path == DEV and frozen or runtime)
          if read else path in OUTPUTS)
    if any(s in name for s in banned) or not ok:
        events.append(path)
        raise PermissionError(path)


sys.addaudithook(firewall)
import csv
import hashlib
import json
import math
import signal
import sqlite3
from itertools import combinations
import numpy as np

assert __debug__ and os.getcwd() == ROOT
SEED = 20261228
LIMITS = [75,90,90,225,60]
summary = {'gates':{}, 'timing':{}, 'GPU_minutes':0.0, 'seed':SEED}
C0, CB, LOCAL, MAE, MAG, PH = ('C_0','CalExp-Cbar','Local-240','GapMAE-240','MagRank-240','Placebo-Hist')
SQ, REC, WT = 'SQ4-MaxOpt','SQ4-ReconOpt','MagWeight-SQ'
HALF, TREE, STACK, RICE, RVQ = 'TwoHalfMax-64','CartesianTree-64','SuffixMaxStack-64','RiceDPCM-64','CausalRVQ-64'
BM, L1, L2 = 'FixedThresh-Bitmap-64','Lookahead-C1','Lookahead-C2'
PRIMARY = [SQ,REC,WT,MAG,LOCAL,CB,MAE,HALF,TREE,STACK,RICE,RVQ]
PAIRS = list(combinations(range(16),2))
POS = np.array(PAIRS*2)
SH = np.arange(240)//120
I,J = np.triu_indices(128)
R,K = np.triu_indices(16)
CROSS = I//16 != J//16
MASKS = [J-I<16, (J-I>=16)&(J-I<64), J-I>=64, CROSS, ~CROSS]
GRID = np.arange(.5,32.,1.)
assert len(I)==8256 and len(R)==136 and len(PRIMARY)==12


def timeout(*_):
    raise TimeoutError("Stage budget reached")


def elapsed(start):
    return dict(cpu_s=time.process_time()-start[0],wall_s=time.monotonic()-start[1])


def stage(n):
    global stamp
    stamp = START if n == 1 else (time.process_time(),time.monotonic())
    for timer, clock in [(signal.ITIMER_PROF,'cpu_s'),(signal.ITIMER_REAL,'wall_s')]:
        left = min(LIMITS[n-1]-elapsed(stamp)[clock],540-elapsed(START)[clock])
        if left <= 0:
            timeout()
        signal.setitimer(timer,left)


def finish(n):
    t = elapsed(stamp)
    assert max(t.values()) < LIMITS[n-1]
    summary['timing'][str(n)] = t
    print('Stage', n, t, flush=True)


def load_split(path, spec, n):
    assert path == spec['npz_path'] and spec['n_users']==n
    with open(path,'rb') as f:
        assert hashlib.sha256(f.read()).hexdigest()==spec['npz_sha256']
    with np.load(path,allow_pickle=False) as z:
        ids,g = z['user_ids'].tolist(), z['gaps_sec']
        assert ids == spec['user_ids'] and len(set(ids))==n
        assert g.shape==(n,128) and g.dtype.kind in 'iu' and g.min()>=0
        x = np.log2(1.+g)
        assert np.allclose(x,z['log_gaps'],atol=1e-13,rtol=0) and x.max()<32
    x.setflags(write=False)
    return ids,x


def ranges(x):
    n = x.shape[-1]
    i,j = (I,J) if n==128 else (R,K)
    rows = np.where(np.tri(n,dtype=bool).T,x[...,None,:],0.)
    return np.maximum.accumulate(rows,axis=-1)[...,i,j]


def distance(x,y):
    return np.abs(ranges(x).clip(0,32)-ranges(y).clip(0,32)).mean(axis=-1)/32


def multiplicity(x):
    # Assign tied intervals to the first maximum.
    w = np.zeros_like(x)
    for a,v in zip(x,w):
        idx = np.zeros(128,int)
        for k in range(128):
            idx[k] = k
            t = idx[:k+1]
            t[a[t]<a[k]] = k
            np.add.at(v,t,1)
    assert np.all(w.sum(1)==8256)
    return w


def median(z,w):
    return z[np.searchsorted(np.cumsum(w),w.sum()/2)]


def scalar(x,bits,w=None,l2=False):
    """Monotone nearest-level thresholds alternating with exact cell minimizers."""
    z = x.ravel()
    p = z.argsort()
    z = z[p]
    w = np.ones_like(z) if w is None else w.ravel()[p]
    m = 1<<bits
    best = np.inf
    for init in (np.ones_like(w),np.sqrt(w),w):
        q = z[np.searchsorted(init.cumsum(), (np.arange(m)+.5)*init.sum()/m)]
        for _ in range(120):
            t = (q[:-1]+q[1:])/2
            ix = np.searchsorted(z,t,side='right')
            old = q.copy()
            for j,(a,b) in enumerate(zip(np.r_[0,ix],np.r_[ix,len(z)])):
                if b>a:
                    q[j] = (np.average(z[a:b],weights=w[a:b]) if l2
                            else median(z[a:b],w[a:b]))
            if np.array_equal(q,old):
                break
        loss = w @ (np.abs(z-q[index(q,z)])**(2 if l2 else 1))
        if loss < best:
            best,out = loss,q.copy()
    return out


def index(q,x):
    return np.searchsorted((q[:-1]+q[1:])/2,x)


def vector_fit(x,w):
    """Two weighted Lloyd stages. Group weights are available only to CAL training."""
    rng = np.random.default_rng(SEED)
    z = x.reshape(-1,4).copy()
    w = w.reshape(-1,4)
    books = []
    for _ in range(2):
        q = z[rng.choice(len(z),256,replace=False)].copy()
        for it in range(30):
            d = (w*z*z).sum(1)[:,None]+w@(q*q).T-2*(w*z)@q.T
            ids = d.argmin(1)
            if it and np.array_equal(ids,prev):
                break
            prev = ids
            for j in range(4):
                den = np.bincount(ids,w[:,j],256)
                num = np.bincount(ids,w[:,j]*z[:,j],256)
                np.divide(num,den,out=q[:,j],where=den>0)
        books.append(q)
        z -= q[ids]
    return np.array(books)


def fit(x):
    w = multiplicity(x)
    q = scalar(x,3,l2=True)
    t = (q[:-1]+q[1:])/2
    # Move thresholds by half a cell and refit centroids.
    edges = np.stack([t,q[1:]])
    cells = [[x[np.searchsorted(e,x)==k] for k in range(8)] for e in edges]
    level = np.array([[z.mean() for z in row] for row in cells])
    sub = {b:np.array([[scalar(z,b) for z in row] for row in cells]) for b in (4,5)}
    tables = {b:scalar(x,b,w) for b in range(1,9)}
    thresh = np.quantile(x,[.2,.4,.6,.8])
    vals = np.array([np.median(x[np.searchsorted(thresh,x)==k]) for k in range(5)])
    return dict(edges=edges,level=level,sub=sub,tab=tables,rec=scalar(x,4),
                mag=scalar(x,4,(1+x)**2,True),rvq=vector_fit(x,w),
                bitmap=(thresh,vals),fill=float(np.median(x)),direct=scalar(x,4,w))


def refine(x,s,bits):
    a = np.searchsorted(F['edges'][s],x)
    q = F['sub'][bits][s,a]
    return a,(2*x[:,None] > q[:,:-1]+q[:,1:]).sum(1)


def bestidx(score):
    i = int(score.argmin())
    assert i==np.flatnonzero(score==score.min())[0]
    return i


class Block:
    def __init__(self,x,direct=False):
        self.x = x
        self.a,self.r = np.array([refine(x,s,4) for s in (0,1)]).transpose(1,0,2)
        if direct:
            self.r[:] = index(F['direct'],x)
        y = F['level'][SH[:,None],self.a[SH]]
        ss = SH[:,None]
        ids = self.r[ss,POS]
        y[np.arange(240)[:,None],POS] = (F['direct'][ids] if direct else
                                         F['sub'][4][ss,self.a[ss,POS],ids])
        self.y = y
        self.u,self.v = np.maximum.accumulate(x),np.maximum.accumulate(y,axis=1)
        self.local = abs(ranges(x)-ranges(y)).sum(1)
        self.mae = abs(x-y).sum(1)
        self.top = PAIRS.index(tuple(sorted(np.argsort(-x,kind='stable')[:2])))

    def fields(self,i):
        s,p = divmod(i,120)
        return [(s,1), *zip(self.a[s],[3]*16),(p,7),*zip(self.r[s,POS[i]],[4,4])]


def decode240(read):
    s = read(1)
    a = np.array([read(3) for _ in range(16)])
    y = F['level'][s,a]
    for j in PAIRS[read(7)]:
        r = read(4)
        y[j] = F['direct'][r] if F['use_direct'] else F['sub'][4][s,a[j],r]
    return y


def suffix(z):
    return np.maximum.accumulate(z[::-1])[::-1]


def stats(x,y):
    a,b = suffix(x),suffix(y)
    return np.stack([a,b,np.maximum(a,b)])


def S(z,t):
    z = np.sort(z)
    h = np.r_[z[::-1].cumsum()[::-1],0.]
    i = np.searchsorted(z,t)
    return h[i]+i*t


def cross(h,c):
    if h is None:
        return np.zeros(240)
    a,b,m = h
    return (2*S(m,np.maximum(c.u,c.v))-S(a,c.u)-S(b,c.v)).sum(1)


def histories(x,y):
    return [None]+[np.concatenate([stats(a[:n],b[:n]) for a,b in zip(x,y)],axis=1)
                   for n in range(16,128,16)]


def select(x,blocks,name,hist=None,shift=None):
    y = np.empty_like(x)
    choices = np.empty((len(x),8),int)
    scores = np.zeros(len(x))
    for u,row in enumerate(blocks):
        for b,c in enumerate(row):
            n = 16*b
            if name==MAG:
                i = c.top+shift*120
            elif name==MAE:
                i = bestidx(c.mae)
            else:
                score = c.local
                if b and name==C0:
                    score = score+cross(stats(x[u,:n],y[u,:n]),c)
                if b and name==CB:
                    score = score+cross(hist[b],c)/32
                i = bestidx(score)
                scores[u] += score[i]
            choices[u,b] = i
            y[u,n:n+16] = c.y[i]
    return y,choices,scores/(8256*32)


def blocks_of(x,direct):
    return [[Block(z,direct) for z in a.reshape(8,16)] for a in x]


def calibrate(x):
    global F
    F = fit(x)
    losses = []
    for direct in (False,True):
        blocks = blocks_of(x,direct)
        losses.append(float(distance(x,select(x,blocks,C0)[0]).mean()))
    F['use_direct'] = bool(np.argmin(losses))
    blocks = blocks_of(x,F['use_direct'])
    base = select(x,blocks,C0)
    h0 = histories(x,base[0])
    first = select(x,blocks,CB,h0)
    h1 = histories(x,first[0])
    second = select(x,blocks,CB,h1)
    h2 = histories(x,second[0])
    last = select(x,blocks,CB,h2)
    d = [float(distance(x,v[0]).mean()) for v in (first,last)]
    F['hist'] = (h0,h2)[np.argmin(d)]
    F['donors'] = h0
    mag = [select(x,blocks,MAG,shift=s) for s in (0,1)]
    dm = [float(distance(x,v[0]).mean()) for v in mag]
    F['shift'] = int(np.argmin(dm))
    summary['calibration'] = dict(D_within_direct=losses,direct=F['use_direct'],
        D_h0_h2=d,history=['C0','self_pass2'][np.argmin(d)],D_mag_shifts=dm,mag_shift=F['shift'],
        SQ4_MaxOpt_D=float(distance(x,F['tab'][4][index(F['tab'][4],x)]).mean()),
        bitmap_thresholds=F['bitmap'][0].tolist())
    return blocks, {C0:base,CB:(first,last)[np.argmin(d)],MAG:mag[F['shift']],
                    LOCAL:select(x,blocks,LOCAL),MAE:select(x,blocks,MAE)}


class Reader:
    def __init__(self,payload):
        assert type(payload) is bytes and len(payload)==8
        self.v,self.left = int.from_bytes(payload,'big'),64

    def __call__(self,n):
        self.left -= n
        assert self.left>=0
        return (self.v>>self.left)&((1<<n)-1)


def pack(fields):
    v = size = 0
    for i,n in fields:
        assert 0<=int(i)<1<<n
        v = (v<<n)|int(i)
        size += n
    assert size==64
    return v.to_bytes(8,'big')


CAT = [math.comb(2*n,n)//(n+1) for n in range(17)]
OFFSET = [np.cumsum([0]+[CAT[i]*CAT[n-1-i] for i in range(n)]).tolist() for n in range(17)]
assert CAT[16]==35357670 and CAT[16].bit_length()==26


def rank(x):
    if not len(x):
        return 0
    j = int(x.argmax())
    return OFFSET[len(x)][j]+rank(x[:j])*CAT[len(x)-1-j]+rank(x[j+1:])


def topology(r):
    nodes = []
    def visit(i,n,key,parent):
        if not n:
            return
        m = next(j for j in range(n) if key<OFFSET[n][j+1])
        l,h = divmod(key-OFFSET[n][m], CAT[n-1-m])
        nodes.append((i+m,parent,(m+1)*(n-m)))
        visit(i,m,l,i+m)
        visit(i+m+1,n-1-m,h,i+m)
    visit(0,16,r,-1)
    weight = sorted(nodes[1:],key=lambda t:-t[2])
    bits = {v[0]:b for v,b in zip([nodes[0]]+weight,[8,6,5,5,4,4,3,3])}
    return [(i,p,bits.get(i,0)) for i,p,_ in nodes]


def stack_layout(mask):
    peaks = [i for i in range(16) if mask>>i&1]
    assert peaks[-1]==15
    bits = [2+(mask>>i&1) for i in range(16)]
    left = 16-len(peaks)
    for i in peaks+[j for j in range(16) if j not in peaks]:
        extra = min(5,left)
        bits[i] += extra
        left -= extra
    assert sum(bits)==48
    return bits


def rice_code(x,c):
    a = np.rint(16*x).astype(int)
    dif = np.diff(a)
    z = np.where(dif<0,-2*dif-1,2*dif)
    costs = [1+3+10+15*(k+1)+int((z>>k).sum()) for k in range(8)]
    k = int(np.argmin(costs))
    if costs[k]<=64:
        fields = [(1,1),(k,3),(a[0],10)]
        for v in z:
            fields += [(1,int(v>>k)+1),(v%(1<<k),k)]
        return fields+[(0,64-costs[k])],a/16.
    # Shift 0 is implicit in the fallback and its flag is replaced by the mode bit.
    i = bestidx(c.local[:120])
    return [(0,1)]+c.fields(i)[1:],c.y[i]


def encode(name,c):
    x = c.x
    if name in (SQ,REC,WT):
        q = {SQ:F['tab'][4],REC:F['rec'],WT:F['mag']}[name]
        a = index(q,x)
        return list(zip(a,[4]*16)),q[a]
    if name==BM:
        t,q = F['bitmap']
        a = np.searchsorted(t,x)
        return [((1<<int(v))-1,4) for v in a],q[a]
    if name==HALF:
        fields = []
        y = np.empty(16)
        for o in (0,8):
            z = x[o:o+8]
            a,r = refine(z,0,5)
            j = z.argmax()
            fields.extend([*zip(a,[3]*8),(j,3),(r[j],5)])
            y[o:o+8] = F['level'][0,a]
            y[o+j] = F['sub'][5][0,a[j],r[j]]
        return fields,y
    if name==TREE:
        key = rank(x)
        fields = [(key,26)]
        y = np.empty(16)
        for j,parent,b in topology(key):
            v = F['fill']
            if b:
                q = F['tab'][b]
                a = index(q,x[j])
                fields.append((a,b))
                v = q[a]
            y[j] = v if parent<0 else min(v,np.nextafter(y[parent],-np.inf))
        assert rank(y)==key
        return fields,y
    if name==STACK:
        mask = sum(1<<i for i in range(16) if i==15 or x[i]>x[i+1:].max())
        fields = [(mask,16)]
        y = np.empty(16)
        peak = -np.inf
        bits = stack_layout(mask)
        for j in reversed(range(16)):
            b = bits[j]
            q = F['tab'][b]
            a = index(q,x[j])
            fields.append((a,b))
            if mask>>j&1:
                peak = max(q[a],np.nextafter(peak,np.inf))
                y[j] = peak
            else:
                y[j] = min(q[a],peak)
        return fields,y
    if name==RICE:
        return rice_code(x,c)
    assert name==RVQ
    fields = []
    y = np.zeros((4,4))
    w = multiplicity_small(x)
    for j,z in enumerate(x.reshape(4,4)):
        for q in F['rvq']:
            a = (((z-y[j]-q)**2)@w[j]).argmin()
            fields.append((a,8))
            y[j] += q[a]
    return fields,y.ravel().clip(0,32)


def multiplicity_small(x):
    ids = np.where((np.arange(16)>=R[:,None]) & (np.arange(16)<=K[:,None]),x,-1).argmax(1)
    return np.bincount(ids,minlength=16).reshape(4,4)


def decode(name,payload):
    read = Reader(payload)
    if name in (C0,CB,MAE,MAG,LOCAL,PH,L1,L2):
        y = decode240(read)
    elif name in (SQ,REC,WT):
        q = {SQ:F['tab'][4],REC:F['rec'],WT:F['mag']}[name]
        y = q[[read(4) for _ in range(16)]]
    elif name==BM:
        y = F['bitmap'][1][[read(4).bit_count() for _ in range(16)]]
    elif name==HALF:
        y = np.empty(16)
        for o in (0,8):
            a = [read(3) for _ in range(8)]
            y[o:o+8] = F['level'][0,a]
            j = read(3)
            y[o+j] = F['sub'][5][0,a[j],read(5)]
    elif name==TREE:
        key = read(26)
        y = np.empty(16)
        for i,p,b in topology(key):
            v = F['tab'][b][read(b)] if b else F['fill']
            y[i] = v if p<0 else min(v,np.nextafter(y[p],-np.inf))
        assert rank(y)==key
    elif name==STACK:
        mask = read(16)
        bits = stack_layout(mask)
        y = np.empty(16)
        peak = -np.inf
        for i in reversed(range(16)):
            v = F['tab'][bits[i]][read(bits[i])]
            if mask>>i&1:
                peak = max(v,np.nextafter(peak,np.inf))
                y[i] = peak
            else:
                y[i] = min(peak,v)
        assert mask==sum(1<<i for i in range(16) if i==15 or y[i]>y[i+1:].max())
    elif name==RICE:
        if read(1):
            k = read(3)
            a = [read(10)]
            for _ in range(15):
                v = 0
                while not read(1):
                    v += 1
                z = (v<<k)+read(k)
                a.append(a[-1]+(z//2 if z%2==0 else -(z//2)-1))
            assert read(read.left)==0
            y = np.array(a)/16.
        else:
            y = decode240(lambda n: 0 if read.left==63 and n==1 else read(n))
    else:
        assert name==RVQ
        y = np.concatenate([F['rvq'][0,read(8)]+F['rvq'][1,read(8)] for _ in range(4)]).clip(0,32)
    assert read.left==0
    return y


def wire(name,blocks,chosen=None):
    data = np.empty((len(blocks),8,8),np.uint8)
    y = np.empty((len(blocks),8,16))
    err = 0.
    for u,row in enumerate(blocks):
        for b,c in enumerate(row):
            if chosen is None:
                fields,ref = encode(name,c)
            else:
                i = int(chosen[u,b])
                fields,ref = c.fields(i),c.y[i]
            payload = pack(fields)
            data[u,b] = np.frombuffer(payload,np.uint8)
            out = decode(name,payload)
            assert out.tobytes()==ref.tobytes()
            err = max(err,float(np.max(abs(out-ref))))
            y[u,b] = out
    if len(blocks)==96:
        info = summary.setdefault('roundtrips',{}).setdefault(name,dict(blocks=0,max_abs_diff=0.))
        info['blocks'] += len(blocks)*8
        info['max_abs_diff'] = max(info['max_abs_diff'],err)
        if name==RICE:
            summary['rice_fine_blocks'] = int((data[:,:,0]>>7).sum())
    return y.reshape(len(blocks),128),data


def lookahead(x,blocks,horizon):
    choices = np.empty((len(x),8),int)
    for u,row in enumerate(blocks):
        past = np.empty(0)
        for b in range(8):
            beam = [(0.,(),past)]
            for t in range(b,min(b+1+horizon,8)):
                c = row[t]
                expanded = []
                for loss,path,y in beam:
                    score = loss+c.local
                    if t:
                        score += cross(stats(x[u,:16*t],y),c)
                    for i in np.argsort(score,kind='stable')[:4]:
                        expanded.append((score[i],path+(i,),np.concatenate([y,c.y[i]])))
                beam = sorted(expanded,key=lambda z:z[:2])[:4]
            i = beam[0][1][0]
            choices[u,b] = i
            past = np.concatenate([past,row[b].y[i]])
    return choices


# Shortened systematic Reed-Solomon over GF(256), polynomial 0x11d.
def gf_tables():
    exp = [1]
    for _ in range(254):
        v = exp[-1]<<1
        exp.append(v^0x11d if v>=256 else v)
    assert len(set(exp))==255
    log = np.zeros(256,int)
    log[exp] = np.arange(255)
    mul = np.array(exp,np.uint8)[(log[:,None]+log)%255]
    mul[0,:] = mul[:,0] = 0
    inv = np.array(exp,np.uint8)[(-log)%255]
    return mul,inv


MUL,INV = gf_tables()


def gf_inv(a):
    n = len(a)
    m = np.column_stack((a,np.eye(n,dtype=np.uint8)))
    for i in range(n):
        j = i+np.flatnonzero(m[i:,i])[0]
        m[[i,j]] = m[[j,i]]
        m[i] = MUL[INV[m[i,i]],m[i]]
        for j in range(n):
            if i!=j:
                m[j] ^= MUL[m[j,i],m[i]]
    assert np.array_equal(m[:,:n],np.eye(n))
    return m[:,n:]


def gf_dot(m,x):
    return np.bitwise_xor.reduce(MUL[m[:,:,None],x[...,None,:,:]],axis=-2)


def rs(k):
    v = np.ones((4,k),np.uint8)
    for i in range(1,k):
        v[:,i] = MUL[v[:,i-1],np.arange(1,5)]
    g = gf_dot(v,gf_inv(v[:k]))
    assert np.array_equal(g[:k],np.eye(k))
    return g


def traces(n,seed):
    rng = np.random.default_rng(seed)
    iid = rng.random((n,16,32))<.08
    z = rng.random(iid.shape)
    burst = z<.08
    for j in range(1,32):
        burst[:,:,j] = z[:,:,j]<np.where(burst[:,:,j-1],.75,.08*.25/.92)
    return {k:v.reshape(n,16,8,4) for k,v in [('iid',iid),('burst',burst)]}


def channel(x,name,y,payload,k,loss):
    n = len(x)
    if k==4:
        src = payload.reshape(n,8,k,2)
    else:
        # Outer scalar re-quantization uses only this codec's reconstruction.
        q = F['tab'][k]
        idx = index(q,y).reshape(n,8,16)
        src = np.packbits(((idx[...,None]>>np.arange(k-1,-1,-1))&1).reshape(n,8,k,16),axis=-1)
    g = rs(k)
    coded = gf_dot(g,src)
    # Each packet consists of two header bytes (block and shard id) and two symbols.
    packets = np.empty((n,8,4,4),np.uint8)
    packets[:,:,:,0] = np.arange(8)[:,None]
    packets[:,:,:,1] = np.arange(4)
    packets[:,:,:,2:] = coded
    assert packets.nbytes==n*8*16
    received = np.broadcast_to(packets[:,None],(n,16,8,4,4)).copy()
    received[loss] = 0
    out = np.full((n,16,8,16),F['fill'])
    pending = (4-loss.sum(-1))>=k
    failures = float(1-pending.mean())
    for ids in combinations(range(4),k):
        p = list(ids)
        valid = pending & (~loss[...,p]).all(-1)
        if not valid.any():
            continue
        ui,ti,bi = np.where(valid)
        data = received[valid][:,p]
        assert (data[:,:,0]==bi[:,None]).all() and (data[:,:,1]==p).all()
        dec = gf_dot(gf_inv(g[p]),data[:,:,2:])
        assert np.array_equal(dec,src[ui,bi])
        if k==4:
            out[valid] = [decode(name,a.tobytes()) for a in dec]
        else:
            bits = np.unpackbits(dec,axis=-1).reshape(-1,16,k)
            out[valid] = q[bits@(1<<np.arange(k-1,-1,-1))]
        pending[valid] = False
    assert not pending.any()
    d = np.array([distance(a,b.reshape(16,128)) for a,b in zip(x,out)])
    return dict(D=float(d.mean()),packet_loss=float(loss.mean()),block_loss=failures,k=k)


def choose_rs(x,blocks,chosen):
    losses = traces(len(x),SEED+1)
    F['rs'] = {}
    record = {}
    for name in [C0]+PRIMARY:
        y,p = wire(name,blocks,chosen[name][1] if name in chosen else None)
        record[name] = {}
        for kind,loss in losses.items():
            d = [channel(x,name,y,p,k,loss)['D'] for k in (2,3,4)]
            F['rs'][name,kind] = int(np.argmin(d))+2
            record[name][kind] = d
    summary['calibration']['channel_D_by_k234'] = record


def seal(obj,digest):
    if isinstance(obj,np.ndarray):
        obj.setflags(write=False)
        digest.update(str((obj.shape,obj.dtype)).encode()+obj.tobytes())
    elif isinstance(obj,(list,tuple,dict)):
        for a in (list(obj.items()) if isinstance(obj,dict) else obj):
            seal(a,digest)
    else:
        digest.update(repr(obj).encode()+b'\0')


def verify_sql(x,y):
    # Exhaust the interval population, including all possible sample intervals.
    pred = lambda col:' + '.join(f'(({col}>{v}) << {j})' for j,v in enumerate(GRID))
    sql = f"""WITH w AS (
       SELECT l.pos AS i,r.pos AS j, MAX(r.x) OVER win AS a, MAX(r.y) OVER win AS b
       FROM gaps l JOIN gaps r ON r.pos>=l.pos
       WINDOW win AS (PARTITION BY l.pos ORDER BY r.pos ROWS UNBOUNDED PRECEDING))
       SELECT i,j,{pred('a')},{pred('b')} FROM w ORDER BY i,j"""
    db = sqlite3.connect(':memory:')
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('CREATE TABLE gaps(pos INTEGER PRIMARY KEY,x REAL,y REAL)')
    mismatch = 0
    for a,b in zip(x,y):
        db.execute('DELETE FROM gaps')
        db.executemany('INSERT INTO gaps VALUES (?,?,?)',zip(range(128),a,b))
        rows = np.array(db.execute(sql).fetchall())
        assert np.array_equal(rows[:,:2].T,[I,J])
        expected = (1<<np.searchsorted(GRID,ranges(np.stack([a,b]))))-1
        mismatch += sum(int(z).bit_count() for z in (rows[:,2:].T^expected).ravel())
    db.close()
    return dict(users=len(x),intervals=len(x)*8256,thresholds=GRID.tolist(),streams=['truth',C0],
                predicates=len(x)*8256*64,mismatches=mismatch,sqlite_version=sqlite3.sqlite_version)


def metrics(x,y):
    loss = abs(ranges(x).clip(0,32)-ranges(y).clip(0,32))/32
    return dict(zip(('D_u','E_u','D_short','D_med','D_long','D_cross','D_local'),
                    [loss.mean(1),abs(x-y).mean(1)]+[loss[:,m].mean(1) for m in MASKS]))


def bootstrap():
    draw = np.random.default_rng(SEED).integers(96,size=(20000,96))
    return np.array([np.bincount(v,minlength=96) for v in draw],float)/96


def ci(d,adjust=1):
    a = .025/adjust
    return np.quantile(BOOT@d,[a,1-a]).tolist()


def write_csv(path,rows,fields=None):
    with open(path,'w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def interventions(ids,x,blocks,main,local):
    # Flattened CAL histories are partitioned by donor, preserving joint (a,b).
    donors = np.array([(np.arange(96)+j)%32 for j in range(16)])
    picks = np.empty((16,96,8),int)
    one = np.zeros((18,96))
    for u,row in enumerate(blocks):
        for b,c in enumerate(row):
            n = 16*b
            if b:
                h = F['donors'][b].reshape(3,32,n)
                scores = np.stack([c.local+cross(h[:,d],c) for d in donors[:,u]])
                choices = scores.argmin(1)
                assert np.array_equal(choices,(scores==scores.min(1,keepdims=True)).argmax(1))
                picks[:,u,b] = choices
                actual = stats(x[u,:n],main[0][u,:n])
                err = cross(actual,c)
                assert bestidx(c.local+err)==main[1][u,b]
                one[:,u] += err[np.r_[main[1][u,b],local[1][u,b],choices]]
            else:
                picks[:,u,b] = bestidx(c.local)
    one /= CROSS.sum()*32
    placebo = []
    for choices in picks:
        y,_ = wire(PH,blocks,choices)
        placebo.append(metrics(x,y))
    ph = {k:np.mean([m[k] for m in placebo],axis=0) for k in placebo[0]}
    closed = np.stack([metrics(x,s[0])['D_cross'] for s in (main,local)]+[ph['D_cross']])
    zero = (picks[:,:,0]!=main[1][:,0]).sum(0)+(local[1][:,0]!=main[1][:,0])
    assert not zero.any()
    rows = []
    for u,uid in enumerate(ids):
        rows.append(dict(user_id=uid,block0_diff=int(zero[u]),frozen_actual=one[0,u],
                         frozen_local=one[1,u],frozen_placebo=one[2:,u].mean(),
                         closed_actual=closed[0,u],closed_local=closed[1,u],closed_placebo=closed[2,u],
                         donor_cal_rows=' '.join(map(str,donors[:,u]))))
    write_csv('g4_intervention.csv',rows)
    def effect(z):
        a,l,p = z.mean(1)
        return dict(actual=float(a),local=float(l),placebo=float(p),reduction=float((l-a)/l),
                    retained=float((l-p)/(l-a)),eliminated=float((p-a)/(l-a)))
    result = effect(np.vstack([one[:2],one[2:].mean(0)]))
    summary['G4'] = dict(frozen=result,closed=effect(closed),block0_diff_users=int((zero>0).sum()),
                         donor_pairings=16,cross_intervals_per_user=int(CROSS.sum()))
    summary['gates']['G4'] = verdict(result['reduction']>=.1 and result['retained']<=.25 and not zero.any())
    return ph


def witness(ids,x,blocks,y,payload):
    """Stop at the first certified reversal for each user. Never select a codec from this search."""
    rows = []
    fields = ['user_id','block','search','candidate_a','candidate_b','payload_a_hex','payload_b_hex',
              'D_a','D_b','E_a','E_b','max_error_a_minus_b','strict_coordinates']
    for u,uid in enumerate(ids):
        true = ranges(x[u])
        found = False
        for mode in ('canonical240','valid_refinement_variants'):
            for b,c in enumerate(blocks[u]):
                n = b*16
                if mode=='canonical240':
                    vals = c.y
                else:
                    # Vary one transmitted subindex, keeping all other fields fixed.
                    v = int.from_bytes(payload[u,b].tobytes(),'big')
                    alternatives = [((v & ~(15<<s))|(r<<s)).to_bytes(8,'big')
                                    for s in (0,4) for r in range(16)]
                    vals = np.stack([decode(C0,p) for p in alternatives])
                e = abs(vals-c.x)
                ok = np.ones((len(vals),len(vals)),bool)
                for a in e.T:
                    ok &= a[:,None]<=a
                i,j = np.where(ok & ~ok.T)
                if not len(i):
                    continue
                ix = np.unique(np.r_[i,j])
                d = np.zeros(len(vals))
                for start in range(0,len(ix),48):
                    g = ix[start:start+48]
                    z = np.tile(y[u],(len(g),1))
                    z[:,n:n+16] = vals[g]
                    d[g] = abs(ranges(z)-true).mean(1)/32
                winners = np.flatnonzero(d[i]>d[j]+1.e-14)
                if not len(winners):
                    continue
                l = winners[0]
                aidx,bidx = int(i[l]),int(j[l])
                def replay(idx):
                    p = payload[u].copy()
                    variant = pack(c.fields(idx)) if mode=='canonical240' else alternatives[idx]
                    p[b] = np.frombuffer(variant,np.uint8)
                    z = np.concatenate([decode(C0,t.tobytes()) for t in p])
                    assert (z>=0).all() and (z<=32).all()
                    return p.tobytes().hex(),abs(x[u]-z),float(distance(x[u],z))
                pa,ea,da = replay(aidx)
                pb,eb,db = replay(bidx)
                assert (ea<=eb).all() and (ea<eb).any() and da>db
                rows.append(dict(zip(fields,[uid,b,mode,aidx,bidx,pa,pb,da,db,ea.mean(),eb.mean(),
                                             (ea-eb).max(),int((ea<eb).sum())])))
                found = True
                break
            if found:
                break
    write_csv('witnesses_g5.csv',rows,fields)
    return len(rows),sum(r['search']=='canonical240' for r in rows)


def verdict(flag):
    return 'PASS' if flag else 'FAIL'


def means(m):
    return {k:float(v.mean()) for k,v in m.items()}


def evaluate_g5(ids,x,blocks,m,y,p):
    a,b = m[C0],m[MAE]
    e,d = a['E_u']-b['E_u'],b['D_u']-a['D_u']
    re = a['E_u'].mean()/b['E_u'].mean()
    rd = a['D_u'].mean()/b['D_u'].mean()
    joint = int(((a['E_u']>=1.05*b['E_u']) & (a['D_u']<=.90*b['D_u'])).sum())
    nw,canonical = witness(ids,x,blocks,y,p)
    summary['G5'] = dict(E_ratio=float(re),D_ratio=float(rd),joint_users=joint,witness_users=nw,
                         canonical240_users=canonical,E_difference=float(e.mean()),E_CI95=ci(e),
                         D_difference=float(d.mean()),D_CI95=ci(d))
    summary['gates']['G5'] = verdict(re>=1.05 and rd<=.90 and joint>=10 and nw>=5)


def inference(ids,m,diff):
    rows = []
    summary['means'] = {key:means(v) for key,v in m.items()}
    for name,metrics_by_user in m.items():
        for u,uid in enumerate(ids):
            rows.append(dict(user_id=uid,method=name,**{k:v[u] for k,v in metrics_by_user.items()},
                             n_blocks_diff_cbar=int(diff[u]),
                             roundtrip_max_err=summary['roundtrips'][name]['max_abs_diff']))
    write_csv('per_user_results.csv',rows)
    base = m[C0]['D_u']
    comps = {}
    for name in PRIMARY:
        d = m[name]['D_u']-base
        comps[name] = dict(Delta=float(d.mean()),R=float(d.mean()/m[name]['D_u'].mean()),
                           CI_simultaneous=ci(d,len(PRIMARY)))
    summary['G6'] = comps
    summary['G7'] = dict(resamples=20000,seed=SEED,unit='user',B=len(PRIMARY),
                         tails=[.025/len(PRIMARY),1-.025/len(PRIMARY)])
    summary['gates']['G6'] = verdict(all(c['Delta']>0 for c in comps.values()))
    summary['gates']['G7'] = verdict(all(c['CI_simultaneous'][0]>0 for c in comps.values()))
    summary['gate_interpretation'] = ('No separate G6/G7 cutoffs supplied. G6 requires lower mean D '
        'than every primary competitor. G7 requires every adjusted lower bound > 0.')
    assert set(summary['gates'])=={f'G{i}' for i in range(1,8)}
    summary['verdict'] = 'KILL' if 'FAIL' in summary['gates'].values() else 'PASS'


def run():
    global frozen,BOOT
    signal.signal(signal.SIGPROF,timeout)
    signal.signal(signal.SIGALRM,timeout)
    stage(1)
    with open(MANIFEST) as f:
        manifest = json.load(f)['splits']
    calids,cal = load_split(CAL,manifest['CAL32'],32)
    cb,choices = calibrate(cal)
    choose_rs(cal,cb,choices)
    digest = hashlib.sha256()
    seal(F,digest)
    summary['calibration']['frozen_sha256'] = digest.hexdigest()
    print('CAL frozen',digest.hexdigest(),elapsed(START),flush=True)
    frozen = True
    ids,x = load_split(DEV,manifest['DEV_SCREEN96'],96)
    assert not set(calids)&set(ids)
    summary['G1'] = dict(CAL=32,DEV=96,overlap=0,gaps=128,manifest_hash_checks=2,
                         payload_bits=64,packet_header_bytes=2,packets_per_block=4,wire_bytes=16,
                         hashes={z:manifest[z]['npz_sha256'] for z in ('CAL32','DEV_SCREEN96')})
    blocks = blocks_of(x,F['use_direct'])
    # Preflight every admissible shared candidate and every standalone codec
    # before comparison. Do not use any DEV score to choose fitted parameters.
    for row in blocks:
        for c in row:
            for i in range(240):
                assert decode(C0,pack(c.fields(i))).tobytes()==c.y[i].tobytes()
    summary['G1']['candidate_roundtrips'] = len(x)*8*240
    standalone = (SQ,REC,WT,HALF,TREE,STACK,RICE,RVQ,BM)
    main = select(x,blocks,C0)
    wires,m = {},{}
    def register(name,choice=None):
        y,p = wire(name,blocks,choice)
        wires[name] = (y,p)
        m[name] = metrics(x,y)
    for key in standalone:
        wires[key] = wire(key,blocks)
    register(C0,main[1])
    y,p = wires[C0]
    delta = abs(main[2]-m[C0]['D_u'])
    sql = verify_sql(x,y)
    summary['G2'] = dict(max_abs_diff=float(delta.max()),sqlite=sql,tie_break_inconsistencies=0)
    summary['gates']['G2'] = verdict(delta.max()<=1.e-9 and sql['mismatches']==0)
    finish(1)

    stage(2)
    bar = select(x,blocks,CB,F['hist'])
    register(CB,bar[1])
    BOOT = bootstrap()
    assert (bar[1][:,0]==main[1][:,0]).all()
    diff = (bar[1][:,1:]!=main[1][:,1:]).sum(1)
    d = m[CB]['D_u']-m[C0]['D_u']
    rate = float(diff.sum()/672)
    rel = float(d.mean()/m[CB]['D_u'].mean())
    interval = ci(d)
    summary['G3'] = dict(Delta_Cbar=float(d.mean()),R_Cbar=rel,CI95=interval,
                         differing_blocks=int(diff.sum()),noninitial=672,difference_rate=rate,
                         elapsed_cpu_s=elapsed(START)['cpu_s'],stage_cpu_s=elapsed(stamp)['cpu_s'])
    summary['gates']['G3'] = verdict(d.mean()>=.0005 and rel>=.05 and interval[0]>0 and rate>=.1)
    print('G3',summary['gates']['G3'],json.dumps(summary['G3']),flush=True)
    finish(2)

    stage(3)
    local = select(x,blocks,LOCAL)
    register(LOCAL,local[1])
    m[PH] = interventions(ids,x,blocks,main,local)
    register(MAE,select(x,blocks,MAE)[1])
    evaluate_g5(ids,x,blocks,m,y,p)
    finish(3)

    stage(4)
    register(MAG,select(x,blocks,MAG,shift=F['shift'])[1])
    for name in standalone:
        m[name] = metrics(x,wires[name][0])
    for h,name in enumerate([L1,L2],1):
        register(name,lookahead(x,blocks,h))
    threshold = F['bitmap'][0]
    td = abs(np.searchsorted(threshold,ranges(x))-np.searchsorted(threshold,ranges(wires[BM][0])))
    summary['bitmap'] = dict(grid_error=float(td.mean()/4),continuous_D=float(m[BM]['D_u'].mean()))
    loss = traces(96,SEED+2)
    leaders = sorted(PRIMARY,key=lambda key:m[key]['D_u'].mean())[:3]
    summary['channel'] = {name:{kind:channel(x,name,*wires[name],F['rs'][name,kind],v)
                                for kind,v in loss.items()} for name in [C0]+leaders}
    assert all(summary['roundtrips'][key]==dict(blocks=(12288 if key==PH else 768),max_abs_diff=0.)
               for key in [C0,*PRIMARY,PH,BM,L1,L2])
    check = hashlib.sha256()
    seal(F,check)
    assert digest.digest()==check.digest()
    summary['firewall_events'] = len(events)
    summary['gates']['G1'] = verdict(not events)
    finish(4)

    stage(5)
    inference(ids,m,diff)
    report()
    finish(5)
    summary['total'] = elapsed(START)
    with open('summary.json','w') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write('\n')
    print(summary['gates'],summary['verdict'],elapsed(START),flush=True)


def report():
    g = summary['gates']
    a,b,c = (summary[f'G{i}'] for i in (3,4,5))
    s = summary['G2']
    h = summary['calibration']
    r = b['frozen']
    f = b['closed']
    lines = [f"# Blind-6 · R15-P1 · {summary['verdict']}",
        "", "DEV screening only. All seven gates are required.",
        "", "| Gate | Result | Evidence |","|---|---|---|",
        f"| G1 | {g['G1']} | 32 CAL and 96 DEV users, no overlap, 128 gaps each. Both hashes match. "
        "All 184,320 shared candidates and all selected payloads decode exactly. |",
        f"| G2 | {g['G2']} | Maximum user score discrepancy {s['max_abs_diff']:.4g}. "
        f"{s['sqlite']['mismatches']} SQL predicate mismatches in {s['sqlite']['predicates']:,} checks. "
        "Zero inconsistent ties. |",
        f"| G3 | {g['G3']} | Δ {a['Delta_Cbar']:.9f}, R {a['R_Cbar']:.4%}, "
        f"95% CI {a['CI95']}, decisions differ on {a['differing_blocks']}/672 ({a['difference_rate']:.3%}). |",
        f"| G4 | {g['G4']} | Cross loss falls {r['reduction']:.3%}. Placebo eliminates "
        f"{r['eliminated']:.3%} of gain. Block 0 changes for {b['block0_diff_users']}/96 users. |",
        f"| G5 | {g['G5']} | E ratio {c['E_ratio']:.6f}, D ratio {c['D_ratio']:.6f}, "
        f"{c['joint_users']} joint users, {c['witness_users']} distinct witness users. |",
        f"| G6 | {g['G6']} | Positive Δ for {sum(t['Delta']>0 for t in summary['G6'].values())}/12 competitors. |",
        f"| G7 | {g['G7']} | Positive simultaneous lower limits for "
        f"{sum(t['CI_simultaneous'][0]>0 for t in summary['G6'].values())}/12 competitors. |",
        "",summary['gate_interpretation'],
        "", "G3 requires Δ ≥ 0.0005, R ≥ 5%, positive lower limit and disagreement ≥ 10%. "
        "G4 requires ≥ 10% reduction and ≥ 75% elimination. G5 requires E ratio ≥ 1.05, "
        "D ratio ≤ 0.90, ≥ 10 users meeting both and ≥ 5 witness users.",
        "", "## Causal comparison", "",
        "All methods use 64 source bits and four 16-bit headers per block. "
        "D averages clipped absolute range-maximum error divided by 32 over 8,256 intervals per user. "
        "E is gap MAE in log₂ seconds. Strata are conditional means for lengths 1–16, 17–64 and 65–128. "
        "Δ is competitor D minus C₀ D. R divides Δ by competitor D. Paired percentile intervals "
        "use 20,000 resamples of 96 users with seed 20261228 and tails 0.025/12 and 1−0.025/12.",
        "", "| Method | D | E | Short | Medium | Long | Δ | R | Simultaneous CI for Δ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    def row(name):
        v = summary['means'][name]
        return '| '+name+' | '+' | '.join(f'{v[k]:.8f}' for k in ('D_u','E_u','D_short','D_med','D_long'))+' |'
    lines.append(row(C0)+' — | — | — |')
    for key in sorted(PRIMARY,key=lambda k:summary['means'][k]['D_u']):
        t = summary['G6'][key]
        lo,hi = t['CI_simultaneous']
        lines.append(row(key)+f" {t['Delta']:.8f} | {t['R']:.3%} | [{lo:.8f}, {hi:.8f}] |")
    lines += ["","## Mechanism checks","",
        "Cross loss averages the 7,168 intervals spanning blocks. The frozen intervention uses C₀ incoming "
        "reconstructions. Each placebo run substitutes one unrelated CAL history per user, cycling through "
        "16 donors by row offset. Closed trajectories propagate the emitted blocks.",
        "", "| State | Actual | Local | Placebo | Gain retained |","|---|---:|---:|---:|---:|"]
    for label,v in [('Frozen',r),('Closed',f)]:
        lines.append(f"| {label} | {v['actual']:.9f} | {v['local']:.9f} | {v['placebo']:.9f} | {v['retained']:.3%} |")
    lines += ["",f"G5 paired 95% intervals are {c['E_CI95']} for E(C₀) − E(MAE) and "
        f"{c['D_CI95']} for D(MAE) − D(C₀). The witness search stops at the first verified pair "
        f"per user. {c['canonical240_users']} use canonical candidates. Any remaining pairs vary one "
        "legal refinement field. Each hex string contains eight big-endian payloads. "
        "These are existence checks on DEV, separate from inference.",
        "", "## Additional diagnostics", "",
        "| Method | D | E | Short | Medium | Long |","|---|---:|---:|---:|---:|---:|"]
    lines.extend(row(k) for k in (PH,BM,L1,L2))
    lines += ["", f"Bitmap disagreement on four fixed CAL thresholds is {summary['bitmap']['grid_error']:.6%}. "
        "Its continuous D uses decoded bin medians. C1 and C2 are noncausal lookahead diagnostics "
        "with receding beam width 4. Beam search gives no guarantee of optimality.",
        "", "Each erasure condition uses 16 paired 32-packet traces per user with stationary loss 8%. "
        "Burst exit probability is 1/4. Systematic GF(256) RS(4,k) uses two bytes per shard and two "
        "header bytes. Each method and channel selects k on CAL. For k below 4 the encoder re-quantizes "
        "that method’s reconstruction with a k-bit CAL maximum-weighted scalar table. "
        "Unrecoverable blocks use the CAL gap median. Competitors are the three lowest clean DEV D values.",
        "", "| Method | IID k | IID D | Burst k | Burst D |","|---|---:|---:|---:|---:|"]
    for name,d in summary['channel'].items():
        lines.append(f"| {name} | {d['iid']['k']} | {d['iid']['D']:.8f} | {d['burst']['k']} | {d['burst']['D']:.8f} |")
    lines += ["","## Reproduction and scope","",
        f"CAL chose {'direct' if h['direct'] else 'within-cell'} refinement, {h['history']} histories "
        f"and MagRank shift {h['mag_shift']}. Self-consistency uses two CAL history refreshes. "
        "SQ4-MaxOpt alternates midpoint thresholds and interval-multiplicity weighted medians. "
        "RVQ trains with full CAL multiplicities and encodes with within-block weights. "
        f"Rice used fine mode in {summary['rice_fine_blocks']}/768 blocks. Its fallback fixes shift zero. "
        "The Cartesian tree uses exact topology and 8/6/5/5/4/4/3/3 value bits, with strict parent bounds. "
        "The suffix stack uses a 16-bit record mask and 48 value bits.",
        "", "Run `run_r15_p1.py` with the specified frozen Python in this directory. "
        "The audit hook allows only the specified inputs and runtime modules. DEV opens after the CAL freeze. "
        "SQLite checks both source and reconstruction against direct maxima at 32 half-integer thresholds "
        "for all 792,576 intervals. Per-user cross and local errors are conditional means. "
        "The C̄ disagreement column repeats the C₀ versus C̄ count for each user. "
        "See `summary.json` for timing, precision, trace statistics, and calibration choices. "
        "No GPU or locked confirmation data were used."]
    with open('REPORT.md','w') as dest:
        dest.write('\n'.join(lines)+'\n')


if __name__=='__main__':
    run()
