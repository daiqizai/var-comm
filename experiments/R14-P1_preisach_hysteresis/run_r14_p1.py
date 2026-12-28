import sys


def firewall(event, args):
    for a in args:
        if isinstance(a, (str, bytes)):
            s = (a.decode(errors='ignore') if isinstance(a, bytes) else a).lower().replace('\\', '/')
            if 'confirm' in s or 'locked' in s or 'uci har dataset/test' in s:
                if event.startswith(('os.', 'pathlib.', 'shutil.', 'glob.', 'subprocess.')) or event == 'open':
                    raise PermissionError('forbidden path')


sys.addaudithook(firewall)
import time
WALL_START = time.perf_counter()
START_EPOCH = time.time()
import os
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT.parents[1] / 'rounds/R14/manifests/wisdm_r14_manifest.json'

# CPython stat and lstat do not emit audit events.
def guarded(fn):
    def check(path, *args, **kwargs):
        if not isinstance(path, int):
            firewall('os.stat', (os.fspath(path),))
        return fn(path, *args, **kwargs)
    return check


os.stat, os.lstat = guarded(os.stat), guarded(os.lstat)
assert Path.cwd() == ROOT
sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES='1', TMPDIR=str(ROOT), HOME=str(ROOT),
                  CUDA_CACHE_PATH=str(ROOT / '.cache/cuda'), XDG_CACHE_HOME=str(ROOT / '.cache'),
                  TRITON_CACHE_DIR=str(ROOT / '.cache/triton'), CUBLAS_WORKSPACE_CONFIG=':4096:8',
                  OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import hashlib
import time
import math
import csv
import itertools
import numpy as np

clock = time.perf_counter
sha = lambda b: hashlib.sha256(b).hexdigest()
splits = ['TRAIN', 'CAL', 'PROSPECTIVE_DEV']
manifest = json.loads(MANIFEST.read_text())
assert manifest['dataset_id'] == 'UCI-WISDM-PHONE-ACCEL-R14'
assert [manifest['splits'][s] for s in splits] == [list(range(a,b)) for a,b in
                                                  [(1600,1624),(1624,1633),(1633,1651)]]
lo, hi = np.triu_indices(32, 1)
N = 2048 * len(lo)


def save(file, obj):
    with open(file, 'w') as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=lambda v: v.tolist())
        f.write('\n')


def table(file, rows):
    with open(file, 'w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def extract(subject):
    meta = manifest['subjects'][str(subject)]
    path = meta['path']
    firewall('open', (path,))
    assert path.endswith(f'/wisdm-dataset/raw/phone/accel/data_{subject}_accel_phone.txt')
    data = Path(path).read_bytes()
    assert sha(data) == meta['sha256']
    runs = {'A': [], 'B': []}
    for line, record in enumerate(data.splitlines(), 1):
        p = record.strip().rstrip(b';').split(b',')
        if len(p) < 2 or p[1] not in (b'A', b'B'):
            continue
        assert int(p[0]) == subject
        try:
            t = int(p[2])
            x,y,z = map(float,p[3:])
            v = math.sqrt(x*x+y*y+z*z)
            if math.isfinite(v):
                runs[p[1].decode()].append((line,t,v))
        except (ValueError, IndexError):
            continue
    log = dict(subject=subject, split=meta['split'], sha256=meta['sha256'])
    episodes = []
    for a, rows in runs.items():
        best = start = 0
        first = None
        for k,(line,t,v) in enumerate(rows):
            if k and (line != rows[k-1][0]+1 or not 0 < t-rows[k-1][1] <= 75000000):
                start = k
            best = max(best, k-start+1)
            if k-start == 1023 and first is None:
                first = start
                episodes.append([r[2] for r in rows[start:k+1]])
        log[a] = dict(max_run=best, first_index=first, first_line=rows[first][0] if first is not None else None)
    log['eligible'] = len(episodes)==2
    return log, episodes


def load_split(split, audit):
    ids, values = [], []
    for subject in manifest['splits'][split]:
        log, episodes = extract(subject)
        assert log['split'] == split
        audit.append(log)
        if log['eligible']:
            ids.append(subject)
            values.append(episodes)
        else:
            print('excluded', log, flush=True)
    save('eligibility.json',audit)
    print(split, len(ids), flush=True)
    if split == splits[2] and len(ids)<15:
        raise SystemExit('INVALID DEV eligibility')
    return ids, np.asarray(values)


def freeze(train):
    global th
    th = np.quantile(train,np.arange(1,33)/33)
    assert (np.diff(th)>0).all()
    th.flags.writeable=False
    save('thresholds.json',th)
    print('thresholds frozen',sha(th.tobytes()),flush=True)

# All source and codebook samples are checked for threshold equality. Exact
# threshold hits in the operator tests use the two inclusive comparisons.
def ranks(x):
    q = np.searchsorted(th, x)
    assert np.array_equal(q, np.searchsorted(th,x,side='right'))
    return q


def mask(b):
    return int.from_bytes(np.packbits(b, bitorder='little'), 'little')


on = [mask(hi<q) for q in range(33)]
keep = [mask((lo<q)&(hi>=q)) for q in range(33)]
adj = [0]+[mask((lo==q-1)&(hi==q)) for q in range(1,32)]+[0]


def trace(q):
    ys = []
    for ep in q.tolist():
        s = 0
        for a in ep:
            s = on[a] | (s & keep[a])
            ys.append(s)
    return ys


def loss(y,q):
    return sum((a^b).bit_count() for a,b in zip(y,trace(q)))


def binary(v,n):
    assert 0<=v<1<<n
    return format(v, f'0{n}b') if n else ''


def grid(step):
    return np.rint(np.linspace(0,1023,1+math.ceil(1023/step))).astype(int)


def expand(idx, values, interp):
    if interp=='linear':
        return np.array([np.interp(np.arange(1024),idx,row) for row in values])
    return values[:,np.searchsorted((idx[1:]+idx[:-1])/2,np.arange(1024))]


# Inclusive 32-bit integer AC, with E3 pending bits. Decoder zero-extends
# after the termination interval for its fixed-length lookahead.
half, quarter, full = 1<<31, 1<<30, 1<<32


class AC:
    def __init__(self, src=None):
        self.l, self.h, self.pending = 0,full-1,0
        self.out = []
        self.decode = src is not None
        if self.decode:
            self.it = iter(src)
            self.code = int(src[:32].ljust(32,'0'),2)
            for _ in range(32):
                next(self.it,None)

    def emit(self,b):
        self.out.append(str(b)+str(1-b)*self.pending)
        self.pending = 0

    def symbol(self,cdf,a,merge):
        w = self.h-self.l+1
        total = cdf[-1]
        if self.decode:
            import bisect
            a = bisect.bisect_right(cdf, ((self.code-self.l+1)*total-1)//w)-1
        if a == merge+1:
            a -= 1
        self.h = self.l+w*cdf[a+1+(a==merge)]//total-1
        self.l += w*cdf[a]//total
        while True:
            if self.h<half:
                sub = 0
            elif self.l>=half:
                sub = half
            elif self.l>=quarter and self.h<3*quarter:
                sub = quarter
            else:
                break
            if self.decode:
                self.code = 2*(self.code-sub)+int(next(self.it,'0'))
            elif sub==quarter:
                self.pending += 1
            else:
                self.emit(int(sub==half))
            self.l = 2*(self.l-sub)
            self.h = 2*(self.h-sub)+1
        return a

    def finish(self):
        self.pending += 1
        self.emit(int(self.l>=quarter))
        return ''.join(self.out)


def context(order,prev,last):
    if order==1:
        return last
    if order==2:
        return prev*33+last
    return (max(-3,min(3,last-prev))+3)*33+last


# With last rank r, all q<r-1 have an active row and all q>r
# have an inactive column. Exactly one adjacent boundary can merge.
def boundary(last,state):
    return last-1 if last==32 or (last and not state & adj[last]) else last


modes = [(1,33)]+[(s,k) for s in (1,2,3,4,5,6,8,10,12,16)
                  for k in (2,3,4,5,7,9,13,17,33) if (s,k)!=(1,33)]
directs = ['Direct-ExactRank-AC','Direct-RelayEquiv-AC']


class Direct:
    def __init__(self,train,mode,order,equiv):
        step,k = modes[mode]
        self.idx = grid(step)
        self.order, self.mode, self.equiv = order,mode,equiv
        self.words = ((np.arange(k)+.5)*33/k).astype(int).tolist()
        self.merge = {a:i for i,(a,b) in enumerate(zip(self.words,self.words[1:])) if b==a+1}
        self.mapping = np.arange(33)*k//33
        self.header = '0' if not mode else '1'+binary(mode-1,7)
        counts = np.full(({1:33,2:1089,3:231}[order],k),1,np.int64)
        for ep in self.mapping[train[:,:,self.idx]].reshape(-1,len(self.idx)).tolist():
            state = last = 0
            for t,a in enumerate(ep):
                if t>=2:
                    counts[context(order,prev,last),a] += 2
                    if equiv and a==self.merge.get(boundary(last,state),-2)+1:
                        a-=1
                prev,last = last,self.words[a]
                state = (state&keep[last])|on[last]
        self.cdf = np.pad(counts.cumsum(1),((0,0),(1,0))).tolist()

    def run(self,q=None,stream=None):
        enc = stream is None
        if enc:
            data = self.mapping[q[:,self.idx]].tolist()
            head = self.header+''.join(binary(self.words[a],6) for ep in data for a in ep[:2])
            ac = AC()
        else:
            p = len(self.header)
            assert stream[:p]==self.header
            first = [self.words.index(int(stream[i:i+6],2)) for i in range(p,p+24,6)]
            data = [first[i:i+2]+[0]*(len(self.idx)-2) for i in (0,2)]
            ac = AC(stream[p+24:])
        out = []
        for ep in data:
            last = state = 0
            row = []
            for t,a in enumerate(ep):
                if t>=2:
                    m = self.merge.get(boundary(last,state),-2) if self.equiv else -2
                    a = ac.symbol(self.cdf[context(self.order,prev,last)],a,m)
                prev,last = last,self.words[a]
                row.append(last)
                state = (state&keep[last])|on[last]
            out.append(row)
        return head+ac.finish() if enc else np.array(out)


def rice_pack(x,step,delta,k):
    u = np.rint(x[:,grid(step)]/delta).astype(int)
    d = np.diff(u,axis=1,prepend=0).ravel()
    z = np.where(d<0,-2*d-1,2*d)
    n = int((z>>k).sum()+z.size*(1+k))
    if n+9>3072:
        return None
    return ''.join('0'*(v>>k)+'1'+binary(v% (1<<k),k) for v in z.tolist())


rice_modes = list(itertools.product((1,2,3,4,5,6,8,10,12,16),
                                    (.5,1.,1.5,2.,3.,4.,6.,8.,10.,12.),range(5)))


def rice_decode(bits,interp):
    step,delta,k = rice_modes[int(bits[:9],2)]
    idx = grid(step)
    p = 9
    d = []
    for _ in range(2*len(idx)):
        j = bits.index('1',p)
        v = ((j-p)<<k)+int(bits[j+1:j+1+k] or '0',2)
        d.append(v//2 if v%2==0 else -(v+1)//2)
        p = j+1+k
    assert p==len(bits)
    return ranks(expand(idx,np.array(d).reshape(2,-1).cumsum(1)*delta,interp))


def peaks(ep,n):
    import heapq
    queue = []
    knots = [0,1023]

    def push(i,j):
        if j-i<=1:
            return
        diff = np.abs(ep[i+1:j]-np.linspace(ep[i],ep[j],j-i+1)[1:-1])
        a = diff.argmax()
        heapq.heappush(queue,(-diff[a],i,j,i+a+1))
    push(0,1023)
    while len(knots)<n:
        _,i,j,m = heapq.heappop(queue)
        knots.append(m)
        push(i,m)
        push(m,j)
    return knots


def pwl(x,cap,b,top):
    n = (cap//2+20)//(10+b)
    code = ''
    for ep in x:
        idx = sorted(peaks(ep,n))
        v = np.clip(np.rint(ep[idx]*(2**b-1)/top),0,2**b-1).astype(int)
        code += ''.join(binary(i,10) for i in idx[1:-1])+''.join(binary(a,b) for a in v)
    it = iter(code)
    def get(width):
        return int(''.join(next(it) for _ in range(width)),2)
    out = []
    for _ in range(2):
        xx = [0]+[get(10) for _ in range(n-2)]+[1023]
        yy = np.array([get(b) for _ in range(n)])*top/(2**b-1)
        out.append(np.interp(np.arange(1024),xx,yy))
    assert next(it,None) is None
    return code,ranks(np.array(out))

caps = [2048,1024,3072]
rows, audits, timings = [], [], {}
settings = {}
signals = {}


def record(subject,cap,name,q,recon,bits,mode,exact='',perm=''):
    assert len(bits)<=cap and set(bits)<=set('01') and recon.shape==(2,1024)
    dist = [a^b for a,b in zip(trace(q),trace(recon))]
    errors = sum(d.bit_count() for d in dist)
    lg = sum((d&longmask).bit_count() for d in dist)
    rows.append(dict(subject=subject,budget=cap,method=name,permutation=perm,
                     bits=len(bits),mode=mode,exact_bits=exact,
                     fallback=int(exact>cap) if exact!='' else '',errors=errors,
                     disagreement=errors/N,long_errors=lg,short_errors=errors-lg,
                     long_rate=lg/(124*2048),short_rate=(errors-lg)/(372*2048),
                     stream_sha256=sha(bits.encode())))
    signals[f'{subject}/{cap}/{name}/{perm}'] = bits


def classical(train,cal,dev,ids):
    tq, cq, dq = map(ranks,(train,cal,dev))
    cy = [trace(q) for q in cq]
    for equiv,name in enumerate(directs):
        models = [Direct(tq,0,order,equiv) for order in (1,2,3)]
        lengths = [sum(len(m.run(q)) for q in cq) for m in models]
        best = int(np.argmin(lengths))
        models = [models[best]]+[Direct(tq,i,best+1,equiv) for i in range(1,len(modes))]
        def pool(q):
            for m in models:
                bits = m.run(q)
                raw = m.run(stream=bits)
                if m.mode==0:
                    assert loss(trace(q),raw)==0
                    if not equiv:
                        assert np.array_equal(raw,q)
                yield bits,raw,m.idx

        def decode(bits,interp):
            m = models[0 if bits[0]=='0' else 1+int(bits[1:8],2)]
            return np.rint(expand(m.idx,m.run(stream=bits),interp)).astype(int)

        tune = np.zeros((3,2),np.int64)
        for q,y in zip(cq,cy):
            opts = list(pool(q))
            for j,interp in enumerate(('nearest','linear')):
                scores = [(len(b),loss(y,np.rint(expand(idx,r,interp)).astype(int))) for b,r,idx in opts]
                for i,c in enumerate(caps):
                    tune[i,j]+=min(s for n,s in scores if n<=c)
        settings[name] = dict(context_CAL_total_bits=lengths,order=best+1,
                              interpolation_CAL_errors=tune)
        for sid,q in zip(ids,dq):
            opts = list(pool(q))
            y = trace(q)
            for i,cap in enumerate(caps):
                interp = ('nearest','linear')[tune[i].argmin()]
                scores = [(loss(y,np.rint(expand(idx,r,interp)).astype(int)),len(b),k,b)
                          for k,(b,r,idx) in enumerate(opts) if len(b)<=cap]
                _,_,k,b = min(scores)
                if len(opts[0][0])<=cap:
                    k,b = 0,opts[0][0]
                record(sid,cap,name,q,decode(b,interp),b,str(modes[k]),len(opts[0][0]))
        print(name,settings[name],flush=True)
        if all(r['errors']==0 for r in rows if r['method']==name and r['budget']==2048):
            table('per_subject_results.csv',rows)
            raise SystemExit('G2 IMMEDIATE KILL '+name)

    def rice_pool(x):
        # Only the shortest Rice word for a given reconstruction can win.
        best = {}
        for i,(s,d,k) in enumerate(rice_modes):
            payload = rice_pack(x,s,d,k)
            if payload and ((s,d) not in best or len(payload)+9<len(best[s,d])):
                best[s,d] = binary(i,9)+payload
        return list(best.values())

    def select(y,pool,interp):
        results = [(loss(y,rice_decode(b,interp)),len(b),b) for b in pool]
        return [min(t for t in results if t[1]<=cap) for cap in caps]

    cost = np.zeros((3,2),np.int64)
    for x,y in zip(cal,cy):
        pool = rice_pool(x)
        for i,interp in enumerate(('nearest','linear')):
            cost[:,i] += [s for s,_,_ in select(y,pool,interp)]
    settings['DPCM-Rice'] = cost
    top = np.quantile(train,.9995)
    bs = list(range(2,9))
    for i,cap in enumerate(caps):
        errs = [sum(loss(y,pwl(x,cap,b,top)[1]) for x,y in zip(cal,cy)) for b in bs]
        b = bs[np.argmin(errs)]
        settings[f'PWL-Peak/{cap}'] = dict(width=b,top=top,errors=errs)
        for sid,x,q in zip(ids,dev,dq):
            code,r = pwl(x,cap,b,top)
            record(sid,cap,'PWL-Peak',q,r,code,b)
    for sid,x,q in zip(ids,dev,dq):
        pool = rice_pool(x)
        for i,cap in enumerate(caps):
            interp = ('nearest','linear')[cost[i].argmin()]
            bits = select(trace(q),pool,interp)[i][2]
            record(sid,cap,'DPCM-Rice',q,rice_decode(bits,interp),bits,
                   str(rice_modes[int(bits[:9],2)]))


def identity_tests():
    tests = 0
    # Each relay sees one of reset-off, hold, reset-on. Include equality
    # and strict overshoot on both sides, all boundaries, both starts.
    for n in range(1,7):
        seq = np.array(list(itertools.product((-1,0,1,2,3),repeat=n)))
        truth = np.array(list(itertools.product((0,1),repeat=n)),dtype=np.int16)
        for b in range(n+1):
            reset = seq[:,b:]!=1
            active = np.cumprod(~reset,axis=1,dtype=np.int16)
            costs = []
            for start in (0,1):
                state = np.full(len(seq),start,np.int16)
                cost = np.zeros((len(seq),len(truth)),np.int16)
                for t in range(b,n):
                    state = np.where(seq[:,t]>=2,1,np.where(seq[:,t]<=0,0,state))
                    cost += state[:,None]!=truth[:,t]
                costs.append(cost)
            assert np.array_equal(costs[1]-costs[0],active@(1-2*truth[:,b:].T))
            tests+=cost.size
    # Enumerate all two-rank histories and all 33 successor ranks.
    for a,b in itertools.product(range(33),repeat=2):
        s = (on[a]&keep[b])|on[b]
        nexts = [on[q]|(s&keep[q]) for q in range(33)]
        assert len(set(nexts))==32
        assert [i for i in range(32) if nexts[i]==nexts[i+1]]==[boundary(b,s)]
    return tests


def states(q):
    # Independent episode resets. Order is episode, time, relay.
    q = q.reshape(-1,1024)
    out = np.empty((*q.shape,496),bool)
    s = np.zeros((len(q),496),bool)
    for t in range(1024):
        v = q[:,t,None]
        s = (v>hi)|((v>lo)&s)
        out[:,t] = s
    return out


def memory(train):
    global longmask, islong
    y = states(ranks(train))
    nruns = len(y)+np.count_nonzero(y[:,1:]!=y[:,:-1],axis=(0,1))
    hold = len(y)*1024/nruns
    islong = np.zeros(496,bool)
    islong[np.argsort(-hold,kind='stable')[:124]]=True
    longmask=mask(islong)
    save('memory.json',dict(mean_hold_samples=hold,long_indices=np.flatnonzero(islong)))


import torch


def gpu(a,dtype=torch.int32):
    return torch.as_tensor(a,device='cuda',dtype=dtype).contiguous()


def sync():
    torch.cuda.synchronize()
    return clock()


def fit(train,k):
    # Deterministic Lloyd updates. Empty cells split off the worst fits.
    z = train.reshape(-1,8)
    x = gpu(z,torch.float64)
    init = np.random.default_rng(14003+k).choice(len(z),k,replace=False)
    cent = x[init]
    for it in range(35):
        d = (x*x).sum(1,keepdim=True)+(cent*cent).sum(1)-2*(x@cent.T)
        mins,assign = d.min(1)
        if it and torch.equal(assign,prev):
            break
        prev = assign
        # Deterministic grouped reduction on TRAIN in float64.
        a = assign.cpu().numpy()
        count = np.bincount(a,minlength=k)
        new = np.stack([np.bincount(a,v,minlength=k) for v in z.T],1)/np.maximum(count[:,None],1)
        empty = count==0
        if empty.any():
            new[empty] = z[np.argsort(-mins.cpu().numpy(),kind='stable')[:empty.sum()]]
        cent = gpu(new,torch.float64)
    return cent


def local(x,cb):
    a = gpu(x.reshape(-1,8),torch.float64)
    rank_x,rank_cb = ranks(x.reshape(-1,8)),ranks(cb.cpu().numpy())
    def dist(u,v):
        return (u*u).sum(1,keepdim=True)+(v*v).sum(1)-2*(u@v.T)
    mse = dist(a,cb)
    peak = dist(torch.stack([a.amin(1),a.amax(1)],1),
                torch.stack([cb.amin(1),cb.amax(1)],1))
    rank_d = torch.cdist(gpu(rank_x,torch.float32),gpu(rank_cb,torch.float32),p=1)
    def idx(d):
        return d.argmin(1).reshape(-1,128).int()
    return [idx(mse),idx(rank_d)]+[idx(mse+w*peak) for w in (1,4,16)]

def suffix(q,y,l,h):
    # tau is the first forcing sample in the untouched initialized suffix.
    t = torch.arange(1024,device='cuda',dtype=torch.int32)[None,:,None]
    a = q[:,:,None]
    reset = (a>h)|(a<=l)
    last = torch.where(reset,t+1,0).cummax(1).values.long()
    init = torch.nn.functional.pad((a>h).int(),(0,0,1,0)).gather(1,last)
    tau = torch.where(reset,t,1024).flip(1).cummin(1).values.flip(1)
    tau = torch.nn.functional.pad(tau[:,8::8],(0,0,0,1),value=1024)
    prefix = torch.nn.functional.pad((1-2*y).cumsum(1,dtype=torch.int32),(0,0,1,0))
    diff = prefix.gather(1,tau.long())-prefix[:,8::8]
    bad = (init!=y).sum(2,dtype=torch.int32).cumsum(1,dtype=torch.int32)
    base = bad[:,-1:]-bad[:,7::8]-(diff*init[:,7::8]).sum(2,dtype=torch.int32)
    return diff.transpose(0,1).contiguous(),base.T.contiguous()


def shuffle_cost(d,key,gen):
    # Random ordering inside each equal-key run gives a uniform bijection.
    dest = key.argsort(1)
    rand = torch.rand(key.shape,device='cuda',generator=gen,dtype=torch.float64)
    src = (key+rand).argsort(1)
    mapping = torch.empty_like(src).scatter_(1,dest,src)
    perm = d.gather(1,mapping)
    labels = key.gather(1,dest)
    boundary = torch.nn.functional.pad(labels[:,1:]!=labels[:,:-1],(1,1),value=True)
    nz = d!=0
    moved = mapping!=torch.arange(496,device='cuda')
    stats = torch.stack([boundary[:,1:].sum(1),(boundary[:,1:]&boundary[:,:-1]).sum(1),
                         nz.sum(1),(nz&moved).sum(1),(nz&(perm!=d)).sum(1),
                         (key.gather(1,mapping)!=key).sum(1)],1)
    return perm,stats


def sweep(initial,cb,y,width=8,arms=1,generic=False,seed=14003,benchmark=False):
    l,h = gpu(lo),gpu(hi)
    q0 = cb[initial.long()].reshape(-1,1024)
    b,k = len(q0),len(cb)
    q = q0.repeat(arms,1)
    target = y.repeat(arms,1,1)
    n = len(q)
    entry = torch.zeros((n,496),device='cuda',dtype=torch.int32)
    prefix = torch.zeros(n,device='cuda',dtype=torch.int32)
    if not generic:
        diffs,bases = suffix(q0,y,l,h)
    gen = torch.Generator(device='cuda').manual_seed(seed)
    widthbin = (h-l-1)//width
    choices,stats,history = [],[],[]
    for j in range(128):
        yt = target[:,j*8:j*8+8]
        if generic:
            d = alt = c = prefix
        else:
            d = diffs[j].repeat(arms,1)
            c = bases[j].repeat(arms)
            if benchmark:
                alt = d
            else:
                trans = (yt[:,0]!=entry).int()+(yt[:,1:]!=yt[:,:-1]).sum(1,dtype=torch.int32)
                key = widthbin*6+entry*3+trans.clamp_max(2)
                alt,counts = shuffle_cost(d,key,gen)
                stats.append(counts)
        true_score = torch.empty((n,k),device='cuda',dtype=torch.int32)
        alt_score = torch.empty_like(true_score)
        score_kernel(q,target,cb,l,h,entry,prefix,c,d,alt,true_score,alt_score,
                             j,k,generic)
        if arms==1:
            history.append(true_score)
            idx = true_score.argmin(1)
        else:
            idx = torch.cat((true_score[:b].argmin(1),alt_score[b:].argmin(1)))
        choices.append(idx)
        word = cb[idx]
        for t in range(8):
            a = word[:,t,None]
            entry = torch.where(a>h,1,torch.where(a<=l,0,entry))
            prefix += (entry!=yt[:,t]).sum(1,dtype=torch.int32)
    result = torch.stack(choices,1).view(arms,b,128)
    stat = None if generic or benchmark else torch.stack(stats).sum(0).view(arms,b,6)
    return result,stat,torch.stack(history) if history else None,prefix.reshape(arms,b)


def replay_test(init,cb,y,tag):
    # Synchronized wall time including initialization of the suffix cache
    # and a duplicate score output, excluding permutation generation.
    start = sync()
    a,_,ta,pa = sweep(init,cb,y,benchmark=True)
    mid = sync()
    b,_,tb,pb = sweep(init,cb,y,generic=True)
    end = sync()
    diff = int((ta-tb).abs().max())
    assert diff==0 and torch.equal(a,b) and torch.equal(pa,pb)
    assert torch.equal(ta[-1].min(1).values,pa[0])
    timings[tag] = dict(cached_s=mid-start,generic_s=end-mid,ratio=(end-mid)/(mid-start),
                        max_abs_diff=diff,candidates=ta.numel(),subjects=len(y)//2)
    print('replay',tag,timings[tag],flush=True)


# Fuse the per-candidate integer reduction on PyTorch's current CUDA stream.
# No Python development headers or on-disk compiler toolchain required.
import ctypes as ct
kernel_src = b"""
extern "C" __global__ void score(const int *q, const int *y,const int *cb,
 const int *lo,const int *hi,const int *entry,const int *prefix,
 const int *base,const int *d,const int *alt,int *out,int *other,
 int j,int k,int generic){
    int p=blockIdx.x, e=p/k, w=p%k, r=threadIdx.x, off=496*e+r;
    int a=0,b=0;
    if(r<496){
        int l=lo[r],h=hi[r],s=entry[off];
        const int *yt=y+(e*1024+j*8)*496+r;
        #pragma unroll
        for(int i=0;i<8;i++){
            int x=cb[8*w+i];
            s=(x>h)|((x>l)&s);
            a+=s!=yt[i*496];
        }
        if(generic){
            for(int t=j*8+8;t<1024;t++){
                int x=q[e*1024+t];
                s=(x>h)|((x>l)&s);
                a+=s!=y[(e*1024+t)*496+r];
            }
        }else{
            b=a+s*alt[off];
            a+=s*d[off];
        }
    }
    __shared__ int x1[16],x2[16];
    for(int m=16;m;m>>=1){
        a+=__shfl_down_sync(0xffffffff,a,m);
        b+=__shfl_down_sync(0xffffffff,b,m);
    }
    if(!(r%32)){x1[r/32]=a;x2[r/32]=b;}
    __syncthreads();
    if(r<32){
        a=r<16?x1[r]:0;
        b=r<16?x2[r]:0;
        for(int m=8;m;m>>=1){
            a+=__shfl_down_sync(0xffffffff,a,m);
            b+=__shfl_down_sync(0xffffffff,b,m);
        }
        if(!r){
            int c=prefix[e]+(generic?0:base[e]);
            out[p]=a+c;
            if(!generic)other[p]=b+c;
        }
    }
}
"""


def compile_kernel():
    global cu,fn,module
    cu = ct.CDLL('libcuda.so.1')
    rtc = ct.CDLL('libnvrtc.so.12')
    prog,fn,module = ct.c_void_p(),ct.c_void_p(),ct.c_void_p()
    assert rtc.nvrtcCreateProgram(ct.byref(prog),kernel_src,b'score.cu',0,None,None)==0
    arch = 'sm_%d%d'%torch.cuda.get_device_capability()
    opts = (ct.c_char_p*1)(('--gpu-architecture='+arch).encode())
    res = rtc.nvrtcCompileProgram(prog,1,opts)
    size = ct.c_size_t()
    if res:
        rtc.nvrtcGetProgramLogSize(prog,ct.byref(size))
        log = ct.create_string_buffer(size.value)
        rtc.nvrtcGetProgramLog(prog,log)
        raise RuntimeError(log.value)
    assert rtc.nvrtcGetCUBINSize(prog,ct.byref(size))==0
    buf = ct.create_string_buffer(size.value)
    assert rtc.nvrtcGetCUBIN(prog,buf)==0
    assert rtc.nvrtcDestroyProgram(ct.byref(prog))==0
    assert cu.cuModuleLoadData(ct.byref(module),buf)==0
    assert cu.cuModuleGetFunction(ct.byref(fn),module,b'score')==0


def score_kernel(*args):
    tensors = args[:-3]
    assert all(t.is_contiguous() and t.dtype==torch.int32 and t.is_cuda for t in tensors)
    vals = [ct.c_void_p(t.data_ptr()) for t in tensors]+[ct.c_int(v) for v in args[-3:]]
    params = (ct.c_void_p*len(vals))(*(ct.addressof(v) for v in vals))
    stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
    assert cu.cuLaunchKernel(fn,tensors[-1].numel(),1,1,512,1,1,0,stream,params,None)==0


vq_names = ['VQ-Waveform','VQ-ThresholdLocal','VQ-PeakAware']
proposed,control = 'VQ-Preisach','Matched-Permutation'


def ratio_audit(v):
    strata,single,nz,moved,changed,cross = map(int,v)
    assert cross==0 and nz>0
    return dict(strata=strata,singletons=single,singleton_fraction=single/strata,
                nonzero=nz,moved=moved,changed=changed,moved_fraction=moved/nz,
                changed_fraction=changed/nz,cross_stratum=cross)


def calibrate(train,cal):
    configs = {}
    truth = gpu(states(ranks(cal)))
    for cap in caps:
        k = 1<<(cap//256)
        cent = fit(train,k)
        words = ranks(cent.cpu().numpy())
        cb = gpu(words)
        ids = local(cal,cent)
        scores = [int(np.count_nonzero(states(words[v.cpu().numpy()])!=truth.cpu().numpy()))
                  for v in ids]
        peak = int(np.argmin(scores[2:]))+2
        init_scores = []
        for init in ids[:2]:
            _,_,_,end = sweep(init,cb,truth,benchmark=True)
            init_scores.append(int(end.sum()))
        choice = int(np.argmin(init_scores))
        init = ids[choice]
        # Match widths in bins of consecutive threshold-index distances.
        # Prefer fine bins attaining >=60% changed values on CAL.
        trials = {}
        for width in (2,4,8,16):
            _,stat,_,_ = sweep(init,cb,truth,width,arms=4)
            trials[width] = ratio_audit(stat[1:].sum((0,1)).cpu().numpy())
        width = max(trials,key=lambda w:min(.60,trials[w]['changed_fraction']))
        sweep(init[:2],cb,truth[:2],generic=True)
        replay_test(init,cb,truth,'CAL/'+str(cap))
        settings['VQ/'+str(cap)] = dict(centroid_sha256=sha(cent.cpu().numpy().tobytes()),
                                       local_errors=scores,init_errors=init_scores,
                                       peak_weight=[1,4,16][peak-2],init=vq_names[choice],
                                       width_trials=trials,width=width)
        configs[cap] = cent,peak,choice,width
        print('CAL VQ',cap,choice,peak,width,trials[width],flush=True)
    return configs


def vq_eval(dev,ids,configs):
    target = ranks(dev)
    y = gpu(states(target))
    for cap,(cent,peak,choice,width) in configs.items():
        bits = cap//256
        cb = gpu(ranks(cent.cpu().numpy()))
        local_indices = local(dev,cent)
        init = local_indices[choice]
        replay_test(init[:4],cb,y[:4],'DEV2/'+str(cap))
        start = sync()
        code,stat,_,totals = sweep(init,cb,y,width,arms=21)
        timings['matched_s/'+str(cap)] = sync()-start
        def send(name,indices,perm='',expected=None):
            data = indices.cpu().numpy().reshape(len(dev),256)
            book = cb.cpu().numpy()
            for i,(sid,q) in enumerate(zip(ids,target)):
                stream = ''.join(binary(v,bits) for v in data[i])
                dec = [int(stream[j:j+bits],2) for j in range(0,cap,bits)]
                recon = book[dec].reshape(2,1024)
                record(sid,cap,name,q,recon,stream,'fixed',perm=perm)
                if expected is not None:
                    assert int(expected[i])==rows[-1]['errors']
        for name,j in zip(vq_names,[0,1,peak]):
            send(name,local_indices[j])
        for arm in range(21):
            send(control if arm else proposed,code[arm],arm if arm else '',
                 totals[arm].view(-1,2).sum(1).cpu().numpy())
            if arm:
                for sid,v in zip(ids,stat[arm].view(-1,2,6).sum(1).cpu().numpy()):
                    audits.append(dict(subject=sid,budget=cap,permutation=arm,width_bin_size=width,
                                       **ratio_audit(v)))
        print('DEV VQ complete',cap,flush=True)


def intervals(vals,boot):
    return dict(point=float(vals),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)))


def summarize(ids):
    table('per_subject_results.csv',rows)
    table('permutation_audit.csv',audits)
    save('wire_bits.json',signals)
    rng = np.random.default_rng(14003)
    ix = rng.integers(len(ids),size=(10000,len(ids)))
    competitors = directs+['DPCM-Rice','PWL-Peak']+vq_names
    result,rate,memory_rows = {},[],[]
    for cap in caps:
        data = {}
        for name in competitors+[proposed,control]:
            group = [r for r in rows if r['budget']==cap and r['method']==name]
            assert len(group)==len(ids)*(20 if name==control else 1)
            def by_subject(key):
                return np.array([np.mean([r[key] for r in group if r['subject']==i]) for i in ids])
            data[name] = np.stack([by_subject(f) for f in ('disagreement','long_rate','short_rate')])
            item = dict(budget=cap,method=name,n_subjects=len(ids),streams=len(group),
                        mean_bits=by_subject('bits').mean(),max_bits=max(r['bits'] for r in group),
                        mean_bps=by_subject('bits').mean()/2048,
                        disagreement=data[name][0].mean(),long_rate=data[name][1].mean(),
                        short_rate=data[name][2].mean(),zero_subjects=int((data[name][0]==0).sum()),
                        exact_mean_bits='',exact_min_bits='',exact_max_bits='',exact_bps='',fallback_rate='')
            if name in directs:
                ex = by_subject('exact_bits')
                item.update(exact_mean_bits=ex.mean(),exact_min_bits=int(ex.min()),exact_max_bits=int(ex.max()),
                            exact_bps=ex.mean()/2048,fallback_rate=by_subject('fallback').mean())
            rate.append(item)
            for i,sid in enumerate(ids):
                memory_rows.append(dict(budget=cap,subject=sid,method=name,
                                        long_rate=data[name][1,i],short_rate=data[name][2,i]))
        best = min(competitors,key=lambda m:data[m][0].mean())
        p = data[proposed]
        def effect(name):
            b = data[name]
            gain = b-p
            diff = gain[1]-gain[2]
            return dict(relative=intervals(gain[0].mean()/b[0].mean(),
                                          gain[0,ix].mean(1)/b[0,ix].mean(1)),
                        long=intervals(gain[1].mean(),gain[1,ix].mean(1)),
                        short=intervals(gain[2].mean(),gain[2,ix].mean(1)),
                        specificity=intervals(diff.mean(),diff[ix].mean(1)))
        v = [sum(a[key] for a in audits if a['budget']==cap) for key in
             ('strata','singletons','nonzero','moved','changed','cross_stratum')]
        bboot = np.stack([data[name][0,ix].mean(1) for name in competitors]).min(0)
        result[cap] = dict(best=best,vs_best=effect(best),vs_control=effect(control),
                           vs_local=effect(vq_names[1]),audit=ratio_audit(v),
                           reselected_ci=np.quantile(1-p[0,ix].mean(1)/bboot,[.025,.975]))
    table('rate_comparison.csv',rate)
    table('memory_quartile_results.csv',memory_rows)
    primary = result[2048]
    g3 = primary['vs_best']['relative']
    g4 = primary['vs_control']['relative']
    g5 = primary['vs_control']['specificity']
    gates = dict(G1=all(timings[f'CAL/{c}']['max_abs_diff']==0 for c in caps),
                 G2=all(r['zero_subjects']<len(ids) for r in rate if r['budget']==2048 and r['method'] in directs),
                 G3=g3['point']>=.08 and g3['lo']>0,
                 G4=g4['point']>=.05 and g4['lo']>0 and primary['audit']['changed_fraction']>=.50,
                 G5=g5['point']>0 and g5['lo']>0,
                 G6=all(timings[f'{s}/{c}']['max_abs_diff']==0 for s in ['CAL','DEV2'] for c in caps))
    return result,rate,gates


def main():
    import resource
    from datetime import datetime,timezone
    start = WALL_START
    utc = lambda: datetime.now(timezone.utc).isoformat()
    begin = datetime.fromtimestamp(START_EPOCH,timezone.utc).isoformat()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(14003)
    audit = []
    tr,train = load_split('TRAIN',audit)
    freeze(train)
    memory(train)
    ca,cal = load_split('CAL',audit)
    ntests = identity_tests()
    print('identity tests',ntests,flush=True)
    gpu_start = clock()
    assert torch.cuda.device_count()==1
    torch.cuda.init()
    torch.empty(1,device="cuda")  # Bind the primary context before cuModuleLoadData.
    props = torch.cuda.get_device_properties(0)
    print(props,flush=True)
    compile_kernel()
    configs = calibrate(train,cal)
    save('calibration.json',settings)
    ids,dev = load_split('PROSPECTIVE_DEV',audit)
    classical(train,cal,dev,ids)
    save('calibration.json',settings)
    table('per_subject_results.csv',rows)
    vq_eval(dev,ids,configs)
    gpu_end = sync()
    result,rate,gates = summarize(ids)
    elapsed = clock()-start
    cpu = time.process_time()+sum(resource.getrusage(resource.RUSAGE_CHILDREN)[:2])
    ledger = dict(start_utc=begin,end_utc=utc(),wall_s=elapsed,cpu_s=cpu,
                  gpu_reserved_s=gpu_end-gpu_start,device=str(props),gpu_index=1,
                  cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
                  gpu_min=(gpu_end-gpu_start)/60,cpu_min=cpu/60,
                  peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20)
    gates['G7'] = (max(r['bits']-r['budget'] for r in rows)<=0 and ledger['gpu_min']<=45
                   and ledger['cpu_min']<=25 and len(rows)==len(ids)*3*28)
    summary = dict(decision='PASS' if all(gates.values()) else 'KILL',gates=gates,
                   subjects=[tr,ca,ids],exclusions=[r for r in audit if not r['eligible']],
                   identity_tests=ntests,identity_errors=0,forbidden_files=0,
                   manifest_sha256=sha(MANIFEST.read_bytes()),script_sha256=sha(Path(__file__).read_bytes()),
                   torch_version=torch.__version__,python=sys.executable,thresholds=th,
                   boot_seed=14003,resamples=10000,metrics=result,rate_comparison=rate,
                   settings=settings,timings=timings,ledger=ledger)
    save('summary_metrics.json',summary)
    print(summary['decision'],gates,ledger,flush=True)


if __name__=='__main__':
    main()
