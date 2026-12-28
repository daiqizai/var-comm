import numpy as np
from scipy.spatial.distance import cdist
from source import N, LEVEL
from wire import bits,ints,pack,unpack,common,private,shortest,unzip
from allocate import classic, learned

HARD = 'Classical_Adaptive_HardSwitch'
MAX = 'Classical_Adaptive_MaxEnergySwitch'
DP = 'Classical_Adaptive_ExactDP'
ORIG = 'ExactDP_21bit_prereg'
AI = 'Learned_ProductVQ_Adaptive'
FIX = 'Fixed_ConvexHull_LP'
FREE = 'Free_Stage2_Sharing'
ADAPT = [HARD,MAX,DP,ORIG,AI]
MODES = {k:i+1 for i,k in enumerate(ADAPT)}
RATES = np.array([0,2,4,8,16])
PERIOD = np.r_[np.arange(0,N,3),np.arange(1,N,3),np.arange(2,N,3)]
ORDER = [np.arange(2*N),np.r_[np.arange(0,N*2,2),np.arange(1,N*2,2)],
         np.r_[PERIOD*2,PERIOD*2+1]]
GRID = {f'{name}_{k}':(10+15*r+k//32,k,order) for r,(name,order) in
        enumerate(zip(['full','sign','period'],ORDER)) for k in range(0,449,32)}


def fill(raw,known):
    # A missing sign implies missing magnitude.
    q = raw.reshape(-1,2).astype(float)
    m = known.reshape(-1,2)
    assert np.all(m[:,0]>=m[:,1])
    return (2*q[:,0]-1)*m[:,0]*(1+m[:,1]*(q[:,1]-.5)*(2*q[:,0]-1))


def remaining(mask):
    return ORDER[1][~mask[ORDER[1]]]


def refine(mode,a,truth,rx,mask,compress=False):
    ix = remaining(mask)
    raw = pack(truth[ix])
    flag = 0
    if compress and len(raw)>320:
        stream,_ = shortest(raw)
        if len(stream)<=320:
            flag,raw = len(stream),stream
    size,body = private(mode,a,raw[:320],flag)
    if size:
        body = unzip(body[0],body[1:size],(len(ix)+7)//8)
    take = ix[:len(body)*8]
    rx,mask = rx.copy(),mask.copy()
    rx[take] = unpack(body)[:len(take)]
    mask[take] = True
    return fill(rx,mask)


def tiers(mode,plan):
    if mode==4:
        number = 0
        for v in plan.flat:
            number = number*3+int(v)
        return number>>64,(number&((1<<64)-1)).to_bytes(8,'big')
    if mode==5:
        x,y = (plan==4).sum(1)
        return int(x*32+y),pack(bits(plan%4,2))
    return 0,pack(bits(plan,2))


def parse(mode,meta,body):
    if mode==4:
        num = (meta<<64)+int.from_bytes(body[:8],'big')
        p = np.zeros(48,dtype='i')
        for t in range(47,-1,-1):
            num,p[t] = divmod(num,3)
        assert num==0
        return p.reshape(2,24),body[8:]
    p = ints(unpack(body[:12]),2).reshape(2,24)
    if mode==5:
        p[0,:meta//32] = 4
        p[1,:meta%32] = 4
    return p,body[12:]


def positions(mode,h,plan,bitmap):
    mask = np.zeros((2,2*N),bool)
    if mode<=2:
        mask[1-h] = True
        sel = PERIOD[:512] if mode==1 else np.flatnonzero(unpack(bitmap).repeat(24))
        mask[h,2*sel] = True
    else:
        v = mask.reshape(2,24,128)
        v[plan==2] = True
        v[:,:,:126 if mode==4 else 128:6 if mode==4 else 2] |= (plan==1)[:,:,None]
    return mask


class Block:
    def __init__(self,x,book,scale=0):
        self.x = x
        self.val = LEVEL[x]
        self.b = np.array([bits(a,2) for a in x])
        self.book,self.meta = book,int(scale)<<16
        self.memo = {}
        self.solvers = {}
        self.audit = {}

    def send(self,mode,m,data):
        assert 0<=m<65536
        got,meta,body = common(mode,self.meta|int(m),data)
        assert got==mode and meta>>16==self.meta>>16
        return meta&65535,body

    def score(self,y,z):
        # Rows are realized S; y comes only from packet 1; z[a] uses packet 2 for a.
        rec = np.array([y,y])
        rec[[0,1],[0,1]] = z
        mse = ((rec-self.val)**2).mean(2)
        return mse.sum(1),mse.diagonal(),rec

    def simple(self,mode,h,plan=None):
        extra,header = 0,b''
        if mode==2:
            e = (self.val[h].reshape(64,24)**2).sum(1)
            sel = np.argsort(-e,kind='stable')[:18]
            header = pack(np.isin(np.arange(64),sel))
        if mode>=3:
            extra,header = tiers(mode,plan)
        mask = positions(mode,h,plan,header)
        payload = header+pack(self.b[mask])
        if mode<=2:
            assert len(payload)==(448 if mode==1 else 446)
        meta,body = self.send(mode,2*extra+h,payload)
        pred = meta&1
        dec = None
        if mode>=3:
            dec,body = parse(mode,meta>>1,body)
        m = positions(mode,pred,dec,body[:8])
        if mode==2:
            body = body[8:]
        rx = np.zeros_like(self.b)
        rx[m] = unpack(body)[:m.sum()]
        y = [fill(r,t) for r,t in zip(rx,m)]
        z = [refine(mode,a,self.b[a],rx[a],m[a],mode==2) for a in (0,1)]
        if mode==1:
            assert np.array_equal(z,self.val)
        return self.score(y,z)

    def vq_init(self):
        if hasattr(self,'ids'):
            return
        x = self.val.reshape(2,24,8,8)
        self.ids = {}
        cost = []
        flat = ints(self.b.ravel(),16).reshape(2,24,8)
        for r in RATES:
            if r in (0,16):
                self.ids[r] = flat
                pred = x if r else 0
            else:
                c,perm,_ = self.book[r]
                self.ids[r] = perm[flat]
                pred = c[self.ids[r]>>(16-r)]
            cost.append(((x-pred)**2).sum((2,3)))
        self.vcost = np.stack(cost,axis=-1)

    def vq(self,plan,h,mode=5):
        self.vq_init()
        extra,header = tiers(5,plan)
        coarse,fine = [[],[]],[[],[]]
        for a in (0,1):
            for i,r in enumerate(RATES[plan[a]]):
                stream = bits(self.ids[r][a,i],16).reshape(8,16)
                coarse[a].append(stream[:,:r].ravel())
                fine[a].append(stream[:,r:].ravel())
        meta,body = self.send(mode,2*extra+h,header+pack(np.concatenate(coarse[0]+coarse[1])))
        p,body = parse(5,meta>>1,body)
        v = unpack(body)
        y,z = [],[]
        for a in (0,1):
            _,tail = private(mode,a,pack(np.concatenate(fine[a])))
            f = unpack(tail)
            approx,exact = [],[]
            for r in RATES[p[a]]:
                ix = np.column_stack((v[:8*r].reshape(8,r),f[:8*(16-r)].reshape(8,16-r)))
                v,f = v[8*r:],f[8*(16-r):]
                rank = ints(ix.ravel(),16)
                if r in (0,16):
                    raw = rank
                    approx.append(LEVEL[ints(ix.ravel(),2)] if r else np.zeros(64))
                else:
                    c,_,inv = self.book[r]
                    raw = inv[rank]
                    approx.append(c[rank>>(16-r)].ravel())
                exact.append(LEVEL[ints(bits(raw,16),2)])
            y.append(np.concatenate(approx))
            z.append(np.concatenate(exact))
        assert np.array_equal(z,self.val)
        return self.score(y,z)

    def adaptive(self,key,h,e,mult=1):
        mode = MODES[key]
        plan,target = None,None
        if mode>=3:
            if key not in self.solvers:
                if mode==5:
                    self.vq_init()
                    self.solvers[key] = learned(self.vcost)
                else:
                    x = self.val.reshape(2,24,64)**2
                    a = x.sum(2)
                    b = a-x[:,:,:63:3].sum(2)+21*.25 if mode==4 else np.full_like(a,16)
                    self.solvers[key] = classic(np.stack((a,b,a*0),2),mode==4)
            if mode==5:
                plan = self.solvers[key](h,e,mult)
            else:
                plan,target = self.solvers[key](h,e)
        tag = (mode,h,None if plan is None else plan.tobytes())
        if tag not in self.memo:
            self.memo[tag] = self.vq(plan,h) if mode==5 else self.simple(mode,h,plan)
        res = self.memo[tag]
        if target is not None:
            assert abs(N*((1-e)*res[0][h]+e*res[0][1-h])-target)<1e-7
        return res

    def split(self,mode,k,order):
        cuts = [8*min(384,n) for n in (k,448-k)]
        data = b''.join(pack(q[order[:c]]) for q,c in zip(self.b,cuts))
        _,body = self.send(mode,0,data)
        v = unpack(body)
        y,z = [],[]
        for a,c in enumerate(cuts):
            m = np.zeros(2*N,bool)
            r = np.zeros(2*N,'u1')
            m[order[:c]],r[order[:c]] = True,v[:c]
            v = v[c:]
            y.append(fill(r,m))
            z.append(refine(mode,a,self.b[a],r,m))
        return self.score(y,z)

    def joint(self):
        # 85 exact 8-tuples per side + 107 joint indices, 447 B and one pad.
        x = self.val[:,680:].reshape(2,107,8)
        cent = self.book["joint"]
        ix = cdist(np.hstack(x),cent,"sqeuclidean").argmin(1).astype("u1")
        data = pack(self.b[:,:1360])+ix.tobytes()
        _,body = self.send(60,0,data)
        y = np.empty((2,N))
        y[:,:680] = LEVEL[ints(unpack(body[:340]),2)].reshape(2,-1)
        y[:,680:] = cent[np.frombuffer(body[340:447],"u1")].reshape(107,2,8).transpose(1,0,2).reshape(2,-1)
        z = y.copy()
        for a in (0,1):
            _,body = private(60,a,pack(self.b[a,1360:]))
            z[a,680:] = LEVEL[ints(unpack(body[:214]),2)]
        assert np.array_equal(z,self.val)
        return self.score(y,z)

    def compressed(self,reverse=False):
        mode = 62 if reverse else 61
        order = [1,0] if reverse else [0,1]
        raw = pack(self.b[order])
        stream,lens = shortest(raw)
        if not reverse:
            self.audit = dict(sizes=lens,flag=stream[0],length=len(stream),
                              single=[shortest(pack(b))[1] for b in self.b])
        size,body = self.send(mode,len(stream),stream[:448])
        prefix = unzip(body[0],body[1:size],768)
        rx = np.zeros_like(self.b)
        mask = np.zeros_like(self.b,bool)
        for i,a in enumerate(order):
            seg = unpack(prefix[384*i:384*(i+1)])
            rx[a,:len(seg)] = seg
            mask[a,:len(seg)] = True
        y = [fill(r,m) for r,m in zip(rx,mask)]
        z = []
        for a in (0,1):
            if 448<size<=768 and 8*(size-448)<3072-mask[a].sum():
                _,tail = private(mode,a,stream[448:])
                full = unzip(body[0],body[1:]+tail[:size-448],768)
                z.append(LEVEL[ints(unpack(full),2)].reshape(2,N)[order.index(a)])
            else:
                z.append(refine(mode,a,self.b[a],rx[a],mask[a]))
        if size<=448:
            assert np.array_equal(y,self.val)
        return self.score(y,z)

    def shared(self):
        data = pack(self.b)
        _,body = self.send(63,0,data[:448])
        for s in (0,1):
            _,tail = private(63,s,data[448:],share=True)
            rec = LEVEL[ints(unpack(body+tail),2)].reshape(2,N)
            assert np.array_equal(rec,self.val)
        return self.score(rec,rec)

    def fixed(self):
        for key,args in GRID.items():
            yield key,self.split(*args)
        for i,b in enumerate([2,4,8]):
            k = (218-24*b)//(16-b)
            p = np.full((2,24),i+1,dtype='i')
            p[:,:k] = 4
            yield f'independent_PQ{b}',self.vq(p,0,55+i)
        yield 'joint_PQ8',self.joint()
        yield 'codec_AB',self.compressed()
        yield 'codec_BA',self.compressed(True)
        # A source-aware, state-blind knapsack is also feasible at e=1/2.
        yield 'static_DP',self.adaptive(DP,0,.5)
