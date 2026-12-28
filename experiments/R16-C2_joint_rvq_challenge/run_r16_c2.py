"""One-shot R16-C2. Run from this directory under the registered Python with -B."""
import os
import sys
import time
START = time.monotonic()
sys.dont_write_bytecode = True
BASE = '$SEMCOM_DATA_ROOT/'
CACHE = BASE+'code/.semcom_lead_cache/'
ENV = BASE+'var_comm_runtime_20261010/'
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
assert __debug__ and os.getcwd() == HERE and sys.executable == ENV+'envs/frozen_visual_py310/bin/python'
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', TMPDIR=CACHE+'tmp')
cpu = min(os.sched_getaffinity(0))
os.sched_setaffinity(0, {cpu})
CAL = CACHE+'datasets_r15/gowalla/gowalla_r15_cal32.npz'
PRO = CACHE+'datasets_r16/gowalla_r16_prosp96.npz'
CM, PM, WM = [ROOT+'/rounds/'+v for v in (
    'R15/manifests/gowalla_r15_manifest.json','R16/manifests/gowalla_r16_prosp_manifest.json',
    'R14/manifests/wisdm_r14_manifest.json')]
REF = ROOT+'/experiments/R15-P1_sql_session_coding/run_r15_p1.py'
REVIEW = ROOT+'/rounds/R16/reviews/R16_adversarial_review.md'
OUTPUTS = {HERE+'/'+f for f in ['summary.json','per_user_prosp96.csv','per_subject_wisdm_ood.csv',
                                'timing_benchmarks.csv','REPORT.md']}
allowed = {CAL, CM, PM, WM, REF, REVIEW, os.path.abspath(__file__)}
events = []
def guard(event,args):
    if event != 'open' or isinstance(args[0],int):
        return
    path = os.path.realpath(os.fsdecode(args[0]))
    norm = path.casefold().replace('_','-')
    deny = ('loc-gowalla-totalcheckins.txt.gz','gowalla-r15-dev96','confirm','locked','holdout',
            'uci har dataset/test','playroom','recycle','teddy','vintage','test-clean',
            'cord-v2-test100','funsd-te50','fsdd-hold')
    write = args[2] & (os.O_CREAT|os.O_WRONLY|os.O_RDWR|os.O_TRUNC)
    module = path.startswith(ENV) and path.endswith(('.py','.pyc','.so'))
    if any(s in norm for s in deny) or not (path in OUTPUTS if write else path in allowed or module):
        events.append(path)
        raise PermissionError(path)
sys.addaudithook(guard)
import csv, json, hashlib, io, math, sqlite3, signal, resource, subprocess, ctypes
from bisect import bisect_left, bisect_right
from itertools import combinations
import numpy as np

now = time.process_time
def usage():
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return 4.+now()+c.ru_utime+c.ru_stime, 4.+time.monotonic()-START
def timeout(*args):
    raise TimeoutError('challenge budget')
signal.signal(signal.SIGPROF,timeout)
signal.signal(signal.SIGALRM,timeout)
limits = dict(controls=20,calibration=40,prospective=65,transfer=40,inference=15)
cost = {s:0. for s in limits}
def stage(name):
    global current, mark
    t,w = usage()
    if 'current' in globals():
        cost[current] += t-mark
        assert cost[current]<limits[current]
    current, mark = name,t
    signal.setitimer(signal.ITIMER_PROF, min(180-t,limits[name]-cost[name]))
    signal.setitimer(signal.ITIMER_REAL, 180-w)
stage('controls')
cost['controls'] += mark
def sha(buf):
    return hashlib.sha256(buf).hexdigest()
def read(path):
    with open(path,'rb') as f:
        return f.read()
def output(path,obj):
    with open(path,'w') as f:
        json.dump(obj,f,indent=2,allow_nan=False,default=lambda v:v.tolist())
        f.write('\n')
def csvout(path,rows):
    with open(path,'w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def data(path,meta,n):
    assert meta['npz_path']==path and meta['n_users']==n
    raw = read(path)
    assert sha(raw)==meta['npz_sha256']
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        ids = [str(i) for i in z['user_ids'].tolist()]
        assert ids==meta['user_ids'] and len(set(ids))==n
        g = z['gaps_sec']
        assert g.shape==(n,128) and g.dtype.kind in 'iu' and g.min()>=0
        x = np.ascontiguousarray(np.log2(1.+g))
        assert np.allclose(x,z['log_gaps'],atol=1e-13,rtol=0) and x.max()<=32
    x.setflags(write=False)
    return ids,x

# In-memory native kernels. No compiler scratch files or shared-library files on disk.
KERNEL = r"""
typedef unsigned char byte;
static inline double mx(double a,double b){return a>b?a:b;}
static inline double ab(double a){return __builtin_fabs(a);}
static inline int best(const double *x) {
    double v=x[0];
    for(int j=1;j<256;j++) if(x[j]<v) v=x[j];
    for(int j=0;j<256;j++) if(x[j]==v) return j;
    return -1;
}
static inline void dist(const double *q,const double *x,const double *w,double *d){
    for(int j=0;j<256;j++) d[j]=
        ab(q[j]-x[0])*w[0]+ab(q[256+j]-x[1])*w[1]+
        ab(q[512+j]-x[2])*w[2]+ab(q[768+j]-x[3])*w[3];
}
void beam(const double *x,const double *q,const double *pairs,int B,int weighted,
          byte *out,double *y){
    double w[16],a[256],d[256];
    for(int j=0;j<16;j++){
        int l=j,r=j;
        if(weighted){
            while(l>0 && x[l-1]<x[j]) l--;
            while(r<15 && x[r+1]<=x[j]) r++;
        }
        w[j]=(j-l+1)*(r-j+1);
    }
    for(int h=0;h<16;h+=4){
        dist(q,x+h,w+h,a);
        double v=1e100;
        int si=0,sj=0;
        for(int k=0;k<B;k++){
            int i=best(a);
            a[i]=1e100;
            dist(pairs+i*1024,x+h,w+h,d);
            int j=best(d);
            if(d[j]<v){v=d[j];si=i;sj=j;}
        }
        *out++=si; *out++=sj;
        for(int t=0;t<4;t++) y[h+t]=pairs[si*1024+t*256+sj];
    }
}
// Prefix maxima of each candidate. History consists of previous suffix maxima.
// For sorted z, S(z,t)=sum max(z_i,t). Use the R15 identity for cross windows.
static double S(const double *z,const double *s,int n,double t){
    int a=0,b=n;
    while(a<b){int h=(a+b)/2; if(z[h]<t)a=h+1;else b=h;}
    return s[a]+a*t;
}
int local(const double *x,const double *ys,int N,const double *z,const double *s,int n){
    double ref[136],bestval=1e100;
    int pick=0,t=0;
    for(int i=0;i<16;i++){
        double u=0;
        for(int j=i;j<16;j++){u=mx(u,x[j]);ref[t++]=u;}
    }
    for(int k=0;k<N;k++){
        const double *y=ys+k*16;
        double val=0; t=0;
        for(int i=0;i<16;i++){
            double v=0;
            for(int j=i;j<16;j++){
                v=mx(v,y[j]);
                double u=ref[t++];
                val+=ab(u-v);
                if(!i && n) val+=2*S(z+2*n,s+2*(n+1),n,mx(u,v))-S(z,s,n,u)-S(z+n,s+n+1,n,v);
            }
        }
        if(val<bestval){pick=k;bestval=val;}
    }
    return pick;
}
"""
def compile_kernels():
    a,b = [os.memfd_create('r16c2') for _ in range(2)]
    A,B = ['/proc/self/fd/'+str(i) for i in (a,b)]
    subprocess.run(['/usr/bin/gcc','-pipe','-O3','-march=native','-ffp-contract=off','-fPIC',
                    '-c','-xc','-','-o',A],input=KERNEL.encode(),pass_fds=(a,),check=True)
    subprocess.run(['/usr/bin/ld','-shared','-o',B,A],pass_fds=(a,b),check=True)
    lib = ctypes.CDLL(B)
    os.close(a)
    os.close(b)
    P,I = ctypes.c_void_p,ctypes.c_int
    lib.beam.argtypes = [P,P,P,I,I,P,P]
    lib.beam.restype = None
    lib.local.argtypes = [P,P,I,P,P,I]
    return lib

# R15 definitions, copied with their original seed and Lloyd updates.
SEED=20261228
I,J=np.triu_indices(128)
R,K=np.triu_indices(16)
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


TREE,OPT,SQ,C0,LOCAL,HALF = CLASSICAL = ['FullTail-CartesianTree-64-Opt','OptScalarAlloc-64',
    'SQ4-MaxOpt-FullTail','C_0-FullTail','Local-240-FullTail','TwoHalfMax-64-FullTail']
ORACLE = 'Oracle-Alloc-64'
UN = 'Joint-Search RVQ-Unweighted'
BEAMS = [1,4,16,64,256]
RV = {b:'Joint-Search RVQ B='+str(b) for b in BEAMS}
BEAM = {v:k for k,v in RV.items()}
PANEL = CLASSICAL+list(RV.values())
PAIRS = list(combinations(range(16),2))
POS = np.array(PAIRS*2)
SH = np.arange(240)//120
AR = np.arange(240)[:,None]
CAT = [math.comb(2*n,n)//(n+1) for n in range(17)]
OFF = [np.cumsum([0]+[CAT[i]*CAT[n-1-i] for i in range(n)]).tolist() for n in range(17)]
assert CAT[-1]==35357670
PROFILES = [[9,7,6,5,4,3,2,2],[8,6,5,5,4,4,3,3],[10,8,6,5,5,4],
            [9,7,6,5,4,4,3],[8,7,6,5,5,4,3],[8,6,5,4,4,4,4,3],
            [8,7,6,6,6,5],[9,8,7,7,7],[7,6,5,5,4,4,4,3],[8,6,5,5,5,5,4]]
assert all(sum(p)==38 for p in PROFILES)

def shape(a,nodes,l=0,r=16,parent=-1):
    if l==r:
        return 0
    j = max(range(l,r),key=a.__getitem__)
    nodes.append((j,parent,(j-l+1)*(r-j),j>l))
    return (OFF[r-l][j-l]+shape(a,nodes,l,j,j)*CAT[r-j-1]+shape(a,nodes,j+1,r,j))

def unrank(k,nodes,l=0,r=16,parent=-1):
    if l==r:
        return
    m = bisect_right(OFF[r-l],k)-1
    j = l+m
    nodes.append((j,parent,(m+1)*(r-j),j>l))
    a,b = divmod(k-OFF[r-l][m],CAT[r-j-1])
    unrank(a,nodes,l,j,j)
    unrank(b,nodes,j+1,r,j)

def layout(nodes,profile):
    widths = [0]*16
    order = nodes[:1]+sorted(nodes[1:],key=lambda t:-t[2])
    for (j,*_),b in zip(order,profile):
        widths[j] = b
    return widths

def bounded(y,j,p,left,val,depth_order):
    # Left children must be strictly below their parent for the leftmost tie rule.
    if p>=0:
        val = min(val,math.nextafter(y[p],0.) if j<p else y[p])
    if left or (val==0 and depth_order<15 and j<15):
        val = max(val,(16-depth_order)*1.e-30)
    y[j] = val

def mult16(z):
    mask=(np.arange(16)>=R[:,None]) & (np.arange(16)<=K[:,None])
    wins=np.where(mask,z[...,None,:],-1).argmax(-1)
    w=(wins[...,None]==np.arange(16)).sum(-2)
    assert (w.sum(-1)==136).all()
    return w

def grid(x,w,b,hi):
    # Weighted k-medians with two constrained endpoints. Vectorized cell updates.
    n = 1<<b
    p = np.argsort(x.ravel())
    z,w = x.ravel()[p],w.ravel()[p]
    cw=np.r_[0.,w.cumsum()]
    best=np.inf
    for init in (w,np.sqrt(w),np.ones_like(w)):
        q=z[np.searchsorted(init.cumsum(),(np.arange(n)+.5)*init.sum()/n)]
        q[0],q[-1]=0.,hi
        for _ in range(80):
            cuts=np.searchsorted(z,(q[:-1]+q[1:])*.5,side='right')
            a,c=cuts[:-1],cuts[1:]
            active=c>a
            ids=np.searchsorted(cw,(cw[a[active]]+cw[c[active]])*.5)-1
            old=q.copy()
            q[1:-1][active]=z[ids]
            if np.array_equal(q,old):
                break
        d=w@abs(q[index(q,z)]-z)
        if d<best:
            out,best=q,d
    return out

def dp(errors,budget,lo):
    # (blocks,positions,widths) with admissible widths lo..lo+k-1.
    n,steps,k=errors.shape
    f=np.full((n,budget+1),np.inf)
    f[:,0]=0
    choices=[]
    for col in errors.transpose(1,0,2):
        g=np.full_like(f,np.inf)
        a=np.zeros_like(f,dtype=np.int16)
        for b in range(lo,min(budget+1,lo+k)):
            v=f[:,:budget+1-b]+col[:,b-lo,None]
            better=v<g[:,b:]
            a[:,b:][better]=b
            np.minimum(g[:,b:],v,out=g[:,b:])
        choices.append(a)
        f=g
    assert np.isfinite(f[:,-1]).all()
    r=np.full(n,budget)
    out=[]
    for a in choices[::-1]:
        b=a[np.arange(n),r]
        out.append(b)
        r-=b
    assert not r.any()
    return np.stack(out[::-1],1)

def dictionary(z,w,tabs):
    errs=np.stack([abs(z-q[index(q,z)])*w for q in tabs[2:10]],-1)
    # Each profile is DP-optimal on its CAL cluster with 60 value bits.
    cluster=z.argmax(1)
    options=[]
    for _ in range(6):
        costs=np.stack([errs[cluster==i].sum(0) if (cluster==i).any() else
                        errs[z.argmax(1)==i].sum(0)+errs.mean(0) for i in range(16)])
        d=dp(costs,60,2)
        loss=errs[:,np.arange(16),d-2].sum(-1)
        options.append((loss.min(1).sum(),d))
        cluster=loss.argmin(1)
    return min(options,key=lambda u:u[0])[1].astype(int)

def oracle(x,F):
    z=x.reshape(-1,16)
    out=[]
    for b in range(65):
        if b==0:
            y=np.full_like(z,F.fill)
        elif b<=10:
            q=F.tabs[b]
            y=q[index(q,z)]
        else:
            # Uniform high-resolution fallback; round half downward.
            last=float((1<<b)-1)
            y=np.ceil(np.clip(z/F.hi,0,1)*last-.5)/last*F.hi
        out.append(y)
    vals=np.stack(out,-1)
    alloc=dp(abs(vals-z[...,None])*mult16(z)[...,None],64,0)
    return np.take_along_axis(vals,alloc[...,None],axis=2).reshape(x.shape)

class Tables:
    def __init__(self,x,w,hi,books,base,sub):
        self.hi=hi
        self.fill=float(np.median(x))
        self.tabs=[None]+[grid(x,w,b,hi) for b in range(1,11)]
        self.edges=[None]+[((q[1:]+q[:-1])/2).tolist() for q in self.tabs[1:]]
        self.level,self.coarse=base
        self.sub={k:v.copy() for k,v in sub.items()}
        for table in self.sub.values():
            table[:,0,0]=0.
            table[:,-1,-1]=hi
        self.direct=False
        self.profile=PROFILES[0]
        self.patterns=dictionary(x.reshape(-1,16),mult16(x.reshape(-1,16)),self.tabs)
        self.widths=[row.tolist() for row in self.patterns]
        self.ix=np.arange(16)
        self.book=books.copy()
        # Reserve least-used stage codes for isolated peaks, simultaneous extremes
        # and zero residual. Residual increments also extend all four coordinates.
        z=x.reshape(-1,4).copy()
        weights=w.reshape(-1,4)
        for i,q in enumerate(self.book):
            ids=(((z[:,None]-q)**2)*weights[:,None]).sum(2).argmin(1)
            order=np.argsort(np.bincount(ids,minlength=256),kind='stable')
            z-=q[ids]
            if not i:
                anchors=np.full((6,4),self.fill)
                np.fill_diagonal(anchors[:4],hi)
                anchors[4]=hi
                anchors[5]=0
            else:
                anchors=np.vstack([np.zeros(4),np.eye(4)*(hi-self.fill),-np.eye(4)*self.fill])
            q[order[:len(anchors)]]=anchors
        self.first=self.book[0].T.copy()
        self.pairs=(self.book[0,:,None,:]+self.book[1,None,:,:]).clip(0,hi).transpose(0,2,1).copy()
        assert np.all(self.pairs.max((0,2))==hi) and np.all(self.pairs.min((0,2))==0)
        self.pointers=self.first.ctypes.data,self.pairs.ctypes.data

def coarse_fit(x):
    q=scalar(x,3,l2=True)
    edges=np.stack([(q[:-1]+q[1:])/2,q[1:]])
    cells=[[x[np.searchsorted(e,x)==k] for k in range(8)] for e in edges]
    base=np.array([[z.mean() for z in row] for row in cells]),edges
    sub={b:np.array([[scalar(z,b) for z in row] for row in cells]) for b in (4,5)}
    return base,sub

def refine(x,F,s,b):
    a=np.searchsorted(F.coarse[s],x)
    q=F.sub[b][s,a]
    return a,(2*x[:,None]>q[:,:-1]+q[:,1:]).sum(1)

def select(x,ys,hx=None,hy=None):
    n=0 if hx is None else len(hx)
    if not n:
        return lib.local(x.ctypes.data,ys.ctypes.data,len(ys),None,None,0)
    u,v=[np.maximum.accumulate(t[::-1]) for t in (hx,hy)]
    z=np.sort(np.stack([u,v,np.maximum(u,v)]),axis=1)
    sums=np.zeros((3,n+1))
    sums[:,:n]=z[:,::-1].cumsum(1)[:,::-1]
    return lib.local(x.ctypes.data,ys.ctypes.data,len(ys),z.ctypes.data,sums.ctypes.data,n)

def pack(fields):
    v=n=0
    for a,b in fields:
        a=int(a)
        assert 0<=a<1<<b
        v=(v<<b)|a
        n+=b
    assert n==64
    return v.to_bytes(8,'big')

def block(name,x,F,y,hx,hy):
    if name in BEAM:
        ids=np.empty(8,np.uint8)
        lib.beam(x.ctypes.data,*F.pointers,BEAM[name],name!=UN,ids.ctypes.data,y.ctypes.data)
        return ids.tobytes()
    if name==TREE:
        a=x.tolist()
        nodes=[]
        k=shape(a,nodes)
        widths=layout(nodes,F.profile)
        fields=[(k,26)]
        for t,(j,p,_,left) in enumerate(nodes):
            b=widths[j]
            v=F.fill
            if b:
                i=bisect_left(F.edges[b],a[j])
                fields.append((i,b))
                v=F.tabs[b][i]
            bounded(y,j,p,left,v,t)
        return pack(fields)
    if name==OPT:
        ids=np.zeros((10,16),int)
        vals=np.zeros((10,16))
        for b in range(2,10):
            q=F.tabs[b]
            ids[b]=index(q,x)
            vals[b]=q[ids[b]]
        ys=vals[F.patterns,F.ix]
        i=select(x,ys)
        y[:]=ys[i]
        return pack([(i,4),*zip(ids[F.patterns[i],F.ix],F.widths[i])])
    if name==SQ:
        q=F.tabs[4]
        ids=index(q,x)
        y[:]=q[ids]
        return pack(zip(ids,[4]*16))
    if name==HALF:
        a,r=refine(x,F,0,5)
        y[:]=F.level[0,a]
        fields=[]
        for j in (0,8):
            p=int(x[j:j+8].argmax())+j
            fields.extend([*zip(a[j:j+8],[3]*8),(p-j,3),(r[p],5)])
            y[p]=F.sub[5][0,a[p],r[p]]
        return pack(fields)
    assert name in (LOCAL,C0)
    a,r=np.array([refine(x,F,s,4) for s in (0,1)]).transpose(1,0,2)
    if F.direct:
        r[:]=index(F.tabs[4],x)
    ys=F.level[SH[:,None],a[SH]]
    ss=SH[:,None]
    ids=r[ss,POS]
    ys[AR,POS]=F.tabs[4][ids] if F.direct else F.sub[4][ss,a[ss,POS],ids]
    pick=select(x,ys,hx if name==C0 else None,hy)
    y[:]=ys[pick]
    s,p=divmod(pick,120)
    return pack([(s,1),*zip(a[s],[3]*16),(p,7),*zip(ids[pick],[4,4])])

# Four 2-byte payloads with a block and fragment number in each 16-bit header.
def encode(name,x,F):
    y=np.empty(128)
    frames=[]
    for b in range(8):
        i=b*16
        payload=block(name,x[i:i+16],F,y[i:i+16],x[:i],y[:i])
        assert len(payload)==8
        frames.append(b''.join(bytes((b,k))+payload[2*k:2*k+2] for k in range(4)))
    return frames,y

def unpack(frame):
    assert len(frame)==16 and frame[::4]==frame[:1]*4 and frame[1::4]==bytes(range(4))
    return b''.join(frame[j:j+2] for j in range(2,16,4))

def decode_block(name,frame,F):
    payload=unpack(frame)
    if name in BEAM:
        ids=np.frombuffer(payload,np.uint8)
        return (F.book[0,ids[::2]]+F.book[1,ids[1::2]]).clip(0,F.hi).ravel()
    v=int.from_bytes(payload,'big')
    left=64
    def get(b):
        nonlocal left
        left-=b
        assert left>=0
        return (v>>left)&((1<<b)-1)
    y=np.empty(16)
    if name==TREE:
        nodes=[]
        k=get(26)
        unrank(k,nodes)
        widths=layout(nodes,F.profile)
        for t,(j,p,_,hasleft) in enumerate(nodes):
            b=widths[j]
            bounded(y,j,p,hasleft,F.tabs[b][get(b)] if b else F.fill,t)
    elif name==OPT:
        widths=F.widths[get(4)]
        for j,b in enumerate(widths):
            y[j]=F.tabs[b][get(b)]
    elif name==SQ:
        y[:]=F.tabs[4][[get(4) for _ in range(16)]]
    elif name==HALF:
        for j in (0,8):
            a=[get(3) for _ in range(8)]
            y[j:j+8]=F.level[0,a]
            p=get(3)
            y[j+p]=F.sub[5][0,a[p],get(5)]
    else:
        s=get(1)
        a=[get(3) for _ in range(16)]
        y[:]=F.level[s,a]
        for j in PAIRS[get(7)]:
            r=get(4)
            y[j]=F.tabs[4][r] if F.direct else F.sub[4][s,a[j],r]
    assert left==0
    return y

def decode(name,frames,F):
    return np.concatenate([decode_block(name,f,F) for f in frames])

# Calibration objectives use the historical direct formula. Deployment scores
# come from SQLite. Exact agreement is checked before any ranking.
def optimize(F,x):
    def risk(m):
        return float(distance(x,np.stack([encode(m,u,F)[1] for u in x])).mean())
    rates=[]
    for p in PROFILES:
        F.profile=p
        rates.append(risk(TREE))
    F.profile=PROFILES[np.argmin(rates)]
    d=[]
    for F.direct in [False,True]:
        d.append(risk(C0))
    F.direct=bool(np.argmin(d))
    return dict(upper=F.hi,profiles=PROFILES,tree_D=rates,selected_profile=F.profile,
                direct_D=d,direct=F.direct,allocation_dictionary=F.widths,sq4=F.tabs[4])

def seal(fits):
    h=hashlib.sha256()
    def add(t):
        if isinstance(t,np.ndarray):
            t.setflags(write=False)
            h.update(str((t.shape,t.dtype)).encode()+t.tobytes())
        elif isinstance(t,dict):
            for k,v in t.items():
                add(k)
                add(v)
        elif isinstance(t,(tuple,list)):
            for v in t:
                add(v)
        else:
            h.update(repr(t).encode()+b'|')
    for name,F in fits.items():
        add(name)
        add({k:v for k,v in vars(F).items() if k!='pointers'})
    return h.hexdigest()

summary=dict(GPU_minutes=0.,preflight_allowance_s=4.,firewall_events=None,seed=160404,replicates=20000,
             limits_cpu_s=limits,calibration={},checks={},sqlite={},statistics={})
bench=[]
p95={}
PERM=np.array([5,1,7,0,6,2,4,3])
def check(name,x,y,frames,F,a):
    a['blocks']+=8
    if name==TREE:
        for row,z,frame in zip(x.reshape(8,16),y.reshape(8,16),frames):
            key=int.from_bytes(unpack(frame),'big')>>38
            assert key==shape(row.tolist(),[])==shape(z.tolist(),[])
            a['trees_verified']+=1
    if name==C0:
        return
    # Re-encode reordered input as well as independently decoding shuffled frames.
    xp=x.reshape(8,16)[PERM].ravel()
    ref=y.reshape(8,16)[PERM].ravel()
    f2,yr=encode(name,xp,F)
    yi=decode(name,[frames[i] for i in PERM],F)
    yy=decode(name,f2,F)
    assert all(unpack(f2[j])==unpack(frames[i]) for j,i in enumerate(PERM))
    a['permuted_blocks']+=8
    for v in [yr,yi,yy]:
        a['permutation_max_abs_diff']=max(a['permutation_max_abs_diff'],float(abs(v-ref).max()))
        assert v.tobytes()==ref.tobytes()

def count_ops(m):
    # Common units per 128-value stream. Selected algorithmic operations only.
    # Each L1 term counts subtraction, absolute value, multiplication; +3 adds per vector.
    if m in BEAM:
        b=BEAM[m]
        return (32*256*(1+b)*15,32*256*(1+b)*4,32*(256+b*256)*2,
                'L1 FLOPs / component reads / minimum scans (upper comparisons)')
    if m==TREE:
        return (0,8*16,8*16,'rank traversal only: FP arithmetic / node reads / node visits')
    if m in (C0,LOCAL,OPT):
        n=16 if m==OPT else 240
        return (8*n*136*3,8*n*136,8*n,'local loss FLOPs / reference reads / candidates, excludes history')
    return (0,128,128,'scalar base reconstruction only: FP arithmetic / lookups / indices')

def run_panel(domain,condition,x,F,methods,warm=0):
    tag=domain+'/'+condition
    a=summary['checks'].setdefault(tag,dict(blocks=0,trees_verified=0,roundtrip_max_abs_diff=0.,
         permuted_blocks=0,permutation_max_abs_diff=0.,mismatches=0))
    rec={m:np.empty_like(x) for m in methods}
    times={m:[] for m in methods}
    for _ in range(warm):
        for u in x:
            for m in methods:
                frames,y=encode(m,u,F)
                assert decode(m,frames,F).tobytes()==y.tobytes()
    todo=[]
    clock=time.thread_time_ns
    for i,u in enumerate(x):
        order=i%len(methods)
        for m in methods[order:]+methods[:order]:
            t=clock()
            frames,ref=encode(m,u,F)
            e=clock()
            y=decode(m,frames,F)
            d=clock()
            times[m].append(((e-t)/1e6,(d-e)/1e6))
            rec[m][i]=y
            a['roundtrip_max_abs_diff']=max(a['roundtrip_max_abs_diff'],float(abs(ref-y).max()))
            a['mismatches']+=int(ref.tobytes()!=y.tobytes())
            assert a['mismatches']==0 and 0<=y.min()<=y.max()<=F.hi
            todo.append((m,i,frames))
    prev=current
    stage('controls')
    for m,i,frames in todo:
        check(m,x[i],rec[m][i],frames,F,a)
    if RV[256] in methods:
        w=mult16(x.reshape(-1,16)).reshape(-1,4)
        def obj(m):
            return (w*abs(x-rec[m]).reshape(-1,4)).sum(1)
        diff=obj(RV[256])-obj(RV[1])
        a.update(subvectors=len(diff),violations=int((diff>0).sum()),max_objective_increase=float(diff.max()))
    stage(prev)
    for m in methods:
        t=np.array(times[m])
        f,l,h,note=count_ops(m)
        row=dict(domain=domain,condition=condition,method=m,n_streams=len(x),warmup_passes=warm,
                 batch=1,threads=1,delay_samples=15,peak_process_KiB=resource.getrusage(0).ru_maxrss,
                 core_fp_ops=f,core_table_reads=l,core_integer_ops_or_comparisons=h,scope=note,
                 payload_bytes=64,header_bytes=64)
        for j,k in enumerate(['encoder','decoder']):
            row[k+'_median_ms'],row[k+'_p95_ms']=np.percentile(t[:,j],[50,95])
            row[k+'_total_cpu_ms']=t[:,j].sum()
        p95[domain,condition,m]=row['encoder_p95_ms']
        bench.append(row)
    return rec

def score(domain,x,recs):
    # One independent window partition per start, all codecs in parallel columns.
    # Within each user SQL row (i,j) corresponds to [i,j+1).
    names=list(recs)
    cols=['c'+str(i) for i in range(1+len(names))]
    db=sqlite3.connect(':memory:')
    db.execute('PRAGMA temp_store=MEMORY')
    db.execute('CREATE TABLE g(pos INTEGER PRIMARY KEY,'+','.join(c+' REAL' for c in cols)+')')
    stmt='INSERT INTO g VALUES ('+','.join('?' for _ in range(len(cols)+1))+')'
    query=('SELECT l.pos,r.pos,'+','.join('max(r.'+c+') OVER w' for c in cols)+
           ' FROM g l JOIN g r ON r.pos>=l.pos WINDOW w AS (PARTITION BY l.pos ORDER BY r.pos '
           'ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) ORDER BY l.pos,r.pos')
    a=summary['sqlite'][domain]=dict(users_or_streams=len(x),decoded_methods=len(names),
        intervals=len(x)*8256,decoded_maxima=len(x)*8256*len(names),mismatches=0,max_abs_diff=0.)
    losses=[]
    for i,u in enumerate(x):
        vals=np.stack([u]+[recs[m][i] for m in names])
        db.execute('DELETE FROM g')
        db.executemany(stmt,zip(range(128),*vals.tolist()))
        rows=np.asarray(db.execute(query).fetchall()).T
        assert np.array_equal(rows[:2],[I,J])
        delta=abs(rows[2:]-ranges(vals))
        a['mismatches']+=int((delta>1.e-9).sum())
        a['max_abs_diff']=max(a['max_abs_diff'],float(delta.max()))
        sql=rows[2:].clip(0,32)
        losses.append(abs(sql[1:]-sql[0]).mean(1)/32)
    db.close()
    assert not a['mismatches']
    return dict(zip(names,np.array(losses).T))

def wisdm():
    manifest=json.loads(read(WM))
    subjects=manifest['splits']['PROSPECTIVE_DEV']
    assert subjects==list(range(1633,1651))
    records=[]
    gaps,acc=[],[]
    for s in subjects:
        m=manifest['subjects'][str(s)]
        path=CACHE+f'datasets_r14/wisdm/raw_phone/wisdm-dataset/raw/phone/accel/data_{s}_accel_phone.txt'
        assert m['path']==path and m['split']=='PROSPECTIVE_DEV' and m['eligible_both']
        allowed.add(path)
        raw=read(path)
        allowed.remove(path)
        assert sha(raw)==m['sha256']
        lines=raw.decode().splitlines()
        for label in 'AB':
            start=m[label]['first_1024_start']
            rows=[]
            for i,line in enumerate(lines):
                f=line.strip().rstrip(';').split(',')
                if len(f)>=6 and f[0]==str(s) and f[1]==label:
                    rows.append((i,int(f[2]),*[float(t) for t in f[3:6]]))
                    if len(rows)==start+129:
                        break
            run=rows[start:start+129]
            assert len(run)==129 and run[-1][0]-run[0][0]==128
            dt=np.diff([r[1] for r in run])
            assert dt.min()>0
            xyz=np.array([r[2:] for r in run[1:]])
            gaps.append(np.log2(1.+dt/1000.).clip(0,32))
            acc.append(np.log2(1.+1000.*np.sqrt((xyz**2).sum(1))).clip(0,32))
            records.append(dict(subject=s,activity=label,start=start,dt_min_ns=int(dt.min()),
                                dt_max_ns=int(dt.max()),sha256=m['sha256']))
    summary['wisdm_streams']=records
    return subjects,{'timestamp_gap':np.stack(gaps),'acceleration_amplitude':np.stack(acc)}

def infer(d,matched,unit):
    names=list(d)
    z=np.stack(list(d.values()),1)
    n=len(z)
    # Same resamples for every paired method on this population.
    idx=np.random.default_rng(160404).integers(n,size=(20000,n))
    weights=np.zeros((20000,n),np.int32)
    np.add.at(weights,(np.arange(20000)[:,None],idx),1)
    boot=weights@z/n
    means=z.mean(0)
    def compare(c,group):
        j=names.index(c)
        cols=[names.index(m) for m in group]
        winner=cols[np.argmin(means[cols])]
        base=means[winner]
        chosen=np.argmin(boot[:,cols],axis=1)
        b=boot[np.arange(len(boot)),np.array(cols)[chosen]]
        delta=b-boot[:,j]
        out=dict(baseline=names[winner],D_baseline=base,D_candidate=means[j],
                 Delta=base-means[j],G_pct=100*(1-means[j]/base) if base>0 else None,
                 Delta_CI95=np.percentile(delta,[2.5,97.5]),
                 G_CI95_pct=np.percentile(100*(1-boot[:,j]/b),[2.5,97.5]) if (b>0).all() else None,
                 wins=int((z[:,j]<z[:,winner]).sum()),n=n)
        if len(cols)>1:
            out['bootstrap_best_counts']=dict(zip(group,np.bincount(chosen,minlength=len(cols))))
        return out
    stats=dict(n=n,unit=unit,D=dict(zip(names,means)),matched=matched)
    for k,c in [('selected',RV[star]),('exhaustive',RV[256])]:
        stats[k]={m:compare(c,[m]) for m in CLASSICAL+[RV[1],UN]}
        stats[k]['strongest']=compare(c,CLASSICAL)
        stats[k]['within_ceiling']=compare(c,matched) if matched else None
    stats['beam_vs_strongest']={RV[b]:compare(RV[b],CLASSICAL) for b in BEAMS}
    return stats

def passed(r,p,delta=0,wins=0):
    return bool(r is not None and r['G_pct'] is not None and r['G_pct']>=p and
                r['Delta']>=delta and r['Delta_CI95'][0]>0 and r['wins']>=wins)

def adjudicate():
    stats=summary['statistics']
    def result(k,m='strongest'):
        return stats[k]['selected'][m]
    a='full/ALL'
    true3=passed(result(a),10,.0002,60)
    true4=all(passed(result(k),5) for k in ['full/IN','extrap/IN','extrap/ALL'])
    checks=summary['checks']
    sql=summary['sqlite']
    summary.update(firewall_events=len(events),sqlite_mismatches=sum(j['mismatches'] for j in sql.values()),
        sqlite_max_abs_diff=max(j['max_abs_diff'] for j in sql.values()),
        block_permutation_max_abs_diff=max(j['permutation_max_abs_diff'] for j in checks.values()),
        roundtrip_max_abs_diff=max(j['roundtrip_max_abs_diff'] for j in checks.values()),
        exact_violations=sum(j['violations'] for j in checks.values()))
    true5=not summary['exact_violations'] and passed(result(a,RV[1]),10) and all(
        passed(result(k,UN),3) for k in [a,'full/IN'])
    protime=p95['PROSP96','full',RV[star]]
    summary['prospective_p95_ms']=protime
    gates=dict(G1=not events and summary['frozen_unchanged'] and summary['cohorts']['ALL']==96,
               G2=not summary['sqlite_mismatches'] and not summary['roundtrip_max_abs_diff'] and
                  not summary['block_permutation_max_abs_diff'] and all(j['mismatches']==0 for j in checks.values()),
               G3=true3,G4=summary['cohorts']['IN']>=48 and true4,G5=true5,
               G6=protime<=ceiling and true3 and true4 and true5 and
                  passed(result(a,'within_ceiling'),10,.0002,60) and
                  all(passed(result(k,'within_ceiling'),5) for k in ['full/IN','extrap/IN','extrap/ALL']),
               G7=all(passed(result(k),5,wins=13) and stats[k]['n']==18 for k in workloads)
                  and max(usage())<180)
    summary['gates']={k:'PASS' if flag else 'KILL' for k,flag in gates.items()}
    summary['verdict']='PASS' if all(gates.values()) else 'KILL'

def report():
    s=summary
    st=s['statistics']
    a=st['full/ALL']['selected']
    lines=['# R16-C2 · '+s['verdict'],'',
           ' | '.join(k+' **'+v+'**' for k,v in s['gates'].items()),'',
           f'CAL32 selected **B = {star}** at {p95["CAL32","full",RV[star]]:.4f} ms encoder p95 per user. '
           f'The tree took {ceiling/2:.4f} ms, fixing the ceiling at **{ceiling:.4f} ms**. '
           f'Prospective p95 was **{s["prospective_p95_ms"]:.4f} ms** for B = {star} and '
           f'{p95["PROSP96","full",RV[256]]:.4f} ms for exhaustive search. '
           'G6 also requires G3 through G5. No diagnostic can rescue a failed gate.','',
           '## Paired comparisons','',
           'Positive gains favor RVQ. The last column counts strict wins against the aggregate winner. '
           'Intervals use 20,000 paired whole-unit resamples with seed 160404. Each draw reselects the best mean classical loss.','',
           '| Range or workload | Comparator | RVQ D | Comparator D | Gain % | Δ [95% CI] | Wins |',
           '|---|---|---:|---:|---:|---:|---:|']
    def line(label,r):
        l,h=r['Delta_CI95']
        lines.append(f"| {label} | {r['baseline']} | {r['D_candidate']:.7f} | {r['D_baseline']:.7f} | "
                     f"{r['G_pct']:.2f} | {r['Delta']:.7f} [{l:.7f}, {h:.7f}] | {r['wins']}/{r['n']} |")
    for label,q in st.items():
        line(label,q['selected']['strongest'])
    line('full/ALL, B=256',st['full/ALL']['exhaustive']['strongest'])
    line('full/ALL, matched',a['within_ceiling'])
    line('full/ALL search',a[RV[1]])
    line('full/ALL weighting',a[UN])
    line('full/IN weighting',st['full/IN']['selected'][UN])
    lines += ['','G3 requires 10% gain, Δ ≥ 0.000200 and 60 user wins. G4 requires 5% on full and extrapolated IN and extrapolated ALL. '
              'G5 requires 10% over greedy and 3% over unweighted on ALL and IN. G7 requires 5% and 13 subject wins on each workload. '
              'Each improvement requires a positive lower Δ bound.','',
              '## Audit','',
              f"- G1 used SHA-verified CAL32 and PROSP96 ranks 256–351. The manifest certifies sealed disjointness. "
              f"Direct ID checks exclude CAL32 and historical DEV overlap. Firewall events total {len(events)}.",
              '- G2 used 8 payload and 8 header bytes per block. Each stream has 1,088 within-block and 7,168 cross-block intervals, '
              'giving 8,256 per user and 792,576 across 96. D averages clipped absolute SQL maximum errors divided by 32. E averages absolute sample errors.',
              f"- SQLite checked {s['sqlite']['PROSP96']['decoded_maxima']:,} prospective decoded maxima. "
              f"Mismatch count {s['sqlite_mismatches']}, maximum difference {s['sqlite_max_abs_diff']}. "
              f"Round-trip and block permutation maximum errors were {s['roundtrip_max_abs_diff']} and {s['block_permutation_max_abs_diff']}. "
              'Only C_0 uses past blocks at encoding.',
              f"- Exact versus greedy had {s['exact_violations']} surrogate violations, including "
              f"{s['checks']['PROSP96/full']['subvectors']:,} full-range prospective subvectors tested. "
              'R15 weighted Lloyd training precedes endpoint reservations in both books. The native range is CAL support, not a historical rerun.',
              '- The tree sends 26 topology and 38 value bits. The scalar coder sends a 4-bit pattern and 60 value bits, '
              'minimizing true local range loss over 16 DP-trained profiles with nearest scalar encoding. '
              'Oracle-Alloc-64 optimizes a weighted surrogate with uncharged widths and is ineligible.',
              '- The primary panel retains all six valid classical methods. Matched results also restrict to methods under the common CAL and deployment ceiling. '
              'The timing CSV gives algorithmic operation counts for the stated kernels only and cumulative process peak RSS. '
              'Latency includes framing and reconstruction, with 15 samples maximum buffering.',
              '- WISDM used subjects 1633–1650 only, averaging A and B per subject. The first 129 contiguous records give 128 gaps in µs and 128 endpoint magnitudes in mm/s². '
              'Both use log₂(1 + value) clipped to [0,32] with frozen full-range tables.',
              f"- CPU {s['total_cpu_seconds']:.3f} s and wall {s['wall_seconds']:.3f} s at reporting, including a conservative 4 s preflight allowance. GPU 0.00 minutes. "
              'All results concern the registered development populations only.']
    with open('REPORT.md','w') as f:
        f.write('\n'.join(lines)+'\n')

def main():
    global lib,star,ceiling,workloads
    lib=compile_kernels()
    cm,pm=json.loads(read(CM)),json.loads(read(PM))
    assert cm['raw_gz_sha256']==pm['raw_gz_sha256'] and not any(pm['overlap_checks'].values())
    assert '#256..#351' in pm['selection_rule']
    old=cm['splits']
    ids=old['CAL32']['user_ids']+old['DEV_SCREEN96']['user_ids']+pm['user_ids']
    assert len(set(ids))==224 and sorted(ids,key=lambda u:sha(('R15_GOWALLA_V1:'+u).encode()))==ids
    assert len(I)==8256 and len(R)==136 and (I//16==J//16).sum()==1088
    summary.update(inputs_sha256={os.path.basename(p):sha(read(p)) for p in [__file__,CM,PM,WM,REF,REVIEW]},
        intervals=dict(gaps=128,blocks=8,block_length=16,within_per_block=136,within=1088,cross=7168,
                       per_user=8256,prospective=792576,T=32),
        integrity=dict(cal_sha256=old['CAL32']['npz_sha256'],prospective_sha256=pm['npz_sha256'],
                       ranks=[256,351],historical_ID_overlap=0,manifest_overlap=pm['overlap_checks'],
                       sealed_overlap_source='manifest only',locked_opens=0),
        system=dict(cpu=cpu,architecture=os.uname().machine,python=sys.version,numpy=np.__version__,
                    sqlite=sqlite3.sqlite_version,threads=1,batch=1,precision='float64',
                    clock='thread_time_ns',order='cyclic panel offset by stream index',warmup='10 passes on CAL32',
                    max_buffered_samples=15,compiler='gcc -O3 -march=native -ffp-contract=off'),
        wire=dict(payload_bits=64,header_bits=64,total_bits=128,packets=4,bytes_per_packet=4,
                  header='block byte, fragment byte',oracle_deployable=False,permutation=PERM),
        rules=dict(ties='first maximum, lower scalar, stable stage-1 distance then index, first stage-2 index',
                   eligibility='All six wire-valid classical and separately CAL + deployment p95 matched',
                   range_order=['full','extrap','native'],bootstrap_unit='whole user or subject',
                   zero_denominator='no relative PASS',training_seed=SEED))
    stage('calibration')
    _,x=data(CAL,old['CAL32'],32)
    w=multiplicity(x)
    books=vector_fit(x,w)
    summary['R15_Lloyd_sha256']=sha(books.tobytes())
    common=coarse_fit(x)
    fits={}
    for cond,hi in [('full',32.),('extrap',25.8),('native',float(x.max()))]:
        F=fits[cond]=Tables(x,w,hi,books,*common)
        summary['calibration'][cond]=optimize(F,x)
    digest=seal(fits)
    # Independent direct beam check (including stage-1 order) on a CAL block.
    z=x[0,:16]
    for cond,F in fits.items():
        weights=mult16(z).reshape(4,4)
        for b,m in RV.items():
            y=np.empty(16)
            wire=block(m,z,F,y,None,None)
            for j,(v,wt) in enumerate(zip(z.reshape(4,4),weights)):
                order=np.argsort((abs(F.book[0]-v)*wt).sum(1),kind='stable')[:b]
                vals=(F.book[0,order,None,:]+F.book[1]).clip(0,F.hi)
                ix=((abs(vals-v)*wt).sum(2)).argmin()
                assert wire[2*j:2*j+2]==bytes((order[ix//256],ix%256))
    dcal={}
    for cond,F in fits.items():
        rec=run_panel('CAL32',cond,x,F,PANEL,10)
        dcal[cond]=score('CAL32/'+cond,x,rec)
        print('CAL',cond,usage(),flush=True)
    ceiling=2*p95['CAL32','full',TREE]
    feasible=[b for b in BEAMS if p95['CAL32','full',RV[b]]<=ceiling]
    assert feasible
    star=min(feasible,key=lambda b:(dcal['full'][RV[b]].mean(),b))
    BEAM[UN]=star
    for cond,F in fits.items():
        rec=run_panel('CAL32',cond,x,F,[UN],10)
        dcal[cond].update(score('CAL32/'+cond+'/unweighted',x,rec))
    summary.update(beam=star,ceiling_ms=ceiling,eligible_beams=feasible,tables_sha256=digest,
                   CAL_D={k:{m:v.mean() for m,v in d.items()} for k,d in dcal.items()},
                   CAL_full_p95_ms={m:p95['CAL32','full',m] for m in PANEL+[UN]},
                   status='FROZEN_BEFORE_PROSP96',freeze_cpu_s=usage()[0])
    assert digest==seal(fits) and not events
    output('summary.json',summary)
    print('FROZEN',star,ceiling,digest,usage(),flush=True)
    stage('prospective')
    allowed.add(PRO)
    ids,x=data(PRO,pm,96)
    allowed.remove(PRO)
    tail=x.max(1)>21.5
    groups={'ALL':np.ones(96,bool),'IN':~tail,'TAIL':tail}
    summary['cohorts']={k:int(v.sum()) for k,v in groups.items()}
    assert summary['cohorts']=={'ALL':96,'IN':87,'TAIL':9}
    pred={}
    for cond,F in fits.items():
        rec=run_panel('PROSP96',cond,x,F,PANEL+[UN])
        rec[ORACLE]=oracle(x,F)
        pred.update({(cond,m):y for m,y in rec.items()})
    loss=score('PROSP96',x,pred)
    rows=[]
    tests={}
    for (cond,m),y in pred.items():
        err=abs(y-x).mean(1)
        for i,u in enumerate(ids):
            rows.append(dict(rank=256+i,user_id=u,stratum='TAIL' if tail[i] else 'IN',
                max_gap=x[i].max(),condition=cond,method=m,beam=BEAM.get(m,''),selected=m==RV[star],
                deployable=m!=ORACLE,D_u=loss[cond,m][i],E_u=err[i]))
    csvout('per_user_prosp96.csv',rows)
    for cond in fits:
        for k,mask in groups.items():
            tests[cond+'/'+k]=({m:v[mask] for (c,m),v in loss.items() if c==cond},'PROSP96',cond)
    print('PROSP96',usage(),cost,flush=True)
    stage('transfer')
    subjects,workloads=wisdm()
    rows=[]
    for domain,x in workloads.items():
        rec=run_panel(domain,'full',x,fits['full'],PANEL+[UN])
        rec[ORACLE]=oracle(x,fits['full'])
        vals=score(domain,x,rec)
        avg={}
        for m,y in rec.items():
            pair=vals[m].reshape(18,2)
            avg[m]=pair.mean(1)
            err=abs(y-x).mean(1).reshape(18,2).mean(1)
            for i,u in enumerate(subjects):
                rows.append(dict(subject=u,workload=domain,condition='full',method=m,
                    beam=BEAM.get(m,''),selected=m==RV[star],deployable=m!=ORACLE,
                    D_A=pair[i,0],D_B=pair[i,1],D_subject=avg[m][i],E_subject=err[i]))
        tests[domain]=(avg,domain,'full')
    csvout('per_subject_wisdm_ood.csv',rows)
    print('WISDM',usage(),flush=True)
    stage('inference')
    for row in bench:
        m,c=row['method'],row['condition']
        row.update(ceiling_ms=ceiling,within_ceiling=row['encoder_p95_ms']<=ceiling,
                   selected=m==RV[star],beam=BEAM.get(m,''),CAL_D=np.mean(dcal[c][m]))
    csvout('timing_benchmarks.csv',bench)
    for k,(d,domain,cond) in tests.items():
        matched=[m for m in CLASSICAL if max(p95['CAL32',cond,m],p95[domain,cond,m])<=ceiling]
        summary['statistics'][k]=infer(d,matched,'subject' if k in workloads else 'user')
    summary.update(frozen_unchanged=digest==seal(fits),status='COMPLETE',peak_process_KiB=resource.getrusage(0).ru_maxrss)
    adjudicate()
    for _ in range(2):
        stage('inference')
        summary['stage_cpu_seconds']=cost.copy()
        summary['total_cpu_seconds'],summary['wall_seconds']=usage()
        report()
        output('summary.json',summary)
    print(summary['gates'],summary['verdict'],usage(),flush=True)

if __name__=='__main__':
    main()
