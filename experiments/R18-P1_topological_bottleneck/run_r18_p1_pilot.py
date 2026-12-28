"""Run from this directory with the authorized interpreter, -I -B, no -O."""
import os, sys, time, resource, atexit
assert __debug__
ROOT = os.getcwd()
assert ROOT.endswith('/experiments/R18-P1_topological_bottleneck')
CACHE = os.path.abspath('../../../.semcom_lead_cache')
MAN = os.path.abspath('../../rounds/R18/manifests/aws_terrain_r18_pilot_manifest.json')
IDS = 'N39W106 N38W107 N44W111 N46E008 N36W112 N35E139'.split()
FILES = {i:f'{CACHE}/datasets_r18/aws_terrain_srtm1/{i}.hgt.gz' for i in IDS}
os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=CACHE+'/tmp', OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
events = []
# Deny all data paths except exactly the seven authorized files. CPython
# doesn't reliably emit stat events, so wrap both stat entry points too.
RUNTIME = sys.prefix.split('/envs/')[0]
assert RUNTIME.endswith('var_comm_runtime_20261010')
deny = ('confirm','locked','uci har dataset/test','gowalla-r15','playroom',
        'recycle','teddy','vintage','cord-v2-test100','funsd-te50','fsdd-hold')
local = ('merge_tree_fast.c','merge_tree_fast.so','run_r18_p1_pilot.py',
         'pilot_summary.json','PILOT_REPORT.md','pilot_per_tile.csv','cpu_seconds.log')
allowed = {MAN,*FILES.values(),*(ROOT+'/'+f for f in local)}
ancestors={os.path.dirname(p) for p in allowed}
for _ in range(15): ancestors.update([os.path.dirname(p) for p in ancestors])
def check(event, path):
    if isinstance(path,int) or path is None: return
    p=os.path.abspath(os.fsdecode(path))
    if event!="open" and p in ancestors: return
    if any(t in p.casefold() for t in deny) or not (
        p in allowed or p==ROOT or p==RUNTIME or p.startswith(
          (RUNTIME+'/', '/usr/', '/lib/', '/lib64/', '/etc/', '/proc/', '/dev/', '/sys/'))):
        events.append((event,p))
        raise PermissionError(p)
def hook(event,args):
    if event in ('open','os.stat','os.lstat'): check(event,args[0])
sys.addaudithook(hook)
def guarded(fn):
    def stat(path,*a,**kw):
        check('os.'+fn.__name__,path)
        return fn(path,*a,**kw)
    return stat
os.stat,os.lstat=guarded(os.stat),guarded(os.lstat)
def cpu():
    c=resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time()+c.ru_utime+c.ru_stime
try:
    with open('cpu_seconds.log') as f: prior=sum(float(l.split()[0]) for l in f)
except FileNotFoundError: prior=0.
@atexit.register
def ledger():
    print('process + children CPU',cpu(),'prior',prior,'firewall',events[:5],flush=True)
    with open('cpu_seconds.log','a') as f: print(cpu(),sys.argv[1:],len(events),file=f)
resource.setrlimit(resource.RLIMIT_CPU,(int(890-prior),int(895-prior)))
import subprocess, ctypes as ct, struct, json, gzip, io, hashlib, csv, heapq
import zlib, bz2, lzma, itertools, collections, signal
import numpy as np
from scipy.fft import dctn,idctn
from PIL import Image, PngImagePlugin, WebPImagePlugin

def sha(data): return hashlib.sha256(data).hexdigest()
def read(p):
    with open(p,'rb') as f:return f.read()
def compile_lib():
    # Object in anonymous memory: the specified disk temp area is read-only.
    fd=os.memfd_create('merge.o')
    obj=f'/proc/self/fd/{fd}'
    asm=subprocess.check_output(['/usr/bin/gcc','-Wall','-Wextra','-O3','-fPIC',
                                 '-pipe','-S','merge_tree_fast.c','-o','-'])
    subprocess.run(['/usr/bin/as','-o',obj],input=asm,pass_fds=(fd,),check=True)
    subprocess.run(['/usr/bin/gcc','-shared','-fPIC','-O3',obj,'-o','merge_tree_fast.so'],
                   pass_fds=(fd,),check=True)
    os.close(fd)
    global lib
    lib=ct.CDLL('./merge_tree_fast.so')
    I,V=ct.c_int,ct.c_void_p
    lib.sweep.argtypes=[V,V,I,V,V,V]
    lib.paths.argtypes=[I,V,I,V,V]
    lib.med_decode.argtypes=[V]
    lib.med_decode.restype=None
def ptr(x):
    if x is None:return None
    assert x.flags.c_contiguous and x.dtype in (np.int32,np.int64)
    return x.ctypes.data
def sweep(x,t,mst=None,mass=None):
    assert x.shape==(256,256) and t.ndim==1 and x.dtype==t.dtype==np.int32
    h=np.empty((len(t),len(t)),np.int32)
    assert lib.sweep(ptr(x),ptr(t),len(t),ptr(h),ptr(mst),ptr(mass))==65535
    return h
def paths(edges,pairs):
    p=np.ascontiguousarray(pairs,np.int32)
    ans=np.empty(len(p),np.int32)
    assert lib.paths(len(edges)+1,ptr(edges),len(p),ptr(p),ptr(ans))==0
    return ans

def load():
    m=json.loads(read(MAN))
    assert [d['tile_id'] for d in m['tiles']]==IDS and not m['overlap_with_17_locked_holdouts']
    tiles=[]
    for j,d in enumerate(m['tiles']):
        gz=read(FILES[IDS[j]])
        assert sha(gz)==d['gz_sha256'] and len(gz)==d['gz_bytes']
        x=np.frombuffer(gzip.decompress(gz),'>i2').reshape(3601,3601)[1672:1928,1672:1928].copy()
        assert d['crop_origin']==[1672]*2 and d['crop_shape']==[256]*2
        assert d['stratum']==('ordinary_mountain' if j<4 else 'transfer_stratum')
        assert -32768 not in x and (x.min(),x.max())==(d['crop_min_m'],d['crop_max_m'])
        assert d['crop_sha256'] in (sha(x.tobytes()),sha(x.astype('<i2').tobytes()))
        tiles.append(x.astype(np.int32))
    return tiles
def block(p):return (p//2048)*32+(p%256)//8
def pairs(t):
    i,j=np.triu_indices(len(t),1)
    ok=np.maximum(abs(t[i]//256-t[j]//256),abs(t[i]%256-t[j]%256))>=64
    return i[ok],j[ok]
rng=np.random.default_rng
def protocol():
    r=rng(1801)
    reserved=r.choice(1024,128,replace=False)
    rx=np.array([(b//32*8+u//8)*256+b%32*8+u%8 for b in reserved
                 for u in r.choice(64,2,replace=False)],np.int32)
    assert len(np.unique(rx))==256 and np.all(np.bincount(block(rx),minlength=1024)[reserved]==2)
    pool=np.flatnonzero(~np.isin(block(np.arange(65536)),reserved))
    probes=[]
    for seed in (1811,1812):
        g=rng(seed)
        t=g.choice(pool,64,replace=False).astype(np.int32)
        ij=pairs(t)
        subset=g.choice(len(ij[0]),64,replace=False)
        assert not np.intersect1d(rx,t).size
        probes.append((t,ij,subset))
    return np.setdiff1d(np.arange(1024),reserved),rx,probes

def dijkstra(x,start):
    # Independent label setting over original vertices, incl. negative heights.
    z=x.ravel().tolist()
    best=[10**9]*65536
    best[start]=z[start]
    q=[(z[start],start)]
    while q:
        v,p=heapq.heappop(q)
        if v!=best[p]:continue
        for a in (p-256,p+256,p-1,p+1):
            if 0<=a<65536 and abs(a%256-p%256)<=1:
                w=max(v,z[a])
                if w<best[a]:
                    best[a]=w
                    heapq.heappush(q,(w,a))
    return np.array(best)

def reference(x,rx):
    mst=np.empty((65535,3),np.int32)
    h=sweep(x,rx,mst)
    ii,jj=pairs(rx)
    alt=paths(mst,np.column_stack((rx[ii],rx[jj])))
    assert np.array_equal(alt,h[ii,jj])
    diffs=[]
    for s in (0,64,128,192):
        sel=np.maximum(abs(rx//256-rx[s]//256),abs(rx%256-rx[s]%256))>=64
        d=dijkstra(x,int(rx[s]))
        diffs.extend(abs(d[rx[sel]]-h[s,sel]).tolist())
    start=time.process_time()
    for _ in range(100):sweep(x,rx)
    ms=10*(time.process_time()-start)
    assert len(diffs)>=64
    return h[ii,jj],dict(dijkstra_checks=len(diffs),max_abs_diff_m=max(diffs),mean_sweep_ms=ms)

# Systematic polynomial evaluation RS(10,8) at field points 0..9.
def field():
    ex=[1]
    for _ in range(254):
        a=2*ex[-1]
        ex.append(a^0x11d if a>=256 else a)
    assert len(set(ex))==255
    log={x:i for i,x in enumerate(ex)}
    return [bytes(ex[(log[a]+log[b])%255] if a*b else 0 for b in range(256)) for a in range(256)]
mul=field()
def lagrange(ids,x):
    c=[]
    for i in ids:
        a=b=1
        for j in ids:
            if i!=j:a,b=mul[a][x^j],mul[b][i^j]
        c.append(mul[mul[b].index(1)][a])
    return c
def combine(data,c):
    v=0
    for pkt,k in zip(data,c):v^=int.from_bytes(pkt.translate(mul[k]),'little')
    return v.to_bytes(1024,'little')
parity=[lagrange(range(8),x) for x in (8,9)]
patterns=[]
for erasures in itertools.combinations(range(10),2):
    ids=tuple(i for i in range(10) if i not in erasures)
    patterns.append((ids,[(x,lagrange(ids,x)) for x in erasures if x<8]))
def wire_encode(src):
    data=[src[i:i+1024] for i in range(0,8192,1024)]
    ten=data+[combine(data,c) for c in parity]
    return b''.join(struct.pack('<2sBBI',b'18',1,i,zlib.crc32(d))+d for i,d in enumerate(ten))
def recover(packets,ids,missing):
    data=[None]*10
    for pkt in packets:
        magic,ver,i,crc=struct.unpack('<2sBBI',pkt[:8])
        assert magic==b'18' and ver==1 and len(pkt)==1032 and crc==zlib.crc32(pkt[8:])
        data[i]=pkt[8:]
    keep=[data[i] for i in ids]
    for i,c in missing:data[i]=combine(keep,c)
    return b''.join(data[:8])
def transport(raw):
    assert len(raw)<=8192
    src=raw.ljust(8192,b'\0')
    wire=wire_encode(src)
    assert len(wire)==10320
    packets=[wire[i:i+1032] for i in range(0,10320,1032)]
    digest=sha(src)
    for ids,missing in reversed(patterns):
        decoded=recover([packets[i] for i in ids],ids,missing)
        assert decoded==src and sha(decoded)==digest
    return decoded,digest,sha(wire)

# Shared fixed 64-byte header. One byte selects codec. 0..7 block modes,
# 8 MED, 9 PNG, 10 WebP, 11 Haar, 12 DCT, 13 tree, 14 horizontal delta.
FMT='<B4shhHHHHIBBHH4h'
def packet(mode,x,data,q=1,entropy=0,n=0,seed=0,config=0,rep=0,book=(0,0,0,0)):
    head=struct.pack(FMT,mode,b'P18a',x.min(),x.max(),256,256,q,n,len(data),
                     entropy,config,seed,rep,*book)
    return head.ljust(64,b'\0')+data
def pack(v,bits):
    v=np.asarray(v).ravel()
    assert v.min()>=0 and v.max()<1<<bits
    return np.packbits((v[:,None]>>np.arange(bits-1,-1,-1))&1).tobytes()
def unpack(data,bits,n):
    a=np.unpackbits(np.frombuffer(data,np.uint8))[:n*bits].reshape(n,bits)
    return a @ (1<<np.arange(bits-1,-1,-1,dtype=np.int32))
def dequant(v,lo,hi,scale):
    return lo+np.rint(v.astype(float)*(hi-lo)/scale).astype(np.int32)
def blocks(x):
    return x.reshape(32,8,32,8).transpose(0,2,1,3).reshape(1024,8,8)
def image(b):
    return b.reshape(32,32,8,8).transpose(0,2,1,3).reshape(256,256)
def bilinear(v,lo,hi):
    c=lo+v.reshape(64,64)*(float(hi-lo)/1023)
    u=np.clip((np.arange(256)-1.5)/4,0,63)
    i=u.astype(int)
    f=u-i
    for _ in range(2):c=(c[:,i]*(1-f)+c[:,np.minimum(i+1,63)]*f).T
    return np.ascontiguousarray(np.rint(c),np.int32)
def coarse(x):return x.reshape(64,4,64,4).mean((1,3))
def base(x):
    v=np.rint((coarse(x)-x.min())*1023/np.ptp(x)).astype(np.int32)
    b=bilinear(v,x.min(),x.max())
    return pack(v,10),b,blocks(np.clip(x-b,-127,127)).astype(np.int8)
def block_packet(x,mode,buf,res,sel,seed,config,rep):
    data=buf+np.array(sel,'<u2').tobytes()+res[sel].tobytes()
    assert len(sel)==len(set(sel))==(0 if mode==0 else 45)
    return packet(mode,x,data,n=len(sel),seed=seed,config=config,rep=rep)

def haar(x,inv=False):
    a=x.astype(float)
    for n in ([2,4,8,16,32,64,128,256] if inv else [256,128,64,32,16,8,4,2]):
        for b in ((a.T,a) if inv else (a,a.T)):
            view=b[:n,:n]
            u,v=(np.split(view,2,axis=1) if inv else (view[:,::2],view[:,1::2]))
            s,d=(u+v)/np.sqrt(2),(u-v)/np.sqrt(2)
            if inv:view[:,::2],view[:,1::2]=s,d
            else:view[:,:n//2],view[:,n//2:]=s,d
    return a
def transform(x,mode,inv=False):
    return haar(x,inv) if mode==11 else (idctn if inv else dctn)(x,norm='ortho',workers=1)
def predict(x):
    p=np.pad(x,((1,0),(1,0)))
    a,b,c=p[1:,:-1],p[:-1,1:],p[:-1,:-1]
    return x-np.clip(a+b-c,np.minimum(a,b),np.maximum(a,b))
def entropy_encode(v,full=False):
    # Zigzag, planar little-endian bytes keep small residuals compact.
    w=np.where(v<0,-2*v-1,2*v).astype('<u4')
    data=w.view(np.uint8).reshape(-1,4).T.tobytes()
    choices=[(zlib.compress(data,9),1),(lzma.compress(data,preset=4),2)]
    if full:choices.append((bz2.compress(data),3))
    return choices
def entropy_decode(data,kind):
    raw=(None,zlib.decompress,lzma.decompress,bz2.decompress)[kind](data)
    w=np.frombuffer(raw,np.uint8).reshape(4,-1).T.copy().view('<u4').reshape(256,256).astype(np.int32)
    return np.where(w&1,-1-w//2,w//2).astype(np.int32)
def raster_inverse(mode,v,q,lo,hi):
    if mode==8:
        z=v.copy()
        lib.med_decode(ptr(z))
        return np.clip(z*q+lo,lo,hi)
    if mode==14:return v.cumsum(axis=1,dtype=np.int32)+lo
    return np.ascontiguousarray(np.clip(np.rint(transform(v*q,mode,True))+lo,lo,hi),np.int32)
def pic(data,mode):
    with Image.open(io.BytesIO(data),formats=['PNG' if mode==9 else 'WEBP']) as im:
        a=np.array(im,dtype=np.int32)
    if mode==10:a=a[:,:,0]+256*a[:,:,1]
    return np.ascontiguousarray(a.astype(np.int16),np.int32)

DIRECTIONS=np.array([-64,64,-1,1],np.int32)
def tree_decode(data,lo,hi,book):
    parent=unpack(data[:1024],2,4096)
    w=dequant(unpack(data[1024:7167],12,4095),lo,hi,4095)
    child=np.arange(1,4096,dtype=np.int32)
    par=child+DIRECTIONS[parent[1:]]
    assert np.all((par>=0)&(par<4096)) and np.all(abs(par%64-child%64)+abs(par//64-child//64)==1)
    edges=np.column_stack((child,par,w))
    elev=incident(edges)
    elev[:3844]-=np.array(book,np.int32)[unpack(data[7167:],2,3844)]
    z=np.clip(elev.reshape(64,64),lo,hi).repeat(4,0).repeat(4,1)
    return z,edges
def incident(edges):
    a=np.full(4096,2**30,np.int32)
    for col in [0,1]:np.minimum.at(a,edges[:,col],edges[:,2])
    return a
def decode(src):
    mode,magic,lo,hi,H,W,q,n,size,kind,cfg,seed,rep,*book=struct.unpack_from(FMT,src)
    assert magic==b'P18a' and H==W==256 and q>=1 and not any(src[64+size:])
    data=src[64:64+size]
    assert len(data)==size
    if mode<=7:
        assert n==(0 if mode==0 else 45) and size==5120+n*66
        b=blocks(bilinear(unpack(data[:5120],10,4096),lo,hi))
        ids=np.frombuffer(data,'<u2',n,5120)
        assert len(set(ids))==n
        b[ids]+=np.frombuffer(data,np.int8,n*64,5120+2*n).reshape(n,8,8)*q
        z=image(b)
    elif mode==13:return tree_decode(data,lo,hi,book)
    elif mode in (9,10):z=pic(data,mode)
    else:z=raster_inverse(mode,entropy_decode(data,kind),q,lo,hi)
    return z,None

def answer(decoded,t,ij):
    z,edges=decoded
    if edges is None:return sweep(z,t)[ij]
    i,j=ij
    cell=t//1024*64+(t%256)//4
    h=paths(edges,np.column_stack((cell[i],cell[j])))
    return np.maximum(h,np.maximum(z.flat[t[i]],z.flat[t[j]]))

def direct(x):
    cells=x.reshape(64,4,64,4).transpose(0,2,1,3).reshape(-1,16)
    idx=abs(cells-cells.mean(1)[:,None]).argmin(1)
    k=np.arange(4096)
    t=(k//64*1024+k%64*4+idx//4*256+idx%4).astype(np.int32)
    mst=np.empty((65535,3),np.int32)
    sweep(x,np.empty(0,np.int32),mst)
    a=k[k%64!=63]
    ij=np.vstack((np.column_stack((a,a+1)),np.column_stack((k[:-64],k[64:]))))
    w=paths(mst,t[ij])
    assert np.all(w>=x.ravel()[t[ij]].max(1))
    parent=list(range(4096))
    adj=[[] for _ in parent]
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    for e in w.argsort(kind='stable'):
        u,v=ij[e]
        i,j=root(u),root(v)
        if i!=j:
            parent[i]=j
            adj[u].append((v,w[e]))
            adj[v].append((u,w[e]))
    queue=[0]
    dirs=np.zeros(4096,int)
    edges=np.zeros((4095,3),np.int32)
    for u in queue:
        for v,h in adj[u]:
            if u and v==edges[u-1,1]:continue
            queue.append(v)
            dirs[v]=np.flatnonzero(DIRECTIONS==u-v)[0]
            edges[v-1]=v,u,h
    assert len(queue)==4096
    lo,hi=x.min(),x.max()
    levels=np.rint((edges[:,2]-lo)*4095./(hi-lo)).astype(np.int32)
    edges[:,2]=dequant(levels,lo,hi,4095)
    # Fit four signed deviations from minimum incident edge, paying 8 bytes.
    drop=incident(edges)[:3844]-np.rint(cells[:3844].mean(1)).astype(np.int32)
    book=np.rint(np.quantile(drop,[.05,.45,.85,.98])).astype(np.int32)
    for _ in range(10):
        labels=abs(drop[:,None]-book).argmin(1)
        for c in range(4):
            if (labels==c).any():book[c]=round(drop[labels==c].mean())
    data=pack(dirs,2)+pack(levels,12)+pack(labels,2)
    raw=packet(13,x,data,book=book)
    assert len(raw)==8192
    return raw,edges

names=['Base-Only','SSE-Rank','GradCurv-Rank','Topo-Heuristic','Topo-CF',
       'Topo-Greedy','Matched-Perm','Random-45']
classics=['Pred-Lossless','Pred-NearLossless','Haar-2D','DCT-2D','Direct-MST-Tree','Adaptive-BestClassical']
def classic(x,probes):
    start=cpu()
    sizes={}
    loss=[]
    times={}
    streams={}
    sizes['lossless']={}
    for mode,v in [(8,predict(x-x.min())),(14,np.diff(x-x.min(),axis=1,prepend=np.int32(0)))]:
        for data,kind in entropy_encode(v,True):
            raw=packet(mode,x,data,entropy=kind)
            assert np.array_equal(decode(raw)[0],x)
            sizes['lossless'][('MED' if mode==8 else 'Delta')+'-'+['','zlib','lzma','bz2'][kind]]=len(raw)
            loss.append(raw)
    u=x.astype('<u2')
    for mode,pixels,fmt,opts in [
        (9,u,'PNG',dict(optimize=True)),
        (10,np.stack([u%256,u//256,np.zeros_like(u)],axis=2).astype(np.uint8),'WEBP',
            dict(lossless=True,method=6,quality=100))]:
        f=io.BytesIO()
        Image.fromarray(pixels).save(f,format=fmt,**opts)
        raw=packet(mode,x,f.getvalue())
        assert np.array_equal(decode(raw)[0],x)
        sizes['lossless'][fmt]=len(raw)
        loss.append(raw)
    best=min(loss,key=len)
    if len(best)<=8192:streams[classics[0]]=best
    times[classics[0]]=cpu()-start
    for name,mode in zip(classics[1:4],[8,11,12]):
        tick=cpu()
        sizes[name]={}
        a=x-x.min()
        if mode!=8:a=transform(a,mode)
        for q in ([1,2,3,4,5,6,8,10,12,16] if mode==8 else range(1,1025)):
            v=np.ascontiguousarray(np.rint(a/q),np.int32)
            if mode==8:v=predict(v)
            variants=[packet(mode,x,d,q=q,entropy=k) for d,k in entropy_encode(v)]
            sizes[name][q]=list(map(len,variants))
            raw=min(variants,key=len)
            if len(raw)<=8192:
                z=decode(raw)[0]
                assert np.array_equal(z,raster_inverse(mode,v,q,x.min(),x.max()))
                if mode==8:assert abs(z-x).max()<=q/2
                streams[name]=raw
                break
        times[name]=cpu()-tick
    tick=cpu()
    tree,expected=direct(x)
    assert np.array_equal(decode(tree)[1],expected)
    streams[classics[4]]=tree
    times[classics[4]]=cpu()-tick
    # The mode byte already present in every source is the adaptive switch.
    t,ij,_=probes[0]
    target=sweep(x,t)[ij]
    scores={name:float(abs(answer(decode(raw),t,ij)-target).mean()) for name,raw in streams.items()}
    pick=classics[0] if classics[0] in streams else min(scores,key=scores.get)
    streams[classics[-1]]=streams[pick]
    times[classics[-1]]=cpu()-start
    sizes.update(sender_scores=scores,adaptive_pick=pick)
    return streams,times,sizes

def region(b):
    i,j=divmod(int(b),32)
    return np.s_[8*i:8*i+8,8*j:8*j+8]
def rank(candidates,score,gain):
    return candidates[np.lexsort((candidates,-gain[candidates],-score[candidates]))]
def quantiles(idx,v):
    a=np.zeros(1024,int)
    a[idx[np.argsort(v[idx],kind='stable')]]=np.arange(len(idx))*4//len(idx)
    return a
def score_all(x,b,res,probes):
    # Shared exact raster sweep for all four predeclared sender statistics.
    t,inv=np.unique(np.concatenate([p[0] for p in probes]),return_inverse=True)
    ij=tuple(np.concatenate([inv[64*k+p[1][d]] for k,p in enumerate(probes)]) for d in (0,1))
    split=len(probes[0][1][0])
    tgt=sweep(x,t)[ij]
    def loss(y):
        e=abs(sweep(y,t)[ij]-tgt)
        a,c=e[:split],e[split:]
        return np.array([a.sum(),c.sum(),a[probes[0][2]].sum(),c[probes[1][2]].sum()])
    orig=loss(b)
    scores=np.empty((4,1024),np.int64)
    y=b.copy()
    for k in range(1024):
        r=region(k)
        y[r]+=res[k]
        scores[:,k]=orig-loss(y)
        y[r]=b[r]
    return scores
def greedy(x,b,res,order,probe):
    # Refresh the first 64 remaining CF candidates at each of 44 later steps.
    t,ij,_=probe
    target=sweep(x,t)[ij]
    y=b.copy()
    todo=list(order)
    chosen=[todo.pop(0)]
    y[region(chosen[0])]+=res[chosen[0]]
    for _ in range(44):
        def loss(k):
            r=region(k)
            y[r]+=res[k]
            e=abs(sweep(y,t)[ij]-target).sum()
            y[r]-=res[k]
            return e
        k=min(todo[:64],key=loss)
        todo.remove(k)
        chosen.append(k)
        y[region(k)]+=res[k]
    return chosen

scopes=['primary','unrestricted']
def selection_arms(x,allowed_blocks,probes):
    tick=cpu()
    buf,b,res=base(x)
    base_time=cpu()-tick
    err=blocks(x-b).astype(np.int64)
    energy=(err**2).sum((1,2))
    gain=energy-((err-res)**2).sum((1,2))
    sse_time=cpu()-tick
    start=cpu()
    dy,dx=np.gradient(x.astype(float))
    pad=np.pad(x,1,mode='edge')
    lap=pad[2:,1:-1]+pad[:-2,1:-1]+pad[1:-1,2:]+pad[1:-1,:-2]-4*x
    grad=blocks(dx**2+dy**2).sum((1,2))
    geometry=grad+blocks(lap.astype(float)**2).sum((1,2))
    geom_time=cpu()-start+base_time
    start=cpu()
    mass=np.zeros(1024,np.int64)
    sweep(x,np.empty(0,np.int32),mass=mass)
    assert mass.sum()==65535*65536//2
    mass_time=cpu()-start+sse_time
    start=cpu()
    scores=score_all(x,b,res,probes)
    cf_time=cpu()-start+sse_time
    packets=[]
    for scope,cand in zip(scopes,(allowed_blocks,np.arange(1024))):
        def save(mode,selected,cost,seed=0,config=0,rep=0):
            now=cpu()
            sel=list(selected)
            assert np.isin(sel,cand).all()
            raw=block_packet(x,mode,buf,res,sel,seed,config,rep)
            enc=cost+cpu()-now
            y=b.copy()
            for k in sel:y[region(k)]+=res[k]
            assert np.array_equal(decode(raw)[0],y)
            tag=names[mode]
            if mode==4:
                if config==2:tag+='-64pairs'
                if seed==1812:tag+='-B'
            packets.append((scope,tag,rep,raw,enc))
        save(0,[],base_time)
        for m,v,elapsed in ((1,gain,sse_time),(2,geometry,geom_time),(3,mass,mass_time)):
            now=cpu()
            ids=rank(cand,v,gain)[:45]
            save(m,ids,elapsed+cpu()-now)
        for k,score in enumerate(scores):
            now=cpu()
            order=rank(cand,score,gain)
            save(4,order[:45],cf_time+cpu()-now,1811+k%2,1+k//2)
            if k==0:primary=order
        start=cpu()
        ids=greedy(x,b,res,primary,probes[0])
        save(5,ids,cf_time+cpu()-start,1811,1)
        start=cpu()
        group=4*quantiles(cand,energy)+quantiles(cand,grad)
        strata=[np.flatnonzero(group[primary]==g) for g in range(16)]
        prep=cf_time+geom_time+cpu()-start
        for j in range(32):
            now=cpu()
            gen=rng(1820+j)
            shuffled=primary.copy()
            for positions in strata:shuffled[positions]=gen.permutation(primary[positions])
            assert np.array_equal(group[shuffled],group[primary])
            save(6,shuffled[:45],prep+cpu()-now,1811,1,1820+j)
            now=cpu()
            ids=rng(1920+j).choice(cand,45,replace=False)
            save(7,ids,base_time+cpu()-now,rep=1920+j)
    return packets

def measure(tile,scope,tag,rep,raw,enc,x,rx,ij,ref,attempt=None):
    row=dict(tile=tile,stratum='transfer' if tile in IDS[4:] else 'ordinary',
             scope=scope,arm=tag,replicate_seed=rep or '',status='OK' if raw else 'NO_FIT',
             attempted_bytes=attempt or len(raw),encode_cpu_s=enc)
    if raw is None:return dict(row,runtime_cpu_s=enc)
    tick=cpu()
    src,src_hash,wire_hash=transport(raw)
    mid=cpu()
    obj=decode(src)
    est=answer(obj,rx,ij)
    end=cpu()
    check=decode(raw.ljust(8192,b'\0'))
    assert all(np.array_equal(a,b) for a,b in zip(obj,check))
    e=abs(est-ref)
    mode,_,_,_,_,_,q,n,_,kind,cfg,seed,*_=struct.unpack_from(FMT,src)
    max_abs=int(abs(obj[0]-x).max())
    if mode in (8,9,10,14):
        assert max_abs<=q/2 and e.max()<=q/2
    return dict(row,mode=mode,config=cfg,probe_seed=seed or '',blocks=n,q=q,entropy=kind,
                used_bytes=len(raw),source_bytes=len(src),wire_bytes=10320,
                source_sha256=src_hash,wire_sha256=wire_hash,
                decoded_sha256=sha(b''.join(a.tobytes() for a in obj if a is not None)),
                pairs=len(e),mae_m=float(e.mean()),p99_m=float(np.percentile(e,99)),
                bottleneck_rmse_m=float(np.sqrt(np.mean(e.astype(float)**2))),
                elevation_rmse_m=float(np.sqrt(np.mean((obj[0].astype(float)-x)**2))),
                elevation_max_error_m=max_abs,nonzero_error_fraction=float((e>0).mean()),
                query_failure_rate=float((~np.isfinite(est)).mean()),
                transport_audit_cpu_s=mid-tick,decode_query_cpu_s=end-mid,
                runtime_cpu_s=enc+end-tick)

def aggregate(rows,checks,sizes):
    groups=collections.defaultdict(list)
    for r in rows:
        if r['status']=='OK':groups[r['scope'],r['arm'],r['tile']].append(r)
    arms=list(dict.fromkeys(r['arm'] for r in rows))
    def mean(a):return float(np.mean(a))
    L={}
    per={}
    for scope in scopes:
        per[scope]={}
        L[scope]={}
        for arm in arms:
            vals={}
            for i in IDS:
                group=groups[scope,arm,i]
                assert len(group)==(32 if arm in names[6:] else 1) or (not group and arm in classics[:2])
                if group:vals[i]=mean([r['mae_m'] for r in group])
            per[scope][arm]=vals
            L[scope][arm]=mean(list(vals.values())) if len(vals)==6 else None
    p,u=(L[k] for k in scopes)
    pv=per['primary']
    s,t,m=p['SSE-Rank'],p['Topo-CF'],p['Matched-Perm']
    def improvement(a,b):return 1-a/b if b else None
    wins=[i for i in IDS if pv['Topo-CF'][i]<pv['SSE-Rank'][i]]
    transfer=lambda a:mean([pv[a][i] for i in IDS[4:]])
    tr=improvement(transfer('Topo-CF'),transfer('SSE-Rank'))
    un=improvement(u['Topo-CF'],u['SSE-Rank'])
    retention=(s-m)/(s-t) if s!=t else None
    eligible={k:p[k] for k in classics if p[k]!=None}
    bypass=[k for k,v in eligible.items() if v<=t]
    gain={scope:{a:improvement(v,L[scope]['SSE-Rank']) for a,v in L[scope].items()
                 if a.startswith('Topo-CF')} for scope in scopes}
    flips={scope:{tag:bool(np.sign(gain[scope][tag])!=np.sign(gain[scope][tag+'-B']))
             for tag in ['Topo-CF','Topo-CF-64pairs']} for scope in scopes}
    diff=max(c['max_abs_diff_m'] for c in checks.values())
    ok=[r for r in rows if r['status']=='OK']
    wire_ok=all(r['used_bytes']<=8192 and r['source_bytes']==8192 and
                r['wire_bytes']==10320 and not r['query_failure_rate'] for r in ok)
    outcomes=dict(S1_Accounting=not wire_ok or bool(events),
                  S2_Classical_Bypass=bool(bypass) or p[classics[0]]!=None,
                  S3_Insufficient_Effect=improvement(t,s)<.1 or len(wins)<4,
                  S4_Mechanism_Failure=(retention!=None and retention>=.5) or improvement(t,m)<.05,
                  S5_Transfer_and_Unrestricted=tr<=0 or un<=0,
                  S6_Compute_and_Stability=prior+cpu()>900 or diff!=0 or any(flips['primary'].values()))
    stops={k:'STOP' if v else 'PASS' for k,v in outcomes.items()}
    envelope={i:min((pv[k][i],k) for k in classics[:-1] if i in pv[k]) for i in IDS}
    return dict(PILOT_VERDICT='KILL_STOP' if any(outcomes.values()) else 'PASS_STAGE_1',
        stops=stops,eligible_classical=eligible,bypass_at_or_below_topo=bypass,
        oracle_diagnostic=dict(per_tile=envelope,mean=mean([v[0] for v in envelope.values()])),
        mae_m=L,tile_mae_m=per,improvement_vs_primary={k:improvement(t,v) if v!=None else None
            for k,v in p.items()},improved_tiles=wins,R_perm=retention,transfer_gain=tr,
        unrestricted_gain=un,probe_gains=gain,seed_sign_change=flips,reference=checks,
        classical_screen=sizes,firewall_events=len(events),gpu_minutes=0.0,
        accounting=dict(rows=len(rows),transported=len(ok),no_fit=len(rows)-len(ok),
            no_fit_policy='Infeasible sizes only. No transmission or imputed errors.',
            wire_bytes=10320,source_bytes=8192,all_45_erasures_sha256_checks=45*len(ok),
            bit_exact=True,receiver_queries_used_by_encoders=False,source_bpp=1.0,wire_bpp=10320/8192,
            query_failures=0,charged_mode_bytes=1))

def report(summary):
    d=summary
    L=d['mae_m']
    p=L['primary']
    def pct(v):return 'n/a' if v is None else f'{v*100:.3f}%'
    def num(v):return '—' if v is None else f'{v:.6f}'
    stop=list(d['stops'].values())
    a=d['accounting']
    g=d['probe_gains']['primary']
    ref=d['reference']
    gains=d['improvement_vs_primary']
    both=d['tile_mae_m']['primary']
    lines=[f"""# R18-P1-PILOT · Blind-1 / R18-A1

**PILOT_VERDICT: {d['PILOT_VERDICT']}**

Six independent AWS SRTM1 DEV tiles, four ordinary followed by two transfer tiles.
Every crop passed compressed-file and crop SHA-256 checks, [1672:1928) on both axes,
native signed metres, no voids. Each tile contributes one sixth. Pair and replicate counts
do not increase the number of independent units. No training or confirmation data.

## Immediate stops

| Gate | Result | Evidence |
|---|---|---|
| S1 Accounting | {stop[0]} | {a['transported']} scored streams, 8,192 B source and 10,320 B wire each. All {a['all_45_erasures_sha256_checks']:,} erasure checks passed. {a['no_fit']} infeasible arm/tile/scope rows carry no scores. |
| S2 Classical bypass | {stop[1]} | Lossless fits {len(both[classics[0]])}/6. At or below Topo-CF MAE — {', '.join(d['bypass_at_or_below_topo']) or 'none'}. |
| S3 Insufficient effect | {stop[2]} | {pct(gains['SSE-Rank'])} versus SSE, {len(d['improved_tiles'])}/6 strict wins. Requires ≥10% and ≥4 wins. |
| S4 Mechanism | {stop[3]} | R_perm = {num(d['R_perm'])}, gain over matched mean {pct(gains['Matched-Perm'])}. Requires R < 0.50 and gain ≥5%. |
| S5 Transfer and unrestricted | {stop[4]} | Transfer {pct(d['transfer_gain'])}, unrestricted {pct(d['unrestricted_gain'])} versus SSE. Both must be positive. |
| S6 Compute and stability | {stop[5]} | {d['cpu_seconds']:.3f} cumulative CPU s, 0.00 GPU min. Maximum Dijkstra difference {max(c['max_abs_diff_m'] for c in ref.values())} m. Primary sign changes for all pairs / 64 pairs — {d['seed_sign_change']['primary']['Topo-CF']} / {d['seed_sign_change']['primary']['Topo-CF-64pairs']}. |

## Equal-tile bottleneck MAE in metres

Positive gain means primary Topo-CF beats that row. A dash means no six-tile estimate.
The 32 replicates are averaged within tile first. The oracle per-tile minimum across
available nonadaptive classical codecs averages {num(d['oracle_diagnostic']['mean'])} m.
It is a receiver-informed diagnostic only.

| Arm | Protected | Unrestricted | Primary gain |
|---|---:|---:|---:|"""]
    for arm,v in p.items():
        lines.append(f"| {arm} | {num(v)} | {num(L['unrestricted'][arm])} | {pct(gains[arm])} |")
    lines.append("""
### Protected results by tile

| Tile | SSE | CF A | CF B | Matched | Greedy | Adaptive | Chosen mode |
|---|---:|---:|---:|---:|---:|---:|---|""")
    for i in IDS:
        lines.append('| '+i+' | '+' | '.join(num(both[k][i]) for k in
              [names[1],names[4],'Topo-CF-B',names[6],names[5],classics[-1]])+
              ' | '+d['classical_screen'][i]['adaptive_pick']+' |')
    lines.append(f"""
### Bypass screening and independent evaluation

Byte counts include the header before padding. The predictor column shows the smallest
size attempted up to and including the first fit. No-fit rows remain in the CSV.
Every feasible predictive mode enters the adaptive search, with lossless taking priority.
The JSON includes every attempted size by entropy coder and step.

| Tile | Best lossless B | Best tested near B | Near MAE m | Dijkstra comparisons | Max diff m | Mean sweep ms |
|---|---:|---:|---:|---:|---:|---:|""")
    for i,c in ref.items():
        b=d['classical_screen'][i]
        lines.append(f"| {i} | {min(b['lossless'].values())} | {min(map(min,b[classics[1]].values()))} | {num(both[classics[1]].get(i))} | {c['dijkstra_checks']} | {c['max_abs_diff_m']} | {c['mean_sweep_ms']:.3f} |")
    lines.append(f"""
## Frozen choices and audit

* PCG64 seed 1801 reserves 128 of 1,024 blocks and draws two distinct pixels each.
  All {d['receiver_pairs']:,} unordered pairs at Chebyshev separation ≥64 are identical
  across tiles and arms. The reference is computed before scoring. Four full Python
  minimax Dijkstra searches per tile check the vertex-ordered four-neighbor Kruskal
  sweep. Binary lifting also checks all eligible reference pairs on the recorded MST.
  Sweep timings average 100 calls per original raster, including a 256² answer matrix.
* Sender seeds 1811 and 1812 draw 64 locations outside the partition. Primary CF uses
  all {d['sender_pairs'][0]} eligible seed A pairs. B uses {d['sender_pairs'][1]} pairs.
  The 64-pair checks subsample each sender set without replacement. Protected gains
  versus SSE are {pct(g['Topo-CF'])} and {pct(g['Topo-CF-B'])} for all pairs,
  {pct(g['Topo-CF-64pairs'])} and {pct(g['Topo-CF-64pairs-B'])} for 64 pairs.
  S6 checks both protected signs. Unrestricted sensitivity is in the JSON.
* Base samples are 4×4 means quantized to 10 bits between tile extrema. Bilinear
  interpolation uses cell centres and clamped boundaries, rounded to integer metres.
  Correction streams use 64 + 5,120 + 90 + 2,880 + 38 bytes, with signed residuals
  clipped to ±127 m. Base-only replaces the corrections with padding.
* SSE uses exact clipped improvement. Geometry sums squared gradient and Laplacian.
  The heuristic sums original merge-size products at the activating pixel with stable
  row-major ties. CF ranks exact reductions in sender absolute-error sums. Score ties
  use SSE gain then block index. Shared sweeps cover all 1,024 blocks, filtering to
  896 for primary selection. Greedy refreshes the leading 64 remaining candidates
  after each selection. Permutations shuffle CF ranks within 4×4 residual-energy
  and gradient-energy quartiles, seeds 1820–1851. Random uses 1920–1951.
* All codecs pay the 64-byte header including mode byte, shape, bounds and applicable
  quantizer, entropy, probe and configuration fields. MED and horizontal delta use
  zigzag byte planes with zlib, LZMA and bzip2. PNG stores signed bit patterns as
  unsigned 16-bit samples, lossless WebP stores low/high bytes in R/G. Near-lossless
  uses rounded (X−minimum)/q before MED and tests 1,2,3,4,5,6,8,10,12,16 m in order.
  The q/2 bound follows by applying the elevation bound to every path maximum then
  taking minima. Orthonormal 2D Haar and DCT-II try integer steps from 1 upward.
  Both transforms and near-lossless use the smaller zlib/LZMA stream at first fit.
* Direct tree representatives are nearest to each 4×4 mean. Exact fine minimax
  distances weight the 8,064 coarse neighbor edges. Kruskal yields a tree rooted
  at cell 0. Directions cost 1,024 B and 4,095 12-bit heights cost 6,143 B.
  Of the remaining 1,025 B, 64 B cover framing and the four-value codebook and
  961 B correct the minimum incident height in the first 3,844 cells (2 bits each).
  The other 252 use the incident estimate. Endpoint estimates supply the raster
  RMSE proxy and are maximized with decoded tree path heights for each query.
  Adaptive compares candidate MAE on seed A sender pairs only, reusing the paid
  one-byte mode. No receiver query is passed to any encoder.
* GF(256) polynomial 0x11d, evaluation points 0–9, first eight systematic.
  Each 1,024 B packet has magic, version, index and CRC32 in eight bytes.
  All 45 erasure pairs are tested per scored row by interpolation with byte equality
  and SHA-256. Decoded rasters and trees are checked against clean decoding.
  CSV contains hashes, elevation and bottleneck RMSE, absolute-error p99, fraction
  of nonexact answers, and failure rate (missing or nonfinite answers).
* Runtime columns charge shared encoder work to each dependent row and all erasure
  checks to transport. They are not additive. Phase accounting uses process CPU plus
  child CPU including compilation and prior preflights. CPU at aggregation includes
  prior runs in cpu_seconds.log. Final process exit accounting is appended there.
  CUDA disabled. Audit hook and stat/lstat wrappers restrict data to the manifest
  and six named files. Pilot firewall events = {d['firewall_events']}. An initial
  import-only check blocked ancestor metadata before the allowlist was corrected.
  No protected data was accessed.

| CPU phase | Seconds | Cap |
|---|---:|---:|""")
    for k,v in d['phase_seconds'].items():lines.append(f'| {k} | {v:.3f} | {caps[k]} |')
    return '\n'.join(lines)+'\n'

caps=dict(preflight=90,bypass=150,counterfactual=420,controls_and_evaluation=180,aggregation=60)
phases={}
def begin(name):
    global start,phase
    phase=name
    start=-prior if name=='preflight' else cpu()
    signal.setitimer(signal.ITIMER_PROF,max(.01,caps[name]-(cpu()-start)-.5))
def finish():
    signal.setitimer(signal.ITIMER_PROF,0)
    phases[phase]=cpu()-start
    print(phase,phases[phase],'cumulative',prior+cpu(),flush=True)
    assert phases[phase]<=caps[phase]
def main():
    begin('preflight')
    compile_lib()
    allowed_blocks,rx,probes=protocol()
    ij=pairs(rx)
    xs=load()
    refs={}
    checks={}
    for i,x in zip(IDS,xs):
        refs[i],checks[i]=reference(x,rx)
    assert not events
    finish()
    begin('bypass')
    sizes={}
    cs={}
    for i,x in zip(IDS,xs):
        streams,times,sizes[i]=classic(x,probes)
        cs[i]=streams,times
        print(i,'feasible',[(k,len(v)) for k,v in streams.items()],flush=True)
    finish()
    begin('counterfactual')
    packets={}
    for i,x in zip(IDS,xs):
        packets[i]=selection_arms(x,allowed_blocks,probes)
        print(i,'selection complete',cpu()-start,flush=True)
    finish()
    begin('controls_and_evaluation')
    rows=[]
    for i,x in zip(IDS,xs):
        for args in packets[i]:
            rows.append(measure(i,*args,x,rx,ij,refs[i]))
        streams,times=cs[i]
        for scope in scopes:
            for arm in classics:
                attempt=None
                if arm not in streams:
                    attempt=(min(sizes[i]['lossless'].values()) if arm==classics[0]
                             else min(map(min,sizes[i][classics[1]].values())))
                    assert attempt>8192
                rows.append(measure(i,scope,arm,0,streams.get(arm),times[arm],x,rx,ij,refs[i],attempt))
        print(i,'evaluation complete',cpu()-start,flush=True)
    finish()
    begin('aggregation')
    assert len(rows)==6*2*(9+64+6)
    with open('pilot_per_tile.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    d=aggregate(rows,checks,sizes)
    d.update(manifest_sha256=sha(read(MAN)),receiver_pairs=len(ij[0]),receiver_sha256=sha(rx.tobytes()),
             sender_pairs=[len(p[1][0]) for p in probes],prior_cpu_seconds=prior,
             hashes={p:sha(read(p)) for p in ['merge_tree_fast.c','run_r18_p1_pilot.py','pilot_per_tile.csv']})
    for _ in range(2):
        phases[phase]=cpu()-start
        d.update(cpu_seconds=prior+cpu(),phase_seconds=phases)
        with open('PILOT_REPORT.md','w') as f:f.write(report(d))
        with open('pilot_summary.json','w') as f:json.dump(d,f,indent=2,allow_nan=False)
    assert json.loads(read('pilot_summary.json'))['PILOT_VERDICT']==d['PILOT_VERDICT']
    print(d['PILOT_VERDICT'],d['stops'],d['mae_m'],flush=True)
    finish()
if __name__=='__main__':main()
