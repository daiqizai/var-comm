"""R006 EXP3. CPU-only development experiment. See README_zh.md."""
import os
for _var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import re
import struct
import time
import zipfile
import zlib
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy
from scipy import fft, ndimage, sparse
from scipy.optimize import linprog

METHODS = """Pred_Fixed_Euler_BirthDeath
Pred_Fixed_McCann_OT
Pred_Adaptive_1bit_EulerVsOT
Pred_Adaptive_2bit_4LevelMix
Pred_ShuffledMode_Control
Pred_NonOptimalCoupling_Control
B1_ZeroMaskRLE_Quant_Zstd_RS
B2_TemporalDPCM_Bitshuffle_Zstd_RS
B3_Spatial2DDCT_TemporalDPCM_Zstd_RS
B4_3DSeparableDCT_Progressive_RS
B5_3DSeparableHaarWavelet_Progressive_RS
B6_DevSpatialPCA_TemporalDPCM_Zstd_RS
B7_PerInstanceLowRankSVD_BilledBasis_RS
B8_Bidirectional_BlockMotionComp_Zstd_RS
B9_CentroidShift_Affine_Residual_RS
B10_ThreeZone_Anatomical_BirthDeath_Shape_RS
Attack_SparsePCA_1packet
B11_TemporalDCT_Progressive_RS
B12_DirectKnot_Quant_Zstd_RS
B13_DevSpatialKLT_TemporalDCT_RS""".split()
RS = {8:6, 16:13, 32:26, 1:1}
SEED = 60603
ROOT = Path(__file__).resolve().parent
OUT = ROOT/'results'
Z = ct.CDLL('libzstd.so.1')
Z.ZSTD_compress.restype = Z.ZSTD_decompress.restype = ct.c_size_t
Z.ZSTD_getFrameContentSize.restype = ct.c_ulonglong
Z.ZSTD_versionString.restype = ct.c_char_p

def compress(data):
    cap = Z.ZSTD_compressBound(len(data))
    buf = ct.create_string_buffer(cap)
    n = Z.ZSTD_compress(buf,cap,data,len(data),3)
    assert n <= cap
    return buf.raw[:n]

def decompress(data):
    n = Z.ZSTD_getFrameContentSize(data,len(data))
    assert n < 100_000_000
    buf = ct.create_string_buffer(n)
    assert Z.ZSTD_decompress(buf,n,data,len(data)) == n
    return buf.raw

def safe(path):
    if 'holdout_locked' in str(path).lower():
        raise ValueError('forbidden input')
    return Path(path)

def read_trial(p,i,with_counts=False):
    name = p['canonical_trials'][i]
    assert name == f"HealthyControls/{p['participant_id']}/{'left' if i<2 else 'right'}_foot_trial_0{i%2+1}.nii"
    with zipfile.ZipFile(ARCHIVE) as z:
        buf = z.read(name)
    assert hashlib.sha256(buf).hexdigest() == p['canonical_sha256s'][i]
    dims = struct.unpack_from('<8h',buf,40)
    offset = int(struct.unpack_from('<f',buf,108)[0])
    assert list(dims[1:4]) == p['canonical_shapes'][i]
    a = np.frombuffer(buf,'<f8',offset=offset).reshape(dims[1:4],order='F')
    x = np.ascontiguousarray(a.transpose(2,0,1))
    assert np.isfinite(x).all()
    negative = int((x<0).sum())
    x = np.maximum(x,0)
    # Longest contiguous strictly positive stance, first in case of tie.
    edges = np.flatnonzero(np.diff(np.r_[False,x.sum((1,2))>0,False])).reshape(-1,2)
    l,r = edges[np.argmax(edges[:,1]-edges[:,0])]
    return (x[l:r],negative) if with_counts else x[l:r]

def reference_lp(a,b):
    """Balanced transportation LP with exact pricing over the complete cost matrix."""
    source,target = np.argwhere(a>0),np.argwhere(b>0)
    u,v = a[a>0].astype(float),b[b>0].astype(float)
    u /= u.sum()
    v /= v.sum()
    cost = ((source[:,None,:]-target)**2).sum(2)
    m,n = cost.shape
    # Include a feasible northwest-corner basis and local edges.
    mask = cost <= 5
    cuts = np.unique(np.r_[0.,np.cumsum(u)[:-1],np.cumsum(v)[:-1]])
    mask[np.searchsorted(u.cumsum()[:-1],cuts,'right'),
         np.searchsorted(v.cumsum()[:-1],cuts,'right')] = True
    for it in range(50):
        i,j = np.nonzero(mask)
        L = len(i)
        A = sparse.csc_matrix((np.ones(2*L),np.stack([i,j+m],1).ravel(),
                              np.arange(0,2*L+1,2)),shape=(m+n,L))
        res = linprog(cost[i,j],A_eq=A,b_eq=np.r_[u,v],method='highs',
                      options={'dual_feasibility_tolerance':1e-9,'primal_feasibility_tolerance':1e-9})
        assert res.success
        dual = res.eqlin.marginals
        reduced = cost-dual[:m,None]-dual[m:]
        if reduced.min() >= -1e-8:
            break
        mask |= reduced < -1e-8
    else:
        raise ArithmeticError('pricing')
    use = res.x > 0
    i,j,w = i[use],j[use],res.x[use]
    err = max(abs(np.bincount(i,w,minlength=m)-u).max(),abs(np.bincount(j,w,minlength=n)-v).max())
    assert err < 1e-8
    return source[i],target[j],w,float(w@cost[i,j]),float(err)

def raster(p,q,w,s,shape):
    """Bilinear mass deposition, including nonintegral particle locations."""
    h,d = shape
    xy = p+s*(q-p)
    lo = np.floor(xy).astype(int)
    u,v = (xy-lo).T
    base = lo[:,0]*d+lo[:,1]
    def add(k,weight):
        return np.bincount(base+k,w*weight,minlength=h*d)[:h*d]
    return (add(0,(1-u)*(1-v))+add(d,u*(1-v))+add(1,(1-u)*v)+add(d+1,u*v)).reshape(shape)

def norm(x):
    mass = x.sum((-1,-2),keepdims=True,dtype=float)
    return x/np.where(mass>0,mass,1)

def var(a):
    i,j = np.indices(a.shape[-2:])
    return (a*(i*i+j*j)).sum((-1,-2))-(a*i).sum((-1,-2))**2-(a*j).sum((-1,-2))**2

def coupling(a,b):
    p,q = np.argwhere(a>0),np.argwhere(b>0)
    u,v = a[a>0].astype(np.int64),b[b>0].astype(np.int64)
    supply,demand = u*v.sum(),v*u.sum()
    c = np.ascontiguousarray((p*p).sum(1)[:,None]+(q*q).sum(1)-2*p@q.T,np.int32)
    flow = np.zeros(c.shape,dtype=np.int64)
    rc = SOLVER.transport(len(u),len(v),*(ct.c_void_p(x.ctypes.data) for x in (c,supply,demand,flow)))
    assert rc==0 and (flow.sum(1)==u*v.sum()).all() and (flow.sum(0)==v*u.sum()).all()
    i,j = np.nonzero(flow)
    w = flow[i,j]/float(flow.sum())
    err = max(abs(np.bincount(i,w)-u/u.sum()).max(),abs(np.bincount(j,w)-v/v.sum()).max())
    return p[i],q[j],w,float(w@c[i,j]),float(err)

# Systematic Cauchy RS over GF(256). Header is 6 bytes + CRC32 per shard.
def gf_init():
    exp = [1]
    for _ in range(254):
        x = exp[-1]*2
        exp.append(x if x<256 else x^285)
    assert len(set(exp))==255
    log = np.zeros(256,int)
    log[exp] = np.arange(255)
    mul = np.array(exp,np.uint8)[(log[:,None]+log)%255]
    mul[:,0] = mul[0,:] = 0
    return mul,np.array(exp,np.uint8)[(-log)%255]

MUL,INV = gf_init()

@lru_cache(None)
def generator(n):
    k = RS[n]
    return np.vstack([np.eye(k,dtype=np.uint8),
                      INV[np.arange(k,n)[:,None]^np.arange(k)]])

def gf_product(a,b):
    return np.bitwise_xor.reduce(MUL[a[:,:,None],b],axis=1)

@lru_cache(8192)
def inverse(n,idx):
    k = RS[n]
    mat = np.column_stack([generator(n)[list(idx)],np.eye(k,dtype=np.uint8)])
    for i in range(k):
        j = i+np.argmax(mat[i:,i])
        mat[[i,j]] = mat[[j,i]]
        assert mat[i,i]
        mat[i] = MUL[INV[mat[i,i]],mat[i]]
        f = mat[:,i].copy()
        f[i]=0
        mat ^= MUL[f[:,None],mat[i]]
    return mat[:,k:]

def packets(n,body):
    k = RS[n]
    blob = struct.pack('<H',len(body))+body
    assert len(blob)<=k*512
    data = np.frombuffer(blob.ljust(k*512,b'\0'),'u1').reshape(k,512)
    out = []
    for i,row in enumerate(np.vstack([data,gf_product(generator(n)[k:],data)])):
        b = struct.pack('<2s4B',b'CW',1,n,k,i)+row.tobytes()
        out.append(b+struct.pack('<I',zlib.crc32(b)))
    assert all(len(b)==522 for b in out)
    return out

def recover(received):
    if not received:
        return None
    rows = {}
    for b in received:
        magic,ver,n,k,i = struct.unpack('<2s4B',b[:6])
        assert magic==b'CW' and ver==1 and RS[n]==k and zlib.crc32(b[:-4])==int.from_bytes(b[-4:],'little')
        rows[i] = b[6:-4]
    if len(rows)<k:
        return None
    idx = tuple(sorted(rows)[:k])
    blob = b''.join(rows[i] for i in idx)
    if idx[-1]>=k:
        # Only reconstruct absent systematic rows.
        missing = [i for i in range(k) if i not in idx]
        repaired = gf_product(inverse(n,idx)[missing],np.frombuffer(blob,'u1').reshape(k,512))
        rows.update(zip(missing,map(bytes,repaired)))
        blob = b''.join(rows[i] for i in range(k))
    return blob[2:2+int.from_bytes(blob[:2],'little')]

def deliver(pkt,n,traces,body):
    decoded = {}
    failures = 0
    for trace in traces:
        key = tuple(np.flatnonzero(trace))
        if key not in decoded:
            decoded[key] = recover([pkt[i] for i in key])
        if decoded[key] is None:
            assert len(key)<RS[n]
            failures += 1
        else:
            assert decoded[key]==body
    return next(v for v in decoded.values() if v is not None),failures/len(traces)

def zones(h):
    return np.minimum(2,3*np.arange(h)//h)

def indices(n,k):
    return np.rint(np.linspace(0,n-1,k)).astype(int)

def interp(x,t,at=None):
    if len(x)==1:
        return np.broadcast_to(x,(t,*x.shape[1:]))
    pos = np.interp(np.arange(t),indices(t,len(x)) if at is None else at,np.arange(len(x)))
    i = np.minimum(pos.astype(int),len(x)-2)
    w = (pos-i).reshape((-1,)+(1,)*(x.ndim-1))
    return x[i]*(1-w)+x[i+1]*w

def sample(x,k):
    # Average the samples nearest each temporal knot.
    if k==len(x):
        return x
    mid = indices(len(x),k)
    split = (mid[1:]+mid[:-1]+1)//2
    return np.add.reduceat(x,np.r_[0,split],axis=0)/np.diff(np.r_[0,split,len(x)]).reshape((-1,)+(1,)*(x.ndim-1))

def queries(shape,seed):
    t,h,w = shape
    rng = np.random.default_rng(seed)
    out = []
    for kind in range(4):
        for short in range(2):
            for power in range(4):
                for rep in range(6):
                    g = power+1 if power<3 else rng.uniform(1,3)
                    i,j = rng.integers([h,w])
                    if kind==0:
                        cells = [(i,j)]
                        size = rng.integers(6,26)
                        while len(cells)<size:
                            u,v = cells[rng.integers(len(cells))]
                            di,dj = [(1,0),(-1,0),(0,1),(0,-1)][rng.integers(4)]
                            dst = (u+di,v+dj)
                            if 0<=dst[0]<h and 0<=dst[1]<w and dst not in cells:
                                cells.append(dst)
                        ix = np.array([u*w+v for u,v in cells])
                    elif kind==1:
                        ix = np.array([i*w+j])
                    elif kind==2:
                        ix = np.array([u*w+v for u in range(max(0,i-1),min(h,i+2))
                                       for v in range(max(0,j-1),min(w,j+2))])
                    else:
                        ix = np.flatnonzero(np.repeat(zones(h),w)==rep%3)
                    width = int(rng.integers(6,26)) if short else t
                    l = int(rng.integers(t-width+1))
                    out.append((l,l+width,ix,g))
    return out

def query_values(x,qs):
    flat = x.reshape(len(x),-1)
    return np.array([(flat[l:r,ix]**g).mean() for l,r,ix,g in qs])

def pad(x,right):
    t,h,w = x.shape
    z = np.zeros((t,44,28))
    i,j = (44-h)//2,(28-w)//2
    z[:,i:i+h,j:j+w] = x[:,:,::-1] if right else x
    return z.reshape(t,-1)

def crop(x,h,w,right):
    i,j = (44-h)//2,(28-w)//2
    a = x.reshape(-1,44,28)[:,i:i+h,j:j+w]
    return a[:,:,::-1] if right else a

def fit(train):
    assert len(train)==22 and all(p['role']=='dev_train' for p in train)
    cov = np.zeros((44*28,)*2)
    moments = []
    minval = math.inf
    dct_scale,haar_scale = [],[]
    for p in train:
        for i in range(4):
            x = read_trial(p,i)
            minval = min(minval,x[x>0].min())
            z = pad(x,i>=2)
            cov += z.T@z/len(x)
            qs = queries(x.shape,trial_seed(p,i))
            moments.append(query_values(x,qs).reshape(4,2,4,6).mean(3))
            dct_scale.append(np.percentile(abs(fft.dctn(x,norm='ortho')),98))
            haar_scale.append(np.percentile(abs(haar(x)),98))
    # Uncentered spatial KLT, canonical sign.
    _,v = np.linalg.eigh(cov)
    v = v[:,::-1].copy()
    v *= np.sign(v[np.argmax(abs(v),axis=0),np.arange(len(v))])
    return dict(basis=v[:,:192].copy(),tau=float(minval/2),
                eps=np.mean(moments,axis=0)*.05,dct=float(np.median(dct_scale)),
                haar=float(np.median(haar_scale)))

def trial_seed(p,i):
    return SEED+100*int(p['participant_id'][1:])+i

FIELDS = 'Eq_total Eq_gamma1 Eq_gamma2 Eq_gamma3 Eq_local Eq_zones F_ghost_total F_ghost_midfoot peak_err mass_err Eq_random_gamma Eq_single Eq_3x3 Eq_irregular Eq_short Eq_full'.split()

def scores(x,y,qs,truth):
    err = abs(query_values(y,qs)-truth).reshape(4,2,4,6)/(truth.reshape(4,2,4,6)+FIT['eps'][...,None])
    ghost = y*(x<=FIT['tau'])
    mid = zones(x.shape[1])==1
    bypower = err.mean((0,1,3))
    return np.array([err.mean(),*bypower[:3],err[:3].mean(),err[3].mean(),
                     ghost.sum()/x.sum(),ghost[:,mid].sum()/x.sum(),
                     abs(y.max()-x.max())/x.max(),
                     abs(y.sum((1,2))-x.sum((1,2))).sum()/x.sum(),
                     bypower[3],err[1].mean(),err[2].mean(),err[0].mean(),
                     err[:,1].mean(),err[:,0].mean()])

HEADER = struct.Struct('<BHBBB')
def head(method,shape,right):
    return HEADER.pack(method,*shape,right)

def unpack(body):
    method,t,h,w,right = HEADER.unpack_from(body)
    return method,(t,h,w),right,body[HEADER.size:]

def pack_modes(modes,bits):
    if not bits:
        return b''
    return np.packbits((modes[:,None]>>np.arange(bits))&1).tobytes()

def modes_from(data,k,bits):
    if not bits:
        return None
    return np.unpackbits(np.frombuffer(data,'u1'),count=k*bits).reshape(k,bits)@(1<<np.arange(bits))

def anchors(x,n,cap):
    m = x.sum((1,2))
    scale = np.float32(m.max()/65535)
    delta = np.diff(np.r_[0,np.rint(m/scale)]).astype('<u2')
    for k in range(n,2,-1):
        raw = x[indices(len(x),k+1)]
        step = max(.5,raw.max()/255)
        a = np.rint(raw/step).astype('u1')
        assert np.all(a.sum((1,2))>0)
        # Only normalized anchor shapes are needed.
        blob = struct.pack('<Bf',k,scale)+compress(delta.tobytes()+a.tobytes())
        if len(blob)<.68*cap:
            return struct.pack('<H',len(blob))+blob
    raise ValueError('anchors')

def decode_anchors(data,shape):
    t,h,w = shape
    size,k,scale = struct.unpack_from('<HBf',data)
    buf = decompress(data[7:size+2])
    m = np.frombuffer(buf,'<u2',t).cumsum().astype('u2')*float(scale)
    a = np.frombuffer(buf,'u1',offset=t*2).reshape(k+1,h,w)
    return indices(t,k+1),m,a,data[size+2:]

def paths(decoded,kind,diagnose=False):
    at,m,a,_ = decoded
    z = norm(a)
    y = interp(z,len(m),at)
    diagnostics = []
    if kind=='linear':
        return y*m[:,None,None],diagnostics
    for r,(l,b) in enumerate(zip(at,at[1:])):
        gap = b-l
        A,B = z[r:r+2]
        if kind=='product':
            arr = [np.ascontiguousarray(np.argwhere(f>0),'i4') for f in (A,B)]+[f[f>0] for f in (A,B)]
            y[l+1:b]=0
            SOLVER.product(len(arr[0]),len(arr[1]),*(ct.c_void_p(f.ctypes.data) for f in arr),
                           int(gap),A.shape[1],A.size,ct.c_void_p(y[l:].ctypes.data))
            continue
        p,q,w,c,err = coupling(a[r],a[r+1])
        s = np.arange(1,gap)/gap
        if diagnose:
            vl = var(y[l+1:b])
            xy = p[None]+s[:,None,None]*(q-p)
            vw = (xy**2).sum(2)@w-((xy*w[None,:,None]).sum(1)**2).sum(1)
            diff = vl-vw-s*(1-s)*c
            assert abs(diff).max()<1e-7
        for j,frac in enumerate(s):
            y[l+j+1] = raster(p,q,w,frac,A.shape)
        if diagnose:
            grid = var(y[l+1:b])-vw
            diagnostics.append([r,l,b,c,err,abs(diff).max(),grid.mean(),abs(grid).max()])
    assert abs(y.sum((1,2))-1).max()<1e-8
    return y*m[:,None,None],diagnostics

def labels(x,e,w,at,levels):
    # Both terms are full-field distortion, independent of post-codec queries.
    losses = []
    for f in np.linspace(0,1,levels):
        d = x-e-f*(w-e)
        losses.append(np.add.reduceat((abs(d)+.1*d*d).sum((1,2)),at[:-1]))
    return np.argmin(losses,axis=0)

def shuffle(modes,at,seed):
    rng = np.random.default_rng(seed)
    out = modes.copy()
    for g in np.unique(np.diff(at)):
        j = np.flatnonzero(np.diff(at)==g)
        out[j] = rng.permutation(out[j])
        assert sorted(out[j])==sorted(modes[j])
    return out

def mix(e,w,at,ids,levels):
    f = np.repeat(ids,np.diff(at))/(levels-1)
    return e+(w-e)*np.r_[f,0][:,None,None]

def shift_image(x,di,dj):
    out = np.roll(x,(di,dj),(0,1))
    if di>0:
        out[:di] = 0
    if di<0:
        out[di:] = 0
    if dj>0:
        out[:,:dj]=0
    if dj<0:
        out[:,dj:]=0
    return out

def motion(decoded,method,payload=None):
    at,m,a,_ = decoded
    z = norm(a)
    y = interp(z,len(m),at)
    h,d = a.shape[1:]
    vectors = []
    for j,(l,r) in enumerate(zip(at,at[1:])):
        A,B = z[j:j+2]
        if method==14:
            delta = np.array(ndimage.center_of_mass(B))-ndimage.center_of_mass(A)
            for t in range(l+1,r):
                s = (t-l)/(r-l)
                y[t] = (1-s)*ndimage.shift(A,s*delta,order=1)+s*ndimage.shift(B,(s-1)*delta,order=1)
        else:
            # Bidirectional block matching, integer vectors, search +/-4.
            block = 8
            nr,nc = math.ceil(h/block),math.ceil(d/block)
            for src,dst,rev in [(A,B,False),(B,A,True)]:
                if payload is None:
                    costs = []
                    for di in range(-4,5):
                        for dj in range(-4,5):
                            dist = (src-shift_image(dst,-di,-dj))**2
                            costs.append(np.add.reduceat(np.add.reduceat(dist,np.arange(0,h,block),0),
                                                        np.arange(0,d,block),1)+1e-9*(di*di+dj*dj))
                    code = np.argmin(costs,0).astype('u1')
                else:
                    code = np.frombuffer(payload,'u1',nr*nc).reshape(nr,nc)
                    payload = payload[nr*nc:]
                vectors.append(code.tobytes())
                pts = np.argwhere(src>0)
                c = code[pts[:,0]//block,pts[:,1]//block].astype(int)
                ends = np.clip(pts+np.stack([c//9-4,c%9-4],1),0,[h-1,d-1])
                for t in range(l+1,r):
                    f = (r-t if rev else t-l)/(r-l)
                    pred = (1-f)*raster(pts,ends,src[src>0],f,(h,d))
                    if rev:
                        y[t]+=pred
                    else:
                        y[t]=pred
    return norm(y)*m[:,None,None],b''.join(vectors)

def sparse_code(x,budget,base=.25):
    # Signed dead-zone residual. Choose the finest feasible logarithmic step.
    assert budget>=6
    low,high = -1,32
    best = struct.pack('<f',0)
    while low+1<high:
        mid = (low+high)//2
        step = np.float32(base*2**(mid/4))
        q = np.clip(np.rint(x/step),-127,127).astype('i1')
        blob = struct.pack('<f',step)+compress(q.tobytes())
        if len(blob)<=budget:
            best,high = blob,mid
        else:
            low = mid
    return best

def sparse_decode(data,shape):
    step, = struct.unpack_from('<f',data)
    if not step:
        return np.zeros(shape)
    return np.frombuffer(decompress(data[4:]),'i1').reshape(shape)*float(step)

def interior(at):
    return np.stack([np.rint(at[:-1]+np.diff(at)*j/4).astype(int) for j in [1,2,3]],1).ravel()

def residual(x,pred,at,budget):
    err = x-pred
    ix = interior(at)
    return sparse_code((err[ix-1]+2*err[ix]+err[ix+1])/4,budget)

def refine(pred,at,data):
    ix = interior(at)
    knots = np.sort(np.r_[at,ix])
    values = np.zeros_like(pred[knots])
    values[np.searchsorted(knots,ix)] = sparse_decode(data,(len(ix),*pred.shape[1:]))
    return np.maximum(0,pred+interp(values,len(pred),knots))

def prediction_body(method,x,right,cap,common,pred,bits=0,ids=None,vectors=b''):
    h = head(method,x.shape,right)+common+pack_modes(ids,bits)+vectors
    return h+residual(x,pred,decode_anchors(common,x.shape)[0],cap-len(h))

def decode_prediction(body,cache):
    method,shape,_,payload = unpack(body)
    dec = decode_anchors(payload,shape)
    at,_,_,rest = dec
    key = payload[:len(payload)-len(rest)]
    if method in (13,14):
        pred,vec = motion(dec,method,rest)
        rest = rest[len(vec):]
    else:
        def get(name):
            if (key,name) not in cache:
                cache[key,name] = paths(dec,name)[0]
            return cache[key,name]
        if method in (0,1,5):
            pred = get({0:'linear',1:'optimal',5:'product'}[method])
        else:
            bits = 1 if method==2 else 2
            size = math.ceil(bits*(len(at)-1)/8)
            ids = modes_from(rest[:size],len(at)-1,bits)
            rest = rest[size:]
            pred = mix(get('linear'),get('optimal'),at,ids,2**bits)
    return refine(pred,at,rest),pred

def haar(x,inverse=False):
    # Orthonormal separable Haar with unmatched sample carried forward.
    a = x.copy()
    for axis in ([2,1,0] if inverse else range(3)):
        z = np.moveaxis(a,axis,0)
        sizes = []
        n = len(z)
        while n>1:
            sizes.append(n)
            n = (n+1)//2
        for n in (sizes[::-1] if inverse else sizes):
            m = n//2
            l = n-m
            u = z[:n].copy()
            if inverse:
                z[:2*m:2] = (u[:m]+u[l:])/math.sqrt(2)
                z[1:2*m:2] = (u[:m]-u[l:])/math.sqrt(2)
                if n%2:
                    z[n-1]=u[m]
            else:
                z[:m] = (u[:2*m:2]+u[1:2*m:2])/math.sqrt(2)
                z[l:n] = (u[:2*m:2]-u[1:2*m:2])/math.sqrt(2)
                if n%2:
                    z[m]=u[-1]
    return a

def progressive(coeff,budget,base):
    # Embedded significance + sign planes. The last plane may be a prefix.
    step = math.ceil(math.log2(abs(coeff).max()/base))
    q = np.floor(abs(coeff.ravel())/(base*2**(step-18))).astype('i4')
    neg = coeff.ravel()<0
    data = struct.pack('<b',step)
    for b in range(18,-1,-1):
        plane = (q>>b)&1
        def chunk(n):
            p = np.packbits(plane[:n]).tobytes()+np.packbits(neg[:n][(q[:n]>>b)==1]).tobytes()
            z = compress(p)
            return struct.pack('<IH',n,len(z))+z
        part = chunk(len(q))
        if len(data)+len(part)>budget:
            low,high = 0,len(q)
            while high-low>128:
                m = (low+high)//2
                if len(data)+len(chunk(m))<=budget:
                    low=m
                else:
                    high=m
            if low:
                data+=chunk(low)
            break
        data+=part
    return data

def unprogress(data,shape,base):
    step = int.from_bytes(data[:1],'little',signed=True)
    data = data[1:]
    a = np.zeros(math.prod(shape))
    while data:
        n,size = struct.unpack_from('<IH',data)
        bits = np.unpackbits(np.frombuffer(decompress(data[6:6+size]),'u1'))
        data = data[6+size:]
        new = (a[:n]==0)&(bits[:n]>0)
        signs = np.sign(a[:n])
        off = 8*((n+7)//8)
        signs[new] = 1.-2.*bits[off:off+new.sum()]
        a[:n] += signs*bits[:n]*(base*2**step)
        if not data:
            a[:n] += signs*(base*2**(step-1))
            a[n:] += np.sign(a[n:])*(base*2**step)
        step-=1
    return a.reshape(shape)

def dpcm(q):
    return np.diff(q,axis=0,prepend=np.zeros_like(q[:1]))

def traditional(method,z,step):
    if method==18:
        return struct.pack("<Hf",len(z),step)+compress(np.clip(np.rint(z/step),0,255).astype("u1").tobytes())
    if method==6:
        q = np.clip(np.rint(z/step),0,255).astype('u1')
        contact = q.ravel()>0
        # Alternating zero/contact runs, always starting with zero.
        lengths = np.diff(np.r_[0,np.flatnonzero(np.diff(np.r_[False,contact])),q.size])
        blob = lengths.astype('<u4').tobytes()
        buf = struct.pack('<I',len(blob))+blob+q[q>0].tobytes()
    elif method==7:
        q = np.clip(np.rint(z/step),0,255).astype('u1')
        bits = np.unpackbits(dpcm(q).reshape(-1,1),axis=1)
        buf = np.packbits(bits.T).tobytes()
    elif method==8:
        q = np.rint(fft.dctn(z,axes=(1,2),norm='ortho')/step).astype('<i2')
        buf = dpcm(q).tobytes()
    else:
        raise ValueError
    return struct.pack('<Hf',len(z),step)+compress(buf)

def decode_basic(method,data,shape):
    t,h,w = shape
    k,step = struct.unpack_from('<Hf',data)
    buf = decompress(data[6:])
    if method==6:
        size = int.from_bytes(buf[:4],'little')
        runs = np.frombuffer(buf,'<u4',size//4,4)
        use = np.repeat(np.arange(len(runs))%2,runs.astype(int))>0
        a = np.zeros(k*h*w)
        a[use]=np.frombuffer(buf,'u1',offset=4+size)
        z = a.reshape(k,h,w)*step
    elif method==7:
        bits = np.unpackbits(np.frombuffer(buf,'u1')).reshape(8,-1)
        q = np.packbits(bits.T,axis=1).reshape(k,h,w)
        z = q.cumsum(axis=0,dtype=np.uint8)*float(step)
    else:
        q = np.frombuffer(buf,'<i2').reshape(k,h,w).cumsum(0)
        z = fft.idctn(q*step,axes=(1,2),norm='ortho')
    return interp(z,t)

def zone_model(x,k,curve):
    t,h,w = x.shape
    chunks = []
    for r in range(3):
        area = x[:,zones(h)==r]
        load = area.sum((1,2))
        scale = max(1e-6,load.max()/65535)
        m = np.rint(load[indices(t,curve)]/scale).astype('<u2')
        templates = norm(sample(area,k))
        qt = np.rint(templates/max(templates.max(),1e-12)*255).astype('u1')
        chunks.extend([struct.pack('<f',scale),dpcm(m).tobytes(),qt.tobytes()])
    return struct.pack('<HH',k,curve)+compress(b''.join(chunks))

def decode_zones(data,shape):
    t,h,w = shape
    k,curve = struct.unpack_from('<HH',data)
    raw = decompress(data[4:])
    out = np.zeros(shape)
    for r in range(3):
        region = zones(h)==r
        scale, = struct.unpack_from('<f',raw)
        m = np.frombuffer(raw,'<u2',curve,4).cumsum(dtype=np.uint16)*float(scale)
        size = k*region.sum()*w
        off = 4+2*curve
        tpl = np.frombuffer(raw,'u1',size,off).reshape(k,-1,w)
        raw = raw[off+size:]
        occupied = np.flatnonzero(tpl.sum((1,2)))
        if len(occupied):
            out[:,region] = norm(interp(norm(tpl[occupied]),t,indices(t,k)[occupied]))*interp(m,t)[:,None,None]
    return out

def pca_base(data,shape,right):
    t,h,w = shape
    rank,k,step,size = struct.unpack_from('<BHfH',data)
    q = np.frombuffer(decompress(data[9:9+size]),'<i2').reshape(k,rank)
    coeff = q.cumsum(0)*step
    z = crop(coeff@FIT['basis'][:,:rank].T,h,w,right)
    return interp(z,t),data[9+size:]

def encode_pca(x,right,budget,short):
    t,h,w = x.shape
    coeff = pad(x,right)@FIT['basis']
    for rank,k in ([(10,14),(20,9),(36,7),(60,5)] if short else
                   [(32,40),(64,32),(112,26),(192,22)]):
        if not short:
            k = round(k*(budget/6600)**.55)
        z = sample(coeff[:,:rank],k)
        for step in (1,2,3,4,6,8,12,16,24,32,48,64):
            q = np.rint(z/step).astype('<i2')
            raw = compress(dpcm(q).tobytes())
            if len(raw)+9<=budget*(.98 if short else .81):
                prefix = struct.pack('<BHfH',rank,k,step,len(raw))+raw
                if short:
                    yield b'P'+prefix
                else:
                    base,_ = pca_base(prefix,x.shape,right)
                    res = sparse_code(sample(x-base,k),budget-len(prefix))
                    yield prefix+res
                break
    if short:
        yield b"D"+progressive(fft.dct(coeff,axis=0,norm="ortho"),budget-1,FIT["dct"])
        # Additional aggressively sparse KLT x temporal DCT attacks.
        for rank in (32,96,192):
            z = fft.dct(coeff[:,:rank],axis=0,norm='ortho')[:24]
            yield b'S'+bytes([rank])+sparse_code(z,budget-2,2.)

def encode_svd(x,budget):
    t,h,w = x.shape
    a = x.reshape(t,-1)
    eig,v = np.linalg.eigh(a@a.T)
    temporal = v[:,::-1]*np.sqrt(np.maximum(0,eig[::-1]))
    spatial = v[:,::-1].T@a/np.sqrt(np.maximum(1e-10,eig[::-1,None]))
    for bits in (5,7):
        for k in (min(t,48),min(t,96)):
            coords = sample(temporal,k)
            scales = np.maximum(abs(spatial).max(1),1e-8)/(2**bits-1)
            u = np.rint(spatial/scales[:,None]).astype('i1')
            dt = dpcm(np.rint(coords*2).astype('<i2'))
            best = None
            for rank in range(1,41):
                data = struct.pack('<BH',rank,k)+compress(scales[:rank].astype('<f4').tobytes()+
                         u[:rank].tobytes()+dt[:,:rank].tobytes())
                if len(data)>budget:
                    break
                best = data
            if best:
                yield best

def decode_trad(body):
    method,shape,right,data = unpack(body)
    t,h,w = shape
    if method in (6,7,8):
        y = decode_basic(method,data,shape)
    elif method==9:
        y = fft.idctn(unprogress(data,shape,FIT['dct']),norm='ortho')
    elif method==10:
        y = haar(unprogress(data,shape,FIT['haar']),True)
    elif method==11:
        base,res = pca_base(data,shape,right)
        k = int.from_bytes(data[1:3],'little')
        y = base+interp(sparse_decode(res,(k,h,w)),t)
    elif method==12:
        rank,k = struct.unpack_from('<BH',data)
        raw = decompress(data[3:])
        scales = np.frombuffer(raw,'<f4',rank)
        spatial = np.frombuffer(raw,'i1',rank*h*w,4*rank).reshape(rank,-1)*scales[:,None]
        coords = np.frombuffer(raw,'<i2',offset=(4+h*w)*rank).reshape(k,rank).cumsum(0)*.5
        y = interp((coords@spatial).reshape(k,h,w),t)
    elif method==15:
        y = decode_zones(data,shape)
    elif method==17:
        y = fft.idct(unprogress(data,shape,FIT["dct"]),axis=0,norm="ortho")
    elif method==18:
        k,step = struct.unpack_from("<Hf",data)
        z = np.frombuffer(decompress(data[6:]),"u1").reshape(k,h,w)
        y = interp(z*float(step),t)
    elif method==19:
        coeff = fft.idct(unprogress(data,(t,192),FIT["dct"]),axis=0,norm="ortho")
        y = crop(coeff@FIT["basis"].T,h,w,right)
    elif method==16:
        if data[:1]==b"D":
            coeff = fft.idct(unprogress(data[1:],(t,192),FIT["dct"]),axis=0,norm="ortho")
            y = crop(coeff@FIT["basis"].T,h,w,right)
        elif data[:1]==b"P":
            y,_ = pca_base(data[1:],shape,right)
        else:
            rank = data[1]
            coeff = fft.idct(sparse_decode(data[2:],(24,rank)),n=t,axis=0,norm='ortho')
            y = crop(coeff@FIT['basis'][:,:rank].T,h,w,right)
    else:
        raise ValueError
    return np.where(y>FIT['tau'],y,0.)

def candidates(method,x,right,budget):
    t = len(x)
    if method in (6,7,8,15,18):
        steps = {6:(.5,1,2,3),7:(.5,1,2,3),8:tuple(FIT['dct']*s for s in (.25,.5,.75,1.5,2.5,4)),
                 18:(.5,1,2,3),15:(48,96,160)}[method]
        for step in steps:
            low,high = 1,min(t+1,2+budget//45)
            best = None
            while high-low>1:
                k = (low+high)//2
                code = zone_model(x,k,step) if method==15 else traditional(method,sample(x,k),step)
                if len(code)<=budget:
                    low,best = k,code
                else:
                    high = k
            if best:
                yield best
    elif method==9:
        yield progressive(fft.dctn(x,norm='ortho'),budget,FIT['dct'])
    elif method==10:
        yield progressive(haar(x),budget,FIT['haar'])
    elif method==17:
        yield progressive(fft.dct(x,axis=0,norm="ortho"),budget,FIT["dct"])
    elif method==19:
        yield progressive(fft.dct(pad(x,right)@FIT["basis"],axis=0,norm="ortho"),budget,FIT["dct"])
    elif method in (11,16):
        yield from encode_pca(x,right,budget,method==16)
    elif method==12:
        yield from encode_svd(x,budget)

def encode_trad(method,x,right,cap):
    hdr = head(method,x.shape,right)
    def metric(blob):
        d = decode_trad(hdr+blob)-x
        return abs(d).sum()+.1*(d*d).sum()
    return hdr+min(candidates(method,x,right,cap-len(hdr)),key=metric)

def phase_rows(x,e,w,at):
    t,h,d = x.shape
    time_index = np.arange(t)/(t-1)
    valid = np.ones(t,bool)
    valid[at]=False
    z = zones(h)
    load = x.sum((1,2))
    rear = x[:,z==0].sum((1,2))
    fore = x[:,z==2].sum((1,2))
    transition = np.zeros(t,bool)
    for l,r in zip(at,at[1:]):
        if rear[l]>rear[r] and fore[l]<fore[r]:
            transition[l:r]=True
    transition &= (rear>.1*load)&(fore>.1*load)
    mono = (np.maximum(rear,fore)>.9*load)
    # Secondary morphology checks. Never exposed to the encoder.
    from scipy.signal import find_peaks
    longitudinal = x.sum(2)/load[:,None]
    profile = ndimage.gaussian_filter1d(longitudinal,1.,axis=1)
    centroid = longitudinal@np.arange(h)
    peaks = [find_peaks(np.pad(y,1),prominence=.15*y.max())[0]-1 for y in profile]
    single = np.array([len(p)==1 for p in peaks])
    dual = np.array([len(p)==2 and z[p[0]]==0 and z[p[1]]==2 for p in peaks])
    rolling = np.zeros(t,bool)
    for l,r in zip(at,at[1:]):
        if centroid[r]-centroid[l]>=1. and single[l] and single[r]:
            rolling[l:r]=True
    err = [abs(y-x).sum((1,2)) for y in (e,w)]
    ghost = [(y*(x<=FIT['tau'])) for y in (e,w)]
    for phase,mask in [('early',time_index<.3),('middle',(time_index>=.3)&(time_index<.7)),
                       ('late',time_index>=.7),('middle_transfer',(time_index>=.3)&(time_index<.7)&transition),
                       ('single_zone_proxy',mono),
                       ('single_peak_rolling',rolling&single),
                       ('middle_two_peaks',(time_index>=.3)&(time_index<.7)&transition&dual)]:
        sel = valid&mask
        if not sel.any():
            continue
        row = dict(phase=phase,frames=int(sel.sum()),mass=load[sel].sum())
        for j,label in enumerate(['Euler','OT']):
            row[label+'_wins']=int((err[j][sel]<err[1-j][sel]-1e-9).sum())
            row[label+'_abs']=err[j][sel].sum()
            row[label+'_ghost']=ghost[j][sel].sum()
            row[label+'_midghost']=ghost[j][sel][:,z==1].sum()
        yield row

def run_trial(task):
    p,i = task
    x,negative = read_trial(p,i,True)
    assert (x[x>0]>FIT["tau"]).all()
    seed = trial_seed(p,i)
    right = i>=2
    qs = queries(x.shape,seed)
    truth = query_values(x,qs)
    lost = scores(x,np.zeros_like(x),qs,truth)
    meta = dict(participant_id=p['participant_id'],role=p['role'],trial=p['canonical_trials'][i].split('/')[-1])
    trial = dict(**meta,negative_clipped=negative,T=len(x),H=x.shape[1],W=x.shape[2],active=int((x>FIT['tau']).sum()),
                 Fano_conditional_bits=float((x>FIT['tau']).sum()*FANO))
    rows,segments,phases = [],[],[]
    for n in ([1,8,16,32] if p['role']=='dev_cal' else [8,16,32]):
        t0 = time.perf_counter()
        traces = np.random.default_rng(seed*100+n).random((64,n))>=.1
        cap = RS[n]*512-2
        cache = {}
        info = dict(**meta,budget_packets=n)
        if n>1:
            common = anchors(x,n,cap)
            dec = decode_anchors(common,x.shape)
            at = dec[0]
            e,_ = paths(dec,'linear')
            te = time.perf_counter()
            w,_ = paths(dec,'optimal')
            tw = time.perf_counter()
            one = labels(x,e,w,at,2)
            two = labels(x,e,w,at,4)
            ctrl = shuffle(two,at,seed+n)
            ts = time.perf_counter()
            extras = [te-t0,te-t0+tw-te,ts-t0,ts-t0,ts-t0,te-t0]
        for method in ([16] if n==1 else [*range(16),17,18,19]):
            start = time.perf_counter()
            extra = 0
            if method<6:
                extra = extras[method]
                bits = [0,0,1,2,2,0][method]
                ids = [None,None,one,two,ctrl,None][method]
                if method==5:
                    pred = paths(dec,'product')[0]
                elif bits:
                    pred = mix(e,w,at,ids,2**bits)
                else:
                    pred = [e,w][method]
                body = prediction_body(method,x,right,cap,common,pred,bits,ids)
            elif method in (13,14):
                extra = te-t0
                pred,vec = motion(dec,method)
                body = prediction_body(method,x,right,cap,common,pred,vectors=vec)
            else:
                body = encode_trad(method,x,right,cap)
            pkt = packets(n,body)
            ms = 1000*(extra+time.perf_counter()-start)
            rx,fail = deliver(pkt,n,traces,body)
            if method<6 or method in (13,14):
                if method==1:
                    _,shape,_,payload = unpack(rx)
                    rxdec = decode_anchors(payload,shape)
                    key = payload[:len(payload)-len(rxdec[-1])]
                    rw,diag = paths(rxdec,'optimal',True)
                    cache[key,'optimal']=rw
                    for r,l,b,c,err,ident,bias,maxbias in diag:
                        segments.append(dict(**info,segment=r,start=l,end=b,cost=c,marginal_max=err,
                          identity_absmax=ident,grid_bias=bias,grid_absmax=maxbias,
                          one_bit=one[r],two_bit=two[r],shuffled=ctrl[r]))
                    phases.extend(dict(**info,**row) for row in phase_rows(x,cache[key,'linear'],rw,at))
                y,rx_pred = decode_prediction(rx,cache)
                assert rx_pred.tobytes()==pred.tobytes()
            else:
                y = decode_trad(rx)
            success = scores(x,y,qs,truth)
            observed = success*(1-fail)+lost*fail
            assert np.isfinite(observed).all()
            rows.append(dict(**info,wire_bytes=522*n,erase_p=.1,method=METHODS[method],
                       **dict(zip(FIELDS,observed)),encode_ms=ms,Eq_received=success[0],
                       fail_rate=fail,body_bytes=len(body),padding_bytes=cap-len(body),
                       anchor_bytes=len(common) if method<6 or method in (13,14) else 0,
                       mode_bits=bits*(len(at)-1) if method<6 else 0,
                       vector_bytes=len(vec) if method==13 else 0,
                       payload_sha256=hashlib.sha256(body).hexdigest()))
    return trial,rows,segments,phases

FANO = 3+.05*math.log2(.05/7)+.95*math.log2(.95)

def write_csv(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def setup(args):
    global ARCHIVE,FIT,SOLVER
    import subprocess
    import tempfile
    import multiprocessing as mp
    manifest = json.loads(safe(args.dev_manifest).read_text())
    ps = manifest['participants']
    assert manifest['split']=='dev_only' and Counter(p['role'] for p in ps)=={'dev_train':22,'dev_cal':11}
    assert len(set(p['participant_id'] for p in ps))==33
    assert all(re.fullmatch('C(0[1-9]|[1-4][0-9]|5[0-5])',p['participant_id']) for p in ps)
    assert manifest['archive_rel']=='cadwalk_zenodo1265420/CAD_WALK_Healthy_Controls_Dataset.zip'
    ARCHIVE = safe(args.raw_dir)/manifest['archive_rel']
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        so = Path(td)/'flow.so'
        subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(ROOT/'transport.cpp'),'-o',str(so)],
                       env=dict(os.environ,TMPDIR=td),check=True)
        SOLVER = ct.CDLL(str(so))
        SOLVER.product.restype = None
        FIT = fit([p for p in ps if p['role']=='dev_train'])
        print('Training constants ready',flush=True)
        t0 = time.perf_counter()
        tasks = [(p,i) for p in ps for i in range(4)]
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('fork')) as pool:
            results = []
            for j,result in enumerate(pool.map(run_trial,tasks)):
                results.append(result)
                if j%4==3:
                    print(j+1,'trials',round(time.perf_counter()-t0,1),'s',flush=True)
        trials,rows,segments,phases = zip(*results)
        # Independent dual-priced HiGHS LP on actual quantized endpoint pairs.
        checks = []
        for role in ('dev_train','dev_cal'):
            p = next(p for p in ps if p['role']==role)
            x = read_trial(p,0)
            _,_,a,_ = decode_anchors(anchors(x,16,13*512-2),x.shape)
            for j in (0,5,9,15):
                c = coupling(a[j],a[j+1])[3]
                ref = reference_lp(a[j],a[j+1])[3]
                assert abs(c-ref)<1e-7
                checks.append(dict(participant_id=p['participant_id'],trial='left_foot_trial_01.nii',
                    budget_packets=16,segment=j,transport=c,highs=ref,difference=abs(c-ref)))
        write_csv('solver_crosscheck.csv',checks)
        write_csv('support.csv',trials)
        write_csv('trial_metrics.csv',sum(rows,[]))
        write_csv('segments.csv',sum(segments,[]))
        write_csv('phase_trials.csv',sum(phases,[]))
        config = {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in FIT.items() if k!='basis'}
        config.update(basis_sha256=hashlib.sha256(FIT['basis'].tobytes()).hexdigest(),
                      numpy=np.__version__,scipy=scipy.__version__,zstd=Z.ZSTD_versionString().decode())
        (OUT/'fit.json').write_text(json.dumps(config,indent=2)+'\n')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dev-manifest',required=True)
    parser.add_argument('--raw-dir',required=True)
    parser.add_argument('--workers',type=int,default=12,choices=range(1,17))
    options = parser.parse_args()
    setup(options)
    from summarize import summarize
    summarize()
