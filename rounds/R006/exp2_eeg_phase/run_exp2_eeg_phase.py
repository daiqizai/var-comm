"""CPU-only, independently framed EEG cross-spectrum experiment."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key]='1'
import argparse, binascii, csv, ctypes as ct, hashlib, json, math, multiprocessing as mp
from functools import lru_cache
from pathlib import Path
import struct, subprocess, tempfile
import numpy as np
from scipy.fft import dct
from scipy.spatial.distance import cdist


ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
PS=[0.,.05,.1,.2]
NTR=64
SEED=60602
PH=['Phase_Zero','Phase_FixedRefElectrode','Phase_CausalMaxElectrode',
    'Phase_EnergyMatchedPermuted','Phase_Pancharatnam','ComplexLS_Paid2B',
    'ComplexLS_Paid4B','RealGain_Paid1B_Plus_Pancharatnam','12-Mode Fixed Laplacian + Residual']
TD='TimeDomain_DPCM_Bitshuffle_Zstd_RS'
BASES=['Identity','DCT','Graph','KLT']
METHODS=[(b,r) for b in BASES for r in ([0,2,4] if b!='KLT' else range(8))]+[('Graph',8),('Time',9)]
def name(b,r):
    return TD if r==9 else (PH[r] if b=='KLT' or r==8 else b+'_'+PH[r])
PROPOSED=PH[4]
SHORT=['Short_SVD1','Short_KLT1','Short_Graph1','Short_KLT_VQ','Short_Graph_VQ']
WINDOW=np.hanning(161)[:-1]
ORDER=np.concatenate([np.arange(23)[::(-1)**t]+23*t for t in range(13)])

RNG=np.random.default_rng(SEED)
W=RNG.normal(size=(64,64))+1j*RNG.normal(size=(64,64))
W/=np.linalg.norm(W,axis=0)

def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)

def compile_lib(directory):
    global LIB
    lib=Path(directory)/'codec.so'
    subprocess.run(['g++','-O3','-std=c++17','-fPIC','-shared','-march=native',
                    '-ffp-contract=off',str(ROOT/'codec.cpp'),'-l:libzstd.so.1','-o',str(lib)],
                   check=True,env={**os.environ,'TMPDIR':str(directory)})
    LIB=ct.CDLL(str(lib))
    LIB.ZSTD_compress.restype=ct.c_size_t
    LIB.coh.restype=None

def read_input(s):
    sid=s['subject_id']
    assert s['edf_rel']==f'eegmmidb/{sid}/{sid}R04.edf' and sid[1:].isdigit() and sid[0]=='S'
    assert s['segment_starts_s']==[8,28,48,68,88,108] and s['segment_len_s']==4
    path=RAW/s['edf_rel']
    assert 'holdout_locked' not in str(path.resolve())
    data=path.read_bytes()
    assert hashlib.sha256(data).hexdigest()==s['file_sha256'],sid
    n=int(data[252:256]);pos=256
    def field(width):
        nonlocal pos
        values=[data[pos+i*width:pos+(i+1)*width].strip().decode('ascii') for i in range(n)]
        pos+=n*width
        return values
    labels=[v.strip('.').upper() for v in field(16)[:64]]
    field(80)
    assert set(field(8)[:64])=={'uV'}
    p0,p1,d0,d1=(np.array(field(8)[:64],float) for _ in range(4))
    field(80)
    ns=np.array(field(8),int)
    field(32)
    assert pos==int(data[184:192]) and np.all(ns[:64]==160*float(data[244:252]))
    samples=np.frombuffer(data,'<i2',offset=pos).reshape(int(data[236:244]),ns.sum())
    eeg=samples[:,:ns[:64].sum()].reshape(len(samples),64,ns[0]).transpose(0,2,1).reshape(-1,64)
    segments=np.stack([eeg[int(t*160):int(t*160)+640] for t in s['segment_starts_s']])
    assert segments.shape==(6,640,64)
    return labels,(segments-d0)*((p1-p0)/(d1-d0))+p0

def stft(x):
    v=np.lib.stride_tricks.sliding_window_view(x,160,axis=-2)[...,::40,:,:]
    a=np.fft.rfft(v*WINDOW,axis=-1)[...,8:31].swapaxes(-1,-2)/WINDOW.sum()
    return np.ascontiguousarray(a.reshape(*x.shape[:-2],299,64))

def graph(labels,cov):
    # Approximate 10-10 layout, with lateral extensions at temporal rows.
    rows=['FP1 FPZ FP2','AF7 AF3 AFZ AF4 AF8','F7 F5 F3 F1 FZ F2 F4 F6 F8',
          'FT7 FC5 FC3 FC1 FCZ FC2 FC4 FC6 FT8','T9 T7 C5 C3 C1 CZ C2 C4 C6 T8 T10',
          'TP7 CP5 CP3 CP1 CPZ CP2 CP4 CP6 TP8','P7 P5 P3 P1 PZ P2 P4 P6 P8',
          'PO7 PO3 POZ PO4 PO8','O1 OZ O2','IZ']
    coords={}
    for i,row in enumerate(rows):
        a=row.split()
        for j,l in enumerate(a):
            coords[l]=((j-(len(a)-1)/2)*(1.45 if len(a)==5 else 1),i)
    xy=[coords[l] for l in labels]
    dist=cdist(xy,xy)
    edges=(dist>0)&(dist<=1.55)
    sd=np.sqrt(cov.diagonal())
    corr=cov/np.maximum(1e-12,np.outer(sd,sd))
    weights=edges*np.exp(-dist**2/2)*(1+.5*np.clip(corr,-1,1))
    val,b=np.linalg.eigh(np.diag(weights.sum(1))-weights)
    assert val[1]>1e-8
    parent=np.array([-1]+[np.argmin(dist[i,:i]) for i in range(1,64)],np.int32)
    return b,np.where(np.triu(edges,1)),parent

def units(x):
    return x/np.maximum(1e-20,np.linalg.norm(x,axis=-1,keepdims=True))

def learn_codebook(v):
    # Projective Lloyd steps in the first 16 modes, antipodal/global phase invariant.
    v=units(v)
    c=v[np.linspace(0,len(v)-1,256,dtype=int)].copy()
    for _ in range(8):
        dots=v@c.conj().T
        idx=np.abs(dots).argmax(1)
        new=np.zeros_like(c)
        np.add.at(new,idx,v*np.exp(-1j*np.angle(dots[np.arange(len(v)),idx]))[:,None])
        c=units(new)
    return c

def fit(train):
    global BASE,SCALE,EDGES,PARENT,LABELS,CZ,BOOK,TRAIN_SEG
    cov=np.zeros((64,64));pool=[];TRAIN_SEG=[]
    for i,s in enumerate(train):
        labels,raw=read_input(s)
        if not i:LABELS=labels
        assert labels==LABELS
        x=stft(raw)
        flat=x.reshape(-1,64)
        cov+=(flat.conj().T@flat).real
        pool.append(flat[::6])
        TRAIN_SEG.append((s['subject_id'],i%6,raw[i%6],x[i%6]))
    cov/=len(train)*6*299
    CZ=LABELS.index('CZ')
    lap,EDGES,PARENT=graph(LABELS,cov)
    BASE=dict(zip(BASES,[np.eye(64),dct(np.eye(64),norm='ortho'),lap,np.linalg.eigh(cov)[1][:,::-1]]))
    SCALE={};BOOK={}
    for key,b in BASE.items():
        b=BASE[key]=np.ascontiguousarray(b)
        assert np.allclose(b.T@b,np.eye(64))
        sd=np.maximum(np.diag(b.T@cov@b),1e-15)**.5
        SCALE[key]=np.clip((sd/np.median(sd))**.25,.5,2)
        if key in ('Graph','KLT'):
            BOOK[key]=learn_codebook(np.vstack(pool)@b[:,:16])@b[:,:16].T

def gf_table():
    exp=[1]
    for _ in range(254):
        v=exp[-1]*2
        exp.append(v^285 if v>=256 else v)
    log=np.zeros(256,int);log[exp]=np.arange(255)
    tab=np.array(exp,np.uint8)[(log[:,None]+log)%255]
    tab[0]=0;tab[:,0]=0
    return tab,np.array(exp,np.uint8)[-log%255]
GF,INV=gf_table()

@lru_cache(None)
def generator(k):
    # Systematic Cauchy RS over disjoint field sets.
    return np.vstack([np.eye(k,dtype=np.uint8),INV[np.arange(k,16)[:,None]^np.arange(k)]])

def gfprod(a,b):
    return np.bitwise_xor.reduce(GF[a[:,:,None],b[None,:,:]],axis=1)

@lru_cache(8192)
def recover_matrix(k,missing,parity):
    g=generator(k)
    r=np.eye(k,dtype=np.uint8)
    r[list(missing)]=g[list(parity)]
    h=np.eye(k,dtype=np.uint8)
    for i in missing:
        j=next(j for j in missing if j>=i and r[j,i])
        for mat in (r,h):
            mat[[i,j]]=mat[[j,i]]
        inv=INV[r[i,i]]
        for mat in (r,h):mat[i]=GF[inv,mat[i]]
        v=r[:,i].copy();v[i]=0
        for mat in (r,h):mat^=GF[v[:,None],mat[i]]
    known=sorted(set(range(k))-set(missing))
    h[:,known]^=r[:,known]
    return h[list(missing)]

def frame(block,k,i,payload):
    data=struct.pack('>2sBBBBH',b'E2',1,block,k,i,512)+bytes(payload)
    return data+struct.pack('>H',binascii.crc_hqx(data,65535))

def receive(packets,block,k):
    valid={}
    for p in packets:
        if len(p)!=522 or binascii.crc_hqx(p[:-2],65535)!=int.from_bytes(p[-2:],'big'):continue
        magic,ver,b,rate,i,n=struct.unpack('>2sBBBBH',p[:8])
        if (magic,ver,b,rate,n)==(b'E2',1,block,k,512) and i<16:
            valid[i]=p[8:-2]
    return valid

def rs_rx(valid,k):
    out={i:v for i,v in valid.items() if i<k}
    if len(valid)>=k and len(out)<k:
        lost=tuple(i for i in range(k) if i not in out)
        parity=tuple(sorted(i for i in valid if i>=k)[:len(lost)])
        src=out.copy();src.update(zip(lost,(valid[i] for i in parity)))
        mat=np.frombuffer(b''.join(src[i] for i in range(k)),np.uint8).reshape(k,512)
        rec=gfprod(recover_matrix(k,lost,parity),mat)
        out.update(zip(lost,map(bytes,rec)))
    return out

@lru_cache(64)
def traces(sid,seg,budget):
    u=np.random.default_rng([SEED,int(sid[1:]),seg,budget]).random((NTR,budget))
    return np.concatenate([u>=p for p in PS])

def channel(payloads,k,patterns):
    # Parse once for pure erasures. Memoize identical received sets within each block.
    blocks=len(payloads)//k
    masks=np.zeros((len(patterns),len(payloads)),bool);received=[]
    for b in range(blocks):
        data=payloads[b*k:(b+1)*k]
        par=gfprod(generator(k)[k:],data)
        frames=[frame(b,k,i,p) for i,p in enumerate(np.vstack((data,par)))]
        valid=receive(frames,b,k)
        assert len(valid)==16
        seen={}
        for j,mask in enumerate(patterns[:,b*16:b*16+16]):
            key=mask.tobytes()
            if key not in seen:
                out=rs_rx({i:valid[i] for i in np.flatnonzero(mask)},k)
                for i,v in out.items():assert v==data[i].tobytes()
                seen[key]=list(out)
                if len(out)==k and len(received)==b*k:received.extend(out[i] for i in range(k))
            masks[j,b*k:(b+1)*k][seen[key]]=True
    assert len(received)==len(payloads)  # zero-erasure trajectory supplies the decoded cache
    uniq,idx=np.unique(masks,axis=0,return_inverse=True)
    return np.frombuffer(b''.join(received),np.uint8).reshape(-1,512),uniq,idx

def op(x,y):
    a=np.sum(np.abs(x)**2,axis=-1)
    b=np.sum(np.abs(y)**2,axis=-1)
    inner=np.sum(x.conj()*y,axis=-1)
    det=a*b-abs(inner)**2
    close=det<1e-7*a*b
    if np.any(close):
        # Avoid cancellation for collinear or nearly equal input vectors.
        residual=y[close]-x[close]*(inner[close]/a[close])[...,None]
        det=np.array(det)
        det[close]=a[close]*np.sum(abs(residual)**2,axis=-1)
    return .5*(np.abs(a-b)+np.sqrt((a-b)**2+4*np.maximum(0,det)))

def power(x):
    return np.abs(x@W)**2,np.abs(x[:,EDGES[0]]-x[:,EDGES[1]])**2*.5

def measures(x,y,keep,truth):
    # Exact per-cell zero fallback for all three power statistics.
    t=np.sum(abs(x)**2,axis=1)**2
    def ratio(a,b):
        return (keep@b+(1.-keep)@a)/max(a.sum(),1e-30)
    vals=[ratio(t,op(x,y)**2)]
    for u,v in zip(truth,power(y)):
        vals.append(ratio((u*u).sum(1),((u-v)**2).sum(1)))
    co=np.zeros(len(keep))
    LIB.coh(len(keep),ptr(x),ptr(y),ptr(keep),ptr(co))
    return np.column_stack(vals+[co])

def shuffled(x):
    ids=np.argsort(np.linalg.norm(x,axis=1))
    src=np.empty_like(ids)
    rng=np.random.default_rng(SEED)
    for band in np.array_split(ids,30):
        cycle=rng.permutation(band)
        src[cycle]=np.roll(cycle,1)
    return np.ascontiguousarray(x[src])

def codec(raw,x,b,r,budget,k,patterns,train=False,truth=None):
    m=k*(budget//16);td=r==9
    length=640 if td else 299
    bounds=np.arange(m+1)*length//m
    packets=np.zeros((m,512),np.uint8)
    energy=ct.c_double();total=used=0
    if not td:
        z=np.ascontiguousarray((x@BASE[b])[ORDER])
        alt=shuffled(z) if r==3 else z
    for i,(l,h) in enumerate(zip(bounds,bounds[1:])):
        if td:
            size=LIB.time_encode(int(h-l),ptr(raw[l:h]),ptr(PARENT),ptr(packets[i]))
        else:
            size=LIB.encode(int(h-l),r,CZ,ptr(z[l:h]),ptr(alt[l:h]),ptr(BASE[b]),ptr(SCALE[b]),
                            ptr(packets[i]),ct.byref(energy))
            total+=energy.value
        assert 0<size<=512,(b,r,size,h-l)
        used+=size
    rx,masks,idx=channel(packets,k,patterns)
    decoded=np.empty_like(raw if td else z)
    for i,(l,h) in enumerate(zip(bounds,bounds[1:])):
        if td:
            rc=LIB.time_decode(int(h-l),ptr(rx[i]),ptr(PARENT),ptr(decoded[l:h]))
        else:
            rc=LIB.decode(int(h-l),r,ptr(SCALE[b]),ptr(rx[i]),ptr(decoded[l:h]))
        assert rc==0
    keep=np.repeat(masks,np.diff(bounds),axis=1)
    if td:
        diff=np.diff(raw,axis=0,prepend=raw[:1])
        diff[bounds[:-1]]=raw[bounds[:-1]]
        total=(diff**2).sum()
        values=[]
        for mask in keep:
            y=stft(decoded*mask[:,None])
            if train:values.append((op(x,y)**2).sum()/np.sum(np.sum(abs(x)**2,axis=1)**2))
            else:values.append(measures(x,y,np.ones((1,299),np.uint8),truth)[0])
        values=np.array(values)
    else:
        y=np.empty_like(x)
        y[ORDER]=decoded@BASE[b].T
        keep=np.ascontiguousarray(keep[:,np.argsort(ORDER)],np.uint8)
        if train:
            a=np.sum(abs(x)**2,axis=1)**2
            values=(keep@(op(x,y)**2)+(1.-keep)@a)/a.sum()
        else:values=measures(x,y,keep,truth)
    if train:return values[idx[1:]].mean()
    return values[idx].reshape(4,NTR,4).mean(1),total,used

KGRID=range(8,17)
def tuning(i):
    sid,j,raw,x=TRAIN_SEG[i]
    p=traces(sid,j,32)
    patterns=np.vstack([p[:1],p[2*NTR:3*NTR]])
    return [[codec(raw,x,b,r,32,k,patterns,True) for k in KGRID] for b,r in METHODS]

def short_packets(x):
    # Five 1-packet challengers, plus an encoder choice signaled by the first byte.
    u,s,v=np.linalg.svd(x,full_matrices=False)
    best=np.inf;selected=None
    for j,key in enumerate(SHORT):
        packet=bytearray([j])
        if j<3:
            if j==0:
                scale=np.float32(np.max(abs(v[0]))/127)
                packet+=struct.pack('<f',scale)+np.rint(v[0].view(float)/scale).astype('i1').tobytes()
                vec=units(np.frombuffer(packet,'i1',128,5).astype(float).view(complex))
            else:vec=BASE['KLT' if j==1 else 'Graph'][:,0]
            amp=abs(x@vec.conj())
            step=np.float32(amp.max()/255+1e-20)
            packet+=struct.pack('<f',step)+np.rint(amp/step).astype('u1').tobytes()
        else:
            book=BOOK['KLT' if j==3 else 'Graph']
            scores=abs(x@book.conj().T)
            ids=scores.argmax(1)
            amp=scores.max(1)
            step=np.float32(np.sqrt(amp.max())/31+1e-20)
            q=np.rint(np.sqrt(amp)/step).astype('u1')
            packet+=struct.pack('<f',step)+ids.astype('u1').tobytes()
            packet+=np.packbits((q[:,None]>>np.arange(5))&1).tobytes()
        assert len(packet)<=512
        p=frame(0,1,0,packet.ljust(512,b'\0'))
        y=short_rx(receive([p],0,1))
        err=np.sum(op(x,y)**2)
        if err<best:best=err;selected=p
        yield key,p,len(packet)
    yield 'Short_Adaptive',selected,512

def short_rx(valid):
    if 0 not in valid:return np.zeros((299,64),complex)
    p=valid[0];j=p[0]
    if j<3:
        if j==0:
            vec=units(np.frombuffer(p,'i1',128,5).astype(float).view(complex))
            offset=133
        else:
            vec=BASE['KLT' if j==1 else 'Graph'][:,0];offset=1
        amp=np.frombuffer(p,'u1',299,offset+4)*float(struct.unpack_from('<f',p,offset)[0])
    else:
        vec=BOOK['KLT' if j==3 else 'Graph'][np.frombuffer(p,'u1',299,5)]
        bits=np.unpackbits(np.frombuffer(p,'u1',187,304))[:1495].reshape(-1,5)
        amp=((bits@(1<<np.arange(5)))*struct.unpack_from('<f',p,1)[0])**2
    return np.ascontiguousarray(amp[:,None]*vec,dtype=complex)

def fano():
    # Construct the real STFT right inverse on 8 bins separated by 3 Hz.
    # Batch 640 unit impulses into ten simultaneous 64-channel transforms.
    a=stft(np.eye(640).reshape(640,10,64).transpose(1,0,2)).transpose(0,2,1).reshape(640,299)
    a=a.reshape(640,13,23)[:,:,::3].reshape(640,-1).T
    mat=np.vstack((a.real,a.imag))
    sv=np.linalg.svd(mat,compute_uv=False)
    rng=np.random.default_rng(SEED)
    signs=rng.choice([-1,1],(104,63,2))
    target=np.column_stack((np.ones(104), (signs[:,:,0]+1j*signs[:,:,1])/np.sqrt(2)))
    real=np.linalg.lstsq(mat,np.vstack([target.real,target.imag]),rcond=None)[0]
    z=stft(real).reshape(13,23,64)[:,::3].reshape(104,64)
    z0=z[:,:1];q=z[:,1:]
    realpart=(abs(z0+q)**2-abs(z0-q)**2)/4
    imagpart=(abs(z0-1j*q)**2-abs(z0+1j*q)**2)/4
    assert np.all(np.sign(np.stack([realpart,imagpart],2))==signs)
    err=float(abs(z-target).max())
    assert err<1e-9 and sv[-1]>1e-6
    n=signs.size
    def bound(p):return n*(1+p*math.log2(p)+(1-p)*math.log2(1-p))
    from scipy.optimize import brentq
    return dict(real_rank=int(np.linalg.matrix_rank(mat)),bins=list(range(8,31,3)),cells=104,
                singular_min=sv[-1],condition=sv[0]/sv[-1],max_inverse_error=err,sign_errors=0,
                independent_bits=n,bit_error_assumption=.07,fano_bits=bound(.07),
                max_bit_error_for_8271=brentq(lambda p:bound(p)-8271,.01,.2),
                exceeds_8192=bool(bound(.07)>8192),unconditional_Ep_bound=False)

def tests():
    rng=np.random.default_rng(SEED)
    x=units(rng.normal(size=(100,64))+1j*rng.normal(size=(100,64)))
    y=units(rng.normal(size=(100,64))+1j*rng.normal(size=(100,64)))
    y*=rng.random((100,1))*2
    y[0]=0;y[1]=x[1];y[2]=1j*x[2];y[3]=x[3]+1e-9*y[3]
    norms=[np.linalg.norm(np.outer(u,u.conj())-np.outer(v,v.conj()),2) for u,v in zip(x,y)]
    delta=float(np.max(np.abs(norms-op(x,y))))
    assert delta<1e-12
    for k in KGRID:
        packets=rng.integers(256,size=(k,512),dtype=np.uint8)
        masks=np.vstack([np.ones(16,bool),rng.random((120,16))>.25,np.zeros(16,bool)])
        rx,alive,inv=channel(packets,k,masks)
        assert np.array_equal(rx,packets)
        assert np.array_equal(alive[inv],masks[:,:k]|(masks.sum(1)[:,None]>=k))
    packet=bytearray(frame(0,13,1,bytes(512)));packet[100]^=1
    assert not receive([packet],0,13)
    # Compare the subset cache to explicit complex coherencies.
    x=rng.normal(size=(299,64))+1j*rng.normal(size=(299,64));y=x[::-1].copy()
    masks=np.ascontiguousarray(rng.random((7,299))>.25,np.uint8);masks[0]=0
    y[23:,0]=1e-16
    masks[1,:23]=0
    def explicit(z):
        a=units(z.reshape(13,23,64).transpose(1,2,0))
        i,j=np.triu_indices(64,1)
        return (a@a.conj().swapaxes(1,2))[:,i,j]
    ref=explicit(x)
    exp=np.array([np.sum(abs(explicit(y*m[:,None])-ref)**2)/np.sum(abs(ref)**2) for m in masks])
    got=np.zeros(len(masks));LIB.coh(len(masks),ptr(x),ptr(y),ptr(masks),ptr(got))
    assert abs(exp-got).max()<1e-11
    # Wide plane must be paid, and a surviving single shard must decode without neighbors.
    v=np.zeros((6,64),complex);v[0,0]=400+100j
    pkt=np.zeros(512,np.uint8);b=np.eye(64);sc=np.ones(64);e=ct.c_double()
    used=LIB.encode(6,4,10,ptr(v),ptr(v),ptr(b),ptr(sc),ptr(pkt),ct.byref(e))
    assert 0<used<=512 and pkt[6]&2
    decoded=np.zeros_like(v)
    assert LIB.decode(6,4,ptr(sc),ptr(pkt),ptr(decoded))==0
    assert abs(decoded-v).max()<1
    return dict(wide_plane_test=True,op_max_abs=delta,coherence_max_abs=float(abs(exp-got).max()),
                crc_corruption_rejected=True,rs_cases=len(KGRID)*122)

def zbytes(rows):
    data=np.clip(np.rint(np.ascontiguousarray(rows).view(float)/.02),-127,127).astype('i1')
    buf=ct.create_string_buffer(256)
    return np.array([LIB.ZSTD_compress(buf,256,ptr(row),128,2) for row in data])

def triangles(x):
    z=units(x.reshape(13,23,64))
    u,v,q=[a.reshape(-1,64) for a in (z[:-1,1:],z[1:,:-1],z[1:,1:])]
    def dot(a,b):return np.sum(a.conj()*b,axis=1)
    def align(ref,w):return w*np.exp(-1j*np.angle(dot(ref,w)))[:,None]
    v=align(u,v)
    a,b,c=abs(dot(u,q)),abs(dot(v,q)),abs(dot(u,v))
    phi=abs(np.angle(dot(u,v)*dot(v,q)*dot(q,u)))
    anchor=(u+v)/2
    single=align(u,q)-u
    joint=align(anchor,q)-anchor
    ds,dj=[np.sum(abs(m)**2,axis=1) for m in (single,joint)]
    calc=1+(1+c)/2-np.sqrt(np.maximum(0,a*a+b*b+2*a*b*np.cos(phi)))
    err=abs(calc-dj).max()
    assert err<1e-11
    bs,bj=[zbytes(m@BASE['KLT']) for m in (single,joint)]
    return np.column_stack([a,b,c,phi,ds,dj,bs,bj]),err

FIELDS=['subject_id','budget_packets','wire_bytes','erase_p','method','space_basis','phase_rule',
        'op_err_Ep','rand_filter_err','bipolar_highfreq_err','agg_coherence_err','pre_quant_resid_energy',
        'scheme','rs_k','mean_used_payload_bytes','segments','traces_per_segment']
def evaluate(s):
    labels,raw=read_input(s)
    assert labels==LABELS
    sid=s['subject_id'];scores={};tri=[];errors=[]
    def add(key,values,e,used):
        scores.setdefault(key,[]).append(np.column_stack((values,np.full(4,e),np.full(4,used))))
    for j,(seg,x) in enumerate(zip(raw,stft(raw))):
        truth=power(x)
        for budget in (16,32,64):
            p=traces(sid,j,budget)
            for b,r in METHODS:
                method=name(b,r);phase=PH[r] if r!=9 else 'Time_DPCM'
                val=codec(seg,x,b,r,budget,13,p,truth=truth)
                add((budget,method,b,phase,'fixed',13),*val)
                if budget==32:
                    k=TUNED[method]
                    if k!=13:val=codec(seg,x,b,r,budget,k,p,truth=truth)
                    add((budget,method,b,phase,'tuned',k),*val)
        p=traces(sid,j,1)
        for key,pkt,used in short_packets(x):
            # The only possible reception outcomes are the valid packet and no packet.
            y=short_rx(receive([pkt],0,1))
            both=measures(x,y,np.array([[0]*299,[1]*299],np.uint8),truth)
            val=both[p[:,0].astype(int)].reshape(4,NTR,4).mean(1)
            add((1,key,'Adaptive' if key=='Short_Adaptive' else key.split('_')[1],'None','short',1),
                val,float((abs(x)**2).sum()),used)
        arr,err=triangles(x);tri.append(arr);errors.append(err)
    rows=[]
    for (n,key,b,phase,scheme,k),v in scores.items():
        assert len(v)==6
        for prob,means in zip(PS,np.mean(v,axis=0)):
            assert np.isfinite(means).all()
            rows.append([sid,n,n*522,prob,key,b,phase,*means[:5],scheme,k,means[5],6,NTR])
    return rows,np.vstack(tri),max(errors)

def writecsv(file,header,rows):
    with (OUT/file).open('w',newline='') as fd:
        w=csv.writer(fd);w.writerow(header);w.writerows(rows)

def writejson(file,x):
    (OUT/file).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def run(args):
    global RAW,TUNED
    assert 'holdout_locked' not in str(args.dev_manifest.resolve())+str(args.raw_dir.resolve())
    RAW=args.raw_dir
    data=args.dev_manifest.read_bytes()
    subs=json.loads(data)['subjects']
    train,cal=([s for s in subs if s['role']==r] for r in ('dev_train','dev_cal'))
    assert len(train)==53 and len(cal)==21 and len({s['subject_id'] for s in subs})==len(subs)==74
    OUT.mkdir(exist_ok=True)
    checks=tests();entropy=fano()
    print('Unit tests',checks,'Fano',entropy,flush=True)
    fit(train)
    print('Train fit complete',flush=True)
    with mp.get_context('fork').Pool(args.workers) as pool:
        perf=np.mean(pool.map(tuning,range(len(train)),chunksize=1),axis=0)
    names=[name(*item) for item in METHODS]
    TUNED={key:int(KGRID[row.argmin()]) for key,row in zip(names,perf)}
    info=dict(seed=SEED,manifest_sha256=hashlib.sha256(data).hexdigest(),dev_train=len(train),dev_cal=len(cal),
              tests=checks,fano=entropy,train_tuning=dict(k_grid=list(KGRID),p=.1,
              mean_Ep=dict(zip(names,perf.tolist())),selected=TUNED),electrode_labels=LABELS,
              bipolar_pairs=len(EDGES[0]),zstd_runtime=LIB.ZSTD_versionNumber(),gpu_hours=0.)
    writejson('engineering_checks.json',info)
    print('Train rates',TUNED,flush=True)
    rows=[];tri=[];errs=[]
    with mp.get_context('fork').Pool(args.workers) as pool:
        for s,(r,a,e) in zip(cal,pool.imap(evaluate,cal)):
            rows+=r;tri.append(a);errs.append(e)
            print(s['subject_id'],len(rows),flush=True)
    writecsv('per_subject_metrics.csv',FIELDS,rows)
    info['bargmann_max_abs']=max(errs)
    writejson('engineering_checks.json',info)
    from analysis_eeg import summarize
    summarize(OUT,np.stack(tri))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--raw-dir',type=Path,required=True)
    ap.add_argument('--dev-manifest',type=Path,required=True)
    ap.add_argument('--workers',type=int,default=12)
    args=ap.parse_args()
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        compile_lib(d)
        run(args)
