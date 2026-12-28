"""Charged frames, systematic evaluation RS and independent waveform blocks."""
import struct
import ctypes as ct
import zlib
from functools import lru_cache
from itertools import groupby
import numpy as np
from data import events,fronts,spans
from model import level

HEADER = struct.Struct('<4sBBHII')
STEPS = np.array([1.,1.,1.,.25])
CENTER = np.array([0,0,1013,0])
Z = ct.CDLL('libzstd.so.1')
Z.ZSTD_compress.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]
Z.ZSTD_decompress.argtypes = [ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t]


def zstd(x,n=None):
    dest = ct.create_string_buffer(n or (len(x)*2+256))
    m = (Z.ZSTD_compress(dest,len(dest),x,len(x),3) if n is None else
         Z.ZSTD_decompress(dest,n,x,len(x)))
    assert 0<=m<=len(dest)
    return dest.raw[:m]


def shortest(raw,packed):
    rle = b''.join(bytes([len(list(g)),v]) for v,g in groupby(raw))
    flag,payload = min(enumerate((packed,rle,zlib.compress(raw,9),zstd(raw))),key=lambda p:len(p[1]))
    return bytes([flag])+payload


def expand(buf,n):
    flag,p = buf[0],buf[1:]
    if flag==0: return p
    if flag==1: return b''.join(bytes([v])*count for count,v in zip(p[::2],p[1::2]))
    return zlib.decompress(p) if flag==2 else zstd(p,n)


def pack(mode,stream,idx,meta,p):
    assert len(p)==48
    prefix = HEADER.pack(b'R09F',mode,stream,idx,meta,0)[:12]
    return prefix+struct.pack('<I',zlib.crc32(prefix+p))+p


def unpack(packet):
    if len(packet)!=64: return None
    magic,mode,stream,idx,meta,crc = HEADER.unpack_from(packet)
    if magic!=b'R09F' or crc!=zlib.crc32(packet[:12]+packet[16:]): return None
    return mode,stream,idx,meta,packet[16:]


# GF(256) arithmetic with primitive polynomial x^8+x^4+x^3+x^2+1
exp = [1]
for _ in range(254):
    x = exp[-1]*2
    exp.append(x if x<256 else x^0x11d)
log = np.zeros(256,int)
log[exp] = np.arange(255)
mul = np.array(exp,np.uint8)[(log[:,None]+log)%255]
mul[:,0] = mul[0,:] = 0


def inverse(a):
    m = len(a)
    t = np.c_[a,np.eye(m,dtype=np.uint8)]
    for i in range(m):
        r = i+np.flatnonzero(t[i:,i])[0]
        t[[i,r]]=t[[r,i]]
        t[i] = mul[exp[-int(log[t[i,i]])%255],t[i]]
        w = t[:,i].copy()
        w[i]=0
        t ^= mul[w[:,None],t[i]]
    return t[:,m:]


def product(a,b):
    return np.bitwise_xor.reduce(mul[a[:,:,None],b[None,:,:]],1)


@lru_cache(None)
def generator(n,k):
    a = np.array(exp,np.uint8)[(np.arange(n)[:,None]*np.arange(k))%255]
    return product(a,inverse(a[:k]))


@lru_cache(None)
def decode_matrix(n,k,ids):
    return inverse(generator(n,k)[list(ids)])


def encode(data,n,mode,stream,meta):
    k = len(data)
    src = np.frombuffer(b''.join(data),np.uint8).reshape(k,48)
    return [pack(mode,stream,i,meta,p.tobytes()) for i,p in enumerate(product(generator(n,k),src))]


def recover(entries,n,k):
    d = {i:x for mode,stream,i,meta,x in entries}
    if len(d)<k: return {i:v for i,v in d.items() if i<k}
    ids = tuple(sorted(d)[:k])
    data = np.frombuffer(b''.join(d[i] for i in ids),np.uint8).reshape(k,48)
    return {i:v.tobytes() for i,v in enumerate(product(decode_matrix(n,k,ids),data))}


def layout(b,side):
    pos = np.rint(np.linspace(0,b-1,side)).astype(int).tolist()
    n = b-side
    k = n-min(max(1,int(np.ceil(n*.2))),max(0,n-1))
    return pos,n,k


def indices(k,i,stride):
    return np.arange(i*336//k,(i+1)*336//k,stride)


def block(x,k,i):
    # Progressive temporal refinement. Each block starts a new predictor.
    for stride in (1,2,3,4,6,8,12,16,24,32,48,64,96,128):
        ids = indices(k,i,stride)
        if len(ids)>48: continue
        q = np.rint((x[ids]-CENTER)/STEPS).astype(int)
        q[:,3] = level(x[ids,3])
        choices = []
        for lag in ([1,24//stride] if 24%stride==0 and 24//stride<len(q) and stride<24 else [1]):
            delta = np.diff(q,axis=0,prepend=np.zeros((1,4),int))
            if lag>1: delta[lag:] = q[lag:]-q[:-lag]
            zz = (delta<<1)^(delta>>31)
            widths = [int(w).bit_length() for w in zz.max(0)]
            bits = 0
            for row,w in zip(zz.T,widths):
                if w:
                    for v in row: bits = (bits<<w)|int(v)
            raw = zz.astype('<u2').tobytes()
            packed = bytes(widths)+bits.to_bytes((sum(widths)*len(q)+7)//8,'big')
            buf = shortest(raw,packed)
            choices.append(bytes([stride,lag,len(buf)])+buf)
        best = min(choices,key=len)
        if len(best)<=48: return best.ljust(48,b'\0')
    raise ValueError('No waveform encoding fits')


@lru_cache(32768)
def readblock(p,k,i):
    stride,lag,size = p[:3]
    buf = p[3:3+size]
    ids = indices(k,i,stride)
    a = expand(buf,len(ids)*8)
    if buf[0]==0:
        zz = np.zeros((len(ids),4),int)
        bits = int.from_bytes(a[4:],'big')
        for j in reversed(range(4)):
            w = a[j]
            for r in reversed(range(len(ids))):
                zz[r,j] = bits&((1<<w)-1)
                bits >>= w
    else:
        zz = np.frombuffer(a,'<u2').astype(int).reshape(-1,4)
    q = (zz>>1)^-(zz&1)
    for r in range(1,len(q)):
        q[r] += q[r-lag if r>=lag else r-1]
    return ids,q*STEPS+CENTER


def facts(x):
    return tuple((a,d,int(level(p))) for a,d,p in events(x))


def table(ev):
    assert all(a<336 and d<=127 and 4<=p<=255 for a,d,p in ev)
    return b''.join(((a<<15)|(d<<8)|p).to_bytes(3,'little') for a,d,p in ev)


def bitmap(ev):
    u = np.zeros(336,np.uint8)
    for a,d,p in ev: u[a:a+d]=1
    return np.packbits(u).tobytes()+bytes(p for a,d,p in ev)


def summary(ev,aux=None):
    a,b = table(ev),bitmap(ev)
    raw = bytes([int(len(b)<len(a)),len(ev)])+min([a,b],key=len)
    if aux is not None: raw += np.packbits(aux).tobytes()
    payload = shortest(raw,raw)
    assert len(payload)<=96
    return payload.ljust(48 if len(payload)<=48 else 96,b'\0'),len(payload)


def desummary(payload,joint):
    s = expand(payload,200)
    flag,n = s[:2]
    if flag:
        t = spans(np.unpackbits(np.frombuffer(s[2:44],np.uint8)))
        ev = tuple((int(a),int(b-a),p) for (a,b),p in zip(t,s[44:44+n]))
        end = 44+n
    else:
        end = 2+3*n
        ev = tuple((v>>15,(v>>8)&127,v&255) for v in
                   (int.from_bytes(s[i:i+3],'little') for i in range(2,end,3)))
    return ev,np.unpackbits(np.frombuffer(s[end:],np.uint8))[:330].astype(bool) if joint else None


def witness_bits(ev):
    # 4-bit count and 15 triples, zero padded. No variable-length side channel.
    if len(ev)>15: return None
    return np.unpackbits(np.frombuffer(bytes([len(ev)])+table(ev).ljust(45,b'\0'),np.uint8))[4:]


def linear(seed):
    bits = np.unpackbits(np.frombuffer(seed,np.uint8))[:379]
    return np.lib.stride_tricks.sliding_window_view(bits,364)[:,::-1].copy()


def witness(ev,rng):
    # Uniform Toeplitz matrix: 32 seed bits in meta, 347 more in the payload.
    seed = rng.bytes(48)
    u = witness_bits(ev)
    assert u is not None
    w = np.packbits((linear(seed)@u)&1).tobytes()
    return (seed[4:]+w).ljust(48,b'\0'),int.from_bytes(seed[:4],'little')


def filter_list(cands,p,meta):
    mat = linear(meta.to_bytes(4,'little')+p[:44])
    target = np.unpackbits(np.frombuffer(p[44:46],np.uint8))
    ids,bits = [],[]
    for i,ev in enumerate(cands):
        u = witness_bits(ev)
        if u is not None:
            ids.append(i)
            bits.append(u)
    if not ids: return []
    return [cands[ids[j]] for j in np.flatnonzero((((np.array(bits)@mat.T)&1)==target).all(1))]


def frame(base,side,mode,meta):
    b = len(base)+(0 if not side else len(side)//48+2)
    if not side: return base
    pos,_,_ = layout(b,b-len(base))
    aux = encode([side[i:i+48] for i in range(0,len(side),48)],len(pos),mode,1,meta)
    src = iter(base)
    return [aux[pos.index(i)] if i in pos else next(src) for i in range(b)]


def receive(received,b):
    valid = [t for t in map(unpack,received) if t is not None]
    y = np.full((336,4),np.nan)
    if not valid: return y,None,0
    mode = valid[0][0]
    ns = {0:0,1:3,2:3,3:4,4:3,5:4}[mode]
    _,n,k = layout(b,ns)
    for i,p in recover([t for t in valid if t[1]==0],n,k).items():
        ids,v = readblock(p,k,i)
        y[ids] = v
    aux = [t for t in valid if t[1]==1]
    if not aux or len(aux)<ns-2: return y,None,0
    dec = recover(aux,ns,ns-2)
    side = b''.join(dec[i] for i in range(ns-2))
    meta = aux[0][3]
    return y,side if mode==1 else side[:meta],meta
