"""Block-length-known lossless audit. All code streams are round-trip checked."""
import ctypes as ct
import itertools
import math
import zlib

import numpy as np

LIB = ct.CDLL('libzstd.so.1')
for name,types in [('ZSTD_compress',[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]),
                   ('ZSTD_decompress',[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t])]:
    fn = getattr(LIB,name)
    fn.argtypes = types
    fn.restype = ct.c_size_t


def zstd(raw):
    buf = ct.create_string_buffer(1024)
    n = LIB.ZSTD_compress(buf,len(buf),raw,len(raw),9)
    assert n<=len(buf)
    out = ct.create_string_buffer(len(raw))
    assert LIB.ZSTD_decompress(out,len(raw),buf,n)==len(raw) and out.raw==raw
    return n


def arithmetic(bits,encoded=None):
    """Order-one binary Markov KT model with 32-bit arithmetic intervals."""
    reading = encoded is not None
    top = 1<<32
    half,quarter = top//2,top//4
    lo,hi = 0,top-1
    stream = iter(itertools.chain(np.unpackbits(np.frombuffer(encoded or b'',dtype='u1')).tolist(),
                                  itertools.repeat(0)))
    code = int.from_bytes((encoded or b'')[:4].ljust(4,b'\0'),'big')
    for _ in range(32):
        next(stream)
    out = []
    freq = [[1,1],[1,1]]
    prev = pending = 0
    for bit in bits:
        a,b = freq[prev]
        mid = lo+(hi-lo+1)*a//(a+b)
        if reading:
            bit = int(code>=mid)
            out.append(bit)
        if bit:
            lo = mid
        else:
            hi = mid-1
        freq[prev][bit] += 2
        prev = bit
        while True:
            if hi < half:
                offset = 0
            elif lo >= half:
                offset = half
            elif lo>=quarter and hi<3*quarter:
                offset = quarter
            else:
                break
            if not reading:
                if offset==quarter:
                    pending += 1
                else:
                    v = int(offset==half)
                    out.append(v)
                    out.extend([1-v]*pending)
                    pending = 0
            else:
                code = 2*(code-offset)+next(stream)
            lo,hi = 2*(lo-offset),2*(hi-offset)+1
    if reading:
        return out
    v = int(lo>=quarter)
    return np.packbits(out+[v]+[1-v]*(pending+1)).tobytes()


def empirical(data):
    counts = np.bincount(data)
    return sum(c*math.log2(len(data)/c) for c in counts if c)/8


def audit(bits):
    raw = np.packbits(bits).tobytes()
    seq = bits.tolist()
    enc = arithmetic(seq)
    assert arithmetic([0]*len(seq),enc)==seq
    zl = zlib.compress(raw,9)
    assert zlib.decompress(zl)==raw
    runs = bytes(v for k,g in itertools.groupby(raw)
                 for n in [len(list(g))] for i in range(0,n,255) for v in (min(255,n-i),k))
    assert b''.join(bytes([k])*n for n,k in zip(runs[::2],runs[1::2]))==raw
    lens = dict(raw=len(raw),arithmetic=len(enc),zlib=len(zl),zstd=zstd(raw),rle=len(runs))
    length = min(lens[k] for k in ('raw','arithmetic','zlib','zstd'))
    charged = 1+min(lens.values())
    prev = np.r_[0,bits[:-1]]
    return dict(**lens,H_bit_B=empirical(bits),H_byte_B=empirical(np.frombuffer(raw,'u1')),
                H_next_given_prev_B=sum(empirical(bits[prev==j]) for j in (0,1)),
                min_B=length,delta_B=len(raw)-length,flagged_B=charged,
                flagged_delta_B=len(raw)-charged)


def both(ordered):
    x,u = audit(ordered),audit(ordered[:1536])
    out = {prefix+'_'+k:v for prefix,d in [('X',x),('U',u)] for k,v in d.items()}
    for p in ('','flagged_'):
        deficit = x[p+'delta_B'] + .5*u[p+'delta_B']
        out[p+'combined_deficit_B'] = deficit
        out[p+'gamma_B'] = 46.4-deficit
    return out
