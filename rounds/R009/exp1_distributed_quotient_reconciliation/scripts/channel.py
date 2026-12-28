"""Systematic RS(5,4) over GF(256), protected frames and bounded source codecs."""
import ctypes as ct
from functools import lru_cache
import math
import struct
import zlib

import numpy as np

N = 16384
HEADER = struct.Struct('<4sBBHII')
BLOCK = struct.Struct('<4sBBHIIII56x')
assert HEADER.size == 16 and BLOCK.size == 80


def gf_table():
    # Primitive polynomial x^8+x^4+x^3+x^2+1, evaluation at 1..5.
    exp = [1]
    for _ in range(254):
        v = exp[-1] << 1
        exp.append(v ^ (0x11d if v >= 256 else 0))
    assert len(set(exp)) == 255
    log = np.zeros(256, dtype=int)
    log[exp] = np.arange(255)
    mul = np.zeros((256,256), dtype=np.uint8)
    mul[1:,1:] = np.array(exp)[(log[1:,None]+log[None,1:])%255]
    inv = np.array([0]+[exp[-i%255] for i in log[1:]])
    weights = []
    for j in range(1,5):
        w = 1
        for k in range(1,5):
            if k != j:
                w = mul[w, mul[5^k, inv[j^k]]]
        weights.append(w)
    return mul, inv, weights


MUL, INV, WEIGHTS = gf_table()


def linear(data, skip=-1):
    a = np.zeros(240, dtype=np.uint8)
    for j,w in enumerate(WEIGHTS):
        if j != skip:
            a ^= MUL[w, np.frombuffer(data[j],np.uint8)]
    return a


def budget(m):
    size = (m+7)//8
    return size, (size+96+959)//960


def send(payload, mode, stream, m, block, aux=0):
    cap, groups = budget(m)
    assert len(payload) <= cap
    data = payload.ljust(960*groups-96,b'\0') + bytes(16)
    head = BLOCK.pack(b'R09B',mode,stream,m,block,len(payload),aux,0)
    blob = BLOCK.pack(b'R09B',mode,stream,m,block,len(payload),aux,
                      zlib.crc32(head+data)) + data
    packets = []
    for start in range(0,len(blob),960):
        chunks = [blob[i:i+240] for i in range(start,start+960,240)]
        chunks.append(linear(chunks).tobytes())
        for chunk in chunks:
            args = (b'R09F',mode,stream,len(packets),block)
            h12 = HEADER.pack(*args,0)[:12]
            packets.append(HEADER.pack(*args,zlib.crc32(h12+chunk))+chunk)
    assert len(packets) == groups*5 and all(len(p)==256 for p in packets)
    return packets


def receive(packets, mode, stream, m, block):
    cap, groups = budget(m)
    shards = [None]*(5*groups)
    for packet in packets:
        if len(packet) != 256:
            continue
        magic, md, st, i, tag, crc = HEADER.unpack_from(packet)
        if (magic,md,st,tag) != (b'R09F',mode,stream,block) or i>=len(shards):
            continue
        if zlib.crc32(packet[:12]+packet[16:]) == crc:
            shards[i] = packet[16:]
    parts = []
    for base in range(0,len(shards),5):
        row = shards[base:base+5]
        if row.count(None)>1:
            return None
        if None in row[:4]:
            j = row.index(None)
            diff = linear(row,j)^np.frombuffer(row[4],np.uint8)
            row[j] = MUL[INV[WEIGHTS[j]],diff].tobytes()
        parts.extend(row[:4])
    blob = b''.join(parts)
    magic, md, st, rate, tag, n, aux, crc = BLOCK.unpack_from(blob)
    if (magic,md,st,rate,tag) != (b'R09B',mode,stream,m,block) or n>cap:
        return None
    if zlib.crc32(blob[:20]+bytes(4)+blob[24:]) != crc or any(blob[80+n:]):
        return None
    return blob[80:80+n], aux


# libzstd returns one standard self-contained frame.
Z = ct.CDLL('libzstd.so.1')
for name, args in [('compressBound',[ct.c_size_t]),
                   ('compress',[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int]),
                   ('decompress',[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t])]:
    fun = getattr(Z,'ZSTD_'+name)
    fun.argtypes = args
    fun.restype = ct.c_size_t


def zstd(raw):
    cap = Z.ZSTD_compressBound(len(raw))
    buf = ct.create_string_buffer(cap)
    size = Z.ZSTD_compress(buf,cap,raw,len(raw),3)
    assert size <= cap
    return buf.raw[:size]


def unpack(data,n):
    return np.unpackbits(np.frombuffer(data,np.uint8),count=n)


def choose(bits, extra=None):
    raw = np.packbits(bits).tobytes()
    boundaries = np.flatnonzero(bits[:-1]!=bits[1:])+1
    runs = np.diff(np.r_[0,boundaries,len(bits)]).astype('<u2')
    choices = [raw, bytes([int(bits[0])])+runs.tobytes(), zlib.compress(raw), zstd(raw)]
    if extra is not None:
        choices.append(extra)
    i = min(range(len(choices)), key=lambda j:len(choices[j]))
    return bytes([i])+choices[i]


def restore(msg,n):
    flag, data = msg[0],msg[1:]
    size = (n+7)//8
    if flag==1:
        counts = np.frombuffer(data[1:],'<u2')
        assert counts.sum()==n
        return np.repeat((np.arange(len(counts),dtype=np.uint8)&1)^data[0],counts)
    if flag==2:
        data = zlib.decompress(data)
    elif flag==3:
        buf = ct.create_string_buffer(size)
        assert Z.ZSTD_decompress(buf,size,data,len(data)) == size
        data = buf.raw
    else:
        assert flag==0
    assert len(data)==size
    return unpack(data,n)


def prefix(bits,cap):
    # Test every byte-aligned prefix, without assuming monotone compressed lengths.
    floor = min(N,8*(cap-1))
    for n in range(N,floor-1,-8):
        data = choose(bits[:n])
        if len(data)<=cap:
            return data,n
    raise AssertionError('raw capacity')


@lru_cache(None)
def index_count(cap):
    lo,hi = 0,N//2
    while hi-lo>1:
        mid = (lo+hi)//2
        if math.comb(N,mid).bit_length()<=8*(cap-1):
            lo = mid
        else:
            hi = mid
    return lo


@lru_cache(None)
def combinations(k):
    return math.comb(N,k)


def rank_set(indices):
    # Lexicographic enumerative coding. At each slot count subsets starting with 1.
    k = len(indices)
    if k<100:
        rank = sum(math.comb(int(i),j) for j,i in enumerate(indices,1))
    else:
        total = combinations(k)
        rank = 0
        left = k
        prev = -1
        for idx in indices.tolist():
            for i in range(prev+1,idx):
                ones = total*left//(N-i)
                rank += ones
                total -= ones
            total = total*left//(N-idx)
            prev = idx
            left -= 1
    return rank.to_bytes((combinations(k).bit_length()+7)//8,'little')


def unrank_set(data,k):
    total = combinations(k)
    rank = int.from_bytes(data,'little')
    assert 0<=rank<total
    out = np.zeros(N,np.uint8)
    if k<100:
        hi = N
        for j in range(k,0,-1):
            lo = j-1
            while hi-lo>1:
                mid = (lo+hi)//2
                if math.comb(mid,j)<=rank:
                    lo = mid
                else:
                    hi = mid
            out[lo] = 1
            rank -= math.comb(lo,j)
            hi = lo
    else:
        for i in range(N):
            ones = total*k//(N-i)
            if rank<ones:
                out[i] = 1
                total = ones
                k -= 1
                if k==0:
                    break
            else:
                rank -= ones
                total -= ones
    assert rank==0
    return out


def indexes(cost,k,cap):
    idx = np.sort(np.argsort(cost,kind='stable')[:k])
    bits = np.zeros(N,np.uint8)
    bits[idx] = 1
    msg = choose(bits,rank_set(idx))
    assert len(msg)<=cap
    return msg


def read_indexes(msg,k):
    return unrank_set(msg[1:],k) if msg[0]==4 else restore(msg,N)
