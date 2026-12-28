import ctypes as ct
import struct
import zlib
from collections import Counter
import numpy as np

Z = ct.CDLL('libzstd.so.1')
size = ct.c_size_t
ptr = ct.c_void_p
Z.ZSTD_compress.argtypes = [ptr,size,ptr,size,ct.c_int]
Z.ZSTD_decompress.argtypes = [ptr,size,ptr,size]
Z.ZSTD_compress.restype = Z.ZSTD_decompress.restype = size
COUNT = Counter()
HEADER = struct.Struct('<4sBBHII')
assert HEADER.size==16


def zstd(raw):
    out = ct.create_string_buffer(len(raw)+512)
    n = Z.ZSTD_compress(out,len(out),raw,len(raw),9)
    assert n<=len(out)
    return out.raw[:n]


def unzip(flag,raw,n):
    if flag==0:
        return raw
    if flag==1:
        return b''.join(bytes([b])*k for k,b in zip(raw[::2],raw[1::2]))
    if flag==2:
        return zlib.decompressobj().decompress(raw)
    if flag==3:
        # Single compressed block without its end cannot be treated as decoded.
        buf = ct.create_string_buffer(n)
        k = Z.ZSTD_decompress(buf,n,raw,len(raw))
        return buf.raw[:k] if k<=n else b''
    raise ValueError(flag)


def codecs(raw):
    a = np.frombuffer(raw,'u1')
    idx = np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,len(a)]
    counts = np.diff(idx)
    if max(counts,default=0)<256:
        rle = np.column_stack((counts,a[idx[:-1]])).astype('u1').tobytes()
    else:
        rle = b''.join(bytes([min(255,int(k)-t),int(a[i])])
                       for i,k in zip(idx,counts) for t in range(0,k,255))
    return [raw,rle,zlib.compress(raw,9),zstd(raw)]


def shortest(raw):
    streams = codecs(raw)
    flag = min(range(4),key=lambda k:len(streams[k]))
    assert unzip(flag,streams[flag],len(raw))==raw
    return bytes([flag])+streams[flag],list(map(len,streams))


def frame(mode,stream,meta,data):
    cap = (448,320)[stream-1]
    assert isinstance(data,bytes) and len(data)<=cap
    body = data.ljust(cap,b'\0')
    h = HEADER.pack(b'R09F',mode,stream,0,meta,0)[:12]
    return HEADER.pack(b'R09F',mode,stream,0,meta,zlib.crc32(h+body))+body


def read(pkt,stream):
    assert type(pkt) is bytes and len(pkt)==(464,336)[stream-1]
    magic,mode,s,index,meta,crc = HEADER.unpack_from(pkt)
    assert (magic,s,index)==(b'R09F',stream,0)
    assert crc==zlib.crc32(pkt[:12]+pkt[16:])
    COUNT['crc_checked']+=1
    return mode,meta,pkt[16:]


def common(mode,meta,data):
    pkt1 = frame(mode,1,meta,data)
    assert len(pkt1)<=464
    a,b = read(pkt1,1),read(pkt1,1)
    assert a==b
    COUNT['common']+=1
    return a


def private(mode,who,data,aux=0,share=False):
    pkt2 = frame(mode,2,(aux<<1)|who,data)
    assert len(pkt2)<=336 and 464+len(pkt2)==800
    rx = read(pkt2,2)
    if share:
        assert read(pkt2,2)==rx
    assert rx[0]==mode and rx[1]&1==who
    COUNT['private']+=1
    COUNT['wire_'+str(mode)]+=800
    return rx[1]>>1,rx[2]


def bits(x,width=1):
    return ((np.asarray(x,dtype=np.int32).reshape(-1,1)>>np.arange(width-1,-1,-1))&1).astype('u1').ravel()


def ints(b,width):
    return b.reshape(-1,width) @ (1<<np.arange(width-1,-1,-1))


def pack(b):
    return np.packbits(b).tobytes()


def unpack(raw):
    return np.unpackbits(np.frombuffer(raw,'u1'))


def check_crc():
    for stream in (1,2):
        p = frame(1,stream,7,b'abc')
        for k in (8,16,-1):
            bad = bytearray(p)
            bad[k]^=1
            try:
                read(bytes(bad),stream)
            except AssertionError:
                continue
            raise RuntimeError('CRC accepted damage')
