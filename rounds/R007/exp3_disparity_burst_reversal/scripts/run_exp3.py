#!/usr/bin/env python3
"""R007 EXP3. CPU only. All RX functions consume bytes or decoded symbols only."""
import argparse
import csv
import ctypes as ct
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

SEED = 20261228
RATES = (8, 16, 24, 31, 32, 40, 47, 48, 56, 63, 64)
KSET = (24, 28, 32, 40, 48)
METRICS = ('U_edge', 'U_all_05', 'U_all_10', 'MAE', 'RMSE')
DIRECTION = np.array([1, 1, 1, -1, -1])
OUT = Path(__file__).resolve().parents[1] / 'results'
MANIFEST = '4dd29e8b24303e8fe2312af254a8ce47f2a41112493ac94c99705f5b8337be08'
DEFAULT = 32.
P = 1008
HEADER = struct.Struct('<4sBBHII')
SINGLE = 'Fixed_SingleMDS_OptimalK'
UEP = 'Fixed_ProgWavelet_2LayerUEP'
MDC = 'Fixed_SpatialMDC_Checkerboard'
TS = 'Fixed_SpatialTimeSharing_Concavified'
PAID = 'PaidCSI_Exact'
NOISY = 'PaidCSI_Noisy5pct'
SHUFFLE = 'PaidCSI_Shuffled'
FREE = 'FreeCSI_Oracle'
# The same kernel runs the forward and inverse causal predictor. The adaptive
# range coder models the mask with causal context only, reset at every frame.
CPP = r"""
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
using U=uint32_t;
using B=uint8_t;
extern "C" int maskcodec(B *m, int h, int w, B *buf, int dec){
    U lo=0,hi=~0u,code=0, count[1024][2]={};
    int pos=0;
    if(dec) for(int j=0;j<4;j++) code=(code<<8)|buf[pos++];
    auto get=[&](int y,int x){return y<0||x<0||x>=w?1:int(m[y*w+x]);};
    for(int y=0;y<h;y++) for(int x=0;x<w;x++){
        int c=get(y,x-1)*2+get(y,x-2);
        for(int j=-2;j<=2;j++) c=c*2+get(y-1,x+j);
        for(int j=-1;j<=1;j++) c=c*2+get(y-2,x+j);
        U *a=count[c];
        U mid=lo+uint64_t(hi-lo)*(2*a[0]+1)/(2*a[0]+2*a[1]+2);
        B &bit=m[y*w+x];
        if(dec) bit=code>mid;
        a[bit]++;
        if(bit) lo=mid+1; else hi=mid;
        while((lo>>24)==(hi>>24)){
            if(dec) code=(code<<8)|buf[pos++]; else buf[pos++]=lo>>24;
            lo<<=8; hi=(hi<<8)|255;
        }
    }
    if(!dec) for(int j=3;j>=0;j--) buf[pos++]=lo>>(8*j);
    return pos;
}
extern "C" int med(float *src,B *valid,B *priority,int h,int w,int fine,int coarse,
                   B *buf,float *recon,int dec){
    vector<int> q(h*w);
    int pos=0;
    for(int i=0;i<h*w;i++){
        int a=i%w?q[i-1]:(i>=w?q[i-w]:0);
        int b=i>=w?q[i-w]:a,c=i>=w&&i%w?q[i-w-1]:b;
        int pred=max(min(a,b),min(max(a,b),a+b-c));
        int step=priority&&priority[i]?fine:coarse, r=0;
        if(valid[i]){
            if(dec){
                int u=0,s=0;
                do{u|=(buf[pos]&127)<<s;s+=7;}while(buf[pos++]&128);
                r=(u>>1)^-(u&1);
            }else{
                r=lround((src[i]*256.-pred)/step);
                U u=2*abs(r)-(r<0);
                while(u>=128){buf[pos++]=128|(u&127);u>>=7;}
                buf[pos++]=u;
            }
        }
        q[i]=pred+step*r;
        if(dec) recon[i]=q[i]/256.f;
    }
    return pos;
}
// Reversible CDF 5/3, symmetric end extension, odd dimensions supported.
static void line(int *x,int n,int stride,int *t,bool inv){
    int m=(n+1)/2;
    if(n<2) return;
    for(int i=0;i<n;i++) t[i]=x[(inv?((i&1)?m+i/2:i/2):i)*stride];
    auto predict=[&](int sign){
        for(int i=1;i<n;i+=2) t[i]+=sign*((t[i-1]+t[i+1<n?i+1:i-1])>>1);
    };
    auto update=[&](int sign){
        for(int i=0;i<n;i+=2) t[i]+=sign*((t[i?i-1:1]+t[i+1<n?i+1:i-1]+2)>>2);
    };
    if(inv){update(-1);predict(1);}else{predict(-1);update(1);}
    for(int i=0;i<n;i++) x[(inv?i:((i&1)?m+i/2:i/2))*stride]=t[i];
}
extern "C" void wave(int *x,int h,int w,int levels,int inv){
    vector<int> t(max(h,w));
    for(int j=0;j<levels;j++){
        int l=inv?levels-1-j:j, a=1<<l, H=(h+a-1)/a,W=(w+a-1)/a;
        auto rows=[&](){for(int i=0;i<H;i++)line(x+i*w,W,1,t.data(),inv);};
        auto cols=[&](){for(int i=0;i<W;i++)line(x+i,H,w,t.data(),inv);};
        if(inv){cols();rows();}else{rows();cols();}
    }
}
extern "C" void mix(B *dst,B *src,B *coef,B *mul,int n,int k,int w){
    for(int i=0;i<n;i++) for(int j=0;j<k;j++){
        B c=coef[i*k+j]; if(!c)continue;
        B *row=mul+256*c;
        for(int a=0;a<w;a++) dst[i*w+a]^=row[src[j*w+a]];
    }
}
"""


def init(lib):
    global native, zstd
    native = ct.CDLL(lib)
    zstd = ct.CDLL('libzstd.so.1')
    zstd.ZSTD_versionNumber.restype = ct.c_uint
    zstd.ZSTD_compress.restype = zstd.ZSTD_decompress.restype = ct.c_size_t
    zstd.ZSTD_getFrameContentSize.restype = ct.c_ulonglong


def ptr(a):
    return None if a is None else ct.c_void_p(a.ctypes.data)


def compress(raw):
    dst = ct.create_string_buffer(len(raw)*2+1024)
    n = zstd.ZSTD_compress(dst, len(dst), raw, len(raw), 6)
    assert n <= len(dst)
    return dst.raw[:n]


def decompress(blob):
    n = zstd.ZSTD_getFrameContentSize(blob, len(blob))
    assert n < 20_000_000
    dst = ct.create_string_buffer(n)
    assert zstd.ZSTD_decompress(dst, n, blob, len(blob)) == n
    return dst.raw


def manifest(root):
    b = (root/'splits/R007/dev_only/exp3_dev_manifest.json').read_bytes()
    assert hashlib.sha256(b).hexdigest() == MANIFEST
    return json.loads(b)


def read_scene(root, item):
    raw = (root/item['rel_pfm']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == item['pfm_sha256']
    f = io.BytesIO(raw)
    assert f.readline().strip() == b'Pf'
    w, h = map(int, f.readline().split())
    assert float(f.readline()) == -1 and f'{h}x{w}' == item['q_shape']
    d = np.frombuffer(f.read(), '<f4').reshape(h, w)[::-1].copy()
    v = np.isfinite(d) & (d > 0)
    core = np.zeros_like(v)
    for a, b in [(np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:])]:
        with np.errstate(invalid='ignore'):
            jump = v[a] & v[b] & (np.abs(d[a]-d[b]) > 2)
        core[a] |= jump
        core[b] |= jump
    return d, v, ndi.maximum_filter(core, size=5) & v


def score(truth, recon):
    d, v, edge = truth
    err = np.abs(np.asarray(recon, np.float64)-d)
    e = err[v]
    return np.array([(err[edge] <= .5).mean(), (e <= .5).mean(), (e <= 1).mean(),
                     e.mean(), np.sqrt(np.mean(e*e))])


def encode_mask(v):
    v = np.ascontiguousarray(v, np.uint8)
    buf = ct.create_string_buffer(4*v.size+64)
    n = native.maskcodec(ptr(v), *v.shape, buf, 0)
    return struct.pack('<HHH', *v.shape, n)+buf.raw[:n]


def decode_mask(data):
    h, w, n = struct.unpack_from('<HHH', data)
    v = np.empty((h, w), np.uint8)
    assert native.maskcodec(ptr(v), h, w, data[6:6+n], 1) == n
    return v.view(bool), data[6+n:]


def med_encode(d, v, coarse, fine=0, priority=None):
    buf = ct.create_string_buffer(4*d.size)
    n = native.med(ptr(d), ptr(v), ptr(priority), *d.shape, fine, coarse, buf, None, 0)
    return struct.pack('<I', coarse)+compress(buf.raw[:n])


def med_decode(blob, v, fine=0, priority=None):
    coarse, = struct.unpack_from('<I', blob)
    raw = decompress(blob[4:])
    out = np.empty(v.shape, np.float32)
    assert native.med(None, ptr(v), ptr(priority), *v.shape, fine, coarse, raw, ptr(out), 1) == len(raw)
    return out


def transform(x, inverse=False, levels=5):
    a = np.array(x, dtype=np.int32, order='C', copy=True)
    native.wave(ptr(a), *a.shape, levels, int(inverse))
    return a


def coefficients(d, v):
    indices = ndi.distance_transform_edt(~v, return_distances=False, return_indices=True)
    x = np.rint(d[tuple(indices)]*256).astype(np.int32)
    c = transform(x)
    assert np.array_equal(transform(c, True), x)
    return c


def planes_encode(c, step):
    mag = np.abs(c)//step
    bits = int(mag.max()).bit_length()
    # MSB-first magnitude planes followed by signs on significant samples.
    parts = [np.packbits((mag >> j) & 1).tobytes() for j in reversed(range(bits))]
    parts.append(np.packbits(c[mag != 0] < 0).tobytes())
    return struct.pack('<IB', step, bits)+compress(b''.join(parts))


def planes_decode(blob, shape):
    step, bits = struct.unpack_from('<IB', blob)
    mag = np.zeros(shape, np.int32)
    data = np.frombuffer(decompress(blob[5:]), np.uint8)
    stride = (mag.size+7)//8
    for j in range(bits):
        mag *= 2
        mag += np.unpackbits(data[j*stride:(j+1)*stride], count=mag.size).reshape(shape)
    sig = mag != 0
    mag[sig] = (mag[sig]*step+step//2)*(1-2*np.unpackbits(
        data[bits*stride:], count=int(sig.sum())).astype(np.int32))
    return mag


def wave_decode(blob, v):
    return transform(planes_decode(blob, v.shape), True)/256.


def fit(encoder, capacity, start=256):
    """Bracket, bisect on the 1/256 px grid, audit the finer neighbourhood."""
    lo, hi = 0, start
    while len(encoder(hi)) > capacity:
        lo, hi = hi, 2*hi
        if hi > 2**24:
            raise ValueError(f'no feasible step at {capacity} bytes')
    while lo+1 < hi:
        m = (lo+hi)//2
        if len(encoder(m)) <= capacity:
            hi = m
        else:
            lo = m
    for m in range(max(1, hi-5), hi):
        if len(encoder(m)) <= capacity:
            hi = m
            break
    return hi, encoder(hi)


# Lagrange evaluation over GF(256) with primitive element 2 mod 0x11d.
exp = np.empty(255, np.uint8)
log = np.zeros(256, np.int32)
x = 1
for j in range(255):
    exp[j], log[x] = x, j
    x = (x << 1) ^ (0x11d if x & 128 else 0)
mul = exp[(log[:, None]+log[None, :]) % 255]
mul[0] = mul[:, 0] = 0


@lru_cache(None)
def matrix(sources, targets):
    a = np.array(sources)
    den = np.sum(log[a[:, None] ^ a], axis=1)
    out = np.zeros((len(targets), len(a)), np.uint8)
    for i, t in enumerate(targets):
        if t in sources:
            out[i, sources.index(t)] = 1
        else:
            z = log[t ^ a]
            out[i] = exp[(z.sum()-z-den) % 255]
    return out


def combine(rows, sources, targets):
    if sources == targets:
        return rows
    coef = matrix(sources, targets)
    out = np.zeros((len(targets), rows.shape[1]), np.uint8)
    native.mix(ptr(out), ptr(rows), ptr(coef), ptr(mul), *coef.shape, rows.shape[1])
    return out


def order(n, k):
    if n >= 63 and k == 32:
        return tuple(range(16))+tuple(range(32, 48))+tuple(range(16, 32))+tuple(range(48, n))
    return tuple(range(n))


def rs_encode(blob, n, k, width):
    data = struct.pack('<I', len(blob))+blob
    assert len(data) <= k*width
    symbols = np.frombuffer(data.ljust(k*width, b'\0'), np.uint8).reshape(k, width)
    system = order(n, k)[:k]
    return combine(symbols, system, tuple(range(n)))


def rs_decode(packets, n, k):
    ids = tuple(sorted(packets))[:k]
    if len(ids) < k:
        return None
    rows = np.frombuffer(b''.join(packets[i] for i in ids), np.uint8).reshape(k, -1)
    blob = combine(rows, ids, order(n, k)[:k]).tobytes()
    size, = struct.unpack_from('<I', blob)
    assert size+4 <= len(blob)
    return blob[4:4+size]


def packet(mode, layer, idx, meta, payload):
    header = HEADER.pack(b'R07F', mode, layer, idx, meta, 0)
    return header[:12]+struct.pack('<I', zlib.crc32(header[:12]+payload))+payload


def unpack(b):
    magic, mode, layer, idx, meta, crc = HEADER.unpack_from(b)
    assert magic == b'R07F' and zlib.crc32(b[:12]+b[16:]) == crc
    return mode, layer, idx, meta, b[16:]


def transmit(mode, n, k, base, width=P, enhancement=None, ke=0):
    # 1 = single, 2 = UEP, 3 = MDC, 4 = time sharing.
    chunks = 2 if mode == 3 else 1
    m = n//chunks
    packets = []
    for j in range(chunks):
        rows = rs_encode(base[j] if chunks == 2 else base, m, k, width)
        if ke:
            extra = enhancement[j] if chunks == 2 else enhancement
            rows = np.hstack((rows, rs_encode(extra, m, ke, P-width)))
        for i, row in enumerate(rows):
            packets.append(packet(mode, j+1, j*m+i, width*65536+ke*256+k, row.tobytes()))
    assert all(len(b) == 1024 for b in packets)
    assert len(packets)*1024+(1024 if n == 63 else 0) == 65536
    return packets


def recover(received):
    rows = [unpack(b) for b in received]
    mode, _, _, meta, _ = rows[0]
    k, ke, width = meta % 256, (meta >> 8) % 256, meta >> 16
    assert all(r[0] == mode and r[3] == meta for r in rows)
    chunks = 2 if mode == 3 else 1
    layers = []
    for j in range(chunks):
        m = 64//chunks  # paid CSI omits evaluation point 63
        part = {i-j*m: row for _, layer, i, _, row in rows if layer == j+1}
        base = rs_decode({i: row[:width] for i, row in part.items()}, m, k)
        extra = rs_decode({i: row[width:] for i, row in part.items()}, m, ke) if ke and base else None
        layers.append((base, extra))
    return mode, tuple(layers)


STATES = (tuple(tuple(i for i in range(64) if i//16 != j) for j in range(4)),
          (tuple(range(64)), tuple(range(32)), tuple(range(32, 64))))
WEIGHTS = (np.full(4, .25), np.array([.5, .25, .25]))


def channel(truth, packets, expected):
    # Cache reconstruction only after actual CRC and RS on every state and
    # comparison of all successfully decoded source streams with TX bytes.
    cache = {}
    result = []
    for states in STATES:
        values = []
        for ids in states:
            rec = recover([packets[i] for i in ids if i < len(packets)])
            for pair, sent in zip(rec[1], expected, strict=True):
                for blob, orig in zip(pair, sent):
                    assert blob is None or blob == orig
            if rec not in cache:
                cache[rec] = score(truth, reconstruct(*rec))
            values.append(cache[rec])
        result.append(np.array(values))
    return result


def single_decode(blob):
    v, data = decode_mask(blob)
    return (med_decode, wave_decode)[data[0]](data[1:], v)


def single_curves(truth, mask, c):
    d, v, _ = truth
    streams, rows = {}, []
    encoders = (lru_cache(None)(lambda s: med_encode(d, v, s)),
                lru_cache(None)(lambda s: planes_encode(c, s)))
    # Sizes can have isolated downward excursions. Certify the bisection
    # solutions with one shared scan of *all* finer steps, from k=64 down.
    first = [1, 1]
    for k in sorted(set(RATES+KSET), reverse=True):
        options = []
        for mode, encode in enumerate(encoders):
            cap = k*P-5-len(mask)
            bound, _ = fit(encode, cap)
            step = next(s for s in range(first[mode], bound+1) if len(encode(s)) <= cap)
            first[mode] = step
            body = encode(step)
            blob = mask+bytes([mode])+body
            options.append((score(truth, single_decode(blob)), blob, step))
        best = int(options[1][0][0] > options[0][0][0])
        streams[k] = (options[best][1], options[0][1])
        if k in RATES:
            row = dict(k=k, capacity_B=k*P, mask_with_shape_B=len(mask),
                       selected=('MED', 'CDF53')[best])
            for label, (values, blob, step) in zip(('MED', 'CDF53', 'V'), options+[options[best]]):
                row[label+'_delta'] = step/256
                row[label+'_used_B'] = len(blob)+4
                row.update({label+'_'+key: val for key, val in zip(METRICS, values)})
            rows.append(row)
    return streams, rows[::-1]


def uep(truth, mask, c, width, ke):
    # Base magnitude bins. Refinement describes the remaining magnitude bits
    # by successively halving bin size. Sign is sent only for new nonzeros.
    step, base = fit(lru_cache(None)(lambda s: planes_encode(c, s)), 32*width-len(mask)-4)
    mag = np.abs(c)
    remainder = (mag % step)*256//step
    # Complete high planes + a final partial plane, in raster order.
    capacity = ke*(P-width)-4
    size = c.size
    bits = np.concatenate([np.packbits((remainder >> j) & 1) for j in range(7, -1, -1)])
    signs = np.packbits((c < 0) & (mag < step))

    def prefix(n):
        # Send signs only where the current prefix introduces significance.
        lo = np.unpackbits(bits[:n])
        planes = np.zeros(bits.size*8, np.uint8)
        planes[:lo.size] = lo
        new = planes.reshape(8, -1)[:, :size].any(axis=0) & (mag.ravel() < step)
        sign = np.packbits(np.unpackbits(signs, count=size)[new])
        return struct.pack('<I', n)+compress(bits[:n].tobytes()+sign.tobytes())

    lo, hi = 0, bits.size+1
    while hi-lo > 1:
        mid = (hi+lo)//2
        if len(prefix(mid)) <= capacity:
            lo = mid
        else:
            hi = mid
    base, extra = mask+base, prefix(lo)
    packets = transmit(2, 64, 32, base, width, extra, ke)
    return channel(truth, packets, [(base, extra)])


def decode_uep(base, extra):
    v, data = decode_mask(base)
    c = planes_decode(data, v.shape)
    if extra:
        step, = struct.unpack_from('<I', data)
        n, = struct.unpack_from('<I', extra)
        stream = np.frombuffer(decompress(extra[4:]), np.uint8)
        stride = (c.size+7)//8
        bits = np.zeros(8*stride, np.uint8)
        bits[:n] = stream[:n]
        rem = np.unpackbits(bits).reshape(8, -1)[:, :c.size]
        frac = (2**np.arange(7, -1, -1) @ rem).reshape(v.shape)
        depth = np.minimum(8, n//stride+(np.arange(c.size)//8 < n % stride)).reshape(v.shape)
        mag = (np.abs(c)//step)*step
        new = (mag == 0) & (frac > 0)
        neg = c < 0
        neg[new] = np.unpackbits(stream[n:], count=int(new.sum()))
        sig = (mag > 0) | new
        c = (mag+(frac+(128 >> depth))*step//256)*sig*(1-2*neg.astype(int))
    return transform(c, True)/256.


def checker(v, j):
    y, x = np.indices(v.shape)
    return (x+y) % 2 == j


def mdc(truth, mask, width):
    d, v, _ = truth
    bases, extras = [], []
    for j in range(2):
        select = checker(v, j)
        side = np.ascontiguousarray(v & select)
        # Pack alternating rows into dense half-width subimages.
        sv = pack_side(side, j)
        sd = pack_side(d, j)
        _, body = fit(lru_cache(None)(lambda s: med_encode(sd, sv, s)), 16*width-4-len(mask))
        bases.append(mask+body)
        residual = sd-med_decode(body, sv)
        _, extra = fit(lru_cache(None)(lambda s: med_encode(residual, sv, s)), 32*(P-width)-4)
        extras.append(extra)
    packets = transmit(3, 64, 16, bases, width, extras, 32)
    return channel(truth, packets, list(zip(bases, extras)))


def pack_side(a, j):
    b = np.zeros((a.shape[0], (a.shape[1]+1)//2), a.dtype)
    for parity in (0, 1):
        rows = a[parity::2, (parity ^ j)::2]
        b[parity::2, :rows.shape[1]] = rows
    return b


def decode_mdc(layers):
    present = []
    for j, (base, extra) in enumerate(layers):
        if base is None:
            continue
        v, body = decode_mask(base)
        if not present:
            out = np.full(v.shape, np.nan, np.float32)
        select = checker(v, j)
        sv = pack_side(v & select, j)
        vals = med_decode(body, sv)
        if extra:
            vals += med_decode(extra, sv)
        out[v & select] = vals[sv]
        present.append(j)
    if len(present) == 1:
        # Pick the more consistent opposite pair, use median near occlusions.
        p = np.pad(out, 1, constant_values=np.nan)
        l, r = p[1:-1, :-2], p[1:-1, 2:]
        u, b = p[:-2, 1:-1], p[2:, 1:-1]
        h, z = np.abs(l-r), np.abs(u-b)
        interp = np.where(np.isfinite(h) & (~np.isfinite(z) | (h < z)), (l+r)/2, (u+b)/2)
        missing = v & ~np.isfinite(out)
        out[missing] = interp[missing]
        missing = v & ~np.isfinite(out)
        neighbors = np.stack([a[missing] for a in (l, r, u, b)])
        has = np.isfinite(neighbors).any(axis=0)
        fill = np.full(has.size, DEFAULT)
        fill[has] = np.nanmedian(neighbors[:, has], axis=0)
        out[missing] = fill
    assert np.isfinite(out[v]).all()
    return out


def lowpass(c):
    # Five-level LL coefficients are at the upper left. Use a 3-level
    # transform of the signal instead to retain spatial resolution.
    a = transform(transform(c, True), levels=3)
    ll = a[:(a.shape[0]+7)//8, :(a.shape[1]+7)//8]
    return compress(np.rint(ll/256).astype('<i2').tobytes())


def priority_map(low, v, q):
    h, w = v.shape
    ll = np.frombuffer(decompress(low), '<i2').reshape((h+7)//8, (w+7)//8)
    grad = ndi.maximum_filter(ll, 3)-ndi.minimum_filter(ll, 3)
    priority = ndi.zoom(grad.astype(float), (h/grad.shape[0], w/grad.shape[1]), order=1)
    idx = np.flatnonzero(v)
    n = len(idx)*q//4
    top = idx[np.argsort(-priority.ravel()[idx], kind='stable')[:n]]
    region = np.zeros(v.shape, bool)
    region.flat[top] = True
    return region


def sharing(truth, mask, low, region, q, f, b):
    d, v, _ = truth
    prefix = mask+struct.pack('<BH', q, len(low))+low

    @lru_cache(None)
    def encode(scale):
        fine = (f*scale+255)//256
        coarse = (b*scale+255)//256
        return struct.pack('<I', fine)+med_encode(d, v, coarse, fine, region)

    budget = 48*P-4-len(prefix)
    if len(encode(256)) <= budget:
        scale = 256
    else:
        lo, scale = 256, 512
        while len(encode(scale)) > budget:
            lo, scale = scale, scale*2
        while scale-lo > 1:
            m = (lo+scale)//2
            if len(encode(m)) <= budget:
                scale = m
            else:
                lo = m
    base = prefix+encode(scale)
    values = channel(truth, transmit(4, 64, 48, base), [(base, None)])
    return values, dict(fine_px=((f*scale+255)//256)/256, coarse_px=((b*scale+255)//256)/256,
                        used_B=4+len(base), LL_B=len(low))


def reconstruct(mode, layers):
    if all(base is None for base, _ in layers):
        return DEFAULT
    base, extra = layers[0]
    if mode == 1:
        return single_decode(base)
    if mode == 2:
        return decode_uep(base, extra)
    if mode == 3:
        return decode_mdc(layers)
    assert mode == 4
    v, data = decode_mask(base)
    q, size = struct.unpack_from('<BH', data)
    fine, = struct.unpack_from('<I', data, 3+size)
    return med_decode(data[7+size:], v, fine, priority_map(data[3:3+size], v, q))


def micro_block(truth):
    d, v, edge = truth
    h, w = v.shape
    strength = np.zeros_like(d)
    with np.errstate(invalid='ignore'):
        for axis in (0, 1):
            pair = v & np.roll(v, 1, axis)
            jump = np.where(pair, np.abs(d-np.roll(d, 1, axis)), 0)
            strength += np.minimum(jump, 16)*(jump > 2)
    total = ndi.uniform_filter(strength, 32)
    central = np.s_[h//4:3*h//4, w//4:3*w//4]
    y, x = np.unravel_index(total[central].argmax(), total[central].shape)
    y, x = int(y+h//4-16), int(x+w//4-16)
    return x, y, tuple(a[y:y+32, x:x+32].copy() for a in truth)


yy, xx = np.indices((32, 32))
DESIGN = np.stack((xx-15.5, yy-15.5, np.ones_like(xx)), axis=2)
CUTS = [field > t for field in (xx, yy, (xx+yy)/2, (xx-yy+31)/2) for t in (8, 15, 22)]


def surface(cut, params):
    ab = np.frombuffer(params, '<f4').reshape(2, 3)
    return (DESIGN*ab[CUTS[cut].astype(int)]).sum(axis=2)


def micro_rx(wire):
    mode, cut, _, meta, body = unpack(wire)
    v, data = decode_mask(body)
    if mode in (5, 8):
        step, n = struct.unpack_from('<IH', data, 24)
        pred = surface(cut, data[:24])
        raw = zlib.decompress(data[30:30+n])
        if mode == 8:
            u = np.frombuffer(raw, np.uint8).astype(int)
            q = np.cumsum((u >> 1) ^ -(u & 1))
        else:
            q = np.frombuffer(raw, '<i2')
        pred[v] += q*(step/256)
        return pred
    n, = struct.unpack_from('<H', data)
    return (med_decode, wave_decode)[mode-6](data[2:2+n], v)


def micro(truth):
    x, y, block = micro_block(truth)
    d, v, edge = block
    assert edge.any()
    mask = encode_mask(v)
    c = coefficients(d, v)
    models = []
    for cut, side in enumerate(CUTS):
        groups = [v & ~side, v & side]
        if min(s.sum() for s in groups) < 3:
            continue
        params = np.array([np.linalg.lstsq(DESIGN[s], d[s], rcond=None)[0] for s in groups],
                          dtype='<f4').tobytes()
        residual = d[v]-surface(cut, params)[v]
        models.append((cut, params, residual))
    rows = []
    for size in (256, 512, 768, 960):
        cap = size-16-len(mask)
        row = dict(x=x, y=y, wire_B=size, valid=int(v.sum()), edge=int(edge.sum()),
                   mask_with_shape_B=len(mask), default_edge=score(block, DEFAULT)[0])

        def evaluate(mode, cut, data):
            wire = packet(mode, cut, 0, (y << 16)+x, (mask+data).ljust(size-16, b'\0'))
            assert len(wire) == size
            return score(block, micro_rx(wire)), len(mask)+len(data)+16, cut

        planes, variants = [], []
        for cut, params, residual in models:
            def encode(step):
                q = np.rint(residual*256/step)
                if np.abs(q).max() > 32767:
                    return bytes(cap+1)
                z = zlib.compress(q.astype('<i2').tobytes(), 9)
                return params+struct.pack('<IH', step, len(z))+z
            planes.append(evaluate(5, cut, fit(encode, cap)[1]))
            # Additional sensitivity: first differences of quantized
            # residuals, signed-byte zigzag and zlib. Mode 8 in the header.
            def predict(step):
                r = np.diff(np.rint(residual*256/step).astype(int), prepend=0)
                if r.min() < -128 or r.max() > 127:
                    return bytes(cap+1)
                z = zlib.compress(((r << 1) ^ (r >> 31)).astype(np.uint8).tobytes(), 9)
                return params+struct.pack('<IH', step, len(z))+z
            variants.append(evaluate(8, cut, fit(predict, cap)[1]))
        best = max(planes, key=lambda item: (item[0][0], -item[0][3]))
        strong = max(planes+variants, key=lambda item: (item[0][0], -item[0][3]))
        rivals = []
        for mode, enc in enumerate((lambda s: med_encode(d, v, s), lambda s: planes_encode(c, s)), 6):
            body = fit(enc, cap-2)[1]
            rivals.append(evaluate(mode, 0, struct.pack('<H', len(body))+body))
        win = int(rivals[1][0][0] > rivals[0][0][0])
        row.update(plane_cut=best[2], candidate=('MED', 'CDF53')[win])
        row.update(strong_cut=strong[2], strong_mode=5 if strong is best else 8)
        for name, (vals, used, _) in zip(('plane', 'strong', 'candidate'), (best, strong, rivals[win])):
            row[name+'_used_B'] = used
            row.update({name+'_'+key: a for key, a in zip(METRICS, vals)})
        rows.append(row)
    return rows


PRED = 'Fixed_MED_OptimalK'
FIXED = (SINGLE, PRED, UEP, MDC, TS)
GRID = {
    SINGLE: list(reversed(KSET)), PRED: list(reversed(KSET)),
    UEP: [(w, ke) for w in (378, 504, 630, 756, 882) for ke in (48, 64)],
    MDC: [252, 378, 504, 630, 756, 882],
    TS: [(q, f, b) for q in range(5) for f in (64, 128, 192, 256)
         for b in (256, 512, 1024, 2048) if (q or f == 256) and (q < 4 or b == 256)]
}


def scene_job(job):
    root, item, frozen = job
    t = read_scene(root, item)
    d, v, edge = t
    mask = encode_mask(v)
    assert np.array_equal(decode_mask(mask)[0], v)
    c = coefficients(d, v)
    streams, rows = single_curves(t, mask, c)
    low = lowpass(c)
    maps = {}
    trials, details = {}, {}

    @lru_cache(None)
    def single(n, k, med=False):
        blob = streams[k][int(med)]
        return channel(t, transmit(1, n, k, blob), [(blob, None)])

    for method, grid in GRID.items():
        trials[method] = {}
        for config in grid:
            if frozen and config not in frozen[method] and not (
                    method == TS and config in frozen['theta_S']):
                continue
            if method in (SINGLE, PRED):
                state = single(64, config, method == PRED)
            elif method == UEP:
                state = uep(t, mask, c, *config)
            elif method == MDC:
                state = mdc(t, mask, config)
            else:
                q = config[0]
                if q not in maps:
                    maps[q] = priority_map(low, v, q)
                state, detail = sharing(t, mask, low, maps[q], *config)
                details[config] = detail
            trials[method][config] = state
    # Binary high/low feedback, no identification of which V half survived.
    actions = [(single(63, 47)[0], single(63, 48)[0]),
               (single(63, 31)[1], single(63, 63)[1])]
    free = [single(64, 48)[0], np.vstack((single(64, 64)[1][0], single(64, 32)[1][1:]))]
    count = [actions[0][0].copy(), actions[1][0].copy()]
    count[0][3] = actions[0][1][3]
    count[1][0] = actions[1][1][0]
    count[1][1] = single(63, 32)[1][1]
    for k in RATES:
        # A systematic transmission verifies each rate point, including the
        # 8-packet and 64-packet endpoints, at full reception.
        blob = streams[k][0]
        full = recover(transmit(1, 64, k, blob))
        assert full == (1, ((blob, None),))
        measured = score(t, reconstruct(*full))
        row = next(r for r in rows if r['k'] == k)
        assert np.array_equal(measured, [row['V_'+m] for m in METRICS])
    result = dict(name=item['scene_name'], family=item['scene_family'], split=item['role'],
                  mask_B=len(mask), edge=int(edge.sum()), valid=int(v.sum()), rates=rows,
                  trials=trials, actions=actions, free=free, count=count, ts=details,
                  micro=micro(t), fallback=score(t, DEFAULT))
    print('verified', item['role'], item['scene_name'], flush=True)
    return result


def groups(data):
    return {f: [s for s in data if s['family'] == f] for f in dict.fromkeys(s['family'] for s in data)}


def freeze(data):
    families = groups(data)
    assert len(families) == 4 and all(s['split'] == 'dev_train' for s in data)
    choices, logbook = {}, {}
    for method, grid in GRID.items():
        logbook[method] = []
        for key in grid:
            vals = [np.mean([np.mean([w @ s['trials'][method][key][i][:, 0] for s in scenes])
                             for scenes in families.values()]) for i, w in enumerate(WEIGHTS)]
            logbook[method].append(dict(config=key, S=vals[0], V=vals[1]))
        choices[method] = [max(logbook[method], key=lambda r: r[ch])['config'] for ch in 'SV']
    winners = [max(FIXED, key=lambda m: max(r[ch] for r in logbook[m])) for ch in 'SV']
    choices['theta_S'] = [max((r for r in logbook[TS] if r['config'][0] == q),
                              key=lambda r: r['S'])['config'] for q in range(5)]
    return choices, winners, logbook


def experiment(root, lib, jobs):
    dataset = manifest(root)
    data = []
    with ProcessPoolExecutor(jobs, initializer=init, initargs=(lib,)) as executor:
        for split in ('dev_train', 'dev_eval'):
            work = [(root, s, None if not data else choices)
                    for s in dataset['scenes'] if s['role'] == split]
            data.extend(executor.map(scene_job, work))
            if split == 'dev_train':
                choices, winners, logbook = freeze(data)
                print('frozen S,V', choices, winners, flush=True)
    return data, choices, winners, logbook


def policy_results(s, choices, index):
    rng = np.random.default_rng([SEED, index])
    u, flip = rng.random((2, 64))
    perm = rng.permutation(64)
    measured, mc, audit = {}, {}, {}
    for i, (ch, w) in enumerate(zip('SV', WEIGHTS)):
        ids = np.searchsorted(w.cumsum(), u)
        high = np.arange(len(w)) == (3 if ch == 'S' else 0)
        low_out, high_out = s['actions'][i]
        realized = high[ids]
        wrong = realized ^ (flip < .05)
        shuffled = realized[perm]
        assert shuffled.sum() == realized.sum()
        audit[ch] = dict(histogram=np.bincount(ids, minlength=len(w)).tolist(),
                         high=int(realized.sum()), shuffled_high=int(shuffled.sum()),
                         noisy_errors=int((wrong != realized).sum()))
        exact = {m: s['trials'][m][choices[m][i]][i] for m in FIXED}
        exact.update({FREE: s['free'][i], 'PaidCSI_CountDiagnostic': s['count'][i]})
        if i == 0:
            exact['PaidCSI_Constant47'] = low_out
            for key in choices['theta_S']:
                exact[f'TimeSharing_theta_{key[0]/4:.2f}'] = s['trials'][TS][key][i]
        for m, states in exact.items():
            measured[ch, m] = w @ states
            mc[ch, m] = states[ids].mean(axis=0)
        for m, prob, draws in [(PAID, high, realized), (NOISY, .05+.90*high, wrong),
                               (SHUFFLE, np.full(len(w), w @ high), shuffled)]:
            measured[ch, m] = w @ (prob[:, None]*high_out+(1-prob[:, None])*low_out)
            mc[ch, m] = np.where(draws[:, None], high_out[ids], low_out[ids]).mean(axis=0)
    return measured, mc, audit


def jensen(rows, best_by_metric=False):
    def values(r, label):
        return np.array([r[label+'_'+m] for m in METRICS])*DIRECTION

    curve = {r['k']: (np.maximum(values(r, 'MED'), values(r, 'CDF53'))
                      if best_by_metric else values(r, 'V')) for r in rows}
    return {'J_raw': (curve[32]+curve[64])/2-curve[48],
            'J_paid': .25*(curve[31]+curve[32])+.5*curve[63]-curve[48]}


def record_metrics(data, choices, winners):
    audit, rows, paired = {}, [], {}
    for idx, s in enumerate(data):
        s['exact'], s['mc'], trajectories = policy_results(s, choices, idx)
        audit[s['name']] = dict(valid=s['valid'], edge=s['edge'], mask_with_shape_B=s['mask_B'],
                                fallback=s['fallback'].tolist(), mc64=trajectories,
                                spatial={ch: s['ts'][choices[TS][i]] for i, ch in enumerate('SV')})
    for family, scenes in groups(data).items():
        ids = dict(family=family, split=scenes[0]['split'], n_scenes=len(scenes))
        mean = {key: np.mean([s['exact'][key] for s in scenes], axis=0) for key in scenes[0]['exact']}
        for (ch, method), vals in mean.items():
            mc = np.mean([s['mc'][ch, method] for s in scenes], axis=0)
            rows.append(dict(**ids, channel=ch, method=method, **dict(zip(METRICS, vals)),
                             **{'mc64_'+m: a for m, a in zip(METRICS, mc)}))
        fixed = [max(FIXED, key=lambda m: mean[ch, m][0]) for ch in 'SV']
        diffs = {}
        for prefix, methods in [('', fixed), ('train_winner_', winners)]:
            fs, fv = [mean[ch, m] for ch, m in zip('SV', methods)]
            ref = max((fs, mean['S', PAID]), key=lambda a: a[0])
            diffs[prefix+'F_S_minus_F_V'] = (fs-fv)*DIRECTION
            diffs[prefix+'A_V_minus_max'] = (mean['V', PAID]-ref)*DIRECTION
        for m in (NOISY, SHUFFLE, FREE, 'PaidCSI_CountDiagnostic'):
            diffs[PAID+'_minus_'+m+'_V'] = (mean['V', PAID]-mean['V', m])*DIRECTION
        for alt in (False, True):
            j = [jensen(s['rates'], alt) for s in scenes]
            for key in j[0]:
                diffs[('metric_envelope_' if alt else '')+key] = np.mean([d[key] for d in j], axis=0)
        for key, vals in diffs.items():
            rows.append(dict(**ids, channel='paired_utility', method=key, **dict(zip(METRICS, vals)),
                             F_S=fixed[0], F_V=fixed[1]))
        paired[family] = dict(split=ids['split'], diffs=diffs, mean=mean)
    return audit, rows, paired


def bootstrap_indices(n):
    return np.random.default_rng(SEED).integers(n, size=(20000, n))


def stats(values, indices):
    a = np.asarray(values)
    means = a[indices].mean(axis=1)
    pos, neg = int((a > 1e-12).sum()), int((a < -1e-12).sum())
    n = pos+neg
    p = min(1., 2*sum(math.comb(n, i) for i in range(min(pos, neg)+1))/2**n)
    return dict(mean=a.mean(), LCB95=np.quantile(means, .05), LCB99_375=np.quantile(means, .00625),
                CI95=np.quantile(means, [.025, .975]).tolist(), positive=pos, negative=neg,
                ties=len(a)-n, sign_p_two_sided=p,
                sign_p_greater=sum(math.comb(n, i) for i in range(pos, n+1))/2**n)


def summarize(paired, data):
    result = {}
    for part in ('dev_eval', 'dev_all'):
        families = [f for f in paired if part == 'dev_all' or paired[f]['split'] == part]
        n = len(families)
        assert n == (8 if part == 'dev_eval' else 12)
        indices = bootstrap_indices(n)
        diffs = [paired[f]['diffs'] for f in families]
        tests = {key: {m: stats([d[key][j] for d in diffs], indices)
                       for j, m in enumerate(('U_edge', 'U_all_05', 'U_all_10', '-MAE', '-RMSE'))}
                 for key in diffs[0]}
        both = np.array([[d[key][0] for key in ('F_S_minus_F_V', 'A_V_minus_max')] for d in diffs])
        counts = int((both > 1e-12).all(axis=1).sum())
        gate = dict(both_positive=counts, both_above_005=int((both > .005).all(axis=1).sum()),
                    required=7 if n == 8 else 10)
        for level in ('LCB95', 'LCB99_375'):
            gate[level+'_pass'] = counts >= gate['required'] and all(
                tests[key]['U_edge'][level] > .005 for key in ('F_S_minus_F_V', 'A_V_minus_max'))
        policy = {ch+'_'+m: dict(zip(METRICS, np.mean([paired[f]['mean'][ch, m] for f in families], axis=0)))
                  for ch, m in paired[families[0]]['mean']}
        veto, sensitivity = {}, {}
        for j, budget in enumerate((256, 512, 768, 960)):
            def gain(row, label):
                return row[label+'_U_edge']-row['default_edge']
            plane, strong, candidate = np.array([
                np.mean([[gain(s['micro'][j], label) for label in ('plane', 'strong', 'candidate')]
                         for s in groups(data)[f]], axis=0) for f in families]).T
            for table, baseline in ((veto, plane), (sensitivity, strong)):
                ratio = baseline.mean()/candidate.mean() if candidate.mean() > 0 else None
                diff = stats(candidate-baseline, indices)
                table[budget] = dict(plane_gain=baseline.mean(), candidate_gain=candidate.mean(), ratio=ratio,
                                     candidate_minus_plane=diff,
                                     veto_point=bool(ratio is not None and ratio >= .99 and diff['LCB95'] <= 0))
        curve = []
        for j, k in enumerate(RATES):
            vals = np.mean([np.mean([[s['rates'][j]['V_'+m] for m in METRICS]
                                     for s in groups(data)[f]], axis=0) for f in families], axis=0)
            curve.append(dict(k=k, **dict(zip(METRICS, vals))))
        result[part] = dict(families=families, tests=tests, gate=gate, policy=policy, curve=curve,
                            micro=veto, micro_veto=sum(a['veto_point'] for a in veto.values()) >= 3,
                            micro_plus_dpcm=sensitivity,
                            micro_plus_dpcm_veto=sum(a['veto_point'] for a in sensitivity.values()) >= 3)
    return result


def write_csv(name, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with (OUT/name).open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plot_frontier(report):
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as config:
        os.environ['MPLCONFIGDIR'] = config
        import matplotlib as mpl
        mpl.use('Agg')
        import matplotlib.pyplot as plt
        with mpl.rc_context({'axes.spines.top': False, 'axes.spines.right': False,
                             'font.size': 10, 'axes.labelcolor': '#213446'}):
            fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), layout='constrained')
            for ax, name, title in zip(axes.flat, ('U_edge', 'U_all_05', 'MAE', 'RMSE'),
                                       ('A   Edge hit rate (%)', 'B   All-valid hit rate (%)',
                                        'C   Negative MAE (px)', 'D   Negative RMSE (px)')):
                scale = 100 if name.startswith('U') else -1
                for part, style, color, label in [
                        ('dev_all', '--s', '#ae491a', 'All development (12 families)'),
                        ('dev_eval', '-o', '#075888', 'Evaluation (8 families)')]:
                    values = [scale*r[name] for r in report[part]['curve']]
                    ax.plot(RATES, values, style, ms=4 if part == 'dev_eval' else 6,
                            markerfacecolor='white' if part == 'dev_all' else color,
                            color=color, label=label, linewidth=1.6)
                ax.set_title(title, loc='left', weight='bold', color='#213446')
                ax.set_xticks(range(8, 65, 8))
                ax.grid(axis='y', color='#d6dfe5', linewidth=.7)
                if scale == 100:
                    ax.set_ylim(0, 105)
                else:
                    ax.set_ylim(top=.12)
            axes[0, 0].legend(loc='lower right', frameon=False, fontsize=9)
            fig.supxlabel('Source packets k   (1,008 bytes each)', fontsize=11)
            fig.suptitle('Middlebury 2014   /   Rate–utility frontier at 0.5 px', weight='bold')
            fig.savefig(OUT/'rate_utility.png', dpi=160, facecolor='white')
            plt.close(fig)


def selftest():
    rng = np.random.default_rng(SEED)
    counts = {}
    for i, ch in enumerate('SV'):
        arrival = np.array([[j in ids for j in range(64)] for ids in STATES[i]])
        assert np.all(WEIGHTS[i] @ arrival == .75)
        counts[ch] = {}
        for n in (63, 64):
            count = arrival[:, :n].sum(axis=1)
            assert WEIGHTS[i] @ count == n*.75
            counts[ch][n] = count.tolist()
    for k in set(RATES+KSET):
        for n in (63, 64):
            if k > n:
                continue
            blob = rng.bytes(k*P-4)
            packets = transmit(1, n, k, blob)
            for states in STATES:
                for ids in states:
                    rx = [packets[j] for j in ids if j < n]
                    assert recover(rx)[1][0][0] == (blob if len(rx) >= k else None)
    for idx in (5, 15, 68):
        p = bytearray(packets[0])
        p[idx] ^= 1
        try:
            unpack(p)
        except AssertionError:
            continue
        raise RuntimeError('corruption accepted')
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir', type=Path, required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('assertions required')
    with tempfile.TemporaryDirectory(dir=os.environ['TMPDIR']) as work:
        lib = work+'/native.so'
        subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-x', 'c++', '-', '-o', lib],
                       input=CPP.encode(), check=True)
        init(lib)
        counts = selftest()
        data, choices, winners, logbook = experiment(args.local_dir, lib, args.jobs)
    audit, policies, paired = record_metrics(data, choices, winners)
    result = dict(experiment='R007-EXP3', dataset='DS-029', dev_manifest_sha256=MANIFEST,
                  GPUh=0., seed=SEED, cluster_bootstrap=20000, mc_per_scene=64,
                  metric_order=METRICS, zstd_version=zstd.ZSTD_versionNumber(),
                  received_packets=counts, choices_S_V=choices, train_winner_S_V=winners,
                  train_grid=logbook, scene_audit=audit, **summarize(paired, data))
    result['billing'] = {n: dict(frame_B=65536, CSI_B=(64-n)*1024, header_B=n*16,
                                 coded_payload_B=n*P, expected_received_payload_B=.75*n*P)
                         for n in (63, 64)}
    result['checks'] = dict(random_RS_all_states=True, crc_bitflips_rejected=3,
                            exact_mask_roundtrips=len(data), reversible_CDF53_roundtrips=len(data),
                            frontier_finer_grid_certified=True, rate_points=len(data)*len(RATES))
    result['script_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    OUT.mkdir(exist_ok=True)
    for key, path in [('rates', 'rate_utility_concavity.csv'), ('micro', 'micro_payload_veto.csv')]:
        write_csv(path, [dict(scene=s['name'], family=s['family'], split=s['split'], **row)
                         for s in data for row in s[key]])
    write_csv('per_scene_family_metrics.csv', policies)
    (OUT/'dev_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    plot_frontier(result)
    print(result['dev_eval']['gate'], result['dev_all']['gate'])


if __name__ == '__main__':
    main()

