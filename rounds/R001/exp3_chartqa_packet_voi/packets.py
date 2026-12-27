"""Wire formats. Only the encoder and the offline verifier see source values."""
import csv
import io
import math
import re
import struct
import zlib
from dataclasses import dataclass

import numpy as np


def number(s):
    try:
        v = float(re.sub(r'[%$,\s]', '', s))
        return v if math.isfinite(v) else None
    except ValueError:
        return None


@dataclass(frozen=True)
class Schema:
    headers: tuple
    rows: tuple
    # Positions in the data rectangle, excluding the first (entity) column.
    cells: tuple
    missing: tuple


def read_table(raw):
    head, *body = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    assert all(len(r) == len(head) for r in body)
    cells, missing, values = [], [], []
    for i, row in enumerate(body):
        for j, s in enumerate(row[1:]):
            v = number(s)
            if v is None:
                missing.append(s)
            else:
                cells.append((i, j))
                values.append(v)
    return Schema(tuple(head), tuple(r[0] for r in body), tuple(cells), tuple(missing)), np.array(values)


def uint(x):
    out = bytearray()
    while x >= 128:
        out.append(128 | (x & 127))
        x >>= 7
    out.append(x)
    return bytes(out)


def string(s):
    b = s.encode()
    return uint(len(b)) + b


def metadata(s):
    nr, nc = len(s.rows), len(s.headers)-1
    mask = np.zeros((nr, nc), dtype=np.uint8)
    for pos in s.cells:
        mask[pos] = 1
    return (uint(nr) + uint(nc) + b''.join(map(string, s.headers + s.rows))
            + np.packbits(mask).tobytes() + b''.join(map(string, s.missing)))


def digital(s, x):
    # Exact for the executor's typed numeric table. Even varints are integers,
    # tag 1 is followed by an IEEE-754 binary64. Also try shortest decimal text.
    def field(v):
        if v.is_integer() and abs(v) < 2**53:
            return uint(4*abs(int(v)) + 2*int(v < 0))
        return b'\x01' + struct.pack('>d', v)
    h = metadata(s)
    raw = [h + b''.join(map(field, x)),
           h + b','.join((str(int(v)) if v.is_integer() else repr(float(v))).encode() for v in x)]
    stream = min((bytes([i]) + zlib.compress(b, 9) for i, b in enumerate(raw)), key=len)
    assert zlib.decompress(stream[1:]) == raw[stream[0]]
    framed = stream + struct.pack('>I', zlib.crc32(stream))
    return dict(lossless_zlib_bits=len(stream)*8, lossless_crc_bits=len(framed)*8,
                lossless_fec_bits=math.ceil(len(framed)*8*20/11))


def encode(s, x):
    cols = np.array([j for _, j in s.cells], dtype=int)
    bounds = np.zeros((len(s.headers)-1, 2), dtype='>f8')
    for j in range(len(bounds)):
        v = x[cols == j]
        if len(v):
            bounds[j] = v.min(), v.max()
    low, high = bounds[cols].T
    span = high-low
    t = np.divide(x-low, span, out=np.zeros_like(x), where=span > 0)
    k = np.clip(np.floor(t*1024), 0, 1023).astype(np.uint16)
    q = (k >> 8).astype(np.uint8)
    payload = np.packbits(np.column_stack([q >> 1, q & 1])).tobytes()
    z = metadata(s) + bounds.tobytes() + payload
    fine = (k & 255).astype(np.uint8)
    a, b = fine[::2].tobytes(), fine[1::2].tobytes()
    return z, a, b.ljust(len(a), b'\0')


def decode(z):
    f = io.BytesIO(z)

    def integer():
        v = shift = 0
        while True:
            b = f.read(1)[0]
            v |= (b & 127) << shift
            if b < 128:
                return v
            shift += 7

    def strings(n):
        return tuple(f.read(integer()).decode() for _ in range(n))

    nr, nc = integer(), integer()
    headers, rows = strings(nc+1), strings(nr)
    mask = np.unpackbits(np.frombuffer(f.read((nr*nc+7)//8), np.uint8))[:nr*nc]
    cells = tuple(divmod(int(k), nc) for k in np.flatnonzero(mask))
    s = Schema(headers, rows, cells, strings(nr*nc-len(cells)))
    bounds = np.frombuffer(f.read(16*nc), '>f8').reshape(nc, 2)
    bits = np.unpackbits(np.frombuffer(f.read(), np.uint8))
    assert len(bits) == 8*((len(cells)+3)//4)
    q = bits[:2*len(cells)].reshape(-1, 2) @ [2, 1]
    low, high = bounds[[j for _, j in cells]].T
    step = (high-low)/4
    return s, low+step*q, low+step*(q+1)


def refine(lo, hi, index):
    step = (hi-lo)/256
    return lo+index*step, lo+(index+1)*step


def receive(lo, hi, a=None, b=None):
    left, right = lo.copy(), hi.copy()
    for j, packet in enumerate((a, b)):
        if packet is not None:
            sl = slice(j, None, 2)
            ix = np.frombuffer(packet, np.uint8, len(lo[sl])).astype(int)
            left[sl], right[sl] = refine(lo[sl], hi[sl], ix)
    return left, right


def budget(s, x, packets):
    z, a, b = packets
    assert len(a) == len(b) == (len(x)+1)//2
    data = 2*len(x)
    pad = (-data) % 8
    return dict(bits_Z=len(z)*8, bits_Z_header=len(z)*8-data-pad,
                bits_Z_indices=data, bits_Z_pad=pad, bits_A=len(a)*8, bits_B=len(b)*8,
                bits_Z_crc_fec=math.ceil((len(z)*8+32)*20/11),
                bits_B_pad=8*(len(x)%2), expected_extra_bits=1.1*len(a)*8,
                **digital(s, x))
