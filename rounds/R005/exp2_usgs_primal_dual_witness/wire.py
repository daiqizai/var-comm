"""Shortened systematic Reed-Solomon evaluation code over GF(256)."""
import binascii
import ctypes as c
import functools
import math
import struct
import numpy as np

_z = c.CDLL('libzstd.so.1')
_z.ZSTD_compress.restype = _z.ZSTD_decompress.restype = c.c_size_t


def compress(src):
    buf = c.create_string_buffer(2*len(src)+256)
    size = _z.ZSTD_compress(buf, len(buf), src, len(src), 6)
    assert size <= len(buf)
    return buf.raw[:size]


def expand(src):
    buf = c.create_string_buffer(262144)
    size = _z.ZSTD_decompress(buf, len(buf), src, len(src))
    assert size <= len(buf)
    return buf.raw[:size]


def field():
    exp = np.zeros(510, np.uint8)
    log = np.zeros(256, np.int32)
    v = 1
    for i in range(255):
        exp[i] = exp[i+255] = v
        log[v] = i
        v *= 2
        if v >= 256:
            v ^= 0x11d
    mult = exp[log[:, None]+log]
    mult[0] = mult[:, 0] = 0
    return mult, exp[255-log]


_MUL, _INV = field()


@functools.lru_cache(4096)
def interpolate(nodes, targets):
    """Lagrange evaluation matrix for distinct evaluation points."""
    x = np.array(nodes, np.uint8)
    y = np.array(targets, np.uint8)
    result = np.ones((len(y), len(x)), np.uint8)
    for i, v in enumerate(x):
        ratio = _MUL[(y ^ v)[:, None], _INV[x ^ v]]
        ratio[:, i] = 1
        result = _MUL[result, ratio]
    return result


def product(a, b):
    return np.bitwise_xor.reduce(_MUL[a[:, :, None], b], axis=1)


def encode(data, n, layer=0, k=None):
    # Two bytes framing length, two header bytes (layer, sequence, k), CRC16.
    framed = struct.pack('<H', len(data))+data
    k = k or math.ceil(len(framed)/60)
    assert len(framed) <= 60*k and 1 <= k <= n <= 64 and layer < 4
    src = np.frombuffer(framed.ljust(60*k, b'\0'), np.uint8).reshape(k, 60)
    parity = product(interpolate(tuple(range(k)), tuple(range(k, n))), src)
    packets = []
    for i, row in enumerate(np.vstack((src, parity))):
        p = bytes([layer*64+i, k])+row.tobytes()
        packets.append(p+struct.pack('<H', binascii.crc_hqx(p, 65535)))
    return packets


def receive(packets):
    groups = {}
    for p in packets:
        if len(p) != 64 or binascii.crc_hqx(p[:62], 65535) != int.from_bytes(p[62:], 'little'):
            continue
        groups.setdefault((p[0]//64, p[1]), {})[p[0] % 64] = p[2:62]
    decoded = {}
    for (layer, k), rows in groups.items():
        if len(rows) < k:
            continue
        nodes = tuple(sorted(rows)[:k])
        missing = tuple(i for i in range(k) if i not in rows)
        if missing:
            src = np.frombuffer(b''.join(rows[i] for i in nodes), np.uint8).reshape(k, 60)
            for i, row in zip(missing, product(interpolate(nodes, missing), src)):
                rows[i] = row.tobytes()
        frame = b''.join(rows[i] for i in range(k))
        length = int.from_bytes(frame[:2], 'little')
        assert length <= len(frame)-2 and not any(frame[2+length:])
        decoded[layer] = frame[2:2+length]
    return decoded


def probability(n, k):
    return min(1., math.fsum(math.comb(n, j)*.8**j*.2**(n-j) for j in range(k, n+1)))


def transmit(parts):
    packets, ledger = [], []
    for layer, (n, k, data) in enumerate(parts):
        block = encode(data, n, layer, k)
        k = block[0][1]
        packets.extend(block)
        ledger.append(dict(n=n, k=k, header_crc=4*n, length=2, content=len(data),
                           padding=k*60-2-len(data), parity=(n-k)*60, feedback=0))
    assert receive(packets) == {i: data for i, (_, _, data) in enumerate(parts)}
    return packets, ledger
