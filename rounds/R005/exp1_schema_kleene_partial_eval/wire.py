"""Self-contained Zstd, deltas, systematic GF(256) RS and fixed-size datagrams."""
import binascii
import ctypes as c
import json
import math
from functools import lru_cache

z = c.CDLL("libzstd.so.1")
for name, args in {
    "compress": [c.c_void_p, c.c_size_t, c.c_char_p, c.c_size_t, c.c_int],
    "decompress": [c.c_void_p, c.c_size_t, c.c_char_p, c.c_size_t],
    "compressBound": [c.c_size_t], "getFrameContentSize": [c.c_char_p, c.c_size_t],
    "isError": [c.c_size_t], "versionNumber": []
}.items():
    fn = getattr(z, "ZSTD_" + name)
    fn.argtypes = args
    fn.restype = c.c_uint if name in ("isError", "versionNumber") else c.c_size_t


def pack(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def compress(b):
    buf = c.create_string_buffer(z.ZSTD_compressBound(len(b)))
    n = z.ZSTD_compress(buf, len(buf), b, len(b), 9)
    assert not z.ZSTD_isError(n)
    return buf.raw[:n]


def decompress(b):
    n = z.ZSTD_getFrameContentSize(b, len(b))
    assert n < 1 << 27
    buf = c.create_string_buffer(n)
    assert z.ZSTD_decompress(buf, n, b, len(b)) == n
    return buf.raw


def varint(n):
    out = bytearray()
    while n >= 128:
        out.append((n & 127) | 128)
        n >>= 7
    return bytes(out + bytes([n]))


def delta(a, b):
    """Even tags are literals, odd tags copy from a single static dictionary."""
    index = {}
    for i in range(len(a)-7):
        index.setdefault(a[i:i+8], []).append(i)
    result = bytearray()
    i = literal = 0
    while i < len(b):
        positions = index.get(b[i:i+8])
        if not positions:
            i += 1
            continue
        if i > literal:
            result += varint(2*(i-literal)) + b[literal:i]
        size = start = 0
        for p in positions[-24:]:
            n = 8
            while a[p+n:p+n+64] == b[i+n:i+n+64] and i+n+64 <= len(b):
                n += 64
            while i+n < len(b) and p+n < len(a) and a[p+n] == b[i+n]:
                n += 1
            if n > size:
                size, start = n, p
        result += varint(2*size+1) + varint(start)
        i += size
        literal = i
    if literal < len(b):
        result += varint(2*(len(b)-literal)) + b[literal:]
    return bytes(result)


def undelta(a, stream):
    i = 0
    def read():
        nonlocal i
        n = shift = 0
        while True:
            v = stream[i]
            i += 1
            n |= (v & 127) << shift
            if v < 128:
                return n
            shift += 7
    b = bytearray()
    while i < len(stream):
        tag = read()
        n = tag >> 1
        if tag & 1:
            p = read()
            b += a[p:p+n]
        else:
            b += stream[i:i+n]
            i += n
    return bytes(b)


def diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            p = path + "/" + k.replace("~", "~0").replace("/", "~1")
            if k not in b:
                yield {"op": "remove", "path": p}
            elif k not in a:
                yield {"op": "add", "path": p, "value": b[k]}
            else:
                yield from diff(a[k], b[k], p)
    elif pack(a) != pack(b):
        yield {"op": "replace", "path": path, "value": b}


def apply(root, op, path, value=None):
    """Persistent update. Arrays are replaced atomically, never indexed."""
    if not path:
        return value
    new = node = root.copy()
    keys = [k.replace("~1", "/").replace("~0", "~") for k in path[1:].split("/")]
    for k in keys[:-1]:
        node[k] = node[k].copy()
        node = node[k]
    if op == "remove":
        del node[keys[-1]]
    else:
        node[keys[-1]] = value
    return new


def full_decode(old, mode, frame):
    data = decompress(frame)
    if mode == 1:
        return data
    if mode == 2:
        return undelta(pack(old), data)
    assert mode == 3
    for op in json.loads(data):
        old = apply(old, **op)
    return pack(old)


def gf(a, b):
    v = 0
    while b:
        if b & 1:
            v ^= a
        b >>= 1
        a = (a << 1) ^ (0x11d if a & 128 else 0)
    return v


MUL = [bytes(gf(i, j) for j in range(256)) for i in range(256)]
INV = [0] + [row.index(1) for row in MUL[1:]]


def combine(coeff, rows):
    acc = 0
    for v, data in zip(coeff, rows):
        if v:
            acc ^= int.from_bytes(data.translate(MUL[v]), "little")
    return acc.to_bytes(len(rows[0]), "little")


@lru_cache(None)
def generator(k):
    # Systematic Cauchy RS. Identity plus a totally nonsingular parity matrix.
    return [bytes(int(i == j) if i < k else INV[i ^ j] for j in range(k))
            for i in range(16)]


@lru_cache(8192)
def inverse(idx):
    k = len(idx)
    g = generator(k)
    mat = [g[v] + g[i] for i, v in enumerate(idx)]
    for i in range(k):
        p = next(j for j in range(i, k) if mat[j][i])
        mat[i], mat[p] = mat[p], mat[i]
        mat[i] = mat[i].translate(MUL[INV[mat[i][i]]])
        for j in range(k):
            if i != j and mat[j][i]:
                mat[j] = combine((1, mat[j][i]), (mat[j], mat[i]))
    return [row[k:] for row in mat]


def kmin(b):
    return math.ceil(len(b)/60)


def packet(mode, seq, data):
    h = bytes([mode, seq])
    b = h + binascii.crc_hqx(h + data, 65535).to_bytes(2, "big") + data
    assert len(b) == 64
    return b


def rs(frame, n, mode):
    k = kmin(frame)
    if k > n:
        return [packet(0, i, bytes(60)) for i in range(n)]
    stream = frame.ljust(60*k, b"\0")
    rows = [stream[i:i+60] for i in range(0, len(stream), 60)]
    return [packet(mode, i, rows[i] if i < k else combine(generator(k)[i], rows))
            for i in range(n)]


def received(packets):
    groups = {}
    for p in packets:
        if len(p) == 64 and p[0] and packet(p[0], p[1], p[4:]) == p:
            groups.setdefault(p[0], {})[p[1]] = p[4:]
    return groups


def decode(rows, k):
    if len(rows) < k:
        return None
    idx = tuple(sorted(rows)[:k])
    payloads = [rows[i] for i in idx]
    if idx == tuple(range(k)):
        return b"".join(payloads)
    return b"".join(combine(row, payloads) for row in inverse(idx))


def send_full(frame, n, mode):
    return rs(frame, n, mode * 16 + min(15, kmin(frame)-1))


def receive_full(old, packets):
    for header, rows in received(packets).items():
        mode, rate = divmod(header, 16)
        b = decode(rows, rate+1)
        if b is not None:
            # Zstd frame length is self-delimiting. Remove RS padding only.
            return full_decode(old, mode, unpad(b))


z.ZSTD_findFrameCompressedSize.argtypes = [c.c_char_p, c.c_size_t]
z.ZSTD_findFrameCompressedSize.restype = c.c_size_t


def unpad(b):
    n = z.ZSTD_findFrameCompressedSize(b, len(b))
    assert n <= len(b) and not any(b[n:])
    return b[:n]


@lru_cache(None)
def recovery(n, k, channel):
    if channel == "iid":
        return sum(math.comb(n, i)*.8**i*.2**(n-i) for i in range(k, n+1))
    assert channel == "ge4"
    states = {(0, 1): .8, (1, 0): .2}
    for _ in range(1, n):
        new = {}
        for (bad, j), p in states.items():
            q = .75 if bad else .0625
            for state, weight in [((1, j), q), ((0, j+1), 1-q)]:
                new[state] = new.get(state, 0.) + p*weight
        states = new
    return sum(p for (_, j), p in states.items() if j >= k)
