import ctypes as ct
import heapq
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np


def bottleneck(z):
    """Exact four-neighbour minimax elevation on an arbitrary rectangle."""
    m, n = z.shape
    todo = [(z[i, 0], i, 0) for i in range(m)]
    heapq.heapify(todo)
    seen = np.zeros(z.shape, bool)
    seen[:, 0] = True
    while todo:
        v, i, j = heapq.heappop(todo)
        if j == n-1:
            return v
        for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
            if 0 <= a < m and 0 <= b < n and not seen[a, b]:
                heapq.heappush(todo, (max(v, z[a, b]), a, b))
                seen[a, b] = True


def certify(lo, hi, h):
    if bottleneck(hi) <= h:
        return 1
    if bottleneck(lo) > h:
        return 0
    return None


def native():
    with tempfile.TemporaryDirectory() as tmp:
        lib = str(Path(tmp)/'grid.so')
        subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared',
                        str(Path(__file__).with_name('grid.cpp')), '-o', lib], check=True)
        grid = ct.CDLL(lib)
    byte, integer = [np.ctypeslib.ndpointer(d, flags='C_CONTIGUOUS')
                     for d in (np.uint8, np.int32)]
    grid.solve.argtypes = [ct.c_int, byte, ct.c_int, integer, byte]
    grid.solve.restype = None
    grid.walk.argtypes = [ct.c_int, byte, byte, integer, ct.c_int, ct.c_int, integer]
    return grid


_GRID = native()


def ranks(z, q):
    assert z.ndim == 2 and z.shape[0] == z.shape[1] <= 256 and z.max() <= 7
    q = np.ascontiguousarray(q, np.int32).reshape(-1, 4)
    assert np.all(q[:, :2] >= 0) and np.all(q[:, 2:] <= len(z)) and np.all(q[:, 2:] > q[:, :2])
    result = np.empty(len(q), np.uint8)
    _GRID.solve(len(z), np.ascontiguousarray(z), len(q), q, result)
    return result


def paths(z, lo, hi, q, levels):
    n = len(z)
    out = np.empty(z.size, np.int32)
    for rect, y, a, b in zip(q, ranks(z, q), ranks(lo, q), ranks(hi, q)):
        for h in levels:
            if not a <= h < b:
                continue
            high = int(y > h)
            length = _GRID.walk(n, z, lo if high else hi, np.ascontiguousarray(rect, np.int32),
                                int(h), high, out)
            assert length
            ids = out[:length]
            bound = int((min if high else max)(z.ravel()[ids]))
            yield high, bound, tuple(map(int, ids)), n


def apply_path(lo, hi, chain):
    high, bound, ids, _ = chain
    idx = list(ids)
    target = (lo if high else hi).ravel()
    target[idx] = (np.maximum if high else np.minimum)(target[idx], bound)


def directions(n):
    return (1, n, -1, -n, n+1, n-1, 1-n, -n-1)


def encode_chain(chain):
    high, bound, ids, n = chain
    lookup = directions(n)
    bits = 2+high
    dirs = [lookup.index(b-a) for a, b in zip(ids, ids[1:])]
    packed = sum(v << (i*bits) for i, v in enumerate(dirs)).to_bytes((bits*len(dirs)+7)//8, 'little')
    runs = bytearray()
    for v in dirs:
        if runs and runs[-1] & 7 == v and runs[-1] < 248:
            runs[-1] += 8
        else:
            runs.append(v)
    rle = len(runs) < len(packed)
    return struct.pack('<HHB', ids[0], len(dirs), bound+8*high+16*rle) + (runs if rle else packed)


def decode_chain(data, pos, n):
    first, length, flags = struct.unpack_from('<HHB', data, pos)
    pos += 5
    high, bound = (flags >> 3) & 1, flags & 7
    bits = 2+high
    dirs = []
    if flags & 16:
        while len(dirs) < length:
            v = data[pos]
            dirs.extend([v & 7]*(1+(v >> 3)))
            pos += 1
    else:
        end = pos+(bits*length+7)//8
        word = int.from_bytes(data[pos:end], 'little')
        dirs = [(word >> (bits*i)) & ((1 << bits)-1) for i in range(length)]
        pos = end
    ids = [first]
    for d in dirs:
        ids.append(ids[-1]+directions(n)[d])
    assert len(dirs) == length and min(ids) >= 0 and max(ids) < n*n
    return (high, bound, tuple(ids), n), pos
