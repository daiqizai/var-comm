"""Single-variable interventions and progressive field codecs."""
import struct
import zlib
import numpy as np
from spatial import blocks, repeat, unknown
from topology import paths, encode_chain, decode_chain, apply_path, ranks
from wire import compress, expand
from inputs import bins


def choose(z, base, q, hs, room):
    """Recompute the union gain after every transmitted chain, including synergy."""
    lo, hi = (x.copy() for x in base)
    pool = []
    # Also consider unit-cost shortest chains to avoid excessive free detours.
    used = set()
    for initial in (base, unknown(len(z))):
        for chain in paths(z, *initial, q, hs):
            raw = encode_chain(chain)
            if raw in used or len(raw)+2 > room:
                continue
            used.add(raw)
            high, bound, ids, n = chain
            idx = np.asarray(ids)
            if not ((lo.ravel()[idx] < bound) if high else (hi.ravel()[idx] > bound)).any():
                continue
            x, y = divmod(idx, n)
            affected = np.flatnonzero((q[:, 0] <= x.max()) & (q[:, 2] > x.min()) &
                                      (q[:, 1] <= y.max()) & (q[:, 3] > y.min()))
            pool.append((raw, chain, affected, idx))
    a, b = ranks(lo, q), ranks(hi, q)
    selected, meta = [], []
    left = room-2
    while pool:
        best = (0, 0)
        winner = None
        for i, (raw, chain, affected, idx) in enumerate(pool):
            if len(raw) > left:
                continue
            high, bound = chain[:2]
            target, prev = (lo, a) if high else (hi, b)
            # Only queries whose unresolved band can move in this direction.
            relevant = ((a[affected, None] <= hs) & (b[affected, None] > hs)
                        & ((bound > np.asarray(hs)) if high else (bound <= np.asarray(hs))))
            sub = affected[relevant.any(axis=1)]
            if not len(sub):
                continue
            saved = target.ravel()[idx]
            apply_path(lo, hi, chain)
            after = ranks(target, q[sub])
            target.ravel()[idx] = saved
            gain = int(((after[:, None] > hs) != (prev[sub, None] > hs)).sum())
            if gain and (gain/len(raw), gain) > best:
                best = (gain/len(raw), gain)
                winner = (i, sub, after)
        if winner is None:
            break
        i, sub, after = winner
        raw, chain, _, _ = pool.pop(i)
        apply_path(lo, hi, chain)
        (a if chain[0] else b)[sub] = after
        left -= len(raw)
        selected.append(raw)
        meta.append(dict(prior_gain=best[1], bytes=len(raw), points=len(chain[2]),
                         high=chain[0], bound=chain[1]))
    return struct.pack('<H', len(selected))+b''.join(selected), meta


def chain_list(data, n):
    pos = 2
    for _ in range(int.from_bytes(data[:2], 'little')):
        chain, end = decode_chain(data, pos, n)
        yield chain, end-pos
        pos = end
    assert pos == len(data)


def scatter(field, base, room, ref=None):
    """Exact samples. Match chain pixels by region, width and gradient stratum."""
    n = len(field)
    width = (base[1]-base[0]).ravel()
    gradient = np.hypot(*np.gradient(field)).ravel()
    order = np.lexsort((-gradient, -width.astype(int)))
    order = order[width[order] > 0]
    count = min(room//6, len(order))
    chosen = []
    if ref is not None:
        x, y = np.indices(field.shape).reshape(2, -1)//(n//8)
        g = np.searchsorted(np.quantile(gradient, [.25, .5, .75]), gradient)
        strata = ((x*8+y)*8+width)*4+g
        groups = {}
        for v in order[::-1]:
            groups.setdefault(strata[v], []).append(v)
        targets = [v for chain, _ in chain_list(ref, n) for v in chain[2] if width[v]]
        rng = np.random.default_rng(500194)
        rng.shuffle(targets)
        while targets and len(chosen) < count:
            before = len(chosen)
            for v in targets:
                group = groups.get(strata[v])
                if group:
                    chosen.append(group.pop())
                    if len(chosen) == count:
                        break
            if len(chosen) == before:
                break
    already = set(chosen)
    chosen.extend([v for v in order if v not in already][:count-len(chosen)])
    return b''.join(struct.pack('<Hf', v, field.flat[v]) for v in chosen)


def refine_scatter(data, base, ab):
    lo, hi = base
    points = np.frombuffer(data, dtype=[('idx', '<u2'), ('z', '<f4')])
    lo.flat[points['idx']] = hi.flat[points['idx']] = bins(points['z'], ab)


def pack_plane(a):
    p = np.packbits(a, axis=1)
    candidates = []
    for delta in (0, 1):
        v = p.copy()
        if delta:
            v[1:] ^= p[:-1]
        for i, codec in enumerate((compress, zlib.compress)):
            data = codec(v.tobytes())
            candidates.append(struct.pack('<BH', 2*delta+i, len(data))+data)
    return min(candidates, key=len)


def plane_parts(field, ab, count):
    # Exact dyadic normalized bins with lower-inclusive, upper-exclusive cells.
    a, b = ab
    x = (field.astype(float)-a)/max(b-a, 1.e-20)
    z = np.minimum(255, x*256).astype(np.uint8)
    planes = [pack_plane((z >> i) & 1) for i in reversed(range(8))]
    first = count*3//4
    result = []
    for layer, (n, k) in enumerate([(first, int(.68*first)), (count-first, int(.75*(count-first)))]):
        data = struct.pack('<ff', *ab) if not layer else b''
        while planes and len(data)+len(planes[0])+2 <= 60*k:
            data += planes.pop(0)
        result.append((n, k, data))
    return result


def read_planes(data, n, ab):
    pos, m = 0, 0
    prefix = np.zeros((n, n), np.uint16)
    while pos < len(data):
        flags, size = struct.unpack_from('<BH', data, pos)
        pos += 3
        body = (expand if flags % 2 == 0 else zlib.decompress)(data[pos:pos+size])
        pos += size
        p = np.frombuffer(body, np.uint8).reshape(n, -1)
        if flags & 2:
            p = np.bitwise_xor.accumulate(p, axis=0)
        prefix = 2*prefix+np.unpackbits(p, axis=1)
        m += 1
    a, b = ab
    low = a+(b-a)*prefix.astype(float)/(1 << m)
    high = a+(b-a)*(prefix.astype(float)+1)/(1 << m)
    return bins(low, ab), bins(high, ab)


def predictor(c, n, ab):
    m = len(c)
    x = np.arange(n)
    centers = (np.arange(m)+.5)*n/m-.5
    rows = np.array([np.interp(x, centers, row) for row in c])
    pred = np.array([np.interp(x, centers, row) for row in rows.T]).T
    return bins(ab[0]+(ab[1]-ab[0])*pred/255, ab).astype(np.int16)


def residuals(field, z, ab, rooms):
    m = 8 if rooms[0] < 500 else 16
    x = field.astype(float).reshape(m, len(z)//m, m, -1)
    c = np.rint(255*(x.mean((1, 3))-ab[0])/max(1.e-20, ab[1]-ab[0])).astype(np.uint8)
    residual = z-predictor(c, len(z), ab)
    parts = []
    for i, room in enumerate(rooms):
        header = bytes([m])+c.tobytes() if i == 0 else b''
        for p in range(len(z).bit_length()-1, -1, -1):
            a, b = blocks(residual, 1 << p)
            body = bytes([p])+compress(((a+7)*16+b+7).astype(np.uint8).tobytes())
            if len(header)+len(body) <= room:
                parts.append(header+body)
                break
    return parts


def read_residuals(base, extra, n, ab):
    m = base[0]
    c = np.frombuffer(base, np.uint8, m*m, 1).reshape(m, m)
    pred = predictor(c, n, ab)
    lo, hi = unknown(n)
    for part in (base[1+m*m:], extra):
        if part:
            codes = repeat(np.frombuffer(expand(part[1:]), np.uint8).reshape(1 << part[0], -1), n)
            lo = np.maximum(lo, pred+codes//16-7).astype(np.uint8)
            hi = np.minimum(hi, pred+codes%16-7).astype(np.uint8)
    return lo, hi
