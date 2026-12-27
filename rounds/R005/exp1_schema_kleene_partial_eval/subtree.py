"""Two-level manifests. All RX decisions use only surviving packets and S0."""
import json
from functools import lru_cache
from wire import (pack, compress, decompress, unpad, kmin, received, rs, decode,
                  recovery, apply)
from semantics import HOLE

GRID = [(split, q) for split in (False, True) for q in (.90, .99, .999)]


def blocks(ops, partition):
    prefix = ""
    if partition:
        options = ("/properties", "/definitions", "/$defs")
        prefix = max(options, key=lambda p: sum(o["path"].startswith(p+"/") for o in ops))
        if not any(o["path"].startswith(prefix+"/") for o in ops):
            prefix = ""
    groups = [[], []]
    for op in ops:
        path = op["path"]
        g = int(bool(prefix) and path.startswith(prefix + "/"))
        value = compress(pack(op["value"])) if "value" in op else b""
        groups[g].append((path[len(prefix):] if g else path, op["op"][0], value))
    streams = {}
    for g, group in enumerate(groups):
        if g and not prefix:
            continue
        # Deterministic block indices. Entries beyond the budget stay unknown.
        group.sort(key=lambda t: (t[0].split("/")[-1] in
                   ("title", "description", "$comment", "examples", "default"), len(t[2]), t[0]))
        records = []
        for i, (path, action, frame) in enumerate(group):
            records.append([path, action, len(frame)])
            if frame and i < 80:
                streams[96+80*g+i] = frame
        streams[64+16*g] = compress(pack([prefix, records]))
    return streams


@lru_cache(None)
def plan(sizes, n, ch, q):
    """Optimize count of decodable independent blocks by dynamic programming.
    Give each feasible manifest its reliability floor, then allocate parity.
    GE weights are marginal design scores. Evaluation uses actual burst chains.
    """
    sizes = dict(sizes)
    def floor(k, cap):
        return next((j for j in range(k, cap+1) if recovery(j, k, ch) >= q), cap)
    if sizes[64] > n:
        return {64: n}
    primary = floor(sizes[64], n)
    second = 0
    if 80 in sizes and sizes[80] <= n-primary:
        second = floor(sizes[80], n-primary)
    alloc = {64: primary}
    if second:
        alloc[80] = second
    left = n-primary-second
    states = {0: (0., {})}
    for mode, k in sizes.items():
        if mode < 96 or k > left or (mode >= 176 and not second):
            continue
        nxt = states.copy()
        for used, (score, prev) in states.items():
            for m in range(k, left-used+1):
                gain = recovery(m, k, ch)
                if mode >= 176:
                    gain *= recovery(second, sizes[80], ch)
                if score+gain > nxt.get(used+m, (-1,))[0]:
                    nxt[used+m] = (score+gain, {**prev, mode: m})
        states = nxt
    alloc.update(max(states.values(), key=lambda a: a[0])[1])
    while sum(alloc.values()) < n:
        best = max(alloc, key=lambda h: recovery(alloc[h]+1, sizes[h], ch)
                   - recovery(alloc[h], sizes[h], ch))
        alloc[best] += 1
    return alloc


def send(streams, n, ch, q):
    alloc = plan(tuple((h, kmin(b)) for h, b in streams.items()), n, ch, q)
    wire = []
    account = dict(header=2*n, crc=2*n, manifest=0, payload=0, fec=0, padding=0, feedback=0)
    for mode, count in sorted(alloc.items()):
        frame = streams[mode]
        k = kmin(frame)
        wire.extend(rs(frame, count, mode + (min(k,16)-1 if mode < 96 else 0)))
        if count < k:
            account["padding"] += count*60
        else:
            account["manifest" if mode < 96 else "payload"] += len(frame)
            account["fec"] += (count-k)*60
            account["padding"] += k*60 - len(frame)
    assert sum(account.values()) == n*64 and len(wire) == n
    return wire, account, alloc


def receive(old, packets):
    groups = received(packets)
    state = []
    for g in (0, 1):
        base = 64 + 16*g
        frame = next((decode(rows, h-base+1) for h, rows in groups.items()
                      if base <= h < base+16), None)
        if frame is None:
            if not g:
                return HOLE, ()
            return apply(old, "replace", prefix, HOLE), tuple(state)
        local, changes = json.loads(decompress(unpad(frame)))
        if not g:
            prefix = local
        else:
            assert local == prefix
        state.append(base)
        for i, (path, action, size) in enumerate(changes):
            mode = 96 + 80*g + i
            value = HOLE
            if size and i < 80:
                buf = decode(groups.get(mode, {}), (size+59)//60)
                if buf is not None:
                    state.append(mode)
                    value = json.loads(decompress(buf[:size]))
            old = apply(old, {"a": "add", "r": "replace" if size else "remove"}[action],
                        (prefix if g else "")+path, value)
        if not prefix:
            break
    return old, tuple(state)
