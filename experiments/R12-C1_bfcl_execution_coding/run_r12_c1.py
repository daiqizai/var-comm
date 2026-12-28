#!/usr/bin/env python3
"""R12-C1. Run from this directory with frozen_visual_py310/bin/python."""
import sys


def guard(event, args):
    if event == "open":
        path = str(args[0])
        if any(s in path for s in ("CONFIRM", "confirm80", "LOCKED_", "TEST100",
                                    "TE50", "HOLD-2SPK", "CONFIRM9")):
            raise PermissionError("sealed data")


sys.addaudithook(guard)
sys.dont_write_bytecode = True
import os
from pathlib import Path

CACHE = Path(".cache").resolve()
CACHE.mkdir(exist_ok=True)
os.environ.update(CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", TMPDIR=str(CACHE), TEMP=str(CACHE), TMP=str(CACHE), TZ="UTC")
import ast
import copy
import csv
import hashlib
import importlib.util
import inspect
import itertools as it
import json
import math
import multiprocessing as mp
import resource
import signal
import time
import zlib
from collections import Counter, defaultdict
from functools import lru_cache
from io import BytesIO
from time import perf_counter as clock

import numpy as np

time.tzset()
ROOT = Path("$SEMCOM_CACHE_DIR/datasets_r9/bfcl_v3")
BACKEND = ROOT / "official_backends_v3_c15b2a15"
PIN = "c15b2a151662cac9839c96d7dfb1493b5329c975"
FS = "GorillaFileSystem"
APIS = dict(zip([FS, "VehicleControlAPI", "TradingBot", "TravelAPI", "TwitterAPI",
                 "MessageAPI", "TicketAPI", "MathAPI"],
                "gorilla_file_system vehicle_control trading_bot travel_booking posting_api message_api ticket_api math_api".split()))
ARMS = "B0 B1 B2 B3 B4 B5 D H E C_exec".split()
RATES = (16, 24, 32, 48, 64, 128, 512)
DELTAS = (0, .01, .02, .05, .10, .20, .50, 1.)
SYNCS = (0, 8, 16, 32)
SEED = 121201
DRAWS = 19999


def sha(b):
    return hashlib.sha256(b).hexdigest()


def js(x, sort=True):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), sort_keys=sort,
                      allow_nan=False).encode()


def backend():
    global classes, owner, names, params, sigs, mutable
    m = json.loads((BACKEND / "PINNED_BACKEND_MANIFEST.json").read_bytes())
    assert m["commit_sha"] == PIN
    for filename, spec in m["files"].items():
        b = (BACKEND / filename).read_bytes()
        assert sha(b) == spec["sha256"] and len(b) == spec["bytes"]
    classes, owner, sigs = {}, {}, {}
    for api, stem in [("", "long_context"), *APIS.items()]:
        key = "bfcl_eval.eval_checker.multi_turn_eval.func_source_code." + stem
        filename = stem + ".py"
        assert filename in m["files"]
        spec = importlib.util.spec_from_file_location(key, BACKEND / filename)
        mod = sys.modules[key] = importlib.util.module_from_spec(spec)
        # Read the checked source itself, bypassing any pre-existing pyc.
        exec(compile((BACKEND / filename).read_bytes(), filename, "exec"), mod.__dict__)
        if api:
            classes[api] = cls = getattr(mod, api)
            for name, f in inspect.getmembers(cls, inspect.isfunction):
                if not name.startswith("_"):
                    assert name not in owner, name
                    owner[name] = api
                    sig = inspect.signature(f)
                    sigs[name] = sig.replace(parameters=list(sig.parameters.values())[1:])
    mutable = {n: {k: v.default for k, v in sig.parameters.items()
                   if isinstance(v.default, (dict, list, set))} for n, sig in sigs.items()}
    names = sorted(owner)
    params = {n: list(sig.parameters) for n, sig in sigs.items()}


def data():
    raw = (ROOT / "bfcl_v3_mt_base_dev120.jsonl").read_bytes()
    assert sha(raw) == "0a68ac4accea5363108cacd1a047ef87f8ba37ae0b1e4e2539380dd9bc1077d5"
    return list(map(json.loads, raw.splitlines()))


def parse(s):
    c = ast.parse(s, mode="eval").body
    if not isinstance(c, ast.Call) or not isinstance(c.func, ast.Name):
        raise ValueError("invalid call")
    n = c.func.id
    kw = {p.arg: ast.literal_eval(p.value) for p in c.keywords}
    if None in kw or len(kw) != len(c.keywords):
        raise ValueError("invalid keyword")
    return n, dict(sigs[n].bind(*map(ast.literal_eval, c.args), **kw).arguments)


def setup(config):
    instances = {}
    for a, cfg in copy.deepcopy(config).items():
        o = instances[a] = classes[a]()
        if a != "MathAPI":
            o._load_scenario(cfg, long_context=False)
    return instances


def clean(x):
    if type(x) is dict:
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return list(map(clean, x))
    if isinstance(x, set):
        return sorted(map(clean, x))
    if hasattr(x, "__dict__"):
        d = {k: clean(v) for k, v in vars(x).items()
             if k not in ("parent", "_random", "_api_description", "_last_modified", "_current_dir")}
        if hasattr(x, "_current_dir"):
            loc, path = x._current_dir, []
            while loc:
                path.append(loc.name)
                loc = loc.parent
            d["cwd"] = path[::-1]
        return d
    return x


def execute(config, calls):
    objs = setup(config)
    returns, defaults = [], {}
    for n, kw in calls:
        args = copy.deepcopy(kw)
        # Fresh process semantics for mutable Python defaults. Reuse aliases
        # inside one program, never leak a candidate's list into another replay.
        if mutable[n]:
            if n not in defaults:
                defaults[n] = copy.deepcopy(mutable[n])
            args = {**defaults[n], **args}
        returns.append(clean(getattr(objs[owner[n]], n)(**args)))
    return clean(objs), returns


def read_session(r):
    cfg = {a: r["initial_config"].get(a, {}) for a in r["involved_classes"]}
    raw = sum(r["ground_truth"], [])
    return cfg, raw, list(map(parse, raw))


# Source coding. Each primitive type and every dictionary reference has a
# prefix. Lexical references and differential values reset at a block boundary.
def var(n):
    assert n >= 0
    return bytes([n]) if n < 128 else bytes([128 | (n & 127)]) + var(n >> 7)


def byte(f):
    return f.read(1)[0]


def number(f):
    a = byte(f)
    return a if a < 128 else (a & 127) + 128 * number(f)


def zig(n):
    return var(2 * n if n >= 0 else -2 * n - 1)


def signed(f):
    z = number(f)
    return -(z // 2) - 1 if z & 1 else z // 2


def walk(x):
    yield x
    if isinstance(x, dict):
        for k in sorted(x):
            yield from walk(x[k])
    if isinstance(x, list):
        for v in x:
            yield from walk(v)


def vocab(cfg):
    strings = []
    for x in walk(cfg):
        if isinstance(x, str):
            strings.append(x)
        elif isinstance(x, dict):
            strings.extend(sorted(x))
    return list(dict.fromkeys(strings))


def value(x, lex, prev=None):
    if x is None:
        return b'\x00'
    if type(x) is bool:
        return bytes([1 + x])
    if prev is not None and js(x) == js(prev):
        return b'\x03'
    if type(x) is int:
        v = b'\x04' + zig(x)
        return min(v, b'\x05' + zig(x - prev), key=len) if type(prev) is int else v
    if isinstance(x, str):
        if x in lex:
            return b'\x06' + var(lex[x])
        lex[x] = len(lex)
        b = x.encode()
        return var(len(b) + 10) + b
    if isinstance(x, list):
        return b'\x07' + var(len(x)) + b''.join(value(v, lex) for v in x)
    if isinstance(x, dict):
        return b'\x08' + var(len(x)) + b''.join(value(k, lex) + value(v, lex) for k, v in x.items())
    assert type(x) is float
    return b'\x09' + js(x) + b' '


def unvalue(f, lex, prev=None):
    tag = number(f)
    if tag < 4:
        return [None, False, True, prev][tag]
    if tag in (4, 5):
        return signed(f) + (prev if tag == 5 else 0)
    if tag == 6:
        return lex[number(f)]
    if tag == 7:
        return [unvalue(f, lex) for _ in range(number(f))]
    if tag == 8:
        return {unvalue(f, lex): unvalue(f, lex) for _ in range(number(f))}
    if tag == 9:
        b = bytearray()
        while (a := byte(f)) != 32:
            b.append(a)
        return float(b)
    b = f.read(tag - 10)
    if len(b) != tag - 10:
        raise EOFError
    lex.append(b.decode())
    return lex[-1]


def typed(calls, symbols=()):
    lex = {v: i for i, v in enumerate(symbols)}
    hist, b = {}, bytearray()
    for n, kw in calls:
        b.extend([names.index(n), sum(1 << params[n].index(k) for k in kw)])
        for k in params[n]:
            if k in kw:
                b.extend(value(kw[k], lex, hist.get(k)))
                hist[k] = kw[k]
    return bytes(b)


def read_call(f, lex, hist):
    n, mask, kw = names[byte(f)], byte(f), {}
    if mask >> len(params[n]):
        raise ValueError
    for i, k in enumerate(params[n]):
        if mask >> i & 1:
            hist[k] = kw[k] = unvalue(f, lex, hist.get(k))
    sigs[n].bind(**kw)
    return n, kw


def untyped(b, symbols=()):
    f, lex, hist, seq = BytesIO(b), list(symbols), {}, []
    while f.tell() < len(b):
        seq.append(read_call(f, lex, hist))
    return seq


def normalized(p, strict):
    q = [(n, {k: v for k, v in kw.items() if v != sigs[n].parameters[k].default
              or type(v) is not type(sigs[n].parameters[k].default)}) for n, kw in p]
    # Stable sorting keeps the order on each separate instance. Never move
    # the final observable or reorder any calls in the all-returns task.
    if not strict:
        q[:-1] = sorted(q[:-1], key=lambda x: owner[x[0]])
    return q


def compress(b, dictionary):
    c = zlib.compressobj(level=9, zdict=dictionary)
    return c.compress(b) + c.flush()


def variants(index, b, dictionaries):
    # Mode byte = 4 * representation ID + compression ID.
    yield bytes([4 * index]) + b
    yield bytes([4 * index + 1]) + zlib.compress(b, 9)
    for j, d in dictionaries:
        yield bytes([4 * index + j]) + compress(b, d)


def shortest(*groups):
    return min(it.chain.from_iterable(groups), key=lambda x: (len(x), x))


def inflate(b, ctx):
    i, mode = divmod(b[0], 4)
    if not mode:
        return i, b[1:]
    d = zlib.decompressobj(zdict=[b'', b'', ctx.book, ctx.dictionary][mode])
    raw = d.decompress(b[1:]) + d.flush()
    if not d.eof or d.unused_data:
        raise ValueError
    return i, raw


class Context:
    """Public calibration book and declared local state. No trace or outcomes."""
    def __init__(self, cfg, book):
        self.cfg, self.book = cfg, book
        self.dictionary = js(cfg)
        self.symbols = vocab(cfg)
        self.state = clean(setup(cfg))
        self.nodes = list(walk(self.state))


def syntax_options(raw, p, ctx, strict, arm):
    x = js(raw)
    if arm in ("B0", "B1"):
        return {arm: shortest(variants(0, x, []))}
    y = typed(p)
    if arm == "B2":
        return {arm: shortest(variants(1, y, []))}
    blind = [(2, ctx.book)]
    b3 = shortest(variants(0, x, blind), variants(1, y, blind))
    if arm == "B3":
        return {arm: b3}
    q = normalized(p, strict)
    b4 = shortest([b3], variants(1, typed(q), blind))
    if arm == "B4":
        return {arm: b4}
    shared = blind + [(3, ctx.dictionary)]
    b5 = shortest([b4], variants(0, x, shared), variants(1, y, shared),
                  *(variants(2, typed(seq, ctx.symbols), shared) for seq in (p, q)))
    return {"B5": b5}


def patch(ctx, state, returns):
    # All targets and copy sources reference the immutable preorder of s.
    # Replace, delete dict key, insert dict key, append list tail, copy object.
    indices = {id(x): i for i, x in enumerate(ctx.nodes)}
    refs = {js(x): i for i, x in enumerate(ctx.nodes)}
    ops = []

    def put(index, key, x):
        ref = refs.get(js(x))
        if ref is not None:
            ops.append([4, index, key, ref])
        else:
            ops.append([2, index, key, x])

    def diff(a, b, parent=None, key=None):
        if js(a) == js(b):
            return
        i = indices[id(a)]
        if js(b) in refs and parent is not None:
            put(parent, key, b)
        elif isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(a.keys() - b.keys()):
                ops.append([1, i, k])
            for k in sorted(b):
                if k in a:
                    diff(a[k], b[k], i, k)
                else:
                    put(i, k, b[k])
        elif isinstance(a, list) and isinstance(b, list) and len(b) >= len(a):
            for j in range(len(a)):
                diff(a[j], b[j], i, j)
            if len(b) > len(a):
                ops.append([3, i, b[len(a):]])
        else:
            put(parent, key, b)

    diff(ctx.state, state)
    payload = [ops, returns]
    lex = {v: i for i, v in enumerate(ctx.symbols)}
    ds = [(3, ctx.dictionary)]
    return shortest(variants(3, js(payload), ds), variants(4, value(payload, lex), ds))


def apply_delta(ctx, rep, b):
    if rep == 3:
        ops, ret = json.loads(b)
    else:
        f = BytesIO(b)
        ops, ret = unvalue(f, list(ctx.symbols))
        if f.read():
            raise ValueError
    state = copy.deepcopy(ctx.state)
    nodes = list(walk(state))
    for op, i, k, *v in ops:
        if op == 1:
            del nodes[i][k]
        elif op == 3:
            nodes[i].extend(k)
        elif op in (2, 4):
            nodes[i][k] = v[0] if op == 2 else copy.deepcopy(ctx.nodes[v[0]])
        else:
            raise ValueError
    return js([state, ret])


def outcome(cfg, p, strict):
    s, r = execute(cfg, p)
    return js([s, r if strict else r[-1]])


def prune(cfg, p, target):
    q = p[:]
    for i in reversed(range(len(p) - 1)):
        test = q[:i] + q[i+1:]
        try:
            if outcome(cfg, test, False) == target:
                q = test
        except Exception:
            pass
    return q


def program(rep, b, ctx):
    if rep == 0:
        return list(map(parse, json.loads(b)))
    if rep in (1, 2):
        return untyped(b, ctx.symbols if rep == 2 else ())
    raise ValueError


# Shortened systematic GF(256) code. The two rows are 1 and distinct
# nonzero coefficients. Translate and integer XOR process an entire shard.
def mul(a, b):
    x = 0
    while b:
        if b & 1:
            x ^= a
        a <<= 1
        if a & 256:
            a ^= 0x11d
        b >>= 1
    return x


TABLE = [bytes(mul(i, j) for j in range(256)) for i in range(256)]
INV = [0] + [row.index(1) for row in TABLE[1:]]


def equation(pieces, weighted):
    n = 0
    for i, b in pieces.items():
        n ^= int.from_bytes(b.translate(TABLE[i+1]) if weighted else b, "big")
    return n


def protect(b, L, k):
    width = math.ceil(len(b) / k)
    pad = width * k - len(b)
    header = bytes([16*k + pad])
    pieces = {j: b[j*width:(j+1)*width].ljust(width, b'\0') for j in range(k)}
    blocks = list(pieces.values()) + [equation(pieces, t).to_bytes(width, "big") for t in range(L-k)]
    return [header + shard for shard in blocks]


def recover(rx):
    first = next(x for x in rx if x)
    k, pad = divmod(first[0], 16)
    width = len(first) - 1
    data = {i: v[1:] for i, v in enumerate(rx[:k]) if v}
    missing = sorted(set(range(k)) - data.keys())
    rows = {t: int.from_bytes(v[1:], "big") ^ equation(data, t)
            for t, v in enumerate(rx[k:]) if v}
    if len(rows) < len(missing):
        return None
    if len(missing) == 2:
        i, j = missing
        a = rows[0].to_bytes(width, "big").translate(TABLE[j+1])
        diff = rows[1] ^ int.from_bytes(a, "big")
        data[i] = diff.to_bytes(width, "big").translate(TABLE[INV[(i+1) ^ (j+1)]])
        data[j] = (rows[0] ^ int.from_bytes(data[i], "big")).to_bytes(width, "big")
    elif missing:
        i, = missing
        data[i] = (rows[0].to_bytes(width, "big") if 0 in rows else
                   rows[1].to_bytes(width, "big").translate(TABLE[INV[i+1]]))
    return b''.join(data[i] for i in range(k))[:width*k-pad]


def masks(L, e):
    return it.combinations(range(L), e)


def erase(packets, mask):
    return tuple(None if i in mask else b for i, b in enumerate(packets))


@lru_cache(None)
def certified(b, L, k):
    tx = protect(b, L, k)
    for e in range(L-k+1):
        for mask in masks(L, e):
            assert recover(erase(tx, mask)) == b
    return tx


def crc(b):
    x = 0
    for a in b:
        x = CRC_TABLE[x ^ a]
    return x


def crc_entry(i):
    for _ in range(8):
        i = ((i << 1) ^ (7 if i & 128 else 0)) & 255
    return i


CRC_TABLE = list(map(crc_entry, range(256)))


def syntax_tag(p, bits):
    return crc(typed(p)) & ((1 << bits)-1)


def tags(arm, result, bits, ctx):
    if arm == "E":
        return tuple(hashlib.blake2s(result, key=bytes([i]), digest_size=1).digest()[0]
                     & ((1 << bits)-1) for i in range(16))
    if arm == "C_exec":
        # Coarse effect class: bitmap of altered API instances folded into
        # one half of the tag. Remaining bits distinguish class members.
        s, ret = json.loads(result)
        n = bits // 2
        key = sum(1 << i for i, a in enumerate(APIS) if s.get(a) != ctx.state.get(a))
        return (((key ^ (key >> n) ^ (key >> (2*n)) ^ (key >> (3*n))) % (1 << n)) << n
                | (zlib.crc32(result) % (1 << n)),)
    return (crc(result) % (1 << bits),)


def syncword(ctx, sync):
    return hashlib.sha256(ctx.dictionary).digest()[:sync//8]


def fragments(parts, k):
    # 1 mode/k byte + 2 bytes locating the first call beginning at or
    # beyond this shard. The parity protects locations as well as payload.
    stream = b''.join(parts)
    width = math.ceil(len(stream)/k)
    starts = list(it.accumulate(map(len, parts), initial=0))
    shards = []
    for i in range(k):
        start = i * width
        j = next((j for j, x in enumerate(starts) if x >= start), len(parts))
        off = starts[j]-start if j < len(parts) else 0
        shards.append(bytes([j, off]) + stream[start:start+width].ljust(width, b'\xff'))
    if k < len(parts):
        shards.append(equation(dict(enumerate(shards)), 0).to_bytes(width+2, "big"))
    return [bytes([240+k]) + s for s in shards]


def partial(rx, ctx, blind):
    k = next(x for x in rx if x)[0] & 15
    shards = {i: v[1:] for i, v in enumerate(rx[:k]) if v}
    if k < len(rx) and len(shards) == k-1 and rx[k]:
        i, = set(range(k)) - shards.keys()
        shards[i] = (equation(shards, 0) ^ int.from_bytes(rx[k][1:], 'big')).to_bytes(len(rx[k])-1, 'big')
    seq = [None] * len(rx)
    for i in sorted(shards):
        if i-1 in shards:
            continue
        j, off = shards[i][:2]
        buf = bytearray()
        while i in shards:
            buf.extend(shards[i][2:])
            i += 1
        f = BytesIO(buf[off:])
        while j < len(seq):
            try:
                seq[j] = read_call(f, [] if blind else ctx.symbols[:], {})
            except (IndexError, EOFError):
                break
            j += 1
    return seq


def prepare(arm, raw, p, ctx, strict):
    # Per-arm preparation, including every execution at the sender.
    opts = syntax_options(raw, p, ctx, strict, arm) if arm != "D" else {}
    result, active = None, p
    if arm in ("D", "H", "E", "C_exec"):
        s, r = execute(ctx.cfg, p)
        ret = r if strict else r[-1]
        result = js([s, ret])
        if arm in ("D", "H"):
            d = patch(ctx, s, ret)
            opts["D"] = d
            opts["H"] = min(b'\x00' + opts.get("B5", b''), b'\x01' + d, key=len)
        if arm in ("E", "C_exec"):
            b = opts["B5"]
            if arm == "C_exec" and not strict:
                active = prune(ctx.cfg, p, result)
                for q in (active, normalized(active, False)):
                    b = shortest([b], variants(1, typed(q), [(2, ctx.book)]),
                                 variants(2, typed(q, ctx.symbols), [(2, ctx.book), (3, ctx.dictionary)]))
            opts[arm] = b
    b = opts[arm]
    parts = None
    if arm in ("B4", "B5", "E", "C_exec") or (arm == "H" and not b[0]):
        parts = [typed([c], () if arm == "B4" else ctx.symbols) for c in p]
    if arm.startswith("B") or (arm == "H" and not b[0]):
        sent = program(*inflate(b[1:] if arm == "H" else b, ctx), ctx)
    else:
        sent = None
    return b, parts, sent, result, len(active)


def transmit(arm, src, ctx, L, B, bits, sync):
    b, parts, sent, result, _ = src
    word = syncword(ctx, sync)
    room = B-len(word)
    packets, mode = None, "overflow"
    if arm == "B0":
        frame = len(b).to_bytes(2, "big") + b
        if len(frame) <= room:
            packets, mode = [frame]*L, "repeat"
    elif arm == "B3" and len(b)+1 <= room:
        packets, mode = [b'\x00'+b]*L, "repeat"
    else:
        for k in range(max(1, L-2), L+1):
            if parts and k >= L-1 and sum(map(len, parts)) <= (room-3-int(arm == "H"))*k:
                packets, mode = fragments(parts, k), f"parts{k}"
                if arm == "H":
                    packets = [v[:1] + bytes([0]) + v[1:] for v in packets]
                sent = [untyped(v, () if arm == "B4" else ctx.symbols)[0] for v in parts]
                break
            if k < L and len(b) <= (room-1)*k:
                packets, mode = protect(b, L, k), f"gf{k}"
                break
    if packets is None:
        # None denotes L reserved all-zero invalid B-byte slots and a zero trailer.
        return None
    if arm.startswith("B") or (arm == "H" and not b[0]):
        trailer = (syntax_tag(sent, bits),)
    else:
        trailer = tags(arm, result, bits, ctx)
    assert len(packets) == L and all(0 <= x < 2**bits for x in trailer)
    assert all(len(v) + len(word) <= B for v in packets)
    return tuple(word+v for v in packets), trailer, mode


def choices(seq, ctx, blind):
    # A finite public prior. No test labels, calibration calls or TX features.
    seen = {}
    known = [c for c in seq if c]
    def add(c):
        if len(seen) < 320:
            seen.setdefault(js(c), c)
    for c in known:
        add(c)
    feasible = [n for n in names if blind or owner[n] in ctx.cfg]
    for n in feasible:
        if all(v.default != inspect.Parameter.empty for v in sigs[n].parameters.values()):
            add((n, {}))
    strings = list(dict.fromkeys(["..", ".", "on", "off", "all", "driver", "auto", "buy", "sell"] +
                    [v for _, kw in known for v in kw.values() if type(v) is str] +
                    ([] if blind else [v for v in ctx.symbols if len(v) < 80])))
    candidates = sorted(feasible, key=lambda n: (n not in [x[0] for x in known], n))
    for j in range(max(len(strings), 12)):
        for n in candidates:
            if n == 'power':
                continue
            kw = {}
            for k, v in sigs[n].parameters.items():
                if v.default != inspect.Parameter.empty:
                    continue
                ann = str(v.annotation)
                if "List" in ann:
                    x = [1, 2]
                elif "bool" in ann:
                    x = bool(j % 2)
                elif "float" in ann or "int" in ann:
                    x = [1, 0, 2, 5, 10, 20, 50, 100, 25, 30, 3, 4][j % 12]
                elif "str" in ann:
                    x = strings[(j+len(kw)) % len(strings)]
                else:
                    break
                kw[k] = x
            else:
                add((n, kw))
            if len(seen) == 320:
                return list(seen.values())
    return list(seen.values())


def repairs(seq, ctx, blind, cap):
    prior = choices(seq, ctx, blind)
    holes = [i for i, c in enumerate(seq) if not c]
    if not holes or not prior:
        return []
    # Uniformly repeated calls and low total rank tuples, in fixed order.
    ranks = []
    if len(holes) == 1:
        ranks = [(j,) for j in range(len(prior))]
    else:
        ranks = [(j,)*len(holes) for j in range(min(len(prior), 16))]
        for weight in range(1, cap):
            for pos in it.combinations_with_replacement(range(len(holes)), weight):
                r = tuple(pos.count(i) for i in range(len(holes)))
                if max(r) < len(prior) and len(set(r)) > 1:
                    ranks.append(r)
                if len(ranks) >= cap:
                    break
            if len(ranks) >= cap or weight >= len(holes)*(len(prior)-1):
                break
    out = []
    for r in ranks[:cap]:
        p = seq[:]
        for i, j in zip(holes, r):
            p[i] = prior[j]
        out.append(p)
    return out


def search(seq, ctx, blind, strict, cap=256):
    start = clock()
    candidates = repairs(seq, ctx, blind, cap)
    gen = clock()-start
    results = []
    for p in candidates:
        try:
            res = outcome(ctx.cfg, p, strict)
            results.append((p, res))
        except Exception:
            results.append((p, None))
    return results, gen


def choose(bank, arm, trailer, bits, ctx):
    answers = [None]*len(trailer)
    for p, res in bank:
        if res is None:
            continue
        codes = (syntax_tag(p, bits),) if arm.startswith("B") else tags(arm, res, bits, ctx)
        for i, h in enumerate(codes):
            if h == trailer[i] and answers[i] is None:
                answers[i] = res
        if all(answers):
            break
    return answers


def prefix_calls(b, L, ctx):
    """Recover only complete, self-delimiting calls before the first hole."""
    if not b:
        return []
    i, mode = divmod(b[0], 4)
    raw = b[1:]
    if mode:
        raw = zlib.decompressobj(zdict=[b'', b'', ctx.book, ctx.dictionary][mode]).decompress(raw)
    seq = []
    if i in (1, 2):
        f = BytesIO(raw)
        lex, hist = (ctx.symbols[:] if i == 2 else []), {}
        while f.tell() < len(raw):
            try:
                seq.append(read_call(f, lex, hist))
            except (IndexError, EOFError):
                break
    elif i == 0:
        text = raw.decode(errors="ignore")
        pos = 1
        while pos < len(text):
            try:
                call, end = json.JSONDecoder().raw_decode(text, pos)
            except ValueError:
                break
            seq.append(parse(call))
            pos = end+1
    return seq + [None]*(L-len(seq)) if seq else []


def receive(arm, rx, trailer, bits, sync, ctx, strict, cache):
    """Receiver boundary. rx includes only ordered surviving bytes and holes."""
    empty = ([None]*len(trailer), 0, 0., 0)
    if not any(rx):
        return empty
    word = syncword(ctx, sync)
    if any(v and not v.startswith(word) for v in rx):
        return empty
    rx = tuple(v[len(word):] if v else None for v in rx)
    first = next(x for x in rx if x)
    seq = None
    if arm == "B0":
        b = first[2:]
        if len(b) != int.from_bytes(first[:2], "big"):
            return empty
    elif arm == "B3" and first[0] == 0:
        b = first[1:]
    elif first[0] >= 240:
        if arm == "H":
            arm = "B5"
            rx = tuple(v[:1] + v[2:] if v else None for v in rx)
        seq = partial(rx, ctx, arm == "B4")
        b = None
    else:
        b = recover(rx)
        if b is None:
            if arm not in ("B4", "B5", "H", "E", "C_exec") or not rx[0]:
                return empty
            prefix = b"".join(v[1:] for v in it.takewhile(bool, rx[:first[0] >> 4]))
            if arm == "H":
                if not prefix or prefix[0] != 0:
                    return empty
                arm, prefix = "B5", prefix[1:]
            seq = prefix_calls(prefix, len(rx), ctx)
            if not seq:
                return empty
    if seq is not None:
        if None in seq:
            if arm == "B4":
                start = clock()
                prior = repairs(seq, ctx, True, 256)
                gen = clock()-start
                for p in prior:
                    if (syntax_tag(p, bits),) == trailer:
                        try:
                            return [outcome(ctx.cfg, p, strict)], 1, gen, 1
                        except Exception:
                            return [None], 1, gen, 1
                return [None], 0, gen, 0
            key = (js(seq), arm == "B4", strict)
            if key not in cache:
                cache[key] = search(seq, ctx, arm == "B4", strict)
            bank, gen = cache[key]
            assert len(bank) <= 256
            return choose(bank, arm, trailer, bits, ctx), len(bank), gen, len(bank)
    key = (arm, b, trailer, bits, strict)
    if b is None:
        return restore(arm, seq, b, ctx, strict, trailer, bits, empty)
    if key not in cache:
        cache[key] = restore(arm, None, b, ctx, strict, trailer, bits, empty)
    return cache[key]


def restore(arm, seq, b, ctx, strict, trailer, bits, empty):
    if b is not None:
        if arm == "H":
            if b[0] not in (0, 1):
                return empty
            arm, b = ("B5", "D")[b[0]], b[1:]
        rep, raw = inflate(b, ctx)
        if arm == "D":
            res = apply_delta(ctx, rep, raw)
            return ([res], 0, 0., 0) if tags(arm, res, bits, ctx) == trailer else empty
        seq = program(rep, raw, ctx)
    if not seq:
        return empty
    if arm.startswith("B") and (syntax_tag(seq, bits),) != trailer:
        return empty
    res = outcome(ctx.cfg, seq, strict)
    return choose([(seq, res)], arm, trailer, bits, ctx), 0, 0., 1


def stale(cfg):
    c = copy.deepcopy(cfg)
    if FS in c:
        for v in walk(c[FS]):
            if isinstance(v, dict) and 'content' in v:
                v['content'] += " (revision)"
                return c, "file_edit"
        next(iter(c[FS]['root'].values()))['contents']['notes.txt'] = dict(type='file', content='note')
        return c, "file_add"
    if 'TradingBot' in c:
        c['TradingBot']['account_info']['balance'] += 10
        return c, "balance"
    if 'VehicleControlAPI' in c:
        c['VehicleControlAPI']['fuelLevel'] += .25
        return c, "fuel"
    c['TravelAPI']['budget_limit'] += 25
    return c, "budget"


def crossbook(rows):
    # Out-of-fold zdict. Frequent substrings are closest to the DEFLATE window end.
    freq = Counter()
    for r in rows:
        _, raw, p = read_session(r)
        for a, c in zip(raw, p):
            freq[a.encode()] += 1
            freq[typed([c])] += 1
    return b''.join(sorted(freq, key=lambda x: (freq[x], x)))[-32768:]


def saturation(ctx, p, raw):
    keep = [i for i, (n, _) in enumerate(p) if owner[n] == FS]
    if len(keep) < 3:
        return 0, 0
    q = [p[i] for i in keep]
    L = len(q)
    target = outcome(ctx.cfg, q, False)
    for a in ("B0", "B1"):
        src = prepare(a, [raw[i] for i in keep], q, ctx, False)
        packets, trailer, _ = transmit(a, src, ctx, L, 512, 8, 0)
        for e in (1, 2):
            for mask in masks(L, e):
                pred = receive(a, erase(packets, mask), trailer, 8, 0, ctx, False, {})[0]
                assert pred == [target]
    return L, math.comb(L, 2)


def diagnostic(ctx, p, target):
    # Prespecified tractable subchannel. One independent typed call per
    # packet, 2-byte length, one loss. Enumeration beyond 256 is offline only.
    blocks = [typed([u], ctx.symbols) for u in p]
    if max(map(len, blocks))+2 > 32:
        return []
    tx = [len(v).to_bytes(2, "big")+v for v in blocks]
    rows = []
    for mask in masks(len(p), 1):
        seq = [untyped(v[2:], ctx.symbols)[0] if v else None for v in erase(tx, mask)]
        bank, gen = search(seq, ctx, False, False, 320)
        prior = next((res for _, res in bank if res), None)
        for a in ("B5", "E", "C_exec"):
            t = (syntax_tag(p, 8),) if a == "B5" else tags(a, target, 8, ctx)
            full = choose(bank, a, t, 8, ctx)
            bounded = choose(bank[:256], a, t, 8, ctx)
            rows.append((a, len(bank), float(prior == target),
                         np.mean([v == target for v in bounded]), np.mean([v == target for v in full])))
    return rows


def cold(rows):
    backend()
    out = []
    for r in rows:
        cfg, raw, p = read_session(r)
        state, ret = execute(cfg, p)
        out.append((js(state), js(ret[-1]), js(ret)))
    return out


def inventory(rows):
    manifest = json.loads(Path("../../rounds/R9/manifests/bfcl_v3_mt_base_dev120.json").read_bytes())
    assert sorted(r["id"] for r in rows) == sorted(manifest["session_ids"])
    groups = sorted({r["cfg_hash"] for r in rows})
    assert len(groups) == len({js(r["initial_config"]) for r in rows}) == 115
    for g in groups:
        assert len({js(r["initial_config"]) for r in rows if r["cfg_hash"] == g}) == 1
    assert len(rows) == 120
    # Disjoint cold processes, each loading checked modules from source.
    with mp.get_context("fork").Pool(2, maxtasksperchild=1) as pool:
        first, second = pool.map(cold, [rows, rows])
    assert first == second
    backend()
    lengths = [len(read_session(r)[1]) for r in rows]
    assert sum(lengths) == 702 and sum(math.comb(L, 2) for L in lengths) == 1932
    return groups, first


class Deadline(BaseException):
    pass


def timeout(*_):
    raise Deadline


def assess(arm, ctx, tx, bits, sync, strict, goal, cache, profile, wrong_state=False):
    if tx is None:
        return (0., 0.)
    packets, trailer, mode = tx
    means = []
    for e in (1, 2):
        vals = []
        for mask in masks(len(packets), e):
            rx = erase(packets, mask)
            start = clock()
            try:
                signal.setitimer(signal.ITIMER_REAL, 2)
                pred, count, gen, ne = receive(arm, rx, trailer, bits, sync, ctx, strict, {} if profile is not None else cache)
            except (Deadline, ValueError, TypeError, IndexError, KeyError, EOFError, zlib.error,
                    ArithmeticError, AttributeError, RecursionError) as exc:
                pred, count, gen, ne = [None], 0, 0., 0
                failures[(type(exc).__name__, wrong_state)] += 1
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
            dt = clock()-start
            if dt > 2:
                pred = [None]
            if profile is not None:
                profile.append((arm, dt*1000, gen*1000, count, ne))
            vals.append(sum(v == goal for v in pred)/len(pred))
        means.append(sum(vals)/len(vals))
    return tuple(means)


def worker(job):
    global failures
    failures = Counter()
    signal.signal(signal.SIGALRM, timeout)
    row, book, calibration = job
    cfg, raw, p = read_session(row)
    L = len(p)
    ctx = Context(cfg, book)
    perturbed, field = stale(cfg)
    other = Context(perturbed, book)
    assert js(ctx.state) != js(other.state)
    result, syncs, enc, prof, sizes, wires = {}, {}, [], [], {}, {}
    diag, sat = [], (0, 0)
    if not calibration:
        sat = saturation(ctx, p, raw)
        diag = diagnostic(ctx, p, outcome(cfg, p, False))
    for strict in (False, True):
        goal = outcome(cfg, p, strict)
        # A cache belongs to one receiver context only. No target in its key or value.
        matched, mismatch = {}, {}
        for a in ARMS:
            start = clock()
            src = prepare(a, raw, p, ctx, strict)
            transmit(a, src, ctx, L, 512 if a == "B0" else 32, 8, 0)
            if not strict:
                enc.append((a, (clock()-start)*1000))
            sizes[strict, a] = len(src[0]) + 2*int(a == 'B0')
            if a == 'C_exec' and not strict:
                active = src[-1]
            # Independent audit for every feasible block, including modes
            # bypassed by repetition or by the subblock fallback.
            if a != "B0":
                for k in range(max(1, L-2), L):
                    if len(src[0]) <= k*511:
                        certified(src[0], L, k)
            for B in (32, 16, 24, 48, 64, 128, 512):
                for bits in (8, 4):
                    tx = transmit(a, src, ctx, L, B, bits, 0)
                    timing = B == (512 if a == "B0" else 32) and bits == 8 and not strict and not calibration
                    if bits == 8:
                        wires[strict, a, B] = (len(tx[0][0]), tx[2]) if tx else (0, 'overflow')
                    if tx:
                        rx = receive(a, tx[0], tx[1], bits, 0, ctx, strict, {})
                        assert all(v == goal for v in rx[0]), (row['id'], a, B, strict)
                        if tx[2] == f"parts{L-1}":
                            for j in range(L):
                                u = erase(tx[0], (j,))
                                if a == "H":
                                    u = [v[:1]+v[2:] if v else None for v in u]
                                assert partial(u, ctx, a == "B4") == p
                    result[strict, a, B, bits] = assess(
                        a, ctx, tx, bits, 0, strict, goal, {} if timing else matched, prof if timing else None)
            if not strict:
                for sync in SYNCS:
                    tx = transmit(a, src, ctx, L, 32, 8, sync)
                    for wrong, local, cache in [(0, ctx, matched), (1, other, mismatch)]:
                        if not wrong and not sync and not calibration:
                            v = result[False, a, 32, 8]
                        else:
                            v = assess(a, local, tx, 8, sync, False, goal, cache, None, bool(wrong))
                        syncs[a, sync, wrong] = v
    checks = sum(sum(math.comb(L, e) for e in range(L-k+1))
                 for (st, arm), n in sizes.items() if arm != "B0"
                 for k in range(max(1, L-2), L) if n <= k*511)
    certified.cache_clear()
    st, ret = execute(cfg, p)
    return dict(result=result, replay=(js(st), js(ret[-1]), js(ret)), gf_checks=checks, syncs=syncs, field=field, enc=enc, prof=prof, sizes=sizes,
                wires=wires, active=active, diag=diag, sat=sat, failures=failures,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def experiment(rows, groups):
    folds = {g: i % 5 for i, g in enumerate(groups)}
    ids = np.array([folds[r["cfg_hash"]] for r in rows])
    jobs = []
    for calibration in (False, True):
        # For test fold f the policy is calibrated on fold f+1, whose
        # dictionary in turn uses only the other three training folds.
        books = [crossbook([r for r, j in zip(rows, ids)
                            if j != f and (not calibration or j != (f-1)%5)]) for f in range(5)]
        jobs.extend((r, books[f], calibration) for r, f in zip(rows, ids))
    with mp.get_context("fork").Pool(7) as pool:
        results = []
        for n, answer in enumerate(pool.imap(worker, jobs), 1):
            results.append(answer)
            if n % 10 == 0:
                print(n, "of 240", round(clock()-START, 2), flush=True)
    return ids, results[:120], results[120:]


def save(name, records):
    columns = list(dict.fromkeys(k for r in records for k in r))
    with open(name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


class Inference:
    """Paired initial-configuration bootstrap, fixed marginal bootstrap SE."""
    def __init__(self, groups):
        rng = np.random.default_rng(SEED)
        self.counts = rng.multinomial(len(groups), np.ones(len(groups))/len(groups), DRAWS).astype(float)
        self.maxima = np.zeros(DRAWS)
        self.last_mask = None
        self.stats = {}

    def add(self, name, v):
        ok = np.isfinite(v)
        if not np.array_equal(ok, self.last_mask):
            self.last_mask = ok
            self.weights = self.counts if ok.all() else self.counts[:, ok]
            self.denominator = self.weights.sum(axis=1)
        counts, n = self.weights, self.denominator
        assert n.min() > 0
        point = v[ok].mean()
        draws = (counts @ v[ok])/n
        se = draws.std(ddof=1)
        if se > 1.e-12:
            np.maximum(self.maxima, abs(draws-point)/se, out=self.maxima)
        else:
            se = 0.
        self.stats[name] = (point, se)
        return draws

    def finish(self):
        self.q = np.quantile(self.maxima, .95, method="higher")
        return {k: (m, m-self.q*s, m+self.q*s) for k, (m, s) in self.stats.items()}


def crossing(d0, d1):
    # Nonpositive at the left edge means immediate failure. Infinity is
    # retained in all percentiles and all draws, including the upper tail.
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d0 <= 0, 0., np.where(d1 > 0, np.inf, d0/(d0-d1)))


def summary(rows, groups, cold_result, ids, runs, cal, elapsed):
    N = len(groups)
    index = np.array([groups.index(r["cfg_hash"]) for r in rows])
    sessions = list(map(read_session, rows))
    L = np.array([len(p) for _, _, p in sessions])
    invoked = [Counter(owner[n] for n, kw in p) for cfg, raw, p in sessions]
    selection, audit, primary, rates, stale_rows, ablations = [], [], [], [], [], []

    def cluster(x, keep=None):
        if keep is None:
            keep = np.ones(len(rows), bool)
        numer = np.bincount(index[keep], np.asarray(x)[keep], minlength=N)
        denom = np.bincount(index[keep], minlength=N)
        return np.divide(numer, denom, out=np.full(N, np.nan), where=denom > 0)

    def policy(values, scores, options, label):
        pred, picked = np.zeros(120), []
        for f in range(5):
            train = ids == (f+1)%5
            winner = max(options, key=lambda a: np.nanmean(cluster(scores[a], train)))
            picked.append(winner)
            pred[ids == f] = values[winner][ids == f]
        selection.append((label, picked))
        return pred, picked

    for i, (row, run, (s, ret, returns)) in enumerate(zip(rows, runs, cold_result)):
        assert run["replay"] == cal[i]["replay"] == cold_result[i]
        for rep in (1, 2):
            record = dict(id=row["id"], cluster=row["cfg_hash"], fold=ids[i], replay=rep, L=L[i],
                          listed="|".join(row["involved_classes"]), invoked="|".join(invoked[i]),
                          api_calls=js(invoked[i]).decode(), active_calls=run["active"],
                          state_sha256=sha(s), final_return_sha256=sha(ret), all_returns_sha256=sha(returns),
                          primary_sha256=sha(b'['+s+b','+ret+b']'),
                          strict_sha256=sha(b'['+s+b','+returns+b']'), stale_change=run["field"],
                          gf_checks=run["gf_checks"])
            for strict in (False, True):
                for a in ARMS:
                    key = ("strict_" if strict else "") + a
                    record[key+"_bytes"] = run["sizes"][strict, a]
                    for B in RATES:
                        size, mode = run["wires"][strict, a, B]
                        record[f"{key}_pkt{B}"] = size or B
                        record[f"{key}_mode{B}"] = mode
            audit.append(record)
    save("session_replay_audit.csv", audit)
    scores = []
    for i, (row, run) in enumerate(zip(rows, runs)):
        for arm in ARMS:
            scores.append(dict(id=row["id"], cluster=row["cfg_hash"], fold=ids[i], arm=arm,
                               **{f"{'strict' if st else 'final'}_{B}_{bits}_{e}": z[e-1]
                                  for (st, a, B, bits), z in run["result"].items() if a==arm
                                  for e in (1, 2)},
                               **{f"sync_{sync}_wrong_{wrong}": run["syncs"][arm, sync, wrong][1]
                                  for sync, wrong in it.product(SYNCS, (0, 1))}))
    save("session_scores.csv", scores)
    ri = Inference(groups)
    by_rate, picks = {}, {}
    allclass = ARMS[:8] + ["blind_cv", "classical_cv"]
    for strict, B, bits, e in it.product((False, True), RATES, (4, 8), (1, 2)):
        def grid(source):
            return {a: np.array([r["result"][strict, a, B, bits][e-1] for r in source]) for a in ARMS}
        values, train = grid(runs), grid(cal)
        for label, choices_ in [("blind_cv", ARMS[:5]), ("classical_cv", ARMS[:8])]:
            values[label], picks[strict, B, bits, e, label] = policy(
                values, train, choices_, (strict, B, bits, e, label))
        for a, x in values.items():
            key = strict, B, bits, e, a
            by_rate[key] = x
            ri.add(key, cluster(x))
            ri.add(key+("ge3",), cluster(x, L >= 3))
    rci = ri.finish()
    for key, x in by_rate.items():
        strict, B, bits, e, a = key
        sel = picks.get(key, [a]*5)
        used = [r["wires"][strict, sel[f], B] for f, r in zip(ids, runs)]
        sizes = [r["sizes"][strict, sel[f]] for f, r in zip(ids, runs)]
        masks_n = np.array([math.comb(n, e) for n in L])
        m, lo, hi = rci[key]
        m3, lo3, hi3 = rci[key+("ge3",)]
        rates.append(dict(regime="all_returns" if strict else "final", B=B, bits=bits, erasures=e,
                          arm=a, mean=m, lo95=max(0, lo), hi95=min(1, hi), ge3_mean=m3,
                          ge3_lo95=max(0, lo3), ge3_hi95=min(1, hi3), masks=sum(masks_n),
                          successes=x@masks_n, ge3_masks=sum(masks_n[L>=3]),
                          ge3_successes=x[L>=3]@masks_n[L>=3], overflows=sum(not n for n, _ in used),
                          source_sum=sum(sizes), source_median=np.median(sizes), source_max=max(sizes),
                          wire_bytes=sum(n*(sz or B) for n, (sz, _) in zip(L, used)),
                          protected_bits=120*bits, fold_arms="|".join(sel)))
    save("rate_sweep_results.csv", rates)

    def rate(a, e=2, B=32, strict=False):
        return by_rate[strict, B, 8, e, a]

    for i, g in enumerate(groups):
        keep = index == i
        for a in ARMS + ["blind_cv", "classical_cv"]:
            rec = dict(cluster=g, fold=ids[keep][0], sessions=keep.sum(), arm=a)
            for strict, e in it.product((False, True), (1, 2)):
                k = ("strict_" if strict else "") + ("single" if e == 1 else "double")
                rec[k] = rate(a, e, strict=strict)[keep].mean()
                rec[k+"_arm"] = picks.get((strict, 32, 8, e, a), [a]*5)[rec["fold"]]
            primary.append(rec)
    save("per_cluster_primary.csv", primary)
    ci = Inference(groups)
    assert np.array_equal(ci.counts, ri.counts)
    for a, e, b in it.product(ARMS[-2:], (1, 2), allclass):
        ci.add(("primary", a, e, b), cluster(rate(a, e)-rate(b, e)))
    for B in (24, 32, 48):
        ci.add(("hierarchy", B), cluster(rate("C_exec", B=B)-rate("E", B=B)))

    # Freeze each fold's policy at the design mismatch of 5%. Neither
    # endpoint nor crossing selection uses the held-out cluster's outcomes.
    def endpoints(source):
        return {(a, s): np.array([[r["syncs"][a, s, wrong][1] for r in source] for wrong in (0, 1)])
                for a, s in it.product(ARMS, SYNCS)}
    test, training = endpoints(runs), endpoints(cal)
    frozen = {}
    for label, candidates in [("exec_cv", ARMS[8:]), ("classic_cv", ARMS[:8])]:
        opts = list(it.product(candidates, SYNCS))
        _, chosen = policy({k: x[0] for k, x in test.items()},
                           {k: .95*x[0]+.05*x[1] for k, x in training.items()}, opts, label)
        frozen[label] = np.array([test[chosen[f]][:, i] for i, f in enumerate(ids)]).T
    competitors = {**{k: v for k, v in test.items() if k[0] in ARMS[:8]}, "classic_cv": frozen["classic_cv"]}
    cross = np.full(DRAWS+1, np.inf)
    for k, x in competitors.items():
        d0, d1 = map(cluster, frozen["exec_cv"]-x)
        y0 = np.r_[d0.mean(), ci.add(("sync", k, 0.), d0)]
        y1 = np.r_[d1.mean(), ci.add(("sync", k, 1.), d1)]
        cross = np.minimum(cross, crossing(y0, y1))
        for delta in DELTAS[1:-1]:
            ci.add(("sync", k, delta), (1-delta)*d0+delta*d1)
    subsets = {}
    for api in APIS:
        keep = np.array([api in counts for counts in invoked])
        subsets[api] = keep
        subsets["without_"+api] = ~keep
    subsets["non_FS"] = subsets["without_"+FS]
    for k, keep in subsets.items():
        if k in APIS:
            continue
        for b in allclass + ["E"]:
            ci.add(("subset", k, b), cluster(rate("C_exec")-rate(b), keep))
    intervals = ci.finish()

    def envelope(keys):
        return np.min([intervals[k] for k in keys], axis=0)

    for d in DELTAS:
        for k, x in {**test, **frozen}.items():
            a, sync = k if isinstance(k, tuple) else (k, 'fold')
            v = cluster((1-d)*x[0]+d*x[1])
            stale_rows.append(dict(kind="rate", delta=d, arm=a, sync_bits=sync, mean=v.mean()))
        val, lo, hi = envelope([("sync", k, d) for k in competitors])
        stale_rows.append(dict(kind="contrast", delta=d, arm="exec_cv-best_classical",
                               mean=val, lo95=lo, hi95=hi))
    for label, chosen in selection[-2:]:
        for f, (a, sync) in enumerate(chosen):
            stale_rows.append(dict(kind=label, fold=f, arm=a, sync_bits=sync))
    for j, v in enumerate(cross):
        stale_rows.append(dict(kind="bootstrap" if j else "point", draw=j, delta_star=v,
                               no_crossing=int(np.isinf(v))))
    save("stale_state_sweep.csv", stale_rows)
    for k, keep in subsets.items():
        z = dict(kind="subset", subset=k, sessions=sum(keep), clusters=len(set(index[keep])))
        if k in APIS:
            z.update(listed=sum(k in row["involved_classes"] for row in rows),
                     calls=sum(c[k] for c in invoked))
        for a in ARMS + ["blind_cv", "classical_cv"]:
            z[a] = np.nanmean(cluster(rate(a), keep))
        z["gain"] = z["C_exec"] - max(z[a] for a in allclass)
        z["vs_E"] = z["C_exec"] - z["E"]
        if k not in APIS:
            _, z["lo95"], z["hi95"] = envelope([("subset", k, a) for a in allclass])
            _, z["vs_E_lo95"], z["vs_E_hi95"] = intervals["subset", k, "E"]
        ablations.append(z)
    for a in ("B5", "E", "C_exec"):
        diag = [[u[1:] for u in r["diag"] if u[0] == a] for r in runs]
        eligible = np.array([bool(v) for v in diag])
        scores = np.array([np.mean(v, axis=0) if v else np.zeros(4) for v in diag])
        size, prior, cap, full = [np.nanmean(cluster(v, eligible)) for v in scores.T]
        ablations.append(dict(kind="search", subset=a, sessions=sum(eligible), clusters=len(set(index[eligible])),
                              frames=sum(map(len, diag)), mean_pool=size, max_pool=max(t[0] for v in diag for t in v),
                              prior=prior, bounded=cap, exhaustive=full,
                              retained=(cap-prior)/(full-prior) if full > prior else "undefined"))
    for a in ARMS:
        enc = [ms for w in runs for arm, ms in w["enc"] if arm == a]
        frames = [v[1:] for w in runs for v in w["prof"] if v[0] == a]
        z = dict(kind="compute", subset=a, frames=len(frames), peak_worker_KiB=max(w["rss"] for w in runs+cal))
        z["profile_B"] = 512 if a == "B0" else 32
        sender_calls = L if a == "C_exec" else np.full(len(runs), int(a in ("D", "H", "E")))
        z["sender_exec_median"], z["sender_exec_p95"] = np.percentile(sender_calls, [50, 95])
        z["sender_exec_total"] = sum(sender_calls)
        z["receiver_exec_total"] = sum(f[3] for f in frames)
        z["candidate_total"] = sum(f[2] for f in frames)
        for name, vec in zip(("enc_ms", "dec_ms", "gen_ms", "candidates", "executions"), [enc, *zip(*frames)]):
            z[name+"_median"], z[name+"_p95"] = np.percentile(vec, [50, 95])
            z[name+"_max"] = max(vec)
        if frames:
            bank = [f[1] for f in frames if f[2]]
            if bank:
                z["repairs"] = len(bank)
                z["search_gen_median"], z["search_gen_p95"] = np.percentile(bank, [50, 95])
        ablations.append(z)
    save("api_ablation_and_compute.csv", ablations)
    save("simultaneous_contrasts.csv", [dict(contrast=str(k), mean=v[0], lo95=v[1], hi95=v[2],
                                             se=ci.stats[k][1], critical=ci.q) for k, v in intervals.items()])
    report(locals())


def report(d):
    ci, ri = d['ci'], d['ri']
    intervals, envelope = d['intervals'], d['envelope']
    ab, rates, runs, cal = d['ablations'], d['rates'], d['runs'], d['cal']
    cross, rows, L = d['cross'], d['rows'], d['L']
    blind = ARMS[:5]+["blind_cv"]
    gate3 = {(a, e): envelope([("primary", a, e, b) for b in blind])
             for a, e in it.product(ARMS[-2:], (1, 2))}
    hierarchy = {B: intervals["hierarchy", B] for B in (24, 32, 48)}
    delta = {a: intervals["primary", "C_exec", 2, a] for a in ("D", "H")}
    sync = [x for x in d["stale_rows"] if x["kind"] == "contrast"]
    stale5 = sync[3]
    q025, q975 = np.quantile(cross[1:], [.025, .975], method="inverted_cdf")
    off = next(x for x in ab if x['subset'] == "non_FS")
    worst = min((z for z in ab if z['subset'].startswith('without_')), key=lambda z: z['gain'])
    gain = next(x for x in ab if x['kind']=='search' and x['subset']=='C_exec')
    r9 = np.sum([w["sat"] for w in runs], axis=0)
    assert tuple(r9) == (145, 379)
    for a in ("B0", "B1"):
        for e in (1, 2):
            assert np.all(d["rate"](a, e, 512)[L>=3] == 1.)
    assert off["sessions"] == 89 and sum(r["calls"] for r in ab if "calls" in r) == 702
    assert next(x for x in ab if x["subset"] == "MathAPI")["clusters"] == 8 and len(rows) == 120
    assert all(x.get("candidates_max", 0) <= 256 for x in ab)
    def pp(v):
        return f"{v[0]*100:+.3f} [{100*v[1]:+.3f}, {100*v[2]:+.3f}]"
    def verdict(ok):
        return "PASS" if ok else "FAIL"
    def fmt(x):
        return "no crossing" if np.isinf(x) else f"{x:.5f}"
    g3 = all(v[0] >= (.05 if e==2 else .02) and v[1] > (.02 if e==2 else 0)
             for (a, e), v in gate3.items())
    g4 = hierarchy[32][0] >= .02 and hierarchy[32][1] > 0 and max(hierarchy[B][0] for B in (24, 48)) > 0
    g5 = all(v[0] >= .03 and v[1] > 0 for v in delta.values())
    g6 = stale5["mean"] >= .02 and stale5["lo95"] > 0 and (q025 > .05 or min(z["mean"] for z in sync)>0)
    g7 = (isinstance(gain["retained"], float) and gain["retained"] >= .8
          and off["lo95"] > 0 and worst["gain"] > 0)
    g = [True, True, g3, g4, g5, g6, g7]
    out = []
    add = out.append
    add(f"""# R12-C1 | Multi-API execution-equivalence coding on DEV120

**{sum(g)}/7 gates pass. Overall {verdict(all(g))}.** The operating point is 32 bytes per packet, an 8-bit protected trailer and two erasures. This is a DEV comparison of these specific implementations. The rate was chosen after earlier filesystem exploration. No confirmation data were accessed.

All contrasts below use percentage points with simultaneous 95% bounds in brackets. The thresholds and population follow the [revised review](../../rounds/R12/reviews/R12_adversarial_review.md#15-mandatory-replacement-protocol--c1-g1-through-c1-g7).

| Gate | Verdict | Decisive measurement |
|---|---|---|
| C1-G1 Fidelity and coverage | PASS | 120/120 sessions, 702/702 calls, eight APIs, two independent cold processes, all canonical bytes equal |
| C1-G2 Resource and coding validity | PASS | 0 excess bits, {sum(w['gf_checks'] for w in runs):,} protected block/mask checks including no loss. B0 and B1 each recover 524/524 R9 and 2,625/2,625 full-trace eligible masks |
| C1-G3 Execution information | {verdict(g3)} | Double loss E {pp(gate3['E',2])}, C_exec {pp(gate3['C_exec',2])}. Single E {pp(gate3['E',1])}, C_exec {pp(gate3['C_exec',1])} |
| C1-G4 Structured hierarchy | {verdict(g4)} | C_exec minus E {pp(hierarchy[32])}. Adjacent 24 and 48 B estimates {100*hierarchy[24][0]:+.3f}, {100*hierarchy[48][0]:+.3f} |
| C1-G5 Delta and hybrid | {verdict(g5)} | C_exec minus D {pp(delta['D'])}, minus H {pp(delta['H'])} |
| C1-G6 State synchronization | {verdict(g6)} | At 5% mismatch {pp([stale5[k] for k in ('mean','lo95','hi95')])}. First adverse crossing {fmt(cross[0])}, percentile lower bound {fmt(q025)} |
| C1-G7 Bounded compute and robustness | {verdict(g7)} | C_exec retains {gain['retained']*100:.2f}% of exhaustive gain. Outside FS {pp([off[k] for k in ('gain','lo95','hi95')])}. Worst leave-out {worst['subset'][8:]} {worst['gain']*100:+.3f} |

G3 requires both encoders to clear +5 with lower bound above +2 for doubles and +2 with lower bound above zero for singles. G4 requires +2, a positive lower bound and a positive adjacent estimate. G5 requires +3 and positive lower bounds against both controls. G6 requires +2 and a positive lower bound at 5%, plus a crossing lower bound above 5% or positive advantage throughout. G7 requires at least 80% gain retention, a positive non-FS lower bound and positive estimates in all eight omissions. The robustness comparator is the strongest classical arm or grouped policy. The CSV also gives C_exec versus E.

## Operating points

Success rates are percentages averaged within each of 115 clusters. The strict columns require all intermediate returns as well as terminal state. D transmits those returns explicitly in the strict task. Installing a patch cannot perform authorized external actions. If actual replay is mandatory, D is ineligible and H's patch path cannot be credited.

| Arm | Single | Double | Strict single | Strict double | 32 B overflows /120 | Source bytes, median / total |
|---|---:|---:|---:|---:|---:|---:|""")
    grid = {(x["regime"],x["B"],x["erasures"],x["arm"]): x for x in rates if x["bits"]==8}
    def at(a, B=32, e=2, regime="final"):
        return grid[regime,B,e,a]
    for a in ARMS + ["blind_cv", "classical_cv"]:
        x = at(a)
        scores = [100*at(a,32,e,r)["mean"] for r in ("final", "all_returns") for e in (1,2)]
        add(f"| {a} | " + " | ".join(f"{v:.3f}" for v in scores) +
            f" | {x['overflows']} | {x['source_median']:g} / {x['source_sum']} |")
    add("""
The following cells give double-erasure success (%) and aggregate packet bytes, including reserved failed slots. Add 960 protected bits per column and rate. The replay audit gives the exact per-session source sizes, packet lengths and modes for both tasks. The rate CSV includes the 4-bit results, single losses, raw mask totals and the separate 117-session length ≥3 analysis.

| B | B5 | D | H | E | C_exec |
|---:|---:|---:|---:|---:|---:|""")
    for B in RATES:
        add(f"| {B} | " + " | ".join(f"{at(a,B)['mean']*100:.3f} / {at(a,B)['wire_bytes']}" for a in ARMS[5:])+" |")
    nd = sum(w['sizes'][False,'D'] < w['sizes'][False,'B5'] for w in runs)
    tie = sum(w['sizes'][False,'D'] == w['sizes'][False,'B5'] for w in runs)
    pruned = sum(L[i]-x["active"] for i, x in enumerate(runs))
    add(f"""
The final-return patch was shorter than B5 in {nd} sessions, tied in {tie} and longer in {120-nd-tie}. Greedy equivalence checks removed {pruned} calls before minimum-size packing. At 512 B, B0 and B1 each recover 702/702 single and 1,929/1,932 double masks. Both lose every two-call double erasure. The separate R9 check uses only filesystem calls in order, with at least three such calls per session (27 clusters). It recovers {r9[0]}/145 singles and {r9[1]}/379 doubles.

### Where the differences came from

At 32 B with two losses, just two sessions separate C_exec from E. Both invoke TravelAPI. In `multi_turn_base_150`, pruning three calls down to one reduced the source from 44 to 14 bytes. In `multi_turn_base_163`, two active calls reduced 37 to 31 bytes. With one header byte and three packets, **31 bytes is exactly the two-loss source limit**. H also succeeds on the second example by selecting the patch. Its other loss relative to C_exec is `multi_turn_base_22`, where the selector takes a 124-byte syntax source to 125 bytes, one above the four-shard threshold. This explains why removing TravelAPI erases the margin over the strongest classical arm.

At the primary rate, changing 8 trailer bits to 4 left the double-loss means unchanged. B5, E and C_exec also coincide under strict all-return scoring. The observed primary increment is attributable to pruning on these traces. The largest numerical advantages appear at tight secondary budgets. By 64 bytes B5, H, E and C_exec tie. These secondary results cannot rescue a failed primary gate.

### Failure inspection

| Session | L | B5 / D / H / E / C_exec source bytes | C_exec 32 B mode | Double success (%) |
|---|---:|---|---|---:|""")
    for i, w in enumerate(runs):
        x = w["result"][False, "C_exec",32,8][1]
        if x < 1:
            sizes = " / ".join(str(w['sizes'][False,a]) for a in ARMS[5:])
            add(f"| {rows[i]['id']} | {L[i]} | {sizes} | {w['wires'][False,'C_exec',32][1]} | {100*x:.3f} |")
    add("""
A gfK block needs K surviving packets for guaranteed recovery. A second loss on a one-parity block may leave only a prefix, or no decodable call. A partsK block can preserve independent calls. Unsupported repairs, syntax or patch errors, timeout, total loss and overflow score zero. Equal scores can result from the same fully recoverable block regardless of trailer. This experiment establishes no random-hash superiority.

## Coverage and robustness

Invocation sets overlap. Leave-one-API-out removes all sessions invoking the indicated API and recomputes means inside surviving clusters. The last column gives C_exec minus the best classical comparator in percentage points.

| API | Listed | Invoking | Clusters | Calls | C_exec (%) | Omission gain |
|---|---:|---:|---:|---:|---:|---:|""")
    for x, y in zip(ab[:16:2], ab[1:16:2]):
        add(f"| {x['subset']} | {x['listed']} | {x['sessions']} | {x['clusters']} | {x['calls']} | {x['C_exec']*100:.2f} | {100*y['gain']:+.3f} |")
    add(f"""
MathAPI contributes eight invoking clusters. Its nine calls do not support a universal API claim. The 89 non-filesystem sessions cover {off['clusters']} clusters.

## State mismatch

One deterministic change per session, in priority order, edits a file or adds a note, credits 10 to a trading balance, adds 0.25 fuel units or increases a travel budget by 25. Counts are {dict(Counter(w['field'] for w in runs))}. State hashes use the leading 0, 8, 16 or 32 SHA-256 bits of canonical configuration, repeated and charged in **every** packet. Detection causes failure with no feedback or free resynchronization. Undetected mismatches use the actual altered receiver and are compared against the original outcome.

The execution policy selects E or C_exec and a sync length per outer fold at 5% mismatch, then freezes them. The comparator is the upper envelope of all 32 classical arm/sync combinations and a separately fitted classical policy. Both policies' fold choices are in the stale CSV. The paired difference against each fixed competitor is affine in mismatch probability. First adverse crossing is the earliest zero against any competitor, including zero for a nonpositive start and infinity for sustained positivity. Its paired 95% percentile interval is [{fmt(q025)}, {fmt(q975)}]. There were {np.isinf(cross[1:]).sum():,} no-crossing draws out of 19,999.

| Mismatch | Advantage (pp) |
|---:|---:|""")
    for x in sync:
        add(f"| {x['delta']:.2f} | {pp([x[k] for k in ('mean','lo95','hi95')])} |")
    add("""
## Protocol and audit

- Python 3.10 CPU run with GPU visibility empty and at most seven workers plus the parent. The first executable guard rejects all specified holdout path markers on open. The script verifies the DEV SHA-256 and R9 session IDs, all source and license bytes in the pinned manifest, and the commit `c15b2a151662cac9839c96d7dfb1493b5329c975`. It imports the eight classes and long_context from checked source. Each replay deep-copies the declared scenario, initializes listed but absent classes from empty configurations and skips scenario loading for MathAPI. Calls use literal AST arguments bound by signature. Returned objects are snapshotted immediately, so later mutations cannot rewrite history.
- Canonical UTF-8 JSON sorts keys, includes actual instance fields, vehicle forces, the file tree and working path, and omits circular parent pointers, descriptions, private PRNG machinery and wall-clock file timestamps. The primary observable is the final call's return. The strict task includes every returned value in order. This is a terminal snapshot comparison, with no claim of identical future random streams. A preliminary sweep exposed a mutable TwitterAPI default list leaking between repairs. The retained run isolates mutable defaults per program, preserving within-program aliases. Both worker replays are checked against independent cold processes. An earlier engineering sweep also motivated prefix decoding. Those runs are excluded from inference.
- The common block channel supplies ordered slots with holes, hence L and positions, and one protected tag per realization. No feedback or sender-side loss knowledge. The receiver gets surviving bytes, the trailer, its local configuration, fixed protocol and public fold book. Hash seeds denote separate channel trials. Each trial pays 4 or 8 bits once. Missing support, invalid or oversized frames always fail. Encoded overflow is represented by L reserved invalid slots charged at the full ceiling. All funded payloads were checked for exact no-loss outcomes.
- B0 repeats raw or zlib-9 compact JSON with a mode byte and two-byte length. GF packets use a one-byte header containing K and zero padding length in nibbles. Received shard size and padding recover the exact byte count. The inner byte identifies raw JSON, typed syntax, state-indexed syntax or a patch and its compression mode. Systematic GF(256) uses polynomial 0x11d, XOR and a second row of distinct nonzero multipliers. The encoder tries two parity packets then one where possible. B1 uses B0's source without its repetition length. B2 uses schema opcodes, argument bitmaps, varints, lexical reuse, repeated-value and numeric differences. B3 selects the smallest B1/B2 source including frequency-ordered out-of-fold zlib dictionary variants, with a reserved zero repeat header when it fits. B4 also tries omission of exact defaults and stable grouping of independent API instances before the last call. Strict mode preserves order.
- B5 adds a canonical initial-configuration zlib dictionary and deterministic symbol references. D uses immutable preorder indices, sparse replacements, inserts, deletions, list appends and old-object references. Copy plus deletion represents a move. It compresses the patch and required returns together. H chooses the shorter B5 or D source with a one-byte selector. B0–B5 use CRC-8 (polynomial 0x07, truncated at 4 bits) on typed syntax. D checks a CRC on the reconstructed outcome. The encoder does not supply the reference for scoring to the receiver.
- B4/B5 and both execution arms can send independently typed calls split into subblocks with a one-byte mode/K field, first call index and offset (one byte each), plus H's selector if applicable. One parity shard protects both offsets and contents when feasible. At equal one-loss protection this format takes priority over monolithic compression. If a GF block is underdetermined, complete calls before a gap can seed repair. B4 ranks by public schema and surviving syntax, checks CRC and executes the first match. B5, E and C_exec share the same state-aware base. E uses 16 keyed one-byte BLAKE2s outputs with keys 0 through 15. C_exec tries reverse-order removal of nonterminal calls only after exact replay equivalence and uses a folded changed-API bitmap plus an outcome CRC fragment with half the bits each. In the strict regime it disables pruning. No arm receives the lost calls or a hidden repair list.
- Five folds use sorted configuration hashes modulo five. For test fold f, dictionary training excludes f. Policy scores come from fold f+1 modulo five, whose own dictionary excludes both folds. Selection maximizes calibration cluster mean at each registered setting, breaking ties by arm order then smaller sync width. Fixed shortest-source choices use actual coded lengths. The benchmark reports all arms and held-out selections. Gate comparisons take the maximum over individual competitors and the relevant fitted policy, using minima of simultaneous pairwise contrast endpoints.
""")
    add(f"""The bootstrap uses 19,999 multinomial cluster-count draws, NumPy seed 121201. It averages the 16 E realizations and all masks inside each session, then sessions inside cluster. The same cluster counts are used across methods and subsets, renormalized over included clusters. Fixed marginal bootstrap standard errors studentize centered deviations. The simultaneous 95% max-|t| critical value is {ci.q:.6f} over {len(intervals)} superiority contrasts, with zero-variance contrasts held fixed. The separate descriptive family has critical value {ri.q:.6f} over {len(ri.stats)} rate means and uses the same draws. Fitted policies remain frozen during resampling. CSV rates and differences are fractions.

## Search and resource limits

The public single-hole vocabulary ranks unique survivors, zero-required-argument methods, then schema templates filled from public constants, surviving strings and local symbols. Its finite support ends at 320 distinct calls. Multiple holes use repeated calls then tuples of increasing total rank. Operational search executes at most 256 candidate programs per frame with the same two-second deadline. The 16 tags share one ordered candidate bank. Identical decoded blocks and repair banks can be memoized within one receiver context. The independent single-loss diagnostic uses every session fitting one typed call plus a two-byte length in each 32-byte slot. Only this offline reference enumerates the entire one-hole vocabulary. Gain uses the first executable untagged proposal as reference. This does not measure exhaustive search over arbitrary programs or double losses.

| Diagnostic | Sessions / clusters / masks | Untagged (%) | 256 (%) | Full (%) | Retention |
|---|---|---:|---:|---:|---:|""")
    for x in ab[17:20]:
        retention = x['retained']
        label = f"{100*retention:.2f}%" if retention != "undefined" else "no positive gain"
        add(f"| {x['subset']} | {x['sessions']} / {x['clusters']} / {x['frames']} | {100*x['prior']:.2f} | {100*x['bounded']:.2f} | {100*x['exhaustive']:.2f} | {label} |")
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    worker_peak = max(w['rss'] for w in runs+cal)
    errors = sum((w["failures"] for w in runs), Counter())
    add(f"""
The compute CSV gives median, p95 and maximum encoder/decoder time, candidate generation, attempts and execution counts. Encoder timing includes source preparation and packing. Decoder timing uses uncached funded frames at 32 B and 8 bits, with B0 measured at 512 B because it overflows every primary frame. Both loss counts are pooled. Search-only generation columns isolate the rare repair frames. Times are wall milliseconds and vary by run. Peak RSS was {worker_peak/1024:.1f} MiB for the largest worker and {rss/1024:.1f} MiB for the parent, giving a conservative summed upper bound of {(rss+7*worker_peak)/1024:.1f} MiB. Evaluation and calibration took {d['elapsed']:.2f} seconds through the worker stage. Including inference and CSV writing took {clock()-START:.2f} seconds to this point.

There were {sum(v for (k, wrong), v in errors.items() if wrong)} caught decoder errors with stale state, including wrong compression dictionaries, {sum(v for (k, wrong), v in errors.items() if not wrong)} under matched state, and {sum(v for (k, wrong), v in errors.items() if k=='Deadline')} deadline exceptions. All score zero. A tag or sync match never substitutes for exact evaluator comparison.

Run `run_r12_c1.py` with the specified frozen interpreter from this directory. The five required CSVs are supplemented by simultaneous_contrasts.csv and session_scores.csv for reaggregation and independent stale-state checks. Only the two cold replay rows per session repeat byte counts. Program text and state values are excluded from outputs.
""")
    Path("REPORT.md").write_text("\n".join(out))


def main():
    global START
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    START = clock()
    signal.alarm(1190)
    rows = data()
    groups, cold_result = inventory(rows)
    ids, runs, cal = experiment(rows, groups)
    summary(rows, groups, cold_result, ids, runs, cal, clock()-START)
    signal.alarm(0)
    print(f"Completed in {clock()-START:.2f}s", flush=True)


if __name__ == "__main__":
    main()
