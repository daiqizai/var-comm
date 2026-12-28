"""Fail closed before the first evaluation score. Canonical, portable array index."""
import binascii
import hashlib
import inspect
import json
import zlib
import base64
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from edf_features import ROOT
from models import W, CFG
from wire import HEADER, decode, encode, packet, tx_stream, decode_local

OUT = ROOT/'results'


def write_json(name, content):
    blob = json.dumps(content, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
    assert len(blob.encode()) < 1399999
    (OUT/name).write_text(blob+'\n')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def source_hash():
    files = sorted((ROOT/'scripts').glob('*.py'))+[ROOT/'configs/protocol.json']
    hashes = {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in files}
    return dict(files=hashes, sha256=digest(json.dumps(hashes, sort_keys=True).encode()))


def freeze(b):
    arrays, data = {}, bytearray()
    def visit(obj, key):
        if isinstance(obj, dict):
            return {k: visit(obj[k], key+'/'+k) for k in sorted(obj)}
        if isinstance(obj, np.ndarray):
            a = np.ascontiguousarray(obj, dtype='<f8')
            assert np.isfinite(a).all()
            raw = a.tobytes()
            arrays[key] = dict(shape=list(a.shape), offset=len(data), bytes=len(raw),
                               sha256=digest(raw))
            data.extend(raw)
            return {'array': key}
        return obj
    tree = visit(b, '')
    index = dict(parameters=arrays, tree=tree, dtype='<f8', arrays_sha256=digest(data))
    index['sha256'] = digest(json.dumps(index, sort_keys=True).encode())
    return index, bytes(data)


def restore(index, raw):
    check = index.copy()
    assert check.pop('sha256') == digest(json.dumps(check, sort_keys=True).encode())
    assert digest(raw) == index['arrays_sha256']
    def visit(obj):
        if isinstance(obj, dict) and 'array' in obj:
            a = index['parameters'][obj['array']]
            x = raw[a['offset']:a['offset']+a['bytes']]
            assert digest(x) == a['sha256']
            return np.frombuffer(x, '<f8').reshape(a['shape'])
        if isinstance(obj, dict):
            return {k: visit(v) for k, v in obj.items()}
        return obj
    return visit(index['tree'])


def reload_model():
    index = json.loads((OUT/'frozen_params_sha256.json').read_text())
    parts = index.pop('chunks')
    encoded = ''.join(json.loads((OUT/p).read_text())['zlib_base64'] for p in parts)
    return restore(index, zlib.decompress(base64.b64decode(encoded)))


def persist(b):
    index, raw = freeze(b)
    encoded = base64.b64encode(zlib.compress(raw, 9)).decode()
    parts = []
    for i in range(0, len(encoded), 1250000):
        name = f'frozen_arrays_{len(parts)}.json'
        write_json(name, {'zlib_base64': encoded[i:i+1250000]})
        parts.append(name)
    write_json('frozen_params_sha256.json', dict(index, chunks=parts))
    frozen = reload_model()
    assert freeze(frozen)[0] == index
    return frozen, index['sha256']


def alignment(data):
    counts = {}
    for part, people in data.items():
        counts[part] = []
        for r in people:
            assert r['sleep'] >= 80
            n = sum(len(range(16, len(y)-7, 8)) for _, _, y in r['segments'])
            assert n > 0
            counts[part].append(dict(subject_id=r['id'], non_wake=r['sleep'],
                                     valid=r['valid'], starts=n))
    return counts


def causal_view(e, t, h):
    # Copy so the receiver cannot follow an ndarray base pointer into the future.
    return e[:t+h+1].copy()


def gates(b, record, all_bits=True):
    assert __debug__ and HEADER.size == 8 and HEADER.format == CFG['header']
    assert binascii.crc_hqx(b'123456789', 0xffff) == 0x29b1
    assert list(inspect.signature(decode).parameters) == [
        'packet_bytes', 'eog_causal_slice', 'frozen_bundle']
    for s, law in CFG['channels'].items():
        assert sum(t*p for t, p in law) == 4 and np.isclose(W[s].sum(), 1)
    assert np.allclose(b['duration'].sum(1), 1)
    x, e, _ = max(record['segments'], key=lambda v: len(v[0]))
    tx = tx_stream(x, b)
    bits, checks = 0, 0
    for mode, a in b['modes'].items():
        t = 16+8*(int(mode.split('-')[1]) % ((len(e)-25)//8))
        raw = encode(tx, t, mode, b)
        assert type(raw) is bytes and len(raw) == a['size']
        if all_bits:
            for bit in range(8*len(raw)):
                broken = bytearray(raw)
                broken[bit//8] ^= 1 << (bit % 8)
                try:
                    decode(bytes(broken), causal_view(e, t, 0), b)
                except ValueError as exc:
                    assert str(exc) == 'CRC16'
                    bits += 1
                else:
                    raise AssertionError('undetected bit error')
        for h in range(8):
            altered = e.copy()
            altered[t+h+1:] = 1e6
            for fn in (lambda u: decode(raw, u, b), lambda u: decode_local(u, b)):
                p, z = fn(causal_view(e, t, h))
                pp, zz = fn(causal_view(altered, t, h))
                assert p.shape == (5,) and z.shape == (10,) and np.isfinite(z).all()
                assert np.isclose(p.sum(), 1) and p.min() >= 0
                assert p.tobytes() == pp.tobytes() and z.tobytes() == zz.tobytes()
                checks += 1
    # CRC also covers zero padding.
    assert packet(16, 1, b'x', 24)[9:] == bytes(15)
    return dict(crc16_rejections=bits, crc16_fraction=1.0 if bits else None,
                no_lookahead_checks=checks, max_abs_delta=0.0, pure_bytes=True)


def check_process():
    return freeze(reload_model())[0]['sha256']


def verify_processes(expected):
    with ProcessPoolExecutor(2) as pool:
        assert list(pool.map(check_process_wrapper, range(2))) == [expected]*2


def check_process_wrapper(_):
    return check_process()
