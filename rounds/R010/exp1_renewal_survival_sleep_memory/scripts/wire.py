"""Fixed layouts. The receiver never sees a transmitter feature object."""
import binascii
import struct

import numpy as np

from models import (AR, CSI, FAST, FIX, HF, HS, J, MARK, MIX, R, SLOW, TABLE, CFG,
                    coefficients, linear, normalize, quantize, standard, tx_state)

HEADER = struct.Struct('<HBBHH')


def packet(seq, mode, payload, size):
    if not isinstance(payload, bytes) or size not in (24, 64) or len(payload) > size-8:
        raise ValueError('budget')
    body = payload.ljust(size-8, b'\0')
    prefix = HEADER.pack(seq, mode, 0, len(body), 0)[:6]
    return prefix + struct.pack('<H', binascii.crc_hqx(prefix+body, 0xffff)) + body


def unpack(raw):
    if type(raw) is not bytes or len(raw) not in (24, 64):
        raise TypeError('one fixed-length byte packet required')
    seq, mode, frag, n, crc = HEADER.unpack_from(raw)
    if binascii.crc_hqx(raw[:6]+raw[8:], 0xffff) != crc:
        raise ValueError('CRC16')
    if frag or n != len(raw)-8:
        raise ValueError('layout')
    return seq, str(mode), raw[8:]


def candidates(size):
    # One mode ID identifies the complete frozen parsing and fusion rule.
    out = {}
    for m in [FAST, SLOW, AR, MARK, HF, HS, TABLE, FIX, CSI]:
        for hint in ([R, J] if m in [HS, CSI] else [MIX]):
            group = str(size)+m+hint
            choices = []
            length = {FAST: 5, SLOW: 5, AR: 0, MARK: 25 if size == 64 else 13,
                      TABLE: 40 if size == 64 else 8}.get(m, CFG['path_rank'][str(size)])
            sizes = CFG['hsmm_summary_bytes'][str(size)] if m in (HS, HF) else [length]
            for n in sizes:
                remaining = size-8-n
                adaptive = m in [HS, HF, CSI, FIX] and remaining
                for frac in (CFG['fast_fractions'] if adaptive else [int(m != SLOW)]):
                    f = round(frac*remaining)
                    s = remaining-f
                    full = m in [AR, MARK, TABLE]
                    for power in ([1.] if m == AR else CFG['eog_powers']):
                        choices.append(dict(method=m, hint=hint, size=size, n=n,
                                            full=full, fast=f, slow=s, power=power,
                                            reg=f'{int(m == AR)}-{int(full)}-{f}-{s}'))
            out[group] = choices
    return out


def probability(v):
    return normalize(np.exp(v-v.max(axis=-1, keepdims=True)))


def tx_stream(x, b):
    tx = tx_state(x, b)
    tx['codes'] = {k: quantize(v) for k, v in coefficients(tx, b).items()}
    tx['slowP'] = probability(linear(tx['slowX'], b['slow']))
    table = np.stack([probability(linear(tx['predictors'], a)) for a in b['table']], 1)
    tx['marginal'] = table
    simplex = b['simplex']
    tx['vq'] = (2*table@simplex.T-(simplex**2).sum(1)).argmax(2).astype('u1')
    for k, params in b['paths'].items():
        tx[k] = probability(linear(tx['predictors'], params['gate']))
    return tx


def unit(v, maximum=255):
    return np.rint(v.clip(0, 1)*maximum).astype('u1')


def nibbles(v):
    d = unit(v, 15)
    return ((d[::2] << 4) | d[1::2]).tobytes()


def expand(raw):
    d = np.frombuffer(raw, 'u1')
    return np.column_stack((d >> 4, d & 15)).ravel()/15.


def encode(tx, t, mode, b):
    a = b['modes'][str(mode)]
    m, n, size = a['method'], a['n'], a['size']
    if m in (HS, HF):
        v = tx['summary'][t].copy()
        v[:5] = np.sqrt(v[:5])
        v[5:10] = np.log1p(v[5:10])/np.log(385)
        v[15] = np.log1p(v[15])/np.log(385)
        prefix = n-8 if n != 16 else 0
        data = (unit(v).tobytes() if n == 16 else
                unit(v[:prefix*2]).tobytes()+nibbles(v[prefix*2:]))
    elif m == MARK:
        v = np.sqrt(tx['pair'][t])
        data = unit(v).tobytes() if n == 25 else nibbles(np.append(v, 0))
    elif m == TABLE:
        data = (unit(np.sqrt(tx['marginal'][t])).tobytes() if size == 64
                else tx['vq'][t].tobytes())
    elif m == AR:
        data = b''
    else:
        key = {FAST: 'instant', SLOW: 'slowP'}.get(m, str(size)+a['hint'])
        data = unit(np.sqrt(tx[key][t])).tobytes()
    assert len(data) == n
    code = tx['codes']
    data += code['full' if a['full'] else 'fast'][t, :a['fast']].tobytes()
    data += code['slow'][t, :a['slow']].tobytes()
    assert len(data) == size-8
    return packet(t, int(mode.split('-')[1]), data, size)


def hsmm(raw, likelihood, b):
    n = len(raw)
    if n == 16:
        v = np.frombuffer(raw, 'u1')/255.
    else:
        p = 2*(n-8)
        v = np.concatenate((np.frombuffer(raw[:p], 'u1')/255., expand(raw[p:])))
    mass = normalize(v[:5]**2+1e-9)
    # Approximate the compressed initial dwell distribution by three support points.
    # Track new entries separately at each exact age, without truncating hazards.
    mu = np.expm1(v[5:10]*np.log(385))
    sd = np.expm1(v[15]*np.log(385))
    ages = np.rint(mu[:, None]+np.array([-sd, 0, sd])).astype(int).clip(0, 383)
    state = np.zeros((5, 10))
    state[:, :3] = mass[:, None]*np.array([.25, .5, .25])
    for h, obs in enumerate(likelihood):
        state *= obs[:, None]
        state /= state.sum()
        if h == len(likelihood)-1:
            break
        risk = (v[10:15, None] if h == 0 else
                np.take_along_axis(b['hazard'], (ages+h).clip(0, 383), axis=1))
        departing = np.empty_like(state)
        departing[:, :3] = state[:, :3]*risk
        departing[:, 3:] = state[:, 3:]*b['hazard'][:, :7]
        state -= departing
        state[:, 4:] = state[:, 3:-1].copy()
        state[:, 3] = departing.sum(1)@b['jump']
    return state.sum(1)


def eye_context(e, b):
    u = standard(e[-16:], b['eog'])
    return u, np.concatenate((u[-1], u[-4:].mean(0), u.mean(0)))


def decode_local(eog_causal_slice, frozen_bundle):
    _, v = eye_context(eog_causal_slice, frozen_bundle)
    return probability(linear(v, frozen_bundle['local'])), linear(v, frozen_bundle['local_z'])


def decode(packet_bytes: bytes, eog_causal_slice: np.ndarray, frozen_bundle: dict):
    seq, mode, body = unpack(packet_bytes)
    b = frozen_bundle
    a = b['modes'][str(len(packet_bytes))+'-'+mode]
    m, n = a['method'], a['n']
    h = len(eog_causal_slice)-1-seq
    if not 0 <= h < 8 or len(body) != a['size']-8 or seq < 16:
        raise ValueError('age or size')
    u, context = eye_context(eog_causal_slice, b)
    code = np.frombuffer(body[n:], 'i1')/32.
    design = np.concatenate((code, context))
    reg = b['regression'][a['reg']]
    z = linear(design, reg['z'][h])
    if m == AR:
        return probability(linear(design, reg['stage'][h])), z
    likelihood = (probability(linear(u[-h-1:], b['eye']))/b['prior'])**a['power']
    raw = body[:n]
    prior = np.frombuffer(raw, 'u1')/255.
    if m in (HS, HF):
        p = hsmm(raw, likelihood, b)
    elif m == MARK:
        pair = ((prior if n == 25 else expand(raw)[:25])**2).reshape(5, 5)
        for i, obs in enumerate(likelihood):
            if i:
                pair = (pair[:, :, None]*b['markov']).sum(0)
            pair *= obs
            pair /= pair.sum()
        p = pair.sum(0)
    elif m == TABLE:
        q = prior.reshape(8, 5)[h]**2 if n == 40 else b['simplex'][raw[h]]
        p = normalize((q+1e-4)*likelihood[-1])
    elif m in (FAST, SLOW):
        p = prior**2
        for i, obs in enumerate(likelihood):
            p = normalize((p if i == 0 else p@b['transition'])*obs)
    else:
        path = b['paths'][str(a['size'])+a['hint']]
        q = normalize(prior**2)
        posterior = normalize(q*np.einsum('khc,hc->kh', path['prob'][:, :h+1], likelihood).prod(1))
        p = posterior@path['prob'][:, h]
        z += ((posterior-q)@path['center'][:, h])*b['eeg']['sd'][:10]
    return p, z
