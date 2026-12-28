"""Only in-band layout selection. RX sees neither references nor TX features."""
from binascii import crc_hqx
from bisect import bisect_right
import struct

import numpy as np

HEADER = struct.Struct("<HBBHH")
ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ'"
OPT = 'Classical_CalOptSplit_144B'
DIRECT = 'AcousticSummary_DirectMatch_0B'
METHODS = {
    'CanonicalOrder_F0_0B': ('f0', 0),
    'CanonicalOrder_VTL_0B': ('vtl', 0),
    'CanonicalOrder_LearnedScalar_0B': ('scalar', 0),
    DIRECT: ('direct', 0),
    'Classical_F0Diff_2B': ('pitch', 2),
    'Classical_F0_MFCC_4B': ('mix', 4),
    'Classical_MFCC8_8B': ('mfcc', 8),
    **{f'Classical_PCALDA_{k}B': ('lda', k) for k in (2, 4, 8, 16, 32)},
    **{f'Learned_ContrastiveBinding_{k}B': ('net', k) for k in (0, 2, 4, 8, 16, 32)},
}
CANONICAL = ('f0', 'vtl', 'scalar')
CLASSICAL = [name for name, (kind, _) in METHODS.items() if kind != 'net']
LEARNED = [name for name in METHODS if name not in CLASSICAL]


def layout(name, a=32, weight=0., optimized=False):
    kind, k = METHODS[name]
    assert 0 <= a <= 134-k
    return dict(method=name, kind=kind, mode=1+list(METHODS).index(name) if not optimized else 19,
                acoustic=a, k=k, content=134-a-k, weight=float(weight))


def receiver(model, spec):
    return {**{k: model[k] for k in ('vocab', 'mel_center', 'basis', 'mel_sd', 'metric')},
            'planes': np.asarray(model['planes']),
            'spec': spec}


def encode_words(words, index):
    bits, ends = '', []
    for w in words:
        rank = index.get(w, 0)
        if rank == 0:
            bits += '0000000' + ''.join(f'{ALPHABET.index(c)+1:05b}' for c in w) + '00000'
        elif rank <= 126:
            bits += f'{rank:07b}'
        else:
            bits += '1111111' + f'{rank:011b}'
        ends.append(len(bits))
    return bits, ends


def pack_words(slots, budget):
    lens = [s['words'][1] for s in slots]
    counts = [bisect_right(ends, (budget//2)*8) for ends in lens]
    used = [(ends[n-1]+7)//8 if n else 0 for ends, n in zip(lens, counts)]
    while True:
        for j in sorted(range(2), key=used.__getitem__):
            n = counts[j]
            if n < len(lens[j]) and (lens[j][n]+7)//8 + used[1-j] <= budget:
                used[j] = (lens[j][n]+7)//8
                counts[j] += 1
                break
        else:
            break
    chunks = []
    for s, n, size in zip(slots, counts, used):
        bits, ends = s['words']
        chunks.append(int(bits[:ends[n-1]].ljust(size*8, '0'), 2).to_bytes(size, 'big') if n else b'')
    return bytes(used), b''.join(chunks).ljust(budget, b'\0')


def read_words(raw, vocab):
    if not raw:
        return ()
    bits = f"{int.from_bytes(raw, 'big'):0{8*len(raw)}b}"
    words, i = [], 0
    while len(bits)-i >= 7:
        rank = int(bits[i:i+7], 2)
        i += 7
        if rank == 127:
            rank = int(bits[i:i+11], 2)
            i += 11
            if not 127 <= rank <= len(vocab):
                raise ValueError('dictionary index')
        if rank:
            w = vocab[rank-1]
        else:
            if i == len(bits):  # seven padding bits
                break
            w = ''
            while True:
                if i+5 > len(bits):
                    raise ValueError('truncated literal')
                c = int(bits[i:i+5], 2)
                i += 5
                if not c:
                    break
                w += ALPHABET[c-1]
            if not w:
                raise ValueError('empty word')
        words.append(w)
    return tuple(words)


def prepare_tx(data, model):
    from models import transform
    x, z, y, acoustic = transform(data, model)
    index = {w: i+1 for i, w in enumerate(model['vocab'])}
    j, plane = np.array(model['planes']).T
    q = np.floor((acoustic/8+.5).clip(0, 1-2.**-20)*2**20).astype(int)
    streams = np.packbits((q[:, j] >> (19-plane)) & 1, axis=1)
    return {uid: dict(words=encode_words(words, index), mel=streams[i].tobytes(),
                      f0=x[i, 0], vtl=x[i, 8], scalar=z[i, :12] @ model['order'],
                      pitch=x[i, :2], mix=x[i, [0, 15, 16, 17]], mfcc=x[i, 15:23],
                      lda=z[i], net=y[i])
            for i, (uid, (_, _, words)) in enumerate(data.items())}


def signature(slots, kind, k):
    if k == 0:
        return b''
    nibble = kind in ('lda', 'net') and k < 32
    n = k*2 if nibble else k
    d = slots[0][kind][:n] - slots[1][kind][:n]
    # Symmetric mid-tread quantizer. Swapping slots negates the decoded signature.
    limit = 7 if nibble else 127
    q = (np.rint(d * (limit/4)).clip(-limit, limit) + limit).astype('uint8')
    return ((q[::2] << 4) | q[1::2]).tobytes() if nibble else q.tobytes()


def packet(seq, mode, payload):
    if len(payload) != 136:
        raise ValueError('wrong payload')
    head = HEADER.pack(seq, mode, 0, 136, 0)[:6]
    return head + struct.pack('<H', crc_hqx(head+payload, 0xffff)) + payload


def transmit(local, spec, seq, swap=False, before_sort=False):
    kind, a, k = spec['kind'], spec['acoustic'], spec['k']
    signal = local[::-1] if before_sort else local
    flip = False
    if kind in CANONICAL:
        flip = signal[0][kind] > signal[1][kind]
    elif kind == 'net' and k == 0:
        flip = signal[0]['net'][0] > signal[1]['net'][0]
    text = local[::-1] if flip else local
    signal = signal[::-1] if flip else signal
    if swap:
        signal = signal[::-1]
    lengths, words = pack_words(text, spec['content'])
    if before_sort and (kind in CANONICAL or (kind == 'net' and not k)):
        # Preserve the two clean compressed streams exactly, including an odd spare byte.
        key = (lambda slot: slot['net'][0]) if kind == 'net' else (lambda slot: slot[kind])
        clean_flip = key(local[0]) > key(local[1])
        if clean_flip != flip:
            old, body = pack_words(text[::-1], spec['content'])
            lengths = old[::-1]
            words = body[old[0]:sum(old)] + body[:old[0]] + body[sum(old):]
    mel = signal[0]['mel'][:(a+1)//2] + signal[1]['mel'][:a//2]
    body = lengths + mel + signature(signal, kind, k) + words
    # flip is used only by the independent construction of the scoring reference.
    return packet(seq, spec['mode'], body), int(flip)


def verify(pkt):
    if type(pkt) is not bytes or len(pkt) != 144:
        raise ValueError('packet size/type')
    seq, mode, frag, plen, checksum = HEADER.unpack_from(pkt)
    if checksum != crc_hqx(pkt[:6]+pkt[8:], 0xffff):
        raise ValueError('CRC16')
    if frag or plen != 136:
        raise ValueError('header')
    return seq, mode


def reconstruct(raw, b):
    bits = np.unpackbits(np.frombuffer(raw, dtype='uint8'))
    j, plane = np.asarray(b['planes'], dtype=int).reshape(-1, 2)[:len(bits)].T
    c = np.bincount(j, weights=(2.*bits-1.)*np.exp2(1.-plane), minlength=48)
    return b['mel_center'] + b['basis'] @ (b['mel_sd']*c), c


def unpack(pkt, b):
    seq, mode = verify(pkt)
    s = b['spec']
    if mode != s['mode']:
        raise ValueError('mode')
    a, k = s['acoustic'], s['k']
    l0, l1 = pkt[8:10]
    offset = 10+a+k
    if l0+l1 > s['content'] or any(pkt[offset+l0+l1:]):
        raise ValueError('slot lengths/padding')
    words = (read_words(pkt[offset:offset+l0], b['vocab']),
             read_words(pkt[offset+l0:offset+l0+l1], b['vocab']))
    mid = 10+(a+1)//2
    mel, c = zip(reconstruct(pkt[10:mid], b), reconstruct(pkt[mid:10+a], b))
    q = np.frombuffer(pkt[10+a:offset], dtype='uint8')
    if s['kind'] in ('lda', 'net') and k < 32:
        diff = np.column_stack((q >> 4, q & 15)).ravel().astype(float)-7
    else:
        diff = q.astype(float)-127
    return seq, dict(words=words, mel=mel), c[0]-c[1], diff


def cosine(a, b, metric=None):
    ma, mb = (metric @ a, metric @ b) if metric is not None else (a, b)
    return float((a @ mb)/np.sqrt(max(1e-24, (a @ ma)*(b @ mb))))


def decode(raw_packets: list[bytes | None], local_obs_causal, frozen_model):
    if local_obs_causal is not None or len(raw_packets) != 2:
        raise ValueError('no local observation')
    b = frozen_model
    r = [None if pkt is None else unpack(pkt, b) for pkt in raw_packets]
    out = dict(terminals=[None if item is None else item[1] for item in r], binding=None)
    if None in r:
        out['local_words'] = [term['words'] for term in out['terminals'] if term is not None]
        return out
    u, v = r
    if u[0] != v[0]:
        raise ValueError('sequence')
    s = b['spec']
    mel_score = cosine(u[2], v[2], b['metric'])
    sig_score = cosine(u[3], v[3]) if s['k'] else 1.
    if s['kind'] in CANONICAL:
        mel_score = 0.
    if s['kind'] == 'direct':
        sig_score = 0.
    out.update(binding=int(mel_score+s['weight']*sig_score < 0),
               mel_score=mel_score, sig_score=sig_score)
    out['linked_words'] = tuple((u[1]['words'][i], v[1]['words'][i ^ out['binding']])
                                for i in range(2))
    return out


def receive_and_bind(pkt_term1: bytes, pkt_term2: bytes, frozen_bundle: dict):
    if type(pkt_term1) is not bytes or type(pkt_term2) is not bytes:
        raise ValueError('two bytes objects required')
    return decode([pkt_term1, pkt_term2], None, frozen_bundle)
