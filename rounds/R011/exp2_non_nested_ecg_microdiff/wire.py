"""Packet encoding, CRC validation and receiver-only operations."""
import binascii
import struct

import numpy as np

HEADER = struct.Struct('<HBBHH')
U64 = struct.Struct('<Q')
U16 = struct.Struct('<H')
N = 40
AUX = 5
POS = np.arange(16)*N//16
SIZE = {3:16, 4:18, AUX:18}
TRITS = (np.arange(3**10)[:, None] // (3**np.arange(10)) % 3).astype('u1')
QUADS = (np.arange(256)[:, None] >> (2*np.arange(4)) & 3).astype('u1')
POW = np.array([3**i for i in range(N)], '<u8')


def crc(prefix, payload):
    return binascii.crc_hqx(prefix+payload, 0xffff)


def encode(symbols, mode, bits=None, start=0):
    frames = np.asarray(symbols).reshape(-1, N)
    if frames.min() < 0 or frames.max() >= (4 if mode == 4 else 3):
        raise ValueError('index outside alphabet')
    width = SIZE[mode]-8
    payload = np.empty((len(frames), width), 'u1')
    if mode == 4:
        payload[:] = frames.reshape(-1, 10, 4) @ np.array([1,4,16,64], 'u1')
    else:
        payload[:, :8] = (frames.astype('<u8') @ POW).astype('<u8').view('u1').reshape(-1,8)
        if mode == AUX:
            payload[:, 8:] = np.packbits(np.asarray(bits).reshape(len(frames), 16),
                                         axis=1, bitorder='little')
    stream = bytearray()
    for seq, p in enumerate(payload, start):
        raw = p.tobytes()
        prefix = HEADER.pack(seq & 65535, mode, 0, width, 0)[:6]
        stream.extend(prefix + U16.pack(crc(prefix, raw)) + raw)
    return bytes(stream)


def unpack(stream, mode):
    if type(stream) is not bytes or not stream or len(stream) % SIZE[mode]:
        raise ValueError('invalid packet stream')
    width = SIZE[mode]
    first = U16.unpack_from(stream)[0]
    for offset in range(0, len(stream), width):
        seq, m, frag, length, check = HEADER.unpack_from(stream, offset)
        if (m != mode or frag or length != width-8 or seq != (first+offset//width) % 65536
                or check != crc(stream[offset:offset+6], stream[offset+8:offset+width])):
            raise ValueError('invalid header or CRC')
    raw = np.frombuffer(stream, 'u1').reshape(-1,width)[:, 8:]
    if mode == 4:
        return QUADS[raw].reshape(-1,N)
    vals = raw[:, :8].view('<u8').ravel()
    if np.any(vals >= np.uint64(3**N)):
        raise ValueError('invalid ternary codeword')
    blocks = np.empty((len(raw),4,10), 'u1')
    for k in range(4):
        vals, chunk = np.divmod(vals, np.uint64(3**10))
        blocks[:, k] = TRITS[chunk]
    out = blocks.reshape(-1, N)
    if mode == AUX:
        # 0..2 unrefined, 3..8 encode (base index, side).
        out[:, POS] = 3 + 2*out[:, POS] + np.unpackbits(raw[:,8:],axis=1,bitorder='little')
    return out


def contexts(pkt_node1, pkt_node2, mode):
    i, j = unpack(pkt_node1, 3), unpack(pkt_node2, mode)
    if i.shape != j.shape or pkt_node1[:2] != pkt_node2[:2]:
        raise ValueError('not synchronous')
    k = 9 if mode == AUX else mode
    base = 3*k+1
    cell = i.astype(np.int32)*k+j
    pad = np.pad(cell, ((0,0),(1,1)), constant_values=base-1)
    return ((cell*base+pad[:,:-2])*base+pad[:,2:]).ravel()


def decode(pkt_node1: bytes, pkt_node2: bytes, frozen_model):
    """One packet pair or contiguous streams of complete packet pairs."""
    index = contexts(pkt_node1, pkt_node2, frozen_model['mode'])
    return frozen_model['predictions'][index]


def check_wire():
    assert HEADER.size == 8 and crc(b'123456', b'789') == 0x29b1
    rng = np.random.default_rng(20261228)
    for mode in SIZE:
        radix = 4 if mode == 4 else 3
        a = rng.integers(radix, size=(100,N), dtype='u1')
        a[0] = radix-1
        a[1] = 0
        bits = rng.integers(2, size=(100,16), dtype='u1')
        pkt = encode(a,mode,bits,start=65535)
        assert len(pkt) == len(a)*SIZE[mode]
        expect = a.copy()
        if mode == AUX:
            expect[:,POS] = 3+2*a[:,POS]+bits
        assert np.array_equal(unpack(pkt, mode), expect)
        for i, row in enumerate(a):
            value = sum(int(x)*radix**t for t,x in enumerate(row))
            raw = value.to_bytes(10,'little') if mode == 4 else U64.pack(value)
            if mode == AUX:
                raw += U16.pack(sum(int(x)<<t for t,x in enumerate(bits[i])))
            assert pkt[i*SIZE[mode]+8:(i+1)*SIZE[mode]] == raw
        for pos in range(SIZE[mode]):
            damaged = bytearray(pkt[:SIZE[mode]])
            damaged[pos] ^= 1
            try:
                unpack(bytes(damaged),mode)
            except ValueError:
                continue
            raise AssertionError('undetected corruption')
        one = encode(np.zeros(N,'u1'),3,start=65535)
        model = dict(mode=mode, predictions=np.arange(28**3))
        assert decode(one,pkt[:SIZE[mode]],model).shape == (N,)
