"""Deterministic protocol and arithmetic checks, independent of the manifest."""
from inspect import signature
from itertools import product
from math import comb
import json
import numpy as np
from spectra import SEED, synthetic, make
from wire import HEADER, LENGTH, pack_packet, unpack_packet, send, receive, crc16
from evaluate import c, sign_flip


def run():
    assert __debug__ and HEADER.size == 8 and crc16(b"123456789") == 0x29B1
    assert tuple(signature(c.decode_interactive).parameters) == (
        "raw_resp_pkt", "panel_j", "public_ctx", "q1_erasure", "frozen_model")
    assert tuple(signature(c.decode_oneway).parameters) == (
        "raw_pkts", "panel_j", "public_ctx", "frozen_model")
    rng = np.random.default_rng(SEED)
    flips = 0
    for _ in range(10):
        for (kind, slot), length in LENGTH.items():
            payload = rng.bytes(length) if kind != 3 else bytes([int(rng.integers(32))])
            raw = pack_packet(kind, slot, payload)
            assert unpack_packet(raw) == (kind, slot, payload)
            assert unpack_packet(raw[:-1]) is None and unpack_packet(raw + b"x") is None
            assert unpack_packet(None) is None
            for i in range(8 * len(raw)):
                corrupt = bytearray(raw)
                corrupt[i // 8] ^= 1 << (i % 8)
                assert unpack_packet(bytes(corrupt)) is None
                flips += 1
    assert flips >= 2000
    for n, bits in [(512, 85), (512, 80), (512, 88)] + [
            (n, b) for n in range(16, 513, 16) for b in (83, 88, 54)]:
        k = c.capacity(n, bits)
        assert sum(comb(n, i) for i in range(k + 1)) <= 2**bits
        assert k == n or c.offsets(n, bits)[-1] + comb(n, k + 1) > 2**bits
        for count in {0, 1, k, k // 2}:
            bins = list(map(int, rng.choice(n, count, replace=False)))
            assert c.unrank(c.rank(bins, n, bits), n, bits) == sum(1 << b for b in bins)
    assert c.capacity(512, 85) == 13 and c.capacity(512, 80) == 12
    data = synthetic(rng)
    data += [make(str(k), 0, [(b, 1) for b in range(k)]) for k in (*range(14), 512)]
    a = c.fit(data, False)
    for method in c.OW[1:]:
        m = c.Model(a, method)
        for s in data[-30:]:
            raw, trunc = c.encode_oneway(s, None, m)
            assert sum(map(len, raw)) == 19
            assert all(type(pkt) is bytes and unpack_packet(pkt) for pkt in raw)
            decoded = c.decode_full(raw, None, m)
            if not trunc or (method == c.COMB and s.k <= 13):
                assert decoded == s.x
            if method == c.GAP:
                assert not (decoded & ~s.x)
            for j in range(32):
                assert c.pack_bits(c.decode_oneway(raw, j, None, m)) == c.panel(decoded, j)
                assert c.pack_bits(c.decode_oneway([None] * len(raw), j, None, m)) == c.panel(m.prior[0], j)
    for method in (c.EXPLICIT, c.LATENT, c.DIAG):
        m = c.Model(a, method)
        for j in range(32):
            query, x = send(3, j), data[j].x
            assert query[8:] == bytes([j])
            for incoming in (query, None):
                raw = c.respond(x, incoming, None, m)
                assert len(query) + len(raw) == 19
                assert HEADER.unpack_from(raw)[:4] == (0, 4, 0, 2)
                assert receive(raw, 4) is not None
                if method == c.DIAG:
                    assert c.pack_bits(c.diagnostic(None, j, None, m, True)) == c.panel(m.prior[0], j)
                    continue
                for q in (0., .25, .80, 1.):
                    assert c.pack_bits(c.decode_interactive(None, j, None, q, m)) == c.panel(m.prior[0], j)
                    if incoming and method == c.LATENT and q == 0:
                        assert c.pack_bits(c.decode_interactive(raw, j, None, q, m)) == c.panel(x, j)
                if method == c.EXPLICIT:
                    assert (receive(raw, 4) >> 15) == int(incoming is not None)
    # Check a genuinely colliding word against the posterior formula directly.
    m = c.Model(a, c.LATENT, size=16, placement="collide")
    for j in range(32):
        for w in range(16):
            count = m.fc[0, w]
            if not count:
                continue
            p = (m.frequencies.get(j * 65536 + w, 0) + 1 / 65536) / (len(data) + 1)
            weight = .75 * p / (.75 * p + .25 * count / len(data))
            fb = m.fs[0, w, 16*j:16*j+16] / count
            post = weight * c.BITS[w] + (1 - weight) * fb
            assert np.array_equal(c.decode_interactive(send(4, w), j, None, .25, m), post > .5)
    weights = [0, -3, 7, 4, 1, -1]
    exact = sum(abs(np.dot(s, weights)) >= abs(sum(weights))
                for s in product((-1, 1), repeat=len(weights))) / 2**len(weights)
    assert sign_flip(weights)["p"] == exact
    return dict(status="PASS", single_bit_flips=flips, rejected=flips, transaction_bytes=19,
                fixed_header=True, pure_bytes=True, crc_check="29B1")


if __name__ == "__main__":
    print(json.dumps(run()))
