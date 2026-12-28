"""Run standalone against the frozen bundle, or before the first evaluation."""
import inspect
from binascii import crc_hqx
from pathlib import Path

import numpy as np

import wire
from audio_features import manifest
from models import restore


def rejected(fn, expected):
    try:
        fn()
    except ValueError as exc:
        assert expected in str(exc)
    else:
        raise AssertionError('invalid input accepted')


def check(model):
    assert __debug__
    assert list(inspect.signature(wire.receive_and_bind).parameters) == [
        'pkt_term1', 'pkt_term2', 'frozen_bundle']
    assert list(inspect.signature(wire.decode).parameters) == [
        'raw_packets', 'local_obs_causal', 'frozen_model']
    assert wire.HEADER.size == 8 and crc_hqx(b'123456789', 0xffff) == 0x29b1
    vocab = model['vocab']
    index = {w: i+1 for i, w in enumerate(vocab)}
    seq = [vocab[0], "QZX'AB", vocab[126], vocab[-1]] * 50
    slots = []
    for sign in (1, -1):
        slot = dict(f0=sign, scalar=sign, vtl=sign, mel=bytes([128+sign])*67,
                    words=wire.encode_words(seq if sign == 1 else seq[1:], index))
        slot.update({key: np.full(40, sign) for key in ('net','lda','pitch','mix','mfcc')})
        slots.append(slot)
    for n in range(135):
        sizes, content = wire.pack_words(slots, n)
        assert len(content) == n and sum(sizes) <= n
        i, j = sizes
        for raw, target in [(content[:i], seq), (content[i:i+j], seq[1:])]:
            read = wire.read_words(raw, vocab)
            assert read == tuple(target[:len(read)])
    flips = 0
    for spec in model['layouts'].values():
        rx = wire.receiver(model, spec)
        assert set(rx) == {'vocab','mel_center','basis','mel_sd','metric','planes','spec'}
        p, _ = wire.transmit(slots, spec, 9)
        q, _ = wire.transmit(slots[::-1], spec, 9)
        assert wire.HEADER.unpack_from(p)[:4] == (9, spec['mode'], 0, 136)
        assert len(p) == len(q) == 144
        both = wire.receive_and_bind(p, q, rx)
        assert both['binding'] == int(spec['k'] > 0 or spec['kind'] == 'direct')
        for i, pkt in enumerate((p, q)):
            single = wire.decode([p, None] if i == 0 else [None, q], None, rx)
            assert single['binding'] is None and single['terminals'][1-i] is None
            assert single['terminals'][i]['words'] == both['terminals'][i]['words']
            np.testing.assert_array_equal(single['terminals'][i]['mel'], both['terminals'][i]['mel'])
            for bit in range(1152):
                bad = bytearray(pkt)
                bad[bit//8] ^= 1 << (bit % 8)
                args = [p, q]
                args[i] = bytes(bad)
                rejected(lambda: wire.receive_and_bind(*args, rx), 'CRC16')
                flips += 1
        for bad in (p[:-1], p+b'0', bytearray(p), None):
            rejected(lambda: wire.receive_and_bind(bad, q, rx), '')
        assert wire.decode([None, None], None, rx)['terminals'] == [None, None]
    return dict(crc_rejected=flips, single_bits_tested=flips, pure_bytes=True,
                word_budgets_checked=135, layouts_checked=len(model['layouts']),
                frozen_hashes_verified=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    print(manifest()[2])
    print(check(restore(Path(__file__).resolve().parents[1]/'results/frozen_params_sha256.json')))
