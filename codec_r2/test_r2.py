"""Regression tests. No R1 code is loaded until the local GPU isolation guard runs."""
import binascii, importlib.util, sys, json, unittest
from dataclasses import replace
from pathlib import Path
import torch
import numpy as np
import frozen
from frozen import load, rgb2ycbcr, endpoint
from lca_model import ProgressiveLatticeAdapter
from s2_plh_codec_r2 import (Header, S2PLHCodec, same, WIDTH, pad_tb, unpad_tb, Corrupt, Desync,
                             TransceiverSession, RefFrame)


def reference():
    path = frozen.REPO / 'upstream/r1/neural_r1/s2_plh_codec.py'
    if not path.exists():
        path = frozen.BASE / 's2_plh_r1_flagship_20261216/neural_r1/s2_plh_codec.py'
    spec = importlib.util.spec_from_file_location('r1_reference', path)
    module = importlib.util.module_from_spec(spec)
    # Inject the device-1 loader in place of the R1 device-3-only loader.
    from unittest.mock import patch
    with patch.dict(sys.modules, {'neural_r1.frozen': frozen, 'r1_reference': module}):
        spec.loader.exec_module(module)
    return module


class Contract(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rgb = next(load('cal'))[1]
        cls.x = rgb2ycbcr(cls.rgb)
        cls.g = endpoint('cuda')
        cls.host = endpoint('cpu')
        cls.other = endpoint('cpu')
        cls.zero = ProgressiveLatticeAdapter().eval().requires_grad_(False)
        cls.zero.scale_gate = True

    def test_guard_and_header(self):
        self.assertEqual(binascii.crc_hqx(b'123456789', 65535), 0x29b1)
        v = RefFrame(None, self.x[:1])
        for b, n in WIDTH.items():
            for salt in range(4 if b else 1):
                h = Header(0, 0, 1, 2, 63, 0, v.tag(salt, b), salt, b)
                self.assertEqual(n, len(h.pack()))
                raw = h.pack() + bytes(4)
                self.assertEqual(Header.read(unpad_tb(pad_tb(raw, 30)), tag_bits=b), h)
                self.assertTrue(h.matches(v))
                if b:
                    self.assertFalse(h.matches(replace(v, seq=1)))
        with self.assertRaises(Corrupt):
            Header(0, 0, 1, 0, 63, 0, 0, 4, 4).pack()

    def test_native_r1(self):
        # No parent digest so that even the two header bytes must be identical.
        r1 = reference().S2PLHCodec(nets=self.g, tag_bits=0)
        new = S2PLHCodec(nets=self.g, canonical_prior=False, tag_bits=0)
        for q in (0, 16, 32, 48, 63):
            a = b = None
            for t in range(3):
                for cut in ([0, 1, 2, 3] if t == 0 else [0, 1]):
                    src = self.x[t:t + 1]
                    p, u = r1.encode(src, a, q, cut)
                    pk, v = new.encode(src, b, q, cut)
                    self.assertEqual(p, pk)
                    self.assertTrue(same(u, v))
                    self.assertTrue(same(v, new.decode(pk[0], pk[1] if cut else None, b)))
                a, b = u, v

    def test_native_tables(self):
        for a, b in zip(frozen.models(), self.g):
            for name in ('gaussian_encoder', 'bit_estimator_z'):
                for u, v in zip(getattr(a, name).get_cdf_info(), getattr(b, name).get_cdf_info()):
                    self.assertTrue(np.array_equal(u, v))

    def test_canonical(self):
        for tx, rx in [(self.g, self.other), (self.host, self.g)]:
            c = S2PLHCodec(nets=tx, cpu_nets=self.host)
            d = S2PLHCodec(nets=rx, cpu_nets=self.other, native_display=True)
            ctrl = S2PLHCodec(nets=tx, cpu_nets=self.host, use_lca=False)
            zero = S2PLHCodec(nets=tx, cpu_nets=self.host, adapter=self.zero)
            for cut in (1, 2, 3):
                a = b = None
                for t, idx in enumerate((0, 0, 0, 2, 1, 3)):
                    q = (0, 16, 63, 32, 48, 24)[t]
                    src = self.x[t:t + 1].to(c.device)
                    args = (src, a, q, 1 if t else cut, idx)
                    pk, u = c.encode(*args)
                    pk2, u2 = ctrl.encode(*args)
                    self.assertEqual(pk, pk2)
                    self.assertTrue(same(u, u2))
                    self.assertTrue(same(u, d.decode(*pk, b)))
                    base = ctrl.decode(pk[0], None, a)
                    self.assertTrue(same(base, zero.decode(pk[0], None, a)))
                    a = c.decode(pk[0], None, a)
                    b = d.decode(pk[0], None, b)
                    self.assertTrue(same(a, b))
                    self.assertFalse(same(a, base))
                    if t == 0:
                        with self.assertRaises(Desync):
                            d.decode(c.encode(src, a, q, 1)[0][0], None, base)

    def test_control_schema(self):
        cal_r1 = frozen.REPO / 'upstream/r1/neural_r1/source_cal_r1.json'
        if not cal_r1.exists():
            cal_r1 = frozen.BASE / 's2_plh_r1_flagship_20261216/neural_r1/source_cal_r1.json'
        template = json.loads(cal_r1.read_text())
        for file in ['source_cal_r2.json', 'source_cal_basemap_r2.json']:
            data = json.loads(Path(file).read_text())
            self.assertEqual(set(data), set(template))
            self.assertEqual(len(data['rows']), 2400)
            for r in data['rows']:
                self.assertEqual(set(r), set(template['rows'][0]))
        from fbl_r2 import R2Controller
        for use in (False, True):
            policy = R2Controller(use_lca=use)
            policy.observe(8., 1.)
            for idx in range(4):
                for kind in ('I1', 'I2', 'I3', 'P'):
                    qs, tab = policy.table(idx, kind)
                    self.assertEqual(qs, [0, 12, 24, 36, 48, 63])
                    self.assertEqual(tab.shape, (6, 9))
            self.assertIsNotNone(policy.select(1000, 6))
        c = S2PLHCodec(nets=self.g, cpu_nets=self.host)
        s = TransceiverSession(c)
        for t in range(4):
            status, _ = s.step(self.x[t:t + 1], self.rgb[t:t + 1], (640, 480),
                               flips=(False, t == 1))
            self.assertEqual(status, 'guard' if t == 2 else 'full')


if __name__ == '__main__':
    unittest.main(verbosity=2)
