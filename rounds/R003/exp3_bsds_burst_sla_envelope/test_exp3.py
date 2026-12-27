"""CPU preflight and protocol invariants, with no development images required."""
import json
from base64 import b64encode
import subprocess
import sys
import unittest

import numpy as np

import mdc_codecs as wire
import run_exp3 as exp


class WireTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        y, x = np.indices((256, 256))
        cls.x = ((x//3 + y//4 + 70*((x//32+y//32) % 2)) % 256).astype(np.uint8)
        cls.pairs = wire.encode_all(cls.x)

    def test_cap_and_structure(self):
        self.assertEqual(tuple(self.pairs), wire.NAMES)
        for c, (p, r) in enumerate(self.pairs.values(), 1):
            for i, packet in enumerate((p, r)):
                self.assertIsInstance(packet, bytes)
                self.assertLessEqual(len(packet), 2048)
                self.assertEqual(wire.unpack(packet)[:2], (c, 0 if c == 1 else i))
        self.assertEqual(list(map(len, self.pairs[wire.NAMES[1]])), [2048, 2048])
        with self.assertRaises(AssertionError):
            wire.decode(bytes(2049))
        with self.assertRaises(AssertionError):
            wire._pack(1, 0, 0, 0, bytes(wire.BODY+1))
        with self.assertRaises(ValueError):
            wire.decode(self.pairs[wire.NAMES[2]][1])

    def test_fresh_receiver(self):
        # A fresh interpreter gets only 12 packets. Compare every output pixel.
        script = """
import json, sys, base64
from mdc_codecs import decode
for pair in json.load(sys.stdin):
    a, b = map(base64.b64decode, pair)
    for args in [(), (a,), (None, b), (a,b)]:
        sys.stdout.buffer.write(decode(*args).tobytes())
"""
        packets = [[b64encode(p).decode() for p in pair] for pair in self.pairs.values()]
        found = subprocess.check_output([sys.executable, "-c", script], input=json.dumps(packets).encode())
        expected = bytearray()
        for c, (a, b) in enumerate(self.pairs.values(), 1):
            zero, first, second, both = [wire.decode(*args) for args in
                                         [(), (a,), (None, b), (a, b)]]
            for y in (zero, first, second, both):
                self.assertEqual(y.shape, self.x.shape)
                self.assertEqual(y.dtype, np.uint8)
                expected.extend(y.tobytes())
            self.assertTrue(np.all(zero == 128))
            self.assertGreater(both.std(), 1)
            if c in (1, 2, 3, 4):
                np.testing.assert_array_equal(first, second)
            if c == 1:
                self.assertEqual(a, b)
                np.testing.assert_array_equal(first, both)
            if c == 2:
                np.testing.assert_array_equal(first, zero)
            else:
                self.assertGreater(min(first.std(), second.std()), 1)
            if c == 5:
                for i, image in enumerate((first, second)):
                    mask = wire.PHASE == i
                    np.testing.assert_array_equal(image[mask], both[mask])
            if c == 6:
                self.assertFalse(np.array_equal(first, both))
        self.assertEqual(found, expected)


class ProtocolTests(unittest.TestCase):
    def test_metrics(self):
        a = np.zeros((256, 256), dtype=np.uint8)
        self.assertEqual(exp.metrics(a, a)["psnr"], 99)
        m = exp.metrics(a, a+255)
        self.assertEqual(m, {"psnr": 0., "L_inf": 1., "p95_abs": 1.})
        a[0, 0] = 255
        self.assertEqual(exp.metrics(a, a*0)["p95_abs"], 0.)

    def test_analytic_and_calibration(self):
        def fake(psnrs):
            return {"states": {s: {"psnr": p, "L_inf": 24/255, "p95_abs": 10/255}
                               for s, p in zip(exp.STATES, psnrs)}}
        rows = [{"codes": {name: fake([0, 26, 26, 26] if i == 0 else [0, 0, 0, 32])
                           for i, name in enumerate(wire.NAMES)}} for _ in range(50)]
        for row in rows[:26]:
            row["codes"][wire.NAMES[0]] = fake([0, 32, 32, 32])
        u = exp.utilities(rows)
        self.assertTrue((u[:, :, :, 9] == 1).all())
        self.assertTrue((u[:, :, :, 10] == 5).all())
        v = exp.values(u)
        np.testing.assert_array_equal(v[0, 0, 0], [100, 90, 75, 60, 50])
        np.testing.assert_array_equal(v[0, 1, 0], [0, 10, 25, 40, 50])
        lock = exp.calibrate(rows)["26/32"]
        self.assertEqual(lock["codec_by_q"][2], wire.NAMES[0])
        self.assertEqual(lock["codec_by_q"][4], wire.NAMES[1])
        self.assertEqual(lock["adaptive_actions"], ["remote", "remote"])
        self.assertEqual(lock["best_fixed_action"], "remote")
        lock["adaptive_actions"] = ["local", "remote"]
        policy = exp.policies(lock, v[0, :, 0]/100)
        self.assertAlmostEqual(policy["Adaptive-True-q"], .45)
        self.assertAlmostEqual(policy["Shuffled-q"], .5125)
        self.assertAlmostEqual(policy["Shuffled-q-joint"], .3875)

    def test_gate(self):
        cells = {k: {"lcb95_sim": .05, "reversal": False} for k in exp.CELLS[:9]}
        for j in (0, 1, 3, 4):
            cells[exp.CELLS[j]]["lcb95_sim"] = .051
        cells["30/36"]["reversal"] = True
        self.assertFalse(any(b["mmi_passed"] for b in exp.blocks(cells)))
        cells["26/32"]["reversal"] = True
        self.assertEqual([b["mmi_passed"] for b in exp.blocks(cells)], [True, False, False, False])
        counts = exp.bootstrap_counts(100)
        self.assertEqual(counts.shape, (10000, 100))
        self.assertTrue((counts.sum(axis=1) == 100).all())
        stats = exp.intervals(np.tile([.38, .43, .05], (100, 1)), counts)
        self.assertEqual(stats["lcb95_sim"], .05)
        self.assertFalse(stats["reversal"])


if __name__ == "__main__":
    unittest.main()
