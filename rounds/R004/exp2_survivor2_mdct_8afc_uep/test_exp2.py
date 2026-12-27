"""Fast CPU checks independent of the certified recordings and GPU."""

# ruff: noqa: E402 -- disable bytecode before local imports
import os
import sys

sys.dont_write_bytecode = True
import subprocess
import unittest
import numpy as np
from mdct_codecs import MODES, SIZES, mdct, imdct, pack_mdct, unpack_mdct
from frontier import actions, survival
from metrics import Residual, recovery, gains, bands
from verify_exp2 import probabilities, ledger


class Invariants(unittest.TestCase):
    def test_tdac(self):
        rng = np.random.default_rng(161)
        x = rng.standard_normal(48000)
        n = np.arange(960)
        k = np.arange(480)[:, None]
        kernel = (
            np.sqrt(2 / 480)
            * np.sin(np.pi * (n + 0.5) / 960)
            * np.cos(np.pi / 480 * (n + 240.5) * (k + 0.5))
        )
        for data in [x, np.roll(x, 173), np.eye(1, 48000, 0)[0], np.eye(1, 48000, 47999)[0]]:
            c = mdct(data)
            self.assertEqual(c.shape, (100, 480))
            self.assertLess(np.max(abs(imdct(c) - data)), 1e-12)
            self.assertLess(abs(np.linalg.norm(c) / np.linalg.norm(data) - 1), 1e-12)
            # The final 480 inputs overlap the start of the clip.
            self.assertLess(np.max(abs(kernel @ np.r_[data[-480:], data[:480]] - c[-1])), 1e-11)
        signs = rng.choice([-1, 1], (100, 480))
        y = imdct(signs * mdct(x))
        self.assertLess(np.max(abs(mdct(y) ** 2 - mdct(x) ** 2)), 1e-10)

    def test_transport(self):
        x = np.random.default_rng(37).normal(0, 0.04, 48000)
        encoded = []
        expected = []
        for mode in MODES:
            for size in SIZES:
                packet = pack_mdct(x, size, mode)
                self.assertIsInstance(packet, bytes)
                self.assertEqual(len(packet), size)
                self.assertEqual(packet, pack_mdct(x, size, mode))
                y = unpack_mdct(packet, mode)
                self.assertTrue(np.isfinite(y).all())
                self.assertLess(abs(20 * np.log10(np.linalg.norm(x) / np.linalg.norm(y))), 0.251)
                self.assertTrue(np.all(unpack_mdct(pack_mdct(x * 0, size, mode)) == 0))
                encoded.append(packet)
                expected.append(y.tobytes())
        # Fresh interpreter gets only the length-delimited bytes.
        program = """import sys
from mdct_codecs import unpack_mdct
while prefix := sys.stdin.buffer.read(2):
    data = sys.stdin.buffer.read(int.from_bytes(prefix,'big'))
    sys.stdout.buffer.write(unpack_mdct(data).tobytes())
"""
        wire = b"".join(len(p).to_bytes(2, "big") + p for p in encoded)
        result = subprocess.check_output(
            [sys.executable, "-B", "-c", program],
            input=wire,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        self.assertTrue(result == b"".join(expected))

    def test_identity(self):
        u, v = np.random.default_rng(204).normal(0, 0.04, (2, 48000))
        a = 10 ** (-0.9)
        x = np.array([u + a * v, -u + a * v, v + a * u, v - a * u, a * u, -a * u, a * v, v])
        m = gains(x, x, u, a, bands(x))
        for field in (
            "G_strong",
            "G_weak",
            "G_env_strong",
            "G_env_weak",
            "G_isolated",
            "q_over_isolated",
            "corr_strong",
            "corr_4_8kHz",
        ):
            self.assertAlmostEqual(m[field], 1.0, places=12)
        residual = Residual(v)
        t = residual.orth(a * u)
        self.assertAlmostEqual(recovery(residual.orth(x[2]), t), 1.0, places=12)
        self.assertAlmostEqual(recovery(residual.orth(v), t), 0.0, places=12)

    def test_channel(self):
        for cost in (0, 1):
            self.assertEqual(actions(125 - cost), ledger(cost))
        for burst in (0, 2, 4):
            for p in range(5, 41, 5):
                self.assertLess(
                    abs(survival(p / 100, burst) - probabilities(p / 100, burst)).max(), 1e-12
                )


if __name__ == "__main__":
    unittest.main()
