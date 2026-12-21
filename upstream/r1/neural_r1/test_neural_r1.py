import unittest
from neural_r1.frozen import load, rgb2ycbcr
from neural_r1.s2_plh_codec import (S2PLHCodec, Header, WIDTH, TransceiverSession, resize, same,
                                    quant, pad_tb, unpad_tb, Corrupt)
from neural_r1.fbl_controller import FBLProgressiveController, ABLATIONS
from neural_r1.fbl_theory import ROOT, mimo, ppv, predict
from dataclasses import replace
import torch
import numpy as np
import json


class CodecTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rgb = next(load('cal'))[1][:4]
        cls.x = rgb2ycbcr(cls.rgb)
        c = S2PLHCodec()
        cls.nets = (c.i, c.p)

    def test_roundtrip(self):
        for size in ((256, 256), (720, 1280)):
            x = rgb2ycbcr(resize(self.rgb, size))
            for b in WIDTH:
                with self.subTest(size=size, bits=b):
                    c = S2PLHCodec(size, b, nets=self.nets)
                    tx = rx = None
                    for t in range(3):
                        salt = 7 if b == 4 else 3 if b else 0
                        pk, full = c.encode(x[t:t + 1], tx, 24, 1, salt=salt)
                        one, two = [pad_tb(p, len(p) + 8) for p in pk]
                        self.assertEqual(one[-8:], b'\x80' + bytes(7))
                        self.assertEqual(pk[0], unpad_tb(one))
                        self.assertEqual(len(Header.read(pk[0], 0, b).pack()), WIDTH[b])
                        child = c.decode(one, two, rx)
                        self.assertTrue(same(child, full))
                        a = c.decode(one, None, rx)
                        self.assertTrue(same(a, c.decode(pk[0], None, tx)))
                        tx, rx = (full, child) if t != 1 else (a, c.decode(pk[0], None, tx))
        with self.assertRaises(Corrupt):
            unpad_tb(one[:-1] + b'\x01')

    def test_intra_cuts(self):
        c = S2PLHCodec(nets=self.nets)
        for cut in (1, 2, 3):
            pk, full = c.encode(self.x[:1], None, 22, cut)
            short, base = c.encode(self.x[:1], None, 22, k=cut)
            self.assertEqual(short[0], pk[0])
            self.assertTrue(same(base, c.decode(pk[0], None, None)))
            self.assertTrue(same(full, c.decode(*pk, None)))

    def test_bit_flips(self):
        for b in WIDTH:
            c = S2PLHCodec(tag_bits=b, nets=self.nets)
            session = TransceiverSession(c)
            _, parent = c.encode(self.x[:1], None, 32)
            _, ref = c.encode(self.x[1:2], parent, 32)
            pk, tx = c.encode(self.x[2:3], ref, 32, 1)
            session.tx = ref

            def inject(bit):
                f = quant(ref.feature)
                f.view(-1)[1234] ^= bit
                session.rx = replace(ref, feature=f.float() / 4096)
                return session.receive(*pk, tx, self.rgb[2:3])

            tr = session.tracker
            if b:
                session.rx = ref
                bad = bytes([pk[0][0] ^ 1]) + pk[0][1:]
                self.assertEqual(session.receive(bad, pk[1], tx, self.rgb[2:3]), 'guard')
                self.assertEqual(tr.guard_rejects, 1)
                if b == 16:
                    self.assertEqual(inject(1), 'guard')
                    self.assertEqual(tr.guard_rejects, 2)
                self.assertEqual(tr.rans_terminations_invalid, 0)
            else:
                self.assertEqual(inject(1), 'full')
                self.assertEqual(inject(2), 'full')
                self.assertEqual(inject(1024), 'termination')
                self.assertEqual(inject(1), 'full')
                self.assertEqual(tr.silent_drift_frames, 3)
                self.assertEqual(tr.silent_drift_streak_lengths, [2, 1])
                self.assertEqual(tr.rans_terminations_invalid, 1)
                self.assertEqual(len(tr.silent_drift_psnr_loss_db), 3)
                self.assertGreater(tr.events[0]['max_q_diff'], 0)

    def test_session(self):
        s = TransceiverSession(S2PLHCodec(nets=self.nets))
        for j in range(4):
            status, info = s.step(self.x[j:j + 1],
                                  self.rgb[j:j + 1], (640, 480),
                                  flips=(False, j == 1))
            self.assertEqual(status, 'guard' if j == 2 else 'full')
        self.assertEqual(s.tracker.guard_rejects, 1)

    def test_plan(self):
        s = TransceiverSession(S2PLHCodec(nets=self.nets))
        policy = FBLProgressiveController()
        for j in range(3):
            policy.observe(10)
            a, pk, full, base, info = s.plan(policy, self.rgb[j:j + 1], 3 - j)
            self.assertTrue(all(len(p) <= cap for p, cap in zip(pk, a.caps)))
            status = s.receive(pk[0], pk[1] if len(pk) > 1 else None, full, self.rgb[j:j + 1])
            self.assertIn(status, ('base', 'full'))
            s.feedback(True, full, base)
            policy.feedback(a, True)
        self.assertFalse(np.allclose(policy.alpha_R, 1))
        self.assertTrue(same(s.rx, s.tx))


class ModelTests(unittest.TestCase):

    def test_ppv(self):
        c, v = mimo([1., 1.])
        self.assertEqual(c, 2)
        self.assertAlmostEqual(v, 1.5 / np.log(2)**2)
        self.assertAlmostEqual(ppv(0., 2000, 1000), .5)
        self.assertTrue(np.allclose(predict(0, 0, 2000, 1000, 2000, 1000), [.5, 0., .5]))

    def test_policy(self):
        for mode in ABLATIONS:
            p = FBLProgressiveController(ablation_mode=mode)
            p.observe(9)
            a = p.select(1000, 10)
            if mode == 'two_mode_only': self.assertNotEqual(a.mode, 'IR')
            if mode == 'fixed_eta_57' and a.mode == 'PLH':
                self.assertAlmostEqual(a.eta, .57, places=3)
            p.feedback(a, False)
            if mode == 'no_ack_posterior': self.assertEqual(p.mu, 9)
            if mode == 'full':
                self.assertLess(p.mu, 9)
                self.assertGreater(p.sigma, .1)
            p.observe(4)
            if mode == 'no_var_tracking': self.assertAlmostEqual(p.sigma, .1)
            p.update_source(0, 24, [100], 100, None)
            self.assertEqual(bool(np.all(p.alpha_R == 1)), mode == 'no_online_alpha')
            self.assertTrue(np.isfinite(p.select(0, 0).cost))

    def test_audits(self):
        canary = json.loads((ROOT / 'canary_r1.json').read_text())['rows']
        self.assertEqual(len(canary), 140)
        for a in canary:
            self.assertFalse(a['event']['drift'])
            self.assertEqual(a['event']['max_q_diff'], 0)
        e = json.loads((ROOT / 'entropy_audit_r1.json').read_text())
        for a in e['comparison']['modes']:
            self.assertEqual((a['frames'], a['mismatches']), (140, 0))
        self.assertLess(abs(e['comparison']['delta_db']), .03)
        for a in e['pairs']:
            self.assertEqual(a['pairs'], 1000)
            self.assertEqual(a['guard_rejects'] + a['accepted'], 1000)
        for a in json.loads((ROOT / 'timing_audit.json').read_text())['results']:
            self.assertEqual((a['warmup'], len(a['samples'])), (20, 100))
            self.assertLessEqual(a['probes']['mean'], 2)
        d = json.loads((ROOT / 'fbl_theory_r1.json').read_text())
        self.assertLess(d['grid']['max_charge_error'], 1e-7)
        self.assertEqual(len(d['awgn']['curves']), 26)
        self.assertLess(d['awgn']['by_rv']['mae'], .015)
        self.assertGreater(d['awgn']['by_rv']['r2'], .99)
        self.assertLess(d['awgn']['leave_one_snr_out']['mae'], .015)
        self.assertGreater(d['awgn']['leave_one_snr_out']['r2'], .99)
        self.assertEqual({p['dominates'] for p in d['grid']['points']}, {False, True})


if __name__ == '__main__':
    unittest.main(verbosity=2)
