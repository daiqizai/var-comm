"""Unit checks plus optional independent audit and exact frozen replay comparison."""
import argparse
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analysis_exp2 as analysis
import run_exp2
import stereo
import verify_exp2 as independent


class ProtocolTests(unittest.TestCase):
    def test_paths_and_calibration_separation(self):
        for value in ("holdout_locked/a", "../a", "a/holdout_locked"):
            for guard in (run_exp2.safe, independent.path):
                with self.assertRaises(ValueError):
                    guard(value)
        test = dict(scene_id="new", scene_family="same", rel_dir="scenes/new")
        model = dict(train_ids=["old"], families=["same"])
        with self.assertRaises(ValueError):
            run_exp2.validate([test], model)
        test["scene_family"] = "new"
        self.assertEqual(run_exp2.validate([test], model), [test])

    def test_exact_channel(self):
        row = {"states":{"P_A":{s:dict.fromkeys(analysis.METRICS,v)
                               for s,v in zip(stereo.STATES, (40,36,38,20))}}}
        analysis.integrate(row)
        self.assertEqual(row["gamma"]["roi_Bad2"]["P_A"], 14)
        self.assertEqual(row["expected"]["P_A"]["roi_Bad2"], [37,35.25,33.5,31.75,30])

    def test_blind_adaptive_and_shuffled_can_differ(self):
        gain = np.zeros((7,3))
        gain[0] = [0,0,18]
        gain[4] = [6,6,12]
        model = dict(center=[0],scale=[1],intercept=gain.flatten(),coef=np.zeros((1,21)))
        seq = analysis.choose([0],model)
        self.assertEqual(seq[3], ["D_LR"]*5)
        self.assertEqual(seq[4], ["D_LR"]*3+["P_A"]*2)
        self.assertEqual(seq[5], seq[4][::-1])
        self.assertEqual(seq[6][-1], "NP_A")

    def test_cluster_multiplicities(self):
        rows = [dict(scene_family=f) for f in ["a","b","b"]]
        weights = analysis.weights(rows)
        self.assertEqual(weights.shape,(2001,3))
        np.testing.assert_array_equal(weights[:,1],weights[:,2])
        self.assertTrue((weights[:,0]+weights[:,1] == 2).all())

    def test_invalid_disparity_and_boundary(self):
        gt = np.zeros((1,100),np.uint8)
        gt[0,[95,96,99]] = [120,120,150]
        with patch("stereo.read_image",return_value=gt):
            truth, mask = stereo.truth(None,None)
        self.assertEqual(truth[mask].tolist(),[40,50])

    def test_packet_padding_is_enforced(self):
        im = np.full((160,160),100,np.uint8)
        data, ledger = stereo.packet("AL",{"AL":(4,4,136,136)},[im,im])
        self.assertEqual(len(data),8192)
        self.assertEqual(ledger["header"],22)
        self.assertTrue((stereo.unpack(data)["AL"][2] == 100).all())
        for bad in (data[:-1],data[:-1]+b"x"):
            with self.assertRaises(ValueError):
                stereo.unpack(bad)

    def test_no_joint_uses_confidence_weighting(self):
        labels = ["AL","AR","BL","BR","M0","M1"]
        targets = {"A":{"x":0,"y":0},"B":{"x":112,"y":0}}
        base = np.zeros((112,224))
        def local(low, t, name, received):
            if len(received) == 2:
                value, weight = 30., 1.
            elif received[0].endswith("L"):
                value, weight = 4., .25
            else:
                value, weight = 12., .75
            return np.full((112,112),value),np.full((112,112),weight)
        with patch("stereo.unpack",side_effect=lambda data:data), patch("stereo.tile",side_effect=local):
            vals = {(a,s):v for a,s,v in stereo.reconstruct(None,base,targets,dict(zip(labels,labels)))}
        self.assertEqual(vals["P_A","11"][0,0],30)
        self.assertEqual(vals["NP_A","11"][0,0],10)
        self.assertEqual(vals["NP_A","11"][0,112],0)
        for s in ("00","10","01"):
            np.testing.assert_array_equal(vals["NP_A",s],vals["P_A",s])

    def test_md_averages_images_before_matching(self):
        im = np.zeros((136,232),np.uint8)
        md = [{k:(0,0,im+v) for k in ("AL","AR")} for v in (10,50)]
        with patch("stereo.match",return_value=im.astype(float)) as match:
            stereo.tile([im,im],dict(x=108,y=12),"A",md)
        for view in match.call_args.args:
            self.assertTrue((view == 30).all())

    def test_auditor_rejects_rewritten_expectations(self):
        with self.assertRaises(ValueError):
            independent.Audit().compare([1.,2.],[1.,2.+1e-10],"expectation")


def paired_check(out, summary, replay):
    dev = independent.verify(out,summary)
    print("development",dev)
    if replay is None:
        return
    frozen = independent.verify(replay,replay/"summary.json",out/"calibration.json")
    print("frozen",frozen)
    primary = json.loads(summary.read_bytes())["tables"]["dev_eval"]
    evaluation = json.loads((replay/"summary.json").read_bytes())["tables"]["eval_only"]
    independent.require(primary == evaluation, "table replay mismatch")
    original = [json.loads(s) for s in (out/"dev_per_sample.jsonl").read_text().splitlines()][7:]
    repeated = [json.loads(s) for s in (replay/"eval_per_sample.jsonl").read_text().splitlines()]
    for r in original:
        r["policies"] = {"eval_only": r["policies"]["dev_eval"]}
    independent.require(original == repeated, "per-scene replay mismatch")
    print("exact replay PASS",len(original),"scenes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=independent.path)
    parser.add_argument("--summary_out", type=independent.path, default=Path("dev_summary.json"))
    parser.add_argument("--replay_dir", type=independent.path)
    args = parser.parse_args()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ProtocolTests)
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise SystemExit(1)
    if args.out_dir:
        paired_check(args.out_dir,args.summary_out,args.replay_dir)
