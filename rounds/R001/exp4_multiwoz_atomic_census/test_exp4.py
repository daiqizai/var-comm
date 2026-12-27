"""CPU-only regression checks for the development experiment."""
from itertools import permutations
from types import SimpleNamespace
import unittest

import numpy as np

import run_exp4 as exp


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        self.codec = exp.Codec(SimpleNamespace(index={k: {} for k in exp.SLOTS}), [
            {"hotel-area": ("north",), "hotel-stars": ("4",)}
        ])

    def test_query(self):
        db = object.__new__(exp.Database)
        db.all_rows = {"train": 7}
        db.index = {"train-leaveat": {"08:30": 1, "09:00": 2, "09:30": 4},
                    "train-arriveby": {"09:00": 1, "10:00": 2, "11:00": 4},
                    "train-day": {"monday": 3, "friday": 4}}
        q = exp.state({"frames": [{"service": "train", "state": {"slot_values": {
            "train-leaveat": ["9:00", "0900"], "train-arriveby": ["10:00"],
            "train-day": ["MONDAY"], "train-bookpeople": ["4"]}}}]})
        self.assertEqual(q["train-leaveat"], ("09:00",))
        self.assertNotIn("train-bookpeople", q)
        self.assertEqual(db.query(["train"], q), 2)
        q.update({"train-arriveby": ("dontcare",), "train-day": ("monday", "friday")})
        self.assertEqual(db.query(["train"], q), 6)
        self.assertEqual(db.query(["train"], {}), 7)

    def test_empty_and_nonempty(self):
        self.assertEqual(exp.utility(0, 0, False), (0, 0, 0))
        self.assertEqual(exp.utility(0, 0, True), (1, 0, 0))
        self.assertEqual(exp.utility(3, 2, False), (2/3, 0, 1))
        self.assertEqual(exp.utility(6, 2, False), (2/3, 1, 1))

    def test_crc_and_literals(self):
        self.assertEqual(exp.crc8("".join(exp.binary(b, 8) for b in b"123456789")), "11110100")
        changes = {"hotel-area": (), "restaurant-food": ("café", "world"),
                   "train-arriveby": ("12:34",)}
        wire = self.codec.encode(changes)
        self.assertEqual(self.codec.decode(wire), changes)
        with self.assertRaisesRegex(ValueError, "CRC"):
            self.codec.decode(wire[:-1] + str(1-int(wire[-1])))
        self.assertNotIn("hotel-area", exp.apply({"hotel-area": ("north",)}, changes))

    def test_no_partial_commit(self):
        changes = {"hotel-area": ("north",), "hotel-stars": ("4",)}
        wire = self.codec.encode(changes)
        split = ["000" + wire[i::2] for i in range(2)]
        self.assertEqual(exp.atomic_receive(self.codec, split[:1]), {})
        self.assertEqual(exp.atomic_receive(self.codec, split[1:]), {})
        self.assertEqual(exp.atomic_receive(self.codec, split), changes)
        self.assertEqual(exp.atomic_receive(self.codec, [wire]), changes)
        self.assertEqual(len(wire), 3 + 7 + 2 + 2 + 4 + 8)
        row = {"bits": 128, "metrics_by_mask": [0]*4}
        self.assertEqual(exp.outcome_masks(row, exp.KILLER, -1), (0, 3, 3, 3))
        row["bits"] += 1
        self.assertEqual(exp.outcome_masks(row, exp.KILLER, -1), (0, 0, 0, 3))

    def test_mapping_and_shuffling(self):
        row = {"keys": ["hotel-area", "hotel-stars"], "unit_ids": [(0,), (1,)]}
        self.assertEqual(exp.choose(row, [0.8]), 3)
        self.assertNotEqual(exp.choose(row, [-0.8]), 3)
        self.assertNotEqual(exp.choose(row), 3)
        for order in permutations(range(4)):
            self.assertEqual({exp.position(order, s) for s in range(3)}, set(exp.MASKS))
        for target in exp.MASKS:
            for s in range(3):
                self.assertEqual(exp.position(exp.route(target, s), s), target)
                for wrong in set(range(3)) - {s}:
                    self.assertNotEqual(exp.position(exp.route(target, wrong), s), target)

    def test_five_changes_and_fragmentation(self):
        changes = {"hotel-area": ("north",), "hotel-stars": ("4",),
                   "hotel-internet": ("yes",), "hotel-parking": ("yes",),
                   "hotel-type": ("hotel",)}
        row = {"keys": list(changes), "new": changes}
        exp.packet_audit(row, self.codec)
        self.assertEqual(row["mask_by_units"][-1], 31)
        long = {"restaurant-food": ("very long unknown",), "hotel-area": ("north",)}
        row = {"keys": list(long), "new": long}
        exp.packet_audit(row, self.codec)
        self.assertGreater(len(row["unit_ids"][0]), 1)
        self.assertEqual(row["mask_by_units"][1], 0)

    def test_context_and_training_boundary(self):
        metrics = [[v] for v in [0, .1, .2, .3, .4, .6, .7, 1]]
        pair = exp.pair_record(metrics, 7, 0, 1)
        self.assertAlmostEqual(pair["delta"], .1)
        self.assertAlmostEqual(pair["old_context_delta"], 0)
        with self.assertRaisesRegex(ValueError, "leakage"):
            exp.train([{"split": "dev_eval"}])

    def test_cluster_ratio(self):
        sample = [{"dialogue_id": x} for x in ("a", "a", "b")]
        weights = np.tile([[2, 0], [1, 1], [0, 2], [1, 1]], (exp.REPS // 4, 1))
        result = exp.bootstrap(["a", "b"], weights, sample, [[0], [1], [1]])
        np.testing.assert_allclose(result[:3, 0], [.5, 2/3, 1])


if __name__ == "__main__":
    unittest.main()
