"""A2. Paired three-seed antenna scaling and additive CSI-error sweeps."""

import argparse
from itertools import product

from trackA_orthoroute.common import CHANNELS, OUT, SNRS
from trackA_orthoroute.sd_study import Condition, Table, groups, run

FILE = OUT / "trackA_a2_robustness_and_scaling.json"
DATASETS = ("kodak512", "test150", "coco120")
SEEDS = (0, 1, 2)
METHODS = {
    "RawIdentity": ("RawIdentity16", "beta", 1.),
    "OrthoRoute_Natural": ("SepHaarPCA16", "beta", 1.),
    "OrthoRoute_EqCal": ("SepHaarPCA16", "beta", 0.),
    "OrthoRoute_MMSECal": ("SepHaarPCA16", "mmse_cal", None),
}
TARGETS = ("OrthoRoute_EqCal", "OrthoRoute_Natural")
TABLES = {k: Table(METHODS, TARGETS) for k in ("scaling", "csi")}


def plan():
    settings = {}
    for m, ch, snr, seed in product((2, 4, 8), CHANNELS, SNRS, SEEDS):
        settings[Condition(m, ch, snr, seed=seed)] = ["scaling"]
    for ch, snr, csi, seed in product(CHANNELS, (6, 12), ("perfect", -20, -15, -10), SEEDS):
        settings.setdefault(Condition(4, ch, snr, csi, seed), []).append("csi")
    return settings


def group_fn(table, row):
    prefix = f"M{row['m_ant']}_" if table == "scaling" else f"nmse_{row['csi_nmse_db']}_"
    return groups(row, prefix)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    run("a2", FILE, DATASETS, plan(), TABLES, group_fn, parser.parse_args().resume)
