"""A1. Paired basis, deterministic whitening and DDIM step-count sweeps."""

import argparse
from itertools import product

from trackA_orthoroute.common import CHANNELS, OUT, SNRS
from trackA_orthoroute.sd_study import Condition, Table, groups, run

FILE = OUT / "trackA_a1_whitening_and_basis.json"
DATASETS = ("kodak512", "openimages512", "test150", "coco120")
SEP = "SepHaarPCA16"
BASIS = {
    name + suffix: (name, "beta", beta)
    for suffix, beta in [("_Nat", 1.), ("_EqCal", 0.)]
    for name in ("RawIdentity16", SEP, "FullKLT16", "SepDCT4x4PCA64")
    if name != "RawIdentity16" or beta == 1.
}
POWER = {
    "Beta_0.00_EqCal": (SEP, "beta", 0.),
    "Beta_0.25_Cal": (SEP, "beta", .25),
    "Beta_0.50_Cal": (SEP, "beta", .5),
    "Beta_0.75_Cal": (SEP, "beta", .75),
    "Beta_1.00_Nat": (SEP, "beta", 1.),
    "MMSE_Waterfill_Cal": (SEP, "mmse_cal", None),
}
TARGETS = ("Beta_0.00_EqCal", "Beta_1.00_Nat")
TABLES = {
    "basis": Table(BASIS, (SEP + "_EqCal", SEP + "_Nat")),
    "sweep_4step": Table({**POWER, "PerImgEq_BlindCal": (SEP, "per_img_eq_blind_cal", None)},
                         TARGETS),
    "sweep_steps": Table(POWER, TARGETS, ("Wiener", "DDIM_S2", "DDIM_S4", "DDIM_S8", "DDIM_S12")),
}


def plan():
    return {
        Condition(4, ch, snr): list(TABLES) if ch != "Rician" else ["basis", "sweep_4step"]
        for ch, snr in product(CHANNELS, SNRS)
    }


def group_fn(table, row):
    return groups(row, snr=table != "basis")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    run("a1", FILE, DATASETS, plan(), TABLES, group_fn, parser.parse_args().resume)
