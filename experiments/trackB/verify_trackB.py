"""Independent B1/B2 audit. No experiment, model or statistics imports."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

BASE = Path("/mnt/pfs/pfs-yc2F4O/modelTeam")
ASSETS = BASE / "liberai-checkpoint/liulu/var_comm/routeB_swin_nq_uclr_20261221/assets"
COCO_DIR = BASE / "code/liulu/public_vision_datasets/coco2017/val2017"
OPENIMAGES_DIR = BASE / "code/liulu/public_vision_datasets/openimages/pos"
EXPECTED_DATASET_SHA256 = {
    "coco120": "0737261fb21b5400cf2031caa11540b65e4e87c08f721cebd0f525ed11b950d0",
    "test150": "e023a43cd8a3d476c40ce4883e82f58994b273be523f840beb508c4e3548c52e",
    "kodak256": "a31f19689cf097a60af8c7ff44fd6a9c00220fe536b0498cb2b66df888c99133",
    "openimages100": "c1e1d8027a792520378c6c30eb71835573ce9dd860dbe58776bce46da37c00c4",
}
OUT = Path(__file__).resolve().parents[2] / "results"
CACHE = OUT / "cache/trackB"
CKPT = OUT / "checkpoints"
B1_RESULT = OUT / "trackB_b1_kappa_matryoshka_3seed.json"
SEEDS = [4412, 5513, 6614]
DATA = {"coco120": 120, "test150": 150, "kodak256": 24, "openimages100": 100}
SNRS = [5, 12, 20]
CHANNELS = ["norm/Balanced", "norm/Moderate", "norm/Rank2", "norm/Rank1",
            "fixed/Moderate", "fixed/Rank1", "physical/Rayleigh", "physical/Kron0.7",
            "physical/Kron0.92", "physical/Rician", "physical/Keyhole"]
PHYSICAL = CHANNELS[6:]
BLOCK = [CHANNELS[i] for i in (0, 6, 8, 10)]
REGIMES = {
    "regime/HighEntropy_BalancedRayleighModerate": [0, 6, 1],
    "regime/MidEntropy_Rank2Kron07FixedMod": [2, 7, 4],
    "regime/LowEntropy_Collapsed5": [3, 5, 8, 9, 10],
    "regime/All11Channels": range(11),
}
STD, ZERO, TWO = "Standard-MIMO", "ZeroFeedback-EqualPrefix", "2Bit-Kappa-Matryoshka"
CORE = [STD, ZERO, TWO]
BITS = [ZERO, "0Bit-ParamMatched", "1Bit-Kappa-Matryoshka", TWO,
        "3Bit-Kappa-Matryoshka", "Continuous-Kappa-Matryoshka"]
METHODS = [STD, "SpecMatched-RandomDropout", "WeakOnly-RandomDropout", ZERO, TWO, BITS[-1]]
PRIMARY = ["psnr", "ms_ssim", "lpips_alex", "dinov2_cos"]
METRICS = PRIMARY + ["shuffle_psnr", "weak_shuffle_psnr", "order_db", "weak_order_db"]


if not __debug__:
    raise RuntimeError("verify_trackB.py must run with assertions enabled (do not use -O / PYTHONOPTIMIZE).")


def compare(actual, expected):
    a, b = np.asarray(actual, float), np.asarray(expected, float)
    if a.shape != b.shape:
        raise AssertionError((a.shape, b.shape))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise AssertionError("Non-finite value encountered during audit")
    err = np.abs(a - b).max()
    if not err < 1e-11:
        raise AssertionError((err, np.unravel_index(np.abs(a - b).argmax(), a.shape)))
    compare.peak = max(compare.peak, float(err))
    compare.count += a.size


def samples(x, seed):
    """Sample images by integer indexing, preserving all paired method columns."""
    rng = np.random.default_rng(seed)
    out = np.empty((2000, *x.shape[1:]), dtype=np.float64)
    for start in range(0, 2000, 50):
        indices = rng.integers(len(x), size=(50, len(x)))
        out[start:start+50] = x[indices].mean(axis=1)
    return out


def intervals(draws):
    return np.moveaxis(np.percentile(draws, [2.5, 97.5], axis=0), 0, -1)


def matrix(mapping, methods=METHODS):
    assert set(mapping) == set(methods)
    assert all(set(mapping[k]) == set(METRICS) for k in methods)
    return [[mapping[m][k] for k in METRICS] for m in methods]


def b1_numbers(row, seeds, draws, macro):
    compare([matrix(v) for v in row["per_seed_means"]], seeds)
    compare(matrix(row["seed_mean"]), seeds.mean(0))
    compare(matrix(row["seed_std"]), seeds.std(0, ddof=1))
    compare(matrix(row["mean_95"]), intervals(draws))
    if not macro:
        assert row["target"] == TWO
        idx = [0, 1, 2, 3, 5]
        compare(matrix(row["paired_95_vs_target"], [METHODS[i] for i in idx]),
                intervals(draws[:, 4:5] - draws[:, idx]))
        return
    pairs = [(a, b) for a in (4, 3) for b in range(6) if a != b] + [(2, 1)]
    assert len(row["contrasts"]) == len(pairs)
    for a, b in pairs:
        contrast = row["contrasts"][METHODS[a] + " minus " + METHODS[b]]
        assert set(contrast) == set(METRICS)
        d = seeds[:, a] - seeds[:, b]
        compare([contrast[k]["mean_95"] for k in METRICS],
                np.column_stack([d.mean(0), intervals(draws[:, a] - draws[:, b])]))
        compare([contrast[k]["seed_std"] for k in METRICS], d.std(0, ddof=1))


def b2_numbers(row, seeds, draws, pairs):
    compare(row["per_seed_means"], seeds)
    i, j = np.asarray(pairs).T
    for entry, s, b in ((row, seeds, draws), (row["paired"], seeds[:, i]-seeds[:, j],
                                              draws[:, i]-draws[:, j])):
        compare(entry["seed_mean"], s.mean(0))
        compare(entry["seed_std"], s.std(0, ddof=1))
        compare(entry["mean_95"], intervals(b))


def table_plan():
    # Independently enumerate levels, base references and adjacent contrasts.
    def sweep(channels, levels):
        labels = [f"{level}/{m}" for level in levels for m in CORE]
        pairs = set()
        for i in range(len(labels)):
            if i % 3 == 2:
                pairs.update([(i, i-1), (i, i-2)])
            if i >= 3:
                pairs.update([(i, i-3), (i, i % 3)])
        return channels, labels, PRIMARY, pairs
    return {
        "b1": (CHANNELS, METHODS, METRICS, None),
        "bit_budget": (CHANNELS, BITS, PRIMARY, {(3, 0), (3, 1), (3, 2), (3, 4), (3, 5), (1, 0)}),
        "ber_sweep": (CHANNELS, [STD, ZERO, "BER=0", "BER=0.05", "BER=0.15"], PRIMARY,
                      {(2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (4, 0), (4, 1), (4, 2)}),
        "semantic_only_aging": sweep(PHYSICAL, [1.0, 0.9, 0.7, 0.0]),
        "joint_precoder_and_semantic_aging": sweep(PHYSICAL, [1.0, 0.9, 0.7, 0.0]),
        "stale_bin_mismatch": (BLOCK, ["current", "q=0", "q=1", "q=2", "q=3"],
                               ["psnr", "lpips_alex"], {(1, 0), (2, 0), (3, 0), (4, 0)}),
        "pilot_csi": sweep(PHYSICAL, ["perfect", "-20", "-10"]),
        "waterfilling": (CHANNELS, CORE, ["eq_"+k for k in PRIMARY] +
                         ["wf_"+k for k in PRIMARY] + ["wf_gain_db"], {(2, 0), (2, 1), (1, 0)}),
        "multi_cbr": sweep(CHANNELS, ["1/24", "1/12", "1/6"]),
    }


def anchors(name, x, ref):
    core = ref[:, :, [0, 3, 4], :4]
    if name == "bit_budget":
        assert np.array_equal(x[:, :, [0, 3, 5]], ref[:, :, [3, 4, 5], :4])
    elif name == "stale_bin_mismatch":
        assert np.array_equal(x[:, :, 0], ref[:, :, 4][:, :, [0, 2]])
    elif name == "waterfilling":
        assert np.array_equal(x[..., :4], core)
        assert np.array_equal(x[..., 8], x[..., 4] - x[..., 0])
    elif name == "multi_cbr":
        assert np.array_equal(x[:, :, 3:6], core)
    else:
        assert np.array_equal(x[:, :, :3], core)


def audit_table(name, table, plan, baseline, signature):
    channels, labels, metrics, pairs = plan
    b1 = name == "b1"
    if b1:
        assert table["methods"] == labels and table["metrics"] == metrics
    else:
        assert table["labels"] == labels and table["metrics"] == metrics
        assert table["channels"] == channels and len(table["pairs"]) == len(pairs)
        assert set(map(tuple, table["pairs"])) == pairs
    raw = {}
    for row in table["cells"]:
        d, s = row["dataset"], row["snr"]
        c = row["family"] + "/" + row["channel"] if b1 else row["channel"]
        key = d, c, s
        prefix = "b1" if b1 else "b2_" + name
        tag = f"{prefix}_{d}_{c.replace('/', '_')}_{s}"
        assert row["tag"] == tag and row["n"] == DATA[d] and key not in raw
        with np.load(CACHE / (tag + ".npz")) as f:
            assert f["seeds"].tolist() == SEEDS and f["metrics"].tolist() == metrics
            assert f["methods" if b1 else "labels"].tolist() == labels
            if not b1:
                assert f["tag"].item() == tag
                assert f["signature"].item() == signature and int(f["peak_reserved_bytes"]) < 18e9
            x = f["values"]
        assert x.shape == (DATA[d], 3, len(labels), len(metrics))
        assert x.dtype == np.float64 and np.isfinite(x).all()
        raw[key] = x
        seeds = x.mean(0)
        draws = samples(x.mean(1), 42)
        if b1:
            assert np.array_equal(x[..., :1] - x[..., 4:6], x[..., 6:])
            if c == CHANNELS[0]:
                assert np.all(x[..., 6:] == 0.)
            b1_numbers(row, seeds, draws, False)
        else:
            anchors(name, x, baseline[key])
            b2_numbers(row, seeds, draws, table["pairs"])
    assert set(raw) == {(d, c, s) for d in DATA for c in channels for s in SNRS}
    groups = {c: [c] for c in channels}
    if channels == CHANNELS:
        groups.update({r: [CHANNELS[i] for i in ids] for r, ids in REGIMES.items()})
    elif channels == PHYSICAL:
        groups["regime/Physical5"] = channels
    else:
        groups["regime/Mismatch4"] = channels
    assert set(table["macro"]) == set(groups)
    for group, members in groups.items():
        row = table["macro"][group]
        assert row["channels"] == members
        means, draws = [], []
        for idx, d in enumerate(DATA):
            # Average conditions before sampling, independently of the runner.
            x = np.stack([raw[d, c, s] for c in members for s in SNRS]).mean(0)
            means.append(x.mean(0))
            draws.append(samples(x.mean(1), 180+idx))
        seeds, boot = np.mean(means, 0), np.mean(draws, 0)
        if b1:
            b1_numbers(row, seeds, boot, True)
        else:
            b2_numbers(row, seeds, boot, table["pairs"])
    print(name, len(raw), "cells", len(groups), "macro tables", flush=True)
    return raw


def b2_input_signature():
    """Reconstruct the B2-v1 byte stream independently of result and cache metadata."""
    digest = hashlib.sha256(b"B2-v1")
    digest.update(B1_RESULT.read_bytes())
    # Each seed contributes nine B2 models and four width-eight B1 anchors.
    groups = [
        ("b2", [BITS[1], BITS[2], BITS[4]]),
        ("cbr4", CORE),
        ("cbr16", CORE),
        ("b1", [*CORE, BITS[-1]]),
    ]
    for seed in SEEDS:
        for prefix, methods in groups:
            for method in methods:
                digest.update((CKPT / f"trackB_{prefix}_{seed}_{method}.pt").read_bytes())
    return digest.hexdigest()


def audit_datasets():
    coco_files = sorted(COCO_DIR.glob("*.jpg"))
    coco_idx = np.random.default_rng(42).permutation(len(coco_files))[:120]
    h_coco = hashlib.sha256()
    for i in coco_idx:
        p = coco_files[i]
        h_coco.update(p.name.encode() + b"\0" + p.read_bytes())
    if h_coco.hexdigest() != EXPECTED_DATASET_SHA256["coco120"]:
        raise AssertionError("COCO val2017 evaluation subset digest mismatch")

    with np.load(ASSETS / "imagenet_clean300.npz") as f:
        x = f["images_u8"][150:300]
        if x.shape != (150, 3, 256, 256):
            raise AssertionError(x.shape)
        if hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() != EXPECTED_DATASET_SHA256["test150"]:
            raise AssertionError("ImageNet test150 digest mismatch")

    kodak_files = sorted((ASSETS / "kodak24").glob("kodim*.png"))
    if len(kodak_files) != 24:
        raise AssertionError(len(kodak_files))
    h_kodak = hashlib.sha256()
    for p in kodak_files:
        h_kodak.update(p.name.encode() + b"\0" + p.read_bytes())
    if h_kodak.hexdigest() != EXPECTED_DATASET_SHA256["kodak256"]:
        raise AssertionError("Kodak24 digest mismatch")

    manifest = json.loads((CACHE / "openimages100_manifest.json").read_text())
    if len(manifest) != 100 or len(set(manifest)) != 100:
        raise AssertionError("Invalid OpenImages100 manifest")
    h_oi = hashlib.sha256()
    for name in manifest:
        h_oi.update(name.encode() + b"\0" + (OPENIMAGES_DIR / name).read_bytes())
    if h_oi.hexdigest() != EXPECTED_DATASET_SHA256["openimages100"]:
        raise AssertionError("OpenImages100 image bytes digest mismatch")


def audit_training(r, b1, result_mtime_ns):
    expected = {(seed, 8, m) for seed in SEEDS for m in (METHODS if b1 else BITS[1:3]+[BITS[4]])}
    if not b1:
        expected.update((seed, w, m) for seed in SEEDS for w in (4, 16) for m in CORE)
    if not (r["steps"] == 2500 and r["batch"] == 24 and 0 < r["peak_reserved_bytes"] < 18e9):
        raise AssertionError("Invalid training hyperparameters or peak memory")
    if not (r["seeds"] == SEEDS and r["snrs"] == SNRS and r["datasets"] == list(DATA)):
        raise AssertionError("Invalid study grid metadata")
    if r["openimages100_sha256"] != hashlib.sha256(
            (CACHE / "openimages100_manifest.json").read_bytes()).hexdigest():
        raise AssertionError("openimages100_sha256 mismatch")
    if len(r["training"]) != len(expected):
        raise AssertionError((len(r["training"]), len(expected)))
    for t in r["training"]:
        seed, w, m = t["seed"], t.get("width", 8), t["name"]
        expected.remove((seed, w, m))
        prefix = ("b1" if b1 else "b2") if w == 8 else f"cbr{w}"
        tag = f"trackB_{prefix}_{seed}_{m}"
        record_path = CACHE / (tag + ".json")
        if t != json.loads(record_path.read_text()):
            raise AssertionError(tag)
        if [v[0] for v in t["trace"]] != [1] + list(range(250, 2501, 250)):
            raise AssertionError(tag)
        if t["peak_reserved_bytes"] > r["peak_reserved_bytes"]:
            raise AssertionError(tag)
        checkpoint = CKPT / (tag+".pt")
        if "checkpoint_sha256" in t:
            if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != t["checkpoint_sha256"]:
                raise AssertionError(tag)
        elif (checkpoint.stat().st_mtime_ns > record_path.stat().st_mtime_ns
              or checkpoint.stat().st_mtime_ns > result_mtime_ns):
            raise AssertionError(f"Checkpoint modified after legacy trace/result: {tag}")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if not all(torch.isfinite(v).all() for v in state.values()):
            raise AssertionError(tag)
        count = sum(v.numel() for v in state.values())
        params = r["parameters"] if b1 else r["parameters"][str(w)]
        if not (t["parameters"] == count == params[m]):
            raise AssertionError(tag)
        if b1 and m != STD:
            compare(t["training_hspec_bin_fractions"], r["training_hspec_bin_fractions"][str(seed)])
    for w in ([8] if b1 else [4, 8, 16]):
        p = r["parameters"] if b1 else r["parameters"][str(w)]
        assert p[STD] == p[ZERO] == {4: 296728, 8: 304544, 16: 320176}[w]
        for m in p:
            extra = p[m] - p[STD]
            assert extra == (2974 if m in BITS[1:] else 0) and extra / p[STD] < 0.015
        if not b1:
            assert r["symbols"][str(w)] == 256**2*w//384


def audit_rotations(r):
    diag = r["cayley_diagnostics"]
    expected = {f"trackB_{'b1' if m in METHODS else 'b2'}_{s}_{m}.pt"
                for m in BITS[1:] for s in SEEDS}
    expected.update(f"trackB_cbr{w}_{s}_{TWO}.pt" for w in (4, 16) for s in SEEDS)
    with np.load(CACHE / "b2_cayley.npz") as f:
        names, q, h = f["names"].tolist(), f["rotations"], f["grid"]
        assert len(names) == len(expected) and set(names) == set(diag["frobenius"]) == expected
        assert q.shape == (21, 101, 4, 4) and h.shape == (101,)
        np.testing.assert_allclose(h, np.linspace(0, 1, 101), rtol=0, atol=1e-7)
        compare(diag["h"], h)
        assert np.max(np.abs(q.swapaxes(-2, -1) @ q - np.eye(4))) < 1e-6
        assert np.max(np.abs(np.linalg.det(q) - 1)) < 1e-6
        assert (q[:, 0] == np.eye(4)).all()
        compare([diag["frobenius"][p] for p in names], np.sqrt(((q-np.eye(4))**2).sum((2, 3))))


def finite(obj):
    if isinstance(obj, dict):
        return all(map(finite, obj.values()))
    if isinstance(obj, list):
        return all(map(finite, obj))
    return not isinstance(obj, float) or np.isfinite(obj)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--b1-only", action="store_true")
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "3" or torch.cuda.device_count() != 1:
        raise AssertionError("verify_trackB.py requires CUDA_VISIBLE_DEVICES=3")
    audit_datasets()
    plan = table_plan()
    baseline = {}
    for study, path in [("B1", B1_RESULT), ("B2", OUT / "trackB_b2_practical_stress.json")]:
        r = json.loads(path.read_text())
        if not finite(r):
            raise AssertionError(study)
        compare.peak = compare.count = 0
        audit_training(r, study == "B1", path.stat().st_mtime_ns)
        if study == "B1":
            baseline = audit_table("b1", r, plan.pop("b1"), {}, None)
        else:
            signature = b2_input_signature()
            assert signature == r["signature"], "B2 input signature differs from installed files"
            audit_rotations(r)
            for name, spec in plan.items():
                table = r["temporal_aging"][name] if name.endswith("_aging") else r[name]
                audit_table(name, table, spec, baseline, signature)
        print(study, compare.count, "numbers, max absolute discrepancy", compare.peak, flush=True)
        if args.b1_only:
            break


if __name__ == "__main__":
    main()
