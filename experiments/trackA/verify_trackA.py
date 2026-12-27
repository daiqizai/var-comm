"""Independent Track A grid, power, transform and direct-index paired bootstrap audit."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "results"
FILES = {
    "a1": "trackA_a1_whitening_and_basis.json",
    "a2": "trackA_a2_robustness_and_scaling.json",
    "a3": "trackA_a3_cross_backbone_vqvae.json",
}
SIZES = {"kodak512": 24, "test150": 150, "coco120": 120, "openimages512": 100, "kodak256": 24}
CHANNELS = ["Rayleigh", "Kron0.85", "Rician"]
SD = ["kodak512", "test150", "coco120", "openimages512"]
VQ = ["test150", "coco120", "kodak256"]
METRICS = ["psnr", "ms_ssim", "lpips_alex", "dinov2_cos"]
BASIS = [
    "RawIdentity16_Nat", "SepHaarPCA16_Nat", "FullKLT16_Nat", "SepDCT4x4PCA64_Nat",
    "SepHaarPCA16_EqCal", "FullKLT16_EqCal", "SepDCT4x4PCA64_EqCal",
]
POWER = [
    "Beta_0.00_EqCal", "Beta_0.25_Cal", "Beta_0.50_Cal", "Beta_0.75_Cal",
    "Beta_1.00_Nat", "MMSE_Waterfill_Cal",
]
ROBUST = ["RawIdentity", "OrthoRoute_Natural", "OrthoRoute_EqCal", "OrthoRoute_MMSECal"]
CROSS = [
    "RawIdentity32_Nat", "RandomOrtho32_Nat", "ChannelKLT32_Nat", "JointKLT128_Nat",
    "JointKLT128_Beta0.50_Cal", "JointKLT128_Beta0.00_EqCal", "JointKLT128_MMSE_Cal",
    "JointKLT128_AntiSorted", "GlobalDCT16xKLT32_Nat", "GlobalDCT16xKLT32_EqCal",
]
BASES = {
    "basis": (BASIS, [4, 1]),
    "sweep_4step": (POWER + ["PerImgEq_BlindCal"], [0, 4]),
    "sweep_steps": (POWER, [0, 4]),
    "scaling": (ROBUST, [2, 1]),
    "csi": (ROBUST, [2, 1]),
    "": (CROSS, [3, 5]),
}
TABLES = {"a1": ["basis", "sweep_4step", "sweep_steps"], "a2": ["scaling", "csi"], "a3": [""]}
worst = 0.


def _require(cond, msg="Audit check failed"):
    if not cond:
        raise AssertionError(msg)


def check(expected, actual):
    global worst
    a, b = np.asarray(expected), np.asarray(actual)
    _require(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all())
    diff = float(np.max(np.abs(a - b)))
    _require(diff < 1e-11, diff)
    worst = max(worst, diff)


def verify_bases(result, study):
    matrices = result["matrices"]
    if study == "a3":
        dims = dict.fromkeys(["RawIdentity32", "RandomOrtho32", "ChannelKLT32",
                              "JointKLT128", "JointKLT128_AntiSorted"], 128)
        dims["GlobalDCT16xKLT32"] = 8192
        _require(result["seed_random_orthogonal"] == 31415)
        _require(set(result["clean"]) == set(VQ))
        for clean in result["clean"].values():
            _require(set(clean) == {"continuous", "msvq"})
            for stats in clean.values():
                _require(set(stats) == set(METRICS) and np.isfinite(list(stats.values())).all())
    else:
        dims = dict.fromkeys(["RawIdentity16", "SpatialHaar16", "SepHaarPCA16",
                              "FullKLT16", "FullKLT16_Centered"], 16)
        dims.update(SepDCT4x4PCA64=64, FullKLT64=64)
    _require(set(matrices) == set(dims))

    def orthogonal(values, n):
        q = np.asarray(values)
        _require(q.shape == (n, n))
        err = np.abs(q @ q.T - np.eye(n)).max()
        _require(err < 1e-5)
        return err

    errors = []
    for key, n in dims.items():
        q = matrices[key]
        if n == 8192:
            # A row permutation of a Kronecker product. Bound the full Gram error.
            _require(sorted(q["order"]) == list(range(n)))
            a, d = orthogonal(q["channel"], 32), orthogonal(q["dct"], 16)
            errors.append((1 + a) * (1 + d)**2 - 1)
        else:
            errors.append(orthogonal(q, n))
    if study == "a3":
        joint = np.asarray(matrices["JointKLT128"])
        check(joint.reshape(4, 32, 128)[::-1].reshape(128, 128), matrices["JointKLT128_AntiSorted"])
    else:
        for label, diag in result["first_stream"].items():
            a, b = (np.asarray(matrices[k]) for k in label.split("/"))
            k = len(a) // 4
            check(np.linalg.norm(a[:k].T @ a[:k] - b[:k].T @ b[:k]), diag["projector_frobenius"])
            check(np.linalg.svd(a[:k] @ b[:k].T, compute_uv=False),
                  np.cos(np.deg2rad(diag["principal_angles_deg"])))
    powers = result["calibration_power"]
    if study == "a3":
        powers = {"4": powers}
    _require(set(powers) == ({"2", "4", "8"} if study == "a2" else {"4"}))
    for m, entries in powers.items():
        _require(set(entries) == set(matrices))
        for diag in entries.values():
            lam = np.asarray(diag["lam"])
            _require(lam.shape == (int(m),) and lam.min() > 0)
            check(lam.sum(), int(m))
            check(100 * lam / int(m), diag["relative_pct"])
            for field in ("energy_pct", "centered_pct"):
                pct = np.asarray(diag[field])
                _require(pct.shape == lam.shape and pct.min() >= 0)
                check(pct.sum(), 100)
        if study != "a3":
            for full, sep in [("FullKLT16", "SepHaarPCA16"), ("FullKLT64", "SepDCT4x4PCA64")]:
                _require(entries[full]["energy_pct"][0] >= entries[sep]["energy_pct"][0] - 1e-10)
    _require(max(errors) < 1e-5)
    print(study, "max Gram error bound", max(errors))


def grid(study, table):
    ds = {"a1": SD, "a2": SD[:3], "a3": VQ}[study]
    channels = CHANNELS[:2] if table == "sweep_steps" else CHANNELS
    receivers = ["Wiener", "DDIM_S4"]
    if table == "sweep_steps":
        receivers += ["DDIM_S2", "DDIM_S8", "DDIM_S12"]
    if study == "a3":
        receivers = ["Continuous_Wiener", "MSVQ_Wiener", "MSVQ_Unshrunk"]
    snrs = [6, 12] if table == "csi" else [0, 6, 12]
    csi = ["perfect", -20, -15, -10] if table == "csi" else ["perfect"]
    antennas = [2, 4, 8] if table == "scaling" else [4]
    seeds = range(3) if study == "a2" else [0]
    return set(product(ds, channels, snrs, receivers, antennas, csi, seeds))


def labels(table, row):
    prefix = row["receiver"] + "/"
    if table == "scaling":
        prefix += "M" + str(row["m_ant"]) + "_"
    if table == "csi":
        prefix += "nmse_" + str(row["csi_nmse_db"]) + "_"
    yield prefix + row["channel"]
    yield prefix + "all"
    if table not in ("basis", ""):
        yield prefix + "snr" + str(row["snr"])


def bootstrap(y, seed):
    ids = np.random.default_rng(seed).integers(len(y), size=(2000, len(y)))
    return np.concatenate([y[b].mean(1) for b in np.array_split(ids, 40)])


def ci(samples):
    return np.percentile(samples, [2.5, 97.5], axis=0).transpose(1, 2, 0)


def compare(table, methods, metrics, expected):
    _require(list(table) == methods)
    _require(all(set(row) == set(metrics) for row in table.values()))
    check(expected, [[table[m][k] for k in metrics] for m in methods])


def verify_cell(row, methods, target):
    with np.load(ROOT / "cache" / (row["tag"] + ".npz")) as f:
        x = f["values"]
        keys = f["metrics"].tolist()
        _require(f["methods"].tolist() == methods)
    m = row["m_ant"]
    _require(keys == METRICS + [f"p{i+1}" for i in range(m)] + ["active_modes"])
    _require(row["n"] == SIZES[row["dataset"]] and row["target"] == methods[target])
    _require(x.dtype == np.float64 and x.shape == (row["n"], len(methods), len(keys)))
    _require(np.isfinite(x).all())
    if "values_sha256" in row:
        digest = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
        _require(digest == row["values_sha256"], row["tag"])
    p = x[:, :, 4:-1]
    _require(p.min() >= -1e-6 and abs(p.sum(2) - m).max() < 1e-4)
    check((p > 0).sum(2), x[:, :, -1])
    if "PerImgEq_BlindCal" in methods:
        _require(abs(p[:, -1] - 1).max() < 1e-5)
    if methods == CROSS:
        _require(abs(p[:, 3] - p[:, 7, ::-1]).max() < 1e-5)
    b = bootstrap(x, 42)
    compare(row["means"], methods, keys, x.mean(0))
    compare(row["mean_95"], methods, keys, ci(b))
    others = [i for i in range(len(methods)) if i != target]
    compare(row["paired_95"], [methods[i] for i in others], keys,
            ci(b[:, target, None] - b[:, others]))
    return x, keys


def verify_macro(table, datasets, methods, keys, targets, seeded):
    estimates, draws, seed_means = [], [], []
    for j, ds in enumerate(sorted(datasets)):
        rows = datasets[ds]
        y = np.mean([x for _, x in rows], axis=0)
        estimates.append(y.mean(0))
        draws.append(bootstrap(y, 180 + j))
        if seeded:
            seed_means.append([np.mean([x.mean(0) for s, x in rows if s == seed], axis=0)
                               for seed in range(3)])
    avg, dist = np.mean(estimates, axis=0), np.mean(draws, axis=0)
    _require(set(table) == ({"scores"} | {methods[i] + " minus comparator" for i in targets}
                            | ({"seed_std"} if seeded else set())))
    if seeded:
        std = np.std(np.mean(seed_means, axis=0), axis=0, ddof=1)
        compare(table["seed_std"], methods, keys, std)
    for i in [None, *targets]:
        name, mean, samples = "scores", avg, dist
        if i is not None:
            name = methods[i] + " minus comparator"
            mean, samples = avg[i] - avg, dist[:, i, None] - dist
        triples = np.concatenate([mean[:, :, None], ci(samples)], axis=-1)
        compare(table[name], methods, keys, triples)


def verify(study):
    global worst
    worst = 0.
    result = json.loads((ROOT / FILES[study]).read_text())
    _require(0 < result["peak_reserved_bytes"] <= 18_000_000_000)
    _require(result["calibration"] == 240)
    verify_bases(result, study)
    tags = set()
    seen = {}
    total = 0
    for table in TABLES[study]:
        prefix = table + "_" if table else ""
        rows, macro = result[prefix + "cells"], result[prefix + "macro"]
        expected = grid(study, table)
        methods, targets = BASES[table]
        groups = defaultdict(lambda: defaultdict(list))
        schemas = {}
        powers = {}
        for r in rows:
            ds, seed = r["dataset"], r.get("seed", 0)
            if study == "a2":
                _require("seed" in r)
            key = (ds, r["channel"], r["snr"], r["receiver"], r["m_ant"], r["csi_nmse_db"], seed)
            expected.remove(key)
            offset = 1000 * seed + (VQ if study == "a3" else SD).index(ds)
            _require((r["ch_seed"], r["noise_seed"]) == (600 + offset, 321 + offset))
            tag = r["tag"]
            if study == "a3":
                expected_tag = f"trackA_a3_{ds}_{r['channel']}_{r['snr']}_{r['receiver']}"
            else:
                expected_tag = (
                    f"trackA_{study}_{table}_{ds}_M{r['m_ant']}_{r['channel']}_"
                    f"{r['snr']}_{r['csi_nmse_db']}_seed{seed}_{r['receiver']}"
                )
            _require(tag == expected_tag, (tag, expected_tag))
            _require(Path(tag).name == tag and tag not in tags)
            tags.add(tag)
            x, metrics = verify_cell(r, methods, targets[0])
            # Decoder selection cannot change the transmitted packet.
            packet = key[:3] + key[4:]
            ref_powers = powers.setdefault(packet, x[:, :, 4:])
            check(ref_powers, x[:, :, 4:])
            # Repeated settings in two tables must share scores exactly.
            if study == "a1" and table == "basis":
                seen[key] = x[:, [4, 1]]
            elif table == "sweep_4step":
                check(seen[key], x[:, [0, 4]])
                seen[key] = x[:, :6]
            elif table == "sweep_steps" and key in seen:
                check(seen[key], x)
            elif table == "scaling" and key[4] == 4:
                seen[key] = x
            elif table == "csi" and key[5] == "perfect":
                check(seen[key], x)
            for label in labels(table, r):
                expected_metrics = schemas.setdefault(label, metrics)
                _require(expected_metrics == metrics)
                groups[label][ds].append((seed, x))
        _require(not expected, expected)
        _require(set(groups) == set(macro))
        for label, datasets in groups.items():
            verify_macro(macro[label], datasets, methods, schemas[label], targets, study == "a2")
        total += len(macro)
    print(study, len(tags), "cells and", total, "macro tables verified. Peak reserved bytes",
          result["peak_reserved_bytes"], "max absolute difference", worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=FILES)
    args = parser.parse_args()
    for name in ([args.only] if args.only else FILES):
        verify(name)
