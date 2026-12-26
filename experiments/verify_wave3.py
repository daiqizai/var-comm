"""Independent direct-index bootstrap of Wave 3 image scores and stratified summaries."""

import json
import sys
from itertools import product

import numpy as np
import verify_wave2 as audit

METHODS = {
    "4b": [
        "Standard-MIMO-JSCC",
        "RandomSubsetDropout-MIMO-JSCC",
        "SpectrumAgnostic-Prefix-JSCC",
        "Matryoshka-Spectral-MIMO-JSCC",
        "SpecMatched-RandomDropout",
        "TeleMatryoshka-MIMO",
    ],
    "5b": [
        "RawIdentity",
        "RandomOrthogonal16",
        "ChannelPCAOnly",
        "SpatialHaarOnly",
        "JointKLT-EqualStreamPower",
        "JointKLT-NaturalEnergy",
        "JointKLT-ClosedFormMMSEPower",
        "JointKLT-AntiSorted",
    ],
}


def paired_stats(x, b):
    return np.vstack((x.mean(0), audit.ci(b))).T


def verify_macro(result, idx):
    labels = (
        {r["family"] + "/" + r["channel"] for r in result["cells"]}
        if idx == "4b"
        else {
            a + "/" + b
            for a, b in product(["Wiener", "DDIM"], ["all", "Rayleigh", "Kron0.85", "Rician"])
        }
    )
    assert set(result["macro"]) == labels
    for label, values in result["macro"].items():
        cat, channel = label.split("/")
        rows = [
            r
            for r in result["cells"]
            if r.get("receiver", r.get("family")) == cat
            and (channel == "all" or r["channel"] == channel)
        ]
        assert len(rows) == (27 if channel == "all" else 9)
        by_set = []
        for j, dataset in enumerate(sorted({r["dataset"] for r in rows})):
            arrays = []
            for row in rows:
                if row["dataset"] != dataset:
                    continue
                x, methods, keys = audit.read(row)
                arrays.append(x)
            y = np.mean(arrays, axis=0)
            ids = np.random.default_rng(180 + j).integers(len(y), size=(2000, len(y)))
            # Chunked direct indexing is independent of the production counts/BLAS implementation.
            by_set.append(
                np.concatenate(
                    [y.mean(0, keepdims=True)] + [y[b].mean(1) for b in np.array_split(ids, 40)]
                )
            )
        dist = sum(by_set) / 3
        bases = [5, 3] if idx == "4b" else [5, 4]
        assert set(values) == {"scores"} | {methods[i] + " minus comparator" for i in bases}
        for contrast, table in values.items():
            assert list(table) == methods and all(set(t) == set(keys) for t in table.values())
            v = dist
            if contrast != "scores":
                base = methods.index(contrast.removesuffix(" minus comparator"))
                v = dist[:, base, None] - dist
            stats = np.concatenate([v[:1], audit.ci(v[1:])]).transpose(1, 2, 0)
            audit.check(stats, [[table[m][k] for k in keys] for m in methods])


def verify(index):
    path = next(audit.ROOT.glob(f"exp{index}_*.json"))
    result = json.loads(path.read_text())
    assert result["peak_reserved_bytes"] < 14e9
    if index == "4b":
        channels = {
            "norm": ["Balanced", "Moderate", "Rank2", "Rank1"],
            "fixed": ["Balanced", "Moderate", "Rank1"],
            "physical": ["Rayleigh", "Kron0.7", "Kron0.92", "Rician", "Keyhole"],
        }
        grid = {
            (d, f, c, s)
            for f in channels
            for d, c, s in product(["coco120", "test150", "kodak256"], channels[f], [5, 12, 20])
        }
        fields = ["dataset", "family", "channel", "snr"]
        assert [t["name"] for t in result["training"]] == METHODS[index]
        assert (result["seed"], result["batch"], result["steps"], result["train_count"]) == (
            4412,
            24,
            2500,
            4000,
        )
        assert all(
            t["parameters"] == 304544 and t["trace"][-1][0] == 2500 for t in result["training"]
        )
    else:
        fields = ["dataset", "channel", "snr", "receiver"]
        grid = set(
            product(
                ["coco120", "test150", "kodak512"],
                ["Rayleigh", "Kron0.85", "Rician"],
                [0, 6, 12],
                ["Wiener", "DDIM"],
            )
        )
        assert list(result["matrices"]) == METHODS[index]
        for m, matrix in result["matrices"].items():
            q = np.asarray(matrix)
            assert np.max(abs(q @ q.T - np.eye(16))) < 1e-6
            assert abs(sum(result["calibration_power"][m]) - 4) < 2e-6
        joint = np.asarray(result["matrices"]["JointKLT-NaturalEnergy"])
        haar = np.asarray(result["matrices"]["SpatialHaarOnly"])
        # These particular calibrated routes put the same low-pass subspace
        # on the strongest mode. Check independently of the metric comparisons.
        proj_error = np.max(np.abs(joint[:4].T @ joint[:4] - haar[:4].T @ haar[:4]))
        print("First-mode projector max error (FP32 bases)", proj_error)
        assert proj_error < 1e-6
        for i in (4, 6):
            audit.check(joint, result["matrices"][METHODS[index][i]])
        audit.check(
            joint, json.loads((audit.ROOT / "exp5_subband_mimo_diff.json").read_text())["matrix"]
        )
        audit.check(
            joint.reshape(4, 4, 16)[::-1].reshape(16, 16), result["matrices"]["JointKLT-AntiSorted"]
        )
    replay = []
    for row in result["cells"]:
        grid.remove(tuple(row[k] for k in fields))
        assert row["tag"] == "_".join(["e" + index] + [str(row[k]) for k in fields])
        audit.verify_row(row)
        x, methods, metrics = audit.read(row)
        assert methods == METHODS[index] and row["target"] == methods[5]
        base = {"psnr", "grad_rmse", "lpips_alex", "dinov2_cos"}
        if index == "4b":
            assert set(metrics) == base | {"shuffle_" + k for k in base} | {"order_db", "order_mse"}
            delta = x[:, :, metrics.index("psnr")] - x[:, :, metrics.index("shuffle_psnr")]
            audit.check(delta.astype(np.float32).astype(float), x[:, :, metrics.index("order_db")])
            v = x[:, 3] - x[:, 4]
            audit.check(
                [row["equal_minus_matched"][k] for k in metrics],
                paired_stats(v, audit.bootstrap(v)),
            )
            with np.load(
                audit.ROOT / "cache" / (row["tag"].replace("e4b_", "e4_") + ".npz")
            ) as old:
                assert methods[:4] == old["methods"].tolist()
                previous = old["values"][:, :, [old["metrics"].tolist().index(k) for k in metrics]]
                audit.check(x[:, :4], previous)
                replay.append(np.abs(x[:, :4] - previous).max())
            if row["channel"] == "Balanced":
                assert (x[:, :, metrics.index("order_db")] == 0).all()
        else:
            extra = {"prior_" + k for k in base} if row["receiver"] == "Wiener" else set()
            assert set(metrics) == base | {"blind_" + k for k in base} | extra | {
                "p1",
                "p2",
                "p3",
                "p4",
                "active_modes",
            }
            powers = x[:, :, [metrics.index(f"p{k}") for k in range(1, 5)]]
            if row["receiver"] == "DDIM":
                tag = row["tag"].removesuffix("DDIM") + "Wiener"
                w, _, cols = audit.read({"tag": tag})
                audit.check(powers, w[:, :, [cols.index(f"p{k}") for k in range(1, 5)]])
            assert np.min(powers) >= 0 and np.max(abs(powers.sum(2) - 4)) < 2e-5
            audit.check(powers[:, 4], np.ones_like(powers[:, 4]))
            assert np.max(np.abs(powers[:, 3, 0] - powers[:, 5, 0])) < 2e-5
            assert np.max(abs(powers[:, 5] - powers[:, 7, ::-1])) < 2e-5
            audit.check(x[:, :, metrics.index("active_modes")], (powers > 0).sum(2))
            # Batched FP16 inference can differ from Wave 2. Keep this descriptive
            # cross-run comparison separate from the within-run bootstrap audit.
            if row["dataset"] != "coco120" and row["channel"] != "Rician":
                previous_tag = row["tag"].rsplit("_", 1)[0].replace("e5b_", "e5c_")
                old, _, old_keys = audit.read({"tag": previous_tag})
                old_ids = [0, 6] if row["receiver"] == "Wiener" else [1, 7]
                aligned = x[:, [0, 5]][:, :, [metrics.index(k) for k in old_keys]]
                replay.append(np.abs((aligned - old[:, old_ids]).mean(0)).max())
    assert not grid
    print(
        index,
        "Wave 2 max replay difference",
        max(replay),
        "per score" if index == "4b" else "per cell mean",
    )
    verify_macro(result, index)
    assert audit.worst < 1e-11
    print(
        index,
        len(result["cells"]),
        "cells and",
        len(result["macro"]),
        "macro tables verified. Max absolute difference",
        audit.worst,
    )


if __name__ == "__main__":
    for index in sys.argv[1:] or ["4b", "5b"]:
        verify(index)
