"""Check exact experiment grids, counts, finite metrics, CIs and causal controls."""

import json
import sys
from functools import lru_cache
from itertools import product
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
N = {"test150": 150, "coco120": 120, "kodak256": 24, "kodak512": 24}
IMAGES = {"psnr", "grad_rmse", "lpips_alex", "dinov2_cos"}
SHELL = {
    "GlobalNorm+PilotCSI",
    "GlobalNorm+ExplicitPilotMatched",
    "GlobalNorm+CalibratedBayesPayload",
    "Shell+PilotCSI",
    "Shell+ShellCSI",
}
FADE = {
    "Interleaved-StandardLMMSE",
    "Interleaved-CovAwareLMMSE",
    "OrthogonalHaar-Interleaved",
    "CommonFade-PosCorr",
    "RandomGrouping",
    "CommonFade-NegCorr",
    "CommonFade-CovAwareLMMSE",
}


@lru_cache(maxsize=3)
def resample_weights(n):
    """Independent count-matrix implementation of the paired bootstrap."""
    indices = np.random.default_rng(42).integers(n, size=(2000, n))
    return np.array([np.bincount(i, minlength=n) for i in indices], dtype=float) / n


def audit_cache(row, target):
    if "codec" in row:
        if row.get("identical_to_rho_zero"):
            row = dict(row, rho=0.0)
        fields = ("codec", "dataset", "snr", "nmse", "rho", "seed")
        tag = "exp2_" + "_".join(str(row[k]) for k in fields)
    else:
        tag = f"{row['part']}_{row['dataset']}_{row['L']}"
        tag = f"exp1_{tag}_{row['snr']}_{row['nmse']}" if "snr" in row else "clean_" + tag
    with np.load(OUT / "cache" / (tag + ".npz")) as f:
        methods, metrics, x = f["methods"].tolist(), f["metrics"].tolist(), f["values"]
    assert x.shape == (row["n"], len(methods), len(metrics))
    assert set(methods) == set(row["means"])
    ref = x[:, methods.index(target), None]
    estimates = resample_weights(len(x)) @ (ref - x).reshape(len(x), -1)
    ci = np.quantile(estimates, [0.025, 0.975], axis=0).reshape(2, *x.shape[1:])
    for i, name in enumerate(methods):
        np.testing.assert_allclose(
            x[:, i].mean(0), [row["means"][name][m] for m in metrics], atol=1e-11, rtol=0
        )
        if name != target:
            expected = [row["paired_95"][name][m] for m in metrics]
            np.testing.assert_allclose(ci[:, i].T, expected, atol=1e-11, rtol=0)


def verify_row(row, methods, metrics):
    assert row["n"] == N[row["dataset"]]
    assert set(row["means"]) == methods
    target = row["contrast"].split()[0]
    if "--audit-cache" in sys.argv:
        audit_cache(row, target)
    assert set(row["paired_95"]) == methods - {target}
    for name, m in row["means"].items():
        assert set(m) == metrics and np.isfinite(list(m.values())).all()
        if name != target:
            ci = row["paired_95"][name]
            assert set(ci) == metrics
            for a, b in ci.values():
                assert np.isfinite([a, b]).all() and a <= b


def verify_exp1():
    r = json.loads((OUT / "exp1_shell_csi.json").read_text())
    clean = set(product(["frozen"], ["test150", "kodak256"], [8, 16, 32, 64]))
    clean.update(product(["learned"], ["test150", "kodak256", "coco120"], [32]))
    exp = {(*c, s, n) for c in clean for s, n in product((5, 10, 20), (-25, -15, -5))}
    for row in r["clean"]:
        clean.remove((row["part"], row["dataset"], row["L"]))
        labels = (
            {"global", "shell"} if row["part"] == "frozen" else {"global", "shell", "posthoc_shell"}
        )
        verify_row(row, labels, IMAGES | {"ssim", "ms_ssim"})
    for row in r["cells"]:
        exp.remove(tuple(row[k] for k in ("part", "dataset", "L", "snr", "nmse")))
        verify_row(row, SHELL, IMAGES | {"ssim", "ms_ssim", "power_nmse", "amplitude_nmse"})
        for key in ("amplitude_nmse", "power_nmse"):
            assert row["means"]["Shell+PilotCSI"][key] == row["means"]["GlobalNorm+PilotCSI"][key]
    assert not exp and not clean and r["peak_reserved_bytes"] < 14e9
    assert all(trace[-1][0] == 2000 for trace in r["training"].values())
    print("Exp1 verified", len(r["cells"]), "noisy cells,", len(r["clean"]), "clean checks")
    for kind in ("frozen", "learned"):
        cells = [c for c in r["cells"] if c["part"] == kind]
        for length in sorted({c["L"] for c in cells}):
            sub = [c for c in cells if c["L"] == length]
            gain = [c["screen"]["psnr_gain"] for c in sub]
            fusion = [c["screen"]["fusion_gain"] for c in sub]
            print(
                kind,
                length,
                "pass",
                sum(c["screen"]["passes_screen"] for c in sub),
                "PSNR gain min/mean/max",
                np.round([min(gain), np.mean(gain), max(gain)], 4),
                "fusion mean",
                round(np.mean(fusion), 4),
            )


def verify_exp2():
    r = json.loads((OUT / "exp2_common_fade.json").read_text())
    exp = set()
    for model, kodak in (("frozen", "kodak512"), ("global", "kodak256")):
        exp.update(
            product(
                [model],
                ["test150", "coco120", kodak],
                [4, 10, 18, 24],
                ["perfect", -20, -10, -5],
                [0.0, 0.5, 1.0],
            )
        )
    for row in r["cells"]:
        exp.remove(tuple(row[k] for k in ("codec", "dataset", "snr", "nmse", "rho")))
        verify_row(row, FADE, IMAGES | {"diff_mse", "signed_diff_mse"})
        for k in IMAGES | {"diff_mse"}:
            assert row["means"]["CommonFade-PosCorr"][k] == row["means"]["CommonFade-NegCorr"][k]
        for probe in row["pre_eq_sign_probe"].values():
            assert np.isfinite(list(probe.values())).all()
            if row["rho"] == 1 or row["nmse"] == "perfect":
                assert probe["observed"] == probe["predicted"] == 0
    assert not exp and r["peak_reserved_bytes"] < 14e9
    print("Exp2 verified", len(r["cells"]), "cells")
    for model in ("frozen", "global"):
        sub = [c for c in r["cells"] if c["codec"] == model and not c.get("identical_to_rho_zero")]
        gain = [c["screen"]["relative_lpips_gain"] for c in sub]
        print(
            model,
            "unique",
            len(sub),
            "image pass",
            sum(c["screen"]["passes_image_screen"] for c in sub),
            "relative gain min/mean/max",
            np.round([min(gain), np.mean(gain), max(gain)], 4),
        )


if __name__ == "__main__":
    verify_exp1()
    if "--exp1-only" not in sys.argv:
        verify_exp2()
