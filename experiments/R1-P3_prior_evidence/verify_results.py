"""CPU replay from published CSV and JSON alone, including independent metric checks."""
import sys
sys.dont_write_bytecode = True
import hashlib
import json
from pathlib import Path

from run_experiment import analyze, difference
import numpy as np
import pandas as pd
from scipy.special import expit


def verify(folder):
    table_path = folder / "per_template_results.csv"
    audit = json.loads((folder / "sanity_check.json").read_text())
    result = json.loads((folder / "summary.json").read_text())
    assert hashlib.sha256(table_path.read_bytes()).hexdigest() == audit["csv_sha256"]
    data = pd.read_csv(table_path, float_precision="round_trip")
    assert len(data) == audit["rows"]
    expected = list(range(1000, 1060))
    expected += list(range(2000, 2060) if result["split"] == "val" else range(10000, 10080))
    assert audit["actual_seeds"] == expected
    maximum = 0.
    direct = 0.
    for name in ["SD15", "MLP"]:
        frame = data.loc[data.receiver_id == name].reset_index(drop=True)
        assert frame.seed.tolist() == np.repeat(expected, 30).tolist()
        assert not frame.duplicated(["seed", "fact", "k", "m"]).any()
        if name == "SD15":
            for prefix, col in [("", "raw"), ("zero_", "raw_zero")]:
                # Sum the eight differences separately from the main pipeline.
                contrast = sum(frame[f"{prefix}sse_0_{j}"] - frame[f"{prefix}sse_1_{j}"]
                               for j in range(150, 851, 100)) / 8
                direct = max(direct, abs(contrast - frame[col]).max())
        replay = frame.copy()
        estimates = analyze(replay)
        maximum = max(maximum, difference(estimates, result[name]))
        for col in frame.select_dtypes("number"):
            assert frame[col].isna().equals(replay[col].isna())
            maximum = max(maximum, (frame[col] - replay[col]).abs().fillna(0).max())
        test = frame[frame.split == result["split"]]
        for model, metrics in result[name]["factual"]["metrics"].items():
            logits = test["factual_" + model].to_numpy()
            labels = test.fact.to_numpy()
            signed = (2 * labels - 1) * logits
            prob = expit(logits)
            ece = 0.
            bins = np.clip(np.floor(prob * 10), 0, 9)
            for i in range(10):
                valid = bins == i
                ece += abs((prob[valid] - labels[valid]).sum()) / len(test)
            computed = dict(NLL=np.logaddexp(0, -signed).mean(),
                            Brier=np.mean((prob - labels)**2),
                            accuracy=np.mean((signed > 0) + .5 * (signed == 0)), ECE=ece)
            for key, value in computed.items():
                direct = max(direct, abs(value - metrics[key]["value"]))
        # The unsent B is neutral with a fair binary target, so expected hit rate is 1/2.
        eligible = test[test.sender_trial == 1]
        assert (eligible["accuracy_Explicit-1Bit-Bypass"] == .75).all()
        for rule in ["accuracy", "logloss", "logloss_fixed"]:
            for policy, record in result[name]["sender"]["pooled"][rule].items():
                if "value" in record:
                    direct = max(direct, abs(eligible[rule + "_" + policy].mean() - record["value"]))
    print(f"Full replay max_abs_diff={maximum:.3g}, independent checks max_abs_diff={direct:.3g}")
    assert max(maximum, direct) < 1e-12


if __name__ == "__main__":
    verify(Path("phase5" if "--confirm" in sys.argv else "."))
