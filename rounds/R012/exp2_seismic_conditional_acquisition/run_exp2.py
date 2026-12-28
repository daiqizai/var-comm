"""R012-EXP2 development evaluation. Only manifest-listed files are opened."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy

from evaluate import evaluate
from models import early_state, fit, freeze, predict, quantize
from mseed_causal import DEV_SHA, FEATURES, extract, manifest
from selftest import causality, selftest
from theory import verify


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")


def main():
    if not __debug__ or not sys.dont_write_bytecode:
        raise RuntimeError("Use -B and enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-splits", required=True, type=Path)
    parser.add_argument("--mseed-dir", required=True, type=Path)
    args = parser.parse_args()
    checks = selftest()
    splits, gamma = manifest(args.dev_splits)
    results = Path(__file__).resolve().parent/"results"
    results.mkdir(exist_ok=True)
    audit = {}

    def load(key):
        stats = Counter()
        x, y, waves = extract(splits[key], args.mseed_dir, gamma, stats)
        audit[key] = dict(stats, positives=int(y.sum()))
        return (x, y), waves

    train, train_waves = load("dev_train")
    cal, cal_waves = load("dev_cal")
    f = freeze(fit(train, cal), results)
    x = train[0]
    cert = verify(early_state(x[:,:6], f)[0], quantize(predict(x, f, "l")))
    write(results/"theory_certificate.json", cert)
    (xeval, yeval), eval_waves = load("dev_eval")
    checks["real"] = causality(train_waves+cal_waves+eval_waves, f)
    summary = evaluate(xeval, yeval, splits["dev_eval"], f, results,
                       audit["dev_eval"].get("overlap_ids", []))
    summary.update(experiment="R012-EXP2", dataset="DS-044", dev_sha256=DEV_SHA,
                   gamma=gamma, feature_order=FEATURES, waveform_audit=audit,
                   selftest=checks, theory_E_max=cert["E_max"],
                   model={k:v.tolist() for k,v in f.items() if v.size <= 3 or k in ("matched","static")},
                   runtime=dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__),
                   code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(Path(__file__).parent.glob("*.py"))})
    write(results/"dev_summary.json", summary)
    print(json.dumps({key:summary[key] for key in ("G","V_b","rho_switch","G_req","bootstrap",
          "gates","unlock_holdout","selftest","negative_controls")}, indent=2))


if __name__ == "__main__":
    main()
