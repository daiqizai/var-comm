"""Run the development study or apply one frozen calibration."""
import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np

from analysis_exp2 import ARMS, Q, REPS, RIDGE, SEED, choose, fit, integrate, report
from stereo import ACTIONS, BUDGET, STATES, digest, measure, preflight


def safe(path):
    path = Path(path)
    if ".." in path.parts or "holdout_locked" in path.parts:
        raise ValueError("forbidden path")
    for component in [*reversed(path.parents), path]:
        if component.is_symlink():
            raise ValueError("symlink not allowed")
    return path


def dump(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write(path, data):
    safe(path).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def validate(scenes, frozen):
    ids = set()
    for s in scenes:
        for k in ("scene_id", "scene_family", "role"):
            if not re.fullmatch(r"[A-Za-z0-9_. -]+", s.get(k, "eval" if k == "role" else "")):
                raise ValueError("unsafe identifier")
        if s["scene_id"] in ids or s.get("disp_scale_thirdsize", 3.) != 3.:
            raise ValueError("duplicate or wrong scale")
        ids.add(s["scene_id"])
        if Path(s["rel_dir"]).is_absolute():
            raise ValueError("absolute scene directory")
        if frozen and (s["scene_id"] in frozen["train_ids"] or
                       s["scene_family"] in frozen["families"] or s.get("role") == "dev_cal"):
            raise ValueError("evaluation overlaps frozen calibration")
    if not ids:
        raise ValueError("empty manifest")
    if not frozen:
        cal = [s for s in scenes if s["role"] == "dev_cal"]
        ev = [s for s in scenes if s["role"] == "dev_eval"]
        if (len(cal), len(ev), len(ids), len({s["scene_family"] for s in scenes})) != (7,8,15,9):
            raise ValueError("unexpected development split")
        if {s["scene_family"] for s in cal} & {s["scene_family"] for s in ev}:
            raise ValueError("family overlap")
        return cal + ev
    return scenes


def main():
    parser = argparse.ArgumentParser()
    for k in ("manifest", "stereo_root", "out_dir", "summary_out"):
        parser.add_argument("--"+k, required=True, type=safe)
    parser.add_argument("--eval_only", action="store_true")
    parser.add_argument("--cal_file", type=safe)
    args = parser.parse_args()
    if args.eval_only != bool(args.cal_file):
        parser.error("use --eval_only and --cal_file together")
    if args.cal_file and args.cal_file.absolute() == args.summary_out.absolute():
        parser.error("summary would overwrite calibration")
    config = dict(experiment="R002-EXP2", schema=1, actions=ACTIONS, states=STATES, p=.5,
                  q=Q, arms=ARMS, budget=BUDGET, ridge=RIDGE, reps=REPS, seed=SEED,
                  cv=cv2.__version__, numpy=np.__version__,
                  source={name: digest(Path(__file__).with_name(name).read_bytes())
                          for name in ("stereo.py", "analysis_exp2.py", "run_exp2.py")})
    signature = digest(dump(config).encode())
    frozen = None
    if args.cal_file:
        frozen = json.loads(args.cal_file.read_bytes())
        if (frozen["protocol"] != signature or frozen["fold"] != "dev_cal"
                or len(frozen["train_ids"]) != 7):
            raise ValueError("incompatible calibration")
    manifest = args.manifest.read_bytes()
    scenes = validate(json.loads(manifest)["scenes"], frozen)
    folders = [safe(args.stereo_root / s["rel_dir"]) for s in scenes]
    for folder in folders:
        for file in ("disp1.png", "view1.png", "view5.png", "dmin.txt"):
            safe(folder / file)
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    prefix = "eval" if frozen else "dev"
    raw = safe(out / (prefix+"_per_sample.jsonl"))
    cal_path = args.cal_file or safe(out / "calibration.json")
    first = preflight(folders[0], scenes[0])
    print("preflight", first, flush=True)
    write(out / (prefix+"_preflight.json"), first)
    if not frozen and not first["passed"]:
        raise ValueError("geometry preflight failed")
    summary = dict(config=config, preflight=first, manifest_sha256=digest(manifest),
                   mode=prefix, tables={}, primary="eval_only" if args.eval_only else "dev_eval",
                   units={"Bad2": "percentage points", "MAE": "pixels"},
                   scoring={"valid": "disp1 > 0 and x >= 96", "bad": "abs(error) > 2",
                            "roi": "union of disjoint 112x112 targets"},
                   inference={"cluster": "scene_family", "interval": "paired percentile 95%",
                              "q_average": "uniform", "scene_average": "equal scene weights",
                              "contrast": "comparator minus Adaptive-True-q",
                              "fixed_D": "D_LL", "fixed_P": "P_A", "independent_P": "NP_A"})
    rows = []
    for i, (scene, folder) in enumerate(zip(scenes, folders)):
        dest = safe(out / (prefix+"_packets") / str(i))
        dest.mkdir(exist_ok=True, parents=True)
        for label in ("AL", "AR", "BL", "BR", "M0", "M1"):
            safe(dest / (label+".bin"))
        r = measure(scene, folder, dest)
        integrate(r)
        r["policies"] = {}
        rows.append(r)
        if not frozen and len(rows) == 7:
            frozen = dict(fit(rows), protocol=signature, fold="dev_cal")
            write(cal_path, frozen)
        print(i+1, scene["scene_id"], r["total_bytes"], flush=True)
    summary["calibration_sha256"] = digest(cal_path.read_bytes())
    main_key = summary["primary"]
    evaluation = rows if args.eval_only else rows[7:]
    for r in evaluation:
        r["policies"][main_key] = choose(r["features"], frozen)
    summary["tables"][main_key] = report(evaluation, main_key)
    summary["verdict"] = summary["tables"][main_key]["verdict"]
    if not args.eval_only:
        key = "dev_explore_lofo"
        folds = {}
        for family in sorted({r["scene_family"] for r in rows}):
            model = fit([r for r in rows if r["scene_family"] != family])
            folds[family] = model["train_ids"]
            for r in rows:
                if r["scene_family"] == family:
                    r["policies"][key] = choose(r["features"], model)
        summary["lofo_training_ids"] = folds
        summary["tables"][key] = report(rows, key)
    raw.write_text("".join(dump(r)+"\n" for r in rows))
    summary["raw_sha256"] = digest(raw.read_bytes())
    write(args.summary_out, summary)
    print(summary["verdict"])


if __name__ == "__main__":
    main()
