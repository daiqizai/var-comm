#!/usr/bin/env python3
"""Prepare and certify zero-overlap dev_only vs holdout_locked splits for R002.

Enforces physical source-unit clustering:
- EXP-1 (LibriSpeech dev-clean-2): grouped strictly by speaker_id.
- EXP-2 (Middlebury Stereo 2005+2006): grouped strictly by physical scene_family.
- EXP-3 (ChartQA raw PNG images): grouped strictly by R001's underlying table_sha256
  boundary (omitting CSV paths so sender/receiver only ever see raw PNG pixels).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_key(tag: str, item_id: str) -> str:
    return hashlib.sha256(f"R002::{tag}::{item_id}".encode("utf-8")).hexdigest()


def prepare_exp2(state_dir: Path, out_repo_dir: Path) -> dict:
    scenes_root = state_dir / "datasets" / "middlebury_stereo" / "scenes"
    disp_paths = sorted(glob.glob(str(scenes_root / "*" / "*" / "disp1.png")))
    if len(disp_paths) < 20:
        raise RuntimeError(f"Expected >=20 Middlebury scenes, found {len(disp_paths)}")

    records = []
    families: dict[str, list[dict]] = {}
    for dp_str in disp_paths:
        dp = Path(dp_str)
        sdir = dp.parent
        scene_id = sdir.parent.name  # e.g. 2006_Baby1
        year, raw_name = scene_id.split("_", 1)
        family = re.sub(r"\d+$", "", raw_name)  # Baby1..3 -> Baby
        v1 = sdir / "view1.png"
        v5 = sdir / "view5.png"
        dp5 = sdir / "disp5.png"
        dmin_path = sdir / "dmin.txt"
        dmin = int(dmin_path.read_text().strip()) if dmin_path.exists() else 0
        rec = {
            "scene_id": scene_id,
            "year": year,
            "scene_name": raw_name,
            "scene_family": family,
            "rel_dir": str(sdir.relative_to(state_dir / "datasets" / "middlebury_stereo")),
            "dmin": dmin,
            "disp_scale_thirdsize": 3.0,
            "view1_sha256": sha256_file(v1),
            "view5_sha256": sha256_file(v5),
            "disp1_sha256": sha256_file(dp),
            "disp5_sha256": sha256_file(dp5) if dp5.exists() else None,
        }
        records.append(rec)
        families.setdefault(family, []).append(rec)

    ordered_fams = sorted(families.keys(), key=lambda f: det_key("EXP2_FAM", f))
    # Greedy balanced family assignment targeting ~55% dev_explore, ~45% holdout_locked
    dev_fams, hold_fams = [], []
    dev_recs, hold_recs = [], []
    target_dev = int(round(len(records) * 0.56))
    for fam in ordered_fams:
        grp = sorted(families[fam], key=lambda r: r["scene_id"])
        if len(dev_recs) + len(grp) <= target_dev or len(dev_fams) < 8:
            dev_fams.append(fam)
            dev_recs.extend(grp)
        else:
            hold_fams.append(fam)
            hold_recs.extend(grp)

    # Inside dev_explore, designate first 3 families (~5 scenes) as dev_cal and rest as dev_eval
    cal_fams = set(dev_fams[:3])
    for r in dev_recs:
        r["role"] = "dev_cal" if r["scene_family"] in cal_fams else "dev_eval"
    for r in hold_recs:
        r["role"] = "holdout_confirm"

    # Zero-overlap assertions
    assert set(dev_fams).isdisjoint(set(hold_fams))
    for field in ("scene_id", "scene_family", "view1_sha256", "view5_sha256", "disp1_sha256"):
        s_dev = {r[field] for r in dev_recs}
        s_hold = {r[field] for r in hold_recs}
        inter = s_dev & s_hold
        if inter:
            raise AssertionError(f"EXP-2 overlap in {field}: {inter}")

    dev_dir = state_dir / "splits" / "R002" / "dev_only"
    hold_dir = state_dir / "splits" / "R002" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_man = {
        "experiment": "R002-EXP2",
        "split": "dev_explore",
        "n_scenes": len(dev_recs),
        "n_cal_scenes": sum(1 for r in dev_recs if r["role"] == "dev_cal"),
        "n_eval_scenes": sum(1 for r in dev_recs if r["role"] == "dev_eval"),
        "n_families": len(dev_fams),
        "families": dev_fams,
        "scenes": dev_recs,
    }
    hold_man = {
        "experiment": "R002-EXP2",
        "split": "holdout_confirm",
        "n_scenes": len(hold_recs),
        "n_families": len(hold_fams),
        "families": hold_fams,
        "scenes": hold_recs,
    }
    dev_path = dev_dir / "exp2_dev_manifest.json"
    hold_path = hold_dir / "exp2_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R002-EXP2",
        "dataset": "Middlebury Stereo 2005+2006 Official ThirdSize 2-Views",
        "independent_unit": "scene_family (and scene_id)",
        "total_scenes": len(records),
        "total_families": len(ordered_fams),
        "dev_scenes": len(dev_recs),
        "dev_cal_scenes": dev_man["n_cal_scenes"],
        "dev_eval_scenes": dev_man["n_eval_scenes"],
        "dev_families": len(dev_fams),
        "holdout_scenes": len(hold_recs),
        "holdout_families": len(hold_fams),
        "scene_id_overlap": 0,
        "scene_family_overlap": 0,
        "image_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (out_repo_dir / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp1(state_dir: Path, out_repo_dir: Path) -> dict:
    root = state_dir / "datasets" / "librispeech_mini" / "LibriSpeech" / "dev-clean-2"
    flacs = sorted(root.glob("*/*/*.flac"))
    if len(flacs) < 200:
        raise RuntimeError(f"Expected >=200 FLAC files in dev-clean-2, found {len(flacs)}")

    by_spk: dict[str, list[dict]] = {}
    for fp in flacs:
        spk = fp.parents[1].name
        chap = fp.parent.name
        utt_id = fp.stem
        rec = {
            "utterance_id": utt_id,
            "speaker_id": spk,
            "chapter_id": chap,
            "rel_flac": str(fp.relative_to(state_dir / "datasets" / "librispeech_mini")),
            "audio_sha256": sha256_file(fp),
            "bytes": fp.stat().st_size,
        }
        by_spk.setdefault(spk, []).append(rec)

    ordered_spks = sorted(by_spk.keys(), key=lambda s: det_key("EXP1_SPK", s))
    n_spk = len(ordered_spks)
    n_cal = max(4, int(round(n_spk * 0.23)))
    n_eval = max(6, int(round(n_spk * 0.39)))
    cal_spks = ordered_spks[:n_cal]
    eval_spks = ordered_spks[n_cal:n_cal + n_eval]
    hold_spks = ordered_spks[n_cal + n_eval:]
    assert len(hold_spks) >= 6

    dev_utts, hold_utts = [], []
    for s in cal_spks:
        for r in sorted(by_spk[s], key=lambda x: x["utterance_id"]):
            r["role"] = "dev_cal"
            dev_utts.append(r)
    for s in eval_spks:
        for r in sorted(by_spk[s], key=lambda x: x["utterance_id"]):
            r["role"] = "dev_eval"
            dev_utts.append(r)
    for s in hold_spks:
        for r in sorted(by_spk[s], key=lambda x: x["utterance_id"]):
            r["role"] = "holdout_confirm"
            hold_utts.append(r)

    assert (set(cal_spks) | set(eval_spks)).isdisjoint(set(hold_spks))
    for field in ("speaker_id", "utterance_id", "audio_sha256"):
        assert {r[field] for r in dev_utts}.isdisjoint({r[field] for r in hold_utts})

    dev_dir = state_dir / "splits" / "R002" / "dev_only"
    hold_dir = state_dir / "splits" / "R002" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_man = {
        "experiment": "R002-EXP1",
        "split": "dev_explore",
        "cal_speakers": cal_spks,
        "eval_speakers": eval_spks,
        "n_cal_utterances": sum(1 for r in dev_utts if r["role"] == "dev_cal"),
        "n_eval_utterances": sum(1 for r in dev_utts if r["role"] == "dev_eval"),
        "utterances": dev_utts,
    }
    hold_man = {
        "experiment": "R002-EXP1",
        "split": "holdout_confirm",
        "holdout_speakers": hold_spks,
        "n_utterances": len(hold_utts),
        "utterances": hold_utts,
    }
    dev_path = dev_dir / "exp1_dev_manifest.json"
    hold_path = hold_dir / "exp1_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R002-EXP1",
        "dataset": "OpenSLR 31 Mini-LibriSpeech dev-clean-2",
        "independent_unit": "speaker_id",
        "total_speakers": n_spk,
        "dev_cal_speakers": len(cal_spks),
        "dev_eval_speakers": len(eval_spks),
        "holdout_speakers": len(hold_spks),
        "dev_cal_utterances": dev_man["n_cal_utterances"],
        "dev_eval_utterances": dev_man["n_eval_utterances"],
        "holdout_utterances": len(hold_utts),
        "speaker_id_overlap": 0,
        "utterance_id_overlap": 0,
        "audio_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (out_repo_dir / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp3(state_dir: Path, out_repo_dir: Path) -> dict:
    r1_dev = json.loads((state_dir / "splits" / "R001" / "dev_only" / "exp3_dev_manifest.json").read_text())
    r1_hold = json.loads((state_dir / "splits" / "R001" / "holdout_locked" / "exp3_holdout_manifest.json").read_text())
    png_root = state_dir / "datasets" / "chartqa_png"

    def extract_items(src_man: dict, is_dev: bool) -> list[dict]:
        rows_in = src_man.get("questions") or src_man.get("items") or src_man.get("records")
        if rows_in is None:
            # inspect dict values for list of dicts
            for v in src_man.values():
                if isinstance(v, list) and v and isinstance(v[0], dict) and "query" in v[0]:
                    rows_in = v
                    break
        if not rows_in:
            raise RuntimeError("Could not locate question list in R001 exp3 manifest")

        png_hash_cache: dict[Path, str] = {}
        out = []
        for r in rows_in:
            sub = r.get("source_split") or ("val" if str(r.get("qa_id", "")).startswith("val") else "test")
            imgname = r.get("imgname") or f"{r['table_stem']}.png"
            p = png_root / sub / "png" / imgname
            if not p.exists():
                alt = png_root / ("test" if sub == "val" else "val") / "png" / imgname
                if alt.exists():
                    p = alt
                else:
                    continue
            if p not in png_hash_cache:
                png_hash_cache[p] = sha256_file(p)
            t_sha = r["table_sha256"]
            cluster_id = hashlib.sha256(f"CLUSTER::{t_sha}".encode()).hexdigest()[:16]
            role = "holdout_confirm"
            if is_dev:
                role = "dev_cal" if int(det_key("EXP3_CAL", t_sha)[:4], 16) < int(0.28 * 65536) else "dev_eval"
            out.append({
                "qa_id": r["qa_id"],
                "query": r["query"],
                "label": r["label"],
                "png_relpath": str(p.relative_to(png_root)),
                "png_sha256": png_hash_cache[p],
                "table_cluster_id": cluster_id,
                "role": role,
            })
        return out

    dev_items = extract_items(r1_dev, is_dev=True)
    hold_items_raw = extract_items(r1_hold, is_dev=False)
    # Remove any holdout item whose raw PNG bytes (png_sha256) collided with an already-seen R001 dev image
    dev_png_hashes = {r["png_sha256"] for r in dev_items}
    removed_hold_collisions = [r["qa_id"] for r in hold_items_raw if r["png_sha256"] in dev_png_hashes]
    hold_items = [r for r in hold_items_raw if r["png_sha256"] not in dev_png_hashes]
    if removed_hold_collisions:
        print(f"Removed {len(removed_hold_collisions)} holdout QA items sharing identical png_sha256 with R001 dev: {removed_hold_collisions}")
    if len(dev_items) < 800 or len(hold_items) < 800:
        raise RuntimeError(f"Insufficient PNG-matched ChartQA items: dev={len(dev_items)}, hold={len(hold_items)}")

    for field in ("table_cluster_id", "png_sha256", "png_relpath", "qa_id"):
        inter = {r[field] for r in dev_items} & {r[field] for r in hold_items}
        if inter:
            raise AssertionError(f"EXP-3 overlap in {field}: {len(inter)} items")

    dev_dir = state_dir / "splits" / "R002" / "dev_only"
    hold_dir = state_dir / "splits" / "R002" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_clusters = sorted({r["table_cluster_id"] for r in dev_items})
    hold_clusters = sorted({r["table_cluster_id"] for r in hold_items})

    dev_man = {
        "experiment": "R002-EXP3",
        "split": "dev_explore",
        "n_questions": len(dev_items),
        "n_cal_questions": sum(1 for r in dev_items if r["role"] == "dev_cal"),
        "n_eval_questions": sum(1 for r in dev_items if r["role"] == "dev_eval"),
        "n_table_clusters": len(dev_clusters),
        "csv_paths_included": False,
        "questions": dev_items,
    }
    hold_man = {
        "experiment": "R002-EXP3",
        "split": "holdout_confirm",
        "n_questions": len(hold_items),
        "n_table_clusters": len(hold_clusters),
        "csv_paths_included": False,
        "questions": hold_items,
    }
    dev_path = dev_dir / "exp3_dev_manifest.json"
    hold_path = hold_dir / "exp3_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R002-EXP3",
        "dataset": "ChartQA Official Raw PNG Chart Images (val_human + test_human)",
        "independent_unit": "table_cluster_id (1:1 with R001 underlying table_sha256 boundary)",
        "csv_paths_exposed_to_code": False,
        "dev_table_clusters": len(dev_clusters),
        "dev_cal_questions": dev_man["n_cal_questions"],
        "dev_eval_questions": dev_man["n_eval_questions"],
        "holdout_table_clusters": len(hold_clusters),
        "holdout_questions": len(hold_items),
        "table_cluster_overlap": 0,
        "png_sha256_overlap": 0,
        "qa_id_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (out_repo_dir / "splits_exp3_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state-dir", type=Path, required=True)
    ap.add_argument("--only", choices=["exp1", "exp2", "exp3", "all"], default="all")
    args = ap.parse_args()

    out_repo_dir = Path(__file__).resolve().parents[1]
    out_repo_dir.mkdir(parents=True, exist_ok=True)

    if args.only in ("exp2", "all"):
        print("EXP-2 split cert:", json.dumps(prepare_exp2(args.state_dir, out_repo_dir), indent=2))
    if args.only in ("exp1", "all"):
        print("EXP-1 split cert:", json.dumps(prepare_exp1(args.state_dir, out_repo_dir), indent=2))
    if args.only in ("exp3", "all"):
        print("EXP-3 split cert:", json.dumps(prepare_exp3(args.state_dir, out_repo_dir), indent=2))


if __name__ == "__main__":
    main()
