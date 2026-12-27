#!/usr/bin/env python3
"""Prepare and certify zero-overlap physical-entity splits for R007 (EXP1..EXP4).

Physical independence rules enforced:
- R007-EXP1 (PhysioNet MIT-BIH Arrhythmia v1.0.0): 48 records grouped into 47 distinct
  human patients (records 201 and 202 explicitly bound into SUBJ_201_202 per official
  PhysioNet documentation): 16 dev_train / 15 dev_eval / 16 holdout_locked.
- R007-EXP2 (GroupLens MovieLens 1M): 6,040 human users partitioned strictly by user_id
  into disjoint 3-user committees: 2,400 dev_train users (800 committees) / 1,500 dev_eval
  users (500 committees) / 2,140 holdout_locked users (713 committees + 1 unused).
- R007-EXP3 (Middlebury Stereo 2014 Official 23 -perfect .pfm scenes): grouped by
  physical scene_family (Sword1 + Sword2 bound into Sword -> 22 distinct 2014 physical
  scene families, verified zero overlap with R002 DS-011 2005-2006 scene families):
  4 dev_train / 8 dev_eval (12 dev families) / 10 holdout_locked families.
- R007-EXP4 (OpenSLR 31 Mini-LibriSpeech dev-clean-2): strictly inherits R002-EXP1's
  exact speaker_id boundary (6 dev_train + 10 dev_eval = 16 dev speakers vs 10 untouched
  holdout_locked speakers) so zero holdout speaker crosses rounds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_key(tag: str, item_id: str) -> str:
    return hashlib.sha256(f"R007::{tag}::{item_id}".encode("utf-8")).hexdigest()


def prepare_exp1_mitbih(local_dir: Path, round_dir: Path) -> dict:
    mit_dir = local_dir / "datasets" / "r007_raw" / "mitdb"
    heas = sorted(mit_dir.glob("*.hea"))
    if len(heas) != 48:
        raise RuntimeError(f"Expected 48 MIT-BIH .hea files, found {len(heas)}")

    by_subj: dict[str, list[dict]] = {}
    for hea_path in heas:
        rec_id = hea_path.stem
        dat_path = mit_dir / f"{rec_id}.dat"
        if not dat_path.exists() or dat_path.stat().st_size != 1950000:
            raise RuntimeError(f"Invalid MIT-BIH .dat for {rec_id}")
        lines = [ln.strip() for ln in hea_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
        hdr = lines[0].split()
        nsig, fs, nsamp = int(hdr[1]), int(hdr[2]), int(hdr[3])
        if (nsig, fs, nsamp) != (2, 360, 650000):
            raise RuntimeError(f"Unexpected header for {rec_id}: {hdr}")
        lead1 = lines[1].split()[-1]
        lead2 = lines[2].split()[-1]
        subj_id = "SUBJ_201_202" if rec_id in ("201", "202") else f"SUBJ_{rec_id}"
        rec_entry = {
            "record_id": rec_id,
            "subject_id": subj_id,
            "rel_dat": f"datasets/r007_raw/mitdb/{rec_id}.dat",
            "rel_hea": f"datasets/r007_raw/mitdb/{rec_id}.hea",
            "fs_hz": fs,
            "n_channels": nsig,
            "n_samples_per_channel": nsamp,
            "leads": [lead1, lead2],
            "dat_bytes": dat_path.stat().st_size,
            "dat_sha256": sha256_file(dat_path),
            "hea_sha256": sha256_file(hea_path),
        }
        by_subj.setdefault(subj_id, []).append(rec_entry)

    if len(by_subj) != 47:
        raise RuntimeError(f"Expected 47 physical subjects after binding 201+202, got {len(by_subj)}")
    assert len(by_subj["SUBJ_201_202"]) == 2

    ordered_subjs = sorted(by_subj.keys(), key=lambda s: det_key("EXP1_SUBJ", s))
    train_subjs = ordered_subjs[:16]
    eval_subjs = ordered_subjs[16:31]
    hold_subjs = ordered_subjs[31:]
    assert len(train_subjs) == 16 and len(eval_subjs) == 15 and len(hold_subjs) == 16

    dev_records, hold_records = [], []
    for s in train_subjs:
        for r in sorted(by_subj[s], key=lambda x: x["record_id"]):
            r["role"] = "dev_train"
            dev_records.append(r)
    for s in eval_subjs:
        for r in sorted(by_subj[s], key=lambda x: x["record_id"]):
            r["role"] = "dev_eval"
            dev_records.append(r)
    for s in hold_subjs:
        for r in sorted(by_subj[s], key=lambda x: x["record_id"]):
            r["role"] = "holdout_confirm"
            hold_records.append(r)

    assert set(train_subjs).isdisjoint(eval_subjs)
    assert (set(train_subjs) | set(eval_subjs)).isdisjoint(hold_subjs)
    for fld in ("subject_id", "record_id", "dat_sha256"):
        assert {r[fld] for r in dev_records}.isdisjoint({r[fld] for r in hold_records})

    dev_dir = local_dir / "splits" / "R007" / "dev_only"
    hold_dir = local_dir / "splits" / "R007" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_man = {
        "experiment": "R007-EXP1",
        "dataset_id": "DS-027",
        "split": "dev_only",
        "n_dev_train_subjects": len(train_subjs),
        "n_dev_eval_subjects": len(eval_subjs),
        "dev_train_subjects": train_subjs,
        "dev_eval_subjects": eval_subjs,
        "n_dev_records": len(dev_records),
        "records": dev_records,
    }
    hold_man = {
        "experiment": "R007-EXP1",
        "dataset_id": "DS-027",
        "split": "holdout_locked",
        "n_holdout_subjects": len(hold_subjs),
        "holdout_subjects": hold_subjs,
        "n_holdout_records": len(hold_records),
        "records": hold_records,
    }
    dev_path = dev_dir / "exp1_dev_manifest.json"
    hold_path = hold_dir / "exp1_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    subj_201_202_pool = (
        "dev_train" if "SUBJ_201_202" in train_subjs
        else ("dev_eval" if "SUBJ_201_202" in eval_subjs else "holdout_locked")
    )
    cert = {
        "experiment": "R007-EXP1",
        "dataset_id": "DS-027",
        "dataset": "PhysioNet MIT-BIH Arrhythmia Database v1.0.0 (360 Hz Dual-Lead 12-bit ECG)",
        "official_url": "https://physionet.org/content/mitdb/1.0.0/",
        "license": "ODC-By v1.0",
        "independent_unit": "human_subject_id (records 201 and 202 bound into SUBJ_201_202)",
        "total_records": 48,
        "total_subjects": 47,
        "dev_train_subjects": len(train_subjs),
        "dev_eval_subjects": len(eval_subjs),
        "holdout_locked_subjects": len(hold_subjs),
        "dev_records": len(dev_records),
        "holdout_records": len(hold_records),
        "subj_201_202_bound_in_single_pool": subj_201_202_pool,
        "subject_id_overlap": 0,
        "record_id_overlap": 0,
        "dat_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp2_movielens(local_dir: Path, round_dir: Path) -> dict:
    ml_root = local_dir / "datasets" / "r007_raw" / "movielens_1m"
    ml_zip = ml_root / "ml-1m.zip"
    ext_dir = ml_root / "extracted"
    if not (ext_dir / "ml-1m" / "ratings.dat").exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(ml_zip) as zf:
            zf.extractall(ext_dir)

    users_file = ext_dir / "ml-1m" / "users.dat"
    ratings_file = ext_dir / "ml-1m" / "ratings.dat"
    movies_file = ext_dir / "ml-1m" / "movies.dat"
    zip_sha = sha256_file(ml_zip)
    ratings_sha = sha256_file(ratings_file)

    user_ids = []
    for ln in users_file.read_text(encoding="latin1").splitlines():
        if ln.strip():
            uid = int(ln.split("::")[0])
            user_ids.append(uid)
    user_ids = sorted(set(user_ids))
    if len(user_ids) != 6040:
        raise RuntimeError(f"Expected 6040 MovieLens 1M users, found {len(user_ids)}")

    ordered_users = sorted(user_ids, key=lambda u: det_key("EXP2_USER", str(u)))
    train_users = ordered_users[:2400]
    eval_users = ordered_users[2400:3900]
    hold_users = ordered_users[3900:]
    assert len(train_users) == 2400 and len(eval_users) == 1500 and len(hold_users) == 2140

    def build_committees(u_list: list[int], prefix: str) -> list[dict]:
        n_comm = len(u_list) // 3
        comms = []
        for idx in range(n_comm):
            members = u_list[3 * idx : 3 * idx + 3]
            comms.append({
                "committee_id": f"{prefix}_C{idx:04d}",
                "users": members,
            })
        return comms

    train_comms = build_committees(train_users, "TRAIN")
    eval_comms = build_committees(eval_users, "EVAL")
    hold_comms = build_committees(hold_users, "HOLD")
    assert len(train_comms) == 800 and len(eval_comms) == 500 and len(hold_comms) == 713

    assert set(train_users).isdisjoint(eval_users)
    assert (set(train_users) | set(eval_users)).isdisjoint(hold_users)

    # Select top-80 candidate movies strictly from dev_train users ONLY!
    train_set = set(train_users)
    movie_counts_train: dict[int, int] = {}
    total_ratings = 0
    for ln in ratings_file.read_text(encoding="latin1").splitlines():
        if not ln.strip():
            continue
        total_ratings += 1
        p = ln.split("::")
        uid, mid = int(p[0]), int(p[1])
        if uid in train_set:
            movie_counts_train[mid] = movie_counts_train.get(mid, 0) + 1

    top80_movies = [
        mid for mid, _ in sorted(movie_counts_train.items(), key=lambda kv: (-kv[1], kv[0]))[:80]
    ]
    assert len(top80_movies) == 80

    dev_dir = local_dir / "splits" / "R007" / "dev_only"
    hold_dir = local_dir / "splits" / "R007" / "holdout_locked"
    dev_man = {
        "experiment": "R007-EXP2",
        "dataset_id": "DS-028",
        "split": "dev_only",
        "rel_extracted_dir": "datasets/r007_raw/movielens_1m/extracted/ml-1m",
        "zip_sha256": zip_sha,
        "ratings_sha256": ratings_sha,
        "top80_movies_from_dev_train_only": top80_movies,
        "n_dev_train_users": len(train_users),
        "n_dev_eval_users": len(eval_users),
        "dev_train_users": train_users,
        "dev_eval_users": eval_users,
        "dev_train_committees": train_comms,
        "dev_eval_committees": eval_comms,
    }
    hold_man = {
        "experiment": "R007-EXP2",
        "dataset_id": "DS-028",
        "split": "holdout_locked",
        "rel_extracted_dir": "datasets/r007_raw/movielens_1m/extracted/ml-1m",
        "zip_sha256": zip_sha,
        "ratings_sha256": ratings_sha,
        "top80_movies_from_dev_train_only": top80_movies,
        "n_holdout_users_total": len(hold_users),
        "n_holdout_users_in_committees": 3 * len(hold_comms),
        "holdout_users": hold_users,
        "holdout_committees": hold_comms,
    }
    dev_path = dev_dir / "exp2_dev_manifest.json"
    hold_path = hold_dir / "exp2_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    n_movies = sum(1 for ln in movies_file.read_text(encoding="latin1").splitlines() if ln.strip())
    cert = {
        "experiment": "R007-EXP2",
        "dataset_id": "DS-028",
        "dataset": "GroupLens MovieLens 1M Official Preference Logs",
        "official_url": "https://grouplens.org/datasets/movielens/1m/",
        "license": "GroupLens Research Academic Non-Commercial License",
        "independent_unit": "disjoint_3_user_human_committee (zero user_id sharing across committees or splits)",
        "total_users": len(user_ids),
        "total_movies": n_movies,
        "total_ratings": total_ratings,
        "dev_train_users": len(train_users),
        "dev_train_committees": len(train_comms),
        "dev_eval_users": len(eval_users),
        "dev_eval_committees": len(eval_comms),
        "holdout_locked_users": len(hold_users),
        "holdout_locked_committees": len(hold_comms),
        "candidate_movies_selected_strictly_on_dev_train": len(top80_movies),
        "user_id_overlap": 0,
        "committee_id_overlap": 0,
        "archive_zip_sha256": zip_sha,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp3_middlebury2014(local_dir: Path, round_dir: Path) -> dict:
    mb_root = local_dir / "datasets" / "r007_raw" / "middlebury2014_q"
    pfms = sorted(mb_root.glob("*/disp0GT_q.pfm"))
    if len(pfms) != 23:
        raise RuntimeError(f"Expected 23 Middlebury 2014 quarter-res .pfm files, found {len(pfms)}")

    # Load R002 DS-011 family list to prove zero cross-round scene_family overlap
    r002_dev = json.loads((local_dir / "splits" / "R002" / "dev_only" / "exp2_dev_manifest.json").read_text())
    r002_hold = json.loads((local_dir / "splits" / "R002" / "holdout_locked" / "exp2_holdout_manifest.json").read_text())
    r002_families = set(r002_dev["families"]) | set(r002_hold["families"])

    by_fam: dict[str, list[dict]] = {}
    for pfm_path in pfms:
        sc_name = pfm_path.parent.name
        fam = re.sub(r"\d+$", "", sc_name)  # Sword1, Sword2 -> Sword; Bicycle1 -> Bicycle; Classroom1 -> Classroom
        meta_kv = {}
        meta_file = pfm_path.parent / "meta.txt"
        if meta_file.exists():
            for ln in meta_file.read_text().splitlines():
                if "=" in ln:
                    k, v = ln.split("=", 1)
                    meta_kv[k.strip()] = v.strip()
        rec = {
            "scene_name": sc_name,
            "scene_family": fam,
            "rel_pfm": f"datasets/r007_raw/middlebury2014_q/{sc_name}/disp0GT_q.pfm",
            "rel_calib": f"datasets/r007_raw/middlebury2014_q/{sc_name}/calib_full.txt",
            "pfm_bytes": pfm_path.stat().st_size,
            "pfm_sha256": sha256_file(pfm_path),
            "full_pfm_sha256": meta_kv.get("full_sha256", ""),
            "q_shape": meta_kv.get("q_shape", ""),
            "valid_ratio": float(meta_kv.get("valid_ratio", "0")),
        }
        by_fam.setdefault(fam, []).append(rec)

    if len(by_fam) != 22:
        raise RuntimeError(f"Expected 22 physical 2014 scene families, got {len(by_fam)}")
    assert len(by_fam["Sword"]) == 2
    cross_r002 = set(by_fam.keys()) & r002_families
    if cross_r002:
        raise AssertionError(f"Unexpected scene family overlap with R002 DS-011: {cross_r002}")

    ordered_fams = sorted(by_fam.keys(), key=lambda f: det_key("EXP3_FAM", f))
    train_fams = ordered_fams[:4]
    eval_fams = ordered_fams[4:12]
    hold_fams = ordered_fams[12:]
    assert len(train_fams) == 4 and len(eval_fams) == 8 and len(hold_fams) == 10

    dev_scenes, hold_scenes = [], []
    for f in train_fams:
        for r in sorted(by_fam[f], key=lambda x: x["scene_name"]):
            r["role"] = "dev_train"
            dev_scenes.append(r)
    for f in eval_fams:
        for r in sorted(by_fam[f], key=lambda x: x["scene_name"]):
            r["role"] = "dev_eval"
            dev_scenes.append(r)
    for f in hold_fams:
        for r in sorted(by_fam[f], key=lambda x: x["scene_name"]):
            r["role"] = "holdout_confirm"
            hold_scenes.append(r)

    for fld in ("scene_family", "scene_name", "pfm_sha256"):
        assert {r[fld] for r in dev_scenes}.isdisjoint({r[fld] for r in hold_scenes})

    dev_dir = local_dir / "splits" / "R007" / "dev_only"
    hold_dir = local_dir / "splits" / "R007" / "holdout_locked"
    dev_man = {
        "experiment": "R007-EXP3",
        "dataset_id": "DS-029",
        "split": "dev_only",
        "dev_train_families": train_fams,
        "dev_eval_families": eval_fams,
        "n_dev_families": len(train_fams) + len(eval_fams),
        "n_dev_scenes": len(dev_scenes),
        "scenes": dev_scenes,
    }
    hold_man = {
        "experiment": "R007-EXP3",
        "dataset_id": "DS-029",
        "split": "holdout_locked",
        "holdout_families": hold_fams,
        "n_holdout_families": len(hold_fams),
        "n_holdout_scenes": len(hold_scenes),
        "scenes": hold_scenes,
    }
    dev_path = dev_dir / "exp3_dev_manifest.json"
    hold_path = hold_dir / "exp3_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    sword_pool = (
        "dev_train" if "Sword" in train_fams
        else ("dev_eval" if "Sword" in eval_fams else "holdout_locked")
    )
    cert = {
        "experiment": "R007-EXP3",
        "dataset_id": "DS-029",
        "dataset": "Middlebury Stereo 2014 Official 23 -perfect Floating-Point Disparity Scenes (Edge-Preserving 1/4-Res .pfm)",
        "official_url": "https://vision.middlebury.edu/stereo/data/scenes2014/",
        "license": "Middlebury Stereo Academic Publication License (Scharstein et al. GCPR 2014)",
        "independent_unit": "physical_scene_family (Sword1 and Sword2 bound into Sword; 2003/2005 scenes excluded)",
        "total_scenes": 23,
        "total_families": 22,
        "dev_train_families": len(train_fams),
        "dev_eval_families": len(eval_fams),
        "holdout_locked_families": len(hold_fams),
        "dev_scenes": len(dev_scenes),
        "holdout_scenes": len(hold_scenes),
        "sword1_sword2_bound_in_single_pool": sword_pool,
        "overlap_with_R002_DS011_2005_2006_families": 0,
        "scene_family_overlap": 0,
        "scene_name_overlap": 0,
        "pfm_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp3_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp4_librispeech(local_dir: Path, round_dir: Path) -> dict:
    r002_dev = json.loads((local_dir / "splits" / "R002" / "dev_only" / "exp1_dev_manifest.json").read_text())
    r002_hold = json.loads((local_dir / "splits" / "R002" / "holdout_locked" / "exp1_holdout_manifest.json").read_text())

    train_spks = list(r002_dev["cal_speakers"])
    eval_spks = list(r002_dev["eval_speakers"])
    hold_spks = sorted({u["speaker_id"] for u in r002_hold["utterances"]})
    assert len(train_spks) == 6 and len(eval_spks) == 10 and len(hold_spks) == 10
    assert set(train_spks).isdisjoint(eval_spks)
    assert (set(train_spks) | set(eval_spks)).isdisjoint(hold_spks)

    dev_utts = []
    for u in r002_dev["utterances"]:
        u2 = dict(u)
        u2["rel_flac"] = f"datasets/librispeech_mini/{u['rel_flac']}"
        u2["role"] = "dev_train" if u["speaker_id"] in set(train_spks) else "dev_eval"
        dev_utts.append(u2)

    hold_utts = []
    for u in r002_hold["utterances"]:
        u2 = dict(u)
        u2["rel_flac"] = f"datasets/librispeech_mini/{u['rel_flac']}"
        u2["role"] = "holdout_confirm"
        hold_utts.append(u2)

    for fld in ("speaker_id", "utterance_id", "audio_sha256"):
        assert {u[fld] for u in dev_utts}.isdisjoint({u[fld] for u in hold_utts})

    dev_dir = local_dir / "splits" / "R007" / "dev_only"
    hold_dir = local_dir / "splits" / "R007" / "holdout_locked"
    dev_man = {
        "experiment": "R007-EXP4",
        "dataset_id": "DS-010",
        "split": "dev_only",
        "dev_train_speakers": train_spks,
        "dev_eval_speakers": eval_spks,
        "n_dev_train_speakers": len(train_spks),
        "n_dev_eval_speakers": len(eval_spks),
        "n_dev_utterances": len(dev_utts),
        "utterances": dev_utts,
    }
    hold_man = {
        "experiment": "R007-EXP4",
        "dataset_id": "DS-010",
        "split": "holdout_locked",
        "holdout_speakers": hold_spks,
        "n_holdout_speakers": len(hold_spks),
        "n_holdout_utterances": len(hold_utts),
        "utterances": hold_utts,
    }
    dev_path = dev_dir / "exp4_dev_manifest.json"
    hold_path = hold_dir / "exp4_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R007-EXP4",
        "dataset_id": "DS-010",
        "dataset": "OpenSLR 31 Mini-LibriSpeech dev-clean-2 (16 kHz Lossless FLAC Continuous Speech)",
        "official_url": "https://www.openslr.org/31/",
        "license": "CC BY 4.0",
        "independent_unit": "speaker_id (100% inherited from R002-EXP1 boundary; 10 holdout speakers never touched)",
        "total_speakers": 26,
        "total_utterances": len(dev_utts) + len(hold_utts),
        "dev_train_speakers": len(train_spks),
        "dev_eval_speakers": len(eval_spks),
        "holdout_locked_speakers": len(hold_spks),
        "dev_utterances": len(dev_utts),
        "holdout_utterances": len(hold_utts),
        "exact_r002_holdout_boundary_preserved": True,
        "speaker_id_overlap": 0,
        "utterance_id_overlap": 0,
        "audio_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp4_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--local-dir", type=Path, required=True)
    ap.add_argument("--round-dir", type=Path, required=True)
    args = ap.parse_args()

    args.round_dir.mkdir(parents=True, exist_ok=True)
    c1 = prepare_exp1_mitbih(args.local_dir, args.round_dir)
    c2 = prepare_exp2_movielens(args.local_dir, args.round_dir)
    c3 = prepare_exp3_middlebury2014(args.local_dir, args.round_dir)
    c4 = prepare_exp4_librispeech(args.local_dir, args.round_dir)
    print(json.dumps({"EXP1": c1, "EXP2": c2, "EXP3": c3, "EXP4": c4}, indent=2))


if __name__ == "__main__":
    main()
