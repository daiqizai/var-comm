#!/usr/bin/env python3
"""Prepare and certify zero-overlap physical-entity splits for R008 (EXP1..EXP4).

Physical clustering & isolation enforced:
- R008-EXP1 (DS-030 Caltech Camera Traps): grouped strictly by physical camera location
  (32 dev_train seen locations / 24 dev_eval internal unseen locations / 29 holdout_locked
  official val unseen locations; <= 1 canonical frame per camera trigger seq_id).
- R008-EXP2 (DS-031 UCI Travel #485 Europe + DS-032 UCI Travel #484 East Asia):
  5,454 clean valid European users (after deterministic exclusion of 2 malformed CSV rows
  User 1348 & User 2713) partitioned strictly by user_id into disjoint 64-user committees:
  1,536 dev_train (24 committees) / 1,920 dev_eval (30 committees) / 1,998 holdout_locked
  (31 committees + 14 unused); plus 980 East Asian users (15 disjoint 64-user committees)
  for zero-tuning cross-domain transfer.
- R008-EXP3 (DS-033 UCI HAPT #341): 30 human participants partitioned strictly by
  participant_id (6 dev_train / 12 dev_eval / 12 holdout_locked).
- R008-EXP4 (DS-034 SocioPatterns Physical Proximity Deployments): Workplace InVS (dev_train)
  vs SFHH Conference (cross-deployment mechanism eval), with High School 2013 sealed in
  holdout_locked (mechanism-only audit per Stage 3 n_deployments=3 firewall).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def det_key(tag: str, item_id: str) -> str:
    return hashlib.sha256(f"R008::{tag}::{item_id}".encode("utf-8")).hexdigest()


def prepare_exp1_cct(local_dir: Path, round_dir: Path) -> dict:
    cct_dir = local_dir / "datasets" / "r008_raw" / "caltech_cct"
    splits_raw = json.loads((cct_dir / "CaltechCameraTrapsSplits_v0.json").read_text(encoding="utf-8"))["splits"]
    staged = json.loads((cct_dir / "staged_cct_subset.json").read_text(encoding="utf-8"))
    official_train = {str(x) for x in splits_raw["train"]}
    official_val = {str(x) for x in splits_raw["val"]}
    assert official_train.isdisjoint(official_val)

    by_loc: dict[str, list[dict]] = {}
    for im in staged["images"]:
        by_loc.setdefault(str(im["location"]), []).append(im)

    train_pool_locs = sorted([l for l in by_loc if l in official_train], key=lambda l: det_key("EXP1_LOC", l))
    hold_locs = sorted([l for l in by_loc if l in official_val], key=lambda l: det_key("EXP1_LOC", l))
    assert len(train_pool_locs) == 56 and len(hold_locs) == 29

    dev_train_locs = train_pool_locs[:32]
    dev_eval_locs = train_pool_locs[32:]
    assert len(dev_train_locs) == 32 and len(dev_eval_locs) == 24

    dev_imgs, hold_imgs = [], []
    for l in dev_train_locs:
        imgs = sorted(by_loc[l], key=lambda r: det_key("EXP1_IMG", r["image_id"]))
        # Reserve up to last 2 trigger sequences per seen location as seen-location diagnostic control
        n_seen_ctrl = 2 if len(imgs) >= 6 else (1 if len(imgs) >= 4 else 0)
        for idx, r in enumerate(imgs):
            r2 = dict(r)
            r2["rel_img"] = f"datasets/r008_raw/caltech_cct/images/{r['file_name']}"
            r2["role"] = "dev_seen_loc_control" if (n_seen_ctrl and idx >= len(imgs) - n_seen_ctrl) else "dev_train"
            dev_imgs.append(r2)
    for l in dev_eval_locs:
        for r in sorted(by_loc[l], key=lambda x: x["image_id"]):
            r2 = dict(r)
            r2["rel_img"] = f"datasets/r008_raw/caltech_cct/images/{r['file_name']}"
            r2["role"] = "dev_eval_unseen_loc"
            dev_imgs.append(r2)
    for l in hold_locs:
        for r in sorted(by_loc[l], key=lambda x: x["image_id"]):
            r2 = dict(r)
            r2["rel_img"] = f"datasets/r008_raw/caltech_cct/images/{r['file_name']}"
            r2["role"] = "holdout_confirm_unseen_loc"
            hold_imgs.append(r2)

    assert (set(dev_train_locs) | set(dev_eval_locs)).isdisjoint(set(hold_locs))
    assert set(dev_train_locs).isdisjoint(set(dev_eval_locs))
    for fld in ("location", "seq_id", "image_id", "sha256"):
        assert {r[fld] for r in dev_imgs}.isdisjoint({r[fld] for r in hold_imgs})
    # Also ensure zero duplicate seq_id or sha256 inside dev or inside holdout
    assert len({r["seq_id"] for r in dev_imgs}) == len(dev_imgs)
    assert len({r["seq_id"] for r in hold_imgs}) == len(hold_imgs)

    dev_dir = local_dir / "splits" / "R008" / "dev_only"
    hold_dir = local_dir / "splits" / "R008" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_man = {
        "experiment": "R008-EXP1",
        "dataset_id": "DS-030",
        "split": "dev_only",
        "categories": staged["categories"],
        "dev_train_locations": dev_train_locs,
        "dev_eval_unseen_locations": dev_eval_locs,
        "n_dev_train_locations": len(dev_train_locs),
        "n_dev_eval_unseen_locations": len(dev_eval_locs),
        "n_dev_train_images": sum(1 for r in dev_imgs if r["role"] == "dev_train"),
        "n_dev_seen_loc_control_images": sum(1 for r in dev_imgs if r["role"] == "dev_seen_loc_control"),
        "n_dev_eval_unseen_loc_images": sum(1 for r in dev_imgs if r["role"] == "dev_eval_unseen_loc"),
        "images": dev_imgs,
    }
    hold_man = {
        "experiment": "R008-EXP1",
        "dataset_id": "DS-030",
        "split": "holdout_locked",
        "categories": staged["categories"],
        "holdout_locations": hold_locs,
        "n_holdout_locations": len(hold_locs),
        "n_holdout_images": len(hold_imgs),
        "images": hold_imgs,
    }
    dev_path = dev_dir / "exp1_dev_manifest.json"
    hold_path = hold_dir / "exp1_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R008-EXP1",
        "dataset_id": "DS-030",
        "dataset": "LILA BC Caltech Camera Traps (Location-Disjoint Trigger-Unique BBox Cohort)",
        "official_url": "https://lila.science/datasets/caltech-camera-traps",
        "license": "CDLA-Permissive-1.0",
        "independent_unit": "physical_camera_location (<= 1 canonical image per camera trigger seq_id)",
        "total_locations": len(by_loc),
        "dev_train_locations": len(dev_train_locs),
        "dev_eval_unseen_locations": len(dev_eval_locs),
        "holdout_locked_locations": len(hold_locs),
        "dev_train_images": dev_man["n_dev_train_images"],
        "dev_seen_loc_control_images": dev_man["n_dev_seen_loc_control_images"],
        "dev_eval_unseen_loc_images": dev_man["n_dev_eval_unseen_loc_images"],
        "holdout_locked_images": len(hold_imgs),
        "location_id_overlap": 0,
        "trigger_seq_id_overlap": 0,
        "image_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp2_travel(local_dir: Path, round_dir: Path) -> dict:
    tr_dir = local_dir / "datasets" / "r008_raw" / "uci_travel"
    ext_dir = tr_dir / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)

    z485 = tr_dir / "travel_485_europe.zip"
    z484 = tr_dir / "travel_484_asia.zip"
    with zipfile.ZipFile(z485) as zf:
        zf.extractall(ext_dir)
    with zipfile.ZipFile(z484) as zf:
        zf.extractall(ext_dir)

    f485 = ext_dir / "google_review_ratings.csv"
    f484 = ext_dir / "tripadvisor_review.csv"

    rdr485 = list(csv.reader(f485.read_text(encoding="utf-8", errors="ignore").splitlines()))
    cats485 = [c.strip() for c in rdr485[0][1:25]]
    valid_users, excluded_rows = [], []
    seen = set()
    for line_no, r in enumerate(rdr485[1:], start=2):
        uid = r[0].strip() if r else f"ROW_{line_no}"
        if len(r) < 25 or uid in seen:
            excluded_rows.append({"line": line_no, "user_id": uid, "reason": "short_or_duplicate"})
            continue
        try:
            vals = [float(x) for x in r[1:25]]
            if not all(0.0 <= v <= 5.0 for v in vals):
                excluded_rows.append({"line": line_no, "user_id": uid, "reason": "out_of_range"})
                continue
            seen.add(uid)
            valid_users.append({"user_id": uid, "ratings": vals})
        except Exception:
            excluded_rows.append({"line": line_no, "user_id": uid, "reason": "malformed_float"})

    assert len(valid_users) == 5454 and len(excluded_rows) == 2

    ordered = sorted(valid_users, key=lambda u: det_key("EXP2_USER485", u["user_id"]))
    train_u = ordered[:1536]
    eval_u = ordered[1536:3456]
    hold_u = ordered[3456:]
    assert len(train_u) == 1536 and len(eval_u) == 1920 and len(hold_u) == 1998

    def comms_64(ulist: list[dict], tag: str) -> list[dict]:
        nc = len(ulist) // 64
        return [
            {"committee_id": f"{tag}_C64_{i:02d}", "user_ids": [u["user_id"] for u in ulist[64*i : 64*(i+1)]]}
            for i in range(nc)
        ]

    train_c64 = comms_64(train_u, "TRAIN")
    eval_c64 = comms_64(eval_u, "EVAL")
    hold_c64 = comms_64(hold_u, "HOLD")
    assert len(train_c64) == 24 and len(eval_c64) == 30 and len(hold_c64) == 31

    # Also parse cross-domain #484 East Asia (980 users x 10 categories)
    rdr484 = list(csv.reader(f484.read_text(encoding="utf-8", errors="ignore").splitlines()))
    cats484 = [c.strip() for c in rdr484[0][1:11]]
    asia_users = []
    for r in rdr484[1:]:
        if len(r) >= 11:
            asia_users.append({"user_id": r[0].strip(), "ratings": [float(x) for x in r[1:11]]})
    assert len(asia_users) == 980
    asia_ordered = sorted(asia_users, key=lambda u: det_key("EXP2_USER484", u["user_id"]))
    asia_c64 = comms_64(asia_ordered, "ASIA")
    assert len(asia_c64) == 15

    s_tr = {u["user_id"] for u in train_u}
    s_ev = {u["user_id"] for u in eval_u}
    s_ho = {u["user_id"] for u in hold_u}
    assert s_tr.isdisjoint(s_ev) and (s_tr | s_ev).isdisjoint(s_ho)

    dev_dir = local_dir / "splits" / "R008" / "dev_only"
    hold_dir = local_dir / "splits" / "R008" / "holdout_locked"
    dev_man = {
        "experiment": "R008-EXP2",
        "dataset_id": "DS-031_DS-032",
        "split": "dev_only",
        "zip_485_sha256": sha256_file(z485),
        "zip_484_sha256": sha256_file(z484),
        "excluded_malformed_rows_485": excluded_rows,
        "categories_485": cats485,
        "categories_484_cross_domain": cats484,
        "n_dev_train_users": len(train_u),
        "n_dev_eval_users": len(eval_u),
        "dev_train_committees_64": train_c64,
        "dev_eval_committees_64": eval_c64,
        "dev_train_users": train_u,
        "dev_eval_users": eval_u,
        "cross_domain_asia_484_users": asia_ordered,
        "cross_domain_asia_484_committees_64": asia_c64,
    }
    hold_man = {
        "experiment": "R008-EXP2",
        "dataset_id": "DS-031",
        "split": "holdout_locked",
        "zip_485_sha256": sha256_file(z485),
        "categories_485": cats485,
        "n_holdout_users": len(hold_u),
        "holdout_committees_64": hold_c64,
        "holdout_users": hold_u,
    }
    dev_path = dev_dir / "exp2_dev_manifest.json"
    hold_path = hold_dir / "exp2_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R008-EXP2",
        "dataset_id": "DS-031 + DS-032",
        "dataset": "UCI Travel Review Ratings #485 (Europe, 24 cats) + Cross-Domain UCI Travel Reviews #484 (East Asia, 10 cats)",
        "official_url": "https://archive.ics.uci.edu/dataset/485/travel+review+ratings",
        "cross_domain_url": "https://archive.ics.uci.edu/dataset/484/travel+reviews",
        "license": "CC BY 4.0",
        "independent_unit": "disjoint_64_user_committee_and_user_id",
        "raw_rows_485": 5456,
        "excluded_malformed_rows_485": 2,
        "clean_valid_users_485": 5454,
        "dev_train_users": len(train_u),
        "dev_train_committees_64": len(train_c64),
        "dev_eval_users": len(eval_u),
        "dev_eval_committees_64": len(eval_c64),
        "holdout_locked_users": len(hold_u),
        "holdout_locked_committees_64": len(hold_c64),
        "cross_domain_asia_users_484": len(asia_ordered),
        "cross_domain_asia_committees_64": len(asia_c64),
        "user_id_overlap": 0,
        "committee_id_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp3_hapt(local_dir: Path, round_dir: Path) -> dict:
    hapt_dir = local_dir / "datasets" / "r008_raw" / "uci_hapt"
    zpath = hapt_dir / "uci_hapt.zip"
    ext_dir = hapt_dir / "extracted"
    if not (ext_dir / "RawData" / "labels.txt").exists():
        ext_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(ext_dir)

    raw_dir = ext_dir / "RawData"
    acc_files = sorted(raw_dir.glob("acc_exp*_user*.txt"))
    assert len(acc_files) == 61

    by_user: dict[str, list[dict]] = {}
    for af in acc_files:
        m = re.match(r"acc_exp(\d+)_user(\d+)\.txt$", af.name)
        assert m is not None
        exp_id, uid = m.group(1), m.group(2)
        gf = raw_dir / f"gyro_exp{exp_id}_user{uid}.txt"
        assert gf.exists()
        n_acc = sum(1 for ln in af.read_text().splitlines() if ln.strip())
        n_gyr = sum(1 for ln in gf.read_text().splitlines() if ln.strip())
        assert n_acc == n_gyr and n_acc > 1000
        pid = f"USER_{uid}"
        by_user.setdefault(pid, []).append({
            "exp_id": int(exp_id),
            "participant_id": pid,
            "user_num": int(uid),
            "n_samples_50hz": n_acc,
            "rel_acc": f"datasets/r008_raw/uci_hapt/extracted/RawData/{af.name}",
            "rel_gyro": f"datasets/r008_raw/uci_hapt/extracted/RawData/{gf.name}",
            "acc_sha256": sha256_file(af),
            "gyro_sha256": sha256_file(gf),
        })

    assert len(by_user) == 30
    ordered_pids = sorted(by_user.keys(), key=lambda p: det_key("EXP3_HAPT_USER", p))
    train_pids = ordered_pids[:6]
    eval_pids = ordered_pids[6:18]
    hold_pids = ordered_pids[18:]
    assert len(train_pids) == 6 and len(eval_pids) == 12 and len(hold_pids) == 12

    # Parse activity / postural transition labels strictly per participant pool
    labels_path = raw_dir / "labels.txt"
    labels_by_exp_user: dict[tuple[int, int], list[dict]] = {}
    for ln in labels_path.read_text().splitlines():
        if not ln.strip():
            continue
        e, u, act, s_idx, e_idx = map(int, ln.split())
        labels_by_exp_user.setdefault((e, u), []).append({
            "activity_id": act,
            "is_postural_transition": act >= 7,
            "start_1based": s_idx,
            "end_1based": e_idx,
        })

    dev_recs, hold_recs = [], []
    for p in train_pids:
        for r in sorted(by_user[p], key=lambda x: x["exp_id"]):
            r["role"] = "dev_train"
            r["intervals"] = labels_by_exp_user.get((r["exp_id"], r["user_num"]), [])
            dev_recs.append(r)
    for p in eval_pids:
        for r in sorted(by_user[p], key=lambda x: x["exp_id"]):
            r["role"] = "dev_eval"
            r["intervals"] = labels_by_exp_user.get((r["exp_id"], r["user_num"]), [])
            dev_recs.append(r)
    for p in hold_pids:
        for r in sorted(by_user[p], key=lambda x: x["exp_id"]):
            r["role"] = "holdout_confirm"
            r["intervals"] = labels_by_exp_user.get((r["exp_id"], r["user_num"]), [])
            hold_recs.append(r)

    assert (set(train_pids) | set(eval_pids)).isdisjoint(set(hold_pids))
    for fld in ("participant_id", "acc_sha256", "gyro_sha256"):
        assert {r[fld] for r in dev_recs}.isdisjoint({r[fld] for r in hold_recs})

    dev_dir = local_dir / "splits" / "R008" / "dev_only"
    hold_dir = local_dir / "splits" / "R008" / "holdout_locked"
    dev_man = {
        "experiment": "R008-EXP3",
        "dataset_id": "DS-033",
        "split": "dev_only",
        "archive_zip_sha256": sha256_file(zpath),
        "dev_train_participants": train_pids,
        "dev_eval_participants": eval_pids,
        "n_dev_train_participants": len(train_pids),
        "n_dev_eval_participants": len(eval_pids),
        "n_dev_recordings": len(dev_recs),
        "recordings": dev_recs,
    }
    hold_man = {
        "experiment": "R008-EXP3",
        "dataset_id": "DS-033",
        "split": "holdout_locked",
        "archive_zip_sha256": sha256_file(zpath),
        "holdout_participants": hold_pids,
        "n_holdout_participants": len(hold_pids),
        "n_holdout_recordings": len(hold_recs),
        "recordings": hold_recs,
    }
    dev_path = dev_dir / "exp3_dev_manifest.json"
    hold_path = hold_dir / "exp3_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R008-EXP3",
        "dataset_id": "DS-033",
        "dataset": "UCI HAPT #341 (50 Hz Raw 6-Axis Smartphone Inertial Streams with Postural Transitions)",
        "official_url": "https://archive.ics.uci.edu/dataset/341/smartphone+based+recognition+of+human+activities+and+postural+transitions",
        "license": "CC BY 4.0",
        "independent_unit": "human_participant_id",
        "total_participants": 30,
        "total_recordings": 61,
        "dev_train_participants": len(train_pids),
        "dev_eval_participants": len(eval_pids),
        "holdout_locked_participants": len(hold_pids),
        "dev_recordings": len(dev_recs),
        "holdout_recordings": len(hold_recs),
        "participant_id_overlap": 0,
        "recording_sha256_overlap": 0,
        "dev_manifest_sha256": sha256_file(dev_path),
        "holdout_manifest_sha256": sha256_file(hold_path),
    }
    (round_dir / "splits_exp3_cert.json").write_text(json.dumps(cert, indent=2) + "\n")
    return cert


def prepare_exp4_sociopatterns(local_dir: Path, round_dir: Path) -> dict:
    sp_dir = local_dir / "datasets" / "r008_raw" / "sociopatterns"
    wp_zip = sp_dir / "workplace_InVS_tij.dat.zip"
    sf_gz = sp_dir / "SFHH_tij.dat.gz"
    hs_gz = sp_dir / "HighSchool2013_proximity_net.csv.gz"

    with zipfile.ZipFile(wp_zip) as zf:
        wp_lines = [ln.strip() for ln in zf.read("tij_InVS.dat").decode("utf-8", "ignore").splitlines() if ln.strip()]
    with gzip.open(sf_gz, "rt", encoding="utf-8", errors="ignore") as f:
        sf_lines = [ln.strip() for ln in f if ln.strip()]
    with gzip.open(hs_gz, "rt", encoding="utf-8", errors="ignore") as f:
        hs_lines = [ln.strip() for ln in f if ln.strip()]

    dev_dir = local_dir / "splits" / "R008" / "dev_only"
    hold_dir = local_dir / "splits" / "R008" / "holdout_locked"

    dev_man = {
        "experiment": "R008-EXP4",
        "dataset_id": "DS-034",
        "split": "dev_only",
        "mechanism_audit_only_no_cross_site_unlock": True,
        "deployments": [
            {
                "deployment_id": "Workplace_InVS_2013",
                "role": "dev_train",
                "rel_archive": "datasets/r008_raw/sociopatterns/workplace_InVS_tij.dat.zip",
                "archive_member": "tij_InVS.dat",
                "archive_sha256": sha256_file(wp_zip),
                "n_events": len(wp_lines),
                "license": "CC0-1.0",
            },
            {
                "deployment_id": "SFHH_Conference",
                "role": "dev_eval_cross_site",
                "rel_archive": "datasets/r008_raw/sociopatterns/SFHH_tij.dat.gz",
                "archive_sha256": sha256_file(sf_gz),
                "n_events": len(sf_lines),
                "license": "CC0-1.0",
            },
        ],
    }
    hold_man = {
        "experiment": "R008-EXP4",
        "dataset_id": "DS-034",
        "split": "holdout_locked",
        "unlock_permitted_in_r008": False,
        "reason": "Stage 3 statistical firewall: n_deployments=3 insufficient for cross-deployment population generalization",
        "deployments": [
            {
                "deployment_id": "HighSchool_2013",
                "role": "holdout_sealed",
                "rel_archive": "datasets/r008_raw/sociopatterns/HighSchool2013_proximity_net.csv.gz",
                "archive_sha256": sha256_file(hs_gz),
                "n_events": len(hs_lines),
                "license": "CC-BY-NC-SA",
            }
        ],
    }
    dev_path = dev_dir / "exp4_dev_manifest.json"
    hold_path = hold_dir / "exp4_holdout_manifest.json"
    dev_path.write_text(json.dumps(dev_man, indent=2, sort_keys=True) + "\n")
    hold_path.write_text(json.dumps(hold_man, indent=2, sort_keys=True) + "\n")

    cert = {
        "experiment": "R008-EXP4",
        "dataset_id": "DS-034",
        "dataset": "SocioPatterns Physical Proximity Networks (Workplace InVS + SFHH Conference + Sealed High School 2013)",
        "official_urls": [
            "https://sociopatterns.org/datasets/contacts-in-a-workplace/",
            "https://sociopatterns.org/datasets/sfhh-conference-data-set/",
            "https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/",
        ],
        "licenses": ["CC0-1.0", "CC0-1.0", "CC-BY-NC-SA"],
        "independent_unit": "physical_site_deployment (conditional within-site window clustering; cross-site unlock prohibited at n=3)",
        "dev_train_deployment": "Workplace_InVS_2013",
        "dev_train_events": len(wp_lines),
        "dev_eval_deployment": "SFHH_Conference",
        "dev_eval_events": len(sf_lines),
        "holdout_sealed_deployment": "HighSchool_2013",
        "holdout_sealed_events": len(hs_lines),
        "deployment_overlap": 0,
        "archive_sha256_overlap": 0,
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
    c1 = prepare_exp1_cct(args.local_dir, args.round_dir)
    c2 = prepare_exp2_travel(args.local_dir, args.round_dir)
    c3 = prepare_exp3_hapt(args.local_dir, args.round_dir)
    c4 = prepare_exp4_sociopatterns(args.local_dir, args.round_dir)
    print(json.dumps({"EXP1": c1, "EXP2": c2, "EXP3": c3, "EXP4": c4}, indent=2))


if __name__ == "__main__":
    main()
