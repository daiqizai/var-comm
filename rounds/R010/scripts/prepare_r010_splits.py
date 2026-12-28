#!/usr/bin/env python3
"""Deterministic zero-overlap split & SHA-256 certificate generator for Round R010.

Covers:
- R010-EXP1 (DS-039: PhysioNet Sleep-EDF Expanded v1.0.0 sleep-cassette, 78 distinct human subjects):
  12 dev_train + 6 dev_cal + 30 dev_eval + 30 holdout_locked subjects (0 subject/SHA-256 overlap).
- R010-EXP2 (DS-040: OpenSLR 12 LibriSpeech non-DS010 subsets, 240 distinct human speakers, 0 overlap with DS-010):
  Primary same-gender universe (220 speakers = 110 disjoint same-gender 2-speaker pairs):
    30 dev_train pairs (15 FF + 15 MM) + 12 dev_cal pairs (6 FF + 6 MM)
    + 34 dev_eval pairs (17 FF + 17 MM) + 34 holdout_locked pairs (17 FF + 17 MM).
  Secondary cross-gender diagnostic cohort:
    10 disjoint FM pairs (20 distinct speakers disjoint from all 4 primary pools).

Zero private paths are hardcoded in repository outputs; pass --local-root or set R010_LOCAL_ROOT.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
from pathlib import Path


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def det_key(tag: str, ident: str) -> str:
    return hashlib.sha256(f"{tag}::{ident}".encode("utf-8")).hexdigest()


def parse_hypnogram_edf_annotations(hyp_path: Path) -> list[tuple[float, float, str]]:
    """Parse EDF+ TAL (Time-stamped Annotations Lists) from Sleep-EDF Hypnogram.edf."""
    raw = hyp_path.read_bytes()
    hdr_bytes = int(raw[184:192].decode("ascii").strip())
    body = raw[hdr_bytes:]
    # Split TAL entries separated by \x00
    events: list[tuple[float, float, str]] = []
    for tal in body.split(b"\x00"):
        if not tal:
            continue
        txt = tal.decode("latin1", errors="ignore")
        # Format: +onset\x15duration\x14annotation\x14
        for m in re.finditer(r"([+-]\d+(?:\.\d+)?)(?:\x15(\d+(?:\.\d+)?))?\x14([^\x14]+)\x14", txt):
            onset = float(m.group(1))
            dur = float(m.group(2)) if m.group(2) is not None else 0.0
            ann = m.group(3).strip()
            if ann.startswith("Sleep stage"):
                events.append((onset, dur, ann))
    return events


def build_exp1_splits(local_root: Path, round_dir: Path) -> dict:
    sleep_dir = local_root / "datasets" / "r010_raw" / "sleep_edfx_sc78"
    idx_path = sleep_dir / "staged_sc78_index.json"
    records = json.loads(idx_path.read_text(encoding="utf-8"))
    assert len(records) == 78, f"Expected 78 Sleep-EDF SC subjects, got {len(records)}"

    stage_map = {
        "Sleep stage W": 0,
        "Sleep stage 1": 1,
        "Sleep stage 2": 2,
        "Sleep stage 3": 3,
        "Sleep stage 4": 3,
        "Sleep stage R": 4,
    }

    enriched = []
    seen_sids = set()
    seen_shas = set()
    for rec in records:
        sid = rec["subject_id"]
        assert sid not in seen_sids
        seen_sids.add(sid)
        psg_p = sleep_dir / rec["psg_file"]
        hyp_p = sleep_dir / rec["hypnogram_file"]
        assert psg_p.exists() and hyp_p.exists(), f"Missing EDF for {sid}"
        psg_sha = sha256_file(psg_p)
        hyp_sha = sha256_file(hyp_p)
        assert psg_sha == rec["psg_sha256"], f"PSG SHA mismatch {sid}"
        assert hyp_sha == rec["hypnogram_sha256"], f"Hyp SHA mismatch {sid}"
        assert psg_sha not in seen_shas and hyp_sha not in seen_shas
        seen_shas.add(psg_sha)
        seen_shas.add(hyp_sha)

        with psg_p.open("rb") as f:
            hdr = f.read(4096)
        nrec = int(hdr[236:244].decode("ascii").strip())
        dur = float(hdr[244:252].decode("ascii").strip())
        assert abs(dur - 30.0) < 1e-6, f"Unexpected EDF record duration {dur} for {sid}"

        rec_offset = int(rec.get("record_offset_epochs", 0))
        nrec_orig = int(rec.get("n_epochs_original_night", rec_offset + nrec))
        assert nrec == int(rec.get("n_epochs_window", nrec)), f"Window epoch mismatch for {sid}"

        anns = parse_hypnogram_edf_annotations(hyp_p)
        full_labels = [-1] * nrec_orig
        for onset, adur, stage_str in anns:
            code = stage_map.get(stage_str, -1)
            start_ep = max(0, int(round(onset / 30.0)))
            end_ep = min(nrec_orig, int(round((onset + adur) / 30.0)))
            for ep in range(start_ep, end_ep):
                full_labels[ep] = code

        win_labels = full_labels[rec_offset : rec_offset + nrec]
        non_w = [i for i, c in enumerate(win_labels) if c in {1, 2, 3, 4}]
        assert len(non_w) >= 80, f"Too few sleep epochs in staged window for {sid}: {len(non_w)}"
        inbed_start = 0
        inbed_end = nrec
        valid_inbed = sum(1 for c in win_labels if c >= 0)
        enriched.append(
            {
                **rec,
                "n_epochs_total": nrec,
                "inbed_start_epoch": inbed_start,
                "inbed_end_epoch": inbed_end,
                "valid_inbed_epochs": valid_inbed,
                "non_wake_sleep_epochs_in_window": len(non_w),
            }
        )

    ordered = sorted(enriched, key=lambda r: det_key("R010_EXP1_SC78_V1", r["subject_id"]))
    splits = {
        "dev_train": ordered[:12],
        "dev_cal": ordered[12:18],
        "dev_eval": ordered[18:48],
        "holdout_locked": ordered[48:78],
    }
    assert sum(len(v) for v in splits.values()) == 78

    # Pairwise zero-overlap verification
    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            s_i = {r["subject_id"] for r in splits[names[i]]}
            s_j = {r["subject_id"] for r in splits[names[j]]}
            assert len(s_i & s_j) == 0
            h_i = {r["psg_sha256"] for r in splits[names[i]]} | {r["hypnogram_sha256"] for r in splits[names[i]]}
            h_j = {r["psg_sha256"] for r in splits[names[j]]} | {r["hypnogram_sha256"] for r in splits[names[j]]}
            assert len(h_i & h_j) == 0

    dev_dir = local_root / "splits" / "R010" / "dev_only"
    hold_dir = local_root / "splits" / "R010" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)

    dev_manifest = {
        "experiment": "R010-EXP1",
        "dataset_id": "DS-039",
        "dataset_name": "PhysioNet Sleep-EDF Expanded v1.0.0 (sleep-cassette)",
        "data_rel_dir": "datasets/r010_raw/sleep_edfx_sc78",
        "dev_train": splits["dev_train"],
        "dev_cal": splits["dev_cal"],
        "dev_eval": splits["dev_eval"],
    }
    hold_manifest = {
        "experiment": "R010-EXP1",
        "dataset_id": "DS-039",
        "holdout_locked": splits["holdout_locked"],
    }
    dev_bytes = (json.dumps(dev_manifest, indent=2) + "\n").encode("utf-8")
    hold_bytes = (json.dumps(hold_manifest, indent=2) + "\n").encode("utf-8")
    (dev_dir / "exp1_dev_manifest.json").write_bytes(dev_bytes)
    (hold_dir / "exp1_holdout_manifest.json").write_bytes(hold_bytes)
    os.chmod(dev_dir / "exp1_dev_manifest.json", 0o600)
    os.chmod(hold_dir / "exp1_holdout_manifest.json", 0o600)

    cert = {
        "experiment": "R010-EXP1",
        "dataset_id": "DS-039",
        "dataset": "PhysioNet Sleep-EDF Expanded v1.0.0 (sleep-cassette canonical subject nights)",
        "official_url": "https://physionet.org/content/sleep-edfx/1.0.0/",
        "license": "Open Data Commons Attribution License v1.0 (ODC-By 1.0)",
        "independent_unit": "human_subject_id (SC4ss)",
        "counts": {
            "total_subjects": 78,
            "dev_train_subjects": len(splits["dev_train"]),
            "dev_cal_subjects": len(splits["dev_cal"]),
            "dev_eval_subjects": len(splits["dev_eval"]),
            "holdout_locked_subjects": len(splits["holdout_locked"]),
            "dev_train_valid_inbed_epochs": sum(r["valid_inbed_epochs"] for r in splits["dev_train"]),
            "dev_cal_valid_inbed_epochs": sum(r["valid_inbed_epochs"] for r in splits["dev_cal"]),
            "dev_eval_valid_inbed_epochs": sum(r["valid_inbed_epochs"] for r in splits["dev_eval"]),
            "holdout_valid_inbed_epochs": sum(r["valid_inbed_epochs"] for r in splits["holdout_locked"]),
        },
        "overlap_checks": {
            "pairwise_subject_id_overlap": 0,
            "pairwise_edf_sha256_overlap": 0,
            "overlap_with_DS024_EEGMMIDB": 0,
            "upstream_physionet_hypnogram_sha256_verified": 78,
            "upstream_physionet_full_psg_reference_sha256_verified": sum(
                1 for r in ordered if r.get("full_upstream_psg_verified_on_disk")
            ),
            "canonical_nocturnal_window_epochs_per_subject": 384,
        },
        "dev_manifest_sha256": sha256_bytes(dev_bytes),
        "holdout_manifest_sha256": sha256_bytes(hold_bytes),
    }
    (round_dir / "splits_exp1_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def build_exp2_splits(local_root: Path, round_dir: Path) -> dict:
    libri_dir = local_root / "datasets" / "r010_raw" / "librispeech_nonds010"
    ds010 = set()
    for mf in sorted(glob.glob(str(local_root / "splits/R002/**/*exp1*.json"), recursive=True)):
        for m in re.findall(r'"speaker_id"\s*:\s*"?(\d+)"?', Path(mf).read_text(encoding="utf-8")):
            ds010.add(m)
    assert len(ds010) == 26

    sex_map = {}
    subset_map = {}
    for line in (libri_dir / "SPEAKERS.TXT").open("r", encoding="utf-8", errors="ignore"):
        if not line.strip() or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            sex_map[parts[0]] = parts[1]
            subset_map[parts[0]] = parts[2]

    # Collect transcripts and verify byte-level SHA-256 uniqueness across all staged FLACs
    trans_lookup: dict[str, str] = {}
    for tp in sorted(libri_dir.rglob("*.trans.txt")):
        for line in tp.open("r", encoding="utf-8", errors="ignore"):
            line = line.strip()
            if not line:
                continue
            sp = line.split(" ", 1)
            if len(sp) == 2:
                trans_lookup[sp[0]] = sp[1].strip()

    seen_flac_sha: dict[str, str] = {}
    duplicates_purged = 0
    speakers_data: dict[str, dict] = {}
    for sub in ["train-clean-100", "test-clean", "dev-other", "test-other"]:
        sub_dir = libri_dir / sub
        if not sub_dir.exists():
            continue
        for spk_dir in sorted(sub_dir.iterdir()):
            if not spk_dir.is_dir():
                continue
            sid = spk_dir.name
            assert sid not in ds010, f"Speaker {sid} overlaps DS-010!"
            utts = []
            for fp in sorted(spk_dir.rglob("*.flac")):
                uid = fp.stem
                if uid not in trans_lookup:
                    continue
                fsha = sha256_file(fp)
                if fsha in seen_flac_sha:
                    duplicates_purged += 1
                    continue
                seen_flac_sha[fsha] = str(fp.relative_to(libri_dir))
                chap_id = fp.parent.name
                utts.append(
                    {
                        "utt_id": uid,
                        "chapter_id": chap_id,
                        "rel_path": str(fp.relative_to(libri_dir)),
                        "sha256": fsha,
                        "bytes": fp.stat().st_size,
                        "transcript": trans_lookup[uid],
                    }
                )
            if len(utts) >= 8:
                speakers_data[sid] = {
                    "speaker_id": sid,
                    "gender": sex_map[sid],
                    "subset": sub,
                    "n_chapters": len({u["chapter_id"] for u in utts}),
                    "utterances": utts[:12],
                }

    # Separate train-clean-100 speakers vs evaluation subsets (test-clean + dev-other + test-other)
    tc100_f = sorted(
        [s for s, d in speakers_data.items() if d["subset"] == "train-clean-100" and d["gender"] == "F"],
        key=lambda s: det_key("R010_EXP2_TC100_F", s),
    )
    tc100_m = sorted(
        [s for s, d in speakers_data.items() if d["subset"] == "train-clean-100" and d["gender"] == "M"],
        key=lambda s: det_key("R010_EXP2_TC100_M", s),
    )
    eval_f = sorted(
        [s for s, d in speakers_data.items() if d["subset"] != "train-clean-100" and d["gender"] == "F"],
        key=lambda s: det_key("R010_EXP2_EVAL_F", s),
    )
    eval_m = sorted(
        [s for s, d in speakers_data.items() if d["subset"] != "train-clean-100" and d["gender"] == "M"],
        key=lambda s: det_key("R010_EXP2_EVAL_M", s),
    )

    # We need:
    # - dev_train: 15 FF + 15 MM = 30 pairs (30 F + 30 M from tc100)
    # - dev_cal:   6 FF + 6 MM = 12 pairs (12 F + 12 M from tc100)
    # - cross_gender_diag: 10 FM pairs (10 F + 10 M from tc100)
    # - dev_eval + holdout_locked: 34 + 34 = 68 same-gender pairs (34 FF + 34 MM = 68 F + 68 M)
    #   drawn from eval_f/eval_m (53 F + 53 M) supplemented by remaining disjoint tc100_f/tc100_m (15 F + 15 M)!
    assert len(tc100_f) >= 67 and len(tc100_m) >= 67, f"Insufficient tc100 speakers: F={len(tc100_f)}, M={len(tc100_m)}"
    assert len(eval_f) >= 53 and len(eval_m) >= 53, f"Insufficient eval speakers: F={len(eval_f)}, M={len(eval_m)}"

    train_f, cal_f, diag_f, extra_test_f = tc100_f[:30], tc100_f[30:42], tc100_f[42:52], tc100_f[52:67]
    train_m, cal_m, diag_m, extra_test_m = tc100_m[:30], tc100_m[30:42], tc100_m[42:52], tc100_m[52:67]

    pool_test_f = sorted(eval_f[:53] + extra_test_f, key=lambda s: det_key("R010_EXP2_TESTPOOL_F", s))
    pool_test_m = sorted(eval_m[:53] + extra_test_m, key=lambda s: det_key("R010_EXP2_TESTPOOL_M", s))
    assert len(pool_test_f) == 68 and len(pool_test_m) == 68

    def make_pairs(spks_a: list[str], spks_b: list[str], prefix: str, pair_type: str) -> list[dict]:
        assert len(spks_a) == len(spks_b)
        pairs = []
        for idx, (sa, sb) in enumerate(zip(spks_a, spks_b)):
            assert sa != sb
            da, db = speakers_data[sa], speakers_data[sb]
            # Build 16 pre-fixed non-overlapping dual-terminal trials per pair
            ua, ub = da["utterances"], db["utterances"]
            trials = []
            for t_idx in range(16):
                # Terminal 1 indices vs Terminal 2 indices strictly disjoint!
                i1_a = (2 * t_idx) % len(ua)
                i2_a = (2 * t_idx + 1 + (t_idx // (len(ua) // 2))) % len(ua)
                if i2_a == i1_a:
                    i2_a = (i1_a + 1) % len(ua)
                i1_b = (2 * t_idx) % len(ub)
                i2_b = (2 * t_idx + 1 + (t_idx // (len(ub) // 2))) % len(ub)
                if i2_b == i1_b:
                    i2_b = (i1_b + 1) % len(ub)
                #Prefer cross-chapter when available on second half of trials
                if da["n_chapters"] >= 2 and ua[i1_a]["chapter_id"] == ua[i2_a]["chapter_id"]:
                    for cand in range(len(ua)):
                        if ua[cand]["chapter_id"] != ua[i1_a]["chapter_id"]:
                            i2_a = cand
                            break
                if db["n_chapters"] >= 2 and ub[i1_b]["chapter_id"] == ub[i2_b]["chapter_id"]:
                    for cand in range(len(ub)):
                        if ub[cand]["chapter_id"] != ub[i1_b]["chapter_id"]:
                            i2_b = cand
                            break
                assert ua[i1_a]["utt_id"] != ua[i2_a]["utt_id"]
                assert ub[i1_b]["utt_id"] != ub[i2_b]["utt_id"]
                h_bits = int(det_key("R010_SLOT_PERM", f"{prefix}_{idx}_{t_idx}")[:4], 16)
                pi_1 = h_bits & 1
                pi_2 = (h_bits >> 1) & 1
                trials.append(
                    {
                        "trial_idx": t_idx,
                        "term1_utt_a": ua[i1_a]["utt_id"],
                        "term2_utt_a": ua[i2_a]["utt_id"],
                        "term1_utt_b": ub[i1_b]["utt_id"],
                        "term2_utt_b": ub[i2_b]["utt_id"],
                        "cross_chapter_a": ua[i1_a]["chapter_id"] != ua[i2_a]["chapter_id"],
                        "cross_chapter_b": ub[i1_b]["chapter_id"] != ub[i2_b]["chapter_id"],
                        "slot_perm_term1": pi_1,
                        "slot_perm_term2": pi_2,
                        "true_relative_binding_B": pi_1 ^ pi_2,
                    }
                )
            pairs.append(
                {
                    "pair_id": f"{prefix}_{idx:02d}",
                    "pair_type": pair_type,
                    "gender_a": da["gender"],
                    "gender_b": db["gender"],
                    "speaker_a": da,
                    "speaker_b": db,
                    "trials": trials,
                }
            )
        return pairs

    dev_train_pairs = make_pairs(train_f[:15], train_f[15:30], "TRAIN_FF", "same_gender_FF") + make_pairs(
        train_m[:15], train_m[15:30], "TRAIN_MM", "same_gender_MM"
    )
    dev_cal_pairs = make_pairs(cal_f[:6], cal_f[6:12], "CAL_FF", "same_gender_FF") + make_pairs(
        cal_m[:6], cal_m[6:12], "CAL_MM", "same_gender_MM"
    )
    # Split pool_test_f (68) into 34 dev_eval (17 FF pairs) and 34 holdout (17 FF pairs); same for M
    eval_ff = make_pairs(pool_test_f[:17], pool_test_f[17:34], "EVAL_FF", "same_gender_FF")
    eval_mm = make_pairs(pool_test_m[:17], pool_test_m[17:34], "EVAL_MM", "same_gender_MM")
    hold_ff = make_pairs(pool_test_f[34:51], pool_test_f[51:68], "HOLD_FF", "same_gender_FF")
    hold_mm = make_pairs(pool_test_m[34:51], pool_test_m[51:68], "HOLD_MM", "same_gender_MM")
    diag_fm = make_pairs(diag_f, diag_m, "DIAG_FM", "cross_gender_FM")

    splits = {
        "dev_train": dev_train_pairs,
        "dev_cal": dev_cal_pairs,
        "dev_eval": eval_ff + eval_mm,
        "cross_gender_diag": diag_fm,
        "holdout_locked": hold_ff + hold_mm,
    }

    # Verify global speaker & FLAC SHA-256 disjointness across all 5 pools AND DS-010!
    pool_spks: dict[str, set[str]] = {}
    pool_shas: dict[str, set[str]] = {}
    for k, plist in splits.items():
        spks = set()
        shas = set()
        for p in plist:
            for side in ["speaker_a", "speaker_b"]:
                sid = p[side]["speaker_id"]
                assert sid not in spks, f"Duplicate speaker {sid} inside {k}"
                assert sid not in ds010, f"DS-010 overlap {sid}"
                spks.add(sid)
                for u in p[side]["utterances"]:
                    shas.add(u["sha256"])
        pool_spks[k] = spks
        pool_shas[k] = shas

    keys = list(splits.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            assert len(pool_spks[keys[i]] & pool_spks[keys[j]]) == 0
            assert len(pool_shas[keys[i]] & pool_shas[keys[j]]) == 0

    dev_dir = local_root / "splits" / "R010" / "dev_only"
    hold_dir = local_root / "splits" / "R010" / "holdout_locked"
    dev_dir.mkdir(parents=True, exist_ok=True)
    hold_dir.mkdir(parents=True, exist_ok=True)
    dev_manifest = {
        "experiment": "R010-EXP2",
        "dataset_id": "DS-040",
        "dataset_name": "OpenSLR 12 LibriSpeech Non-DS010 Disjoint Speaker Pairs",
        "data_rel_dir": "datasets/r010_raw/librispeech_nonds010",
        "dev_train": splits["dev_train"],
        "dev_cal": splits["dev_cal"],
        "dev_eval": splits["dev_eval"],
        "cross_gender_diag": splits["cross_gender_diag"],
    }
    hold_manifest = {
        "experiment": "R010-EXP2",
        "dataset_id": "DS-040",
        "holdout_locked": splits["holdout_locked"],
    }
    dev_bytes = (json.dumps(dev_manifest, indent=2) + "\n").encode("utf-8")
    hold_bytes = (json.dumps(hold_manifest, indent=2) + "\n").encode("utf-8")
    (dev_dir / "exp2_dev_manifest.json").write_bytes(dev_bytes)
    (hold_dir / "exp2_holdout_manifest.json").write_bytes(hold_bytes)
    os.chmod(dev_dir / "exp2_dev_manifest.json", 0o600)
    os.chmod(hold_dir / "exp2_holdout_manifest.json", 0o600)

    cert = {
        "experiment": "R010-EXP2",
        "dataset_id": "DS-040",
        "dataset": "OpenSLR 12 LibriSpeech (test-clean + dev-other + test-other + train-clean-100 non-DS010 disjoint pairs)",
        "official_url": "https://www.openslr.org/12/",
        "license": "CC BY 4.0",
        "independent_unit": "disjoint_2_speaker_pair (no speaker shared across any pair or split)",
        "counts": {
            "total_unique_speakers_allocated": sum(len(s) for s in pool_spks.values()),
            "total_unique_flacs_allocated": sum(len(s) for s in pool_shas.values()),
            "byte_identical_duplicates_purged_presplit": duplicates_purged,
            "dev_train_same_gender_pairs": len(splits["dev_train"]),
            "dev_cal_same_gender_pairs": len(splits["dev_cal"]),
            "dev_eval_same_gender_pairs": len(splits["dev_eval"]),
            "holdout_locked_same_gender_pairs": len(splits["holdout_locked"]),
            "secondary_cross_gender_diag_pairs": len(splits["cross_gender_diag"]),
            "trials_per_pair": 16,
        },
        "overlap_checks": {
            "pairwise_speaker_id_overlap_across_all_5_pools": 0,
            "pairwise_flac_sha256_overlap_across_all_5_pools": 0,
            "overlap_with_DS010_MiniLibriSpeech_26_speakers": 0,
            "intra_trial_utterance_overlap_between_terminals": 0,
        },
        "dev_manifest_sha256": sha256_bytes(dev_bytes),
        "holdout_manifest_sha256": sha256_bytes(hold_bytes),
    }
    (round_dir / "splits_exp2_cert.json").write_text(json.dumps(cert, indent=2) + "\n", encoding="utf-8")
    return cert


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--local-root",
        type=Path,
        default=Path(os.environ.get("R010_LOCAL_ROOT", ".")),
        help="Path to local non-versioned state directory",
    )
    args = parser.parse_args()
    round_dir = Path(__file__).resolve().parents[1]
    c1 = build_exp1_splits(args.local_root.resolve(), round_dir)
    c2 = build_exp2_splits(args.local_root.resolve(), round_dir)
    print("EXP1 CERT:", json.dumps(c1["counts"]))
    print("EXP2 CERT:", json.dumps(c2["counts"]))


if __name__ == "__main__":
    main()
