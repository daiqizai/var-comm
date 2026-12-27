#!/usr/bin/env python3
"""Prepare and forensically verify Round 6 datasets and pre-anchored holdout manifests.

Covers:
1. UCI Abalone #1 (datasets/external/uci_abalone_1/abalone.data):
   - 9-column parsing (Sex string + 8 float64), positive finite check on (Length, Diameter, Whole_weight),
     exact 9-column deduplication preserving first file occurrence, PCG64(631001) 60/20/20 split into
     uci_abalone1_dev.json (train + val) and uci_abalone1_confirm_holdout.json (test).
2. Google Speech Commands Full v0.02 (datasets/external/speech_commands_full_v002/):
   - Primary ('six' vs 'seven') and negative control ('right' vs 'left'), strict 16 kHz mono 16-bit PCM
     verification, exact byte-level SHA-256 deduplication within (word, speaker_id), official
     train / validation_list.txt / testing_list.txt partition, zero speaker overlap verification across
     all splits, and explicit exclusion of the 119 R2/R4 dev speakers (from speech_commands_v002_dev.json,
     without touching speech_commands_v002_confirm_holdout.json) from speech_commands_sc67_confirm_holdout.json
     so 100% of Round 6 confirm_holdout speakers have zero prior exposure across Rounds 1-5.
3. Pre-anchors SHA-256 digests of both confirm_holdout manifests in
   rounds/round6/audits/R6_split_verification_report.json BEFORE Git lock and Stage 4 execution.
"""
from __future__ import annotations

import hashlib
import json
import math
import wave
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
ABALONE_SPLIT_SEED = 631001


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def prepare_uci_abalone1() -> dict[str, Any]:
    raw_path = REPO_ROOT / "datasets/external/uci_abalone_1/abalone.data"
    if not raw_path.is_file():
        raise FileNotFoundError(f"Missing {raw_path}")

    raw_sha = sha256_file(raw_path)
    lines = raw_path.read_text(encoding="utf-8").splitlines()

    cleaned: list[dict[str, Any]] = []
    seen_9tuples: set[tuple[Any, ...]] = set()
    n_raw = 0
    n_invalid_or_nonpos = 0
    n_exact_dup = 0

    for line_no, raw_line in enumerate(lines, start=1):
        s = raw_line.strip()
        if not s:
            continue
        n_raw += 1
        parts = s.split(",")
        if len(parts) != 9:
            n_invalid_or_nonpos += 1
            continue
        sex = parts[0].strip()
        try:
            nums = tuple(float(x) for x in parts[1:])
        except ValueError:
            n_invalid_or_nonpos += 1
            continue
        if not all(math.isfinite(v) for v in nums):
            n_invalid_or_nonpos += 1
            continue
        length, diameter, height, whole_wt, shucked_wt, viscera_wt, shell_wt, rings = nums
        # Used columns: Length, Diameter, Whole_weight must be > 0
        if length <= 0.0 or diameter <= 0.0 or whole_wt <= 0.0:
            n_invalid_or_nonpos += 1
            continue
        tup9 = (sex,) + nums
        if tup9 in seen_9tuples:
            n_exact_dup += 1
            continue
        seen_9tuples.add(tup9)
        cleaned.append({
            "source_id": f"abalone_row_{line_no:04d}",
            "orig_1based_line": line_no,
            "sex": sex,
            "length": length,
            "diameter": diameter,
            "height": height,
            "whole_weight": whole_wt,
            "shucked_weight": shucked_wt,
            "viscera_weight": viscera_wt,
            "shell_weight": shell_wt,
            "rings": rings,
        })

    n_clean = len(cleaned)
    rng = np.random.Generator(np.random.PCG64(ABALONE_SPLIT_SEED))
    perm = rng.permutation(n_clean)
    n_train = int(math.floor(0.60 * n_clean))
    n_val = int(math.floor(0.20 * n_clean))
    n_test = n_clean - n_train - n_val

    dev_records: list[dict[str, Any]] = []
    for idx in perm[:n_train]:
        rec = dict(cleaned[int(idx)])
        rec["subsplit"] = "train"
        dev_records.append(rec)
    for idx in perm[n_train : n_train + n_val]:
        rec = dict(cleaned[int(idx)])
        rec["subsplit"] = "val"
        dev_records.append(rec)

    holdout_records: list[dict[str, Any]] = []
    for idx in perm[n_train + n_val :]:
        rec = dict(cleaned[int(idx)])
        rec["subsplit"] = "confirm_holdout"
        holdout_records.append(rec)

    # Disjointness verification
    tr_ids = {r["source_id"] for r in dev_records if r["subsplit"] == "train"}
    val_ids = {r["source_id"] for r in dev_records if r["subsplit"] == "val"}
    te_ids = {r["source_id"] for r in holdout_records}
    if (tr_ids & val_ids) or (tr_ids & te_ids) or (val_ids & te_ids):
        raise RuntimeError("Non-empty source_id intersection in UCI Abalone #1 splits!")

    man_dir = REPO_ROOT / "datasets/manifests"
    man_dir.mkdir(parents=True, exist_ok=True)
    dev_path = man_dir / "uci_abalone1_dev.json"
    hold_path = man_dir / "uci_abalone1_confirm_holdout.json"

    dev_payload = {
        "dataset_id": "DS-EXT-UCI-ABALONE-1",
        "split": "dev",
        "official_url": "https://archive.ics.uci.edu/dataset/1/abalone",
        "raw_abalone_data_sha256": raw_sha,
        "split_seed_pcg64": ABALONE_SPLIT_SEED,
        "n_train": n_train,
        "n_val": n_val,
        "records": dev_records,
    }
    hold_payload = {
        "dataset_id": "DS-EXT-UCI-ABALONE-1",
        "split": "confirm_holdout",
        "official_url": "https://archive.ics.uci.edu/dataset/1/abalone",
        "raw_abalone_data_sha256": raw_sha,
        "split_seed_pcg64": ABALONE_SPLIT_SEED,
        "n_confirm_holdout": n_test,
        "records": holdout_records,
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2) + "\n", encoding="utf-8")
    hold_path.write_text(json.dumps(hold_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "raw_abalone_data_sha256": raw_sha,
        "n_raw_rows": n_raw,
        "n_dropped_invalid_or_nonpos": n_invalid_or_nonpos,
        "n_dropped_exact_9col_duplicates": n_exact_dup,
        "n_cleaned_unique_specimens": n_clean,
        "n_train": n_train,
        "n_val": n_val,
        "n_confirm_holdout": n_test,
        "source_id_overlap_train_val": len(tr_ids & val_ids),
        "source_id_overlap_dev_holdout": len((tr_ids | val_ids) & te_ids),
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_sha256": sha256_file(hold_path),
    }


def _check_valid_16k_wav(wav_path: Path) -> tuple[bool, str, int]:
    raw_bytes = wav_path.read_bytes()
    digest = sha256_bytes(raw_bytes)
    try:
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2 or wf.getframerate() != 16000:
                return False, digest, 0
            n_frames = wf.getnframes()
            pcm = wf.readframes(n_frames)
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
        if arr.shape[0] == 0 or np.all(arr == 0.0) or not np.all(np.isfinite(arr)):
            return False, digest, 0
        return True, digest, int(arr.shape[0])
    except Exception:
        return False, digest, 0


def prepare_speech_commands_sc67() -> dict[str, Any]:
    sc_root = REPO_ROOT / "datasets/external/speech_commands_full_v002"
    val_list_path = sc_root / "validation_list.txt"
    test_list_path = sc_root / "testing_list.txt"
    if not val_list_path.is_file() or not test_list_path.is_file():
        raise FileNotFoundError(f"Missing official split lists in {sc_root}")

    val_set = {ln.strip() for ln in val_list_path.read_text(encoding="utf-8").splitlines() if ln.strip()}
    test_set = {ln.strip() for ln in test_list_path.read_text(encoding="utf-8").splitlines() if ln.strip()}

    # Read historical R2/R4 dev manifest ONLY (never touching speech_commands_v002_confirm_holdout.json!)
    r2_dev_man_path = REPO_ROOT / "datasets/manifests/speech_commands_v002_dev.json"
    historical_r2_r4_dev_speakers: set[str] = set()
    if r2_dev_man_path.is_file():
        r2_dev = json.loads(r2_dev_man_path.read_text(encoding="utf-8"))
        if isinstance(r2_dev, list):
            entries = r2_dev
        else:
            entries = r2_dev.get("records") or r2_dev.get("samples") or r2_dev.get("items") or []
        for item in entries:
            spk = item.get("speaker_id")
            if spk:
                historical_r2_r4_dev_speakers.add(str(spk))

    def collect_word_pair(word0: str, word1: str) -> dict[str, Any]:
        dev_recs: list[dict[str, Any]] = []
        hold_recs: list[dict[str, Any]] = []
        n_invalid = 0
        n_within_spk_byte_dup = 0
        n_excluded_r2_r4_dev_test_recs = 0
        excluded_r2_r4_dev_test_speakers: set[str] = set()
        seen_spk_word_sha: set[tuple[str, str, str]] = set()

        for label, word in ((0, word0), (1, word1)):
            wdir = sc_root / word
            if not wdir.is_dir():
                raise FileNotFoundError(f"Missing word directory {wdir}")
            for wav_path in sorted(wdir.glob("*.wav")):
                fname = wav_path.name
                if "_nohash_" not in fname:
                    n_invalid += 1
                    continue
                speaker_id = fname.split("_nohash_")[0]
                rel_path = f"{word}/{fname}"
                ok, fsha, n_samples = _check_valid_16k_wav(wav_path)
                if not ok:
                    n_invalid += 1
                    continue
                dedup_key = (word, speaker_id, fsha)
                if dedup_key in seen_spk_word_sha:
                    n_within_spk_byte_dup += 1
                    continue
                seen_spk_word_sha.add(dedup_key)

                if rel_path in val_set:
                    subsplit = "val"
                elif rel_path in test_set:
                    subsplit = "confirm_holdout"
                else:
                    subsplit = "train"

                rec = {
                    "rel_path": rel_path,
                    "word": word,
                    "label": label,
                    "speaker_id": speaker_id,
                    "n_samples_raw": n_samples,
                    "wav_sha256": fsha,
                    "subsplit": subsplit,
                }
                if subsplit in ("train", "val"):
                    dev_recs.append(rec)
                else:
                    if speaker_id in historical_r2_r4_dev_speakers:
                        n_excluded_r2_r4_dev_test_recs += 1
                        excluded_r2_r4_dev_test_speakers.add(speaker_id)
                    else:
                        hold_recs.append(rec)

        tr_spks = {r["speaker_id"] for r in dev_recs if r["subsplit"] == "train"}
        val_spks = {r["speaker_id"] for r in dev_recs if r["subsplit"] == "val"}
        te_spks = {r["speaker_id"] for r in hold_recs}
        if (tr_spks & val_spks) or (tr_spks & te_spks) or (val_spks & te_spks):
            raise RuntimeError(f"Speaker overlap detected in ({word0}, {word1}) splits!")
        if (tr_spks | val_spks) & historical_r2_r4_dev_speakers:
            raise RuntimeError("Unexpected overlap between official train/val speakers and R2/R4 test-subset dev speakers!")
        if te_spks & historical_r2_r4_dev_speakers:
            raise RuntimeError("R2/R4 dev speaker leaked into Round 6 confirm_holdout!")

        return {
            "dev_recs": dev_recs,
            "hold_recs": hold_recs,
            "stats": {
                "n_train_recordings": sum(1 for r in dev_recs if r["subsplit"] == "train"),
                "n_train_speakers": len(tr_spks),
                "n_val_recordings": sum(1 for r in dev_recs if r["subsplit"] == "val"),
                "n_val_speakers": len(val_spks),
                "n_confirm_holdout_recordings_purged": len(hold_recs),
                "n_confirm_holdout_speakers_purged": len(te_spks),
                "n_invalid_dropped": n_invalid,
                "n_within_speaker_byte_duplicates_dropped": n_within_spk_byte_dup,
                "n_historical_r2_r4_dev_speakers_excluded_from_holdout": len(excluded_r2_r4_dev_test_speakers),
                "n_historical_r2_r4_dev_recordings_excluded_from_holdout": n_excluded_r2_r4_dev_test_recs,
                "speaker_overlap_train_val": len(tr_spks & val_spks),
                "speaker_overlap_dev_holdout": len((tr_spks | val_spks) & te_spks),
                "speaker_overlap_holdout_with_r2_r4_dev": len(te_spks & historical_r2_r4_dev_speakers),
            },
        }

    prim = collect_word_pair("six", "seven")
    ctrl = collect_word_pair("right", "left")

    if prim["stats"]["n_val_speakers"] < 100 or prim["stats"]["n_confirm_holdout_speakers_purged"] < 100:
        raise RuntimeError(
            f"Primary six/seven speaker count below 100 threshold: val={prim['stats']['n_val_speakers']}, "
            f"holdout={prim['stats']['n_confirm_holdout_speakers_purged']}"
        )

    man_dir = REPO_ROOT / "datasets/manifests"
    dev_path = man_dir / "speech_commands_sc67_dev.json"
    hold_path = man_dir / "speech_commands_sc67_confirm_holdout.json"

    dev_payload = {
        "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002-SC67",
        "split": "dev",
        "official_url": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
        "official_archive_md5": "6b74f3901214cb2c2934e98196829835",
        "validation_list_sha256": sha256_file(val_list_path),
        "testing_list_sha256": sha256_file(test_list_path),
        "primary_six_seven": prim["dev_recs"],
        "control_right_left": ctrl["dev_recs"],
    }
    hold_payload = {
        "dataset_id": "DS-EXT-GOOGLE-SPEECH-COMMANDS-FULL-V002-SC67",
        "split": "confirm_holdout",
        "official_url": "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz",
        "official_archive_md5": "6b74f3901214cb2c2934e98196829835",
        "primary_six_seven": prim["hold_recs"],
        "control_right_left": ctrl["hold_recs"],
    }
    dev_path.write_text(json.dumps(dev_payload, indent=2) + "\n", encoding="utf-8")
    hold_path.write_text(json.dumps(hold_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "validation_list_sha256": sha256_file(val_list_path),
        "testing_list_sha256": sha256_file(test_list_path),
        "n_historical_r2_r4_dev_speakers_checked": len(historical_r2_r4_dev_speakers),
        "primary_six_seven": prim["stats"],
        "control_right_left": ctrl["stats"],
        "dev_manifest_sha256": sha256_file(dev_path),
        "confirm_holdout_manifest_sha256": sha256_file(hold_path),
    }


def main() -> None:
    abalone_rep = prepare_uci_abalone1()
    speech_rep = prepare_speech_commands_sc67()

    audit_dir = REPO_ROOT / "rounds/round6/audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    report_path = audit_dir / "R6_split_verification_report.json"

    report = {
        "round": 6,
        "cycle": 2,
        "theme": "Cross-Disciplinary Mechanism Transfer (Team Decision Third-Order Arrival & Bayesian Optimal Stopping)",
        "natural_unit_rule": "1 row CSV = 1 physical abalone specimen (EXP-R6-01) or 1 unique human speaker (EXP-R6-02)",
        "pre_anchored_confirm_holdout_sha256": {
            "uci_abalone1_confirm_holdout_sha256": abalone_rep["confirm_holdout_manifest_sha256"],
            "speech_commands_sc67_confirm_holdout_sha256": speech_rep["confirm_holdout_manifest_sha256"],
        },
        "uci_abalone_1": abalone_rep,
        "speech_commands_full_v002_sc67": speech_rep,
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
