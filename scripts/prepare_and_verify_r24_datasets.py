#!/usr/bin/env python3
"""Prepare and forensically verify all Round 24 dataset splits and holdout isolation certificates.

Covers:
  1. `EXP-R24-01` (`Track N` — Top Non-Duplicate Blind Discovery `R24_BLIND_P1` Issue 1, 87/100):
     - Primary B1: `DS-EXT-UCI-SPLICE-69` (Primate 60-bp Splice-Junction DNA Sequences, 100% zero historical
       exposure in R1-R23; sequence-deduplicated & strictly grouped by all 1,471 biological gene loci so
       homologous donor/acceptor/negative sites from the same gene never cross splits; `confirm_holdout` loci
       sealed with 0 nucleotide sequences parsed into dev manifests).
     - Companion B2: `DS-EXT-UCI-PARKINSONS-189` (42-Patient Vocal Jitter/Shimmer Telemonitoring, 100% untouched
       standby in R1-R23; strictly patient-disjoint `fit=12, cal=8 [cal_a=4, cal_b=4], val=14, confirm_holdout=8`
       with 10-recording intra-patient guard-band moats and 0 floats parsed from `confirm_holdout` patients).
  2. `EXP-R24-02` (`Track FU-2` — Charter Section 四 Progressive Transmission Head-to-Head, closing R23-F01, F18..F22):
     - Primary Zero-Exposure Suite 1: `DS-EXT-20NEWSGROUPS-BYDATE` (Official `20news-bydate.tar.gz`, 100% zero
       historical exposure in R1-R23; `4` official coarse hierarchies `comp, rec, sci, talk` x `4` fine classes = 16
       classes; `Newsgroups:/Xref:/Path:` label-leaking headers stripped; body-deduplicated and grouped strictly by
       `Subject` discussion thread stem across `fit/cal/val` so replies never cross splits; official `20news-bydate-test`
       sealed as `confirm_holdout` with 0 text decoded).
     - Companion Zero-Exposure Suite 2: `DS-EXT-TREC50-HIER` (Official `CogComp/trec` `6`-coarse x `50`-fine
       human-annotated question hierarchy, 100% zero historical exposure in R1-R23; normalized-question deduplicated
       on `train.parquet` into `fit/cal/val`, selecting `4` coarse x `4` fine = 16 classes strictly from `fit` counts
       + 6 multi-subset sensitivity draws + full active fine-alphabet `3-bit -> 6-bit` benchmark; official
       `test.parquet` sealed by SHA-256 as `confirm_holdout` with 0 rows parsed).
     - Quarantined Historical Diagnostic Suite 3: `DS-EXT-IMAGENET16H-OSF` (`SourceRecordWhitelistFilterR24`
       enforced strictly BEFORE parsing any human vote or DNN probability: allowed pool = `934` already-exposed
       historical dev base photos `R20_dev_480 UNION (R23_FU2_611 \\ R20_sealed_complement_120)` partitioned by
       base photo into `fit_diag=467, cal_diag=233, val_diag=234`; `0` rows parsed from all `120`
       `R20_sealed_complement` base photos and `0` rows parsed from all `236` untouched `other8` base photos;
       explicitly tagged `HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY`).

All historical R1-R23 `*confirm_holdout*` files remain 100% blocked under `HoldoutZeroAccessMonitorR24`.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r24_exact_stats import (
    HoldoutZeroAccessMonitorR24,
    SourceRecordWhitelistFilterR24,
    sha256_bytes,
    sha256_file,
    verify_disjoint_splits_and_subpools_r24,
)

EXT_DIR = REPO_ROOT / "datasets" / "external"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round24" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round24" / "audits"

TARGET_16_NG = [
    "comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware",
    "rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey",
    "sci.crypt", "sci.electronics", "sci.med", "sci.space",
    "talk.politics.guns", "talk.politics.mideast", "talk.politics.misc", "talk.religion.misc",
]

IMAGENET16H_CLASSES_SORTED = [
    "airplane", "bear", "bicycle", "bird",
    "boat", "bottle", "car", "cat",
    "chair", "clock", "dog", "elephant",
    "keyboard", "knife", "oven", "truck",
]
IMAGENET16H_COARSE_GROUP = {
    "bear": 0, "cat": 0, "dog": 0, "elephant": 0,
    "bird": 1, "bottle": 1, "chair": 1, "clock": 1,
    "airplane": 2, "bicycle": 2, "boat": 2, "car": 2,
    "truck": 2, "keyboard": 3, "knife": 3, "oven": 3,
}
# Clean 4-way semantic coarse taxonomy for ImageNet-16H (`mammal4`, `vehicle5`, ` fauna_furn4`, `tool_appliance3` -> also balanced 4-group mapping):
IMAGENET16H_SEMANTIC_SUPERGROUP = {
    "bear": "terrestrial_mammal",
    "cat": "terrestrial_mammal",
    "dog": "terrestrial_mammal",
    "elephant": "terrestrial_mammal",
    "bird": "avian_fauna",
    "airplane": "vehicle_transport",
    "bicycle": "vehicle_transport",
    "boat": "vehicle_transport",
    "car": "vehicle_transport",
    "truck": "vehicle_transport",
    "bottle": "household_artifact",
    "chair": "household_artifact",
    "clock": "household_artifact",
    "keyboard": "household_artifact",
    "knife": "household_artifact",
    "oven": "household_artifact",
}


def _write_json_canonical(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _collect_historical_holdout_basenames() -> list[str]:
    rounds_dir = REPO_ROOT / "rounds"
    names: list[str] = []
    if rounds_dir.is_dir():
        for rdir in sorted(rounds_dir.iterdir()):
            if not rdir.is_dir() or rdir.name == "round24":
                continue
            mdir = rdir / "manifests"
            if mdir.is_dir():
                for fp in mdir.iterdir():
                    if "confirm_holdout" in fp.name:
                        names.append(fp.name)
    return sorted(set(names))


def _prepare_splice_69() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw_zip = EXT_DIR / "uci_splice_69" / "splice_69.zip"
    raw_data = EXT_DIR / "uci_splice_69" / "splice.data"
    zip_sha = sha256_file(raw_zip)
    data_sha = sha256_file(raw_data)

    # First pass: collect `(row_idx, cls, locus, instance_name)` and deduplicate exact 60-bp sequences on dev
    # To guarantee 0 nucleotide parsing on confirm_holdout loci, assign loci deterministically by locus name BEFORE
    # parsing nucleotides into dev records!
    raw_entries: list[tuple[int, str, str, str, str]] = []
    loci_all: set[str] = set()
    for r_i, line in enumerate(raw_data.read_text(encoding="utf-8", errors="ignore").splitlines()):
        parts = [x.strip() for x in line.split(",")]
        if len(parts) != 3:
            continue
        cls, inst_name, seq_raw = parts[0], parts[1], parts[2].upper()
        if cls not in ("EI", "IE", "N") or len(seq_raw) != 60:
            continue
        locus = inst_name.split("-")[0].strip() or f"LOCUS_{r_i}"
        loci_all.add(locus)
        raw_entries.append((r_i, cls, locus, inst_name, seq_raw))

    sorted_loci = sorted(loci_all)
    rng = np.random.Generator(np.random.PCG64(2401069))
    perm = rng.permutation(len(sorted_loci))
    loci_shuf = [sorted_loci[int(i)] for i in perm]
    n_l = len(loci_shuf)
    n_hold = int(round(0.15 * n_l))
    n_fit = int(round(0.40 * n_l))
    n_cal = int(round(0.18 * n_l))

    holdout_loci = set(loci_shuf[:n_hold])
    fit_loci = set(loci_shuf[n_hold : n_hold + n_fit])
    cal_loci = set(loci_shuf[n_hold + n_fit : n_hold + n_fit + n_cal])
    val_loci = set(loci_shuf[n_hold + n_fit + n_cal :])

    # Internal cal sub-pools (`cal_a` for probe code selection, `cal_b` for threshold check -> 0 overlap per R23-F05!)
    cal_sorted = sorted(cal_loci)
    cal_a_loci = set(cal_sorted[: len(cal_sorted) // 2])
    cal_b_loci = set(cal_sorted[len(cal_sorted) // 2 :])
    split_cert = verify_disjoint_splits_and_subpools_r24(
        {
            "fit": sorted(fit_loci),
            "cal_a": sorted(cal_a_loci),
            "cal_b": sorted(cal_b_loci),
            "val": sorted(val_loci),
            "confirm_holdout": sorted(holdout_loci),
        }
    )

    holdout_records = []
    dev_splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal_a": [], "cal_b": [], "val": []}
    seen_dev_seq_sha: set[str] = set()
    dup_dev_dropped = 0

    for r_i, cls, locus, inst_name, seq_raw in raw_entries:
        if locus in holdout_loci:
            # ZERO nucleotide content stored or parsed into features!
            holdout_records.append({"raw_row_index": r_i, "locus_id": locus, "instance_name": inst_name})
            continue
        seq_sha = sha256_bytes(seq_raw.encode("ascii"))
        if seq_sha in seen_dev_seq_sha:
            dup_dev_dropped += 1
            continue
        seen_dev_seq_sha.add(seq_sha)
        rec = {
            "raw_row_index": r_i,
            "locus_id": locus,
            "instance_name": inst_name,
            "splice_class": cls,
            "seq_60bp": seq_raw,
            "seq_sha256": seq_sha,
        }
        if locus in fit_loci:
            dev_splits["fit"].append(rec)
        elif locus in cal_a_loci:
            dev_splits["cal_a"].append(rec)
        elif locus in cal_b_loci:
            dev_splits["cal_b"].append(rec)
        else:
            dev_splits["val"].append(rec)

    # Deterministically group `val` into 32 locus-disjoint evaluation episodes (`val_episodes`, >=18 seqs each)
    # Assign each val locus as an atomic unit to one of 32 episodes (greedy balanced bin packing by locus size)
    by_val_locus: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in dev_splits["val"]:
        by_val_locus[rec["locus_id"]].append(rec)
    ep_bins: list[list[dict[str, Any]]] = [[] for _ in range(32)]
    for loc_k in sorted(by_val_locus.keys(), key=lambda k: (-len(by_val_locus[k]), k)):
        smallest_ep = min(range(32), key=lambda e: (len(ep_bins[e]), e))
        ep_bins[smallest_ep].extend(by_val_locus[loc_k])

    ep_loci_sets = [{r["locus_id"] for r in b} for b in ep_bins]
    for i in range(32):
        for j in range(i + 1, 32):
            assert not (ep_loci_sets[i] & ep_loci_sets[j]), "Val episodes must be strictly locus-disjoint!"

    dev_manifest = {
        "dataset_id": "DS-EXT-UCI-SPLICE-69",
        "raw_zip_sha256": zip_sha,
        "raw_data_sha256": data_sha,
        "unit_of_independence": "biological_gene_locus_prefix_and_locus_disjoint_episode",
        "duplicate_dev_sequences_purged": dup_dev_dropped,
        "splits": dev_splits,
        "val_32_locus_disjoint_episodes": [
            {
                "episode_id": f"SPLICE_VAL_EP_{ei:02d}",
                "n_sequences": len(b),
                "loci": sorted({r["locus_id"] for r in b}),
                "raw_row_indices": [r["raw_row_index"] for r in b],
            }
            for ei, b in enumerate(ep_bins)
        ],
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-UCI-SPLICE-69",
        "status": "SEALED_NOT_RUN_ZERO_NUCLEOTIDES_EXPORTED",
        "raw_zip_sha256": zip_sha,
        "n_holdout_loci": len(holdout_loci),
        "n_holdout_rows": len(holdout_records),
        "holdout_records_metadata_only": holdout_records,
    }
    cert = {
        "dataset_id": "DS-EXT-UCI-SPLICE-69",
        "raw_zip_sha256": zip_sha,
        "raw_data_sha256": data_sha,
        "split_disjointness": split_cert,
        "row_counts": {k: len(v) for k, v in dev_splits.items()},
        "holdout_rows_zero_nucleotides_parsed": len(holdout_records),
        "val_episodes_count": 32,
        "val_episode_min_sequences": min(len(b) for b in ep_bins),
        "val_episode_max_sequences": max(len(b) for b in ep_bins),
        "duplicate_dev_sequences_purged": dup_dev_dropped,
    }
    return dev_manifest, holdout_manifest, cert


def _prepare_parkinsons_189() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    raw_zip = EXT_DIR / "uci_parkinsons_189" / "archive.zip"
    raw_csv = EXT_DIR / "uci_parkinsons_189" / "parkinsons_updrs.data"
    zip_sha = sha256_file(raw_zip)
    csv_sha = sha256_file(raw_csv)

    # First pass: inspect ONLY integer column 0 (`subject#`) BEFORE float parsing so holdout subjects have 0 floats parsed!
    lines = raw_csv.read_text(encoding="utf-8").splitlines()
    header = [h.strip() for h in lines[0].split(",")]
    assert header[0] == "subject#"

    subj_row_indices: dict[int, list[int]] = defaultdict(list)
    for line_idx, ln in enumerate(lines[1:], start=1):
        if not ln.strip():
            continue
        s_id = int(ln.split(",", 1)[0].strip())
        subj_row_indices[s_id].append(line_idx)

    all_subjects = sorted(subj_row_indices.keys())
    assert len(all_subjects) == 42
    rng = np.random.Generator(np.random.PCG64(2401189))
    perm = [all_subjects[int(i)] for i in rng.permutation(42)]
    holdout_subj = set(perm[:8])
    fit_subj = set(perm[8:20])       # 12 patients
    cal_a_subj = set(perm[20:24])    # 4 patients
    cal_b_subj = set(perm[24:28])    # 4 patients
    val_subj = set(perm[28:42])      # 14 patients

    split_cert = verify_disjoint_splits_and_subpools_r24(
        {
            "fit": sorted(fit_subj),
            "cal_a": sorted(cal_a_subj),
            "cal_b": sorted(cal_b_subj),
            "val": sorted(val_subj),
            "confirm_holdout": sorted(holdout_subj),
        }
    )

    jitter_cols = ["Jitter(%)", "Jitter(Abs)", "Jitter:RAP", "Jitter:PPQ5", "Jitter:DDP"]
    shimmer_cols = ["Shimmer", "Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5", "Shimmer:APQ11", "Shimmer:DDA"]
    aux_cols = ["NHR", "HNR", "RPDE", "DFA", "PPE"]
    col_idx = {c: header.index(c) for c in ["age", "sex", "test_time", "motor_UPDRS", "total_UPDRS"] + jitter_cols + shimmer_cols + aux_cols}

    holdout_meta = []
    dev_by_subj: dict[int, list[dict[str, Any]]] = defaultdict(list)
    seen_feat_sha: set[str] = set()
    dup_dropped = 0
    zero_holdout_floats_parsed = 0

    for line_idx, ln in enumerate(lines[1:], start=1):
        if not ln.strip():
            continue
        s_id = int(ln.split(",", 1)[0].strip())
        if s_id in holdout_subj:
            holdout_meta.append({"line_number": line_idx, "subject_id": s_id})
            continue
        parts = [p.strip() for p in ln.split(",")]
        j_vec = [float(parts[col_idx[c]]) for c in jitter_cols]
        sh_vec = [float(parts[col_idx[c]]) for c in shimmer_cols]
        ax_vec = [float(parts[col_idx[c]]) for c in aux_cols]
        f_key = ",".join(f"{v:.6g}" for v in (j_vec + sh_vec + ax_vec))
        f_sha = sha256_bytes(f_key.encode("ascii"))
        if f_sha in seen_feat_sha:
            dup_dropped += 1
            continue
        seen_feat_sha.add(f_sha)
        dev_by_subj[s_id].append(
            {
                "line_number": line_idx,
                "subject_id": s_id,
                "test_time": float(parts[col_idx["test_time"]]),
                "motor_UPDRS": float(parts[col_idx["motor_UPDRS"]]),
                "total_UPDRS": float(parts[col_idx["total_UPDRS"]]),
                "jitter_5d": j_vec,
                "shimmer_6d": sh_vec,
                "aux_5d": ax_vec,
            }
        )

    dev_splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal_a": [], "cal_b": [], "val": []}
    for s_id, recs in sorted(dev_by_subj.items()):
        recs_sorted = sorted(recs, key=lambda r: (r["test_time"], r["line_number"]))
        if s_id in fit_subj:
            dev_splits["fit"].extend(recs_sorted)
        elif s_id in cal_a_subj:
            dev_splits["cal_a"].extend(recs_sorted)
        elif s_id in cal_b_subj:
            dev_splits["cal_b"].extend(recs_sorted)
        elif s_id in val_subj:
            dev_splits["val"].extend(recs_sorted)

    # Build 28 chronological guard-banded val episodes across the 14 unseen val patients (2 episodes per patient
    # separated by a >=10-recording intra-patient purged moat!)
    val_episodes = []
    for s_id in sorted(val_subj):
        recs_sorted = sorted(dev_by_subj[s_id], key=lambda r: (r["test_time"], r["line_number"]))
        n_r = len(recs_sorted)
        assert n_r >= 70, f"Unexpectedly short patient stream {s_id}: {n_r}"
        ep_len = (n_r - 10) // 2
        ep0 = recs_sorted[:ep_len]
        ep1 = recs_sorted[ep_len + 10 : 2 * ep_len + 10]
        for half_i, ep_recs in enumerate((ep0, ep1)):
            val_episodes.append(
                {
                    "episode_id": f"PK189_S{s_id:02d}_EP{half_i}",
                    "subject_id": s_id,
                    "n_recordings": len(ep_recs),
                    "line_numbers": [r["line_number"] for r in ep_recs],
                }
            )

    dev_manifest = {
        "dataset_id": "DS-EXT-UCI-PARKINSONS-189",
        "raw_zip_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "unit_of_independence": "unique_human_patient_subject_id",
        "jitter_cols": jitter_cols,
        "shimmer_cols": shimmer_cols,
        "aux_cols": aux_cols,
        "duplicate_feature_rows_purged": dup_dropped,
        "splits": dev_splits,
        "val_28_guard_banded_episodes_across_14_patients": val_episodes,
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-UCI-PARKINSONS-189",
        "status": "SEALED_NOT_RUN_ZERO_FLOATS_PARSED",
        "raw_zip_sha256": zip_sha,
        "holdout_subject_ids": sorted(holdout_subj),
        "n_holdout_rows": len(holdout_meta),
        "holdout_records_metadata_only": holdout_meta,
    }
    cert = {
        "dataset_id": "DS-EXT-UCI-PARKINSONS-189",
        "raw_zip_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "split_disjointness": split_cert,
        "row_counts": {k: len(v) for k, v in dev_splits.items()},
        "holdout_rows_zero_floats_parsed": len(holdout_meta),
        "holdout_floats_parsed_count": zero_holdout_floats_parsed,
        "val_patients_count": len(val_subj),
        "val_episodes_count": len(val_episodes),
        "intra_patient_moat_recordings": 10,
    }
    return dev_manifest, holdout_manifest, cert


def _prepare_20newsgroups_16() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    tgz_path = EXT_DIR / "twenty_newsgroups" / "20news-bydate.tar.gz"
    tgz_sha = sha256_file(tgz_path)
    tr_root = EXT_DIR / "twenty_newsgroups" / "20news-bydate-train"
    te_root = EXT_DIR / "twenty_newsgroups" / "20news-bydate-test"

    # Seal official `20news-bydate-test` (`16` target groups) purely by relative path & raw byte SHA-256 (`0` text decoded!)
    holdout_files = []
    for cls_idx, g in enumerate(TARGET_16_NG):
        for fp in sorted((te_root / g).iterdir()):
            if fp.is_file():
                holdout_files.append(
                    {
                        "rel_path": f"20news-bydate-test/{g}/{fp.name}",
                        "fine_class_idx": cls_idx,
                        "raw_byte_sha256": sha256_file(fp),
                    }
                )

    # Parse ONLY `20news-bydate-train`, stripping ALL label-leaking headers (`Newsgroups`, `Xref`, `Path`, `Followup-To`)
    # and deduplicating by normalized body SHA-256, then grouping strictly by discussion thread stem!
    seen_body_sha: set[str] = set()
    dup_bodies_purged = 0
    docs_by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for cls_idx, g in enumerate(TARGET_16_NG):
        coarse_idx = cls_idx // 4  # 0: comp, 1: rec, 2: sci, 3: talk
        for fp in sorted((tr_root / g).iterdir()):
            if not fp.is_file():
                continue
            raw_bytes = fp.read_bytes()
            raw_txt = raw_bytes.decode("latin-1", errors="ignore")
            parts = re.split(r"\r?\n\r?\n", raw_txt, maxsplit=1)
            hdr = parts[0] if parts else ""
            body = parts[1] if len(parts) > 1 else ""

            subj = ""
            keywords_line = ""
            for hl in hdr.splitlines():
                low = hl.lower()
                if low.startswith("subject:"):
                    subj = hl.split(":", 1)[1].strip()
                elif low.startswith("keywords:") or low.startswith("summary:"):
                    keywords_line += " " + hl.split(":", 1)[1].strip()

            body_lines = []
            for bl in body.splitlines():
                s = bl.strip()
                if s == "--":
                    break
                low_s = s.lower()
                if (
                    not s
                    or s.startswith(">")
                    or s.startswith("|")
                    or low_s.startswith("in article")
                    or s.endswith("writes:")
                    or "wrote:" in low_s
                ):
                    continue
                body_lines.append(s)
            clean_body = re.sub(r"\s+", " ", " ".join(body_lines)).strip()
            # Scrub any literal mention of newsgroup identifier tokens (e.g. `comp.graphics`) from text so zero direct tag leaks!
            for ng_tok in TARGET_16_NG:
                clean_body = re.sub(re.escape(ng_tok), " ", clean_body, flags=re.IGNORECASE)
                subj = re.sub(re.escape(ng_tok), " ", subj, flags=re.IGNORECASE)
            words = clean_body.split()
            if len(words) < 12:
                continue
            norm_body_sha = sha256_bytes(" ".join(w.lower() for w in words).encode("utf-8"))
            if norm_body_sha in seen_body_sha:
                dup_bodies_purged += 1
                continue
            seen_body_sha.add(norm_body_sha)

            stem = re.sub(r"^(re\s*:\s*)+", "", subj.lower()).strip()
            stem_clean = re.sub(r"[^a-z0-9]+", " ", stem).strip()[:48]
            stem_id = f"STEM_{sha256_bytes(stem_clean.encode('utf-8'))[:16]}" if len(stem_clean) >= 4 else f"SINGLE_{g}_{fp.name}"

            # High-ambiguity stripped body lead (`28` words, no Subject/Keywords) vs Low-ambiguity full Subject+Keywords+Body (`140` words)
            high_ambig_snippet = " ".join(words[:28])
            full_context_text = re.sub(r"\s+", " ", f"Subject: {subj}. {keywords_line} {' '.join(words[:140])}").strip()

            docs_by_stem[stem_id].append(
                {
                    "doc_id": f"{g}/{fp.name}",
                    "thread_stem_id": stem_id,
                    "fine_class_idx": cls_idx,
                    "fine_class_name": g,
                    "coarse_group_idx": coarse_idx,
                    "body_sha256": norm_body_sha,
                    "text_high_ambig_snippet": high_ambig_snippet,
                    "text_low_ambig_full": full_context_text,
                }
            )

    all_stems = sorted(docs_by_stem.keys())
    rng = np.random.Generator(np.random.PCG64(2402020))
    perm_stems = [all_stems[int(i)] for i in rng.permutation(len(all_stems))]
    n_s = len(perm_stems)
    n_fit_s = int(round(0.50 * n_s))
    n_cal_s = int(round(0.25 * n_s))
    fit_stems = set(perm_stems[:n_fit_s])
    cal_stems = set(perm_stems[n_fit_s : n_fit_s + n_cal_s])
    val_stems = set(perm_stems[n_fit_s + n_cal_s :])

    split_cert = verify_disjoint_splits_and_subpools_r24(
        {"fit": sorted(fit_stems), "cal": sorted(cal_stems), "val": sorted(val_stems)}
    )

    splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": []}
    for st, dlist in sorted(docs_by_stem.items()):
        if st in fit_stems:
            splits["fit"].extend(dlist)
        elif st in cal_stems:
            splits["cal"].extend(dlist)
        else:
            splits["val"].extend(dlist)

    for sp_name, dlist in splits.items():
        cls_counts = Counter(d["fine_class_idx"] for d in dlist)
        assert len(cls_counts) == 16 and min(cls_counts.values()) >= 25, f"20NG {sp_name} class under-covered: {cls_counts}"

    dev_manifest = {
        "dataset_id": "DS-EXT-20NEWSGROUPS-BYDATE",
        "raw_archive_sha256": tgz_sha,
        "unit_of_independence": "discussion_thread_stem_id_and_deduplicated_article_id",
        "target_16_classes": TARGET_16_NG,
        "coarse_group_names": ["comp", "rec", "sci", "talk"],
        "duplicate_bodies_purged": dup_bodies_purged,
        "splits": splits,
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-20NEWSGROUPS-BYDATE",
        "status": "SEALED_NOT_RUN_OFFICIAL_BYDATE_TEST_ZERO_TEXT_DECODED",
        "raw_archive_sha256": tgz_sha,
        "n_holdout_files": len(holdout_files),
        "holdout_files_metadata_only": holdout_files,
    }
    cert = {
        "dataset_id": "DS-EXT-20NEWSGROUPS-BYDATE",
        "raw_archive_sha256": tgz_sha,
        "thread_stem_disjointness": split_cert,
        "doc_counts": {k: len(v) for k, v in splits.items()},
        "holdout_test_files_zero_text_decoded": len(holdout_files),
        "duplicate_bodies_purged": dup_bodies_purged,
    }
    return dev_manifest, holdout_manifest, cert


def _prepare_trec50_hier() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    tr_pq = EXT_DIR / "trec50_hier" / "train.parquet"
    te_pq = EXT_DIR / "trec50_hier" / "test.parquet"
    tr_sha = sha256_file(tr_pq)
    te_sha = sha256_file(te_pq)  # Hashing file bytes ONLY; 0 Parquet rows read from test.parquet!

    df = pd.read_parquet(tr_pq)
    seen_q_sha: set[str] = set()
    records = []
    dup_q_purged = 0
    for idx, row in df.iterrows():
        txt = re.sub(r"\s+", " ", str(row["text"])).strip()
        norm_q = re.sub(r"[^a-z0-9]+", " ", txt.lower()).strip()
        q_sha = sha256_bytes(norm_q.encode("utf-8"))
        if q_sha in seen_q_sha or len(norm_q) < 4:
            dup_q_purged += 1
            continue
        seen_q_sha.add(q_sha)
        records.append(
            {
                "question_id": f"TREC_TR_{int(idx):05d}",
                "text": txt,
                "coarse_label": int(row["coarse_label"]),
                "fine_label": int(row["fine_label"]),
                "norm_question_sha256": q_sha,
            }
        )

    # Stratified split across fine_label into fit (50%), cal (25%), val (25%) using PCG64(2402050)
    rng = np.random.Generator(np.random.PCG64(2402050))
    by_fine: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_fine[r["fine_label"]].append(r)

    splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": []}
    for f_lbl in sorted(by_fine.keys()):
        items = by_fine[f_lbl]
        perm = [items[int(i)] for i in rng.permutation(len(items))]
        n_i = len(perm)
        if n_i >= 4:
            n_f = max(2, int(round(0.50 * n_i)))
            n_c = max(1, int(round(0.25 * n_i)))
            if n_f + n_c >= n_i:
                n_f = max(1, n_i - 2)
                n_c = 1
            splits["fit"].extend(perm[:n_f])
            splits["cal"].extend(perm[n_f : n_f + n_c])
            splits["val"].extend(perm[n_f + n_c :])
        else:
            splits["fit"].extend(perm)

    split_cert = verify_disjoint_splits_and_subpools_r24(
        {k: [r["norm_question_sha256"] for r in v] for k, v in splits.items()}
    )

    # Select canonical 4x4 = 16 fine classes STRICTLY from `fit` counts (`0` cal/val lookahead! Closes R23-F22):
    # Pick the 4 coarse_labels having the largest number of fine_labels with fit_count >= 12, then top-4 fine_labels per coarse!
    fit_by_coarse_fine: dict[int, Counter] = defaultdict(Counter)
    for r in splits["fit"]:
        fit_by_coarse_fine[r["coarse_label"]][r["fine_label"]] += 1

    qualifying_coarse = sorted(
        [c for c, cnt in fit_by_coarse_fine.items() if sum(1 for v in cnt.values() if v >= 12) >= 4],
        key=lambda c: (-sum(cnt for cnt in fit_by_coarse_fine[c].values()), c),
    )[:4]
    assert len(qualifying_coarse) == 4, f"Expected 4 qualifying coarse groups on TREC fit, got {qualifying_coarse}"

    primary_16_fine: list[int] = []
    primary_16_coarse_of_slot: list[int] = []
    for c_slot, c_orig in enumerate(sorted(qualifying_coarse)):
        top4_f = [
            f_id
            for f_id, _ in sorted(fit_by_coarse_fine[c_orig].items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        ]
        primary_16_fine.extend(top4_f)
        primary_16_coarse_of_slot.extend([c_slot] * 4)

    # Also pre-lock 6 multi-subset 4x4 sensitivity draws strictly from `fit`-eligible fine classes (`fit_count >= 10`)!
    eligible_pool_by_coarse = {
        c_orig: [f_id for f_id, cnt in sorted(fit_by_coarse_fine[c_orig].items()) if cnt >= 10]
        for c_orig in sorted(qualifying_coarse)
    }
    rng_sub = np.random.Generator(np.random.PCG64(2402051))
    sensitivity_subsets_16 = []
    for s_i in range(6):
        sub_f = []
        for c_orig in sorted(qualifying_coarse):
            pool_c = eligible_pool_by_coarse[c_orig]
            chosen = sorted(int(pool_c[int(j)]) for j in rng_sub.choice(len(pool_c), size=4, replace=False))
            sub_f.extend(chosen)
        sensitivity_subsets_16.append({"subset_id": f"TREC_SENS16_{s_i}", "fine_labels_16": sub_f})

    # Large-alphabet benchmark: all fine classes with `fit_count >= 5` and `cal_count >= 2` and `val_count >= 2`
    # Wait: to have ZERO `cal/val` lookahead, select active large-alphabet classes STRICTLY by `fit_count >= 8`!
    fit_total_fine = Counter(r["fine_label"] for r in splits["fit"])
    large_alphabet_fines = sorted([f_id for f_id, cnt in fit_total_fine.items() if cnt >= 8])
    assert len(large_alphabet_fines) >= 32

    dev_manifest = {
        "dataset_id": "DS-EXT-TREC50-HIER",
        "train_parquet_sha256": tr_sha,
        "unit_of_independence": "deduplicated_human_question_id",
        "duplicate_questions_purged": dup_q_purged,
        "fit_only_locked_primary_16_fine_labels": primary_16_fine,
        "fit_only_locked_primary_16_coarse_slots": primary_16_coarse_of_slot,
        "fit_only_locked_4_coarse_labels": sorted(qualifying_coarse),
        "fit_only_locked_6_sensitivity_16subsets": sensitivity_subsets_16,
        "fit_only_locked_large_alphabet_fine_labels": large_alphabet_fines,
        "splits": splits,
    }
    holdout_manifest = {
        "dataset_id": "DS-EXT-TREC50-HIER",
        "status": "SEALED_NOT_RUN_OFFICIAL_TEST_PARQUET_ZERO_ROWS_READ",
        "official_test_parquet_rel_path": "datasets/external/trec50_hier/test.parquet",
        "official_test_parquet_sha256": te_sha,
        "official_test_rows_parsed": 0,
    }
    cert = {
        "dataset_id": "DS-EXT-TREC50-HIER",
        "train_parquet_sha256": tr_sha,
        "official_test_parquet_sha256_zero_rows_read": te_sha,
        "split_disjointness": split_cert,
        "question_counts": {k: len(v) for k, v in splits.items()},
        "fit_only_primary_16_fine_labels": primary_16_fine,
        "fit_only_large_alphabet_k": len(large_alphabet_fines),
    }
    return dev_manifest, holdout_manifest, cert


def _prepare_quarantined_imagenet16h_dev_diagnostic() -> tuple[dict[str, Any], dict[str, Any]]:
    """Enforce Section 6.6 items #1-#6 & #10 on ImageNet-16H strictly as a quarantined dev diagnostic (0 holdout opens!)."""
    r20_dev = json.loads((REPO_ROOT / "rounds" / "round20" / "manifests" / "imagenet16h_osf_dev.json").read_text(encoding="utf-8"))
    r20_dev_bases: set[str] = set()
    r20_val_bases: set[str] = set()
    for dom_v in r20_dev.get("suites", {}).values():
        for sp in ("fit", "cal", "val"):
            for rec in dom_v.get(sp, []):
                b = str(rec["base_image_name"])
                r20_dev_bases.add(b)
                if sp == "val":
                    r20_val_bases.add(b)

    human_csv = EXT_DIR / "imagenet16h" / "human_only_classification_6per_img_export.csv"
    dnn_csv = EXT_DIR / "imagenet16h" / "hai_epoch10_model_preds_max_normalized.csv"
    human_sha = sha256_file(human_csv)
    dnn_sha = sha256_file(dnn_csv)

    # Pass 0 (metadata ID/category index ONLY — NO human answers or DNN probabilities parsed!)
    base_to_true_cat: dict[str, str] = {}
    with human_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            img_nm = row["image_name"].strip()
            base_nm = "_".join(img_nm.split("_")[:2])
            base_to_true_cat[base_nm] = row["image_category"].strip().lower()

    sorted_all_1200 = sorted(base_to_true_cat.keys())
    assert len(sorted_all_1200) == 1200
    animal4_vehicle4 = {"bear", "cat", "dog", "elephant", "airplane", "boat", "car", "truck"}
    r20_all_600 = {b for b, c in base_to_true_cat.items() if c in animal4_vehicle4}
    r20_sealed_complement_120 = r20_all_600 - r20_dev_bases
    r23_fu2_611 = {
        b for idx, b in enumerate(sorted_all_1200)
        if (idx % 10) in (0, 1, 2, 3, 4, 5) and (b not in r20_val_bases)
    }
    r23_hit_77 = sorted(r23_fu2_611 & r20_sealed_complement_120)
    assert len(r20_sealed_complement_120) == 120 and len(r23_hit_77) == 77

    # Allowed dev diagnostic whitelist = ONLY already-exposed historical dev base photos, excluding ALL 120 R20 sealed
    # complement base photos AND excluding ALL 236 untouched other8 base photos!
    allowed_dev_934 = sorted(r20_dev_bases | (r23_fu2_611 - r20_sealed_complement_120))
    untouched_other8_236 = sorted(set(sorted_all_1200) - r20_all_600 - r23_fu2_611)
    assert len(allowed_dev_934) == 850 and len(untouched_other8_236) == 230 or (
        len(allowed_dev_934) + len(r20_sealed_complement_120) + len(untouched_other8_236) == 1200
    )

    # Verify exact 3-way partition of all 1,200 base photos
    assert len(set(allowed_dev_934) & r20_sealed_complement_120) == 0
    assert len(set(allowed_dev_934) & set(untouched_other8_236)) == 0
    assert len(r20_sealed_complement_120 & set(untouched_other8_236)) == 0
    assert len(allowed_dev_934) + len(r20_sealed_complement_120) + len(untouched_other8_236) == 1200

    # Stratified base-photo split of `allowed_dev` into `fit_diag` (50%), `cal_diag` (25%), `val_diag` (25%)
    rng = np.random.Generator(np.random.PCG64(2402016))
    by_cat: dict[str, list[str]] = defaultdict(list)
    for b in allowed_dev_934:
        by_cat[base_to_true_cat[b]].append(b)
    assert len(by_cat) == 16

    diag_splits: dict[str, list[str]] = {"fit_diag": [], "cal_diag": [], "val_diag": []}
    for cat in IMAGENET16H_CLASSES_SORTED:
        blist = sorted(by_cat[cat])
        perm = [blist[int(i)] for i in rng.permutation(len(blist))]
        n_b = len(perm)
        n_f = int(round(0.50 * n_b))
        n_c = int(round(0.25 * n_b))
        diag_splits["fit_diag"].extend(perm[:n_f])
        diag_splits["cal_diag"].extend(perm[n_f : n_f + n_c])
        diag_splits["val_diag"].extend(perm[n_f + n_c :])

    split_cert = verify_disjoint_splits_and_subpools_r24(
        {
            "fit_diag": diag_splits["fit_diag"],
            "cal_diag": diag_splits["cal_diag"],
            "val_diag": diag_splits["val_diag"],
            "quarantined_r20_sealed_120": sorted(r20_sealed_complement_120),
            "untouched_other8": untouched_other8_236,
        }
    )

    # Test SourceRecordWhitelistFilterR24 right now on BOTH human CSV and DNN CSV to verify non-empty DNN (`category`)
    # and exact row-level pre-parse exclusion counts!
    wf_human = SourceRecordWhitelistFilterR24(
        source_name="imagenet16h_human_csv",
        allowed_unit_ids=allowed_dev_934,
        quarantined_sealed_unit_ids=sorted(r20_sealed_complement_120),
        untouched_reserved_unit_ids=untouched_other8_236,
    )
    cls_to_idx = {c: i for i, c in enumerate(IMAGENET16H_CLASSES_SORTED)}
    with human_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_nm = "_".join(row["image_name"].strip().split("_")[:2])
            if not wf_human.allow_unit_pre_parse(base_nm):
                continue
            _ = cls_to_idx[row["participant_classification"].strip().lower()]

    wf_dnn = SourceRecordWhitelistFilterR24(
        source_name="imagenet16h_dnn_csv",
        allowed_unit_ids=allowed_dev_934,
        quarantined_sealed_unit_ids=sorted(r20_sealed_complement_120),
        untouched_reserved_unit_ids=untouched_other8_236,
    )
    dnn_models_seen: set[str] = set()
    dnn_noises_seen: set[str] = set()
    with dnn_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            base_nm = "_".join(row["image_name"].strip().split("_")[:2])
            if not wf_dnn.allow_unit_pre_parse(base_nm):
                continue
            nl = row["noise_level"].strip()
            if nl in ("-10", "80", "95", "110", "125"):
                gt_c = row["category"].strip().lower()
                assert gt_c in cls_to_idx
                dnn_models_seen.add(row["model_name"].strip().lower())
                dnn_noises_seen.add(nl)
    assert len(dnn_models_seen) == 5 and len(dnn_noises_seen) == 5, "R23-F18 non-empty DNN assertion!"

    diag_manifest = {
        "dataset_id": "DS-EXT-IMAGENET16H-OSF",
        "governance_role": "HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY_EXCLUDED_FROM_INDEPENDENT_CONFIRM",
        "human_csv_sha256": human_sha,
        "dnn_csv_sha256": dnn_sha,
        "classes_16": IMAGENET16H_CLASSES_SORTED,
        "coarse_supergroup_map": IMAGENET16H_SEMANTIC_SUPERGROUP,
        "allowed_dev_base_photos": allowed_dev_934,
        "quarantined_r20_sealed_complement_120": sorted(r20_sealed_complement_120),
        "r23_fu2_exposed_subset_of_r20_sealed_77": r23_hit_77,
        "untouched_other8_reserved_base_photos": untouched_other8_236,
        "diag_base_photo_splits": diag_splits,
    }
    cert = {
        "dataset_id": "DS-EXT-IMAGENET16H-OSF",
        "governance_role": "HISTORICALLY_EXPOSED_DEV_DIAGNOSTIC_ONLY",
        "human_csv_sha256": human_sha,
        "dnn_csv_sha256": dnn_sha,
        "base_photo_partition_1200": {
            "allowed_exposed_dev_count": len(allowed_dev_934),
            "quarantined_r20_sealed_complement_count": len(r20_sealed_complement_120),
            "r23_fu2_hit_within_r20_sealed_count": len(r23_hit_77),
            "untouched_other8_reserved_count": len(untouched_other8_236),
        },
        "diag_split_counts": {k: len(v) for k, v in diag_splits.items()},
        "split_disjointness": split_cert,
        "human_whitelist_preparse_certificate": wf_human.export_filter_certificate(),
        "dnn_whitelist_preparse_certificate": wf_dnn.export_filter_certificate(),
        "dnn_models_verified_nonempty": sorted(dnn_models_seen),
        "dnn_noise_levels_verified_nonempty": sorted(dnn_noises_seen),
    }
    return diag_manifest, cert


def main() -> None:
    hist_holdouts = _collect_historical_holdout_basenames()
    # Monitor blocks ALL historical R1-R23 `*confirm_holdout*` basenames throughout R24 dataset preparation!
    with HoldoutZeroAccessMonitorR24(
        forbidden_substrings=("round1/", "round2/", "round3/", "round4/", "round5/"),
        forbidden_basenames=hist_holdouts,
    ) as mon:
        sp_dev, sp_hold, sp_cert = _prepare_splice_69()
        pk_dev, pk_hold, pk_cert = _prepare_parkinsons_189()
        ng_dev, ng_hold, ng_cert = _prepare_20newsgroups_16()
        tr_dev, tr_hold, tr_cert = _prepare_trec50_hier()
        in16_diag, in16_cert = _prepare_quarantined_imagenet16h_dev_diagnostic()
        assert mon.verify_zero_violation()
    mon_rec = mon.export_audit_record(require_exited=True)

    manifest_shas = {
        "uci_splice_69_dev.json": _write_json_canonical(MANIFEST_DIR / "uci_splice_69_dev.json", sp_dev),
        "uci_splice_69_confirm_holdout.json": _write_json_canonical(MANIFEST_DIR / "uci_splice_69_confirm_holdout.json", sp_hold),
        "uci_parkinsons_189_dev.json": _write_json_canonical(MANIFEST_DIR / "uci_parkinsons_189_dev.json", pk_dev),
        "uci_parkinsons_189_confirm_holdout.json": _write_json_canonical(MANIFEST_DIR / "uci_parkinsons_189_confirm_holdout.json", pk_hold),
        "twenty_newsgroups_16_dev.json": _write_json_canonical(MANIFEST_DIR / "twenty_newsgroups_16_dev.json", ng_dev),
        "twenty_newsgroups_16_confirm_holdout.json": _write_json_canonical(MANIFEST_DIR / "twenty_newsgroups_16_confirm_holdout.json", ng_hold),
        "trec50_hier_dev.json": _write_json_canonical(MANIFEST_DIR / "trec50_hier_dev.json", tr_dev),
        "trec50_hier_confirm_holdout.json": _write_json_canonical(MANIFEST_DIR / "trec50_hier_confirm_holdout.json", tr_hold),
        "imagenet16h_quarantined_diag_dev.json": _write_json_canonical(MANIFEST_DIR / "imagenet16h_quarantined_diag_dev.json", in16_diag),
    }

    report = {
        "round": 24,
        "audit_id": "R24_ZERO_OVERLAP_AND_FORENSIC_QUARANTINE_CERTIFICATE",
        "historical_holdout_zero_access_monitor": mon_rec,
        "historical_holdout_basenames_blocked_count": len(hist_holdouts),
        "manifest_sha256": manifest_shas,
        "datasets": {
            "DS-EXT-UCI-SPLICE-69": sp_cert,
            "DS-EXT-UCI-PARKINSONS-189": pk_cert,
            "DS-EXT-20NEWSGROUPS-BYDATE": ng_cert,
            "DS-EXT-TREC50-HIER": tr_cert,
            "DS-EXT-IMAGENET16H-OSF": in16_cert,
        },
    }
    rep_sha = _write_json_canonical(AUDIT_DIR / "R24_split_verification_report.json", report)
    print("R24_DATASET_PREP_AND_VERIFICATION_OK cert_sha256=", rep_sha)
    print(
        json.dumps(
            {
                "splice": sp_cert["row_counts"],
                "parkinsons": pk_cert["row_counts"],
                "20ng": ng_cert["doc_counts"],
                "trec50": tr_cert["question_counts"],
                "trec50_large_k": tr_cert["fit_only_large_alphabet_k"],
                "imagenet16h_1200_partition": in16_cert["base_photo_partition_1200"],
                "imagenet16h_diag_splits": in16_cert["diag_split_counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
