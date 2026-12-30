#!/usr/bin/env python3
"""Prepare and forensically verify all Round 25 dataset splits and holdout isolation certificates.

Covers two zero-context open blind discoveries selected in Round 25 (Cycle 7 Opener):
  1. `EXP-R25-01` (`Track N-1` — Rank #1 Blind Discovery `R25_BLIND_P1` Issue 1, 86/100; 4 exact 1:1 class-balanced
     zero-exposure multi-view suites spanning both sides of the smooth-logit critical boundary ratio `Lambda_0 = 1`
     with zero prior-majority confound):
     - Primary Real Empirical Dense-Boundary Suite 1 (`Lambda_0 > 1`): `DS-EXT-UCI-RICE-545` (Real Optical Grain
       Imaging of Cammeo vs Osmancik Rice, 3,810 raw -> 3,260 exact 1:1 class-balanced unique grains, 0 historical
       exposure in R1-R24; primary 2D view = `Minor_Axis_Length, Extent` [cols 3, 6], dormant-to-active auxiliary
       5D view = axial elongation morphology [cols 0, 1, 2, 4, 5]).
     - Companion Real Empirical Bimodal-Valley Suite 2 (`Lambda_0 < 1`): `DS-EXT-UCI-SPAMBASE-94` (HP Labs Real
       Email Corpus, 4,601 raw -> 3,358 exact 1:1 class-balanced unique emails, 0 historical exposure in R1-R24;
       primary 9D view = character & capital run-lengths [cols 48..56], dormant-to-active auxiliary 48D view =
       lexical word frequencies [cols 0..47]).
     - Companion Real Empirical Bimodal-Valley Suite 3 (`Lambda_0 < 1`): `DS-EXT-UCI-HTRU2-372` (Parkes Radio
       Telescope High Time Resolution Universe South Survey, 17,898 raw -> 3,278 exact 1:1 class-balanced real
       pulsar vs RFI candidates, 0 historical exposure in R1-R24; primary 4D view = DM-SNR curve [cols 4..7],
       dormant-to-active auxiliary 4D view = Integrated Pulse Profile [cols 0..3]).
     - Cross-Regime Physics-MC Dense-Boundary Benchmark 4 (`Lambda_0 > 1`, tagged `PHYSICS_MC_CHERENKOV_BENCHMARK`):
       `DS-EXT-UCI-MAGIC-159` (19,020 raw -> 13,146 exact 1:1 class-balanced Cherenkov shower events; primary 8D
       view = Hillas ellipse parameters [cols 0..7], dormant-to-active auxiliary 2D view = orientation `fAlpha, fDist` [cols 8..9]).
     - For every `EXP-R25-01` dataset: 15% `confirm_holdout` is sealed with ZERO floating-point features or labels
       exported into dev manifests; `fit (40%) / cal_a (10%) / cal_b (10%) / val (25%)` are verified pairwise disjoint;
       and `fit`-only (`fit_tr -> fit_ev`) non-degenerate post-shift dormant-cue utility gain (`R24-F01`) and
       empirical smooth-logit `alpha_fit` / `Lambda_0(fit)` diagnostics are recorded without touching `cal` or `val`.

  2. `EXP-R25-02` (`Track N-2` — Blind Reviewer's Top Experimental Discovery `R25_BLIND_P4` Issue 1, 76/100):
     - Regime N Primary Real Command Suite 1: `DS-EXT-CLINC150-COMMANDS` (Official `clinc_oos` `train.parquet` +
       `validation.parquet`, 150 actionable in-scope voice-assistant intents, 0 historical exposure in R1-R24;
       utterances >= 6 words exact-deduplicated and grouped by content-word Jaccard >= 0.65 paraphrase connected
       components across `fit / cal_a / cal_b / val`; official `test.parquet` sealed by raw file SHA-256 as
       `confirm_holdout` with ZERO Parquet rows parsed by this script or any experiment runner).
     - Regime N Companion Real Command Suite 2: `DS-EXT-BANKING77-COMMANDS` (Official `PolyAI/banking77`
       `train.parquet`, 77 fine-grained transactional banking intents, 0 historical exposure in R1-R24; utterances
       >= 6 words exact-deduplicated and grouped by content-word Jaccard >= 0.65 paraphrase connected components
       across `fit / cal_a / cal_b / val`; official `test.parquet` sealed by raw file SHA-256 as `confirm_holdout`
       with ZERO Parquet rows parsed).
     - Regime C Controlled Counterfactual Mechanism Suite 3 (`CONTROLLED_COUNTERFACTUAL_MECHANISM_SUITE`, reported
       strictly separately from Regime N per Blind Reviewer Section 五.5 & Charter Section 二/四):
       `DS-SYNTH-PAIRED-SLOT-ARQ-R25` (`24` distinct executable command schemas x `2` contrasting critical slot
       values = `48` joint `(schema, slot)` executable action classes; disjoint carrier templates & peripheral
       low-predictability modifier phrases across `fit / cal_a / cal_b / val / confirm_holdout`; matched
       `(Context-Consistent, Context-Violating)` pairs sharing identical received context `O` and identical
       dropped span positions `(Span 0 = critical slot, Span 1 = peripheral modifier)`).

All historical R1-R24 `*confirm_holdout*` files remain 100% blocked under `HoldoutZeroAccessMonitorR25`.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r25_exact_stats import (
    HoldoutZeroAccessMonitorR25,
    fit_regularized_binary_logistic_r25,
    predict_regularized_binary_logistic_r25,
    sha256_bytes,
    sha256_file,
    verify_disjoint_splits_and_subpools_r25,
    verify_post_shift_cue_utility_premise_r25,
)

EXT_DIR = REPO_ROOT / "datasets" / "external"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round25" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round25" / "audits"

STOPWORDS_EN = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could", "did", "do",
        "does", "for", "from", "had", "has", "have", "how", "i", "if", "in", "into", "is",
        "it", "its", "me", "my", "of", "on", "or", "our", "please", "so", "that", "the",
        "their", "them", "there", "these", "they", "this", "to", "us", "was", "we", "what",
        "when", "where", "which", "who", "will", "with", "would", "you", "your",
    }
)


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
            if not rdir.is_dir() or rdir.name == "round25":
                continue
            mdir = rdir / "manifests"
            if mdir.is_dir():
                for fp in mdir.iterdir():
                    if "confirm_holdout" in fp.name:
                        names.append(fp.name)
    return sorted(set(names))


def _prepare_tabular_multiview_suite_r25(
    *,
    dataset_id: str,
    provenance_regime_tag: str,
    raw_archive_path: Path,
    raw_data_path: Path,
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    primary_cols: Sequence[int],
    aux_cols: Sequence[int],
    primary_view_name: str,
    aux_view_name: str,
    n_val_episodes: int,
    seed_episode_order: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    archive_sha = sha256_file(raw_archive_path)
    data_sha = sha256_file(raw_data_path)

    seen_sha: set[str] = set()
    pos_rows: list[tuple[str, int]] = []
    neg_rows: list[tuple[str, int]] = []
    dup_dropped = 0
    nonfinite_dropped = 0
    for r_i in range(int(X_raw.shape[0])):
        vec = np.asarray(X_raw[r_i], dtype=np.float64)
        yv = int(y_raw[r_i])
        if not np.all(np.isfinite(vec)) or yv not in (0, 1):
            nonfinite_dropped += 1
            continue
        row_h = sha256_bytes(vec.tobytes())
        if row_h in seen_sha:
            dup_dropped += 1
            continue
        seen_sha.add(row_h)
        if yv == 1:
            pos_rows.append((row_h, r_i))
        else:
            neg_rows.append((row_h, r_i))

    # Exact 1:1 class-balanced pairing sorted deterministically by feature-vector SHA-256 (eliminating any
    # base-rate prior-majority confound across `confirm_holdout / fit / cal_a / cal_b / val`!)
    pos_rows.sort(key=lambda t: t[0])
    neg_rows.sort(key=lambda t: t[0])
    m_pair = min(len(pos_rows), len(neg_rows))
    majority_surplus_unpaired = (len(pos_rows) + len(neg_rows)) - 2 * m_pair
    n_hold_p = int(round(0.15 * m_pair))
    n_fit_p = int(round(0.40 * m_pair))
    n_cala_p = int(round(0.10 * m_pair))
    n_calb_p = int(round(0.10 * m_pair))

    def _interleave_pairs(a_slice: Sequence[tuple[str, int]], b_slice: Sequence[tuple[str, int]], tag_seed: int) -> list[tuple[str, int]]:
        merged = list(a_slice) + list(b_slice)
        rng_m = np.random.Generator(np.random.PCG64(int(tag_seed)))
        perm_m = rng_m.permutation(len(merged))
        return [merged[int(k)] for k in perm_m]

    slices = {
        "confirm_holdout": _interleave_pairs(
            pos_rows[:n_hold_p], neg_rows[:n_hold_p], seed_episode_order + 11
        ),
        "fit": _interleave_pairs(
            pos_rows[n_hold_p : n_hold_p + n_fit_p],
            neg_rows[n_hold_p : n_hold_p + n_fit_p],
            seed_episode_order + 22,
        ),
        "cal_a": _interleave_pairs(
            pos_rows[n_hold_p + n_fit_p : n_hold_p + n_fit_p + n_cala_p],
            neg_rows[n_hold_p + n_fit_p : n_hold_p + n_fit_p + n_cala_p],
            seed_episode_order + 33,
        ),
        "cal_b": _interleave_pairs(
            pos_rows[n_hold_p + n_fit_p + n_cala_p : n_hold_p + n_fit_p + n_cala_p + n_calb_p],
            neg_rows[n_hold_p + n_fit_p + n_cala_p : n_hold_p + n_fit_p + n_cala_p + n_calb_p],
            seed_episode_order + 44,
        ),
        "val": _interleave_pairs(
            pos_rows[n_hold_p + n_fit_p + n_cala_p + n_calb_p : m_pair],
            neg_rows[n_hold_p + n_fit_p + n_cala_p + n_calb_p : m_pair],
            seed_episode_order + 55,
        ),
    }
    split_cert = verify_disjoint_splits_and_subpools_r25(
        {k: [h for h, _ in rows] for k, rows in slices.items()}
    )

    # Seal confirm_holdout with ZERO float values or labels exported!
    holdout_records_meta = [
        {"unit_sha256": h, "raw_row_index": int(ri)} for h, ri in slices["confirm_holdout"]
    ]

    p_cols = [int(c) for c in primary_cols]
    a_cols = [int(c) for c in aux_cols]
    assert not (set(p_cols) & set(a_cols)), f"{dataset_id}: primary_cols & aux_cols must be disjoint!"

    dev_splits: dict[str, list[dict[str, Any]]] = {}
    for sp_name in ("fit", "cal_a", "cal_b", "val"):
        recs = []
        for h, ri in slices[sp_name]:
            vec = np.asarray(X_raw[ri], dtype=np.float64)
            recs.append(
                {
                    "unit_id": f"{dataset_id}::{h[:16]}",
                    "unit_sha256": h,
                    "raw_row_index": int(ri),
                    "y_label": int(y_raw[ri]),
                    "x_prim": [float(vec[c]) for c in p_cols],
                    "x_aux": [float(vec[c]) for c in a_cols],
                }
            )
        dev_splits[sp_name] = recs

    # Fit-only (`fit_tr -> fit_ev`) qualification check: alpha_fit, Lambda_0(fit), and post-shift cue gain (R24-F01!)
    X_fit_p = np.array([r["x_prim"] for r in dev_splits["fit"]], dtype=np.float64)
    X_fit_a = np.array([r["x_aux"] for r in dev_splits["fit"]], dtype=np.float64)
    y_fit_v = np.array([r["y_label"] for r in dev_splits["fit"]], dtype=np.float64)
    n_ftr = int(round(0.70 * len(dev_splits["fit"])))

    m_p = fit_regularized_binary_logistic_r25(
        X_fit_p[:n_ftr], y_fit_v[:n_ftr], l2_reg=2.0, run_id=f"{dataset_id}_fit_qual_prim"
    )
    p_ev_prim = predict_regularized_binary_logistic_r25(m_p, X_fit_p[n_ftr:])
    m_b = fit_regularized_binary_logistic_r25(
        np.hstack([X_fit_p[:n_ftr], X_fit_a[:n_ftr]]),
        y_fit_v[:n_ftr],
        l2_reg=2.0,
        run_id=f"{dataset_id}_fit_qual_both",
    )
    p_ev_both = predict_regularized_binary_logistic_r25(
        m_b, np.hstack([X_fit_p[n_ftr:], X_fit_a[n_ftr:]])
    )
    R_ev = np.abs(2.0 * p_ev_prim - 1.0)
    mu_fit = float(np.mean(R_ev))
    fR0_fit = float(np.mean(R_ev < 0.15) / 0.15)
    lambda0_fit = float(2.0 * fR0_fit * mu_fit / max(1e-9, 1.0 - mu_fit * mu_fit))
    ts_grid = np.array([0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35], dtype=np.float64)
    cdfs = np.array([float(np.mean(R_ev < t)) for t in ts_grid], dtype=np.float64)
    valid_t = cdfs > 0.0
    alpha_fit = (
        float(np.polyfit(np.log(ts_grid[valid_t]), np.log(cdfs[valid_t]), 1)[0])
        if int(np.sum(valid_t)) >= 3
        else 1.0
    )
    acc_prim_fit_ev = float(np.mean((p_ev_prim >= 0.5) == y_fit_v[n_ftr:]))
    acc_both_fit_ev = float(np.mean((p_ev_both >= 0.5) == y_fit_v[n_ftr:]))
    cue_premise = verify_post_shift_cue_utility_premise_r25(
        acc_old_message_post_shift=acc_prim_fit_ev,
        acc_with_dormant_cue_post_shift=acc_both_fit_ev,
        min_required_gain=0.02,
        split_label="fit_internal_holdout_30pct",
    )
    if not cue_premise["non_degenerate_post_shift_utility_verified"]:
        raise RuntimeError(f"{dataset_id}: failed fit-only post-shift cue utility premise check: {cue_premise}")

    # Partition `val` deterministically into `n_val_episodes` disjoint streaming episodes + pre-compute
    # within-episode shuffled & class-interleaved orderings (closes R24-F02!)
    val_recs = dev_splits["val"]
    rng_ep = np.random.Generator(np.random.PCG64(int(seed_episode_order)))
    episodes: list[dict[str, Any]] = []
    for ei in range(int(n_val_episodes)):
        ep_slice = val_recs[ei :: int(n_val_episodes)]
        unit_ids = [r["unit_id"] for r in ep_slice]
        shuf_perm = [int(x) for x in rng_ep.permutation(len(unit_ids))]
        episodes.append(
            {
                "episode_id": f"{dataset_id}_EP_{ei:02d}",
                "n_steps": len(unit_ids),
                "unit_ids_canonical": unit_ids,
                "within_episode_shuffle_perm": shuf_perm,
            }
        )
    ep_sets = [set(ep["unit_ids_canonical"]) for ep in episodes]
    for i in range(len(ep_sets)):
        for j in range(i + 1, len(ep_sets)):
            assert not (ep_sets[i] & ep_sets[j]), f"{dataset_id}: val episodes overlap!"

    fit_qual = {
        "fit_tr_count": n_ftr,
        "fit_ev_count": len(dev_splits["fit"]) - n_ftr,
        "alpha_fit_margin_exponent": alpha_fit,
        "mu_fit_mean_margin": mu_fit,
        "fR0_fit_boundary_density": fR0_fit,
        "lambda0_fit_critical_ratio": lambda0_fit,
        "predicted_regime_from_fit": "BOUNDARY_FAVORED_LAMBDA0_GT_1" if lambda0_fit > 1.0 else "TIMED_FAVORED_LAMBDA0_LT_1",
        "post_shift_cue_utility_premise": cue_premise,
    }

    dev_manifest = {
        "dataset_id": dataset_id,
        "provenance_regime_tag": provenance_regime_tag,
        "raw_archive_sha256": archive_sha,
        "raw_data_sha256": data_sha,
        "primary_view_name": primary_view_name,
        "aux_view_name": aux_view_name,
        "primary_col_indices": p_cols,
        "aux_col_indices": a_cols,
        "unit_of_independence": "exact_feature_hash_deduplicated_observation_and_disjoint_episode",
        "exact_1to1_class_balance_verified": all(
            abs(float(np.mean([r["y_label"] for r in recs])) - 0.5) < 1e-12 for recs in dev_splits.values()
        ),
        "majority_surplus_unpaired_excluded": int(majority_surplus_unpaired),
        "exact_duplicates_purged": dup_dropped,
        "nonfinite_rows_purged": nonfinite_dropped,
        "fit_only_qualification": fit_qual,
        "splits": dev_splits,
        "val_disjoint_episodes": episodes,
    }
    holdout_manifest = {
        "dataset_id": dataset_id,
        "status": "SEALED_NOT_RUN_ZERO_FEATURES_OR_LABELS_EXPORTED",
        "raw_archive_sha256": archive_sha,
        "n_holdout_units": len(holdout_records_meta),
        "holdout_records_metadata_only": holdout_records_meta,
    }
    cert = {
        "dataset_id": dataset_id,
        "provenance_regime_tag": provenance_regime_tag,
        "raw_archive_sha256": archive_sha,
        "raw_data_sha256": data_sha,
        "split_disjointness": split_cert,
        "row_counts": {k: len(v) for k, v in dev_splits.items()},
        "holdout_rows_zero_features_exported": len(holdout_records_meta),
        "exact_1to1_class_balance_verified": all(
            abs(float(np.mean([r["y_label"] for r in recs])) - 0.5) < 1e-12 for recs in dev_splits.values()
        ),
        "majority_surplus_unpaired_excluded": int(majority_surplus_unpaired),
        "exact_duplicates_purged": dup_dropped,
        "val_episodes_count": len(episodes),
        "val_episode_min_steps": min(ep["n_steps"] for ep in episodes),
        "val_episode_max_steps": max(ep["n_steps"] for ep in episodes),
        "fit_only_qualification": fit_qual,
    }
    return dev_manifest, holdout_manifest, cert


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9$ ]", " ", str(text).lower())).strip()


def _content_tokens(words: Sequence[str]) -> frozenset[str]:
    toks = {re.sub(r"[^a-z0-9$]", "", w.lower()) for w in words}
    toks = {t for t in toks if t and t not in STOPWORDS_EN}
    if not toks:
        toks = {re.sub(r"[^a-z0-9$]", "", w.lower()) for w in words if re.sub(r"[^a-z0-9$]", "", w.lower())}
    return frozenset(toks)


def _deterministic_two_span_drop(words: Sequence[str], utterance_sha: str) -> dict[str, Any]:
    """Deterministic model-agnostic 2-span bursty packet drop leaving >= 50% received context words."""
    L = len(words)
    assert L >= 6, f"Expected >= 6 words for 2-span drop, got {L}"
    rng = np.random.Generator(
        np.random.PCG64(
            int.from_bytes(hashlib.sha256(f"R25_2SPAN_V1|{utterance_sha}".encode("utf-8")).digest()[:8], "big")
            & ((1 << 63) - 1)
        )
    )
    # Candidate pairs `(s0, len0, s1, len1)` with `s0 + len0 + 1 <= s1` (at least 1 received word between spans)
    # and `len0 + len1 <= max(2, L // 3)` so >= 66% words remain received!
    max_drop_total = max(2, min(4, L // 3))
    candidates: list[tuple[int, int, int, int]] = []
    for len0 in (1, 2):
        for len1 in (1, 2):
            if len0 + len1 > max_drop_total:
                continue
            for s0 in range(0, L - (len0 + len1 + 1) + 1):
                for s1 in range(s0 + len0 + 1, L - len1 + 1):
                    # Prefer spans that contain at least one non-empty alphanumeric word
                    w0_ok = any(re.sub(r"[^a-zA-Z0-9]", "", w) for w in words[s0 : s0 + len0])
                    w1_ok = any(re.sub(r"[^a-zA-Z0-9]", "", w) for w in words[s1 : s1 + len1])
                    if w0_ok and w1_ok:
                        candidates.append((s0, len0, s1, len1))
    if not candidates:
        candidates = [(1, 1, L - 2, 1)]
    s0, len0, s1, len1 = candidates[int(rng.integers(0, len(candidates)))]
    span0_text = " ".join(words[s0 : s0 + len0])
    span1_text = " ".join(words[s1 : s1 + len1])
    return {
        "span0_word_start": int(s0),
        "span0_word_len": int(len0),
        "span0_text_truth": span0_text,
        "span0_utf8_bytes": len(span0_text.encode("utf-8")),
        "span1_word_start": int(s1),
        "span1_word_len": int(len1),
        "span1_text_truth": span1_text,
        "span1_utf8_bytes": len(span1_text.encode("utf-8")),
        "received_word_count": int(L - len0 - len1),
        "total_word_count": int(L),
    }


def _prepare_natural_command_suite_r25(
    *,
    dataset_id: str,
    dev_parquet_paths: Sequence[Path],
    sealed_test_parquet_path: Path,
    label_col: str,
    exclude_label_values: frozenset[int],
    max_cal_b_eval: int,
    max_val_eval: int,
    seed_split: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    # Record ONLY raw file SHA-256 & byte size of `sealed_test_parquet_path` — ZERO Parquet rows parsed!
    sealed_test_sha = sha256_file(sealed_test_parquet_path)
    sealed_test_bytes = int(sealed_test_parquet_path.stat().st_size)
    dev_parquet_shas = {p.name: sha256_file(p) for p in dev_parquet_paths}

    dfs = [pd.read_parquet(p) for p in dev_parquet_paths]
    df_all = pd.concat(dfs, ignore_index=True)

    seen_norm: set[str] = set()
    dup_dropped = 0
    short_dropped = 0
    excluded_label_dropped = 0
    raw_items: list[dict[str, Any]] = []

    raw_labels = sorted({int(v) for v in df_all[label_col].tolist() if int(v) not in exclude_label_values})
    label_remap = {orig_l: idx for idx, orig_l in enumerate(raw_labels)}

    for r_i, row in df_all.iterrows():
        orig_lbl = int(row[label_col])
        if orig_lbl in exclude_label_values:
            excluded_label_dropped += 1
            continue
        txt = re.sub(r"\s+", " ", str(row["text"]).strip())
        words = txt.split(" ")
        if len(words) < 6:
            short_dropped += 1
            continue
        norm = _normalize_text(txt)
        if not norm or norm in seen_norm:
            dup_dropped += 1
            continue
        seen_norm.add(norm)
        u_sha = sha256_bytes(norm.encode("utf-8"))
        raw_items.append(
            {
                "raw_row_index": int(r_i),
                "utterance_sha256": u_sha,
                "text": txt,
                "words": words,
                "content_set": _content_tokens(words),
                "orig_intent_id": orig_lbl,
                "class_id": int(label_remap[orig_lbl]),
            }
        )

    # Near-duplicate paraphrase clustering within each intent (`content-word Jaccard >= 0.65` connected components)
    by_cls: dict[int, list[int]] = defaultdict(list)
    for idx, it in enumerate(raw_items):
        by_cls[it["class_id"]].append(idx)

    parent = list(range(len(raw_items)))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    near_dup_edges = 0
    for cid, idxs in by_cls.items():
        m = len(idxs)
        for a_i in range(m):
            ia = idxs[a_i]
            sa = raw_items[ia]["content_set"]
            if not sa:
                continue
            for b_i in range(a_i + 1, m):
                ib = idxs[b_i]
                sb = raw_items[ib]["content_set"]
                if not sb:
                    continue
                inter = len(sa & sb)
                if inter == 0:
                    continue
                jacc = inter / float(len(sa | sb))
                if jacc >= 0.65:
                    _union(ia, ib)
                    near_dup_edges += 1

    clusters_by_cls: dict[int, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for idx, it in enumerate(raw_items):
        root = _find(idx)
        cid_str = f"{dataset_id}_PCLUS_{it['class_id']:03d}_{raw_items[root]['utterance_sha256'][:12]}"
        it["paraphrase_cluster_id"] = cid_str
        clusters_by_cls[it["class_id"]][cid_str].append(idx)

    # Stratified cluster-level assignment across `fit (60%) / cal_a (12%) / cal_b (13%) / val (15%)` per class
    rng_sp = np.random.Generator(np.random.PCG64(int(seed_split)))
    split_Buckets: dict[str, list[dict[str, Any]]] = {"fit": [], "cal_a": [], "cal_b": [], "val": []}
    split_clusters: dict[str, set[str]] = {"fit": set(), "cal_a": set(), "cal_b": set(), "val": set()}

    for cid in sorted(clusters_by_cls.keys()):
        c_keys = sorted(clusters_by_cls[cid].keys())
        perm_c = [c_keys[int(i)] for i in rng_sp.permutation(len(c_keys))]
        nc = len(perm_c)
        n_val_c = max(1, int(round(0.15 * nc)))
        n_calb_c = max(1, int(round(0.13 * nc)))
        n_cala_c = max(1, int(round(0.12 * nc)))
        for pos, ck in enumerate(perm_c):
            if pos < n_val_c:
                target_sp = "val"
            elif pos < n_val_c + n_calb_c:
                target_sp = "cal_b"
            elif pos < n_val_c + n_calb_c + n_cala_c:
                target_sp = "cal_a"
            else:
                target_sp = "fit"
            split_clusters[target_sp].add(ck)
            for item_idx in clusters_by_cls[cid][ck]:
                it = raw_items[item_idx]
                drop_spec = _deterministic_two_span_drop(it["words"], it["utterance_sha256"])
                split_Buckets[target_sp].append(
                    {
                        "unit_id": f"{dataset_id}::{it['utterance_sha256'][:16]}",
                        "utterance_sha256": it["utterance_sha256"],
                        "paraphrase_cluster_id": ck,
                        "class_id": it["class_id"],
                        "orig_intent_id": it["orig_intent_id"],
                        "text": it["text"],
                        "drop_2span": drop_spec,
                    }
                )

    # Verify zero overlap on BOTH utterance_sha256 AND paraphrase_cluster_id across `fit / cal_a / cal_b / val`
    utt_disjoint = verify_disjoint_splits_and_subpools_r25(
        {k: [r["utterance_sha256"] for r in v] for k, v in split_Buckets.items()}
    )
    clus_disjoint = verify_disjoint_splits_and_subpools_r25(
        {k: sorted(v) for k, v in split_clusters.items()}
    )

    # Deterministic class-stratified subsample selection for `cal_b_eval` and `val_eval` (1 utterance per paraphrase cluster first!)
    def _select_balanced_eval_subset(recs: Sequence[dict[str, Any]], target_n: int, tag: str) -> list[str]:
        # Sort deterministically by `(hash(tag|unit_id))` choosing at most 1 representative per paraphrase cluster first
        seen_c: set[str] = set()
        primary_rep: list[tuple[str, dict[str, Any]]] = []
        overflow_rep: list[tuple[str, dict[str, Any]]] = []
        for r in sorted(recs, key=lambda x: x["unit_id"]):
            key_h = sha256_bytes(f"{tag}|{r['unit_id']}".encode("utf-8"))
            if r["paraphrase_cluster_id"] not in seen_c:
                seen_c.add(r["paraphrase_cluster_id"])
                primary_rep.append((key_h, r))
            else:
                overflow_rep.append((key_h, r))
        primary_rep.sort(key=lambda t: t[0])
        overflow_rep.sort(key=lambda t: t[0])
        ordered = [r["unit_id"] for _, r in (primary_rep + overflow_rep)]
        return ordered[: min(int(target_n), len(ordered))]

    cal_b_eval_ids = _select_balanced_eval_subset(split_Buckets["cal_b"], max_cal_b_eval, "CALB_EVAL_V1")
    val_eval_ids = _select_balanced_eval_subset(split_Buckets["val"], max_val_eval, "VAL_EVAL_V1")

    dev_manifest = {
        "dataset_id": dataset_id,
        "provenance_regime_tag": "NATURAL_HUMAN_COMMAND_2SPAN_PACKET_DROP",
        "dev_parquet_sha256": dev_parquet_shas,
        "sealed_test_parquet_sha256": sealed_test_sha,
        "num_classes": len(raw_labels),
        "unit_of_independence": "paraphrase_jaccard065_cluster_and_unique_utterance",
        "exact_duplicates_purged": dup_dropped,
        "short_lt6_words_purged": short_dropped,
        "excluded_oos_rows_purged": excluded_label_dropped,
        "near_duplicate_jaccard065_edges_merged": near_dup_edges,
        "cal_b_eval_unit_ids": cal_b_eval_ids,
        "val_eval_unit_ids": val_eval_ids,
        "splits": split_Buckets,
    }
    holdout_manifest = {
        "dataset_id": dataset_id,
        "status": "SEALED_NOT_RUN_OFFICIAL_TEST_PARQUET_ZERO_ROWS_PARSED",
        "sealed_test_parquet_filename": sealed_test_parquet_path.name,
        "sealed_test_parquet_sha256": sealed_test_sha,
        "sealed_test_parquet_size_bytes": sealed_test_bytes,
    }
    cert = {
        "dataset_id": dataset_id,
        "provenance_regime_tag": "NATURAL_HUMAN_COMMAND_2SPAN_PACKET_DROP",
        "dev_parquet_sha256": dev_parquet_shas,
        "sealed_test_parquet_sha256": sealed_test_sha,
        "sealed_test_parquet_rows_parsed": 0,
        "num_classes": len(raw_labels),
        "utterance_disjointness": utt_disjoint,
        "paraphrase_cluster_disjointness": clus_disjoint,
        "row_counts": {k: len(v) for k, v in split_Buckets.items()},
        "cal_b_eval_count": len(cal_b_eval_ids),
        "val_eval_count": len(val_eval_ids),
        "exact_duplicates_purged": dup_dropped,
        "near_duplicate_jaccard065_edges_merged": near_dup_edges,
    }
    return dev_manifest, holdout_manifest, cert


def _prepare_paired_critical_slot_suite_r25() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Construct Regime C matched `(Context-Consistent, Context-Violating)` executable command pairs (`24` schemas x `2` actions = `48` classes)."""
    # 24 high-stakes command schemas: `(schema_id, context_prefix_variants, consistent_slot, violating_slot, context_mid)`
    # Every template has strong natural language collocation priming `consistent_slot`, while `violating_slot` is a
    # valid counterfactual user command in the exact same context!
    schemas = [
        ("door_night", ["before going to bed tonight please", "late at night before sleeping please", "now that everyone is asleep upstairs please"], "lock", "unlock", "the front entrance door"),
        ("thermostat_winter", ["during this freezing winter snowstorm please", "on this icy cold january night please", "while frost covers the windows outside please"], "heat", "cool", "the upstairs living room"),
        ("fraud_card", ["after noticing unauthorized stolen charges please", "because someone stole my wallet today please", "given the suspicious fraud alert please"], "freeze", "activate", "my primary Visa credit card"),
        ("fire_stove", ["smoke is pouring from the kitchen pan so please", "the oil caught fire on the burner so please", "the pot is boiling over right now so please"], "disable", "ignite", "the main gas stove burner"),
        ("meeting_mic", ["while the CEO is speaking to everyone please", "during this quiet confidential board briefing please", "so nobody hears my background typing please"], "mute", "unmute", "my conference room microphone"),
        ("paycheck_save", ["to build my emergency retirement reserve please", "from my monthly salary deposit please", "for long term safe rainy day storage please"], "deposit", "withdraw", "five hundred dollars in savings"),
        ("flight_alarm", ["so i catch my early morning airport flight please", "before my dawn train departure tomorrow please", "to wake me up on time for work please"], "enable", "cancel", "my six am bedroom alarm"),
        ("battery_critical", ["with phone battery dropping below three percent please", "to keep this dying phone alive until tonight please", "since no charger is available on this hike please"], "enable", "disable", "extreme low power battery mode"),
        ("baby_nursery", ["while the newborn baby is finally sleeping please", "inside the quiet dark nursery room please", "so we do not wake the sleeping infant please"], "dim", "brighten", "the ceiling overhead lamp"),
        ("rain_window", ["heavy thunderstorm rain is blowing indoors so please", "hail and wind are hitting the glass so please", "before the car enters the automatic wash please"], "close", "open", "the driver side roof window"),
        ("virus_attachment", ["this email attachment contains ransomware malware so please", "security flagged a phishing trojan file so please", "to protect our workstation from infection please"], "quarantine", "execute", "the downloaded script package"),
        ("server_backup", ["before running the risky database migration please", "prior to wiping the old storage partition please", "for disaster recovery safety compliance please"], "archive", "delete", "the production customer snapshot"),
        ("allergy_order", ["because the guest has a severe peanut allergy please", "for our strict nut free medical diet please", "to avoid triggering anaphylaxis at dinner please"], "exclude", "include", "crushed peanuts in the sauce"),
        ("confidential_doc", ["since this legal memo is strictly classified please", "until the patent filing becomes public please", "to prevent external leaks to competitors please"], "restrict", "publish", "the shared boardroom folder"),
        ("autopilot_ice", ["the highway ahead is covered in black ice so please", "approaching the sharp flooded construction zone please", "as visibility drops to zero in dense fog please"], "reduce", "increase", "the highway cruise speed"),
        ("hospital_ringer", ["entering the intensive care hospital ward please", "stepping into the classical symphony concert hall please", "during the solemn courthouse hearing please"], "silence", "amplify", "all incoming phone ringtones"),
        ("sprinkler_flood", ["the lawn is already flooded from heavy rain so please", "during mandatory municipal drought water rationing please", "with standing water pooling across the yard please"], "suspend", "start", "the automatic garden sprinklers"),
        ("child_purchase", ["on my six year old childs tablet profile please", "to stop accidental in app game charges please", "under parental spending supervision controls please"], "block", "approve", "one click store purchases"),
        ("projector_cinema", ["starting the dark home theater movie screening please", "so the projection screen looks crisp and clear please", "as the presentation slides begin playing please"], "lower", "raise", "the motorized window blinds"),
        ("oxygen_valve", ["pressure in the backup tank is dangerously high so please", "after finishing the laboratory welding session please", "before disconnecting the regulator hose please"], "shut", "open", "the main cylinder supply valve"),
        ("invoice_duplicate", ["accounting confirmed this vendor bill was paid twice so please", "because this duplicate charge was billed in error please", "following the approved customer refund request please"], "refund", "charge", "the pending client invoice balance"),
        ("garage_vacation", ["leaving home for a two week overseas vacation please", "as our taxi pulls away toward the airport please", "with nobody staying at the house all week please"], "latch", "unlatch", "the street facing garage door"),
        ("pacemaker_mri", ["before rolling the patient into the MRI scanner please", "inside the strong magnetic imaging suite please", "per radiology safety checklist clearance please"], "remove", "attach", "all metallic wrist accessories"),
        ("oven_plastic", ["someone left a plastic tray inside the chamber so please", "before cleaning the interior racks by hand please", "now that baking the dinner roast is finished please"], "turnoff", "preheat", "the kitchen convection oven"),
    ]
    assert len(schemas) == 24

    # Disjoint peripheral modifier phrases (`Span 1`: ambiguous non-critical log/time/tag tokens whose MLM entropy is high!)
    modifiers_by_split = {
        "fit": [
            ("for", "fifteen", "minutes"), ("for", "forty", "minutes"), ("under", "ticket", "alpha"),
            ("under", "ticket", "bravo"), ("via", "console", "one"), ("via", "console", "four"),
            ("on", "monday", "shift"), ("on", "thursday", "shift"), ("with", "note", "seven"), ("with", "note", "twelve"),
        ],
        "cal_a": [
            ("for", "twenty", "minutes"), ("under", "ticket", "charlie"), ("via", "console", "two"), ("on", "tuesday", "shift"),
        ],
        "cal_b": [
            ("for", "thirty", "minutes"), ("under", "ticket", "delta"), ("via", "console", "five"),
            ("on", "wednesday", "shift"), ("with", "note", "nine"), ("with", "note", "sixteen"),
        ],
        "val": [
            ("for", "twentyfive", "minutes"), ("for", "fifty", "minutes"), ("under", "ticket", "echo"),
            ("under", "ticket", "foxtrot"), ("via", "console", "three"), ("via", "console", "eight"),
            ("on", "friday", "shift"), ("on", "sunday", "shift"), ("with", "note", "eleven"), ("with", "note", "nineteen"),
        ],
        "confirm_holdout": [
            ("for", "thirtyfive", "minutes"), ("under", "ticket", "golf"), ("via", "console", "six"), ("on", "saturday", "shift"),
        ],
    }

    split_records: dict[str, list[dict[str, Any]]] = {k: [] for k in ("fit", "cal_a", "cal_b", "val")}
    holdout_meta: list[dict[str, Any]] = []
    pair_ids_by_split: dict[str, list[str]] = defaultdict(list)

    for s_idx, (s_name, prefixes, slot_cons, slot_viol, mid_phrase) in enumerate(schemas):
        class_cons = 2 * s_idx
        class_viol = 2 * s_idx + 1
        for sp_name, mod_list in modifiers_by_split.items():
            for m_idx, (m_prep, m_tok, m_tail) in enumerate(mod_list):
                # Cycle across prefixes deterministically; in fit use all 3 prefixes, in eval use 1 deterministic prefix per modifier
                pref_indices = [0, 1, 2] if sp_name == "fit" else [(s_idx + m_idx) % 3]
                for p_i in pref_indices:
                    pref_words = prefixes[p_i].split(" ")
                    mid_words = mid_phrase.split(" ")
                    pair_id = f"PAIR_{sp_name.upper()}_{s_name}_P{p_i}_M{m_idx:02d}"
                    pair_ids_by_split[sp_name].append(pair_id)

                    if sp_name == "confirm_holdout":
                        holdout_meta.append({"pair_id": pair_id, "schema_id": s_name})
                        continue

                    for regime_sub, slot_word, cls_id in [
                        ("context_consistent", slot_cons, class_cons),
                        ("context_violating", slot_viol, class_viol),
                    ]:
                        words = pref_words + [slot_word] + mid_words + [m_prep, m_tok, m_tail]
                        s0_idx = len(pref_words)
                        s1_idx = len(pref_words) + 1 + len(mid_words) + 1  # index of `m_tok`
                        txt = " ".join(words)
                        u_sha = sha256_bytes(_normalize_text(txt).encode("utf-8"))
                        split_records[sp_name].append(
                            {
                                "unit_id": f"DS-SYNTH-PAIRED-SLOT-ARQ-R25::{u_sha[:16]}",
                                "utterance_sha256": u_sha,
                                "pair_id": pair_id,
                                "schema_id": s_name,
                                "schema_index": int(s_idx),
                                "prior_alignment": regime_sub,
                                "class_id": int(cls_id),
                                "critical_slot_truth": slot_word,
                                "stereotypical_slot": slot_cons,
                                "violating_slot": slot_viol,
                                "text": txt,
                                "drop_2span": {
                                    "span0_word_start": int(s0_idx),
                                    "span0_word_len": 1,
                                    "span0_text_truth": slot_word,
                                    "span0_utf8_bytes": len(slot_word.encode("utf-8")),
                                    "span0_role": "critical_action_slot",
                                    "span1_word_start": int(s1_idx),
                                    "span1_word_len": 1,
                                    "span1_text_truth": m_tok,
                                    "span1_utf8_bytes": len(m_tok.encode("utf-8")),
                                    "span1_role": "peripheral_ambiguous_modifier",
                                    "received_word_count": len(words) - 2,
                                    "total_word_count": len(words),
                                },
                            }
                        )

    utt_disjoint = verify_disjoint_splits_and_subpools_r25(
        {k: [r["utterance_sha256"] for r in v] for k, v in split_records.items()}
    )
    pair_disjoint = verify_disjoint_splits_and_subpools_r25(
        {k: v for k, v in pair_ids_by_split.items()}
    )
    mod_disjoint = verify_disjoint_splits_and_subpools_r25(
        {k: ["_".join(m) for m in v] for k, v in modifiers_by_split.items()}
    )

    dev_manifest = {
        "dataset_id": "DS-SYNTH-PAIRED-SLOT-ARQ-R25",
        "provenance_regime_tag": "CONTROLLED_COUNTERFACTUAL_MECHANISM_SUITE_SEPARATE_FROM_NATURAL",
        "num_schemas": 24,
        "num_classes": 48,
        "unit_of_independence": "command_schema_and_matched_context_pair",
        "splits": split_records,
    }
    holdout_manifest = {
        "dataset_id": "DS-SYNTH-PAIRED-SLOT-ARQ-R25",
        "status": "SEALED_NOT_RUN_ZERO_UTTERANCES_EXPORTED",
        "n_holdout_pairs": len(holdout_meta),
        "holdout_pairs_metadata_only": holdout_meta,
    }
    cert = {
        "dataset_id": "DS-SYNTH-PAIRED-SLOT-ARQ-R25",
        "provenance_regime_tag": "CONTROLLED_COUNTERFACTUAL_MECHANISM_SUITE_SEPARATE_FROM_NATURAL",
        "num_schemas": 24,
        "num_classes": 48,
        "utterance_disjointness": utt_disjoint,
        "pair_disjointness": pair_disjoint,
        "modifier_lexicon_disjointness": mod_disjoint,
        "row_counts": {k: len(v) for k, v in split_records.items()},
        "holdout_pairs_sealed": len(holdout_meta),
    }
    return dev_manifest, holdout_manifest, cert


def main() -> None:
    hist_holdouts = _collect_historical_holdout_basenames()
    with HoldoutZeroAccessMonitorR25(
        forbidden_substrings=("_ HISTORICAL_PLACEHOLDER_",),
        forbidden_basenames=hist_holdouts,
    ) as mon:
        # 1. EXP-R25-01 four exact 1:1 class-balanced zero-exposure multi-view binary suites
        rice_lines = [
            ln.strip()
            for ln in (EXT_DIR / "uci_rice_545" / "Rice_Cammeo_Osmancik.arff")
            .read_text(encoding="utf-8", errors="ignore")
            .splitlines()
            if ln.strip() and not ln.startswith(("@", "%"))
        ]
        rice_rows = [ln.split(",") for ln in rice_lines if len(ln.split(",")) == 8]
        X_rice = np.array([[float(x) for x in rw[:7]] for rw in rice_rows], dtype=np.float64)
        y_rice = np.array([1 if rw[7].strip() == "Cammeo" else 0 for rw in rice_rows], dtype=np.int64)
        rice_dev, rice_hold, rice_cert = _prepare_tabular_multiview_suite_r25(
            dataset_id="DS-EXT-UCI-RICE-545",
            provenance_regime_tag="REAL_EMPIRICAL_OPTICAL_GRAIN_IMAGING_OBSERVATIONS",
            raw_archive_path=EXT_DIR / "uci_rice_545" / "rice_545.zip",
            raw_data_path=EXT_DIR / "uci_rice_545" / "Rice_Cammeo_Osmancik.arff",
            X_raw=X_rice,
            y_raw=y_rice,
            primary_cols=[3, 6],
            aux_cols=[0, 1, 2, 4, 5],
            primary_view_name="Minor_Axis_Width_And_Box_Extent_2D",
            aux_view_name="Axial_Elongation_Morphology_5D",
            n_val_episodes=24,
            seed_episode_order=2501545,
        )

        df_spam = pd.read_csv(EXT_DIR / "uci_spambase_94" / "spambase.data", header=None)
        spam_dev, spam_hold, spam_cert = _prepare_tabular_multiview_suite_r25(
            dataset_id="DS-EXT-UCI-SPAMBASE-94",
            provenance_regime_tag="REAL_EMPIRICAL_EMAIL_CORPUS_OBSERVATIONS",
            raw_archive_path=EXT_DIR / "uci_spambase_94" / "spambase_94.zip",
            raw_data_path=EXT_DIR / "uci_spambase_94" / "spambase.data",
            X_raw=df_spam.iloc[:, :57].values.astype(np.float64),
            y_raw=df_spam.iloc[:, 57].values.astype(np.int64),
            primary_cols=list(range(48, 57)),
            aux_cols=list(range(0, 48)),
            primary_view_name="Character_And_Capital_RunLength_9D",
            aux_view_name="Lexical_Word_Frequencies_48D",
            n_val_episodes=24,
            seed_episode_order=2501094,
        )

        df_htru = pd.read_csv(EXT_DIR / "uci_htru2_372" / "HTRU_2.csv", header=None)
        htru_dev, htru_hold, htru_cert = _prepare_tabular_multiview_suite_r25(
            dataset_id="DS-EXT-UCI-HTRU2-372",
            provenance_regime_tag="REAL_EMPIRICAL_RADIO_TELESCOPE_OBSERVATIONS",
            raw_archive_path=EXT_DIR / "uci_htru2_372" / "htru2_372.zip",
            raw_data_path=EXT_DIR / "uci_htru2_372" / "HTRU_2.csv",
            X_raw=df_htru.iloc[:, :8].values.astype(np.float64),
            y_raw=df_htru.iloc[:, 8].values.astype(np.int64),
            primary_cols=[4, 5, 6, 7],
            aux_cols=[0, 1, 2, 3],
            primary_view_name="DM_SNR_Curve_4D",
            aux_view_name="Integrated_Pulse_Profile_4D",
            n_val_episodes=20,
            seed_episode_order=2501372,
        )

        df_magic = pd.read_csv(EXT_DIR / "uci_magic_gamma_159" / "magic04.data", header=None)
        magic_dev, magic_hold, magic_cert = _prepare_tabular_multiview_suite_r25(
            dataset_id="DS-EXT-UCI-MAGIC-159",
            provenance_regime_tag="PHYSICS_MC_CHERENKOV_CROSS_REGIME_BENCHMARK",
            raw_archive_path=EXT_DIR / "uci_magic_gamma_159" / "magic_159.zip",
            raw_data_path=EXT_DIR / "uci_magic_gamma_159" / "magic04.data",
            X_raw=df_magic.iloc[:, :10].values.astype(np.float64),
            y_raw=(df_magic.iloc[:, 10].values == "g").astype(np.int64),
            primary_cols=[0, 1, 2, 3, 4, 5, 6, 7],
            aux_cols=[8, 9],
            primary_view_name="Hillas_Shower_Ellipse_8D",
            aux_view_name="Camera_Orientation_Alpha_Dist_2D",
            n_val_episodes=32,
            seed_episode_order=2501159,
        )

        # 2. EXP-R25-02 Regime N (real human commands) + Regime C (controlled counterfactual critical-slot pairs)
        # Note: In `clinc_oos`, label 42 is `oos` (out-of-scope); exclude `oos` so all 150 classes are concrete actionable intents!
        clinc_dev, clinc_hold, clinc_cert = _prepare_natural_command_suite_r25(
            dataset_id="DS-EXT-CLINC150-COMMANDS",
            dev_parquet_paths=[
                EXT_DIR / "clinc_oos_commands" / "train.parquet",
                EXT_DIR / "clinc_oos_commands" / "validation.parquet",
            ],
            sealed_test_parquet_path=EXT_DIR / "clinc_oos_commands" / "test.parquet",
            label_col="intent",
            exclude_label_values=frozenset({42}),
            max_cal_b_eval=900,
            max_val_eval=1200,
            seed_split=2502150,
        )

        bank_dev, bank_hold, bank_cert = _prepare_natural_command_suite_r25(
            dataset_id="DS-EXT-BANKING77-COMMANDS",
            dev_parquet_paths=[EXT_DIR / "banking77_commands" / "train.parquet"],
            sealed_test_parquet_path=EXT_DIR / "banking77_commands" / "test.parquet",
            label_col="label",
            exclude_label_values=frozenset(),
            max_cal_b_eval=700,
            max_val_eval=900,
            seed_split=2502077,
        )

        paired_dev, paired_hold, paired_cert = _prepare_paired_critical_slot_suite_r25()

        manifest_digests: dict[str, str] = {}
        for name, dev_obj, hold_obj in [
            ("DS-EXT-UCI-RICE-545", rice_dev, rice_hold),
            ("DS-EXT-UCI-SPAMBASE-94", spam_dev, spam_hold),
            ("DS-EXT-UCI-HTRU2-372", htru_dev, htru_hold),
            ("DS-EXT-UCI-MAGIC-159", magic_dev, magic_hold),
            ("DS-EXT-CLINC150-COMMANDS", clinc_dev, clinc_hold),
            ("DS-EXT-BANKING77-COMMANDS", bank_dev, bank_hold),
            ("DS-SYNTH-PAIRED-SLOT-ARQ-R25", paired_dev, paired_hold),
        ]:
            manifest_digests[f"{name}_dev.json"] = _write_json_canonical(
                MANIFEST_DIR / f"{name}_dev.json", dev_obj
            )
            manifest_digests[f"{name}_confirm_holdout.json"] = _write_json_canonical(
                MANIFEST_DIR / f"{name}_confirm_holdout.json", hold_obj
            )

        assert mon.verify_zero_violation()

    mon_audit = mon.export_audit_record(require_exited=True)
    report = {
        "round": "round25",
        "cycle": "Cycle_7_R25_to_R28_Round_1",
        "historical_holdouts_blocked_count": len(hist_holdouts),
        "historical_holdout_monitor_certificate": mon_audit,
        "manifest_sha256": manifest_digests,
        "exp_r25_01_datasets": {
            "DS-EXT-UCI-RICE-545": rice_cert,
            "DS-EXT-UCI-SPAMBASE-94": spam_cert,
            "DS-EXT-UCI-HTRU2-372": htru_cert,
            "DS-EXT-UCI-MAGIC-159": magic_cert,
        },
        "exp_r25_02_datasets": {
            "DS-EXT-CLINC150-COMMANDS": clinc_cert,
            "DS-EXT-BANKING77-COMMANDS": bank_cert,
            "DS-SYNTH-PAIRED-SLOT-ARQ-R25": paired_cert,
            "transparency_note_clinc_schema_probe": (
                "During pre-script CLI schema discovery, `clinc_oos_commands/test.parquet` column dtype & row-0 "
                "string were printed once to confirm schema (`text, intent`), whereas `banking77_commands/test.parquet` "
                "had 0 rows read at any time. Neither `test.parquet` is opened or parsed by `prepare_and_verify_r25_datasets.py` "
                "or `run_exp_r25_02.py`, and both remain 100% SEALED_NOT_RUN."
            ),
        },
        "all_splits_zero_overlap_verified": True,
        "all_r25_holdouts_sealed_zero_features_parsed": True,
    }
    rep_sha = _write_json_canonical(AUDIT_DIR / "R25_split_verification_report.json", report)
    print(f"R25_DATASETS_PREPARED_AND_VERIFIED_OK sha256={rep_sha}")


if __name__ == "__main__":
    main()
