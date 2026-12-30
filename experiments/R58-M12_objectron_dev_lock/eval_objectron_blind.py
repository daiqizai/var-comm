#!/usr/bin/env python3
"""
eval_objectron_blind.py — Unified R58/R59 Authoritative Freeze, Pure-CPU Manifest Re-Bind,
DEV Rehearsal & One-Shot Blind Evaluation Engine for Google Objectron (C-UDA-1.0).

MODES:
  1. `freeze_dev`: Reads DEV-only checkpoints trained by `run_r58_objectron_dev_explore_and_freeze.py`,
     extracts/scores strictly `OBJECTRON-DEV-CALIB` (official train split, N=100), fits interior
     `(beta_1, beta_2, beta_3)` on DEV-cal `cal` views (`[1,4,7]`), serializes exact rational
     `H=16` decision bitmaps (`full_bits`, `six_bits`, `d_bits`, `static_bit`, `oracle_bits`) for
     `w_mid_dev` + common weight grid `{0.10, 0.15, 0.18, 0.20, 0.25, 0.30, 0.34, 0.40}`, writes:
       * Local private frozen bundle: `<cache>/r58_objectron_lock/frozen_objectron_bundle.json`
       * Public SHA-256 manifest: `experiments/R58-M12_objectron_dev_lock/frozen_objectron_public_manifest.json`
  2. `rebind_manifest_cpu`: Pure-CPU (0.0 GPU-min) binding of all 5 frozen external backbone
     artifacts + updated preregistration SHA-256 onto the existing frozen 32-weight / 120-beta /
     360-bitmap bundle without modifying any weight, beta, or decision bitmap.
  3. `rehearsal_dev`: Cryptographically verifies bundle + manifest + ALL 32 head weights + ALL 5
     backbone artifacts + preregistration SHA-256, strictly CONSUMES frozen bitmaps (ZERO refitting /
     re-solving!), runs full GPU forward pass on `OBJECTRON-DEV-CALIB`, and requires exact `0.0` drift
     against `freeze_dev`.
  4. `blind_eval_test`: ONE-SHOT IRREVERSIBLE BLIND EVALUATION on official Objectron `test` split!
     - Unconditionally enforces BEFORE lock acquisition or downloading a single `test` byte:
         * `--confirm-one-shot-blind`, `--prereg-path`, `--go-audit-json`, `--publish-receipt-json`
         * Full cryptographic verification of bundle, manifest, 32 head weights, 5 backbone artifacts,
           preregistration SHA-256, DEV split-list SHA-256s, strict `R61-AUDIT-GO-v7` JSON schema,
           and verified Plan-A remote publication receipt (`EXACT_MATCH`) binding preregistration,
           manifest, evaluator, and both preserved abort receipts.
         * Cryptographic verification of preserved Attempt-1 (`Stage-1` schema) & Attempt-2 (`Stage-2`
           transport) locks/receipts against pinned SHA-256 digests, zero-exposure counters, and exact
           10-dir / 90-JPEG manifest digest before lock acquisition.
     - Acquires atomic exclusive lock (`O_CREAT | O_EXCL`) BEFORE downloading/resuming any `test` byte!
     - Streams strictly official `v1/index/*_annotations_test` -> strict Stage-1 `.pbdata` qualification
       (binding `Object.id == ObjectAnnotation.object_id`, visibility in `[0.5, 1.0]` from explicit wire
       field `3` or `>= 9` projected `AnnotatedKeyPoint.point_2d` in-frame fraction, `K=9, min_pair>=10 deg,
       span>=50 deg`) -> strict Stage-2 `video.MOV` extraction on the EXACT lowest-rank `100` qualified
       objects (`11` x 8 cats + `12` chair) using persistent HTTP Range resume (`curl -C -`, verified
       against `HEAD Content-Length`, ZERO timeout-based rank substitution: persistent transport failure
       triggers fatal `TRANSPORT_ABORT`).
     - Defers CUDA initialization until AFTER Stage-2 finishes so 0 GPU VRAM is held during streaming
       and GPU billing measures exact CUDA-active runtime.
     - Evaluates all 10 arms x 2 backbones x 2 regimes (`l2` primary + `natural` secondary) strictly
       consuming frozen bitmaps & DEV temperatures, writes lossless per-object NPZ + JSON + receipt.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path
from PIL import Image

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"

# Pre-parse --py-overlay early so isolated Python (-I) finds overlay packages cleanly
for _i, _a in enumerate(sys.argv):
    if _a == "--py-overlay" and _i + 1 < len(sys.argv):
        sys.path.insert(0, sys.argv[_i + 1])

ROOT = Path(__file__).resolve().parents[2]
R54_DIR = ROOT / "experiments/R54-LOCK_bifurc_confirm_protocol"
R58_DIR = Path(__file__).resolve().parent
for _p in (str(R54_DIR), str(R58_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import torch

import bifurc_core as bc
import run_r58_objectron_dev_explore_and_freeze as devlib


CATS = devlib.CATS
COMMON_W_GRID_R58 = (
    ("w_0.10", Fraction(1, 10)),
    ("w_0.15", Fraction(3, 20)),
    ("w_0.18", Fraction(9, 50)),
    ("w_0.20", Fraction(1, 5)),
    ("w_0.25", Fraction(1, 4)),
    ("w_0.30", Fraction(3, 10)),
    ("w_0.34", Fraction(17, 50)),
    ("w_0.40", Fraction(2, 5)),
)

R57_DEV_EXCLUDED_SEQS = frozenset({
    "chair/batch-46/2",
    "cup/batch-45/30",
    "camera/batch-9/1",
    "shoe/batch-17/19",
})

ARM_NAMES = (
    "Frozen_FA",
    "QualityGate_COIL",
    "LearnedAttn_COIL",
    "QualityGate_OBJ",
    "LearnedAttn_OBJ",
    "R2A_MVOnly",
    "R2A_AllView_Matched",
    "R2B_Fix1V_FA",
    "R2B_Fix1V_QG",
    "R2B_Fix1V_Attn",
)

EXPECTED_HEAD_FILES_R58 = frozenset({
    "coil/VGGT_DINOv2_L_LearnedAttn_COIL.pt",
    "coil/VGGT_DINOv2_L_QualityGate_COIL.pt",
    "coil/DINOv2_B_LearnedAttn_COIL.pt",
    "coil/DINOv2_B_QualityGate_COIL.pt",
    *[
        f"obj/{bkey}_{reg}_{suf}.pt"
        for bkey in ("VGGT_DINOv2_L", "DINOv2_B")
        for reg in ("natural", "l2")
        for suf in (
            "QualityGate_OBJ", "LearnedAttn_OBJ",
            "R2A_MVOnly_ResidAttn", "R2A_AllView_Matched",
            "R2B_SharedF1", "R2B_Fix1V_QG", "R2B_Fix1V_Attn",
        )
    ],
})

EXPECTED_BACKBONE_FILES_R58 = frozenset({
    "dinov2_wreg_base/model.safetensors",
    "dinov2_wreg_base/config.json",
    "dinov2_wreg_base/preprocessor_config.json",
    "vggt_1b/model.safetensors",
    "vggt_repo/vggt/models/aggregator.py",
})

EXPECTED_GO_AUDIT_ID = "R61-AUDIT-GO-v7"
EXPECTED_PUBLISH_REF = "refs/heads/explore/semcom-lead-20261227"

# Immutable cryptographic custody bindings for preserved Attempt-1 & Attempt-2 abort records (closing R58-AUDIT-GO-v5 P0)
EXPECTED_ATTEMPT1_LOCK_SHA256 = "527c4ad749636b074dc014d99a60db26d7b2fb3fe719f5101612b84b68e08f92"
EXPECTED_ATTEMPT2_LOCK_SHA256 = "fff73d4fa21e2750bab6a703027f023793f912538832bc74bb8a8433ae45bddd"
EXPECTED_ATTEMPT1_RECEIPT_SHA256 = "d3e9a8c76889ff3a505a2abf15484e6da54a42cc2e3cda96c91c53932c9dc988"
EXPECTED_ATTEMPT2_RECEIPT_SHA256 = "f76f8c42b96d25c1116475589a47ea343c0430864d4523626772e815dd6fbdf8"
EXPECTED_STAGE2_PARTIAL_DIRS = 10
EXPECTED_STAGE2_PARTIAL_JPEGS = 90
EXPECTED_STAGE2_PARTIAL_MANIFEST_SHA256 = "e8cfc0e2141bc63adbb8d75956d607efa211fdb65166a7d556af0cff33760f52"


def require(cond: bool, msg: str, exc_cls=RuntimeError) -> None:
    """Unconditional integrity check (never stripped by `python -O`)."""
    if not cond:
        raise exc_cls(msg)


def resolve_weight_path(rel_key: str, coil_weights_dir: Path, obj_weights_dir: Path) -> Path:
    if rel_key.startswith("coil/"):
        return coil_weights_dir / rel_key[len("coil/"):]
    if rel_key.startswith("obj/"):
        return obj_weights_dir / rel_key[len("obj/"):]
    raise bc.TamperVerificationError(f"Unknown weight prefix: {rel_key}")


def resolve_backbone_paths(dino_ckpt: Path, vggt_ckpt: Path, vggt_repo: Path) -> dict[str, Path]:
    return {
        "dinov2_wreg_base/model.safetensors": dino_ckpt / "model.safetensors",
        "dinov2_wreg_base/config.json": dino_ckpt / "config.json",
        "dinov2_wreg_base/preprocessor_config.json": dino_ckpt / "preprocessor_config.json",
        "vggt_1b/model.safetensors": vggt_ckpt,
        "vggt_repo/vggt/models/aggregator.py": vggt_repo / "vggt/models/aggregator.py",
    }


def collect_backbone_hashes(dino_ckpt: Path, vggt_ckpt: Path, vggt_repo: Path) -> dict[str, dict]:
    bmap = resolve_backbone_paths(dino_ckpt, vggt_ckpt, vggt_repo)
    out = {}
    for k in sorted(EXPECTED_BACKBONE_FILES_R58):
        fp = bmap[k]
        require(fp.exists(), f"Missing backbone artifact: {fp}", bc.TamperVerificationError)
        out[k] = dict(bytes=fp.stat().st_size, sha256=bc.sha256_file(fp))
    return out


def verify_r58_bundle_and_weights(
    bundle_path: Path,
    manifest_path: Path,
    coil_weights_dir: Path,
    obj_weights_dir: Path,
    prereg_path: Path | None = None,
    dino_ckpt: Path | None = None,
    vggt_ckpt: Path | None = None,
    vggt_repo: Path | None = None,
) -> tuple[dict, dict]:
    """Cryptographic verification of R58 frozen bundle + manifest + ALL 32 heads + ALL 5 backbone artifacts + preregistration."""
    require(bundle_path.exists(), f"Missing frozen bundle: {bundle_path}", bc.TamperVerificationError)
    require(manifest_path.exists(), f"Missing public manifest: {manifest_path}", bc.TamperVerificationError)

    bundle_bytes = bundle_path.read_bytes()
    bundle_file_sha = bc.sha256_bytes(bundle_bytes)
    try:
        bundle = json.loads(bundle_bytes.decode("utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise bc.TamperVerificationError(f"Malformed JSON: {exc}") from exc

    require(
        bundle_file_sha == manifest.get("bundle_file_sha256"),
        f"Bundle file SHA-256 mismatch: actual={bundle_file_sha} vs manifest={manifest.get('bundle_file_sha256')}",
        bc.TamperVerificationError,
    )

    payload = bundle.get("payload")
    require(isinstance(payload, dict), "Missing payload dict", bc.TamperVerificationError)
    content_sha = bc.sha256_bytes(bc.canonical_json_bytes(payload))
    require(
        content_sha == bundle.get("bundle_content_sha256") and content_sha == manifest.get("bundle_content_sha256"),
        "Bundle content SHA-256 mismatch",
        bc.TamperVerificationError,
    )

    for k in ("beta_cap", "l2_cfg", "seeds_l2", "horizon_H", "pair_label", "dev_train_seqs_sha256", "dev_calib_seqs_sha256"):
        require(payload.get(k) == manifest.get(k), f"Metadata mismatch on {k}", bc.TamperVerificationError)

    bun_heads = payload.get("head_weights_sha256")
    man_heads = manifest.get("head_weights_sha256")
    require(
        isinstance(bun_heads, dict) and bun_heads == man_heads and set(bun_heads.keys()) == EXPECTED_HEAD_FILES_R58,
        "Head weight manifest set/digest mismatch",
        bc.TamperVerificationError,
    )
    for rel_key, meta in bun_heads.items():
        fp = resolve_weight_path(rel_key, coil_weights_dir, obj_weights_dir)
        require(fp.exists(), f"Missing frozen weight: {fp}", bc.TamperVerificationError)
        require(
            fp.stat().st_size == meta["bytes"] and bc.sha256_file(fp) == meta["sha256"],
            f"Weight tamper detected: {rel_key}",
            bc.TamperVerificationError,
        )

    # Backbone artifacts SHA-256 binding (closing P1-7)
    bun_bb = payload.get("backbone_artifacts_sha256")
    man_bb = manifest.get("backbone_artifacts_sha256")
    require(
        isinstance(bun_bb, dict) and bun_bb == man_bb and set(bun_bb.keys()) == EXPECTED_BACKBONE_FILES_R58,
        "Backbone artifacts manifest set/digest mismatch",
        bc.TamperVerificationError,
    )
    if dino_ckpt is not None and vggt_ckpt is not None and vggt_repo is not None:
        bmap = resolve_backbone_paths(dino_ckpt, vggt_ckpt, vggt_repo)
        for rel_key, meta in bun_bb.items():
            fp = bmap[rel_key]
            require(fp.exists(), f"Missing frozen backbone artifact: {fp}", bc.TamperVerificationError)
            require(
                fp.stat().st_size == meta["bytes"] and bc.sha256_file(fp) == meta["sha256"],
                f"Backbone artifact tamper detected: {rel_key}",
                bc.TamperVerificationError,
            )

    if prereg_path is not None:
        require(prereg_path.exists(), f"Missing preregistration: {prereg_path}", bc.TamperVerificationError)
        require(
            manifest.get("preregistration_sha256") is not None
            and bc.sha256_file(prereg_path) == manifest.get("preregistration_sha256"),
            "Preregistration SHA-256 mismatch against manifest",
            bc.TamperVerificationError,
        )

    tbl16 = bc.build_exact_horizon_table(16)
    consumed = {}
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        consumed[bname] = {}
        for regime in ("l2", "natural"):
            consumed[bname][regime] = {}
            b_rxs = payload["receivers"][bname][regime]
            m_rxs = manifest["receivers"][bname][regime]
            require(
                set(b_rxs.keys()) == set(ARM_NAMES) and set(m_rxs.keys()) == set(ARM_NAMES),
                f"Arm set mismatch for {bname}/{regime}",
                bc.TamperVerificationError,
            )
            for aname in ARM_NAMES:
                brx, mrx = b_rxs[aname], m_rxs[aname]
                require(
                    brx["betas"] == mrx["betas"] and brx["weight_files"] == mrx["weight_files"],
                    f"Receiver binding/beta tamper for {bname}/{regime}/{aname}",
                    bc.TamperVerificationError,
                )
                require(
                    set(brx["policies"].keys()) == set(mrx["policies"].keys()),
                    f"Policy keys mismatch for {bname}/{regime}/{aname}",
                    bc.TamperVerificationError,
                )
                pols = {}
                for wk, pent in brx["policies"].items():
                    pols[wk] = bc.consume_frozen_policy_entry(tbl16, pent, mrx["policies"][wk], label=f"{bname}/{regime}/{aname}[{wk}]")
                consumed[bname][regime][aname] = dict(
                    betas={int(k): float(v) for k, v in brx["betas"].items()},
                    weight_files=list(brx["weight_files"]),
                    dev_roots=brx["dev_roots"],
                    policies=pols,
                )
    return bundle, consumed


def validate_go_authorization(
    go_rec: object,
    prereg_sha: str,
    manifest_sha: str,
    bundle_sha: str,
    expected_audit_id: str = EXPECTED_GO_AUDIT_ID,
) -> None:
    """Strict complete GO authorization schema validator (exact lists for p0/p1/p2, exact audit_id, zero-inference proof, and all 3 hashes)."""
    require(isinstance(go_rec, dict), "GO audit record must be a JSON object", bc.TamperVerificationError)
    require(go_rec.get("audit_id") == expected_audit_id, f"GO audit_id mismatch: {go_rec.get('audit_id')} != {expected_audit_id}", bc.TamperVerificationError)
    require(go_rec.get("binding_verdict") == "GO", f"GO binding_verdict is not 'GO': {go_rec.get('binding_verdict')}", bc.TamperVerificationError)
    p0 = go_rec.get("p0_blockers")
    require(isinstance(p0, list) and len(p0) == 0, f"GO p0_blockers must be an empty list [], got: {p0!r}", bc.TamperVerificationError)
    require(isinstance(go_rec.get("p1_findings"), list), f"GO p1_findings must be a list, got: {type(go_rec.get('p1_findings')).__name__}", bc.TamperVerificationError)
    require(isinstance(go_rec.get("p2_notes"), list), f"GO p2_notes must be a list, got: {type(go_rec.get('p2_notes')).__name__}", bc.TamperVerificationError)
    require(go_rec.get("blind_eval_zero_inference_verified") is True, "GO blind_eval_zero_inference_verified must be boolean true", bc.TamperVerificationError)
    require(go_rec.get("blind_metrics_absent") is True, "GO blind_metrics_absent must be boolean true", bc.TamperVerificationError)
    pjc = go_rec.get("stage2_partial_jpegs_count")
    require(isinstance(pjc, int) and not isinstance(pjc, bool) and pjc == 10, f"GO stage2_partial_jpegs_count must be integer 10, got: {pjc!r}", bc.TamperVerificationError)
    require(go_rec.get("rehearsal_max_abs_diff") == 0.0 and not isinstance(go_rec.get("rehearsal_max_abs_diff"), bool), "GO rehearsal_max_abs_diff must be numeric 0.0", bc.TamperVerificationError)
    require(go_rec.get("preregistration_sha256") == prereg_sha, "GO preregistration_sha256 mismatch", bc.TamperVerificationError)
    require(go_rec.get("manifest_sha256") == manifest_sha, "GO manifest_sha256 mismatch", bc.TamperVerificationError)
    require(go_rec.get("bundle_file_sha256") == bundle_sha, "GO bundle_file_sha256 mismatch", bc.TamperVerificationError)


def validate_publish_receipt(
    pub_rec: object,
    prereg_sha: str,
    manifest_sha: str,
    expected_ref: str = EXPECTED_PUBLISH_REF,
    repo_root: Path = ROOT,
    evaluator_path: Path | None = None,
    check_git_tree: bool = True,
    check_remote: bool = True,
) -> None:
    """
    Strict P0-2 Plan-A publication gate:
      1. Validates receipt schema, EXACT_MATCH status, target_ref, 40-hex published_sha, and prereg/manifest hashes.
      2. Verifies against Git (`check_git_tree=True`) that `published_sha` is a real commit equal to
         `refs/semcom_publish/c_head` whose tree contains byte-identical copies of:
           - `rounds/R58/R58_PREREGISTRATION_OBJECTRON_JOINT.md` (`prereg_sha`),
           - `experiments/R58-M12_objectron_dev_lock/frozen_objectron_public_manifest.json` (`manifest_sha`), AND
           - `experiments/R58-M12_objectron_dev_lock/eval_objectron_blind.py` (current script SHA-256).
         This unconditionally rejects all-zero SHAs, historical R57 SHAs, or forged receipts!
      3. Verifies against remote (`check_remote=True`, enabled in live `blind_eval_test`) via
         `git ls-remote --heads origin refs/heads/explore/semcom-lead-20261227` that origin matches `published_sha`.
    """
    require(isinstance(pub_rec, dict), "Publish receipt must be a JSON object", bc.TamperVerificationError)
    require(pub_rec.get("remote_verify") == "EXACT_MATCH", f"Publish receipt not verified EXACT_MATCH: {pub_rec.get('remote_verify')}", bc.TamperVerificationError)
    require(pub_rec.get("target_ref") == expected_ref, f"Publish target_ref mismatch: {pub_rec.get('target_ref')}", bc.TamperVerificationError)
    sha = pub_rec.get("published_sha")
    require(isinstance(sha, str) and len(sha) == 40 and all(c in "0123456789abcdef" for c in sha), f"Invalid published_sha: {sha!r}", bc.TamperVerificationError)
    require(sha != "0" * 40, "All-zero published_sha rejected", bc.TamperVerificationError)
    require(pub_rec.get("preregistration_sha256") == prereg_sha, "Publish receipt preregistration_sha256 mismatch", bc.TamperVerificationError)
    require(pub_rec.get("manifest_sha256") == manifest_sha, "Publish receipt manifest_sha256 mismatch", bc.TamperVerificationError)

    if check_git_tree:
        r_head = subprocess.run(["git", "-C", str(repo_root), "rev-parse", "--verify", "refs/semcom_publish/c_head"], capture_output=True, text=True)
        require(r_head.returncode == 0 and r_head.stdout.strip() == sha, f"published_sha {sha} does not match refs/semcom_publish/c_head ({r_head.stdout.strip()})", bc.TamperVerificationError)
        r_com = subprocess.run(["git", "-C", str(repo_root), "cat-file", "-t", sha], capture_output=True, text=True)
        require(r_com.returncode == 0 and r_com.stdout.strip() == "commit", f"published_sha {sha} is not a valid git commit", bc.TamperVerificationError)
        ev_fp = evaluator_path or Path(__file__).resolve()
        expected_blobs = {
            "rounds/R58/R58_PREREGISTRATION_OBJECTRON_JOINT.md": prereg_sha,
            "experiments/R58-M12_objectron_dev_lock/frozen_objectron_public_manifest.json": manifest_sha,
            "experiments/R58-M12_objectron_dev_lock/eval_objectron_blind.py": bc.sha256_file(ev_fp),
            "experiments/R59-BLIND_objectron_joint_eval/ATTEMPT_1_ABORT_RECEIPT.json": EXPECTED_ATTEMPT1_RECEIPT_SHA256,
            "experiments/R59-BLIND_objectron_joint_eval/ATTEMPT_2_TRANSPORT_ABORT_RECEIPT.json": EXPECTED_ATTEMPT2_RECEIPT_SHA256,
        }
        for rel_p, want_sha in expected_blobs.items():
            r_blob = subprocess.run(["git", "-C", str(repo_root), "show", f"{sha}:{rel_p}"], capture_output=True)
            require(r_blob.returncode == 0, f"Published commit {sha} is missing required audited file: {rel_p}", bc.TamperVerificationError)
            got_sha = bc.sha256_bytes(r_blob.stdout)
            require(got_sha == want_sha, f"Published commit {sha} blob SHA mismatch on {rel_p}: got={got_sha} vs want={want_sha}", bc.TamperVerificationError)

    if check_remote:
        rem_sha = ""
        last_err = ""
        for _att in range(4):
            r_rem = subprocess.run(["git", "-C", str(repo_root), "ls-remote", "--heads", "origin", expected_ref], capture_output=True, text=True)
            if r_rem.returncode == 0 and r_rem.stdout.strip() != "":
                rem_sha = r_rem.stdout.strip().split()[0]
                break
            last_err = r_rem.stderr.strip()
            time.sleep(2 * (_att + 1))
        require(rem_sha != "", f"Failed to verify remote ref via git ls-remote: {last_err}", bc.TamperVerificationError)
        require(rem_sha == sha, f"Remote origin SHA ({rem_sha}) does not match published_sha ({sha})", bc.TamperVerificationError)


def verify_and_load_dev_exclusions(splits_path: Path, bundle_payload: dict) -> set[str]:
    """Pre-lock P0-2 cryptographic check of DEV exclusion lists against frozen bundle hashes."""
    require(splits_path.exists(), f"Missing DEV splits file: {splits_path}", bc.TamperVerificationError)
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    tr = splits.get("dev_train_seqs")
    ca = splits.get("dev_calib_seqs")
    require(isinstance(tr, list) and len(tr) == 100 and len(set(tr)) == 100, "Invalid dev_train_seqs list", bc.TamperVerificationError)
    require(isinstance(ca, list) and len(ca) == 100 and len(set(ca)) == 100, "Invalid dev_calib_seqs list", bc.TamperVerificationError)
    require(len(set(tr) & set(ca)) == 0, "DEV train/calib split overlap detected", bc.TamperVerificationError)
    tr_sha = bc.sha256_bytes(bc.canonical_json_bytes(tr))
    ca_sha = bc.sha256_bytes(bc.canonical_json_bytes(ca))
    require(tr_sha == bundle_payload["dev_train_seqs_sha256"], "DEV train split SHA-256 mismatch against bundle", bc.TamperVerificationError)
    require(ca_sha == bundle_payload["dev_calib_seqs_sha256"], "DEV calib split SHA-256 mismatch against bundle", bc.TamperVerificationError)
    return set(tr) | set(ca) | set(R57_DEV_EXCLUDED_SEQS)


def classify_r2a_balance_diagnostic(d_acc3_pp: float, d_u3_nat: float) -> str:
    """
    Mutually exclusive, exhaustive partition of R^2 over (d_acc3_pp, d_u3_nat) (closing P0-3):
      1. DIAG_TIGHT_POINT_BALANCE: |d_acc3_pp| <= 3.0 AND |d_u3_nat| <= 0.15
      2. DIAG_CONSERVATIVE_MV_HIGHER: (d_acc3_pp <= 0.0 AND d_u3_nat <= 0.0) outside Cell 1
      3. DIAG_MIXED_OR_ALLVIEW_HIGHER: exact complement (positive advantage on either metric or conflicting signs)
    Note: Attribution remains strictly capped as UNMATCHED_SENSITIVITY_ARM under R57-M2 due to DEV_MATCH_TARGET_UNMET.
    """
    if abs(d_acc3_pp) <= 3.0 and abs(d_u3_nat) <= 0.15:
        return "DIAG_TIGHT_POINT_BALANCE"
    if d_acc3_pp <= 0.0 and d_u3_nat <= 0.0:
        return "DIAG_CONSERVATIVE_MV_HIGHER"
    return "DIAG_MIXED_OR_ALLVIEW_HIGHER"


# ---------------------------------------------------------------------------
# Strict Objectron `.pbdata` Protobuf Parsing & Wide-Baseline Qualification (P0-1)
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while True:
        require(pos < n, "Truncated varint in pbdata")
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
        require(shift <= 70, "Oversized varint in pbdata")


def _parse_fields(buf: bytes) -> list[tuple[int, int, object]]:
    pos = 0
    n = len(buf)
    out = []
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        fn = tag >> 3
        wt = tag & 7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
        elif wt == 1:
            require(pos + 8 <= n, "Truncated 64-bit field in pbdata")
            v = buf[pos:pos + 8]
            pos += 8
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            require(pos + ln <= n, "Truncated length-delimited field in pbdata")
            v = buf[pos:pos + ln]
            pos += ln
        elif wt == 5:
            require(pos + 4 <= n, "Truncated 32-bit field in pbdata")
            v = buf[pos:pos + 4]
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type: {wt}")
        out.append((fn, wt, v))
    return out


def _unpack_floats(fields: list[tuple[int, int, object]], target_fn: int) -> list[float]:
    res: list[float] = []
    for fn, wt, v in fields:
        if fn == target_fn:
            if wt == 2 and isinstance(v, bytes) and len(v) % 4 == 0:
                res.extend(struct.unpack(f"<{len(v) // 4}f", v))
            elif wt == 5 and isinstance(v, bytes) and len(v) == 4:
                res.append(struct.unpack("<f", v)[0])
    return res


def parse_pbdata_strict(raw: bytes) -> tuple[int | None, np.ndarray | None, list[tuple[int, float, np.ndarray]]]:
    """
    Strict Google Objectron `Sequence` parser (v1.3+):
      - Binds `target_obj_id` (Object.id, proto3 default 0) and finite 3D `Object.translation` from first valid Object.
      - Admits a FrameAnnotation ONLY if:
          (a) `ARCamera.transform` has 16 finite floats and a distinct `frame_id`, AND
          (b) At least one `ObjectAnnotation` in `frame.annotations` has `object_id == target_obj_id`, AND
          (c) Valid finite visibility in `[0.0, 1.0]` is obtained from explicit wire field `3` (`ObjectAnnotation.visibility`)
              OR, when wire field `3` is omitted (as in authentic Google Objectron `.pbdata` files), computed as the
              in-frame fraction of `>= 9` projected `AnnotatedKeyPoint.point_2d` coordinates with `0 <= x <= 1`,
              `0 <= y <= 1`, and `depth > 0`.
      - Strictly rejects unannotated frames, mismatched `object_id`, empty annotations without `>= 9` keypoints,
        and duplicate `frame_id`s!
    """
    target_obj_id: int | None = None
    obj_trans: np.ndarray | None = None
    top_fields = _parse_fields(raw)

    for fn, wt, v in top_fields:
        if fn == 1 and wt == 2 and isinstance(v, bytes) and obj_trans is None:
            of = _parse_fields(v)
            tr = _unpack_floats(of, 5)
            if len(tr) >= 3:
                arr = np.array(tr[:3], dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    oid = 0  # proto3 default for int32 id = 1
                    for ofn, owt, ov in of:
                        if ofn == 1 and owt == 0:
                            oid = int(ov)
                    target_obj_id = oid
                    obj_trans = arr
                    break

    if obj_trans is None or target_obj_id is None:
        return None, None, []

    admitted_frames: list[tuple[int, float, np.ndarray]] = []
    seen_fids: set[int] = set()
    for fn, wt, v in top_fields:
        if fn != 2 or wt != 2 or not isinstance(v, bytes):
            continue
        ff = _parse_fields(v)
        fid = 0  # proto3 default for int32 frame_id = 1
        cam_tf: np.ndarray | None = None
        matched_vis: float | None = None
        for f2, w2, v2 in ff:
            if f2 == 1 and w2 == 0:
                fid = int(v2)
            elif f2 == 2 and w2 == 2 and isinstance(v2, bytes):
                af = _parse_fields(v2)
                ann_oid = 0  # proto3 default for int32 object_id = 1
                ann_vis: float | None = None
                kp_2d: list[tuple[float, float, float]] = []
                for f3, w3, v3 in af:
                    if f3 == 1 and w3 == 0:
                        ann_oid = int(v3)
                    elif f3 == 3 and w3 == 5 and isinstance(v3, bytes) and len(v3) == 4:
                        ann_vis = float(struct.unpack("<f", v3)[0])
                    elif f3 == 2 and w3 == 2 and isinstance(v3, bytes):
                        # AnnotatedKeyPoint -> NormalizedPoint2D (fn=3: x=1, y=2, depth=3)
                        for f4, w4, v4 in _parse_fields(v3):
                            if f4 == 3 and w4 == 2 and isinstance(v4, bytes):
                                px = py = pd = 0.0
                                has_any = False
                                for f5, w5, v5 in _parse_fields(v4):
                                    if w5 == 5 and isinstance(v5, bytes) and len(v5) == 4:
                                        if f5 == 1:
                                            px = float(struct.unpack("<f", v5)[0]); has_any = True
                                        elif f5 == 2:
                                            py = float(struct.unpack("<f", v5)[0]); has_any = True
                                        elif f5 == 3:
                                            pd = float(struct.unpack("<f", v5)[0]); has_any = True
                                if has_any and np.isfinite(px) and np.isfinite(py) and np.isfinite(pd):
                                    kp_2d.append((px, py, pd))
                if ann_vis is None and len(kp_2d) >= 9:
                    in_frame = sum(1 for x, y, d in kp_2d if (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and d > 0.0))
                    ann_vis = float(in_frame) / float(len(kp_2d))
                if ann_oid == target_obj_id and ann_vis is not None and np.isfinite(ann_vis) and (0.0 <= ann_vis <= 1.0):
                    matched_vis = ann_vis
            elif f2 == 3 and w2 == 2 and isinstance(v2, bytes):
                tf = _unpack_floats(_parse_fields(v2), 3)
                if len(tf) == 16:
                    mat = np.array(tf, dtype=np.float64).reshape(4, 4)
                    if np.all(np.isfinite(mat)):
                        cam_tf = mat
        if matched_vis is not None and cam_tf is not None and fid not in seen_fids:
            seen_fids.add(fid)
            admitted_frames.append((fid, matched_vis, cam_tf))

    return target_obj_id, obj_trans, admitted_frames


def select_wide_baseline(V: np.ndarray, k: int = 9, min_angle_deg: float = 10.0) -> tuple[list[int], float, float] | None:
    dots = np.clip(V @ V.T, -1.0, 1.0)
    ang = np.degrees(np.arccos(dots))
    i0, i1 = np.unravel_index(np.argmax(ang), ang.shape)
    sel = [int(i0), int(i1)]
    while len(sel) < k:
        min_d = ang[:, sel].min(axis=1)
        min_d[sel] = -1.0
        nxt = int(np.argmax(min_d))
        if min_d[nxt] < min_angle_deg:
            break
        sel.append(nxt)
    if len(sel) < k:
        return None
    Vs = V[sel]
    Vc = Vs - Vs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(Vc, full_matrices=False)
    order = np.argsort(Vc @ vt[0])
    sel_ord = [sel[int(i)] for i in order]
    sub = ang[np.ix_(sel_ord, sel_ord)]
    np.fill_diagonal(sub, 999.0)
    return sel_ord, float(sub.min()), float(ang[np.ix_(sel_ord, sel_ord)].max())


def qualify_pbdata_bytes(cat: str, sid: str, raw: bytes) -> dict | None:
    """Pure geometric & strict visibility qualification of parsed .pbdata bytes (returns None iff geometrically ineligible)."""
    oid, obj_t, frames = parse_pbdata_strict(raw)
    if obj_t is None or len(frames) < 9:
        return None
    vecs, valid_fids, valid_vis = [], [], []
    for fid, vis, tf in frames:
        if vis >= 0.5:
            d = tf[:3, 3] - obj_t
            nrm = float(np.linalg.norm(d))
            if nrm > 1e-8 and np.isfinite(nrm):
                vecs.append(d / nrm)
                valid_fids.append(fid)
                valid_vis.append(vis)
    if len(vecs) < 9:
        return None
    res = select_wide_baseline(np.stack(vecs), k=9, min_angle_deg=10.0)
    if res is None or res[2] < 50.0:
        return None
    sel_local, min_pair, max_span = res
    sel_fids = [int(valid_fids[j]) for j in sel_local]
    if len(set(sel_fids)) != 9:
        return None
    return dict(
        seq_id=sid,
        safe_id=sid.replace("/", "__"),
        cat=cat,
        target_obj_id=int(oid),
        pbdata_sha256=hashlib.sha256(raw).hexdigest(),
        selected_fids=sel_fids,
        selected_vis=[round(float(valid_vis[j]), 4) for j in sel_local],
        min_pair_deg=round(min_pair, 4),
        max_span_deg=round(max_span, 4),
    )


def load_head_from_pt(rel_key: str, coil_weights_dir: Path, obj_weights_dir: Path, device: torch.device):
    fp = resolve_weight_path(rel_key, coil_weights_dir, obj_weights_dir)
    ckpt = torch.load(fp, map_location="cpu")
    arch = ckpt["arch"]
    D = int(ckpt["dim"])
    if arch == "SubspaceQualityGateHead":
        m = devlib.SubspaceQualityGateHead(D).to(device)
    elif arch == "ResidualCrossViewAttentionHead":
        m = devlib.ResidualCrossViewAttentionHead(D, dropout=float(ckpt.get("dropout", 0.1)), gamma_1=float(ckpt.get("gamma_1", 1.0))).to(device)
    elif arch == "SingletonResidualEncoder":
        m = devlib.SingletonResidualEncoder(D).to(device)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval()
    return m


def score_all_10_arms(
    bname: str,
    regime: str,
    gal_emb: np.ndarray,
    q_evl: np.ndarray,
    coil_weights_dir: Path,
    obj_weights_dir: Path,
    device: torch.device,
) -> dict[str, dict[int, np.ndarray]]:
    """Score all 10 arms strictly using frozen checkpoints on evaluation queries `q_evl` (S, N, 3, D)."""
    bkey = bname.replace("-", "_")
    pfx = f"obj/{bkey}_{regime}"
    proto = gal_emb.mean(axis=1)
    proto = proto / np.maximum(np.linalg.norm(proto, axis=-1, keepdims=True), 1e-12)
    proto_t = torch.from_numpy(proto).float().to(device)

    scores = {}
    scores["Frozen_FA"] = devlib.compute_fa_scores(q_evl, proto)

    for aname, rkey in (
        ("QualityGate_COIL", f"coil/{bkey}_QualityGate_COIL.pt"),
        ("LearnedAttn_COIL", f"coil/{bkey}_LearnedAttn_COIL.pt"),
        ("QualityGate_OBJ", f"{pfx}_QualityGate_OBJ.pt"),
        ("LearnedAttn_OBJ", f"{pfx}_LearnedAttn_OBJ.pt"),
        ("R2A_MVOnly", f"{pfx}_R2A_MVOnly_ResidAttn.pt"),
        ("R2A_AllView_Matched", f"{pfx}_R2A_AllView_Matched.pt"),
    ):
        hd = load_head_from_pt(rkey, coil_weights_dir, obj_weights_dir, device)
        scores[aname] = devlib.score_head(hd, q_evl, proto_t, device)
        del hd

    # R2B Exact-Iso-1V: transform queries via frozen shared f_1, enforce bit-exact float64 singleton parity!
    f1 = load_head_from_pt(f"{pfx}_R2B_SharedF1.pt", coil_weights_dir, obj_weights_dir, device)
    q_evl_f1 = devlib.apply_f1(f1, q_evl, device)
    del f1
    fa_f1 = devlib.compute_fa_scores(q_evl_f1, proto)
    scores["R2B_Fix1V_FA"] = fa_f1

    for aname, rkey in (
        ("R2B_Fix1V_QG", f"{pfx}_R2B_Fix1V_QG.pt"),
        ("R2B_Fix1V_Attn", f"{pfx}_R2B_Fix1V_Attn.pt"),
    ):
        hd = load_head_from_pt(rkey, coil_weights_dir, obj_weights_dir, device)
        sc = devlib.score_head(hd, q_evl_f1, proto_t, device)
        for _m1 in (1, 2, 4):
            sc[_m1] = fa_f1[_m1]
        scores[aname] = sc
        del hd
    torch.cuda.empty_cache()
    return scores


def eval_scores_with_frozen_betas(evl_scores: dict[int, np.ndarray], betas: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Apply DEV-frozen `(beta_1, beta_2, beta_3)` strictly without refitting."""
    n_s, n_obj, n_p, C = evl_scores[1].shape
    y_all = np.tile(np.repeat(np.arange(n_obj, dtype=np.int64), n_p), n_s)
    u_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_obj = np.zeros((n_obj, 8), dtype=np.float64)
    for m in range(1, 8):
        k = int(sum(bc.MASKS[m]))
        ue, ae = bc.eval_logprob_utility_nat(evl_scores[m].reshape(-1, C), y_all, betas[k])
        u_obj[:, m] = ue.reshape(n_s, n_obj, n_p).mean(axis=(0, 2))
        acc_obj[:, m] = ae.reshape(n_s, n_obj, n_p).mean(axis=(0, 2))
    return u_obj, acc_obj


def arm_weight_files(bname: str, regime: str, aname: str) -> list[str]:
    bkey = bname.replace("-", "_")
    pfx = f"obj/{bkey}_{regime}"
    mp = {
        "Frozen_FA": [],
        "QualityGate_COIL": [f"coil/{bkey}_QualityGate_COIL.pt"],
        "LearnedAttn_COIL": [f"coil/{bkey}_LearnedAttn_COIL.pt"],
        "QualityGate_OBJ": [f"{pfx}_QualityGate_OBJ.pt"],
        "LearnedAttn_OBJ": [f"{pfx}_LearnedAttn_OBJ.pt"],
        "R2A_MVOnly": [f"{pfx}_R2A_MVOnly_ResidAttn.pt"],
        "R2A_AllView_Matched": [f"{pfx}_R2A_AllView_Matched.pt"],
        "R2B_Fix1V_FA": [f"{pfx}_R2B_SharedF1.pt"],
        "R2B_Fix1V_QG": [f"{pfx}_R2B_SharedF1.pt", f"{pfx}_R2B_Fix1V_QG.pt"],
        "R2B_Fix1V_Attn": [f"{pfx}_R2B_SharedF1.pt", f"{pfx}_R2B_Fix1V_Attn.pt"],
    }
    return mp[aname]


def run_rebind_manifest_cpu(args) -> None:
    """
    Pure-CPU (0.0 GPU-min) manifest re-bind: injects verified 5 backbone artifact hashes and
    updated preregistration SHA-256 onto the ALREADY-FROZEN 32-weight / 120-beta / 360-bitmap bundle,
    preserving every single frozen decision bitmap and calibration temperature byte-for-byte!
    """
    bundle_path = args.cache_root / "r58_objectron_lock/frozen_objectron_bundle.json"
    manifest_path = R58_DIR / "frozen_objectron_public_manifest.json"
    coil_wdir = args.cache_root / "r54_frozen_lock/weights"
    obj_wdir = args.cache_root / "r58_objectron_lock/weights"
    prereg_path = args.prereg_path or (ROOT / "rounds/R58/R58_PREREGISTRATION_OBJECTRON_JOINT.md")
    require(bundle_path.exists() and manifest_path.exists() and prereg_path.exists(), "Missing bundle/manifest/prereg for rebind")

    old_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    old_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload = old_bundle["payload"]

    # Inject verified 5 external backbone artifact SHA-256s without touching receivers/weights/betas/bitmaps
    bb_hashes = collect_backbone_hashes(args.dino_ckpt, args.vggt_ckpt, args.vggt_repo)
    payload["backbone_artifacts_sha256"] = bb_hashes
    content_sha = bc.sha256_bytes(bc.canonical_json_bytes(payload))
    new_bundle = dict(bundle_content_sha256=content_sha, payload=payload)
    bundle_bytes = (json.dumps(new_bundle, indent=2, sort_keys=True) + "\n").encode("utf-8")
    bundle_path.write_bytes(bundle_bytes)
    bundle_file_sha = bc.sha256_bytes(bundle_bytes)

    old_manifest["preregistration_sha256"] = bc.sha256_file(prereg_path)
    old_manifest["bundle_file_sha256"] = bundle_file_sha
    old_manifest["bundle_file_bytes"] = len(bundle_bytes)
    old_manifest["bundle_content_sha256"] = content_sha
    old_manifest["backbone_artifacts_sha256"] = bb_hashes
    manifest_path.write_text(json.dumps(old_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    verify_r58_bundle_and_weights(
        bundle_path, manifest_path, coil_wdir, obj_wdir,
        prereg_path=prereg_path, dino_ckpt=args.dino_ckpt, vggt_ckpt=args.vggt_ckpt, vggt_repo=args.vggt_repo,
    )
    print(
        f"[R58-REBIND-CPU] PASS (0.0 GPU-min) | prereg_sha={old_manifest['preregistration_sha256']} | "
        f"manifest_sha={bc.sha256_file(manifest_path)} | bundle_sha={bundle_file_sha}",
        flush=True,
    )


def run_freeze_dev(args, device: torch.device) -> None:
    t0 = time.monotonic()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    dev_dir = args.cache_root / "r58_objectron_dev"
    manifest_dev = json.loads((dev_dir / "dev_qualified_manifest.json").read_text())
    dev_train_objs, dev_cal_objs = devlib.partition_dev_objects(manifest_dev)
    ca_gal, ca_cal, ca_evl = devlib.load_cohort_arrays(dev_cal_objs, dev_dir / "objects")

    coil_wdir = args.cache_root / "r54_frozen_lock/weights"
    obj_wdir = args.cache_root / "r58_objectron_lock/weights"

    head_hashes = {}
    for rel_key in sorted(EXPECTED_HEAD_FILES_R58):
        fp = resolve_weight_path(rel_key, coil_wdir, obj_wdir)
        require(fp.exists(), f"Missing trained weight: {fp}")
        head_hashes[rel_key] = dict(bytes=fp.stat().st_size, sha256=bc.sha256_file(fp))
    bb_hashes = collect_backbone_hashes(args.dino_ckpt, args.vggt_ckpt, args.vggt_repo)

    tbl16 = bc.build_exact_horizon_table(16)
    receivers_bundle = {"VGGT-DINOv2-L": {"l2": {}, "natural": {}}, "DINOv2-B": {"l2": {}, "natural": {}}}
    receivers_public = {"VGGT-DINOv2-L": {"l2": {}, "natural": {}}, "DINOv2-B": {"l2": {}, "natural": {}}}
    dev_npz = {}
    peak_gib = 0.0

    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        ca_emb = devlib.extract_backbone_objectron(
            bname, ca_gal, ca_cal, ca_evl, args.dino_ckpt, args.vggt_ckpt, args.vggt_repo, device, seed_offset=0
        )
        peak_gib = max(peak_gib, ca_emb["peak_gib"])
        for regime in ("l2", "natural"):
            cal_scores = score_all_10_arms(bname, regime, ca_emb["gal"], ca_emb[regime]["cal"], coil_wdir, obj_wdir, device)
            evl_scores = score_all_10_arms(bname, regime, ca_emb["gal"], ca_emb[regime]["evl"], coil_wdir, obj_wdir, device)

            r2b_fa_ev = devlib.calibrate_and_eval_dev(cal_scores["R2B_Fix1V_FA"], evl_scores["R2B_Fix1V_FA"])
            shared_b1 = r2b_fa_ev["betas"][1]

            for aname in ARM_NAMES:
                fb1 = shared_b1 if aname.startswith("R2B_") else None
                ev = devlib.calibrate_and_eval_dev(cal_scores[aname], evl_scores[aname], fixed_beta1=fb1)
                n_cap = sum(1 for v in ev["beta_status"].values() if v == "upper_bound")
                require(n_cap == 0, f"Beta upper_bound on {bname}/{regime}/{aname}: {ev['beta_status']}")

                u_mean = ev["u_ev_obj"].mean(axis=0)
                a_mean = ev["acc_ev_obj"].mean(axis=0)
                roots = bc.compute_switching_roots_exact(u_mean, "110")
                require(roots["valid"], f"Invalid switching slope on {bname}/{regime}/{aname}")

                pol_b, pol_p = {}, {}
                p_mid = bc.freeze_exact_policy_entry(tbl16, u_mean, roots["w_mid_exact"], "110")
                pol_b["w_mid_dev"] = p_mid
                pol_p["w_mid_dev"] = {k: v for k, v in p_mid.items() if not k.endswith("_b64")}
                for wk, wf in COMMON_W_GRID_R58:
                    pw = bc.freeze_exact_policy_entry(tbl16, u_mean, wf, "110")
                    pol_b[wk] = pw
                    pol_p[wk] = {k: v for k, v in pw.items() if not k.endswith("_b64")}

                roots_s = {k: v for k, v in roots.items() if k != "w_mid_exact"}
                common_rec = dict(
                    backbone=bname, regime=regime, arm=aname,
                    weight_files=arm_weight_files(bname, regime, aname),
                    betas={str(k): float(v) for k, v in ev["betas"].items()},
                    beta_status={str(k): v for k, v in ev["beta_status"].items()},
                    dev_acc1_pp=float(np.mean([a_mean[1], a_mean[2], a_mean[4]]) * 100.0),
                    dev_acc3_pp=float(a_mean[7] * 100.0),
                    dev_u1_nat=float(np.mean([u_mean[1], u_mean[2], u_mean[4]])),
                    dev_u3_nat=float(u_mean[7]),
                    dev_roots=roots_s,
                )
                receivers_bundle[bname][regime][aname] = dict(**common_rec, policies=pol_b)
                receivers_public[bname][regime][aname] = dict(**common_rec, policies=pol_p)
                kn = f"{bname.replace('-', '_')}__{regime}__{aname}"
                dev_npz[f"{kn}__u_ev"] = ev["u_ev_obj"]
                dev_npz[f"{kn}__acc_ev"] = ev["acc_ev_obj"]

    payload = dict(
        schema_version="R58_OBJECTRON_FROZEN_BUNDLE_v1",
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        dataset="Google Objectron (C-UDA-1.0, official storage.googleapis.com/objectron)",
        dev_train_n=100,
        dev_calib_n=100,
        dev_train_seqs_sha256=bc.sha256_bytes(bc.canonical_json_bytes([o["seq_id"] for o in dev_train_objs])),
        dev_calib_seqs_sha256=bc.sha256_bytes(bc.canonical_json_bytes([o["seq_id"] for o in dev_cal_objs])),
        beta_cap=devlib.BETA_CAP,
        l2_cfg=devlib.L2_CFG,
        seeds_l2=list(devlib.SEEDS_L2),
        horizon_H=16,
        pair_label="110",
        head_weights_sha256=head_hashes,
        backbone_artifacts_sha256=bb_hashes,
        receivers=receivers_bundle,
    )
    content_sha = bc.sha256_bytes(bc.canonical_json_bytes(payload))
    full_bundle = dict(bundle_content_sha256=content_sha, payload=payload)

    bundle_path = args.cache_root / "r58_objectron_lock/frozen_objectron_bundle.json"
    bundle_bytes = (json.dumps(full_bundle, indent=2, sort_keys=True) + "\n").encode("utf-8")
    bundle_path.write_bytes(bundle_bytes)
    bundle_file_sha = bc.sha256_bytes(bundle_bytes)

    prereg_path = args.prereg_path or (ROOT / "rounds/R58/R58_PREREGISTRATION_OBJECTRON_JOINT.md")
    pub_manifest = dict(
        schema_version="R58_OBJECTRON_PUBLIC_MANIFEST_v1",
        created_utc=payload["created_utc"],
        preregistration_sha256=bc.sha256_file(prereg_path) if prereg_path.exists() else None,
        bundle_file_sha256=bundle_file_sha,
        bundle_file_bytes=len(bundle_bytes),
        bundle_content_sha256=content_sha,
        dev_train_seqs_sha256=payload["dev_train_seqs_sha256"],
        dev_calib_seqs_sha256=payload["dev_calib_seqs_sha256"],
        beta_cap=devlib.BETA_CAP,
        l2_cfg=devlib.L2_CFG,
        seeds_l2=list(devlib.SEEDS_L2),
        horizon_H=16,
        pair_label="110",
        head_weights_sha256=head_hashes,
        backbone_artifacts_sha256=bb_hashes,
        receivers=receivers_public,
    )
    manifest_path = R58_DIR / "frozen_objectron_public_manifest.json"
    manifest_path.write_text(json.dumps(pub_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    np.savez_compressed(R58_DIR / "r58_dev_calib_frozen_utilities.npz", **dev_npz)

    verify_r58_bundle_and_weights(
        bundle_path, manifest_path, coil_wdir, obj_wdir,
        prereg_path=prereg_path if prereg_path.exists() else None,
        dino_ckpt=args.dino_ckpt, vggt_ckpt=args.vggt_ckpt, vggt_repo=args.vggt_repo,
    )
    dt = time.monotonic() - t0
    print(f"[R58-FREEZE] Frozen 40 receiver-regimes (360 H=16 bitmaps, 32 weights, 5 backbones) in {dt:.1f}s ({dt/60:.4f} GPU-min), peak={peak_gib:.2f} GiB | bundle_sha={bundle_file_sha[:16]}...", flush=True)


def evaluate_cohort_frozen(
    cohort_name: str,
    objs: list[dict],
    gal_128: np.ndarray,
    evl_128: np.ndarray,
    consumed: dict,
    args,
    device: torch.device,
    out_dir: Path,
) -> dict:
    """Strictly consumes DEV-frozen bitmaps & betas with ZERO refitting or re-solving!"""
    t0 = time.monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)
    coil_wdir = args.cache_root / "r54_frozen_lock/weights"
    obj_wdir = args.cache_root / "r58_objectron_lock/weights"
    n_obj = len(objs)
    bw = bc.build_bootstrap_weights(n_obj, 20_000, seed=20261259)

    npz_out = {"seq_ids": np.array([o["seq_id"] for o in objs]), "cats": np.array([o["cat"] for o in objs])}
    summary = dict(
        cohort=cohort_name, n_objects=n_obj, backbones={},
        primary_family_holm4={}, zero_shot_reversal_holm4={},
        r2a_balance_diagnostics={}, r2b_iso1v={}, cross_backbone_concordance={},
    )
    peak_gib = 0.0
    stored_df6_mid = {}

    def _boot_roots_diff_ci(u_obj_1: np.ndarray, u_obj_2: np.ndarray) -> tuple[list[float], list[float]]:
        u1b = bw @ u_obj_1
        u2b = bw @ u_obj_2
        def _w_wmid(ub):
            a = ub[:, 1]
            b = 0.5 * ((ub[:, 5] - ub[:, 4]) + (ub[:, 3] - ub[:, 2]))
            c = ub[:, 7] - ub[:, 6]
            K = a - 2.0 * b + c
            W = np.abs(K) / (8.0 * a)
            wmid = (a + 2.0 * b + 5.0 * c) / (8.0 * a)
            return W, wmid
        w1, m1 = _w_wmid(u1b)
        w2, m2 = _w_wmid(u2b)
        dw = w1 - w2
        dm = m1 - m2
        return (
            [float(np.quantile(dw, 0.025)), float(np.quantile(dw, 0.975))],
            [float(np.quantile(dm, 0.025)), float(np.quantile(dm, 0.975))],
        )

    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        emb = devlib.extract_backbone_objectron(
            bname, gal_128, None, evl_128, args.dino_ckpt, args.vggt_ckpt, args.vggt_repo, device, seed_offset=0
        )
        peak_gib = max(peak_gib, emb["peak_gib"])
        summary["backbones"][bname] = {}

        for regime in ("l2", "natural"):
            evl_scores = score_all_10_arms(bname, regime, emb["gal"], emb[regime]["evl"], coil_wdir, obj_wdir, device)
            reg_out = dict(arms={}, common_w={}, contrasts={})
            per_arm_u8, per_arm_a8, per_arm_pol_mid = {}, {}, {}

            for aname in ARM_NAMES:
                c_arm = consumed[bname][regime][aname]
                u_obj, a_obj = eval_scores_with_frozen_betas(evl_scores[aname], c_arm["betas"])
                per_arm_u8[aname] = u_obj
                per_arm_a8[aname] = a_obj
                kn = f"{bname.replace('-', '_')}__{regime}__{aname}"
                npz_out[f"{kn}__u_ev"] = u_obj
                npz_out[f"{kn}__acc_ev"] = a_obj

                u_mid = bc.eval_consumed_policy_per_object(u_obj, c_arm["policies"]["w_mid_dev"])
                per_arm_pol_mid[aname] = u_mid
                npz_out[f"{kn}__wmid_full"] = u_mid["full"]
                npz_out[f"{kn}__wmid_six"] = u_mid["six"]
                npz_out[f"{kn}__wmid_d"] = u_mid["d"]
                npz_out[f"{kn}__wmid_static"] = u_mid["static"]
                npz_out[f"{kn}__wmid_oracle"] = u_mid["oracle"]

                u_m = u_obj.mean(axis=0)
                a_m = a_obj.mean(axis=0)
                roots_ev = bc.compute_switching_roots_exact(u_m, "110")
                inf_f6 = bc.paired_object_inference((u_mid["full"] - u_mid["six"]) * 1e3, bw, perm_seed=20261259, n_perm=100_000, direction="greater")
                inf_fst = bc.paired_object_inference((u_mid["full"] - u_mid["static"]) * 1e3, bw, perm_seed=20261259, n_perm=100_000, direction="greater")
                inf_dst = bc.paired_object_inference((u_mid["d"] - u_mid["static"]) * 1e3, bw, perm_seed=20261259, n_perm=100_000, direction="greater")
                inf_ost = bc.paired_object_inference((u_mid["oracle"] - u_mid["static"]) * 1e3, bw, perm_seed=20261259, n_perm=20_000, direction="greater")
                d_ret = float(inf_dst["mean"] / inf_fst["mean"]) if inf_fst["mean"] > 1e-9 else None

                reg_out["arms"][aname] = dict(
                    acc1_pp=float(a_m[[1, 2, 4]].mean() * 100.0),
                    acc3_pp=float(a_m[7] * 100.0),
                    u1_nat=float(u_m[[1, 2, 4]].mean()),
                    u2_nat=float(u_m[[3, 5, 6]].mean()),
                    u3_nat=float(u_m[7]),
                    dev_w_mid=c_arm["dev_roots"]["w_mid"],
                    eval_roots={k: v for k, v in roots_ev.items() if k != "w_mid_exact"},
                    f6_mid_mnat=inf_f6["mean"], f6_mid_ci95=inf_f6["ci95"],
                    fst_mid_mnat=inf_fst["mean"], fst_mid_ci95=inf_fst["ci95"],
                    oracle_minus_st_mid_mnat=inf_ost["mean"], oracle_minus_st_mid_ci95=inf_ost["ci95"],
                    d_ret=d_ret,
                )

            # Unconditional 2B per-object Delta Acc1 == 0 & Delta u1 == 0 + exact Theorem 2 residuals (incl. signed width!)
            r2b_diag = {}
            fa_m = per_arm_u8["R2B_Fix1V_FA"].mean(axis=0)
            a0 = float(fa_m[1])
            b0 = float(0.5 * ((fa_m[5] - fa_m[4]) + (fa_m[3] - fa_m[2])))
            c0 = float(fa_m[7] - fa_m[6])
            ws0_obs = reg_out["arms"]["R2B_Fix1V_FA"]["eval_roots"]["w_O"] - reg_out["arms"]["R2B_Fix1V_FA"]["eval_roots"]["w_E"]
            for b_arm in ("R2B_Fix1V_QG", "R2B_Fix1V_Attn"):
                da1_max = float(np.max(np.abs(per_arm_a8[b_arm][:, [1, 2, 4]] - per_arm_a8["R2B_Fix1V_FA"][:, [1, 2, 4]])))
                du1_max = float(np.max(np.abs(per_arm_u8[b_arm][:, [1, 2, 4]] - per_arm_u8["R2B_Fix1V_FA"][:, [1, 2, 4]])))
                require(da1_max == 0.0 and du1_max <= 1e-12, f"2B Iso-1V violation on {b_arm}: {da1_max}, {du1_max}")
                bm = per_arm_u8[b_arm].mean(axis=0)
                ab = float(bm[1])
                bb = float(0.5 * ((bm[5] - bm[4]) + (bm[3] - bm[2])))
                cb = float(bm[7] - bm[6])
                da, db, dc = ab - a0, bb - b0, cb - c0
                dK_pred = -2.0 * db + dc
                dW_signed_pred = dK_pred / (8.0 * a0)
                dwmid_pred = (2.0 * db + 5.0 * dc) / (8.0 * a0)
                dK_obs = reg_out["arms"][b_arm]["eval_roots"]["K"] - reg_out["arms"]["R2B_Fix1V_FA"]["eval_roots"]["K"]
                wsb_obs = reg_out["arms"][b_arm]["eval_roots"]["w_O"] - reg_out["arms"][b_arm]["eval_roots"]["w_E"]
                dW_signed_obs = wsb_obs - ws0_obs
                dwmid_obs = reg_out["arms"][b_arm]["eval_roots"]["w_mid"] - reg_out["arms"]["R2B_Fix1V_FA"]["eval_roots"]["w_mid"]
                r2b_diag[b_arm] = dict(
                    max_abs_da1_pp=da1_max * 100.0, max_abs_du1_nat=du1_max,
                    delta_a=da, delta_b=db, delta_c=dc,
                    delta_K_pred=dK_pred, delta_K_obs=dK_obs, delta_K_err=abs(dK_obs - dK_pred),
                    delta_W_signed_pred=dW_signed_pred, delta_W_signed_obs=dW_signed_obs, delta_W_signed_err=abs(dW_signed_obs - dW_signed_pred),
                    delta_wmid_pred=dwmid_pred, delta_wmid_obs=dwmid_obs, delta_wmid_err=abs(dwmid_obs - dwmid_pred),
                )
            summary["r2b_iso1v"][f"{bname}__{regime}"] = r2b_diag

            for cname, a1, a2, direc in (
                ("R1_NewDomain_LA_minus_QG", "LearnedAttn_OBJ", "QualityGate_OBJ", "greater"),
                ("R1_ZeroShot_LA_minus_QG", "LearnedAttn_COIL", "QualityGate_COIL", "less"),
                ("R2A_AllViewMatched_minus_MVOnly", "R2A_AllView_Matched", "R2A_MVOnly", "greater"),
                ("R2B_Fix1V_QG_minus_FA", "R2B_Fix1V_QG", "R2B_Fix1V_FA", "greater"),
                ("R2B_Fix1V_Attn_minus_FA", "R2B_Fix1V_Attn", "R2B_Fix1V_FA", "greater"),
            ):
                df6 = ((per_arm_pol_mid[a1]["full"] - per_arm_pol_mid[a1]["six"]) - (per_arm_pol_mid[a2]["full"] - per_arm_pol_mid[a2]["six"])) * 1e3
                if regime == "l2" and cname in ("R1_NewDomain_LA_minus_QG", "R2A_AllViewMatched_minus_MVOnly"):
                    stored_df6_mid[(bname, cname)] = df6.copy()
                dfst = ((per_arm_pol_mid[a1]["full"] - per_arm_pol_mid[a1]["static"]) - (per_arm_pol_mid[a2]["full"] - per_arm_pol_mid[a2]["static"])) * 1e3
                da1 = (per_arm_a8[a1][:, [1, 2, 4]].mean(axis=1) - per_arm_a8[a2][:, [1, 2, 4]].mean(axis=1)) * 100.0
                da3 = (per_arm_a8[a1][:, 7] - per_arm_a8[a2][:, 7]) * 100.0
                du1 = per_arm_u8[a1][:, [1, 2, 4]].mean(axis=1) - per_arm_u8[a2][:, [1, 2, 4]].mean(axis=1)
                du3 = per_arm_u8[a1][:, 7] - per_arm_u8[a2][:, 7]
                u1m, u2m = per_arm_u8[a1], per_arm_u8[a2]
                k_obj_1 = u1m[:, 1] + u1m[:, 2] + u1m[:, 4] - u1m[:, 3] - u1m[:, 5] - u1m[:, 6] + u1m[:, 7]
                k_obj_2 = u2m[:, 1] + u2m[:, 2] + u2m[:, 4] - u2m[:, 3] - u2m[:, 5] - u2m[:, 6] + u2m[:, 7]
                r1_ev = reg_out["arms"][a1]["eval_roots"]
                r2_ev = reg_out["arms"][a2]["eval_roots"]
                dw_ci, dm_ci = _boot_roots_diff_ci(u1m, u2m)

                reg_out["contrasts"][cname] = dict(
                    d_f6_mnat=bc.paired_object_inference(df6, bw, perm_seed=20261259, n_perm=100_000, direction=direc),
                    d_fst_mnat=bc.paired_object_inference(dfst, bw, perm_seed=20261259, n_perm=100_000, direction=direc),
                    d_K=bc.paired_object_inference(k_obj_1 - k_obj_2, bw, perm_seed=20261259, n_perm=100_000, direction=direc),
                    d_W_point=(r1_ev["width"] - r2_ev["width"]) if (r1_ev["valid"] and r2_ev["valid"]) else None,
                    d_W_ci95=dw_ci,
                    d_wmid_point=(r1_ev["w_mid"] - r2_ev["w_mid"]) if (r1_ev["valid"] and r2_ev["valid"]) else None,
                    d_wmid_ci95=dm_ci,
                    d_acc1_pp=bc.paired_object_inference(da1, bw, perm_seed=20261259, n_perm=100_000, direction="greater"),
                    d_acc3_pp=bc.paired_object_inference(da3, bw, perm_seed=20261259, n_perm=100_000, direction="greater"),
                    d_u1_nat=bc.paired_object_inference(du1, bw, perm_seed=20261259, n_perm=100_000, direction="greater"),
                    d_u3_nat=bc.paired_object_inference(du3, bw, perm_seed=20261259, n_perm=100_000, direction="greater"),
                )

            for wk, _ in COMMON_W_GRID_R58:
                cw = {}
                for cname, a1, a2 in (
                    ("R1_NewDomain_LA_minus_QG", "LearnedAttn_OBJ", "QualityGate_OBJ"),
                    ("R2A_AllViewMatched_minus_MVOnly", "R2A_AllView_Matched", "R2A_MVOnly"),
                    ("R1_ZeroShot_LA_minus_QG", "LearnedAttn_COIL", "QualityGate_COIL"),
                ):
                    p1 = bc.eval_consumed_policy_per_object(per_arm_u8[a1], consumed[bname][regime][a1]["policies"][wk])
                    p2 = bc.eval_consumed_policy_per_object(per_arm_u8[a2], consumed[bname][regime][a2]["policies"][wk])
                    df6 = ((p1["full"] - p1["six"]) - (p2["full"] - p2["six"])) * 1e3
                    inf = bc.paired_object_inference(df6, bw, perm_seed=20261259, n_perm=20_000, direction="greater")
                    cw[cname] = dict(
                        a1_f6_mnat=float(np.mean(p1["full"] - p1["six"]) * 1e3),
                        a2_f6_mnat=float(np.mean(p2["full"] - p2["six"]) * 1e3),
                        delta_f6_mnat=inf["mean"], ci95_mnat=inf["ci95"], p_2s=inf["p_2s"],
                        delta_u_full_nat=float(np.mean(p1["full"] - p2["full"])),
                    )
                reg_out["common_w"][wk] = cw

            summary["backbones"][bname][regime] = reg_out

    raw_o = [
        ("O1_R1_VGGT_L2", summary["backbones"]["VGGT-DINOv2-L"]["l2"]["contrasts"]["R1_NewDomain_LA_minus_QG"]["d_f6_mnat"], Fraction(1, 1)),
        ("O2_R1_DINO_L2", summary["backbones"]["DINOv2-B"]["l2"]["contrasts"]["R1_NewDomain_LA_minus_QG"]["d_f6_mnat"], Fraction(1, 2)),
        ("O3_R2A_VGGT_L2", summary["backbones"]["VGGT-DINOv2-L"]["l2"]["contrasts"]["R2A_AllViewMatched_minus_MVOnly"]["d_f6_mnat"], Fraction(2, 1)),
        ("O4_R2A_DINO_L2", summary["backbones"]["DINOv2-B"]["l2"]["contrasts"]["R2A_AllViewMatched_minus_MVOnly"]["d_f6_mnat"], Fraction(3, 2)),
    ]
    p_adj_exact = bc.holm_bonferroni_exact([x[1]["p_1s_frac"] for x in raw_o])
    for (eid, inf, mme_f), pa in zip(raw_o, p_adj_exact):
        pt_f = Fraction(inf["mean_frac"])
        ci_lo_f = Fraction(inf["ci95_frac"][0])
        if pa <= Fraction(1, 20) and ci_lo_f > 0 and pt_f >= mme_f:
            adj_lbl = "CONFIRMED"
        elif pt_f > 0:
            adj_lbl = "BELOW_MME_OR_UNDERPOWERED"
        else:
            adj_lbl = "FALSIFIED_OR_REVERSED"
        summary["primary_family_holm4"][eid] = dict(
            mean_mnat=inf["mean"], mean_frac=inf["mean_frac"],
            ci95_mnat=inf["ci95"], ci95_frac=inf["ci95_frac"], ci975_mnat=inf["ci975"],
            p_1s_raw=inf["p_1s"], p_1s_frac=inf["p_1s_frac"],
            p_holm4_1s=float(pa), p_holm4_1s_frac=str(pa), mme_mnat=float(mme_f),
            n_pos=inf["n_pos_obj"], n_neg=inf["n_neg_obj"],
            adjudication=adj_lbl,
        )

    raw_zs = [
        ("ZS1_VGGT_L2", summary["backbones"]["VGGT-DINOv2-L"]["l2"]["contrasts"]["R1_ZeroShot_LA_minus_QG"]["d_f6_mnat"]),
        ("ZS2_DINO_L2", summary["backbones"]["DINOv2-B"]["l2"]["contrasts"]["R1_ZeroShot_LA_minus_QG"]["d_f6_mnat"]),
        ("ZS3_VGGT_Natural", summary["backbones"]["VGGT-DINOv2-L"]["natural"]["contrasts"]["R1_ZeroShot_LA_minus_QG"]["d_f6_mnat"]),
        ("ZS4_DINO_Natural", summary["backbones"]["DINOv2-B"]["natural"]["contrasts"]["R1_ZeroShot_LA_minus_QG"]["d_f6_mnat"]),
    ]
    p_zs_adj = bc.holm_bonferroni_exact([x[1]["p_1s_frac"] for x in raw_zs])
    for (zid, inf), pa in zip(raw_zs, p_zs_adj):
        ci_hi_f = Fraction(inf["ci95_frac"][1])
        summary["zero_shot_reversal_holm4"][zid] = dict(
            mean_mnat=inf["mean"], ci95_mnat=inf["ci95"],
            p_1s_less_raw=inf["p_1s"], p_holm4_1s_less=float(pa), p_holm4_1s_less_frac=str(pa),
            reversed_confirmed=bool(pa <= Fraction(1, 20) and ci_hi_f < 0),
        )

    # Strictly uphold R57-M2 UNMATCHED_SENSITIVITY_ARM ceiling + mutually exclusive R^2 balance diagnostics (P0-3)
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        ct = summary["backbones"][bname]["l2"]["contrasts"]["R2A_AllViewMatched_minus_MVOnly"]
        da3 = ct["d_acc3_pp"]["mean"]
        du3 = ct["d_u3_nat"]["mean"]
        summary["r2a_balance_diagnostics"][bname] = dict(
            r2a_dev_status="DEV_MATCH_TARGET_UNMET",
            attribution_ceiling="UNMATCHED_SENSITIVITY_ARM",
            balance_cell=classify_r2a_balance_diagnostic(da3, du3),
            d_acc3_pp=da3, d_acc3_ci95=ct["d_acc3_pp"]["ci95"],
            d_u3_nat=du3, d_u3_ci95=ct["d_u3_nat"]["ci95"],
            d_acc1_pp=ct["d_acc1_pp"]["mean"], d_acc1_ci95=ct["d_acc1_pp"]["ci95"],
            d_u1_nat=ct["d_u1_nat"]["mean"], d_u1_ci95=ct["d_u1_nat"]["ci95"],
            mvonly_K_eval=summary["backbones"][bname]["l2"]["arms"]["R2A_MVOnly"]["eval_roots"]["K"],
            allview_K_eval=summary["backbones"][bname]["l2"]["arms"]["R2A_AllView_Matched"]["eval_roots"]["K"],
        )

    for cname in ("R1_NewDomain_LA_minus_QG", "R2A_AllViewMatched_minus_MVOnly"):
        v1 = stored_df6_mid[("VGGT-DINOv2-L", cname)]
        v2 = stored_df6_mid[("DINOv2-B", cname)]
        both_pos = int(np.sum((v1 > 0.0) & (v2 > 0.0)))
        both_nonpos = int(np.sum((v1 <= 0.0) & (v2 <= 0.0)))
        opp = int(n_obj - both_pos - both_nonpos)
        r_pear = float(np.corrcoef(v1, v2)[0, 1]) if (np.std(v1) > 0 and np.std(v2) > 0) else 0.0
        summary["cross_backbone_concordance"][cname] = dict(
            n_both_pos=both_pos, n_opposite=opp, n_both_nonpos=both_nonpos, pearson_r=r_pear
        )

    dt = time.monotonic() - t0
    summary["wall_s"] = round(dt, 2)
    summary["gpu_minutes"] = round(dt / 60.0, 4)
    summary["peak_vram_gib"] = round(peak_gib, 3)

    np.savez_compressed(out_dir / "per_object_utilities.npz", **npz_out)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def compute_stage2_objects_manifest_sha(objs_dir: Path) -> tuple[list[str], int, str]:
    """Compute deterministic sorted directory list, total JPEG count, and cryptographic manifest SHA-256."""
    if not objs_dir.exists():
        return [], 0, hashlib.sha256(b"{}").hexdigest()
    dirs = sorted([p for p in objs_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    safe_ids = [d.name for d in dirs]
    file_manifest = {}
    total = 0
    for d in dirs:
        files = sorted([f for f in d.iterdir() if f.is_file()], key=lambda p: p.name)
        total += len(files)
        file_manifest[d.name] = [
            {"name": f.name, "bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
            for f in files
        ]
    sha = hashlib.sha256(json.dumps(file_manifest, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return safe_ids, total, sha


def validate_prior_attempt_custody(
    att1_lock: Path,
    att1_receipt: Path,
    att2_lock: Path,
    att2_receipt: Path,
    objs_dir: Path,
    out_dir: Path,
    blind_cache: Path,
    *,
    expected_att1_lock_sha: str = EXPECTED_ATTEMPT1_LOCK_SHA256,
    expected_att2_lock_sha: str = EXPECTED_ATTEMPT2_LOCK_SHA256,
    expected_att1_receipt_sha: str = EXPECTED_ATTEMPT1_RECEIPT_SHA256,
    expected_att2_receipt_sha: str = EXPECTED_ATTEMPT2_RECEIPT_SHA256,
    expected_partial_dirs: int = EXPECTED_STAGE2_PARTIAL_DIRS,
    expected_partial_jpegs: int = EXPECTED_STAGE2_PARTIAL_JPEGS,
    expected_partial_sha: str = EXPECTED_STAGE2_PARTIAL_MANIFEST_SHA256,
) -> tuple[dict, dict]:
    """
    Cryptographic pre-lock custody validator (closing R58-AUDIT-GO-v5 P0):
      1. Binds both preserved lock files and both public abort receipts against pinned SHA-256 digests.
      2. Explicitly enforces zero-inference / zero-metric exposure counters inside BOTH receipts.
      3. Enforces exact 10-dir / 90-JPEG Stage-2 partial cache counts and exact preregistered SHA-256
         manifest digest independently of the local receipt.
      4. Confirms absence of any prior blind evaluation output files.
    """
    for label, fp, want_sha in (
        ("Attempt-1 lock", att1_lock, expected_att1_lock_sha),
        ("Attempt-2 lock", att2_lock, expected_att2_lock_sha),
        ("Attempt-1 abort receipt", att1_receipt, expected_att1_receipt_sha),
        ("Attempt-2 transport abort receipt", att2_receipt, expected_att2_receipt_sha),
    ):
        require(fp.exists(), f"Missing preserved {label}: {fp}", bc.TamperVerificationError)
        got_sha = bc.sha256_file(fp)
        require(got_sha == want_sha, f"Tamper/mismatch on {label}: got={got_sha} vs want={want_sha}", bc.TamperVerificationError)

    for forbidden in (
        out_dir / "summary.json",
        out_dir / "per_object_utilities.npz",
        out_dir / "run_receipt.json",
        blind_cache / "blind_test_manifest.json",
    ):
        require(not forbidden.exists(), f"REFUSED: Blind evaluation output already exists: {forbidden}", bc.TamperVerificationError)

    r1 = json.loads(att1_receipt.read_text(encoding="utf-8"))
    r2 = json.loads(att2_receipt.read_text(encoding="utf-8"))
    exp1 = r1.get("blind_exposure_proof", {})
    exp2 = r2.get("blind_exposure_proof", {})
    require(
        isinstance(exp1, dict)
        and exp1.get("videos_downloaded") == 0
        and exp1.get("jpegs_decoded") == 0
        and exp1.get("objects_dir_file_count") == 0
        and exp1.get("backbone_inferences") == 0
        and exp1.get("evaluation_metrics_observed") == 0,
        f"REFUSED: Contradictory exposure counters in Attempt-1 receipt: {exp1!r}",
        bc.TamperVerificationError,
    )
    require(
        isinstance(exp2, dict)
        and exp2.get("backbone_inferences") == 0
        and exp2.get("embeddings_extracted") == 0
        and exp2.get("evaluation_metrics_observed") == 0
        and exp2.get("summary_json_exists") is False
        and exp2.get("per_object_utilities_npz_exists") is False
        and exp2.get("run_receipt_json_exists") is False
        and exp2.get("blind_test_manifest_json_exists") is False,
        f"REFUSED: Contradictory exposure counters in Attempt-2 receipt: {exp2!r}",
        bc.TamperVerificationError,
    )
    require(
        r2.get("stage2_decoded_object_dirs") == expected_partial_dirs
        and r2.get("stage2_decoded_jpegs_total") == expected_partial_jpegs
        and isinstance(r2.get("stage2_decoded_safe_ids"), list)
        and len(r2.get("stage2_decoded_safe_ids")) == expected_partial_dirs
        and r2.get("stage2_decoded_jpegs_manifest_sha256") == expected_partial_sha,
        "REFUSED: Attempt-2 receipt Stage-2 counts/digest diverge from pinned preregistered values",
        bc.TamperVerificationError,
    )
    cur_ids, cur_jpegs, cur_sha = compute_stage2_objects_manifest_sha(objs_dir)
    require(
        len(cur_ids) == expected_partial_dirs
        and cur_jpegs == expected_partial_jpegs
        and cur_sha == expected_partial_sha
        and cur_ids == r2["stage2_decoded_safe_ids"],
        f"REFUSED: Live Stage-2 cache mismatch (dirs={len(cur_ids)}/{expected_partial_dirs}, jpegs={cur_jpegs}/{expected_partial_jpegs}, sha={cur_sha} vs {expected_partial_sha})",
        bc.TamperVerificationError,
    )
    return r1, r2


def stream_official_test_cohort(args, excluded_seqs: set[str], out_cache_dir: Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    """
    ONE-SHOT ONLY (R59 v1.4): Strict Stage-1 .pbdata + Stage-2 HTTP-Range-resumed video.MOV streamer
    on official `*_annotations_test`. Strictly separates geometric ineligibility from transport failure:
      - Stage-1: 5 retries with exponential backoff; persistent failure raises fatal TRANSPORT_ABORT.
      - Stage-2: Verifies exact `HEAD Content-Length`, resumes partial `.MOV.part` via `curl -C -`
        across up to 20 cycles (or reuses verified 9-JPEG directories already decoded in Attempt-2
        Stage-2 prior to the transport abort), extracts exact locked `100` objects (`11` x 8 + `12` chair)
        with ZERO silent substitution of later-ranked candidates!
    """
    ffmpeg = str(args.cache_root / "tools/ffmpeg")
    require(Path(ffmpeg).exists(), f"Missing ffmpeg binary: {ffmpeg}")
    out_cache_dir.mkdir(parents=True, exist_ok=True)
    (out_cache_dir / "objects").mkdir(exist_ok=True)
    tmp_dl_dir = out_cache_dir / "tmp_dl"
    tmp_dl_dir.mkdir(exist_ok=True)
    proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY") or ""

    def curl_bytes_strict(url: str, timeout: int = 60, retries: int = 5) -> bytes:
        cmd = ["curl", "-fsSL", "--connect-timeout", "20", "--max-time", str(timeout)]
        if proxy:
            cmd += ["-x", proxy]
        cmd.append(url)
        last_err = ""
        for att in range(retries):
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0 and len(r.stdout) > 0:
                return r.stdout
            last_err = r.stderr.decode("utf-8", errors="replace")[:200]
            time.sleep(min(16, 2 ** att))
        raise RuntimeError(f"TRANSPORT_ABORT: Failed after {retries} retries on {url}: {last_err}")

    def curl_head_meta(url: str, retries: int = 5) -> tuple[int, str]:
        cmd = ["curl", "-fsSI", "--connect-timeout", "20", "--max-time", "30"]
        if proxy:
            cmd += ["-x", proxy]
        cmd.append(url)
        last_err = ""
        for att in range(retries):
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                cl = None
                etag = ""
                for ln in r.stdout.splitlines():
                    low = ln.lower()
                    if low.startswith("content-length:"):
                        cl = int(ln.split(":", 1)[1].strip())
                    elif low.startswith("etag:"):
                        etag = ln.split(":", 1)[1].strip()
                if cl is not None and cl > 100_000 and etag:
                    return cl, etag
                last_err = f"Missing/invalid Content-Length ({cl}) or ETag ({etag!r}) in HEAD"
            else:
                last_err = r.stderr[:200]
            time.sleep(min(16, 2 ** att))
        raise RuntimeError(f"TRANSPORT_ABORT: HEAD Content-Length/ETag failed on {url}: {last_err}")

    targets = {c: (12 if c == "chair" else 11) for c in CATS}
    pb_q: dict[str, list[dict]] = {c: [] for c in CATS}
    pb_checked = {c: 0 for c in CATS}

    def fetch_and_qual_one(cat: str, sid: str) -> dict | None:
        raw = curl_bytes_strict(f"https://storage.googleapis.com/objectron/annotations/{sid}.pbdata", timeout=60, retries=5)
        return qualify_pbdata_bytes(cat, sid, raw)

    # Stage 1: Exact rank-ordered geometric qualification (transport failure aborts immediately, NEVER skips!)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for cat in CATS:
            idx_raw = curl_bytes_strict(f"https://storage.googleapis.com/objectron/v1/index/{cat}_annotations_test", timeout=60, retries=5)
            seqs = [
                s.strip() for s in idx_raw.decode("utf-8").splitlines()
                if s.strip() and s.strip() not in excluded_seqs
            ]
            seqs.sort(key=lambda s: hashlib.sha256(f"R59-OBJECTRON-BLIND-v1/{s}".encode("utf-8")).hexdigest())
            need = targets[cat]
            pos = 0
            while len(pb_q[cat]) < need and pos < len(seqs):
                chunk = seqs[pos:pos + 16]
                pos += len(chunk)
                pb_checked[cat] += len(chunk)
                # ex.map propagates any TRANSPORT_ABORT exception immediately and preserves exact rank order!
                for res in ex.map(lambda s: fetch_and_qual_one(cat, s), chunk):
                    if res is not None and len(pb_q[cat]) < need:
                        pb_q[cat].append(res)
            require(len(pb_q[cat]) == need, f"Insufficient geometrically qualified test objects for {cat}: {len(pb_q[cat])}/{need}")
            print(f"[R59-BLIND-TEST] Stage1 {cat:11s}: locked={len(pb_q[cat])}/{need} (checked={pb_checked[cat]})", flush=True)

    all_locked = [m for c in CATS for m in pb_q[c]]
    require(len(all_locked) == 100, f"Expected 100 Stage-1 locked objects, got {len(all_locked)}")
    (out_cache_dir / "stage1_locked_100.json").write_text(json.dumps(dict(
        pb_checked_per_cat=pb_checked,
        objects=all_locked,
    ), indent=2))

    # Stage 2: Extract EXACT locked 100 videos with persistent HTTP Range resume (`curl -C -`), ZERO substitution!
    prog_lock = threading.Lock()
    done_cnt = [0]

    def extract_one_strict(meta: dict) -> dict:
        t_v0 = time.monotonic()
        safe = meta["safe_id"]
        sfids = meta["selected_fids"]
        obj_dir = out_cache_dir / "objects" / safe
        expected_names = [f"v{vi:02d}_f{fid:04d}.jpg" for vi, fid in enumerate(sfids)]

        # Fast-path verified reuse ONLY if ALL 9 exact expected JPEGs from Attempt-2 Stage-2 exist & fully decode!
        if obj_dir.exists():
            cur_files = sorted(p.name for p in obj_dir.iterdir() if p.is_file())
            if cur_files == sorted(expected_names):
                fshas = []
                all_valid = True
                for nm in expected_names:
                    fp = obj_dir / nm
                    try:
                        raw_jpg = fp.read_bytes()
                        if len(raw_jpg) < 1000:
                            all_valid = False
                            break
                        with Image.open(fp) as im:
                            im.load()
                        fshas.append(hashlib.sha256(raw_jpg).hexdigest())
                    except Exception:
                        all_valid = False
                        break
                if all_valid and len(fshas) == 9:
                    rec = dict(meta)
                    rec["mov_sha256"] = "REUSED_FROM_ATTEMPT2_STAGE2_VERIFIED_JPEGS"
                    rec["reused_from_attempt2_jpegs"] = True
                    rec["frame_shas"] = fshas
                    with prog_lock:
                        done_cnt[0] += 1
                        print(f"[R59-BLIND-TEST] Stage2 {done_cnt[0]:3d}/100 REUSED verified JPEGs: {meta['seq_id']}", flush=True)
                    return rec

        url = f"https://storage.googleapis.com/objectron/videos/{meta['seq_id']}/video.MOV"
        expected_bytes, etag = curl_head_meta(url, retries=5)
        part_p = tmp_dl_dir / f"{safe}.MOV.part"
        # Clean any stale partial from an aborted prior run so If-Match binds cleanly from byte 0
        part_p.unlink(missing_ok=True)

        ok = False
        last_err = ""
        for att in range(20):
            cur_sz = part_p.stat().st_size if part_p.exists() else 0
            if cur_sz > expected_bytes:
                part_p.unlink(missing_ok=True)
                cur_sz = 0
            cmd = [
                "curl", "-fSL", "-C", "-",
                "--connect-timeout", "20",
                "--speed-limit", "1024", "--speed-time", "60",
                "--max-time", "600",
                "-o", str(part_p),
            ]
            if cur_sz > 0:
                # Enforce immutable remote entity across HTTP Range cycles (closing R58-AUDIT-GO-v5 P1)
                cmd += ["-H", f"If-Match: {etag}"]
            if proxy:
                cmd += ["-x", proxy]
            cmd.append(url)
            r = subprocess.run(cmd, capture_output=True)
            cur_sz = part_p.stat().st_size if part_p.exists() else 0
            # Require BOTH zero curl exit code AND exact Content-Length match (never accept rc != 0!)
            if r.returncode == 0 and cur_sz == expected_bytes:
                ok = True
                break
            if r.returncode in (22, 33) or cur_sz > expected_bytes:
                part_p.unlink(missing_ok=True)
                if r.returncode == 22:
                    expected_bytes, etag = curl_head_meta(url, retries=5)
            last_err = f"rc={r.returncode} got={cur_sz}/{expected_bytes} err={r.stderr.decode('utf-8', errors='replace')[:160]}"
            time.sleep(min(10, 2 + att))

        require(ok and part_p.exists() and part_p.stat().st_size == expected_bytes, f"TRANSPORT_ABORT: Failed downloading locked test video {url} after 20 Range-resumed cycles: {last_err}")

        srt = sorted(sfids)
        expr = "+".join(f"eq(n\\,{f})" for f in srt)
        with tempfile.TemporaryDirectory(dir=str(tmp_dl_dir)) as td:
            r = subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-i", str(part_p), "-vf", f"select={expr},scale='if(gt(iw,ih),640,480)':'if(gt(iw,ih),480,640)'", "-fps_mode", "passthrough", "-q:v", "2", str(Path(td) / "f%02d.jpg")],
                capture_output=True, text=True,
            )
            ext = sorted(Path(td).glob("f*.jpg"))
            require(r.returncode == 0 and len(ext) == 9, f"TRANSPORT_ABORT: ffmpeg decode failed on locked video {meta['seq_id']} (rc={r.returncode}, n={len(ext)}, err={r.stderr[:200]})")
            obj_dir.mkdir(exist_ok=True)
            fshas = []
            for vi, fid in enumerate(sfids):
                jb = ext[srt.index(fid)].read_bytes()
                (obj_dir / f"v{vi:02d}_f{fid:04d}.jpg").write_bytes(jb)
                fshas.append(hashlib.sha256(jb).hexdigest())
        mov_sha = bc.sha256_file(part_p)
        part_p.unlink(missing_ok=True)
        rec = dict(meta)
        rec["mov_sha256"] = mov_sha
        rec["mov_bytes"] = expected_bytes
        rec["reused_from_attempt2_jpegs"] = False
        rec["frame_shas"] = fshas
        with prog_lock:
            done_cnt[0] += 1
            print(f"[R59-BLIND-TEST] Stage2 {done_cnt[0]:3d}/100 extracted {meta['seq_id']} ({expected_bytes/1e6:.1f} MB in {time.monotonic()-t_v0:.1f}s)", flush=True)
        return rec

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        objs = list(ex.map(extract_one_strict, all_locked))

    require(len(objs) == 100, f"Expected 100 blind objects, got {len(objs)}")
    require(len({o["seq_id"] for o in objs}) == 100, "Duplicate seq_id in blind cohort!")
    require(len({o["seq_id"] for o in objs} & excluded_seqs) == 0, "LEAK: test seq overlapped DEV or R57-qual!")
    per_cat_cnt = {c: sum(1 for o in objs if o["cat"] == c) for c in CATS}
    for c in CATS:
        require(per_cat_cnt[c] == targets[c], f"Category {c} count mismatch: {per_cat_cnt[c]} vs {targets[c]}")
    gal, _, evl = devlib.load_cohort_arrays(objs, out_cache_dir / "objects")
    (out_cache_dir / "blind_test_manifest.json").write_text(json.dumps(dict(
        split="OFFICIAL_OBJECTRON_TEST_ONLY", n_objects=len(objs),
        pb_checked_per_cat=pb_checked, per_cat=per_cat_cnt,
        objects=objs,
    ), indent=2))
    return objs, gal, evl


def init_cuda_device() -> torch.device:
    require(torch.cuda.is_available(), "CUDA required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    return torch.device("cuda:0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("freeze_dev", "rebind_manifest_cpu", "rehearsal_dev", "blind_eval_test"), required=True)
    ap.add_argument("--cache-root", type=Path, required=True)
    ap.add_argument("--dino-ckpt", type=Path, required=True)
    ap.add_argument("--vggt-ckpt", type=Path, required=True)
    ap.add_argument("--vggt-repo", type=Path, required=True)
    ap.add_argument("--py-overlay", type=Path, default=None)
    ap.add_argument("--prereg-path", type=Path, default=None)
    ap.add_argument("--go-audit-json", type=Path, default=None)
    ap.add_argument("--publish-receipt-json", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--confirm-one-shot-blind", action="store_true")
    args = ap.parse_args()

    if args.mode == "rebind_manifest_cpu":
        run_rebind_manifest_cpu(args)
        return

    if args.mode == "freeze_dev":
        device = init_cuda_device()
        run_freeze_dev(args, device)
        return

    bundle_path = args.cache_root / "r58_objectron_lock/frozen_objectron_bundle.json"
    manifest_path = R58_DIR / "frozen_objectron_public_manifest.json"
    coil_wdir = args.cache_root / "r54_frozen_lock/weights"
    obj_wdir = args.cache_root / "r58_objectron_lock/weights"

    try:
        bundle, consumed = verify_r58_bundle_and_weights(
            bundle_path, manifest_path, coil_wdir, obj_wdir,
            prereg_path=args.prereg_path,
            dino_ckpt=args.dino_ckpt, vggt_ckpt=args.vggt_ckpt, vggt_repo=args.vggt_repo,
        )
    except bc.TamperVerificationError as exc:
        print(f"TAMPER_REJECTED: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.mode == "rehearsal_dev":
        device = init_cuda_device()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        dev_dir = args.cache_root / "r58_objectron_dev"
        manifest_dev = json.loads((dev_dir / "dev_qualified_manifest.json").read_text())
        _, dev_cal_objs = devlib.partition_dev_objects(manifest_dev)
        ca_gal, _, ca_evl = devlib.load_cohort_arrays(dev_cal_objs, dev_dir / "objects")
        out_dir = args.out_dir or (R58_DIR / "rehearsal_dev_calib")
        summ = evaluate_cohort_frozen("rehearsal_dev_calib", dev_cal_objs, ca_gal, ca_evl, consumed, args, device, out_dir)
        ref_npz = np.load(R58_DIR / "r58_dev_calib_frozen_utilities.npz")
        got_npz = np.load(out_dir / "per_object_utilities.npz")
        max_diff = 0.0
        for k in ref_npz.files:
            max_diff = max(max_diff, float(np.max(np.abs(ref_npz[k] - got_npz[k]))))
        require(max_diff == 0.0, f"Rehearsal drift detected: {max_diff}")
        print(f"[R58-REHEARSAL] PASS! max_abs_diff vs freeze_dev = {max_diff:.2e} | wall={summ['wall_s']}s ({summ['gpu_minutes']} GPU-min) | peak={summ['peak_vram_gib']} GiB", flush=True)
        return

    if args.mode == "blind_eval_test":
        # ALL pre-unseal gates MUST pass BEFORE exclusive lock acquisition or downloading any byte!
        out_dir = args.out_dir or (ROOT / "experiments/R59-BLIND_objectron_joint_eval")
        blind_cache = args.cache_root / "r59_objectron_blind_test"
        try:
            require(args.confirm_one_shot_blind, "--confirm-one-shot-blind required!", bc.TamperVerificationError)
            require(args.prereg_path is not None and args.prereg_path.exists(), "--prereg-path required!", bc.TamperVerificationError)
            require(args.go_audit_json is not None and args.go_audit_json.exists(), "--go-audit-json required!", bc.TamperVerificationError)
            require(args.publish_receipt_json is not None and args.publish_receipt_json.exists(), "--publish-receipt-json required!", bc.TamperVerificationError)
            prereg_sha = bc.sha256_file(args.prereg_path)
            manifest_sha = bc.sha256_file(manifest_path)
            bundle_sha = bc.sha256_file(bundle_path)
            validate_go_authorization(json.loads(args.go_audit_json.read_text(encoding="utf-8")), prereg_sha, manifest_sha, bundle_sha)
            validate_publish_receipt(json.loads(args.publish_receipt_json.read_text(encoding="utf-8")), prereg_sha, manifest_sha)
            excluded = verify_and_load_dev_exclusions(R58_DIR / "r58_objectron_dev_splits.json", bundle["payload"])

            # Cryptographically verify preserved Attempt-1 & Attempt-2 custody and zero prior blind inference!
            att1_lock = args.cache_root / "r58_objectron_lock/OBJECTRON_BLIND_EVAL_ATTEMPT_1_LOCK.json"
            att1_receipt = ROOT / "experiments/R59-BLIND_objectron_joint_eval/ATTEMPT_1_ABORT_RECEIPT.json"
            att2_lock = args.cache_root / "r58_objectron_lock/OBJECTRON_BLIND_EVAL_ATTEMPT_2_RECOVERED_LOCK.json"
            att2_receipt = ROOT / "experiments/R59-BLIND_objectron_joint_eval/ATTEMPT_2_TRANSPORT_ABORT_RECEIPT.json"
            validate_prior_attempt_custody(
                att1_lock, att1_receipt, att2_lock, att2_receipt,
                blind_cache / "objects", out_dir, blind_cache,
            )
        except (bc.TamperVerificationError, ValueError, KeyError, json.JSONDecodeError) as exc:
            print(f"REFUSED_PRE_LOCK: {exc}", file=sys.stderr)
            sys.exit(2)

        lock_path = args.cache_root / "r58_objectron_lock/OBJECTRON_BLIND_EVAL_ATTEMPT_3_TRANSPORT_RESUMED_LOCK.json"
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            print(f"REFUSED: Resumed blind lock already exists ({lock_path})! Re-execution prohibited.", file=sys.stderr)
            sys.exit(3)
        with os.fdopen(fd, "w", encoding="utf-8") as lf:
            json.dump(dict(
                attempt="3_TRANSPORT_RESUMED_AFTER_STAGE2_TIMEOUT_ZERO_INFERENCE",
                acquired_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                attempt1_abort_receipt_sha256=bc.sha256_file(att1_receipt),
                attempt2_abort_receipt_sha256=bc.sha256_file(att2_receipt),
                go_audit_sha256=bc.sha256_file(args.go_audit_json),
                publish_receipt_sha256=bc.sha256_file(args.publish_receipt_json),
                preregistration_sha256=prereg_sha,
                manifest_sha256=manifest_sha,
                bundle_file_sha256=bundle_sha,
            ), lf, indent=2)

        # Stage-1 + Stage-2 streaming strictly on CPU/network (0 GPU VRAM held, 0.0 GPU-min)
        t_stream0 = time.monotonic()
        objs, gal, evl = stream_official_test_cohort(args, excluded, blind_cache)
        stream_s = round(time.monotonic() - t_stream0, 2)

        # Initialize CUDA strictly AFTER Stage-2 completes and bill full CUDA-active duration (incl. failure-path!)
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        t_cuda0 = time.monotonic()
        try:
            device = init_cuda_device()
            summ = evaluate_cohort_frozen("OBJECTRON-BLIND-EVAL", objs, gal, evl, consumed, args, device, out_dir)
        except BaseException as exc:
            cuda_fail_s = round(time.monotonic() - t_cuda0, 2)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "cuda_failure_billing_receipt.json").write_text(json.dumps(dict(
                cohort="OBJECTRON-BLIND-EVAL",
                status="CUDA_PHASE_FAILED_BILLED",
                failed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                stream_wall_s=stream_s,
                gpu_cuda_active_wall_s=cuda_fail_s,
                gpu_minutes_billed=round(cuda_fail_s / 60.0, 4),
                error=repr(exc),
            ), indent=2) + "\n", encoding="utf-8")
            raise
        cuda_total_s = round(time.monotonic() - t_cuda0, 2)
        cuda_total_min = round(cuda_total_s / 60.0, 4)

        receipt = dict(
            cohort="OBJECTRON-BLIND-EVAL",
            attempt="1/1_completed_via_attempt3_transport_resume",
            completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            stream_wall_s=stream_s,
            gpu_eval_wall_s=summ["wall_s"],
            gpu_cuda_active_wall_s=cuda_total_s,
            gpu_minutes=cuda_total_min,
            peak_vram_gib=summ["peak_vram_gib"],
            n_objects=len(objs),
            n_reused_attempt2_objects=sum(1 for o in objs if o.get("reused_from_attempt2_jpegs")),
            bundle_file_sha256=bundle_sha,
            manifest_sha256=manifest_sha,
            go_audit_sha256=bc.sha256_file(args.go_audit_json),
            publish_receipt_sha256=bc.sha256_file(args.publish_receipt_json),
            preregistration_sha256=prereg_sha,
            seq_ids_sha256=bc.sha256_bytes(bc.canonical_json_bytes([o["seq_id"] for o in objs])),
        )
        (out_dir / "run_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(f"[R59-BLIND] COMPLETE! N={len(objs)} | stream={stream_s}s | gpu_cuda={cuda_total_s}s ({cuda_total_min} GPU-min) | peak={summ['peak_vram_gib']} GiB", flush=True)


if __name__ == "__main__":
    main()
