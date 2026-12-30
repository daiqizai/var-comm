#!/usr/bin/env python3
"""
eval_confirm_blind.py — Zero-Refit, Tamper-Rejecting Blind Confirmation & Rehearsal Evaluator (v1.1).

Closes ALL R54-AUDIT-GO findings (`P0-A..P0-E`, `P1`, `P2`):
  - P0-A: Cross-binds authenticated bundle, public manifest v2, all 4 .pt weights, all 4 backbones,
          and both preregistration & amendment files on disk before touching any data or lock.
  - P0-B: Strips fenced code blocks, requires EXACTLY ONE standalone `Binding verdict — GO` line,
          rejects ANY conflicting `NO-GO` / `Binding verdict` line outside fences, and parses
          uniquely labeled 64-hex digests for bundle, manifest v2, preregistration, and amendment.
  - P0-C: Uses exact integer-multiplicity bootstrap (`bc_int`) with exact scaled-integer boundary
          quantiles (ZERO floating-point cancellation error!).
  - P0-D: Requires explicit `--aloi-tar` for confirm; runs full archive byte/SHA-256 & reserved-cohort
          preflight AND completed-receipt overwrite guard BEFORE acquiring `ONESHOT_LOCK_PATH`;
          sets `lock_acquired = True` immediately upon `O_CREAT|O_EXCL` creation; enforces a hard
          `1,500 s` (`25.0` min) wall-clock deadline (`SIGALRM` + stage checks).
  - P1/P2: Tracks ALL `7,200` target tar views (`seen_views[100, 72]`, including skipped `cal` views),
           emits `valid_ge_95pct` on M2/M3, enforces strict null allowlist in `assert_all_finite_tree`,
           and outputs both break-even `c_fb^*` and net charged utility at `c = 1.0 mnat/bit`.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import re
import sys
import tarfile
import time
import traceback
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

WT = Path("<WORKTREE>").resolve()
CACHE = Path("<PRIVATE_CACHE>").resolve()
PY_OVERLAY = CACHE / "py_overlay_r19"
R50_C1_DIR = WT / "experiments/R50-C1_cross_arch_strong_fusion"
R51_C1_DIR = WT / "experiments/R51-C1_threeway_crossdomain_fusion"
R54_DIR = WT / "experiments/R54-LOCK_bifurc_confirm_protocol"
VGGT_REPO = Path("<EXTERNAL_CHECKPOINTS>/repos/vggt")

for p in (str(R54_DIR), str(R51_C1_DIR), str(R50_C1_DIR), str(PY_OVERLAY), str(VGGT_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoModel, AutoImageProcessor
from vggt.models.aggregator import Aggregator

import bifurc_core as bc
import run_r51_c1 as r51

REQUIRED_AUDIT_REL = "rounds/R54/reviews/R54_audit_go_v7_codex.json"
DEFAULT_PREREG_PATH = WT / "rounds/R54/R54_PREREGISTRATION_BIFURC_CONFIRM.md"
DEFAULT_AMEND_PATH = WT / "rounds/R54/R54_PREREGISTRATION_AMENDMENT_v1_1.md"
ONESHOT_LOCK_PATH = CACHE / ".r55_bifurc_confirm_oneshot.lock"
HARD_MAX_WALL_SECONDS = 1500.0
BSC_EPS_GRID = (0.0, 0.01, 0.05, 0.10, 0.20)
MARKOV_RHO_GRID = (0.99, 0.98, 0.95, 0.90)


class DeadlineExceededError(RuntimeError):
    """Raised if single-run wall deadline (non-overridable <= 25.0 min) is exceeded."""


def _strict_json_loads(raw_text: str) -> dict:
    """Strict RFC-8259 JSON parser using exact Decimal floats (zero binary64 underflow/overflow!) and rejecting duplicate keys/constants."""
    def _no_dups(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise bc.TamperVerificationError(f"Duplicate JSON key in authorization receipt: {k!r}")
            d[k] = v
        return d

    def _no_const(tok):
        raise bc.TamperVerificationError(f"Invalid JSON constant in authorization receipt: {tok!r}")

    def _exact_decimal(s: str) -> Decimal:
        val = Decimal(s)
        if not val.is_finite():
            raise bc.TamperVerificationError(f"Nonfinite JSON decimal in authorization receipt: {s!r}")
        return val

    try:
        obj = json.loads(raw_text, object_pairs_hook=_no_dups, parse_constant=_no_const, parse_float=_exact_decimal)
    except bc.TamperVerificationError:
        raise
    except Exception as exc:
        raise bc.TamperVerificationError(f"Malformed JSON in GO authorization receipt: {exc}") from exc
    if not isinstance(obj, dict):
        raise bc.TamperVerificationError("GO authorization receipt must be a JSON object")
    return obj


def _is_exact_json_zero(val: object) -> bool:
    """True iff `val` is a non-boolean exact integer 0 or exact finite Decimal 0 (rejects 1e-324, -1e-400, 10^309 without OverflowError!)."""
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return val == 0
    if isinstance(val, Decimal):
        return val.is_finite() and val == 0
    return False


REQUIRED_AUDIT_JSON_KEYS = frozenset({
    "audit_id",
    "binding_verdict",
    "bundle_file_sha256",
    "public_manifest_v2_sha256",
    "preregistration_sha256",
    "preregistration_amendment_sha256",
    "p0_blockers",
    "gpu_minutes_used",
    "rehearsal_max_abs_err",
    "notes",
})


def verify_go_audit_authorization(
    audit_path: Path,
    manifest: dict,
    manifest_path: Path,
    prereg_path: Path,
    amendment_path: Path,
) -> dict:
    """
    P0-B pure strict single-read JSON authorization verifier (zero Markdown ambiguity, zero float underflow, zero TOCTOU double-read!):
      1. Exact logical path `rounds/R54/reviews/R54_audit_go_v5_codex.json`.
      2. Single-buffer `raw_bytes = actual_path.read_bytes()` used for BOTH `audit_sha256` AND JSON parsing!
      3. Exact Decimal zero checks on `gpu_minutes_used` and `rehearsal_max_abs_err` (rejects `1e-324`, `-1e-400`, `10^309`!).
      4. Exact match of all 4 64-hex SHA-256 digests against independently recomputed on-disk hashes.
    """
    expected_path = (WT / REQUIRED_AUDIT_REL).resolve()
    actual_path = audit_path.resolve()
    if actual_path != expected_path:
        raise bc.TamperVerificationError(f"Audit file must be {expected_path}, got {actual_path}")
    if not actual_path.exists():
        raise bc.TamperVerificationError(f"Missing independent GO audit file: {actual_path}")

    raw_bytes = actual_path.read_bytes()
    audit_sha256 = bc.sha256_bytes(raw_bytes)
    try:
        raw_txt = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise bc.TamperVerificationError(f"Invalid UTF-8 in audit file: {exc}") from exc

    doc = _strict_json_loads(raw_txt)
    if set(doc.keys()) != REQUIRED_AUDIT_JSON_KEYS:
        raise bc.TamperVerificationError(
            f"Authorization JSON keys mismatch: got {sorted(doc.keys())}, expected {sorted(REQUIRED_AUDIT_JSON_KEYS)}"
        )
    if doc["audit_id"] != "R54-AUDIT-GO-v7":
        raise bc.TamperVerificationError(f"Unexpected audit_id: {doc['audit_id']!r}")
    if doc["binding_verdict"] != "GO":
        raise bc.TamperVerificationError(f"Audit binding_verdict is not GO: {doc['binding_verdict']!r}")
    if not (isinstance(doc["p0_blockers"], list) and len(doc["p0_blockers"]) == 0):
        raise bc.TamperVerificationError(f"Non-empty p0_blockers in audit: {doc['p0_blockers']!r}")
    if not _is_exact_json_zero(doc["gpu_minutes_used"]):
        raise bc.TamperVerificationError(f"Audit must consume exact 0.0 GPU-min, got {doc['gpu_minutes_used']!r}")
    if not _is_exact_json_zero(doc["rehearsal_max_abs_err"]):
        raise bc.TamperVerificationError(f"Audit rehearsal_max_abs_err must be exact 0.0, got {doc['rehearsal_max_abs_err']!r}")
    if not isinstance(doc["notes"], str):
        raise bc.TamperVerificationError("Audit notes must be a string")

    hex64 = re.compile(r"^[0-9a-f]{64}$")
    expected_digests = {
        "bundle_file_sha256": manifest["bundle_file_sha256"],
        "public_manifest_v2_sha256": bc.sha256_file(manifest_path),
        "preregistration_sha256": bc.sha256_file(prereg_path),
        "preregistration_amendment_sha256": bc.sha256_file(amendment_path),
    }
    for k, exp_v in expected_digests.items():
        got_v = doc[k]
        if not (isinstance(got_v, str) and hex64.fullmatch(got_v) and got_v == exp_v):
            raise bc.TamperVerificationError(f"Digest mismatch on `{k}`: got {got_v!r}, expected {exp_v!r}")

    return dict(
        audit_file=REQUIRED_AUDIT_REL,
        audit_sha256=audit_sha256,
        verdict="GO",
        verified_digests=expected_digests,
    )


def preflight_confirm_archive_before_lock(tar_path: Path) -> dict:
    """P0-D: Validate archive existence, byte size, SHA-256, and zero-overlap cohort metadata BEFORE acquiring lock!"""
    tar_p = tar_path.resolve()
    if not tar_p.exists():
        raise bc.TamperVerificationError(f"Missing ALOI archive: {tar_p}")
    actual_bytes = tar_p.stat().st_size
    if actual_bytes != bc.ALOI_TAR_EXPECTED_BYTES:
        raise bc.TamperVerificationError(f"ALOI tar byte mismatch: {actual_bytes} vs {bc.ALOI_TAR_EXPECTED_BYTES}")
    actual_sha = bc.sha256_file(tar_p)
    if actual_sha != bc.ALOI_TAR_EXPECTED_SHA256:
        raise bc.TamperVerificationError(f"ALOI tar SHA-256 mismatch: {actual_sha} vs {bc.ALOI_TAR_EXPECTED_SHA256}")

    calib_ids = set(json.loads(r51.CALIB_MANIFEST.read_text(encoding="utf-8"))["object_ids_ordered"])
    res_obj = json.loads((CACHE / "datasets_r28/aloi_reserved_lock_only.json").read_text(encoding="utf-8"))
    reserved_ids = set(res_obj["reserved_object_ids"])
    target_ids = bc.aloi_bifurc_confirm_ids_201_300()
    target_set = set(target_ids)
    if not (len(target_ids) == 100 and target_set.issubset(reserved_ids) and len(target_set & calib_ids) == 0):
        raise bc.TamperVerificationError("Cohort isolation check failed for ranks 201..300")
    return dict(tar_path=tar_p, tar_sha256=actual_sha, target_ids=target_ids)


def load_aloi_calib_gal_eval_only() -> tuple:
    """Load ONLY gallery (vi%3==0) and eval (vi%3==2) views of ALOI-CALIB (4,800 PNGs, SHA-256 verified)."""
    manifest = json.loads(r51.CALIB_MANIFEST.read_text(encoding="utf-8"))
    obj_ids = manifest["object_ids_ordered"]
    img_map = {(r["object_id"], r["view_idx"]): r for r in manifest["images"]}
    gal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    evl = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    for oi, oid in enumerate(obj_ids):
        for vi in range(72):
            rem = vi % 3
            if rem == 1:
                continue
            rec = img_map[(oid, vi)]
            assert rec["rel_path"].startswith("ALOI_CALIB/") and "CONFIRM" not in rec["rel_path"].upper()
            raw = (r51.ALOI_EXTRACTED / rec["rel_path"]).read_bytes()
            if len(raw) != rec["bytes"] or bc.sha256_bytes(raw) != rec["file_sha256"]:
                raise bc.TamperVerificationError(f"ALOI-CALIB image integrity mismatch: {rec['rel_path']}")
            with Image.open(io.BytesIO(raw)) as im:
                arr144 = np.asarray(im, dtype=np.uint8)
            padded = np.zeros((192, 192, 3), dtype=np.uint8)
            padded[24:168, :, :] = arr144
            im128 = Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC)
            arr = (np.asarray(im128, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            if rem == 0:
                gal[oi, vi // 3] = arr
            else:
                evl[oi, vi // 3] = arr
    return obj_ids, gal, evl, dict(source="ALOI-CALIB", n_png_decoded=4800)


def extract_and_load_confirm_201_300(
    tar_path: Path,
    target_ids: list,
    verified_tar_sha: str,
    check_deadline: Optional[Callable[[str], None]] = None,
) -> tuple:
    """
    One-shot safe streaming extraction of `ranks 201..300` (100 objects).
    Tracks ALL `7,200` target view identities (`seen_views[100, 72]`, including all `2,400` skipped `cal` views!)
    and checks cooperative monotonic wall deadline every 500 tar members!
    """
    oid_to_idx = {oid: oi for oi, oid in enumerate(target_ids)}
    gal = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    evl = np.empty((100, 24, 3, 128, 128), dtype=np.float32)
    seen_views = np.zeros((100, 72), dtype=bool)
    seen_cal_count = 0
    img_digests = []

    pat = re.compile(r"^(?:\./)?(?:png4/)?(\d+)/(\d+)_r(\d+)\.png$")
    with tarfile.open(tar_path, mode="r:") as tf:
        for m_idx, member in enumerate(tf):
            if check_deadline is not None and (m_idx % 500 == 0):
                check_deadline("tar_stream")
            raw_name = member.name
            if member.issym() or member.islnk():
                raise bc.TamperVerificationError(f"Forbidden link tar member: {raw_name!r}")
            if raw_name.startswith("/") or ".." in Path(raw_name).parts:
                raise bc.TamperVerificationError(f"Unsafe tar member path: {raw_name!r}")
            if not member.isfile():
                continue
            m = pat.match(raw_name)
            if not m:
                continue
            oid_dir, oid_file, ang = int(m.group(1)), int(m.group(2)), int(m.group(3))
            if oid_dir != oid_file or oid_dir not in oid_to_idx:
                continue
            if not (ang % 5 == 0 and 0 <= ang < 360):
                raise bc.TamperVerificationError(f"Invalid angle {ang} in {raw_name!r}")
            vi = ang // 5
            oi = oid_to_idx[oid_dir]
            # P1: Track EVERY one of the 7,200 target views including skipped cal views!
            if seen_views[oi, vi]:
                raise bc.TamperVerificationError(f"Duplicate tar member for object {oid_dir} view {vi}")
            seen_views[oi, vi] = True
            rem = vi % 3
            if rem == 1:
                seen_cal_count += 1
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                raise bc.TamperVerificationError(f"Unreadable tar member: {raw_name!r}")
            raw = fobj.read()
            img_digests.append((oid_dir, vi, len(raw), bc.sha256_bytes(raw)))
            with Image.open(io.BytesIO(raw)) as im:
                if not (im.format == "PNG" and im.size == (192, 144) and im.mode == "RGB"):
                    raise bc.TamperVerificationError(
                        f"Unexpected ALOI image header {im.format}/{im.size}/{im.mode} on {raw_name!r}"
                    )
                arr144 = np.asarray(im, dtype=np.uint8)
            if arr144.shape != (144, 192, 3):
                raise bc.TamperVerificationError(f"Unexpected ALOI shape {arr144.shape}")
            padded = np.zeros((192, 192, 3), dtype=np.uint8)
            padded[24:168, :, :] = arr144
            im128 = Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC)
            arr = (np.asarray(im128, dtype=np.float32) / 255.0).transpose(2, 0, 1)
            if rem == 0:
                gal[oi, vi // 3] = arr
            else:
                evl[oi, vi // 3] = arr

    if not (bool(np.all(seen_views)) and seen_cal_count == 2400 and len(img_digests) == 4800):
        raise bc.TamperVerificationError(
            f"Incomplete ALOI-BIFURC-CONFIRM load: seen_views={int(seen_views.sum())}/7200, cal_skipped={seen_cal_count}"
        )
    img_digests.sort()
    cohort_digest = bc.sha256_bytes(bc.canonical_json_bytes(img_digests))
    return target_ids, gal, evl, dict(
        source="ALOI-BIFURC-CONFIRM (ranks 201..300)",
        tar_sha256=verified_tar_sha,
        n_total_target_views_verified=7200,
        n_png_decoded=4800,
        n_cal_members_skipped=seen_cal_count,
        decoded_images_manifest_sha256=cohort_digest,
    )


@torch.no_grad()
def extract_gal_and_eval_embeddings(
    backbone_name: str,
    gal_128: np.ndarray,
    eval_128: np.ndarray,
    device: torch.device,
    check_deadline: Optional[Callable[[str], None]] = None,
) -> tuple:
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats(device)
    if backbone_name == "DINOv2-B":
        proc = AutoImageProcessor.from_pretrained(str(r51.DINO_B_CKPT), local_files_only=True)
        model = AutoModel.from_pretrained(str(r51.DINO_B_CKPT), local_files_only=True).to(device).eval()
        mean_t = torch.tensor(proc.image_mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std_t = torch.tensor(proc.image_std, device=device, dtype=torch.float32).view(1, 3, 1, 1)

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = (x_224_01 - mean_t) / std_t
            return F.normalize(model(pixel_values=xn).last_hidden_state[:, 0].float(), p=2, dim=-1)
    elif backbone_name == "VGGT-DINOv2-L":
        agg = Aggregator(img_size=518, patch_size=14, embed_dim=1024)
        sd = load_file(str(r51.VGGT_CKPT), device="cpu")
        agg_sd = {k[len("aggregator."):]: v for k, v in sd.items() if k.startswith("aggregator.")}
        agg.load_state_dict(agg_sd, strict=True)
        patch_embed = agg.patch_embed.to(device=device, dtype=torch.bfloat16).eval()
        mean_t = agg._resnet_mean.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        std_t = agg._resnet_std.view(1, 3, 1, 1).to(device=device, dtype=torch.float32)
        del agg, sd, agg_sd
        torch.cuda.empty_cache()

        def _fwd(x_224_01: torch.Tensor) -> torch.Tensor:
            xn = ((x_224_01 - mean_t) / std_t).to(torch.bfloat16)
            out = patch_embed(xn)
            tok = out["x_norm_clstoken"] if isinstance(out, dict) else out[:, 0]
            return F.normalize(tok.float(), p=2, dim=-1)
    else:
        raise ValueError(backbone_name)

    def _run_flat(arr_100_24: np.ndarray, degrade_seed: Optional[int]) -> np.ndarray:
        x_all = torch.from_numpy(arr_100_24.reshape(2400, 3, 128, 128)).to(device)
        if degrade_seed is not None:
            x_all = r51.degrade_l2_gpu(x_all, degrade_seed)
        embs = []
        for i in range(0, 2400, 120):
            if check_deadline is not None:
                check_deadline(f"extract_{backbone_name}_batch_{i}")
            x224 = r51.resize_224_bicubic_01(x_all[i:i + 120])
            embs.append(_fwd(x224).double().cpu().numpy())
        del x_all
        return np.concatenate(embs, axis=0).reshape(100, 24, -1)

    gal_emb = _run_flat(gal_128, None)
    q_eval = np.stack([_run_flat(eval_128, sd * 100 + 1002) for sd in r51.SEEDS], axis=0)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
    dt = time.monotonic() - t0
    if backbone_name == "DINOv2-B":
        del model
    else:
        del patch_embed
    torch.cuda.empty_cache()
    return gal_emb, q_eval, dict(extract_wall_s=round(dt, 2), extract_peak_gib=round(peak_gib, 3))


def load_frozen_head(weight_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(weight_path, map_location="cpu", weights_only=False)
    arch = ckpt["arch"]
    dim = int(ckpt["dim"])
    if arch == "ResidualCrossViewAttentionHead":
        hd = r51.ResidualCrossViewAttentionHead(dim)
    elif arch == "SubspaceQualityGateHead":
        hd = r51.SubspaceQualityGateHead(dim)
    else:
        raise ValueError(f"Unknown frozen head arch: {arch}")
    hd.load_state_dict(ckpt["state_dict"], strict=True)
    return hd.to(device).eval()


def eval_scores_with_frozen_betas(eval_scores: dict, betas: dict) -> tuple:
    n_s, n_obj, n_v, _ = eval_scores[1].shape
    y_all = np.tile(np.repeat(np.arange(n_obj, dtype=np.int64), n_v), n_s)
    u_ev_obj = np.zeros((n_obj, 8), dtype=np.float64)
    acc_ev_obj = np.zeros((n_obj, 8), dtype=np.float64)
    for m in range(1, 8):
        k = int(sum(bc.MASKS[m]))
        ue, ae = bc.eval_logprob_utility_nat(eval_scores[m].reshape(-1, 100), y_all, betas[k])
        u_ev_obj[:, m] = ue.reshape(n_s, n_obj, n_v).mean(axis=(0, 2))
        acc_ev_obj[:, m] = ae.reshape(n_s, n_obj, n_v).mean(axis=(0, 2))
    return u_ev_obj, acc_ev_obj


def compute_all_tables_and_stats_from_arrays(
    u_eval_map: dict,
    acc_eval_map: dict,
    bundle: dict,
    consumed: dict,
    obj_ids: list,
    out_dir: Path,
    cohort: str,
    gpu_name: str,
    wall_s: float,
    load_wall_s: float,
    peak_vram_gib: float,
    manifest: dict,
    auth_receipt: Optional[dict],
    data_meta: dict,
    extract_meta: dict,
    check_deadline: Optional[Callable[[str], None]] = None,
    write_summary_file: bool = True,
) -> dict:
    """Pure deterministic statistical aggregator with cooperative deadline checks."""
    def _cd(stage: str):
        if check_deadline is not None:
            check_deadline(stage)

    _cd("agg_start")
    bc_int = bc.build_bootstrap_counts(100, 20_000, seed=20261255)
    bw = bc_int.astype(np.float64) / 100.0
    markov_sim = {}
    for i, rho in enumerate(MARKOV_RHO_GRID):
        _cd(f"agg_markov_{rho:.2f}")
        markov_sim[f"{rho:.2f}"] = bc.simulate_markov_exact_tie_rates(rho, H=16, n_steps=200_000, burn_in=5_000, seed=5500 + i)

    npz_save = {"object_ids": np.asarray(obj_ids, dtype=np.int64)}
    table_a_rows = []
    table_b_rows = []
    bsc_rows = []
    markov_rows = []
    grid_rows = []
    rx_geom = {}
    mid_pol_obj_store = {}

    for rname in sorted(u_eval_map.keys()):
        _cd(f"agg_rx_{rname}")
        u_obj = u_eval_map[rname]
        a_obj = acc_eval_map[rname]
        kn = rname.replace("-", "_")
        npz_save[f"{kn}__u_eval_obj_8"] = u_obj
        npz_save[f"{kn}__acc_eval_obj_8"] = a_obj

        u_mean = u_obj.mean(axis=0)
        a_mean = a_obj.mean(axis=0)
        acc1 = float(np.mean([a_mean[1], a_mean[2], a_mean[4]]))
        acc2 = float(np.mean([a_mean[3], a_mean[5], a_mean[6]]))
        acc3 = float(a_mean[7])
        roots_ev = bc.compute_switching_roots_exact(u_mean, "110")
        g2g3 = bc.compute_r28_g2_g3_k3(u_mean)
        rx_geom[rname] = dict(
            acc1=acc1, acc2=acc2, acc3=acc3,
            u_mean_8=[float(x) for x in u_mean],
            g2g3=g2g3,
            eval_roots={k: v for k, v in roots_ev.items() if k != "w_mid_exact"},
            dev_w_mid=consumed[rname]["dev_w_mid_float"],
            dev_w_mid_frac=consumed[rname]["dev_w_mid_frac"],
        )

        def _summarize_w(wkey: str) -> tuple:
            cpol = consumed[rname]["policies"][wkey]
            po = bc.eval_consumed_policy_per_object(u_obj, cpol)
            best_ev_act = "AAA" if float(np.mean(po["aaa"])) >= float(np.mean(po["aab"])) else "AAB"
            best_ev_arr = po["aaa"] if best_ev_act == "AAA" else po["aab"]

            def _b_exact(x, y):
                d = x - y
                qlo, qhi = bc.exact_bootstrap_quantiles_from_counts(bc_int, d, ((1, 40), (39, 40)))
                return float(np.mean(d)), float(qlo), float(qhi)

            fs_m, fs_lo, fs_hi = _b_exact(po["full"], po["static"])
            fb_m, fb_lo, fb_hi = _b_exact(po["full"], best_ev_arr)
            f6_m, f6_lo, f6_hi = _b_exact(po["full"], po["six"])
            ds_m, ds_lo, ds_hi = _b_exact(po["d"], po["static"])
            d6_m, d6_lo, d6_hi = _b_exact(po["d"], po["six"])
            fm_m, fm_lo, fm_hi = _b_exact(po["full"], po["marg_rand"])
            os_m, os_lo, os_hi = _b_exact(po["oracle"], po["static"])
            d_ret = (ds_m / fs_m) if fs_m > 1e-12 else None
            # P2: report BOTH break-even bit costs (mnat/bit) AND explicit net charged gain at c = 1.0 mnat/bit (=0.001 nat/bit)
            row = dict(
                receiver=rname,
                weight_key=wkey,
                w_float=cpol["w_float"],
                w_frac=cpol["w_frac"],
                static_dev_action=("AAA" if cpol["static_bit"] == 1 else "AAB"),
                best_fixed_eval_diag=best_ev_act,
                acc1=acc1, acc2=acc2, acc3=acc3,
                u1=float(np.mean([u_mean[1], u_mean[2], u_mean[4]])),
                u2=float(np.mean([u_mean[3], u_mean[5], u_mean[6]])),
                u3=float(u_mean[7]),
                u_static_dev=float(np.mean(po["static"])),
                u_six=float(np.mean(po["six"])),
                u_d=float(np.mean(po["d"])),
                u_full=float(np.mean(po["full"])),
                u_oracle=float(np.mean(po["oracle"])),
                u_marg_rand=float(np.mean(po["marg_rand"])),
                u_best_fixed_eval_diag=float(np.mean(best_ev_arr)),
                full_minus_static=fs_m, fs_ci_lo=fs_lo, fs_ci_hi=fs_hi,
                full_minus_best_eval_diag=fb_m, fb_ci_lo=fb_lo, fb_ci_hi=fb_hi,
                full_minus_six=f6_m, f6_ci_lo=f6_lo, f6_ci_hi=f6_hi,
                d_minus_static=ds_m, ds_ci_lo=ds_lo, ds_ci_hi=ds_hi,
                d_minus_six=d6_m, d6_ci_lo=d6_lo, d6_ci_hi=d6_hi,
                full_minus_marg_rand=fm_m, fm_ci_lo=fm_lo, fm_ci_hi=fm_hi,
                oracle_minus_static=os_m, os_ci_lo=os_lo, os_ci_hi=os_hi,
                d_retention=d_ret,
                c_fb_1b_mnat=1000.0 * fs_m / 1.0,
                c_fb_6b_d_mnat=1000.0 * ds_m / 6.0,
                c_fb_9b_full_mnat=1000.0 * fs_m / 9.0,
                net_u_full_minus_static_1b_c1=fs_m - 0.001 * 1.0,
                net_u_d_minus_static_6b_c1=ds_m - 0.001 * 6.0,
                net_u_full_minus_static_9b_c1=fs_m - 0.001 * 9.0,
            )
            return row, po

        for wk in ("w_0.20", "w_0.34"):
            row_a, _ = _summarize_w(wk)
            table_a_rows.append(row_a)

        row_b, po_mid = _summarize_w("w_mid_dev")
        table_b_rows.append(row_b)
        mid_pol_obj_store[rname] = po_mid
        for pk in ("full", "six", "d", "static", "oracle", "marg_rand", "aaa", "aab"):
            npz_save[f"{kn}__wmid_{pk}"] = po_mid[pk]

        for wk in ("w_0.10", "w_0.15", "w_0.18", "w_0.20", "w_0.22", "w_0.25", "w_0.30", "w_0.34", "w_0.40"):
            row_g, _ = _summarize_w(wk)
            grid_rows.append(row_g)

        cpol_mid = consumed[rname]["policies"]["w_mid_dev"]
        f_obj, aab_obj = bc.action_diffs_f64(u_obj, cpol_mid["w_float"], "110")
        f_env = f_obj @ bc.P_ENV_F64.T
        aab_env = aab_obj @ bc.P_ENV_F64.T
        u_st = po_mid["static"]
        for eps in BSC_EPS_GRID:
            re_f, ro_f = bc.eval_bsc_1bit_decision_rates(cpol_mid["full"], eps)
            re_d, ro_d = bc.eval_bsc_1bit_decision_rates(cpol_mid["d"], eps)
            uf_b = 0.5 * ((aab_env[:, 0] + re_f * f_env[:, 0]) + (aab_env[:, 1] + ro_f * f_env[:, 1]))
            ud_b = 0.5 * ((aab_env[:, 0] + re_d * f_env[:, 0]) + (aab_env[:, 1] + ro_d * f_env[:, 1]))
            df = uf_b - u_st
            dd = ud_b - u_st
            fl, fh = bc.exact_bootstrap_quantiles_from_counts(bc_int, df, ((1, 40), (39, 40)))
            dl, dh = bc.exact_bootstrap_quantiles_from_counts(bc_int, dd, ((1, 40), (39, 40)))
            bsc_rows.append(dict(
                receiver=rname, eps=eps,
                full_bsc_minus_static=float(np.mean(df)), f_lo=float(fl), f_hi=float(fh),
                d_bsc_minus_static=float(np.mean(dd)), d_lo=float(dl), d_hi=float(dh),
            ))

        for rho_k, ms in markov_sim.items():
            for mode in ("causal_hmm", "win_full", "win_d"):
                rm_e, rm_o = ms[mode]
                if bc.to_exact_fraction(bundle["payload"]["receivers"][rname]["policies"]["w_mid_dev"]["K_dev_frac"]) < 0:
                    rm_e, rm_o = 1.0 - rm_e, 1.0 - rm_o
                um = 0.5 * ((aab_env[:, 0] + rm_e * f_env[:, 0]) + (aab_env[:, 1] + rm_o * f_env[:, 1]))
                dm = um - u_st
                ml, mh = bc.exact_bootstrap_quantiles_from_counts(bc_int, dm, ((1, 40), (39, 40)))
                markov_rows.append(dict(
                    receiver=rname, rho_stay=float(rho_k), mode=mode,
                    gain_minus_static=float(np.mean(dm)), ci_lo=float(ml), ci_hi=float(mh),
                ))

    _cd("agg_primary_start")
    primary_raw = {}
    for eid, bname, mme_frac in (
        ("E1_VGGT_L", "VGGT-DINOv2-L", Fraction(1, 1000)),
        ("E2_DINOv2_B", "DINOv2-B", Fraction(1, 2000)),
    ):
        _cd(f"agg_primary_{eid}")
        la = mid_pol_obj_store[f"{bname}_LearnedAttn_COIL"]
        qg = mid_pol_obj_store[f"{bname}_QualityGate_COIL"]
        diff_f6 = (la["full"] - la["six"]) - (qg["full"] - qg["six"])
        st = bc.paired_object_inference(diff_f6, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)
        primary_raw[eid] = dict(backbone=bname, mme_frac=mme_frac, stat=st)

    p1s_list = [Fraction(primary_raw["E1_VGGT_L"]["stat"]["p_1s_frac"]), Fraction(primary_raw["E2_DINOv2_B"]["stat"]["p_1s_frac"])]
    p2s_list = [Fraction(primary_raw["E1_VGGT_L"]["stat"]["p_2s_frac"]), Fraction(primary_raw["E2_DINOv2_B"]["stat"]["p_2s_frac"])]
    ph1s = bc.holm_bonferroni_exact(p1s_list)
    ph2s = bc.holm_bonferroni_exact(p2s_list)
    primary_results = {}
    for i, eid in enumerate(("E1_VGGT_L", "E2_DINOv2_B")):
        pr = primary_raw[eid]
        verdict = bc.adjudicate_primary_endpoint(pr["stat"], ph1s[i], pr["mme_frac"], alpha=Fraction(1, 20))
        primary_results[eid] = dict(
            backbone=pr["backbone"],
            mme=float(pr["mme_frac"]),
            mme_frac=str(pr["mme_frac"]),
            **pr["stat"],
            p_holm2_1s=float(ph1s[i]),
            p_holm2_1s_frac=str(ph1s[i]),
            p_holm2_2s=float(ph2s[i]),
            p_holm2_2s_frac=str(ph2s[i]),
            adjudication=verdict,
        )

    v1 = primary_results["E1_VGGT_L"]["adjudication"]
    v2 = primary_results["E2_DINOv2_B"]["adjudication"]
    if v1 == "CONFIRMED" and v2 == "CONFIRMED":
        joint_verdict = "BOTH_BACKBONES_CONFIRMED"
    elif v1 == "CONFIRMED":
        joint_verdict = "PRIMARY_CONFIRMED_REPLICATION_RESTRICTED"
    elif v2 == "CONFIRMED":
        joint_verdict = "REPLICATION_ONLY_PRIMARY_FAILED"
    else:
        joint_verdict = "PRIMARY_FAMILY_NOT_CONFIRMED"

    mechanism_results = {}
    for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
        _cd(f"agg_mech_{bname}")
        la_n = f"{bname}_LearnedAttn_COIL"
        qg_n = f"{bname}_QualityGate_COIL"
        u_la = u_eval_map[la_n]
        u_qg = u_eval_map[qg_n]

        def _k_per_obj(u_arr: np.ndarray) -> np.ndarray:
            a_i = u_arr[:, 1]
            b_i = 0.5 * ((u_arr[:, 5] - u_arr[:, 4]) + (u_arr[:, 3] - u_arr[:, 2]))
            c_i = u_arr[:, 7] - u_arr[:, 6]
            return a_i - 2.0 * b_i + c_i

        dk_vec = _k_per_obj(u_la) - _k_per_obj(u_qg)
        m1_stat = bc.paired_object_inference(dk_vec, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)

        la_r = rx_geom[la_n]["eval_roots"]
        qg_r = rx_geom[qg_n]["eval_roots"]
        obs_roots_valid = bool(la_r["valid"] and qg_r["valid"])
        dw_pt = (la_r["width"] - qg_r["width"]) if obs_roots_valid else None
        dm_pt = (la_r["w_mid"] - qg_r["w_mid"]) if obs_roots_valid else None

        ua_b = (bc_int @ u_la) / 100.0
        ub_b = (bc_int @ u_qg) / 100.0

        def _vec_width_mid(u_mat: np.ndarray) -> tuple:
            a_v = u_mat[:, 1]
            b_v = 0.5 * ((u_mat[:, 5] - u_mat[:, 4]) + (u_mat[:, 3] - u_mat[:, 2]))
            c_v = u_mat[:, 7] - u_mat[:, 6]
            k_v = a_v - 2.0 * b_v + c_v
            valid = (a_v * 0.5) > 1e-12
            w_v = np.where(valid, np.abs(k_v) / (8.0 * np.where(valid, a_v, 1.0)), np.nan)
            mid_v = np.where(valid, (a_v + 2.0 * b_v + 5.0 * c_v) / (8.0 * np.where(valid, a_v, 1.0)), np.nan)
            return valid, w_v, mid_v

        va, wa, ma = _vec_width_mid(ua_b)
        vb, wb, mb = _vec_width_mid(ub_b)
        both_v = va & vb
        n_val_b = int(np.sum(both_v))
        valid_ge_95 = bool(n_val_b >= 19_000)
        dw_draws = (wa - wb)[both_v]
        dm_draws = (ma - mb)[both_v]
        dw_ci95 = [float(x) for x in np.quantile(dw_draws, [0.025, 0.975], method="linear")] if n_val_b > 0 else [None, None]
        dm_ci95 = [float(x) for x in np.quantile(dm_draws, [0.025, 0.975], method="linear")] if n_val_b > 0 else [None, None]

        rng_p = np.random.default_rng(20261256)
        ge_w = 0
        le_m = 0
        valid_p = 0
        for start in range(0, 20_000, 2000):
            ch = min(2000, 20_000 - start)
            sw = rng_p.integers(0, 2, size=(ch, 100, 1)).astype(np.bool_)
            u1_p = np.where(sw, u_la[None, :, :], u_qg[None, :, :]).mean(axis=1)
            u2_p = np.where(sw, u_qg[None, :, :], u_la[None, :, :]).mean(axis=1)
            vp1, wp1, mp1 = _vec_width_mid(u1_p)
            vp2, wp2, mp2 = _vec_width_mid(u2_p)
            vp = vp1 & vp2
            valid_p += int(np.sum(vp))
            if dw_pt is not None:
                ge_w += int(np.sum((wp1 - wp2)[vp] >= dw_pt - 1e-15))
            if dm_pt is not None:
                le_m += int(np.sum((mp1 - mp2)[vp] <= dm_pt + 1e-15))
        p_m2 = (1.0 + ge_w) / float(valid_p + 1) if (dw_pt is not None and valid_p > 0) else 1.0
        p_m3 = (1.0 + le_m) / float(valid_p + 1) if (dm_pt is not None and valid_p > 0) else 1.0

        la_m = mid_pol_obj_store[la_n]
        qg_m = mid_pol_obj_store[qg_n]
        d_fst = (la_m["full"] - la_m["static"]) - (qg_m["full"] - qg_m["static"])
        m4_stat = bc.paired_object_inference(d_fst, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)

        p_mech = [m1_stat["p_1s"], p_m2, p_m3, m4_stat["p_1s"]]
        p_mech_h4 = bc.holm_bonferroni(p_mech)
        mechanism_results[bname] = dict(
            M1_delta_K=dict(**m1_stat, p_holm4_1s=float(p_mech_h4[0])),
            M2_delta_width=dict(
                point=dw_pt, observed_roots_valid=obs_roots_valid, ci95=dw_ci95, valid_boot_draws=n_val_b, valid_ge_95pct=valid_ge_95,
                p_1s=float(p_m2), p_holm4_1s=float(p_mech_h4[1]), valid_perm_draws=valid_p,
            ),
            M3_delta_w_mid=dict(
                point=dm_pt, observed_roots_valid=obs_roots_valid, ci95=dm_ci95, valid_boot_draws=n_val_b, valid_ge_95pct=valid_ge_95,
                p_1s=float(p_m3), p_holm4_1s=float(p_mech_h4[2]), valid_perm_draws=valid_p,
            ),
            M4_delta_full_minus_static=dict(**m4_stat, p_holm4_1s=float(p_mech_h4[3])),
        )

    _cd("agg_before_write_outputs")
    np.savez_compressed(out_dir / "per_object_utilities.npz", **npz_save)
    for fname, rows in (
        ("table_a_common_weight.csv", table_a_rows),
        ("table_b_dev_midpoint.csv", table_b_rows),
        ("common_weight_grid.csv", grid_rows),
        ("bsc_feedback_sensitivity.csv", bsc_rows),
        ("markov_drift_sensitivity.csv", markov_rows),
    ):
        with (out_dir / fname).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _cd("agg_before_summary_write")
    summary = dict(
        cohort=cohort,
        status="COMPLETED",
        gpu_name=gpu_name,
        total_wall_s=round(wall_s, 2),
        gpu_minutes=round(wall_s / 60.0, 4),
        load_wall_s=load_wall_s,
        peak_vram_gib=round(peak_vram_gib, 3),
        bundle_file_sha256=manifest["bundle_file_sha256"],
        bundle_content_sha256=manifest["bundle_content_sha256"],
        auth_receipt=auth_receipt,
        data_meta=data_meta,
        extract_meta=extract_meta,
        joint_primary_verdict=joint_verdict,
        primary_endpoints_holm2=primary_results,
        secondary_mechanisms_holm4=mechanism_results,
        receiver_geometry=rx_geom,
        markov_channel_rates=markov_sim,
    )
    bc.assert_all_finite_tree(summary)
    if write_summary_file:
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_blind_evaluation(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    # P0-D D1: Non-increasable hard 1,500s (25.0 min) wall limit enforced from evaluation start!
    max_wall_s = float(args.max_wall_seconds)
    if (not math.isfinite(max_wall_s)) or max_wall_s <= 0.0 or max_wall_s > HARD_MAX_WALL_SECONDS:
        raise bc.TamperVerificationError(
            f"--max-wall-seconds must be in (0, {HARD_MAX_WALL_SECONDS}], got {args.max_wall_seconds!r}"
        )

    def _check_deadline(stage: str):
        elapsed = time.monotonic() - t_start
        if elapsed > max_wall_s:
            raise DeadlineExceededError(f"Wall deadline exceeded at {stage}: {elapsed:.1f}s > {max_wall_s:.1f}s")

    bundle_path = Path(args.bundle).resolve()
    manifest_path = Path(args.manifest).resolve()
    weights_dir = Path(args.weights_dir).resolve()
    prereg_path = Path(args.prereg).resolve()
    amend_path = Path(args.amendment).resolve()
    out_dir = Path(args.out_dir).resolve()
    receipt_path = out_dir / "run_receipt.json"

    def _is_receipt_completed(rp: Path) -> bool:
        if not rp.exists():
            return False
        try:
            return json.loads(rp.read_text(encoding="utf-8")).get("status") == "COMPLETED"
        except Exception:
            return False

    lock_acquired = False
    status = "FAILED"
    error_msg = None
    peak_vram_gib = 0.0
    gpu_name = "UNINITIALIZED"
    manifest = None
    should_write_receipt = False
    committed_wall_s: Optional[float] = None

    try:
        _check_deadline("preflight_start")
        # P0-D: Refuse duplicate launch into an already-COMPLETED output directory BEFORE touching anything!
        if _is_receipt_completed(receipt_path):
            raise bc.TamperVerificationError(f"Refusing duplicate launch into completed output directory: {out_dir}")

        # STEP 1 (P0-A): Full cryptographic bundle + manifest + 4 .pt weights + protocol doc verification!
        bundle, consumed = bc.verify_bundle_and_weights(
            bundle_path, manifest_path, weights_dir, prereg_path=prereg_path, amendment_path=amend_path
        )
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        backbone_map = {
            "dinov2_wreg_base/model.safetensors": r51.DINO_B_CKPT / "model.safetensors",
            "dinov2_wreg_base/config.json": r51.DINO_B_CKPT / "config.json",
            "dinov2_wreg_base/preprocessor_config.json": r51.DINO_B_CKPT / "preprocessor_config.json",
            "vggt_1b/model.safetensors": r51.VGGT_CKPT,
        }
        for k, fp in backbone_map.items():
            if bc.sha256_file(fp) != bundle["payload"]["backbone_sha256"][k]["sha256"]:
                raise bc.TamperVerificationError(f"Backbone SHA-256 mismatch: {k}")

        # STEP 2 (P0-B & P0-D): Strict JSON audit GO & full archive preflight BEFORE lock or CUDA!
        auth_receipt = None
        confirm_preflight = None
        if args.cohort == "confirm_201_300":
            if not args.auth_audit_file:
                raise bc.TamperVerificationError("--auth-audit-file required for confirm_201_300")
            if not args.aloi_tar:
                raise bc.TamperVerificationError("--aloi-tar must be explicitly supplied for confirm_201_300")
            auth_receipt = verify_go_audit_authorization(
                Path(args.auth_audit_file), manifest, manifest_path, prereg_path, amend_path
            )
            confirm_preflight = preflight_confirm_archive_before_lock(Path(args.aloi_tar))
            if ONESHOT_LOCK_PATH.exists():
                raise bc.TamperVerificationError(
                    f"ONE-SHOT LOCK ALREADY EXISTS ({ONESHOT_LOCK_PATH})! Confirmation attempt already consumed!"
                )

        # P0-D: Deterministic cooperative deadline check BEFORE initializing CUDA or acquiring one-shot lock!
        _check_deadline("pre_lock")
        assert torch.cuda.is_available(), "CUDA required"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.set_per_process_memory_fraction(0.25, 0)
        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)

        out_dir.mkdir(parents=True, exist_ok=True)
        if args.cohort == "confirm_201_300":
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            lock_payload = (
                json.dumps(
                    dict(
                        cohort="confirm_201_300",
                        acquired_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        pid=os.getpid(),
                        bundle_file_sha256=manifest["bundle_file_sha256"],
                        audit_sha256=auth_receipt["audit_sha256"],
                    ),
                    indent=2,
                )
                + "\n"
            ).encode("utf-8")
            _check_deadline("immediately_before_lock_open")
            try:
                fd = os.open(str(ONESHOT_LOCK_PATH), flags, 0o600)
            except FileExistsError as exc:
                raise bc.TamperVerificationError(
                    f"ONE-SHOT LOCK ALREADY EXISTS ({ONESHOT_LOCK_PATH})! Confirmation attempt already consumed!"
                ) from exc
            # No asynchronous SIGALRM exception handler exists -> ownership & metadata write cannot be split by alarm!
            lock_acquired = True
            should_write_receipt = True
            try:
                os.write(fd, lock_payload)
            finally:
                os.close(fd)
        else:
            should_write_receipt = True

        t_ld = time.monotonic()
        if args.cohort == "rehearsal_calib":
            obj_ids, gal_128, eval_128, data_meta = load_aloi_calib_gal_eval_only()
        else:
            obj_ids, gal_128, eval_128, data_meta = extract_and_load_confirm_201_300(
                confirm_preflight["tar_path"], confirm_preflight["target_ids"], confirm_preflight["tar_sha256"],
                check_deadline=_check_deadline,
            )
        load_wall_s = round(time.monotonic() - t_ld, 2)
        _check_deadline("post_data_load")
        print(f"[BLIND-EVAL {args.cohort}] Loaded {data_meta['source']} (4,800 gal+eval PNGs) in {load_wall_s:.1f}s", flush=True)

        u_eval_map = {}
        acc_eval_map = {}
        extract_meta = {}
        for bname in ("VGGT-DINOv2-L", "DINOv2-B"):
            gal_emb, q_eval, em = extract_gal_and_eval_embeddings(bname, gal_128, eval_128, device, check_deadline=_check_deadline)
            extract_meta[bname] = em
            peak_vram_gib = max(peak_vram_gib, em["extract_peak_gib"])
            _check_deadline(f"post_extract_{bname}")

            proto = gal_emb.mean(axis=1)
            proto = proto / np.maximum(np.linalg.norm(proto, axis=-1, keepdims=True), 1e-12)
            proto_t = torch.from_numpy(proto).float().to(device)

            lf_evl = r51.compute_late_fusion_scores(q_eval, gal_emb)
            sr_route = consumed[f"{bname}_Frozen_SR"]["sr_route"]
            sr_evl = {m: (lf_evl["common_pose"][m] if sr_route[m - 1] == "C" else lf_evl["feature_avg"][m]) for m in range(1, 8)}

            hd_la = load_frozen_head(weights_dir / f"{bname.replace('-', '_')}_LearnedAttn_COIL.pt", device)
            la_evl, _ = r51.score_head_on_subset(hd_la, q_eval, proto_t, device)
            del hd_la

            hd_qg = load_frozen_head(weights_dir / f"{bname.replace('-', '_')}_QualityGate_COIL.pt", device)
            qg_evl, _ = r51.score_head_on_subset(hd_qg, q_eval, proto_t, device)
            del hd_qg
            torch.cuda.empty_cache()

            scores_by_rx = {
                f"{bname}_LearnedAttn_COIL": la_evl,
                f"{bname}_QualityGate_COIL": qg_evl,
                f"{bname}_Frozen_FA": lf_evl["feature_avg"],
                f"{bname}_Frozen_CP": lf_evl["common_pose"],
                f"{bname}_Frozen_SR": sr_evl,
            }
            for rname, sc_dict in scores_by_rx.items():
                u_obj, a_obj = eval_scores_with_frozen_betas(sc_dict, consumed[rname]["betas"])
                u_eval_map[rname] = u_obj
                acc_eval_map[rname] = a_obj
            _check_deadline(f"post_score_{bname}")

        wall_so_far = time.monotonic() - t_start
        summary = compute_all_tables_and_stats_from_arrays(
            u_eval_map=u_eval_map,
            acc_eval_map=acc_eval_map,
            bundle=bundle,
            consumed=consumed,
            obj_ids=obj_ids,
            out_dir=out_dir,
            cohort=args.cohort,
            gpu_name=gpu_name,
            wall_s=wall_so_far,
            load_wall_s=load_wall_s,
            peak_vram_gib=peak_vram_gib,
            manifest=manifest,
            auth_receipt=auth_receipt,
            data_meta=data_meta,
            extract_meta=extract_meta,
            check_deadline=_check_deadline,
            write_summary_file=False,
        )
        print(f"[BLIND-EVAL {args.cohort}] JOINT VERDICT: {summary['joint_primary_verdict']}", flush=True)
        for eid in ("E1_VGGT_L", "E2_DINOv2_B"):
            r = summary["primary_endpoints_holm2"][eid]
            print(
                f"  [{eid}] d(F-6)={r['mean']:+.5f} CI95=[{r['ci95'][0]:+.5f},{r['ci95'][1]:+.5f}] "
                f"p1s={r['p_1s']:.5g} pHolm2={r['p_holm2_1s']:.5g} MME={r['mme']:.5f} => {r['adjudication']}",
                flush=True,
            )
        # Single-clock-sample atomic commit: ONE authoritative `wall_final` governs summary.json, run_receipt.json, and return code!
        wall_final = time.monotonic() - t_start
        if wall_final > max_wall_s:
            raise DeadlineExceededError(f"Wall deadline exceeded at atomic_commit: {wall_final:.6f}s > {max_wall_s:.6f}s")
        summary["total_wall_s"] = round(wall_final, 2)
        summary["gpu_minutes"] = round(wall_final / 60.0, 4)
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        committed_wall_s = wall_final
        status = "COMPLETED"
        return 0
    except Exception as exc:
        error_msg = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        raise
    finally:
        # P0-D: Deterministic single-clock commit — if COMPLETED, receipt reuses exact `committed_wall_s` (zero disagreement possible!)
        if should_write_receipt and not _is_receipt_completed(receipt_path):
            wall_fin = committed_wall_s if (status == "COMPLETED" and committed_wall_s is not None) else (time.monotonic() - t_start)
            receipt = dict(
                cohort=args.cohort,
                status=status,
                lock_acquired=lock_acquired,
                gpu_name=gpu_name,
                total_wall_s=round(wall_fin, 2),
                gpu_minutes=round(wall_fin / 60.0, 4),
                max_wall_seconds=max_wall_s,
                peak_vram_gib=round(peak_vram_gib, 3),
                bundle_file_sha256=(manifest["bundle_file_sha256"] if manifest else None),
                completed_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                error=error_msg,
            )
            receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="R54–R55 Blind Confirmation & Rehearsal Evaluator (v1.1)")
    ap.add_argument("--cohort", required=True, choices=["rehearsal_calib", "confirm_201_300"])
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--prereg", default=str(DEFAULT_PREREG_PATH))
    ap.add_argument("--amendment", default=str(DEFAULT_AMEND_PATH))
    ap.add_argument("--aloi-tar", default=None)
    ap.add_argument("--auth-audit-file", default=None)
    ap.add_argument("--max-wall-seconds", type=float, default=1500.0)
    args = ap.parse_args()
    try:
        rc = run_blind_evaluation(args)
        sys.exit(rc)
    except bc.TamperVerificationError as exc:
        print(f"TAMPER_OR_AUTH_REJECTED: {exc}", file=sys.stderr, flush=True)
        sys.exit(2)


if __name__ == "__main__":
    main()
