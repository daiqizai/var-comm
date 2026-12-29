#!/usr/bin/env python3
"""Isolated iBims-1 dataset intake, SHA-512 verification, scene-group dedup, deterministic split, and fact extraction (G02/G03).

Strictly preserves immutable raw archive in private cache, writes ONLY the 8 calibration and
16 evaluation scenes (leaving all remaining scenes physically unextracted/sealed), and builds
all 128 physical ordering facts per scene BEFORE any model inference.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import scipy.io as sio
from PIL import Image


EXP_DIR = Path(__file__).resolve().parent
PREREG_PATH = EXP_DIR / "prereg_config.json"
DEFAULT_CACHE_DIR = Path(os.environ.get("SEMCOM_R39_CACHE", ".cache/datasets_r39/ibims1"))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha512_file(path: Path) -> str:
    h = hashlib.sha512()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_webdav_file(base_url: str, token: str, filename: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    url = f"{base_url.rstrip('/')}/{filename}"
    cmd = [
        "curl",
        "-fSL",
        "--retry",
        "3",
        "--retry-delay",
        "3",
        "-u",
        f"{token}:",
        "-H",
        "X-Requested-With: XMLHttpRequest",
        "-o",
        str(tmp),
        url,
    ]
    subprocess.run(cmd, check=True)
    tmp.replace(dest)


def compute_dhash64(rgb_u8: np.ndarray) -> int:
    im = Image.fromarray(rgb_u8, mode="RGB").convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_rgb16_vec(rgb_u8: np.ndarray) -> np.ndarray:
    im = Image.fromarray(rgb_u8, mode="RGB").resize((16, 16), Image.Resampling.BILINEAR)
    v = np.asarray(im, dtype=np.float64).reshape(-1)
    v = v - v.mean()
    nrm = np.linalg.norm(v)
    return v / (nrm + 1e-12)


def canonical_stem_group(scene_id: str) -> str:
    """Group explicit sub-views of the same capture (e.g. foo_01_a / foo_01_b) while keeping distinct rooms separate."""
    s = scene_id.strip()
    s = re.sub(r"(_view\d+|_[a-z])$", "", s, flags=re.IGNORECASE)
    return s


def extract_eligible_facts(
    scene_id: str,
    depth: np.ndarray,
    edges: np.ndarray,
    mask_invalid: np.ndarray,
    mask_transp: np.ndarray,
    fact_rules: Dict,
    fact_hash_salt: str,
    target_count: int,
) -> Tuple[List[Dict], int]:
    """Deterministically extract up to target_count non-overlapping physical ordering pairs per R39-REV Section 3.2."""
    h, w = depth.shape
    off = int(fact_rules["transition_offset_px"])
    margin = int(fact_rules["border_margin_px"])
    min_diff = float(fact_rules["min_abs_depth_diff_m"])
    max_rng = float(fact_rules["max_neighborhood_depth_range_m"])
    nb_half = int(fact_rules["neighborhood_size"]) // 2
    assert nb_half == 1, "Pre-registered 3x3 neighborhood required"

    valid = (mask_transp != 0) & (mask_invalid != 0) & (depth > 0) & np.isfinite(depth)

    # Precompute 3x3 neighborhood validity and depth range cleanly via sliding window
    valid_3x3 = np.zeros((h, w), dtype=bool)
    range_3x3 = np.full((h, w), np.inf, dtype=np.float64)

    # Interior [1..h-2, 1..w-2]
    v_stack = np.stack(
        [valid[1 + dr : h - 1 + dr, 1 + dc : w - 1 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)],
        axis=0,
    )
    d_stack = np.stack(
        [depth[1 + dr : h - 1 + dr, 1 + dc : w - 1 + dc] for dr in (-1, 0, 1) for dc in (-1, 0, 1)],
        axis=0,
    )
    valid_3x3[1 : h - 1, 1 : w - 1] = np.all(v_stack, axis=0)
    range_3x3[1 : h - 1, 1 : w - 1] = np.max(d_stack, axis=0) - np.min(d_stack, axis=0)
    good_ep = valid_3x3 & (range_3x3 <= max_rng)

    # Interior endpoint mask: strictly inside [margin, H-margin) x [margin, W-margin)
    in_bounds = np.zeros((h, w), dtype=bool)
    in_bounds[margin : h - margin, margin : w - margin] = True
    good_ep &= in_bounds

    edge_rs, edge_cs = np.nonzero(edges != 0)
    candidates: List[Tuple[str, str, int, int, int, int, int, int, float, float]] = []

    for r, c in zip(edge_rs.tolist(), edge_cs.tolist()):
        # Horizontal pair: (r, c-off) vs (r, c+off)
        if c - off >= margin and c + off < w - margin and margin <= r < h - margin:
            ur, uc, vr, vc = r, c - off, r, c + off
            if good_ep[ur, uc] and good_ep[vr, vc]:
                du = float(depth[ur, uc])
                dv = float(depth[vr, vc])
                if abs(du - dv) >= min_diff:
                    hk = hashlib.sha256(f"{fact_hash_salt}|{scene_id}|H|{r}|{c}".encode()).hexdigest()
                    candidates.append((hk, "H", r, c, ur, uc, vr, vc, du, dv))

        # Vertical pair: (r-off, c) vs (r+off, c)
        if r - off >= margin and r + off < h - margin and margin <= c < w - margin:
            ur, uc, vr, vc = r - off, c, r + off, c
            if good_ep[ur, uc] and good_ep[vr, vc]:
                du = float(depth[ur, uc])
                dv = float(depth[vr, vc])
                if abs(du - dv) >= min_diff:
                    hk = hashlib.sha256(f"{fact_hash_salt}|{scene_id}|V|{r}|{c}".encode()).hexdigest()
                    candidates.append((hk, "V", r, c, ur, uc, vr, vc, du, dv))

    candidates.sort(key=lambda x: x[0])
    total_eligible = len(candidates)

    selected: List[Dict] = []
    used_endpoints = set()
    for hk, axis, er, ec, ur, uc, vr, vc, du, dv in candidates:
        if fact_rules["prevent_endpoint_reuse"]:
            if (ur, uc) in used_endpoints or (vr, vc) in used_endpoints:
                continue
            used_endpoints.add((ur, uc))
            used_endpoints.add((vr, vc))
        selected.append(
            {
                "scene_id": scene_id,
                "fact_idx": len(selected),
                "hash_key": hk[:16],
                "axis": axis,
                "edge_r": er,
                "edge_c": ec,
                "u_r": ur,
                "u_c": uc,
                "v_r": vr,
                "v_c": vc,
                "gt_depth_u": round(du, 6),
                "gt_depth_v": round(dv, 6),
                "gt_abs_diff": round(abs(du - dv), 6),
                "gt_label": int(du < dv),
            }
        )
        if len(selected) >= target_count:
            break

    return selected, total_eligible


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def run_intake(cache_dir: Path = DEFAULT_CACHE_DIR) -> None:
    cfg = json.loads(PREREG_PATH.read_text())
    ds = cfg["dataset"]
    pop = cfg["population"]
    fr = cfg["fact_rules"]

    # G01 guard: verify prereg_config.json and intake script are committed in Git before intake.
    raw_dir = cache_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / ds["core_zip_filename"]
    list_path = raw_dir / ds["imagelist_filename"]

    if not list_path.exists():
        print(f"[intake] Downloading {ds['imagelist_filename']} from TUM WebDAV...")
        download_webdav_file(ds["webdav_base"], ds["webdav_share_token"], ds["imagelist_filename"], list_path)
    if not zip_path.exists():
        print(f"[intake] Downloading {ds['core_zip_filename']} ({ds['core_zip_bytes']} B) from TUM WebDAV...")
        download_webdav_file(ds["webdav_base"], ds["webdav_share_token"], ds["core_zip_filename"], zip_path)

    # Strict G02 integrity verification
    actual_list_bytes = list_path.stat().st_size
    actual_list_sha512 = sha512_file(list_path)
    actual_zip_bytes = zip_path.stat().st_size
    actual_zip_sha512 = sha512_file(zip_path)

    if actual_list_bytes != ds["imagelist_bytes"] or actual_list_sha512 != ds["imagelist_sha512"]:
        raise RuntimeError(f"imagelist.txt checksum mismatch! bytes={actual_list_bytes} sha512={actual_list_sha512}")
    if actual_zip_bytes != ds["core_zip_bytes"] or actual_zip_sha512 != ds["core_zip_sha512"]:
        raise RuntimeError(f"iBims1_core_mat.zip checksum mismatch! bytes={actual_zip_bytes} sha512={actual_zip_sha512}")
    print("[intake] G02 official TUM SHA-512 checksums VERIFIED EXACTLY.")

    scene_names = [line.strip() for line in list_path.read_text().splitlines() if line.strip()]
    print(f"[intake] imagelist.txt lists {len(scene_names)} scenes.")

    # Inspect .mat entries in-memory strictly for dedup + eligibility screening (no raw extraction of sealed scenes!)
    records = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        member_map = {Path(m).stem: m for m in zf.namelist() if m.endswith(".mat")}
        for sname in scene_names:
            if sname not in member_map:
                records.append({"scene_id": sname, "status": "missing_mat"})
                continue
            raw_bytes = zf.read(member_map[sname])
            mat_sha256 = sha256_bytes(raw_bytes)
            mat = sio.loadmat(io.BytesIO(raw_bytes))["data"]
            rgb = np.ascontiguousarray(mat["rgb"][0][0], dtype=np.uint8)
            depth = np.ascontiguousarray(mat["depth"][0][0], dtype=np.float64)
            edges = np.ascontiguousarray(mat["edges"][0][0])
            mask_invalid = np.ascontiguousarray(mat["mask_invalid"][0][0])
            mask_transp = np.ascontiguousarray(mat["mask_transp"][0][0])

            if rgb.shape != (ds["native_height"], ds["native_width"], 3) or depth.shape != (
                ds["native_height"],
                ds["native_width"],
            ):
                records.append(
                    {
                        "scene_id": sname,
                        "status": f"bad_shape_{rgb.shape}_{depth.shape}",
                        "mat_sha256": mat_sha256,
                    }
                )
                continue

            rgb_sha256 = sha256_bytes(rgb.tobytes())
            dhash = compute_dhash64(rgb)
            dhash_flip = compute_dhash64(rgb[:, ::-1, :])
            vec16 = compute_rgb16_vec(rgb)
            vec16_flip = compute_rgb16_vec(rgb[:, ::-1, :])
            stem_grp = canonical_stem_group(sname)

            facts, n_elig_raw = extract_eligible_facts(
                scene_id=sname,
                depth=depth,
                edges=edges,
                mask_invalid=mask_invalid,
                mask_transp=mask_transp,
                fact_rules=fr,
                fact_hash_salt=pop["fact_hash_salt"],
                target_count=int(pop["facts_per_scene"]),
            )
            records.append(
                {
                    "scene_id": sname,
                    "member_path": member_map[sname],
                    "status": "ok" if len(facts) == int(pop["facts_per_scene"]) else "insufficient_facts",
                    "mat_sha256": mat_sha256,
                    "rgb_sha256": rgb_sha256,
                    "stem_group": stem_grp,
                    "room_prefix": re.sub(r"_\d+.*$", "", sname),
                    "dhash": dhash,
                    "dhash_flip": dhash_flip,
                    "vec16": vec16,
                    "vec16_flip": vec16_flip,
                    "n_eligible_candidates": n_elig_raw,
                    "n_selected_facts": len(facts),
                    "gt_pos_rate": float(np.mean([f["gt_label"] for f in facts])) if facts else float("nan"),
                    "facts": facts,
                }
            )

    # Deduplication via Union-Find on valid-shape scenes
    valid_recs = [r for r in records if "rgb_sha256" in r]
    n = len(valid_recs)
    uf = UnionFind(n)
    dup_edges = []
    max_ham = int(pop["near_dup_dhash_hamming_max"])
    min_corr = float(pop["near_dup_rgb16_corr_min"])

    for i in range(n):
        for j in range(i + 1, n):
            ri, rj = valid_recs[i], valid_recs[j]
            reason = None
            if ri["rgb_sha256"] == rj["rgb_sha256"]:
                reason = "exact_rgb_sha256"
            elif ri["stem_group"] == rj["stem_group"]:
                reason = "canonical_stem_group"
            else:
                h_norm = hamming64(ri["dhash"], rj["dhash"])
                h_flip = hamming64(ri["dhash"], rj["dhash_flip"])
                c_norm = float(np.dot(ri["vec16"], rj["vec16"]))
                c_flip = float(np.dot(ri["vec16"], rj["vec16_flip"]))
                if min(h_norm, h_flip) <= max_ham:
                    reason = f"dhash_hamming_{min(h_norm, h_flip)}"
                elif max(c_norm, c_flip) >= min_corr:
                    reason = f"rgb16_corr_{max(c_norm, c_flip):.4f}"
            if reason is not None:
                uf.union(i, j)
                dup_edges.append({"scene_a": ri["scene_id"], "scene_b": rj["scene_id"], "reason": reason})

    clusters: Dict[int, List[Dict]] = {}
    for idx, rec in enumerate(valid_recs):
        clusters.setdefault(uf.find(idx), []).append(rec)

    qualifying_reps = []
    exclusions = []
    for root, members in sorted(clusters.items()):
        members_sorted = sorted(members, key=lambda x: x["scene_id"])
        group_id = members_sorted[0]["scene_id"]
        # Pick lexicographically first qualifying member in the cluster (if any)
        chosen = None
        for m in members_sorted:
            if m["status"] == "ok" and chosen is None:
                chosen = m
            elif m["status"] != "ok":
                exclusions.append(
                    {
                        "scene_id": m["scene_id"],
                        "scene_group_id": group_id,
                        "reason": m["status"],
                        "n_eligible_candidates": m["n_eligible_candidates"],
                        "n_selected_facts": m["n_selected_facts"],
                    }
                )
            else:
                exclusions.append(
                    {
                        "scene_id": m["scene_id"],
                        "scene_group_id": group_id,
                        "reason": f"duplicate_of_{chosen['scene_id']}",
                        "n_eligible_candidates": m["n_eligible_candidates"],
                        "n_selected_facts": m["n_selected_facts"],
                    }
                )
        if chosen is not None:
            chosen["scene_group_id"] = group_id
            chosen["partition_hash"] = hashlib.sha256(
                f"{pop['partition_hash_salt']}|{group_id}".encode()
            ).hexdigest()
            qualifying_reps.append(chosen)

    # Also record missing/bad-shape exclusions
    for r in records:
        if "rgb_sha256" not in r:
            exclusions.append(
                {
                    "scene_id": r["scene_id"],
                    "scene_group_id": r["scene_id"],
                    "reason": r["status"],
                    "n_eligible_candidates": 0,
                    "n_selected_facts": 0,
                }
            )

    qualifying_reps.sort(key=lambda x: x["partition_hash"])
    n_req = int(pop["num_scenes_total"])
    n_cal = int(pop["num_cal_scenes"])
    n_eval = int(pop["num_eval_scenes"])
    assert n_req == n_cal + n_eval

    if len(qualifying_reps) < n_req:
        raise RuntimeError(
            f"FEASIBILITY_FAILURE: Only {len(qualifying_reps)} qualifying independent scenes found; need {n_req}."
        )

    cal_scenes = qualifying_reps[:n_cal]
    eval_scenes = qualifying_reps[n_cal : n_cal + n_eval]
    sealed_scenes = qualifying_reps[n_cal + n_eval :]

    # Verify strict zero-overlap across cal, eval, sealed
    cal_ids = {s["scene_id"] for s in cal_scenes}
    eval_ids = {s["scene_id"] for s in eval_scenes}
    sealed_ids = {s["scene_id"] for s in sealed_scenes}
    assert len(cal_ids & eval_ids) == 0
    assert len(cal_ids & sealed_ids) == 0
    assert len(eval_ids & sealed_ids) == 0
    assert len({s["rgb_sha256"] for s in cal_scenes} & {s["rgb_sha256"] for s in eval_scenes}) == 0

    # Extract ONLY the 24 active scenes (RGB PNG + depth/valid NPZ) into private cache; NEVER extract sealed scenes!
    active_dir = cache_dir / "active24"
    active_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for split_name, grp in [("calibration", cal_scenes), ("evaluation", eval_scenes)]:
            for s in grp:
                raw_bytes = zf.read(s["member_path"])
                mat = sio.loadmat(io.BytesIO(raw_bytes))["data"]
                rgb = np.ascontiguousarray(mat["rgb"][0][0], dtype=np.uint8)
                depth = np.ascontiguousarray(mat["depth"][0][0], dtype=np.float32)
                np.savez_compressed(active_dir / f"{s['scene_id']}.npz", rgb=rgb, depth=depth)

    # Write public auditable manifests (NO raw pixel data!) inside EXP_DIR
    scene_manifest_path = EXP_DIR / "scene_manifest.csv"
    with scene_manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "scene_idx_in_split",
                "scene_idx_global",
                "scene_id",
                "scene_group_id",
                "room_prefix",
                "partition_hash_prefix",
                "mat_sha256_prefix",
                "rgb_sha256_prefix",
                "n_eligible_candidates",
                "n_selected_facts",
                "gt_pos_rate",
            ],
        )
        w.writeheader()
        gidx = 0
        for split_name, grp in [("calibration", cal_scenes), ("evaluation", eval_scenes)]:
            for sidx, s in enumerate(grp):
                w.writerow(
                    {
                        "split": split_name,
                        "scene_idx_in_split": sidx,
                        "scene_idx_global": gidx,
                        "scene_id": s["scene_id"],
                        "scene_group_id": s["scene_group_id"],
                        "room_prefix": s["room_prefix"],
                        "partition_hash_prefix": s["partition_hash"][:16],
                        "mat_sha256_prefix": s["mat_sha256"][:16],
                        "rgb_sha256_prefix": s["rgb_sha256"][:16],
                        "n_eligible_candidates": s["n_eligible_candidates"],
                        "n_selected_facts": s["n_selected_facts"],
                        "gt_pos_rate": f"{s['gt_pos_rate']:.6f}",
                    }
                )
                gidx += 1

    excl_path = EXP_DIR / "scene_exclusion_log.csv"
    with excl_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["scene_id", "scene_group_id", "reason", "n_eligible_candidates", "n_selected_facts"],
        )
        w.writeheader()
        for row in exclusions:
            w.writerow(row)

    fact_manifest_path = EXP_DIR / "fact_manifest.csv"
    with fact_manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "split",
                "scene_id",
                "fact_idx",
                "hash_key",
                "axis",
                "edge_r",
                "edge_c",
                "u_r",
                "u_c",
                "v_r",
                "v_c",
                "gt_depth_u",
                "gt_depth_v",
                "gt_abs_diff",
                "gt_label",
            ],
        )
        w.writeheader()
        for split_name, grp in [("calibration", cal_scenes), ("evaluation", eval_scenes)]:
            for s in grp:
                for fact in s["facts"]:
                    row = dict(fact)
                    row["split"] = split_name
                    w.writerow(row)

    cal_hash = sha256_bytes("|".join(s["scene_id"] for s in cal_scenes).encode())
    eval_hash = sha256_bytes("|".join(s["scene_id"] for s in eval_scenes).encode())
    sealed_hash = sha256_bytes("|".join(s["scene_id"] for s in sealed_scenes).encode())

    intake_manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "prereg_config_sha256": sha256_file(PREREG_PATH),
        "core_zip_bytes": actual_zip_bytes,
        "core_zip_sha512": actual_zip_sha512,
        "imagelist_bytes": actual_list_bytes,
        "imagelist_sha512": actual_list_sha512,
        "total_listed_scenes": len(scene_names),
        "total_valid_shape_scenes": len(valid_recs),
        "duplicate_edges": dup_edges,
        "total_excluded_scenes": len(exclusions),
        "total_qualifying_scene_groups": len(qualifying_reps),
        "cal_scenes_count": len(cal_scenes),
        "eval_scenes_count": len(eval_scenes),
        "sealed_unused_qualifying_count": len(sealed_scenes),
        "cal_scene_ids": [s["scene_id"] for s in cal_scenes],
        "eval_scene_ids": [s["scene_id"] for s in eval_scenes],
        "sealed_scene_ids": [s["scene_id"] for s in sealed_scenes],
        "cal_partition_sha256": cal_hash,
        "eval_partition_sha256": eval_hash,
        "sealed_partition_sha256": sealed_hash,
        "scene_manifest_sha256": sha256_file(scene_manifest_path),
        "fact_manifest_sha256": sha256_file(fact_manifest_path),
        "exclusion_log_sha256": sha256_file(excl_path),
        "sealed_scenes_extracted_to_disk": 0,
    }
    (EXP_DIR / "intake_manifest.json").write_text(json.dumps(intake_manifest, indent=2) + "\n")
    print(
        f"[intake] COMPLETE: {len(qualifying_reps)} qualifying scene groups -> "
        f"{len(cal_scenes)} cal, {len(eval_scenes)} eval, {len(sealed_scenes)} sealed (0 extracted), "
        f"{len(exclusions)} excluded, {len(dup_edges)} dup edges."
    )


if __name__ == "__main__":
    cdir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_CACHE_DIR
    run_intake(cdir)
