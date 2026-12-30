#!/usr/bin/env python3
"""Deterministic, firewall-preserving staging of `DS-059` (`ICDAR2019-SROIE` Extended `L in {3,4,5}`
`1.00..999.99` `99,900`-String Decimal Receipt Amounts) aligned 1-to-1 with `DS-058`'s 260 Merchant Clusters.

Strict Forensic Guarantees:
1. NEVER opens, reads, or unseals `DS-057 holdout_locked.npz` or `DS-058 holdout_locked.npz` (`os.stat` `0o400` check only).
2. Reconstructs the exact 260-cluster `DS-058` merchant graph in memory from the upstream official Parquets,
   verifies 100% receipt-to-split agreement against accessible `DS-058` `dev_train/dev_cal/dev_eval`,
   and pins every transitive merchant/address/dHash<=10/crop component containing `L in {3,4,5}` (`^([1-9]\\d{0,2})\\.(\\d{2})$`)
   to its exact `DS-058` split (asserting zero cross-split cluster collisions!).
3. Computes SHA-256 of `DS-059 holdout_locked.npz` BEFORE `os.chmod(..., 0o400)` (`0` post-seal reads) and
   refuses to overwrite or unseal any existing `holdout_locked.npz`.
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import io
import itertools
import json
import os
from pathlib import Path
import re
import stat
import sys
import time
from typing import Dict, List, Tuple

sys.dont_write_bytecode = True
import numpy as np
from PIL import Image
import pyarrow.parquet as pq

ROUND_DIR = Path(__file__).resolve().parents[1]
WORKTREE = ROUND_DIR.parents[1]
LOCAL_DIR = WORKTREE.parent / ".autonomous_semcom_labnew_local"

DS057_HOLDOUT = LOCAL_DIR / "datasets" / "ds057_svhn_fullplate_extra" / "staged" / "holdout_locked.npz"
DS058_DIR = LOCAL_DIR / "datasets" / "ds058_icdar2019_sroie"
RAW_PQ_DIR = DS058_DIR / "raw_parquets"
DS058_STAGED = DS058_DIR / "staged"
DS059_STAGED = LOCAL_DIR / "datasets" / "ds059_icdar2019_sroie_l3to5" / "staged"
OUT_CERT = ROUND_DIR / "splits_exp2_l3to5_cert.json"

# Load label-free deterministic helpers from `R024` `stage_ds058_sroie_receipt_amounts.py` without bytecode
_spec = importlib.util.spec_from_file_location(
    "r024_stage_ds058",
    WORKTREE / "rounds" / "R024" / "scripts" / "stage_ds058_sroie_receipt_amounts.py",
)
assert _spec is not None and _spec.loader is not None
ds058_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ds058_mod)

PURE_AMOUNT_L345_RE = re.compile(r"^([1-9]\d{0,2})\.(\d{2})$")


def verify_existing_holdouts_stat_only() -> Dict[str, str]:
    out = {}
    for name, hp in (("DS057", DS057_HOLDOUT), ("DS058", DS058_STAGED / "holdout_locked.npz")):
        st = hp.stat()
        mode = stat.S_IMODE(st.st_mode)
        if mode != 0o400:
            raise PermissionError(f"{name} holdout must remain 0o400, observed {oct(mode)}")
        out[f"{name}_holdout_mode_octal"] = oct(mode)
    return out


def reconstruct_ds058_receipt_split_map() -> Dict[str, Tuple[str, int]]:
    """Reconstructs the exact `receipt_sha256 -> (split_name, cluster_id)` map of `DS-058` from upstream parquets
    and verifies 100% agreement with accessible `DS-058` `dev_train/dev_cal/dev_eval` NPZs (`0` holdout reads!).
    """
    seen_shas = set()
    recs = []
    for sp in ("train", "test"):
        tbl = pq.read_table(RAW_PQ_DIR / f"{sp}-00000-of-00001.parquet")
        for r_i in range(tbl.num_rows):
            raw_bytes: bytes = tbl["image"][r_i].as_py()["bytes"]
            r_sha = hashlib.sha256(raw_bytes).hexdigest()
            if r_sha in seen_shas:
                continue
            seen_shas.add(r_sha)
            pil_im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            iw, ih = pil_im.size
            img_np = np.asarray(pil_im, dtype=np.uint8)
            words = tbl["words"][r_i].as_py()
            bboxes = tbl["bboxes"][r_i].as_py()
            ent = tbl["entities"][r_i].as_py() or {}
            m_norm = ds058_mod.normalize_merchant_name(str(ent.get("company", "") or ""))
            a_norm = ds058_mod.normalize_address_core(str(ent.get("address", "") or ""))

            raw_boxes = []
            for w_i, (w_str, bb) in enumerate(zip(words, bboxes)):
                tok = str(w_str).strip()
                m = ds058_mod.PURE_DECIMAL_L34_RE.match(tok)
                if not m:
                    continue
                sd_cand = m.group(1) + m.group(2)
                if len(sd_cand) not in (3, 4):
                    continue
                x0, y0, x1, y1 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(iw, x1), min(ih, y1)
                if (x1 - x0) < 12 or (y1 - y0) < 8:
                    continue
                raw_boxes.append((y0, x0, w_i, sd_cand, (x0, y0, x1, y1)))
            raw_boxes.sort(key=lambda t: (t[0], t[1], t[2]))
            seen_s = set()
            amts = []
            for _, _, _, sd, (x0, y0, x1, y1) in raw_boxes:
                if sd in seen_s:
                    continue
                seen_s.add(sd)
                cx0, cy0 = max(0, x0 - 2), max(0, y0 - 2)
                cx1, cy1 = min(iw, x1 + 2), min(ih, y1 + 2)
                nat_u8, scr_u8, _ = ds058_mod.build_three_crop_views_label_free(img_np[cy0:cy1, cx0:cx1])
                amts.append({
                    "s_digits": sd,
                    "native_sha256": hashlib.sha256(nat_u8.tobytes()).hexdigest(),
                    "scrubbed_sha256": hashlib.sha256(scr_u8.tobytes()).hexdigest(),
                })
            if not amts:
                continue
            recs.append({
                "receipt_sha256": r_sha,
                "merchant_norm": m_norm,
                "addr_norm": a_norm,
                "fg_dhash256": ds058_mod.compute_fg_dhash256(pil_im),
                "amounts": amts,
            })

    n_r = len(recs)
    parent = list(range(n_r))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_m, by_a, by_c = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for i, r in enumerate(recs):
        if str(r["merchant_norm"]):
            by_m[str(r["merchant_norm"])].append(i)
        if str(r["addr_norm"]):
            by_a[str(r["addr_norm"])].append(i)
        for ao in r["amounts"]:  # type: ignore[attr-defined]
            by_c[str(ao["native_sha256"])].append(i)
            by_c[str(ao["scrubbed_sha256"])].append(i)
    for d_map in (by_m, by_a, by_c):
        for grp in d_map.values():
            for j in grp[1:]:
                union(grp[0], j)
    for i in range(n_r):
        dhi = int(recs[i]["fg_dhash256"])  # type: ignore[arg-type]
        for j in range(i + 1, n_r):
            if (dhi ^ int(recs[j]["fg_dhash256"])).bit_count() <= 10:  # type: ignore[arg-type]
                union(i, j)

    comp = collections.defaultdict(list)
    for i in range(n_r):
        comp[find(i)].append(i)

    c_recs = []
    for idxs in comp.values():
        min_sha = min(str(recs[i]["receipt_sha256"]) for i in idxs)
        c_recs.append({
            "min_sha": min_sha,
            "member_idxs": sorted(idxs),
            "n_receipts": len(idxs),
            "n_amounts": sum(len(recs[i]["amounts"]) for i in idxs),  # type: ignore[arg-type]
            "n_round": sum(1 for i in idxs for ao in recs[i]["amounts"] if ao["s_digits"][-2:] in ds058_mod.ROUND_SUFFIX_SET),  # type: ignore[attr-defined]
        })
    c_recs.sort(
        key=lambda c: (
            -int(c["n_amounts"]),
            hashlib.sha256(f"R024_DS058_CLUSTER_SPLIT::{c['min_sha']}".encode("utf-8")).hexdigest(),
        )
    )
    for cid, cr in enumerate(c_recs):
        cr["cluster_id"] = cid

    split_names = ["dev_train", "dev_eval", "holdout_locked", "dev_cal"]
    split_priority = {"dev_train": 0, "dev_eval": 1, "holdout_locked": 2, "dev_cal": 3}
    target_fracs = {"dev_train": 0.45, "dev_cal": 0.15, "dev_eval": 0.20, "holdout_locked": 0.20}
    tot_a = sum(int(c["n_amounts"]) for c in c_recs)
    tot_r = sum(int(c["n_receipts"]) for c in c_recs)
    tot_c = len(c_recs)
    tot_rnd = max(sum(int(c["n_round"]) for c in c_recs), 1)
    cur_a, cur_r, cur_c, cur_rnd = ({sp: 0 for sp in split_names} for _ in range(4))

    rsha_to_split_cid: Dict[str, Tuple[str, int]] = {}
    for cr in c_recs:
        ca, crc, crnd = int(cr["n_amounts"]), int(cr["n_receipts"]), int(cr["n_round"])

        def sc(sp: str) -> Tuple[float, int]:
            ta, tr, tc, trn = target_fracs[sp] * tot_a, target_fracs[sp] * tot_r, target_fracs[sp] * tot_c, target_fracs[sp] * tot_rnd
            ov = max(0.0, (cur_a[sp] + ca) / ta - 1.12) * 3.0
            return (
                1.20 * (cur_a[sp] + 0.55 * ca) / ta
                + 0.70 * (cur_r[sp] + 0.55 * crc) / tr
                + 0.85 * (cur_c[sp] + 0.50) / tc
                + 0.65 * (cur_rnd[sp] + 0.55 * crnd) / trn
                + ov,
                split_priority[sp],
            )

        bsp = min(split_names, key=sc)
        cur_a[bsp] += ca
        cur_r[bsp] += crc
        cur_c[bsp] += 1
        cur_rnd[bsp] += crnd
        for ri in cr["member_idxs"]:  # type: ignore[attr-defined]
            rsha_to_split_cid[str(recs[ri]["receipt_sha256"])] = (bsp, int(cr["cluster_id"]))

    # Cross-check against accessible DS-058 `dev_train/dev_cal/dev_eval` (`0` holdout reads!)
    for sp in ("dev_train", "dev_cal", "dev_eval"):
        z = np.load(DS058_STAGED / f"{sp}.npz", allow_pickle=False)
        sha16_set = set(z["receipt_sha16"].tolist())
        rec_set = {k[:16] for k, (v_sp, _) in rsha_to_split_cid.items() if v_sp == sp}
        assert sha16_set == rec_set, f"DS-058 {sp} receipt SHA16 mismatch!"
    return rsha_to_split_cid


def main() -> None:
    t0 = time.time()
    fw = verify_existing_holdouts_stat_only()
    DS059_STAGED.mkdir(parents=True, exist_ok=True)
    if (DS059_STAGED / "holdout_locked.npz").exists():
        raise PermissionError(f"Refusing to overwrite existing sealed DS-059 holdout: {DS059_STAGED / 'holdout_locked.npz'}")

    _, tr_sha, tr_sz = ds058_mod.file_digests(RAW_PQ_DIR / "train-00000-of-00001.parquet")
    _, te_sha, te_sz = ds058_mod.file_digests(RAW_PQ_DIR / "test-00000-of-00001.parquet")
    assert tr_sha == ds058_mod.EXPECTED_TRAIN_PQ_SHA256
    assert te_sha == ds058_mod.EXPECTED_TEST_PQ_SHA256

    ds058_map = reconstruct_ds058_receipt_split_map()

    seen_shas = set()
    receipts: List[Dict[str, object]] = []
    raw_l345_boxes = 0
    within_rec_dups = 0
    dup_scans = 0

    for split_tag in ("train", "test"):
        tbl = pq.read_table(RAW_PQ_DIR / f"{split_tag}-00000-of-00001.parquet")
        for idx in range(tbl.num_rows):
            r_key = str(tbl["key"][idx].as_py())
            raw_bytes: bytes = tbl["image"][idx].as_py()["bytes"]
            r_sha = hashlib.sha256(raw_bytes).hexdigest()
            if r_sha in seen_shas:
                dup_scans += 1
                continue
            seen_shas.add(r_sha)

            pil_im = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
            iw, ih = pil_im.size
            img_np = np.asarray(pil_im, dtype=np.uint8)
            words = tbl["words"][idx].as_py()
            bboxes = tbl["bboxes"][idx].as_py()
            ent = tbl["entities"][idx].as_py() or {}
            m_norm = ds058_mod.normalize_merchant_name(str(ent.get("company", "") or ""))
            a_norm = ds058_mod.normalize_address_core(str(ent.get("address", "") or ""))
            tot_raw = str(ent.get("total", "") or "").strip()
            m_tot = PURE_AMOUNT_L345_RE.match(tot_raw)
            tot_digits = (m_tot.group(1) + m_tot.group(2)) if (m_tot and len(m_tot.group(1) + m_tot.group(2)) in (3, 4, 5)) else ""

            cands = []
            for w_i, (w_str, bb) in enumerate(zip(words, bboxes)):
                tok = str(w_str).strip()
                m = PURE_AMOUNT_L345_RE.match(tok)
                if not m:
                    continue
                sd_cand = m.group(1) + m.group(2)
                if len(sd_cand) not in (3, 4, 5):
                    continue
                x0, y0, x1, y1 = int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3])
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(iw, x1), min(ih, y1)
                if (x1 - x0) < 12 or (y1 - y0) < 8:
                    continue
                raw_l345_boxes += 1
                cands.append((y0, x0, w_i, sd_cand, (x0, y0, x1, y1)))
            cands.sort(key=lambda t: (t[0], t[1], t[2]))
            seen_s = set()
            amts = []
            for _, _, _, sd, (x0, y0, x1, y1) in cands:
                if sd in seen_s:
                    within_rec_dups += 1
                    continue
                seen_s.add(sd)
                cx0, cy0 = max(0, x0 - 2), max(0, y0 - 2)
                cx1, cy1 = min(iw, x1 + 2), min(ih, y1 + 2)
                nat_u8, scr_u8, lay_u8 = ds058_mod.build_three_crop_views_label_free(img_np[cy0:cy1, cx0:cx1])
                amts.append({
                    "s_digits": sd,
                    "is_total_match": bool(tot_digits and sd == tot_digits),
                    "native_u8": nat_u8,
                    "scrubbed_u8": scr_u8,
                    "layout_u8": lay_u8,
                    "native_sha256": hashlib.sha256(nat_u8.tobytes()).hexdigest(),
                    "scrubbed_sha256": hashlib.sha256(scr_u8.tobytes()).hexdigest(),
                })
            if not amts:
                continue
            pick_idx = int.from_bytes(hashlib.sha256(f"R025_DS059_SINGLE::{r_sha}".encode("utf-8")).digest()[:8], "big") % len(amts)
            for a_i, ao in enumerate(amts):
                ao["is_single_per_receipt"] = a_i == pick_idx

            receipts.append({
                "receipt_uid": f"{split_tag}_{r_key}",
                "receipt_sha256": r_sha,
                "merchant_norm": m_norm,
                "addr_norm": a_norm,
                "fg_dhash256": ds058_mod.compute_fg_dhash256(pil_im),
                "amounts": amts,
            })

    # Union-Find across ALL L345 receipts, then inherit DS-058 split assignment strictly!
    n_r = len(receipts)
    parent = list(range(n_r))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    by_m, by_a, by_c = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
    for i, r in enumerate(receipts):
        if str(r["merchant_norm"]):
            by_m[str(r["merchant_norm"])].append(i)
        if str(r["addr_norm"]):
            by_a[str(r["addr_norm"])].append(i)
        for ao in r["amounts"]:  # type: ignore[attr-defined]
            by_c[str(ao["native_sha256"])].append(i)
            by_c[str(ao["scrubbed_sha256"])].append(i)
    for d_map in (by_m, by_a, by_c):
        for grp in d_map.values():
            for j in grp[1:]:
                union(grp[0], j)
    for i in range(n_r):
        dhi = int(receipts[i]["fg_dhash256"])  # type: ignore[arg-type]
        for j in range(i + 1, n_r):
            if (dhi ^ int(receipts[j]["fg_dhash256"])).bit_count() <= 10:  # type: ignore[arg-type]
                union(i, j)

    comp = collections.defaultdict(list)
    for i in range(n_r):
        comp[find(i)].append(i)

    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]
    split_clusters: Dict[str, List[Dict[str, object]]] = {sp: [] for sp in split_names}
    next_extra_cid = 260
    extra_L5_only_clusters = 0

    for idxs in sorted(comp.values(), key=lambda m: min(str(receipts[k]["receipt_sha256"]) for k in m)):
        inherited_splits = {ds058_map[str(receipts[k]["receipt_sha256"])][0] for k in idxs if str(receipts[k]["receipt_sha256"]) in ds058_map}
        inherited_cids = sorted({ds058_map[str(receipts[k]["receipt_sha256"])][1] for k in idxs if str(receipts[k]["receipt_sha256"]) in ds058_map})
        assert len(inherited_splits) <= 1, f"Cross-split merchant merge detected across DS-058 splits: {inherited_splits}"
        if len(inherited_splits) == 1:
            sp_assigned = next(iter(inherited_splits))
            cid_assigned = inherited_cids[0]
        else:
            extra_L5_only_clusters += 1
            min_sha = min(str(receipts[k]["receipt_sha256"]) for k in idxs)
            h_val = int.from_bytes(hashlib.sha256(f"R025_EXTRA_L5::{min_sha}".encode("utf-8")).digest()[:4], "big") % 20
            sp_assigned = "dev_train" if h_val < 9 else ("dev_cal" if h_val < 12 else ("dev_eval" if h_val < 16 else "holdout_locked"))
            cid_assigned = next_extra_cid
            next_extra_cid += 1
        split_clusters[sp_assigned].append({"cluster_id": cid_assigned, "member_idxs": sorted(idxs)})

    sets_by_split: Dict[str, Dict[str, object]] = {}
    split_stats: Dict[str, Dict[str, object]] = {}

    for sp in split_names:
        s_cid, s_merch, s_rsha, s_ruid, s_nat, s_scr = set(), set(), set(), set(), set(), set()
        s_dhash: List[int] = []
        nat_l, scr_l, lay_l, len_l, pad5_l, str_l = [], [], [], [], [], []
        cid_l, ridx_l, single_l, tot_l, rsha16_l = [], [], [], [], []
        local_rec = 0
        for cr in split_clusters[sp]:
            cid = int(cr["cluster_id"])
            s_cid.add(cid)
            for ri in cr["member_idxs"]:  # type: ignore[attr-defined]
                robj = receipts[ri]
                r_sha = str(robj["receipt_sha256"])
                s_rsha.add(r_sha)
                s_ruid.add(str(robj["receipt_uid"]))
                if robj["merchant_norm"]:
                    s_merch.add(str(robj["merchant_norm"]))
                s_dhash.append(int(robj["fg_dhash256"]))  # type: ignore[arg-type]
                for ao in robj["amounts"]:  # type: ignore[attr-defined]
                    sd = str(ao["s_digits"])
                    s_nat.add(str(ao["native_sha256"]))
                    s_scr.add(str(ao["scrubbed_sha256"]))
                    nat_l.append(ao["native_u8"])
                    scr_l.append(ao["scrubbed_u8"])
                    lay_l.append(ao["layout_u8"])
                    len_l.append(len(sd))
                    pad5_l.append([int(ch) for ch in sd] + [10] * (5 - len(sd)))
                    str_l.append(sd)
                    cid_l.append(cid)
                    ridx_l.append(local_rec)
                    single_l.append(bool(ao["is_single_per_receipt"]))
                    tot_l.append(bool(ao["is_total_match"]))
                    rsha16_l.append(r_sha[:16])
                local_rec += 1

        sets_by_split[sp] = {
            "cluster_id": s_cid,
            "merchant_norm": s_merch,
            "receipt_sha256": s_rsha,
            "receipt_uid": s_ruid,
            "native_sha256": s_nat,
            "scrubbed_sha256": s_scr,
            "dhash_list": s_dhash,
        }

        npz_p = DS059_STAGED / f"{sp}.npz"
        np.savez_compressed(
            npz_p,
            native_rgb32x64=np.stack(nat_l, axis=0).astype(np.uint8),
            scrubbed_rgb32x64=np.stack(scr_l, axis=0).astype(np.uint8),
            layout_only_rgb32x64=np.stack(lay_l, axis=0).astype(np.uint8),
            amount_lens=np.array(len_l, dtype=np.int32),
            amount_digits_padded5=np.array(pad5_l, dtype=np.int32),
            merchant_cluster_id=np.array(cid_l, dtype=np.int32),
            local_receipt_idx=np.array(ridx_l, dtype=np.int32),
            is_single_per_receipt=np.array(single_l, dtype=bool),
            is_receipt_total=np.array(tot_l, dtype=bool),
            receipt_sha16=np.array(rsha16_l, dtype="<U16"),
        )
        # Compute digest BEFORE sealing `holdout_locked.npz` as `0o400` (`0` post-seal reads!)
        _, sp_sha, sp_bytes = ds058_mod.file_digests(npz_p)
        if sp == "holdout_locked":
            os.chmod(npz_p, 0o400)
        else:
            os.chmod(npz_p, 0o600)

        split_stats[sp] = {
            "n_merchant_clusters": len(s_cid),
            "n_unique_normalized_merchants": len(s_merch),
            "n_unique_physical_receipts": local_rec,
            "n_receipt_deduped_amounts": len(str_l),
            "n_single_per_receipt_amounts": int(sum(single_l)),
            "n_L3_amounts": sum(1 for s in str_l if len(s) == 3),
            "n_L4_amounts": sum(1 for s in str_l if len(s) == 4),
            "n_L5_amounts": sum(1 for s in str_l if len(s) == 5),
            "n_round_R2_00_50": sum(1 for s in str_l if s[-2:] in ds058_mod.ROUND_SUFFIX_SET),
            "staged_npz_sha256": sp_sha,
            "staged_npz_bytes": sp_bytes,
            "file_mode_octal": oct(stat.S_IMODE(npz_p.stat().st_mode)),
        }

    pair_checks = {}
    for a, b in itertools.combinations(split_names, 2):
        min_dh = 256
        for h1 in sets_by_split[a]["dhash_list"]:  # type: ignore[union-attr]
            for h2 in sets_by_split[b]["dhash_list"]:  # type: ignore[union-attr]
                d = (int(h1) ^ int(h2)).bit_count()
                if d < min_dh:
                    min_dh = d
        ov = {
            k: len(sets_by_split[a][k] & sets_by_split[b][k])  # type: ignore[operator]
            for k in ("cluster_id", "merchant_norm", "receipt_sha256", "receipt_uid", "native_sha256", "scrubbed_sha256")
        }
        assert all(v == 0 for v in ov.values()) and min_dh > 10, f"Leak across {a} vs {b}: {ov}, min_dh={min_dh}"
        pair_checks[f"{a}__vs__{b}"] = {**{f"{k}_overlap": v for k, v in ov.items()}, "min_cross_split_fg_dhash256_hamming": min_dh}

    cert = {
        "round": "R025",
        "dataset_id": "DS-059",
        "dataset_name": "ICDAR2019-SROIE-MerchantClustered-ReceiptDecimalAmounts-L3to5",
        "parent_split_alignment": "100% receipt-and-merchant-cluster split-aligned with DS-058 (0 cross-split migration; DS-057 & DS-058 holdouts untouched 0o400)",
        "existing_holdout_firewalls_stat_only": fw,
        "upstream_parquets": {
            "train_parquet_sha256": tr_sha,
            "train_parquet_bytes": tr_sz,
            "test_parquet_sha256": te_sha,
            "test_parquet_bytes": te_sz,
        },
        "normalization_and_deduplication": {
            "token_regex": "^([1-9]\\d{0,2})\\.(\\d{2})$",
            "supported_digit_lengths": [3, 4, 5],
            "vocabulary_size": 99900,
            "monetary_range": "1.00 to 999.99",
            "exact_duplicate_scans_dropped": dup_scans,
            "unique_receipts_with_L345_amounts": n_r,
            "raw_L345_boxes": raw_l345_boxes,
            "within_receipt_duplicate_strings_dropped": within_rec_dups,
            "total_receipt_deduped_L345_amounts": sum(int(split_stats[s]["n_receipt_deduped_amounts"]) for s in split_names),
            "extra_L5_only_clusters_beyond_DS058_260": extra_L5_only_clusters,
        },
        "splits": split_stats,
        "cross_split_zero_overlap_verification": pair_checks,
        "elapsed_seconds": round(time.time() - t0, 3),
    }
    OUT_CERT.parent.mkdir(parents=True, exist_ok=True)
    OUT_CERT.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[DS-059 L3to5 STAGED & SEALED 0o400] {OUT_CERT} ({OUT_CERT.stat().st_size} B)")


if __name__ == "__main__":
    main()
