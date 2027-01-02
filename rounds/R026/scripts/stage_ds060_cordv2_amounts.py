#!/usr/bin/env python3
"""Stage DS-060: 4-Layer Declustered CORD-v2 Camera Receipt Amount Benchmark (L in {3,4,5}, 99,900 Vocab).

Strictly enforces Stage-3 Blind Adversarial Review Section 2.3 & Section 3:
- Honest dataset attribution: communication benchmark derived from public CC-BY-4.0 `naver-clova-ix/cord-v2`
  (1,000 raw receipts: 800 train / 100 validation / 100 test), NOT newly photographed receipts.
- Cross-round DS-022 isolation: every 4-layer connected component touching ANY official `validation` receipt
  (used as tabular JSON stress control in R005-EXP4 DS-022) is pinned strictly to `dev_fit`, ensuring zero
  overlap with `dev_cal`, `dev_conformal`, `dev_eval`, and `holdout_locked`.
- 4-Layer Leakage Union-Find Graph (`N_confirmed_cross_split_edges == 0` across all 10 split pairs):
  Layer 1: Exact raw-byte SHA-256 and decoded grayscale pixel SHA-256 duplicates (purged to 1 canonical receipt).
  Layer 2: 256-bit horizontal/vertical dHash (Hamming <= 20) + 64x64 multi-shift local NCC registration check
           (purging confirmed duplicate physical receipts while merging the entire equivalence class in Union-Find).
  Layer 3: Store/chain lexical signature (rare >=2-word menu phrases df in [2,12] or >=2 distinctive tokens df in [2,20]
           with Jaccard >= 0.35).
  Layer 4: Price-masked receipt layout & visual ink-profile template similarity (schema match + aspect diff <= 0.15
           + 24-D masked row/col ink cosine >= 0.992).
- 5 Cluster-Disjoint Splits: `dev_fit`, `dev_cal`, `dev_conformal`, `dev_eval`, and `0o400`-sealed `holdout_locked`.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import pathlib
import re
import stat
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np
from PIL import Image
import pyarrow.parquet as pq


RAW_PARQUET_DIR = pathlib.Path(os.environ.get("DS060_RAW_DIR", "local_datasets/ds060_cord_v2/raw/data"))
OUT_DIR = pathlib.Path(os.environ.get("DS060_OUT_DIR", "local_datasets/ds060_cord_v2/staged_v1"))
PUBLIC_CERT_PATH = pathlib.Path(os.environ.get("DS060_PUBLIC_CERT", "rounds/R026/splits_exp1_cordv2_cert.json"))

PRICE_CATS = (
    "menu.price",
    "menu.unitprice",
    "menu.itemsubtotal",
    "sub_total.subtotal_price",
    "sub_total.tax_price",
    "sub_total.service_price",
    "sub_total.etc",
    "total.total_price",
    "total.cashprice",
    "total.changeprice",
    "total.creditcardprice",
)
CAT_TO_IDX = {c: i for i, c in enumerate(PRICE_CATS)}

GENERIC_STOPWORDS = {
    "total", "subtotal", "cash", "change", "tax", "pajak", "service", "charge",
    "discount", "tunai", "kembali", "card", "debit", "credit", "dine", "take",
    "away", "item", "items", "qty", "price", "amount", "nett", "grand", "rounding",
    "chicken", "ayam", "rice", "nasi", "goreng", "fried", "iced", "water", "mineral",
    "lemon", "sweet", "cheese", "original", "regular", "large", "small", "medium",
    "extra", "sauce", "beef", "pork", "fish", "soup", "milk", "coffee", "kopi",
    "tea", "green", "black", "white", "choco", "chocolate", "vanilla", "butter",
    "bread", "toast", "noodle", "mie", "bakmi", "sambal", "paket", "combo", "menu",
}


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb
        return True


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def multi_shift_ncc(a: np.ndarray, b: np.ndarray, max_shift: int = 2) -> float:
    """Compute max normalized cross-correlation over integer shifts in [-max_shift, max_shift]^2."""
    h, w = a.shape
    best = -1.0
    for dy in range(-max_shift, max_shift + 1):
        y0a = max(0, dy)
        y1a = min(h, h + dy)
        y0b = max(0, -dy)
        y1b = min(h, h - dy)
        for dx in range(-max_shift, max_shift + 1):
            x0a = max(0, dx)
            x1a = min(w, w + dx)
            x0b = max(0, -dx)
            x1b = min(w, w - dx)
            pa = a[y0a:y1a, x0a:x1a]
            pb = b[y0b:y1b, x0b:x1b]
            sa = pa - float(pa.mean())
            sb = pb - float(pb.mean())
            denom = float(np.linalg.norm(sa) * np.linalg.norm(sb)) + 1e-8
            val = float(np.sum(sa * sb) / denom)
            if val > best:
                best = val
    return best


def extract_crops_32x64(gray: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (1) aspect-preserving 20px-tall centered 32x64 crop and (2) width-equalized 20x52 32x64 crop."""
    H, W = gray.shape
    x0c = max(0, min(W - 2, x0))
    y0c = max(0, min(H - 2, y0))
    x1c = max(x0c + 2, min(W, x1))
    y1c = max(y0c + 2, min(H, y1))

    rx0 = max(0, x0c - 4)
    ry0 = max(0, y0c - 4)
    rx1 = min(W, x1c + 4)
    ry1 = min(H, y1c + 4)
    ring_mask = np.ones((ry1 - ry0, rx1 - rx0), dtype=bool)
    ring_mask[(y0c - ry0):(y1c - ry0), (x0c - rx0):(x1c - rx0)] = False
    ring_patch = gray[ry0:ry1, rx0:rx1]
    bg_med = float(np.median(ring_patch[ring_mask])) if np.any(ring_mask) else float(np.median(ring_patch))

    patch = gray[y0c:y1c, x0c:x1c]
    ph, pw = patch.shape
    pil_patch = Image.fromarray(patch)

    scale = min(20.0 / max(ph, 1), 56.0 / max(pw, 1))
    nw = max(4, min(56, int(round(pw * scale))))
    nh = max(4, min(24, int(round(ph * scale))))
    rs_aspect = np.asarray(pil_patch.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32)
    canv_aspect = np.full((32, 64), bg_med, dtype=np.float32)
    oy = (32 - nh) // 2
    ox = (64 - nw) // 2
    canv_aspect[oy:oy + nh, ox:ox + nw] = rs_aspect

    rs_eq = np.asarray(pil_patch.resize((52, 20), Image.Resampling.BILINEAR), dtype=np.float32)
    canv_eq = np.full((32, 64), bg_med, dtype=np.float32)
    canv_eq[6:26, 6:58] = rs_eq

    return np.clip(np.round(canv_aspect), 0, 255).astype(np.uint8), np.clip(np.round(canv_eq), 0, 255).astype(np.uint8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    holdout_p = OUT_DIR / "holdout_locked.npz"
    if holdout_p.exists():
        mode = stat.S_IMODE(os.stat(holdout_p).st_mode)
        raise RuntimeError(f"Refusing to overwrite existing sealed DS-060 holdout ({oct(mode)})")

    parquet_hashes: Dict[str, str] = {}
    records: List[Dict[str, object]] = []
    split_priority = {"train": 0, "validation": 1, "test": 2}

    for pf in sorted(RAW_PARQUET_DIR.glob("*.parquet")):
        parquet_hashes[pf.name] = sha256_bytes(pf.read_bytes())
        orig_sp = pf.name.split("-")[0]
        tbl = pq.read_table(pf)
        imgs = tbl["image"].to_pylist()
        gts = tbl["ground_truth"].to_pylist()
        for local_i, (im_dict, gt_str) in enumerate(zip(imgs, gts)):
            raw_b = im_dict["bytes"]
            b_sha = sha256_bytes(raw_b)
            pil_gray = Image.open(io.BytesIO(raw_b)).convert("L")
            gray = np.asarray(pil_gray, dtype=np.uint8)
            pix_sha = sha256_bytes(gray.tobytes())
            H, W = gray.shape

            dh_h_arr = np.asarray(pil_gray.resize((17, 16), Image.Resampling.BILINEAR), dtype=np.float32)
            dh_h = (dh_h_arr[:, 1:] > dh_h_arr[:, :-1]).astype(np.uint8).reshape(-1)
            dh_v_arr = np.asarray(pil_gray.resize((16, 17), Image.Resampling.BILINEAR), dtype=np.float32)
            dh_v = (dh_v_arr[1:, :] > dh_v_arr[:-1, :]).astype(np.uint8).reshape(-1)
            arr64 = np.asarray(pil_gray.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

            gt = json.loads(gt_str)
            vl = gt.get("valid_line", [])

            masked_gray = gray.copy()
            bg_global = int(np.median(gray))
            menu_phrases: Set[str] = set()
            raw_tokens: Set[str] = set()
            parsed_amounts: List[Dict[str, object]] = []
            seen_cat_dig: Set[Tuple[str, str]] = set()
            cats_present: Set[str] = set()
            dot_sep_votes = 0
            comma_sep_votes = 0

            for line in vl:
                cat = str(line.get("category", ""))
                words = line.get("words", [])
                if not words:
                    continue
                cats_present.add(cat)
                if cat == "menu.nm":
                    nm_txt = re.sub(r"[^a-zA-Z]+", " ", " ".join(str(w.get("text", "")) for w in words)).lower().strip()
                    toks = [t for t in nm_txt.split() if len(t) >= 4 and t not in GENERIC_STOPWORDS]
                    for t in toks:
                        raw_tokens.add(t)
                    if len(toks) >= 2:
                        menu_phrases.add(" ".join(toks[:3]))

                if cat in CAT_TO_IDX:
                    val_words = [w for w in words if not w.get("is_key", 0)]
                    if not val_words:
                        continue
                    xs: List[int] = []
                    ys: List[int] = []
                    for w in val_words:
                        q = w.get("quad", {})
                        for kx in ("x1", "x2", "x3", "x4"):
                            if kx in q:
                                xs.append(int(q[kx]))
                        for ky in ("y1", "y2", "y3", "y4"):
                            if ky in q:
                                ys.append(int(q[ky]))
                    if xs and ys:
                        bx0, bx1 = max(0, min(xs)), min(W, max(xs))
                        by0, by1 = max(0, min(ys)), min(H, max(ys))
                        if bx1 > bx0 and by1 > by0:
                            masked_gray[by0:by1, bx0:bx1] = bg_global
                    else:
                        continue

                    txt = "".join(str(w.get("text", "")) for w in val_words).strip()
                    if "." in txt:
                        dot_sep_votes += 1
                    if "," in txt:
                        comma_sep_votes += 1
                    cleaned = re.sub(r"^(rp\.?|idr)\s*", "", txt, flags=re.I)
                    if "-" in cleaned or "(" in cleaned or "%" in cleaned:
                        continue
                    digits = re.sub(r"[,\.]", "", cleaned)
                    if digits.isdigit() and 3 <= len(digits) <= 5 and not digits.startswith("0"):
                        val = int(digits)
                        if val > 0 and (cat, digits) not in seen_cat_dig:
                            seen_cat_dig.add((cat, digits))
                            bw = max(1, bx1 - bx0)
                            bh = max(1, by1 - by0)
                            if bw >= 8 and bh >= 6:
                                c_asp, c_eq = extract_crops_32x64(gray, bx0, by0, bx1, by1)
                                parsed_amounts.append({
                                    "category": cat,
                                    "cat_idx": CAT_TO_IDX[cat],
                                    "digits": digits,
                                    "val_int": val,
                                    "length": len(digits),
                                    "mod1000": int(val % 1000 == 0),
                                    "mod500": int(val % 500 == 0),
                                    "bbox": (bx0, by0, bx1, by1),
                                    "aspect_wh": float(bw) / float(bh),
                                    "rel_y": 0.5 * float(by0 + by1) / float(max(H, 1)),
                                    "crop_aspect_32x64": c_asp,
                                    "crop_width_eq_32x64": c_eq,
                                    "crop_sha256": sha256_bytes(c_asp.tobytes()),
                                })

            m_small = np.asarray(Image.fromarray(masked_gray).resize((16, 32), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            ink_map = np.abs(m_small - float(np.median(m_small)))
            row_prof = ink_map.mean(axis=1).reshape(16, 2).mean(axis=1)
            col_prof = ink_map.mean(axis=0).reshape(8, 2).mean(axis=1)
            prof24 = np.concatenate([row_prof, col_prof], axis=0)
            prof24 = prof24 / (float(np.linalg.norm(prof24)) + 1e-8)

            sep_is_dot = int(dot_sep_votes >= comma_sep_votes)
            schema_key = (
                int("menu.unitprice" in cats_present),
                int("sub_total.subtotal_price" in cats_present),
                int("sub_total.tax_price" in cats_present),
                int("sub_total.service_price" in cats_present),
                sep_is_dot,
            )
            aspect_hw = float(H) / float(max(W, 1))
            asp_bin = 0 if aspect_hw < 1.35 else (1 if aspect_hw < 1.75 else 2)
            template_group_id = schema_key[2] * 12 + schema_key[3] * 6 + sep_is_dot * 3 + asp_bin

            records.append({
                "global_idx": len(records),
                "parquet_file": pf.name,
                "orig_split": orig_sp,
                "orig_priority": split_priority[orig_sp],
                "local_idx": local_i,
                "bytes_sha256": b_sha,
                "pixel_sha256": pix_sha,
                "W": W,
                "H": H,
                "aspect_hw": aspect_hw,
                "dhash_h": dh_h,
                "dhash_v": dh_v,
                "arr64": arr64,
                "menu_phrases": menu_phrases,
                "raw_tokens": raw_tokens,
                "price_set": frozenset(a["digits"] for a in parsed_amounts),
                "parsed_amounts": parsed_amounts,
                "schema_key": schema_key,
                "prof24": prof24,
                "template_group_id": template_group_id,
            })

    N = len(records)
    assert N == 1000, f"Expected 1000 CORD-v2 rows, got {N}"

    phrase_df = Counter(ph for r in records for ph in r["menu_phrases"])  # type: ignore[union-attr]
    token_df = Counter(tk for r in records for tk in r["raw_tokens"])  # type: ignore[union-attr]
    for r in records:
        r["rare_phrases"] = {ph for ph in r["menu_phrases"] if 2 <= phrase_df[ph] <= 12}  # type: ignore[union-attr]
        r["dist_tokens"] = {tk for tk in r["raw_tokens"] if 2 <= token_df[tk] <= 20}  # type: ignore[union-attr]

    uf = UnionFind(N)
    dup_uf = UnionFind(N)

    layer1_edges: List[Tuple[int, int]] = []
    layer2_edges: List[Tuple[int, int, int, float]] = []
    layer2_confirmed_same_receipt: List[Tuple[int, int, int, float]] = []
    layer3_edges: List[Tuple[int, int]] = []
    layer4_edges: List[Tuple[int, int]] = []

    dh_h_mat = np.stack([r["dhash_h"] for r in records], axis=0)
    dh_v_mat = np.stack([r["dhash_v"] for r in records], axis=0)
    prof_mat = np.stack([r["prof24"] for r in records], axis=0)

    for i in range(N):
        ri = records[i]
        d_h = np.sum(dh_h_mat[i + 1:] != dh_h_mat[i], axis=1)
        d_v = np.sum(dh_v_mat[i + 1:] != dh_v_mat[i], axis=1)
        cos_p = prof_mat[i + 1:] @ prof_mat[i]
        for off in range(N - i - 1):
            j = i + 1 + off
            rj = records[j]

            if ri["bytes_sha256"] == rj["bytes_sha256"] or ri["pixel_sha256"] == rj["pixel_sha256"]:
                layer1_edges.append((i, j))
                uf.union(i, j)
                dup_uf.union(i, j)

            min_dh = int(min(d_h[off], d_v[off]))
            if min_dh <= 20:
                ncc = multi_shift_ncc(ri["arr64"], rj["arr64"], max_shift=2)  # type: ignore[arg-type]
                layer2_edges.append((i, j, min_dh, round(ncc, 4)))
                uf.union(i, j)
                ps_i: Set[str] = set(ri["price_set"])  # type: ignore[arg-type]
                ps_j: Set[str] = set(rj["price_set"])  # type: ignore[arg-type]
                p_jacc = len(ps_i & ps_j) / max(1, len(ps_i | ps_j)) if (ps_i or ps_j) else 0.0
                if ncc >= 0.96 or p_jacc >= 0.80 or min_dh <= 10:
                    layer2_confirmed_same_receipt.append((i, j, min_dh, round(ncc, 4)))
                    dup_uf.union(i, j)

            rp_i: Set[str] = ri["rare_phrases"]  # type: ignore[assignment]
            rp_j: Set[str] = rj["rare_phrases"]  # type: ignore[assignment]
            dt_i: Set[str] = ri["dist_tokens"]  # type: ignore[assignment]
            dt_j: Set[str] = rj["dist_tokens"]  # type: ignore[assignment]
            shared_dt = len(dt_i & dt_j)
            tok_jacc = shared_dt / max(1, len(dt_i | dt_j)) if (dt_i and dt_j) else 0.0
            if (rp_i & rp_j) or (shared_dt >= 2 and tok_jacc >= 0.35):
                layer3_edges.append((i, j))
                uf.union(i, j)

            if (
                ri["schema_key"] == rj["schema_key"]
                and abs(float(ri["aspect_hw"]) - float(rj["aspect_hw"])) <= 0.15  # type: ignore[arg-type]
                and float(cos_p[off]) >= 0.992
            ):
                layer4_edges.append((i, j))
                uf.union(i, j)

    dup_groups: Dict[int, List[int]] = defaultdict(list)
    for i in range(N):
        dup_groups[dup_uf.find(i)].append(i)
    canonical_receipt_indices: Set[int] = set()
    for members in dup_groups.values():
        members_sorted = sorted(members, key=lambda idx: (int(records[idx]["orig_priority"]), idx))  # type: ignore[arg-type]
        canonical_receipt_indices.add(members_sorted[0])

    comp_all_members: Dict[int, List[int]] = defaultdict(list)
    comp_canon_members: Dict[int, List[int]] = defaultdict(list)
    for i in range(N):
        root = uf.find(i)
        comp_all_members[root].append(i)
        if i in canonical_receipt_indices:
            comp_canon_members[root].append(i)

    active_roots = sorted(
        [r for r, c_list in comp_canon_members.items() if sum(len(records[i]["parsed_amounts"]) for i in c_list) > 0]  # type: ignore[arg-type]
    )
    root_to_cid = {r: cid for cid, r in enumerate(active_roots)}

    split_names = ("dev_fit", "dev_cal", "dev_conformal", "dev_eval", "holdout_locked")
    cluster_split: Dict[int, str] = {}
    free_clusters: List[Tuple[int, int, int, str]] = []

    pinned_val_clusters = 0
    pinned_val_amounts = 0
    total_amounts_active = 0

    for r in active_roots:
        cid = root_to_cid[r]
        all_m = comp_all_members[r]
        can_m = comp_canon_members[r]
        amts = [a for idx in can_m for a in records[idx]["parsed_amounts"]]  # type: ignore[union-attr]
        total_amounts_active += len(amts)
        touches_val = any(records[idx]["orig_split"] == "validation" for idx in all_m)
        if touches_val:
            cluster_split[cid] = "dev_fit"
            pinned_val_clusters += 1
            pinned_val_amounts += len(amts)
        else:
            has_ts = int(any(a["category"] in ("sub_total.tax_price", "sub_total.service_price") for a in amts))
            sz_bin = 0 if len(amts) <= 3 else (1 if len(amts) <= 7 else 2)
            min_sha = min(str(records[idx]["bytes_sha256"]) for idx in can_m)
            hkey = sha256_bytes(f"DS060_CORDV2_4LAYER_V1|{min_sha}".encode("utf-8"))
            free_clusters.append((has_ts, sz_bin, cid, hkey))

    target_shares = {
        "dev_fit": 0.46,
        "dev_cal": 0.16,
        "dev_conformal": 0.12,
        "dev_eval": 0.13,
        "holdout_locked": 0.13,
    }
    target_amts = {k: target_shares[k] * total_amounts_active for k in split_names}
    cur_amts = {k: 0 for k in split_names}
    cur_amts["dev_fit"] = pinned_val_amounts

    strata: Dict[Tuple[int, int], List[Tuple[int, str]]] = defaultdict(list)
    for has_ts, sz_bin, cid, hkey in free_clusters:
        strata[(has_ts, sz_bin)].append((cid, hkey))

    cycle_order = ("dev_eval", "holdout_locked", "dev_conformal", "dev_cal", "dev_fit")
    for st_key in sorted(strata.keys(), reverse=True):
        grp = sorted(strata[st_key], key=lambda x: x[1])
        for cid, _ in grp:
            r = active_roots[cid]
            n_a = sum(len(records[idx]["parsed_amounts"]) for idx in comp_canon_members[r])  # type: ignore[arg-type]
            best_sp = max(
                cycle_order,
                key=lambda sp: (target_amts[sp] - cur_amts[sp]) / max(target_amts[sp], 1.0),
            )
            cluster_split[cid] = best_sp
            cur_amts[best_sp] += n_a

    vertex_split: Dict[int, str] = {}
    for r in active_roots:
        cid = root_to_cid[r]
        sp = cluster_split[cid]
        for idx in comp_all_members[r]:
            vertex_split[idx] = sp

    cross_edges_l1 = sum(1 for u, v in layer1_edges if vertex_split.get(u) != vertex_split.get(v))
    cross_edges_l2 = sum(1 for u, v, _, _ in layer2_edges if vertex_split.get(u) != vertex_split.get(v))
    cross_edges_l3 = sum(1 for u, v in layer3_edges if vertex_split.get(u) != vertex_split.get(v))
    cross_edges_l4 = sum(1 for u, v in layer4_edges if vertex_split.get(u) != vertex_split.get(v))
    total_cross_edges = cross_edges_l1 + cross_edges_l2 + cross_edges_l3 + cross_edges_l4
    assert total_cross_edges == 0, f"FATAL: cross-split edges detected: {total_cross_edges}"

    split_manifest: Dict[str, object] = {}
    split_sets: Dict[str, Dict[str, Set[object]]] = {
        sp: {"cluster_id": set(), "receipt_sha": set(), "crop_sha": set()} for sp in split_names
    }
    max_cluster_amts = 0

    for sp in split_names:
        c_asp_list: List[np.ndarray] = []
        c_eq_list: List[np.ndarray] = []
        digits_list: List[str] = []
        val_list: List[int] = []
        len_list: List[int] = []
        cat_idx_list: List[int] = []
        cat_str_list: List[str] = []
        m1000_list: List[int] = []
        m500_list: List[int] = []
        asp_wh_list: List[float] = []
        rel_y_list: List[float] = []
        cid_list: List[int] = []
        rec_idx_list: List[int] = []
        tmpl_list: List[int] = []
        prim1_list: List[int] = []
        rec_sha_list: List[str] = []
        crop_sha_list: List[str] = []

        n_receipts_sp = 0
        orig_split_counts: Counter = Counter()

        for r in active_roots:
            cid = root_to_cid[r]
            if cluster_split[cid] != sp:
                continue
            can_m = comp_canon_members[r]
            cl_amts_count = 0
            for ridx in can_m:
                rec = records[ridx]
                amts = rec["parsed_amounts"]  # type: ignore[assignment]
                if not amts:
                    continue
                n_receipts_sp += 1
                orig_split_counts[str(rec["orig_split"])] += 1
                if sp != "dev_fit":
                    assert rec["orig_split"] != "validation", f"DS-022 validation leaked into {sp}!"

                ranked_idx = sorted(
                    range(len(amts)),
                    key=lambda k: sha256_bytes(f"PRIM1|{rec['bytes_sha256']}|{k}".encode("utf-8")),
                )
                prim_k = ranked_idx[0]

                for k, a in enumerate(amts):
                    cl_amts_count += 1
                    c_asp_list.append(a["crop_aspect_32x64"])
                    c_eq_list.append(a["crop_width_eq_32x64"])
                    digits_list.append(str(a["digits"]))
                    val_list.append(int(a["val_int"]))
                    len_list.append(int(a["length"]))
                    cat_idx_list.append(int(a["cat_idx"]))
                    cat_str_list.append(str(a["category"]))
                    m1000_list.append(int(a["mod1000"]))
                    m500_list.append(int(a["mod500"]))
                    asp_wh_list.append(float(a["aspect_wh"]))
                    rel_y_list.append(float(a["rel_y"]))
                    cid_list.append(cid)
                    rec_idx_list.append(int(ridx))
                    tmpl_list.append(int(rec["template_group_id"]))  # type: ignore[arg-type]
                    prim1_list.append(int(k == prim_k))
                    rec_sha_list.append(str(rec["bytes_sha256"]))
                    crop_sha_list.append(str(a["crop_sha256"]))

                    split_sets[sp]["cluster_id"].add(cid)
                    split_sets[sp]["receipt_sha"].add(str(rec["bytes_sha256"]))
                    split_sets[sp]["crop_sha"].add(str(a["crop_sha256"]))

            if cl_amts_count > max_cluster_amts:
                max_cluster_amts = cl_amts_count

        out_npz = OUT_DIR / f"{sp}.npz"
        np.savez_compressed(
            out_npz,
            crop_aspect_u8=np.stack(c_asp_list, axis=0).astype(np.uint8),
            crop_width_eq_u8=np.stack(c_eq_list, axis=0).astype(np.uint8),
            true_str=np.array(digits_list, dtype="<U5"),
            val_int=np.array(val_list, dtype=np.int32),
            true_len=np.array(len_list, dtype=np.int32),
            cat_idx=np.array(cat_idx_list, dtype=np.int32),
            cat_name=np.array(cat_str_list, dtype="<U32"),
            mod1000=np.array(m1000_list, dtype=np.int32),
            mod500=np.array(m500_list, dtype=np.int32),
            aspect_wh=np.array(asp_wh_list, dtype=np.float32),
            rel_y=np.array(rel_y_list, dtype=np.float32),
            cluster_id=np.array(cid_list, dtype=np.int32),
            receipt_global_idx=np.array(rec_idx_list, dtype=np.int32),
            template_group_id=np.array(tmpl_list, dtype=np.int32),
            is_primary_one_per_receipt=np.array(prim1_list, dtype=np.int32),
            receipt_sha256=np.array(rec_sha_list, dtype="<U64"),
            crop_sha256=np.array(crop_sha_list, dtype="<U64"),
        )
        npz_sha = sha256_bytes(out_npz.read_bytes())
        npz_size = out_npz.stat().st_size
        if sp == "holdout_locked":
            os.chmod(out_npz, 0o400)
            assert stat.S_IMODE(os.stat(out_npz).st_mode) == 0o400

        cat_cnt = Counter(cat_str_list)
        n_sp = len(digits_list)
        split_manifest[sp] = {
            "n_clusters": len(split_sets[sp]["cluster_id"]),
            "n_unique_canonical_receipts": n_receipts_sp,
            "n_amounts": n_sp,
            "mod1000_pct": round(100.0 * sum(m1000_list) / max(n_sp, 1), 4),
            "mod500_pct": round(100.0 * sum(m500_list) / max(n_sp, 1), 4),
            "non_round500_pct": round(100.0 * (n_sp - sum(m500_list)) / max(n_sp, 1), 4),
            "n_tax_and_service_amounts": int(cat_cnt["sub_total.tax_price"] + cat_cnt["sub_total.service_price"]),
            "category_counts": dict(sorted(cat_cnt.items())),
            "length_counts": dict(sorted(Counter(len_list).items())),
            "orig_cord_split_receipt_counts": dict(sorted(orig_split_counts.items())),
            "npz_sha256_pre_seal": npz_sha,
            "npz_bytes": npz_size,
            "mode_octal": oct(stat.S_IMODE(os.stat(out_npz).st_mode)),
        }

    pairwise_intersections: Dict[str, Dict[str, int]] = {}
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1:]:
            pk = f"{s1}__vs__{s2}"
            c_ov = len(split_sets[s1]["cluster_id"] & split_sets[s2]["cluster_id"])
            r_ov = len(split_sets[s1]["receipt_sha"] & split_sets[s2]["receipt_sha"])
            p_ov = len(split_sets[s1]["crop_sha"] & split_sets[s2]["crop_sha"])
            assert c_ov == 0 and r_ov == 0 and p_ov == 0, f"Overlap on {pk}: {c_ov}, {r_ov}, {p_ov}"
            pairwise_intersections[pk] = {
                "cluster_id_overlap": c_ov,
                "receipt_sha256_overlap": r_ov,
                "crop_sha256_overlap": p_ov,
            }

    cert = {
        "dataset_id": "DS-060",
        "dataset_identity_statement": (
            "Communication benchmark derived by cropping, deduplicating, and 4-layer cluster-isolating "
            "L in {3,4,5} positive integer Rupiah amounts (100..99,999; 99,900-string vocabulary) from "
            "public CC-BY-4.0 naver-clova-ix/cord-v2 (1,000 raw receipts). Not newly photographed images."
        ),
        "source_url": "https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        "license": "CC-BY-4.0",
        "raw_parquet_sha256": parquet_hashes,
        "historical_ds022_isolation": {
            "ds022_usage_in_R005_EXP4": "Tabular JSON stress test on official validation 100 receipts (holdout test 100 untouched)",
            "pinned_validation_touching_clusters_to_dev_fit": pinned_val_clusters,
            "n_amount_bearing_validation_receipts_in_dev_fit": int(split_manifest["dev_fit"]["orig_cord_split_receipt_counts"].get("validation", 0)),
            "pinned_validation_touching_amounts_to_dev_fit": pinned_val_amounts,
            "validation_receipts_outside_dev_fit": 0,
        },
        "four_layer_leakage_graph_audit": {
            "n_raw_receipt_rows": N,
            "n_unique_bytes_sha256": len({r["bytes_sha256"] for r in records}),
            "layer1_exact_duplicate_edges": len(layer1_edges),
            "layer2_dhash256_le20_edges": len(layer2_edges),
            "layer2_confirmed_same_physical_receipt_edges_purged": len(layer2_confirmed_same_receipt),
            "n_canonical_nonduplicate_receipts": len(canonical_receipt_indices),
            "n_amount_bearing_L3to5_canonical_receipts_in_splits": int(sum(v["n_unique_canonical_receipts"] for v in split_manifest.values())),
            "n_canonical_receipts_without_eligible_L3to5_amounts_skipped": int(len(canonical_receipt_indices) - sum(v["n_unique_canonical_receipts"] for v in split_manifest.values())),
            "layer3_store_menu_vocab_edges": len(layer3_edges),
            "layer4_masked_layout_template_edges": len(layer4_edges),
            "n_active_4layer_connected_clusters": len(active_roots),
            "total_deduped_L3to5_amounts": total_amounts_active,
            "max_single_cluster_amount_share_pct": round(100.0 * max_cluster_amts / max(total_amounts_active, 1), 4),
            "N_confirmed_cross_split_edges": total_cross_edges,
            "cross_split_edges_by_layer": {
                "layer1_exact": cross_edges_l1,
                "layer2_dhash256_le20": cross_edges_l2,
                "layer3_store_vocab": cross_edges_l3,
                "layer4_masked_template": cross_edges_l4,
            },
        },
        "price_categories": list(PRICE_CATS),
        "splits": split_manifest,
        "pairwise_10_split_intersections": pairwise_intersections,
    }

    PUBLIC_CERT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PUBLIC_CERT_PATH.write_text(json.dumps(cert, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[DS-060 STAGED & 4-LAYER VERIFIED] {PUBLIC_CERT_PATH}")


if __name__ == "__main__":
    main()
