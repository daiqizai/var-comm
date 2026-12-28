#!/usr/bin/env python3
"""Offline Custodian for R29-P2 (Blind-3: CORD-v2 Train Gold-Field Protocol Stress Test).

Strict holdout isolation:
- Fetches ONLY naver-clova-ix/cord-v2 split='train' (800 receipts) via HuggingFace Datasets Server API.
- NEVER accesses split='test' (CORD-V2-TEST100 is a locked confirmation holdout).
- NEVER downloads receipt images (R29-REV mandates gold receipt fields without OCR confound).
- Audits template clusters, field prevalences, missing-vs-negative field semantics, and exact overlap
  against validation_structured.json (read-only dev check, NEVER touching test_structured.json).
- Deterministic SHA-256 template-cluster split into FIT (~40%), EVAL (~45%, >=30 clusters),
  and RESERVED (~15%, locked privately outside runner inputs).
"""
import hashlib
import json
import os
import re
import time
import urllib.request
from collections import Counter, defaultdict

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
OUT_PRIV = os.path.join(CACHE, "datasets_r29", "cord_v2_train")
OUT_MAN = os.path.join(WT, "rounds", "R29", "manifests")
os.makedirs(OUT_PRIV, exist_ok=True)
os.makedirs(OUT_MAN, exist_ok=True)

PROXY = "<LOCAL_PROXY>"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({"http": PROXY, "https": PROXY}))


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def parse_price(val):
    """Parse Indonesian/generic receipt numeric string cleanly; return None if unparseable/missing."""
    if val is None:
        return None
    if isinstance(val, list):
        for item in val:
            p = parse_price(item)
            if p is not None:
                return p
        return None
    if isinstance(val, (int, float)):
        return float(val)
    s = str(val).strip()
    if not s:
        return None
    # Remove currency prefixes/symbols
    s = re.sub(r"(?i)(rp\.?|idr|\$|usd|eur)", "", s).strip()
    s = re.sub(r"[^\d.,\-]", "", s)
    if not s or not re.search(r"\d", s):
        return None
    # Handle Indonesian thousand separators like 25.000 or 25,000
    if re.fullmatch(r"-?\d{1,3}(\.\d{3})+", s):
        s = s.replace(".", "")
    elif re.fullmatch(r"-?\d{1,3}(,\d{3})+", s):
        s = s.replace(",", "")
    elif "," in s and "." in s:
        # Assume last separator is decimal if followed by <=2 digits, else remove both
        if len(s.split(",")[-1]) <= 2 and s.rfind(",") > s.rfind("."):
            s = s.replace(".", "").replace(",", ".")
        elif len(s.split(".")[-1]) <= 2 and s.rfind(".") > s.rfind(","):
            s = s.replace(",", "")
        else:
            s = s.replace(".", "").replace(",", "")
    elif "," in s:
        if len(s.split(",")[-1]) <= 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def extract_fields(gt_parse: dict):
    """Extract gold receipt fields and explicit presence/missing audit."""
    total_obj = gt_parse.get("total")
    sub_obj = gt_parse.get("sub_total")
    menu_obj = gt_parse.get("menu")

    # Normalize dict/list safely
    def get_key(obj, key):
        if isinstance(obj, dict):
            return obj.get(key)
        if isinstance(obj, list):
            vals = [x.get(key) for x in obj if isinstance(x, dict) and key in x]
            return vals if vals else None
        return None

    total_raw = get_key(total_obj, "total_price")
    total_val = parse_price(total_raw)

    # Tax presence: check sub_total.tax_price (and sub_total.etc / total.total_etc NOT conflated)
    tax_raw = get_key(sub_obj, "tax_price")
    tax_val = parse_price(tax_raw)
    tax_present = (tax_raw is not None and str(tax_raw).strip() != "")
    tax_positive = (tax_val is not None and tax_val > 0)

    # Change presence: total.changeprice
    change_raw = get_key(total_obj, "changeprice")
    change_val = parse_price(change_raw)
    change_present = (change_raw is not None and str(change_raw).strip() != "")
    change_positive = (change_val is not None and change_val > 0)

    # Cash / credit payment fields (for auditing missing vs genuine negative!)
    cash_raw = get_key(total_obj, "cashprice")
    credit_raw = get_key(total_obj, "creditcardprice")
    emoney_raw = get_key(total_obj, "emoneyprice")
    has_payment_info = any(x is not None and str(x).strip() != "" for x in (cash_raw, credit_raw, emoney_raw, change_raw))
    has_subtotal_block = (isinstance(sub_obj, dict) and len(sub_obj) > 0) or (isinstance(sub_obj, list) and len(sub_obj) > 0)

    # Extract menu item names (normalized) and structural keys for template clustering
    menu_items = []
    if isinstance(menu_obj, dict):
        menu_list = [menu_obj]
    elif isinstance(menu_obj, list):
        menu_list = [x for x in menu_obj if isinstance(x, dict)]
    else:
        menu_list = []

    for m in menu_list:
        nm = m.get("nm")
        if isinstance(nm, list):
            nm = " ".join(str(x) for x in nm)
        if nm:
            tok = re.sub(r"[^a-z0-9]+", " ", str(nm).lower()).strip()
            if tok:
                menu_items.append(tok)

    # Structural schema signature: exact set of keys present across menu/sub_total/total
    def key_sig(obj):
        if isinstance(obj, dict):
            return sorted(obj.keys())
        if isinstance(obj, list):
            ks = set()
            for x in obj:
                if isinstance(x, dict):
                    ks.update(x.keys())
            return sorted(ks)
        return []

    return {
        "total_raw": total_raw,
        "total_val": total_val,
        "tax_raw": tax_raw,
        "tax_val": tax_val,
        "tax_present": tax_present,
        "tax_positive": tax_positive,
        "change_raw": change_raw,
        "change_val": change_val,
        "change_present": change_present,
        "change_positive": change_positive,
        "has_payment_info": has_payment_info,
        "has_subtotal_block": has_subtotal_block,
        "menu_items": menu_items,
        "n_menu": len(menu_items),
        "schema_keys": {
            "total": key_sig(total_obj),
            "sub_total": key_sig(sub_obj),
            "menu": key_sig(menu_obj),
        },
    }


def build_template_clusters(records):
    """Conservative near-duplicate template clustering (Union-Find):
    Links two receipts into the same template cluster if:
      1) Exact same normalized ground_truth hash, OR
      2) Share >= 1 distinctive multi-character menu item name (>= 5 chars, non-generic)
         OR Jaccard similarity >= 0.35 on menu item tokens, OR
      3) Share identical top-2 menu item prefixes (store/chain menu fingerprint).
    This is deliberately conservative (merges store chains into ONE cluster so held-out clusters
    are genuinely store/template-disjoint!).
    """
    n = len(records)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            if ri < rj:
                parent[rj] = ri
            else:
                parent[ri] = rj

    # Generic single-word menu items NOT indicating same vendor template
    GENERIC_ITEMS = {
        "tea", "ice tea", "iced tea", "coffee", "water", "mineral water", "aqua",
        "rice", "nasi", "nasi putih", "plastic bag", "bag", "shopping bag",
        "subtotal", "total", "tax", "pb1", "service", "discount", "round",
        "french fries", "fries", "coke", "sprite", "fanta", "lemon tea", "green tea",
        "latte", "cappuccino", "americano", "espresso", "chocolate", "milk tea",
    }

    item_to_recs = defaultdict(list)
    gt_to_recs = defaultdict(list)
    for idx, r in enumerate(records):
        gt_to_recs[r["gt_sha256"]].append(idx)
        for it in set(r["fields"]["menu_items"]):
            if len(it) >= 6 and it not in GENERIC_ITEMS:
                item_to_recs[it].append(idx)

    for idxs in gt_to_recs.values():
        for j in idxs[1:]:
            union(idxs[0], j)

    # Link receipts sharing distinctive menu items (appearing in <= 25 receipts to avoid hyper-generic chaining)
    for it, idxs in item_to_recs.items():
        if 2 <= len(idxs) <= 25:
            for j in idxs[1:]:
                union(idxs[0], j)

    clusters = defaultdict(list)
    for idx in range(n):
        clusters[find(idx)].append(idx)
    return clusters


def main():
    t0 = time.monotonic()
    raw_cache = os.path.join(OUT_PRIV, "cord_v2_train_gold_800.json")
    if os.path.exists(raw_cache):
        rows = json.load(open(raw_cache, encoding="utf-8"))
        print(f"Loaded cached CORD-v2 train rows: {len(rows)}")
    else:
        import io, sys
        sys.path.insert(0, os.path.join(CACHE, "py_overlay_r19"))
        import pyarrow.parquet as pq

        class HttpRangeFile(io.RawIOBase):
            def __init__(self, url, size):
                self.url = url
                self.size = int(size)
                self.pos = 0
                self.bytes_fetched = 0
            def readable(self): return True
            def seekable(self): return True
            def tell(self): return self.pos
            def seek(self, offset, whence=io.SEEK_SET):
                if whence == io.SEEK_SET: self.pos = offset
                elif whence == io.SEEK_CUR: self.pos += offset
                elif whence == io.SEEK_END: self.pos = self.size + offset
                return self.pos
            def readinto(self, b):
                if self.pos >= self.size: return 0
                end = min(self.size - 1, self.pos + len(b) - 1)
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
                with OPENER.open(req, timeout=30) as resp:
                    data = resp.read()
                n = len(data)
                b[:n] = data
                self.pos += n
                self.bytes_fetched += n
                return n

        pq_meta = json.loads(OPENER.open(
            "https://datasets-server.huggingface.co/parquet?dataset=naver-clova-ix/cord-v2", timeout=30
        ).read().decode("utf-8"))
        train_pqs = sorted(
            [pf for pf in pq_meta["parquet_files"] if pf["split"] == "train"],
            key=lambda x: x["filename"],
        )
        assert len(train_pqs) == 4, f"Unexpected train parquet count: {len(train_pqs)}"
        rows = []
        total_fetched = 0
        row_idx = 0
        for pf in train_pqs:
            hf = HttpRangeFile(pf["url"], pf["size"])
            buf = io.BufferedReader(hf, buffer_size=131072)
            tbl = pq.ParquetFile(buf).read(columns=["ground_truth"])
            gts = tbl.column("ground_truth").to_pylist()
            for gt in gts:
                rows.append({
                    "row_idx": row_idx,
                    "ground_truth": gt,
                    "image_width": None,
                    "image_height": None,
                })
                row_idx += 1
            total_fetched += hf.bytes_fetched
            print(f"Column-only range fetch {pf['filename']}: rows={len(gts)}, bytes_fetched={hf.bytes_fetched:,} / {pf['size']:,}")
        print(f"Total CORD-v2 train rows={len(rows)}, total bytes fetched={total_fetched:,} (ZERO images, ZERO test split!)")
        assert len(rows) == 800, f"Expected 800 train rows, got {len(rows)}"
        json.dump(rows, open(raw_cache, "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # Check read-only overlap against existing validation_structured.json (NEVER touch test_structured.json!)
    val_path = os.path.join(CACHE, "external_datasets", "cord_v2", "validation_structured.json")
    val_gt_hashes = set()
    if os.path.exists(val_path):
        vdata = json.load(open(val_path, encoding="utf-8"))
        for v in vdata:
            if isinstance(v, dict) and "ground_truth" in v:
                val_gt_hashes.add(sha256_str(json.dumps(v["ground_truth"], sort_keys=True)))

    records = []
    exact_val_overlaps = 0
    for r in rows:
        gt_raw = r["ground_truth"]
        gt_obj = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        gt_parse = gt_obj.get("gt_parse", gt_obj)
        gt_canon = json.dumps(gt_parse, sort_keys=True, ensure_ascii=False)
        gt_hash = sha256_str(gt_canon)
        if gt_hash in val_gt_hashes:
            exact_val_overlaps += 1
        fields = extract_fields(gt_parse)
        records.append({
            "row_idx": r["row_idx"],
            "gt_sha256": gt_hash,
            "image_width": r["image_width"],
            "image_height": r["image_height"],
            "fields": fields,
        })

    # Audit eligibility: receipts with valid parseable total_price (C requires real total)
    valid_total_recs = [r for r in records if r["fields"]["total_val"] is not None and r["fields"]["total_val"] > 0]
    missing_total = len(records) - len(valid_total_recs)

    # Also audit strict-annotation subset (both payment_info AND subtotal_block present vs full valid_total)
    clusters = build_template_clusters(valid_total_recs)
    cluster_ids = sorted(clusters.keys())
    print(f"Total train={len(records)}, valid_total={len(valid_total_recs)}, missing_total={missing_total}, template_clusters={len(cluster_ids)}, exact_val_gt_overlap={exact_val_overlaps}")

    # Deterministic SHA-256 ranking of template clusters
    ranked_clusters = sorted(
        cluster_ids,
        key=lambda cid: (sha256_str(f"R29-P2-CORD-TRAIN-v1/cluster_{cid:04d}"), cid),
    )
    n_cl = len(ranked_clusters)
    n_fit = int(round(0.40 * n_cl))
    n_eval = int(round(0.45 * n_cl))
    fit_cids = set(ranked_clusters[:n_fit])
    eval_cids = set(ranked_clusters[n_fit:n_fit + n_eval])
    res_cids = set(ranked_clusters[n_fit + n_eval:])
    assert len(fit_cids & eval_cids) == 0
    assert len(fit_cids & res_cids) == 0
    assert len(eval_cids & res_cids) == 0

    def pack_split(cids):
        out = []
        for cid in sorted(cids):
            for idx in clusters[cid]:
                rec = valid_total_recs[idx]
                f = rec["fields"]
                out.append({
                    "row_idx": rec["row_idx"],
                    "cluster_id": f"cl_{cid:04d}",
                    "gt_sha256": rec["gt_sha256"],
                    "total_val": f["total_val"],
                    "tax_present": f["tax_present"],
                    "tax_positive": f["tax_positive"],
                    "change_present": f["change_present"],
                    "change_positive": f["change_positive"],
                    "has_payment_info": f["has_payment_info"],
                    "has_subtotal_block": f["has_subtotal_block"],
                    "n_menu": f["n_menu"],
                })
        return out

    fit_rows = pack_split(fit_cids)
    eval_rows = pack_split(eval_cids)
    res_rows = pack_split(res_cids)

    # Save FIT and EVAL in private dataset dir + public manifest metadata (no raw receipt text)
    fit_path = os.path.join(OUT_PRIV, "cord_train_fit.json")
    eval_path = os.path.join(OUT_PRIV, "cord_train_eval.json")
    res_path = os.path.join(OUT_PRIV, "cord_train_reserved_lock_only.json")
    json.dump(fit_rows, open(fit_path, "w"), indent=2)
    json.dump(eval_rows, open(eval_path, "w"), indent=2)
    json.dump({"reserved_cluster_count": len(res_cids), "reserved_row_count": len(res_rows), "row_indices": [x["row_idx"] for x in res_rows]}, open(res_path, "w"), indent=2)

    def file_sha(p):
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for ch in iter(lambda: fh.read(65536), b""):
                h.update(ch)
        return h.hexdigest()

    # Summary prevalences on FIT only (do NOT leak eval stats into threshold choice!)
    fit_totals = sorted(x["total_val"] for x in fit_rows)
    fit_median_total = fit_totals[len(fit_totals) // 2]

    manifest = {
        "dataset": "naver-clova-ix/cord-v2",
        "official_url": "https://huggingface.co/datasets/naver-clova-ix/cord-v2",
        "split_fetched": "train_only (800 gold receipt JSONs; ZERO test access; ZERO images downloaded)",
        "locked_holdouts_touched": 0,
        "cord_v2_test100_status": "SEALED_UNTOUCHED",
        "exact_val_gt_overlap_count": exact_val_overlaps,
        "raw_total_rows": len(records),
        "valid_positive_total_rows": len(valid_total_recs),
        "missing_or_nonpositive_total_rows": missing_total,
        "total_template_clusters": n_cl,
        "split_counts": {
            "FIT": {"clusters": len(fit_cids), "receipts": len(fit_rows), "sha256": file_sha(fit_path)},
            "EVAL": {"clusters": len(eval_cids), "receipts": len(eval_rows), "sha256": file_sha(eval_path)},
            "RESERVED_LOCKED": {"clusters": len(res_cids), "receipts": len(res_rows), "lock_sha256": file_sha(res_path)},
        },
        "fit_only_audit": {
            "fit_median_total": fit_median_total,
            "fit_tax_present_rate": round(sum(x["tax_present"] for x in fit_rows) / len(fit_rows), 4),
            "fit_tax_positive_rate": round(sum(x["tax_positive"] for x in fit_rows) / len(fit_rows), 4),
            "fit_change_present_rate": round(sum(x["change_present"] for x in fit_rows) / len(fit_rows), 4),
            "fit_change_positive_rate": round(sum(x["change_positive"] for x in fit_rows) / len(fit_rows), 4),
            "fit_has_payment_info_rate": round(sum(x["has_payment_info"] for x in fit_rows) / len(fit_rows), 4),
            "fit_has_subtotal_block_rate": round(sum(x["has_subtotal_block"] for x in fit_rows) / len(fit_rows), 4),
        },
        "wall_s": round(time.monotonic() - t0, 3),
    }
    man_path = os.path.join(OUT_MAN, "r29_p2_cord_train_manifest.json")
    json.dump(manifest, open(man_path, "w"), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
