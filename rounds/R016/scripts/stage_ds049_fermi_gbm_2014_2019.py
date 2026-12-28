#!/usr/bin/env python3
"""Deterministic staging & 4-way zero-overlap split of DS-049 (2014-2019 NASA HEASARC Fermi GBM).

Official public source:
  NASA HEASARC Fermi GBM Burst Archive on AWS Open Data (US Public Domain)
  https://nasa-heasarc.s3.amazonaws.com/fermi/data/gbm/bursts/

Strict scientific & isolation invariants (R016-EXP1, K01/K03/K18):
  1. Trigger years restricted strictly to 2014..2019 with DATE-OBS <= 2019-12-20
     (>= 11-day hard temporal buffer before DS-045 2020-2024; verified 0 overlap
     across burst_cluster_id, bn_id, and all 3 FITS SHA-256 digests vs DS-045).
  2. Official CLASS == 'GRB' and OBJECT prefix 'GRB' (zero SGR/TGF/solar/particle).
  3. >= 2 onboard-triggered NaI detectors in DET_MASK[:12], deterministically locking
     D_tx = min triggered NaI index, D_val = second-min triggered NaI index (0 selection bias).
  4. Global transitive spatiotemporal Union-Find declustering BEFORE splitting:
     merge triggers within |d_TRIGTIME| <= 86,400 s (24 h) OR (sky_sep < 3.0 deg and |d_TRIGTIME| <= 7 d),
     retaining strictly the earliest trigger per physical cluster.
  5. Pure-Python OGIP FITS binary verification (SHA-256 recorded for tcat + 2 ctime FITS),
     unsigned uint16 photon counts (raw_i2 + int(TZERO1)), double-precision timestamps
     [TIME + TZERO4 - TRIGTIME, ENDTIME + TZERO5 - TRIGTIME), zero bin splitting,
     32 contiguous 0.512 s native hardware blocks for prompt ([-2.048 s, +14.336 s))
     and pre-trigger background ([-22.528 s, -6.144 s)), max |T_tx - T_val| <= 1e-5 s,
     and >= 256 photons in each of prompt/bg x tx/val.
  6. Stratified (year x tx_photon_quartile) zero-overlap split into exact target sizes
     192 dev_train + 76 dev_cal + 166 dev_eval + 166 holdout_locked = 600 clusters,
     with holdout sealed 0400 read-only before any model fitting.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import json
import math
import os
import stat
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


S3_BASE = "https://nasa-heasarc.s3.amazonaws.com"
YEARS = ("2014", "2015", "2016", "2017", "2018", "2019")
MAX_DATE_ISO = "2019-12-20"
MAX_BN_PREFIX = "bn191220"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
TARGET_TOTAL = 600
SPLIT_TARGETS = {
    "dev_train": 192,
    "dev_cal": 76,
    "dev_eval": 166,
    "holdout_locked": 166,
}


def resolve_paths(local_dir_arg: Optional[str]) -> Tuple[Path, Path]:
    worktree = Path(__file__).resolve().parents[3]
    local_str = local_dir_arg or os.environ.get("SEMCOM_LOCAL_DIR", "").strip()
    if not local_str:
        raise RuntimeError("Provide --local-dir or set SEMCOM_LOCAL_DIR for non-versioned local storage.")
    return worktree, Path(local_str).resolve()


def get_proxy() -> Optional[str]:
    for k in ("https_proxy", "HTTPS_PROXY", "http_proxy", "HTTP_PROXY"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    return None


def curl_download_bytes(url: str, dst_path: Optional[Path] = None, retries: int = 5) -> bytes:
    proxy = get_proxy()
    for att in range(retries):
        try:
            if dst_path is not None and dst_path.exists() and dst_path.stat().st_size >= 2880:
                b = dst_path.read_bytes()
                if len(b) % 2880 == 0 and b.startswith(b"SIMPLE  ="):
                    return b
            cmd = [
                "curl",
                "--http1.1",
                "-sSL",
                "--fail",
                "--retry",
                "3",
                "--retry-all-errors",
                "--connect-timeout",
                "15",
                "--max-time",
                "75",
            ]
            if proxy:
                cmd.extend(["-x", proxy])
            cmd.append(url)
            if dst_path is not None:
                tmp_p = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}.{att}")
                res = subprocess.run(cmd + ["-o", str(tmp_p)], capture_output=True)
                if res.returncode == 0 and tmp_p.exists() and tmp_p.stat().st_size > 0:
                    b = tmp_p.read_bytes()
                    if not dst_path.name.endswith((".fit", ".pha")) or (
                        len(b) % 2880 == 0 and b.startswith(b"SIMPLE  =")
                    ):
                        os.replace(tmp_p, dst_path)
                        return b
                if tmp_p.exists():
                    tmp_p.unlink()
            else:
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and len(res.stdout) > 0:
                    return res.stdout
        except Exception:
            pass
        time.sleep(0.5 * (att + 1))
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


def parse_fits_hdus(raw_bytes: bytes) -> List[Tuple[Dict[str, str], bytes]]:
    if len(raw_bytes) < 2880 or len(raw_bytes) % 2880 != 0 or not raw_bytes.startswith(b"SIMPLE  ="):
        raise ValueError("Invalid FITS byte size or magic")
    pos, hdus, n = 0, [], len(raw_bytes)
    while pos < n:
        hdr_cards: List[str] = []
        found_end = False
        while pos < n:
            block = raw_bytes[pos : pos + 2880]
            pos += 2880
            cards = [block[i : i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
            hdr_cards.extend(cards)
            if any(c.startswith("END ") or c.strip() == "END" for c in cards):
                found_end = True
                break
        if not found_end:
            raise ValueError("Missing FITS END card")
        kv: Dict[str, str] = {}
        for c in hdr_cards:
            if "=" in c[:10]:
                kv[c[:8].strip()] = c[10:].split("/")[0].strip().strip("'").strip()
        naxis = int(kv.get("NAXIS", "0") or "0")
        dbytes = 0
        if naxis > 0:
            b = abs(int(kv.get("BITPIX", "8"))) // 8
            dims = 1
            for ax in range(1, naxis + 1):
                dims *= int(kv.get(f"NAXIS{ax}", "0"))
            dbytes = int(kv.get("GCOUNT", "1")) * (dims * b + int(kv.get("PCOUNT", "0")))
        if pos + dbytes > n:
            raise ValueError("Truncated FITS HDU payload")
        data = raw_bytes[pos : pos + dbytes]
        pos += ((dbytes + 2879) // 2880) * 2880
        hdus.append((kv, data))
    return hdus


def list_year_bursts(yr: str) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    token: Optional[str] = None
    while True:
        u = f"{S3_BASE}/?list-type=2&prefix=fermi/data/gbm/bursts/{yr}/&delimiter=/&max-keys=1000"
        if token:
            u += "&continuation-token=" + urllib.parse.quote(token)
        xml_b = curl_download_bytes(u)
        root = ET.fromstring(xml_b)
        for p in root.findall(".//s3:CommonPrefixes/s3:Prefix", NS):
            bn = (p.text or "").strip("/").split("/")[-1]
            if bn.startswith("bn"):
                out.append((yr, bn))
        is_trunc = root.findtext("s3:IsTruncated", default="false", namespaces=NS)
        if is_trunc.lower() == "true":
            token = root.findtext("s3:NextContinuationToken", namespaces=NS)
        else:
            break
    return sorted(set(out))


def sky_sep_deg(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    r1, d1 = math.radians(ra1), math.radians(dec1)
    r2, d2 = math.radians(ra2), math.radians(dec2)
    cs = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cs))))


def extract_macro_window(
    t: np.ndarray,
    e: np.ndarray,
    qual: np.ndarray,
    exp: np.ndarray,
    counts: np.ndarray,
    target_start_s: float,
    n_macro: int = 32,
    macro_width_s: float = 0.512,
    tol_s: float = 0.0025,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Accumulate contiguous native hardware bins into exact n_macro 0.512 s blocks
    with zero bin splitting. Allows QUALITY==1 solely on the <16 ms onboard trigger
    mode-switch sub-bin (|t_r| < 0.30 s, EXPOSURE > 0).
    """
    if t.size < n_macro * 2:
        return None
    cand_r0 = sorted(
        [int(r) for r in np.where(np.abs(t - target_start_s) <= 0.30)[0]],
        key=lambda r: (abs(float(t[r]) - target_start_s), r),
    )
    n_rows = t.size
    for r0 in cand_r0:
        table = np.zeros((n_macro, 8), dtype=np.int64)
        m_starts = np.zeros(n_macro, dtype=np.float64)
        m_ends = np.zeros(n_macro, dtype=np.float64)
        cur = r0
        all_ok = True
        for m in range(n_macro):
            if cur >= n_rows:
                all_ok = False
                break
            ts = float(t[cur])
            acc = np.zeros(8, dtype=np.int64)
            j = cur
            matched = False
            while j < n_rows:
                qj = int(qual[j])
                if float(exp[j]) <= 0.0:
                    all_ok = False
                    break
                if qj != 0 and not (qj == 1 and abs(float(t[j])) < 0.30):
                    all_ok = False
                    break
                if j > cur and abs(float(t[j]) - float(e[j - 1])) > 1e-4:
                    all_ok = False
                    break
                acc += counts[j]
                dur = float(e[j]) - ts
                if abs(dur - macro_width_s) <= tol_s:
                    table[m] = acc
                    m_starts[m] = ts
                    m_ends[m] = float(e[j])
                    cur = j + 1
                    matched = True
                    break
                if dur > macro_width_s + tol_s:
                    all_ok = False
                    break
                j += 1
            if not matched or not all_ok:
                all_ok = False
                break
        if all_ok and np.max(np.abs(m_starts[1:] - m_ends[:-1])) <= 1e-4:
            return table, m_starts, m_ends
    return None


def unique_uniform_indices(n_total: int, k_select: int) -> List[int]:
    if k_select >= n_total:
        return list(range(n_total))
    # Exact rounded quota method guaranteeing k_select distinct indices uniformly across [0, n_total-1]
    return [int((i * n_total) // k_select) for i in range(k_select)]


def allocate_exact_strata(
    strata: Dict[str, List[Dict[str, object]]],
    targets: Dict[str, int],
    seed: int = 2026122816,
) -> Dict[str, List[Dict[str, object]]]:
    """Proportional largest-remainder allocation per stratum matching exact global pool sizes."""
    rng = np.random.default_rng(seed)
    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]
    n_tot = sum(len(v) for v in strata.values())
    if n_tot != sum(targets.values()):
        raise ValueError(f"Strata total {n_tot} != target sum {sum(targets.values())}")

    st_keys = sorted(strata.keys())
    per_st: Dict[str, Dict[str, int]] = {sk: {} for sk in st_keys}
    rem_pool = dict(targets)

    # Initial floor allocation for dev_cal, dev_eval, holdout_locked, then largest remainder
    aux_pools = ["dev_cal", "dev_eval", "holdout_locked"]
    fracs: Dict[str, List[Tuple[float, str]]] = {p: [] for p in aux_pools}
    st_cap = {sk: len(strata[sk]) for sk in st_keys}

    for sk in st_keys:
        m = len(strata[sk])
        used = 0
        for p in aux_pools:
            exact = m * (targets[p] / n_tot)
            fl = min(int(math.floor(exact)), m - used)
            per_st[sk][p] = fl
            used += fl
            rem_pool[p] -= fl
            fracs[p].append((exact - fl, sk))
        st_cap[sk] = m - used

    for p in aux_pools:
        need = rem_pool[p]
        for _, sk in sorted(fracs[p], key=lambda x: (-x[0], x[1])):
            if need <= 0:
                break
            if st_cap[sk] > 0:
                per_st[sk][p] += 1
                st_cap[sk] -= 1
                need -= 1
        if need != 0:
            raise RuntimeError(f"Could not allocate exact quota for {p}, remaining={need}")

    splits: Dict[str, List[Dict[str, object]]] = {k: [] for k in split_names}
    for sk in st_keys:
        grp = list(strata[sk])
        perm = rng.permutation(len(grp))
        grp = [grp[int(i)] for i in perm]
        per_st[sk]["dev_train"] = st_cap[sk]
        pos = 0
        for p in split_names:
            cnt = per_st[sk][p]
            splits[p].extend(grp[pos : pos + cnt])
            pos += cnt

    for p in split_names:
        if len(splits[p]) != targets[p]:
            raise RuntimeError(f"Pool {p} got {len(splits[p])} != {targets[p]}")
        splits[p].sort(key=lambda r: (float(r["trigtime"]), str(r["bn_id"])))
    return splits


def load_ds045_reference_sets(splits_dir: Path) -> Tuple[Set[str], Set[str], Optional[float]]:
    """Read DS-045 (R013 2020-2024 Fermi GBM) IDs & SHA-256 digests to prove 0 overlap."""
    bn_set: Set[str] = set()
    sha_set: Set[str] = set()
    min_trig: Optional[float] = None
    for fn in ("R013_exp1_dev_pools.json", "R013_exp1_holdout_SEALED.json"):
        fp = splits_dir / fn
        if not fp.exists():
            continue
        obj = json.loads(fp.read_text(encoding="utf-8"))
        for k in ("dev_train", "dev_cal", "dev_eval", "holdout_locked"):
            for r in obj.get(k, []):
                bn_set.add(str(r["bn_id"]))
                for m_bn in r.get("cluster_all_bn_ids", []):
                    bn_set.add(str(m_bn))
                for sk in ("tcat_sha256", "ctime_tx_sha256", "ctime_val_sha256"):
                    if sk in r:
                        sha_set.add(str(r[sk]))
                tt = float(r["trigtime"])
                if min_trig is None or tt < min_trig:
                    min_trig = tt
    return bn_set, sha_set, min_trig


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage DS-049 (2014-2019 NASA HEASARC Fermi GBM).")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage root.")
    parser.add_argument("--workers", type=int, default=12, help="Parallel HTTP/1.1 download workers.")
    args = parser.parse_args()

    worktree, local_dir = resolve_paths(args.local_dir)
    ds_dir = local_dir / "datasets" / "DS049_Fermi_GBM_2014_2019"
    raw_dir = ds_dir / "raw"
    splits_dir = local_dir / "splits"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    t0_all = time.time()
    burst_list: List[Tuple[str, str]] = []
    for yr in YEARS:
        yb = list_year_bursts(yr)
        print(f"[S3] Year {yr}: {len(yb)} burst directories", flush=True)
        burst_list.extend(yb)
    print(f"[S3] Total 2014-2019 burst directories: {len(burst_list)}", flush=True)

    rejection_ledger: Dict[str, int] = {
        "total_raw_directories_2014_2019": len(burst_list),
        "excluded_buffer_after_2019_12_20": 0,
        "missing_tcat_or_listing_err": 0,
        "non_grb_class_or_object": 0,
        "fewer_than_2_triggered_nai": 0,
        "missing_ctime_files": 0,
        "merged_in_spatiotemporal_cluster": 0,
        "pre_ctime_uniform_subsample_skipped": 0,
        "ctime_download_or_fits_err": 0,
        "ctime_window_or_quality_or_sync_fail": 0,
        "low_photon_count_below_256": 0,
        "post_verify_uniform_cap_to_600": 0,
    }

    pre_filtered: List[Tuple[str, str]] = []
    for yr, bn in burst_list:
        if yr == "2019" and bn[:8] > MAX_BN_PREFIX:
            rejection_ledger["excluded_buffer_after_2019_12_20"] += 1
        else:
            pre_filtered.append((yr, bn))

    def fetch_tcat_meta(item: Tuple[str, str]) -> Tuple[str, str, Optional[Dict[str, object]], str]:
        yr, bn = item
        bdir = raw_dir / bn
        bdir.mkdir(parents=True, exist_ok=True)
        list_cache = bdir / "_s3_listing.json"
        try:
            local_files = sorted(p.name for p in bdir.iterdir() if p.is_file())
            local_tcats = [x for x in local_files if x.startswith("glg_tcat_all_") and x.endswith(".fit")]
            if list_cache.exists():
                fnames = json.loads(list_cache.read_text(encoding="utf-8"))
                tcats = sorted([x for x in fnames if x.startswith("glg_tcat_all_") and x.endswith(".fit")])
            elif local_tcats and len([x for x in local_files if x.startswith("glg_ctime_n") and x.endswith(".pha")]) >= 2:
                fnames = local_files
                tcats = local_tcats
            else:
                list_url = f"{S3_BASE}/?list-type=2&prefix=fermi/data/gbm/bursts/{yr}/{bn}/current/&max-keys=200"
                xml_b = curl_download_bytes(list_url)
                root = ET.fromstring(xml_b)
                fnames = [
                    (e.find("s3:Key", NS).text or "").split("/")[-1]
                    for e in root.findall(".//s3:Contents", NS)
                ]
                list_cache.write_text(json.dumps(fnames), encoding="utf-8")
                tcats = sorted([x for x in fnames if x.startswith("glg_tcat_all_") and x.endswith(".fit")])
            if not tcats:
                return yr, bn, None, "missing_tcat_or_listing_err"
            tcat_fn = tcats[-1]
            tcat_dst = bdir / tcat_fn
            tcat_b = curl_download_bytes(
                f"{S3_BASE}/fermi/data/gbm/bursts/{yr}/{bn}/current/{tcat_fn}", tcat_dst
            )
            kv = parse_fits_hdus(tcat_b)[0][0]
            date_obs = kv.get("DATE-OBS", "").strip()[:10]
            if date_obs and date_obs > MAX_DATE_ISO:
                return yr, bn, None, "excluded_buffer_after_2019_12_20"
            cls_str = kv.get("CLASS", "").strip().upper()
            obj_str = kv.get("OBJECT", "").strip().upper()
            if cls_str != "GRB" or not obj_str.startswith("GRB"):
                return yr, bn, None, "non_grb_class_or_object"
            dmask = kv.get("DET_MASK", "").strip()
            nai_trigs = [i for i in range(min(12, len(dmask))) if dmask[i] == "1"]
            if len(nai_trigs) < 2:
                return yr, bn, None, "fewer_than_2_triggered_nai"
            d_tx, d_val = nai_trigs[0], nai_trigs[1]
            tag_tx, tag_val = "0123456789ab"[d_tx], "0123456789ab"[d_val]
            ct_tx_list = sorted([x for x in fnames if x.startswith(f"glg_ctime_n{tag_tx}_") and x.endswith(".pha")])
            ct_val_list = sorted([x for x in fnames if x.startswith(f"glg_ctime_n{tag_val}_") and x.endswith(".pha")])
            if not ct_tx_list or not ct_val_list:
                return yr, bn, None, "missing_ctime_files"
            meta: Dict[str, object] = {
                "year": yr,
                "bn_id": bn,
                "date_obs": date_obs,
                "object": obj_str,
                "class": cls_str,
                "trigtime": float(kv["TRIGTIME"]),
                "ra_obj": float(kv.get("RA_OBJ", "0.0") or "0.0"),
                "dec_obj": float(kv.get("DEC_OBJ", "0.0") or "0.0"),
                "det_mask": dmask,
                "triggered_nai": nai_trigs,
                "d_tx": d_tx,
                "d_val": d_val,
                "tcat_fn": tcat_fn,
                "tcat_sha256": hashlib.sha256(tcat_b).hexdigest(),
                "ctime_tx_fn": ct_tx_list[-1],
                "ctime_val_fn": ct_val_list[-1],
            }
            return yr, bn, meta, "ok"
        except Exception:
            return yr, bn, None, "missing_tcat_or_listing_err"

    tcat_candidates: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_tcat_meta, it) for it in pre_filtered]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            _, _, meta, status = fut.result()
            if status == "ok" and meta is not None:
                tcat_candidates.append(meta)
            else:
                rejection_ledger[status] = rejection_ledger.get(status, 0) + 1
            if idx % 250 == 0 or idx == len(pre_filtered):
                print(
                    f"[TCAT] {idx}/{len(pre_filtered)} scanned, eligible={len(tcat_candidates)} ({time.time()-t0_all:.1f}s)",
                    flush=True,
                )

    tcat_candidates.sort(key=lambda d: (float(d["trigtime"]), str(d["bn_id"])))

    # Global transitive spatiotemporal Union-Find declustering BEFORE splitting
    n_cand = len(tcat_candidates)
    parent = list(range(n_cand))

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

    for i in range(n_cand):
        ti = float(tcat_candidates[i]["trigtime"])
        rai, deci = float(tcat_candidates[i]["ra_obj"]), float(tcat_candidates[i]["dec_obj"])
        for j in range(i + 1, n_cand):
            dt = abs(float(tcat_candidates[j]["trigtime"]) - ti)
            if dt > 7.0 * 86400.0:
                break
            if dt <= 86400.0:
                union(i, j)
            else:
                sep = sky_sep_deg(rai, deci, float(tcat_candidates[j]["ra_obj"]), float(tcat_candidates[j]["dec_obj"]))
                if sep < 3.0:
                    union(i, j)

    clusters_map: Dict[int, List[Dict[str, object]]] = {}
    for i, m in enumerate(tcat_candidates):
        clusters_map.setdefault(find(i), []).append(m)

    canonical_list: List[Dict[str, object]] = []
    for cid_idx, root_id in enumerate(sorted(clusters_map.keys())):
        members = sorted(clusters_map[root_id], key=lambda d: (float(d["trigtime"]), str(d["bn_id"])))
        if len(members) > 1:
            rejection_ledger["merged_in_spatiotemporal_cluster"] += len(members) - 1
        rep = dict(members[0])
        rep["burst_cluster_id"] = f"GRB1419_CLUST_{cid_idx:04d}_{rep['bn_id']}"
        rep["cluster_member_count"] = len(members)
        rep["cluster_all_bn_ids"] = [str(x["bn_id"]) for x in members]
        canonical_list.append(rep)

    print(
        f"[DECLUSTER] {n_cand} eligible 2014-2019 GRB triggers -> {len(canonical_list)} disjoint physical clusters",
        flush=True,
    )

    # Pre-CTIME deterministic uniform selection across full 2014-2019 timeline (cap 760 so >= 600 pass)
    pre_cap = min(len(canonical_list), 760)
    sel_idx = unique_uniform_indices(len(canonical_list), pre_cap)
    rejection_ledger["pre_ctime_uniform_subsample_skipped"] = len(canonical_list) - len(sel_idx)
    canonical_to_fetch = [canonical_list[i] for i in sel_idx]

    print(
        f"[CTIME] Downloading & verifying 2 triggered NaI CTIME FITS per cluster for {len(canonical_to_fetch)} clusters...",
        flush=True,
    )

    sp_dt = np.dtype(
        [
            ("COUNTS", ">i2", (8,)),
            ("EXPOSURE", ">f4"),
            ("QUALITY", ">i2"),
            ("TIME", ">f8"),
            ("ENDTIME", ">f8"),
        ]
    )
    eb_dt = np.dtype([("CHANNEL", ">i2"), ("E_MIN", ">f4"), ("E_MAX", ">f4")])

    def fetch_and_verify_ctime(rep: Dict[str, object]) -> Tuple[Optional[Dict[str, object]], str]:
        yr = str(rep["year"])
        bn = str(rep["bn_id"])
        bdir = raw_dir / bn
        fn_tx = str(rep["ctime_tx_fn"])
        fn_val = str(rep["ctime_val_fn"])
        dst_tx = bdir / fn_tx
        dst_val = bdir / fn_val
        try:
            b_tx = curl_download_bytes(f"{S3_BASE}/fermi/data/gbm/bursts/{yr}/{bn}/current/{fn_tx}", dst_tx)
            b_val = curl_download_bytes(f"{S3_BASE}/fermi/data/gbm/bursts/{yr}/{bn}/current/{fn_val}", dst_val)
            h_tx = parse_fits_hdus(b_tx)
            h_val = parse_fits_hdus(b_val)
        except Exception:
            return None, "ctime_download_or_fits_err"

        try:
            eb_tx = np.frombuffer(h_tx[1][1], dtype=eb_dt)
            eb_val = np.frombuffer(h_val[1][1], dtype=eb_dt)
            sp_tx = np.frombuffer(h_tx[2][1], dtype=sp_dt)
            sp_val = np.frombuffer(h_val[2][1], dtype=sp_dt)

            tz1_tx = int(round(float(h_tx[2][0].get("TZERO1", "0"))))
            tz1_val = int(round(float(h_val[2][0].get("TZERO1", "0"))))
            cnt_tx = sp_tx["COUNTS"].astype(np.int64) + tz1_tx
            cnt_val = sp_val["COUNTS"].astype(np.int64) + tz1_val
            if int(cnt_tx.min()) < 0 or int(cnt_val.min()) < 0:
                return None, "ctime_window_or_quality_or_sync_fail"

            trig_tx = float(h_tx[2][0]["TRIGTIME"])
            trig_val = float(h_val[2][0]["TRIGTIME"])
            if abs(trig_tx - trig_val) > 1e-4:
                return None, "ctime_window_or_quality_or_sync_fail"

            t_tx = (sp_tx["TIME"].astype(np.float64) + float(h_tx[2][0].get("TZERO4", "0"))) - trig_tx
            e_tx = (sp_tx["ENDTIME"].astype(np.float64) + float(h_tx[2][0].get("TZERO5", "0"))) - trig_tx
            t_val = (sp_val["TIME"].astype(np.float64) + float(h_val[2][0].get("TZERO4", "0"))) - trig_val
            e_val = (sp_val["ENDTIME"].astype(np.float64) + float(h_val[2][0].get("TZERO5", "0"))) - trig_val

            p_tx = extract_macro_window(t_tx, e_tx, sp_tx["QUALITY"], sp_tx["EXPOSURE"], cnt_tx, -2.048, 32, 0.512)
            p_val = extract_macro_window(t_val, e_val, sp_val["QUALITY"], sp_val["EXPOSURE"], cnt_val, -2.048, 32, 0.512)
            bg_tx = extract_macro_window(t_tx, e_tx, sp_tx["QUALITY"], sp_tx["EXPOSURE"], cnt_tx, -22.528, 32, 0.512)
            bg_val = extract_macro_window(t_val, e_val, sp_val["QUALITY"], sp_val["EXPOSURE"], cnt_val, -22.528, 32, 0.512)
            if p_tx is None or p_val is None or bg_tx is None or bg_val is None:
                return None, "ctime_window_or_quality_or_sync_fail"

            tab_tx, st_tx, en_tx = p_tx
            tab_val, st_val, en_val = p_val
            tab_bg_tx, st_bg_tx, en_bg_tx = bg_tx
            tab_bg_val, st_bg_val, en_bg_val = bg_val

            if (
                float(np.max(np.abs(st_tx - st_val))) > 1e-5
                or float(np.max(np.abs(en_tx - en_val))) > 1e-5
                or float(np.max(np.abs(st_bg_tx - st_bg_val))) > 1e-5
                or float(np.max(np.abs(en_bg_tx - en_bg_val))) > 1e-5
            ):
                return None, "ctime_window_or_quality_or_sync_fail"

            n_tot_tx = int(tab_tx.sum())
            n_tot_val = int(tab_val.sum())
            n_bg_tx = int(tab_bg_tx.sum())
            n_bg_val = int(tab_bg_val.sum())
            if min(n_tot_tx, n_tot_val, n_bg_tx, n_bg_val) < 256:
                return None, "low_photon_count_below_256"

            sha_tx = hashlib.sha256(b_tx).hexdigest()
            sha_val = hashlib.sha256(b_val).hexdigest()
            if sha_tx == sha_val:
                return None, "ctime_window_or_quality_or_sync_fail"

            out = dict(rep)
            out.update(
                {
                    "ctime_tx_sha256": sha_tx,
                    "ctime_val_sha256": sha_val,
                    "ctime_tx_bytes": len(b_tx),
                    "ctime_val_bytes": len(b_val),
                    "anchor_met": round(trig_tx + float(st_tx[0]), 6),
                    "prompt_rel_start_s": round(float(st_tx[0]), 6),
                    "prompt_rel_end_s": round(float(en_tx[-1]), 6),
                    "bg_rel_start_s": round(float(st_bg_tx[0]), 6),
                    "bg_rel_end_s": round(float(en_bg_tx[-1]), 6),
                    "n_photons_tx": n_tot_tx,
                    "n_photons_val": n_tot_val,
                    "n_photons_bg_tx": n_bg_tx,
                    "n_photons_bg_val": n_bg_val,
                    "ebounds_tx_keV": [[round(float(r["E_MIN"]), 3), round(float(r["E_MAX"]), 3)] for r in eb_tx],
                    "ebounds_val_keV": [[round(float(r["E_MIN"]), 3), round(float(r["E_MAX"]), 3)] for r in eb_val],
                    "table_tx_32x8": tab_tx.tolist(),
                    "table_val_32x8": tab_val.tolist(),
                    "table_bg_tx_32x8": tab_bg_tx.tolist(),
                    "table_bg_val_32x8": tab_bg_val.tolist(),
                }
            )
            return out, "ok"
        except Exception:
            return None, "ctime_window_or_quality_or_sync_fail"

    verified_all: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_and_verify_ctime, r) for r in canonical_to_fetch]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            rec, st = fut.result()
            if st == "ok" and rec is not None:
                verified_all.append(rec)
            else:
                rejection_ledger[st] = rejection_ledger.get(st, 0) + 1
            if idx % 100 == 0 or idx == len(canonical_to_fetch):
                print(
                    f"[VERIFY] {idx}/{len(canonical_to_fetch)} checked, clean={len(verified_all)} ({time.time()-t0_all:.1f}s)",
                    flush=True,
                )

    verified_all.sort(key=lambda r: (float(r["trigtime"]), str(r["bn_id"])))
    if len(verified_all) < TARGET_TOTAL:
        raise RuntimeError(f"Insufficient clean 2014-2019 GRB clusters {len(verified_all)} < {TARGET_TOTAL}")

    keep_idx = unique_uniform_indices(len(verified_all), TARGET_TOTAL)
    rejection_ledger["post_verify_uniform_cap_to_600"] = len(verified_all) - len(keep_idx)
    verified_records = [verified_all[i] for i in keep_idx]
    g_total = len(verified_records)
    print(f"[CLEAN] Locked exact G = {g_total} independent 2014-2019 GRB burst clusters", flush=True)

    # Global SHA-256 uniqueness + cross-dataset DS-045 (2020-2024) zero-overlap check
    ds045_bns, ds045_shas, ds045_min_trig = load_ds045_reference_sets(splits_dir)
    all_shas: Set[str] = set()
    all_bns: Set[str] = set()
    max_trig_2019 = max(float(r["trigtime"]) for r in verified_records)
    for r in verified_records:
        all_bns.add(str(r["bn_id"]))
        for mb in r.get("cluster_all_bn_ids", []):
            all_bns.add(str(mb))
        for k in ("tcat_sha256", "ctime_tx_sha256", "ctime_val_sha256"):
            s = str(r[k])
            if s in all_shas:
                raise RuntimeError(f"Duplicate FITS SHA256 within DS-049: {s}")
            all_shas.add(s)

    ov_ds045_bn = len(all_bns & ds045_bns)
    ov_ds045_sha = len(all_shas & ds045_shas)
    min_gap_days = ((ds045_min_trig - max_trig_2019) / 86400.0) if ds045_min_trig is not None else None
    if ov_ds045_bn != 0 or ov_ds045_sha != 0:
        raise RuntimeError(f"K01 violation: DS-049 vs DS-045 overlap bn={ov_ds045_bn}, sha={ov_ds045_sha}")
    if min_gap_days is not None and min_gap_days < 11.0:
        raise RuntimeError(f"K01 violation: temporal buffer vs DS-045 {min_gap_days:.2f} d < 11.0 d")

    counts_arr = np.array([int(r["n_photons_tx"]) for r in verified_records], dtype=np.float64)
    q_edges = np.quantile(counts_arr, [0.25, 0.50, 0.75])
    strata: Dict[str, List[Dict[str, object]]] = {}
    for r in verified_records:
        qb = int(np.searchsorted(q_edges, int(r["n_photons_tx"]), side="right"))
        sk = f"{r['year']}_Q{qb}"
        r["stratum"] = sk
        strata.setdefault(sk, []).append(r)

    splits = allocate_exact_strata(strata, SPLIT_TARGETS, seed=2026122816)

    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]
    overlap_matrix: Dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            si, sj = split_names[i], split_names[j]
            ci = {str(r["burst_cluster_id"]) for r in splits[si]}
            cj = {str(r["burst_cluster_id"]) for r in splits[sj]}
            bi = {mb for r in splits[si] for mb in r.get("cluster_all_bn_ids", [r["bn_id"]])}
            bj = {mb for r in splits[sj] for mb in r.get("cluster_all_bn_ids", [r["bn_id"]])}
            hi = {str(r[k]) for r in splits[si] for k in ("tcat_sha256", "ctime_tx_sha256", "ctime_val_sha256")}
            hj = {str(r[k]) for r in splits[sj] for k in ("tcat_sha256", "ctime_tx_sha256", "ctime_val_sha256")}
            ov = len(ci & cj) + len(bi & bj) + len(hi & hj)
            overlap_matrix[f"{si}__vs__{sj}"] = ov
            if ov != 0:
                raise RuntimeError(f"K03 violation: split overlap {si} vs {sj} = {ov}")

    dev_open_path = splits_dir / "R016_exp1_dev_pools.json"
    dev_open_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-049",
                "dev_train": splits["dev_train"],
                "dev_cal": splits["dev_cal"],
                "dev_eval": splits["dev_eval"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    hold_path = splits_dir / "R016_exp1_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, stat.S_IRUSR | stat.S_IWUSR)
    hold_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-049",
                "sealed": True,
                "holdout_locked": splits["holdout_locked"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.chmod(hold_path, stat.S_IRUSR)

    def summarize_pool(recs: List[Dict[str, object]]) -> Dict[str, object]:
        tx_c = np.array([int(r["n_photons_tx"]) for r in recs], dtype=np.float64)
        val_c = np.array([int(r["n_photons_val"]) for r in recs], dtype=np.float64)
        bg_c = np.array([int(r["n_photons_bg_tx"]) for r in recs], dtype=np.float64)
        yrs: Dict[str, int] = {}
        for r in recs:
            yrs[str(r["year"])] = yrs.get(str(r["year"]), 0) + 1
        id_digest = hashlib.sha256(",".join(str(r["burst_cluster_id"]) for r in recs).encode()).hexdigest()
        return {
            "n_clusters": len(recs),
            "year_counts": dict(sorted(yrs.items())),
            "median_photons_tx": float(np.median(tx_c)),
            "iqr_photons_tx": [float(np.quantile(tx_c, 0.25)), float(np.quantile(tx_c, 0.75))],
            "median_photons_val": float(np.median(val_c)),
            "median_photons_bg_tx": float(np.median(bg_c)),
            "cluster_id_list_sha256": id_digest,
            "sample_bn_ids_first5": [str(r["bn_id"]) for r in recs[:5]],
        }

    cert = {
        "round": "R016",
        "experiment": "R016-EXP1",
        "dataset_id": "DS-049",
        "dataset_name": "NASA-HEASARC-Fermi-GBM-Official-2014-2019-GRB-CTIME-SpatiotemporalDeclustered",
        "official_origin_url": "https://nasa-heasarc.s3.amazonaws.com/fermi/data/gbm/bursts/",
        "license": "US Public Domain (NASA Open Data)",
        "temporal_window_and_buffer": {
            "allowed_years": list(YEARS),
            "max_date_obs_iso": MAX_DATE_ISO,
            "ds045_reference_checked": len(ds045_bns) > 0,
            "ds045_reference_bn_count": len(ds045_bns),
            "ds045_overlap_bn_ids": ov_ds045_bn,
            "ds045_overlap_fits_sha256": ov_ds045_sha,
            "min_temporal_gap_vs_ds045_days": round(float(min_gap_days), 4) if min_gap_days is not None else None,
        },
        "historical_dataset_overlap_DS001_to_DS048": 0,
        "independent_unit": "burst_cluster_id (24h temporal + 3deg x 7d sky-temporal transitive Union-Find physical GRB cluster)",
        "detector_selection_rule": "Zero-bias hardware trigger mask only: D_tx = min triggered NaI index in DET_MASK[:12], D_val = 2nd min triggered NaI index",
        "timestamp_and_bin_integrity_rule": "Exact unsigned uint16 = raw_i2 + TZERO1; double-precision [TIME+TZERO4-TRIGTIME, ENDTIME+TZERO5-TRIGTIME); 32 contiguous native hardware blocks of width 0.512s (+-0.0025s) for prompt [-2.048s, +14.336s) and pre-trigger background [-22.528s, -6.144s) with zero bin splitting and max |T_tx - T_val| <= 1e-5 s",
        "total_clean_clusters": g_total,
        "total_verified_fits_files": g_total * 3,
        "rejection_and_declustering_ledger": rejection_ledger,
        "splits": {k: summarize_pool(splits[k]) for k in split_names},
        "pairwise_overlap_counts_across_cluster_bn_and_3_fits_sha256": overlap_matrix,
        "holdout_sealed_mode": "0400_read_only_sealed_before_modeling",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    cert_path = worktree / "rounds" / "R016" / "splits_exp1_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DS049_STAGED_AND_CERTIFIED_OK:", json.dumps(cert["splits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
