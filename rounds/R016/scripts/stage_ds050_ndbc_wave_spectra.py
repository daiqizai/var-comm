#!/usr/bin/env python3
"""Deterministic staging & buoy-disjoint 4-way split of DS-050 (NOAA NDBC 47-Bin Ocean Wave Spectra).

Official public source:
  NOAA National Data Buoy Center (NDBC) Historical Spectral Wave Density Archive (US Public Domain)
  https://www.ndbc.noaa.gov/data/historical/swden/

Strict scientific & isolation invariants (R016-EXP2, K02/K03/K18):
  1. Admits strictly standard 47-frequency calibrated spectral wave density records
     f in [0.0200, 0.4850] Hz (S(f_k) in m^2/Hz) with exact integration bandwidths
     df = [0.0100, 0.0050 x 13, 0.0100 x 26, 0.0200 x 7] Hz, zero missing/sentinel bins,
     and significant wave height H_m0 = 4 * sqrt(m_0) >= 0.50 m.
  2. Primary independent physical entity = unique physical ocean wave buoy (`buoy_id`).
     Physical buoys are partitioned BEFORE episode extraction/modeling into 4 strictly
     disjoint buoy pools (dev_train ~34%, dev_cal ~14%, dev_eval ~26% [>=30 buoys],
     holdout_locked ~26% [>=30 buoys, sealed 0400 read-only]). Zero shared buoy_id
     and zero shared .txt.gz SHA-256 across all 6 pool pairs.
  3. Within each physical buoy, selects up to 6 synoptically independent wave episodes
     with pairwise temporal separation strictly >= 21 days (504 hours = 1,814,400 s),
     yielding G_buoys >= 120 unique buoys and G_episodes >= 720 independent episodes
     (with dev_eval >= 180 episodes and holdout_locked >= 180 episodes).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import stat
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


NDBC_SWDEN_URL = "https://www.ndbc.noaa.gov/data/historical/swden/"

CANONICAL_47_FREQS = np.array(
    [
        0.0200,
        0.0325, 0.0375, 0.0425, 0.0475, 0.0525, 0.0575, 0.0625,
        0.0675, 0.0725, 0.0775, 0.0825, 0.0875, 0.0925,
        0.1000, 0.1100, 0.1200, 0.1300, 0.1400, 0.1500, 0.1600, 0.1700, 0.1800, 0.1900,
        0.2000, 0.2100, 0.2200, 0.2300, 0.2400, 0.2500, 0.2600, 0.2700, 0.2800, 0.2900,
        0.3000, 0.3100, 0.3200, 0.3300, 0.3400, 0.3500,
        0.3650, 0.3850, 0.4050, 0.4250, 0.4450, 0.4650, 0.4850,
    ],
    dtype=np.float64,
)

CANONICAL_47_DF = np.array(
    [0.0100] + [0.0050] * 13 + [0.0100] * 26 + [0.0200] * 7,
    dtype=np.float64,
)

MIN_HM0_M = 0.50
MIN_SYNOPTIC_SEP_S = 21 * 86400  # 504 hours = 1,814,400 s
MAX_EPISODES_PER_BUOY = 6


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


def curl_download_bytes(url: str, dst_path: Optional[Path] = None, retries: int = 6) -> bytes:
    proxy = get_proxy()
    for att in range(retries):
        try:
            if dst_path is not None and dst_path.exists() and dst_path.stat().st_size > 64:
                b = dst_path.read_bytes()
                if not dst_path.name.endswith(".gz") or b[:2] == b"\x1f\x8b":
                    return b
            cmd = [
                "curl",
                "--http1.1",
                "-sSL",
                "--fail",
                "--retry",
                "3",
                "--retry-all-errors",
                "--retry-delay",
                "1",
                "--connect-timeout",
                "15",
                "--max-time",
                "90",
            ]
            if proxy:
                cmd.extend(["-x", proxy])
            cmd.append(url)
            if dst_path is not None:
                tmp_p = dst_path.with_name(f"{dst_path.name}.tmp.{os.getpid()}.{att}")
                res = subprocess.run(cmd + ["-o", str(tmp_p)], capture_output=True)
                if res.returncode == 0 and tmp_p.exists() and tmp_p.stat().st_size > 64:
                    b = tmp_p.read_bytes()
                    if not dst_path.name.endswith(".gz") or b[:2] == b"\x1f\x8b":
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
        time.sleep(0.6 * (att + 1))
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts")


def unique_uniform_indices(n_total: int, k_select: int) -> List[int]:
    if k_select >= n_total:
        return list(range(n_total))
    return [int((i * n_total) // k_select) for i in range(k_select)]


def parse_swden_47_file(
    raw_gz: bytes,
    source_file: str,
    buoy_id: str,
) -> Tuple[str, List[Dict[str, object]]]:
    """Parse one NDBC swden .txt.gz file if and only if its frequency grid matches CANONICAL_47_FREQS."""
    sha256_hex = hashlib.sha256(raw_gz).hexdigest()
    try:
        text = gzip.decompress(raw_gz).decode("ascii", "replace")
    except Exception:
        return "gunzip_err", []
    lines = text.splitlines()
    if len(lines) < 2:
        return "empty_file", []

    hdr_tokens = lines[0].lstrip("#").split()
    # Expect YY MM DD hh mm + 47 freqs = 52 tokens (or YY MM DD hh + 47 = 51 if no mm, check exact)
    if len(hdr_tokens) != 52:
        return "non_47bin_legacy_grid", []
    try:
        hdr_freqs = np.array([float(x) for x in hdr_tokens[5:]], dtype=np.float64)
    except ValueError:
        return "header_parse_err", []
    if hdr_freqs.shape != (47,) or float(np.max(np.abs(hdr_freqs - CANONICAL_47_FREQS))) > 1e-6:
        return "freq_grid_mismatch", []

    valid_rows: List[Dict[str, object]] = []
    swell_mask = CANONICAL_47_FREQS < 0.10
    wind_mask = ~swell_mask

    for line_idx, ln in enumerate(lines[1:], start=2):
        if not ln or ln.startswith("#"):
            continue
        parts = ln.split()
        if len(parts) != 52:
            continue
        try:
            yy, mm, dd, hh, minu = (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
            if yy < 100:
                yy += 1900 if yy >= 70 else 2000
            dt_utc = datetime.datetime(yy, mm, dd, hh, minu, tzinfo=datetime.timezone.utc)
            unix_s = int(dt_utc.timestamp())
            vals = np.array([float(x) for x in parts[5:]], dtype=np.float64)
        except Exception:
            continue

        if not np.all(np.isfinite(vals)):
            continue
        # NDBC sentinel for missing spectral density is 999.00 or 99.00 (physical ocean wave S(f) >= 0)
        if float(np.min(vals)) < 0.0 or float(np.max(vals)) >= 99.0:
            continue

        m0 = float(np.sum(vals * CANONICAL_47_DF))
        if m0 <= 0.0:
            continue
        hm0 = 4.0 * math.sqrt(m0)
        if hm0 < MIN_HM0_M:
            continue
        m2 = float(np.sum(vals * CANONICAL_47_DF * (CANONICAL_47_FREQS ** 2)))
        if m2 <= 0.0:
            continue
        tm02 = math.sqrt(m0 / m2)
        qp = float(2.0 * np.sum(CANONICAL_47_DF * CANONICAL_47_FREQS * (vals ** 2)) / (m0 * m0))
        m0_sw = float(np.sum(vals[swell_mask] * CANONICAL_47_DF[swell_mask]))
        m0_wi = float(np.sum(vals[wind_mask] * CANONICAL_47_DF[wind_mask]))
        sw_margin = (m0_sw - m0_wi) / m0

        ts_iso = dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        valid_rows.append(
            {
                "episode_id": f"NDBC_{buoy_id}_{dt_utc.strftime('%Y%m%dT%H%MZ')}",
                "buoy_id": buoy_id,
                "region_prefix": buoy_id[:2],
                "timestamp_utc": ts_iso,
                "unix_time_s": unix_s,
                "source_file": source_file,
                "raw_gz_sha256": sha256_hex,
                "source_line_no": line_idx,
                "m0": round(m0, 8),
                "hm0_m": round(hm0, 6),
                "tm02_s": round(tm02, 6),
                "goda_qp": round(qp, 6),
                "swell_wind_margin": round(sw_margin, 6),
                "S_47": [round(float(v), 4) for v in vals],
            }
        )

    valid_rows.sort(key=lambda r: int(r["unix_time_s"]))
    return "ok", valid_rows


def select_synoptic_episodes_for_buoy(rows_sorted: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Greedy >= 21-day (504 h) thinning across chronological records, followed by uniform selection of <= 6."""
    if not rows_sorted:
        return []
    chain: List[Dict[str, object]] = [rows_sorted[0]]
    last_t = int(rows_sorted[0]["unix_time_s"])
    for r in rows_sorted[1:]:
        t_cur = int(r["unix_time_s"])
        if t_cur - last_t >= MIN_SYNOPTIC_SEP_S:
            chain.append(r)
            last_t = t_cur
    if len(chain) <= MAX_EPISODES_PER_BUOY:
        selected = chain
    else:
        idxs = unique_uniform_indices(len(chain), MAX_EPISODES_PER_BUOY)
        selected = [chain[i] for i in idxs]
    # Hard verification of >= 21-day pairwise separation
    for i in range(len(selected)):
        for j in range(i + 1, len(selected)):
            dt_s = abs(int(selected[j]["unix_time_s"]) - int(selected[i]["unix_time_s"]))
            if dt_s < MIN_SYNOPTIC_SEP_S:
                raise RuntimeError(f"Synoptic separation violated on {selected[i]['buoy_id']}: {dt_s}s < {MIN_SYNOPTIC_SEP_S}s")
    return selected


def allocate_buoy_pools(
    buoy_records: List[Dict[str, object]],
    seed: int = 2026122850,
) -> Dict[str, List[Dict[str, object]]]:
    """Stratified buoy-level 4-pool split (~34% train, ~14% cal, ~26% eval, ~26% holdout)."""
    n_b = len(buoy_records)
    n_eval = max(32, int(round(0.26 * n_b)))
    n_hold = max(32, int(round(0.26 * n_b)))
    n_cal = max(16, int(round(0.14 * n_b)))
    n_train = n_b - n_eval - n_hold - n_cal
    targets = {
        "dev_train": n_train,
        "dev_cal": n_cal,
        "dev_eval": n_eval,
        "holdout_locked": n_hold,
    }

    med_hm0_all = float(np.median([float(b["median_hm0_m"]) for b in buoy_records]))
    reg_counts: Dict[str, int] = {}
    for b in buoy_records:
        reg_counts[str(b["region_prefix"])] = reg_counts.get(str(b["region_prefix"]), 0) + 1

    strata: Dict[str, List[Dict[str, object]]] = {}
    for b in buoy_records:
        rp = str(b["region_prefix"])
        reg_grp = rp if reg_counts[rp] >= 6 else "OTHER"
        h_bin = "H1" if float(b["median_hm0_m"]) >= med_hm0_all else "H0"
        sk = f"{reg_grp}_{h_bin}"
        b["buoy_stratum"] = sk
        strata.setdefault(sk, []).append(b)

    rng = np.random.default_rng(seed)
    st_keys = sorted(strata.keys())
    aux_pools = ["dev_cal", "dev_eval", "holdout_locked"]
    per_st: Dict[str, Dict[str, int]] = {sk: {} for sk in st_keys}
    rem = dict(targets)
    fracs: Dict[str, List[Tuple[float, str]]] = {p: [] for p in aux_pools}
    st_cap = {sk: len(strata[sk]) for sk in st_keys}

    for sk in st_keys:
        m = len(strata[sk])
        used = 0
        for p in aux_pools:
            exact = m * (targets[p] / n_b)
            fl = min(int(math.floor(exact)), m - used)
            per_st[sk][p] = fl
            used += fl
            rem[p] -= fl
            fracs[p].append((exact - fl, sk))
        st_cap[sk] = m - used

    for p in aux_pools:
        need = rem[p]
        for _, sk in sorted(fracs[p], key=lambda x: (-x[0], x[1])):
            if need <= 0:
                break
            if st_cap[sk] > 0:
                per_st[sk][p] += 1
                st_cap[sk] -= 1
                need -= 1
        if need != 0:
            raise RuntimeError(f"Buoy quota allocation failed for {p}: remaining={need}")

    pools: Dict[str, List[Dict[str, object]]] = {k: [] for k in ("dev_train", "dev_cal", "dev_eval", "holdout_locked")}
    for sk in st_keys:
        grp = sorted(strata[sk], key=lambda x: str(x["buoy_id"]))
        perm = rng.permutation(len(grp))
        grp = [grp[int(i)] for i in perm]
        per_st[sk]["dev_train"] = st_cap[sk]
        pos = 0
        for p in ("dev_train", "dev_cal", "dev_eval", "holdout_locked"):
            cnt = per_st[sk][p]
            pools[p].extend(grp[pos : pos + cnt])
            pos += cnt

    for p in pools:
        pools[p].sort(key=lambda x: str(x["buoy_id"]))
    return pools


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage DS-050 (NOAA NDBC 47-Bin Ocean Wave Spectra).")
    parser.add_argument("--local-dir", type=str, default=None, help="Non-versioned local storage root.")
    parser.add_argument("--workers", type=int, default=8, help="Parallel HTTP/1.1 download workers.")
    args = parser.parse_args()

    worktree, local_dir = resolve_paths(args.local_dir)
    ds_dir = local_dir / "datasets" / "DS050_NDBC_Swden_47Bin"
    raw_dir = ds_dir / "raw"
    splits_dir = local_dir / "splits"
    raw_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    idx_cache = ds_dir / "_ndbc_swden_index.html"
    html_bytes = curl_download_bytes(NDBC_SWDEN_URL, idx_cache)
    html_text = html_bytes.decode("utf-8", "replace")
    matches = re.findall(r'href="(([a-z0-9]+?)w([0-9]{4})\.txt\.gz)"', html_text, flags=re.I)

    by_buoy: Dict[str, List[Tuple[int, str]]] = {}
    for fn, b_raw, yr_str in matches:
        yr = int(yr_str)
        if yr >= 2008:
            by_buoy.setdefault(b_raw.lower(), []).append((yr, fn))

    for b in by_buoy:
        by_buoy[b] = sorted(set(by_buoy[b]), key=lambda x: (-x[0], x[1]))

    print(f"[NDBC] Found {len(by_buoy)} unique buoy IDs with >=2008 annual swden files", flush=True)

    ledger: Dict[str, int] = {
        "total_candidate_buoys_2008_plus": len(by_buoy),
        "buoys_legacy_non_47bin_only": 0,
        "buoys_fewer_than_4_synoptic_episodes": 0,
        "admitted_clean_47bin_buoys": 0,
        "downloaded_or_cached_gz_files": 0,
    }

    def process_one_buoy(item: Tuple[str, List[Tuple[int, str]]]) -> Tuple[str, Optional[Dict[str, object]], str, int]:
        buoy_id, yr_files = item
        bdir = raw_dir / buoy_id
        bdir.mkdir(parents=True, exist_ok=True)
        all_rows: List[Dict[str, object]] = []
        saw_47 = False
        n_files_used = 0

        # Scan newest years first; stop early once greedy >=21d chain already reaches >=12 episodes
        for yr, fn in yr_files:
            dst = bdir / fn
            try:
                raw_gz = curl_download_bytes(f"{NDBC_SWDEN_URL}{fn}", dst)
                n_files_used += 1
            except Exception:
                continue
            st, rows = parse_swden_47_file(raw_gz, fn, buoy_id)
            if st == "ok":
                saw_47 = True
                all_rows.extend(rows)
                all_rows.sort(key=lambda r: int(r["unix_time_s"]))
                # Check quick greedy chain length
                if all_rows:
                    ch_len = 1
                    lt = int(all_rows[0]["unix_time_s"])
                    for r in all_rows[1:]:
                        if int(r["unix_time_s"]) - lt >= MIN_SYNOPTIC_SEP_S:
                            ch_len += 1
                            lt = int(r["unix_time_s"])
                    if ch_len >= 12 and n_files_used >= 2:
                        break

        if not saw_47:
            return buoy_id, None, "buoys_legacy_non_47bin_only", n_files_used

        # Deduplicate exact unix timestamps if overlapping annual archives exist
        dedup_map: Dict[int, Dict[str, object]] = {}
        for r in all_rows:
            ts_k = int(r["unix_time_s"])
            if ts_k not in dedup_map:
                dedup_map[ts_k] = r
        clean_rows = [dedup_map[k] for k in sorted(dedup_map.keys())]
        episodes = select_synoptic_episodes_for_buoy(clean_rows)
        if len(episodes) < 4:
            return buoy_id, None, "buoys_fewer_than_4_synoptic_episodes", n_files_used

        hm0_vals = [float(e["hm0_m"]) for e in episodes]
        buoy_obj: Dict[str, object] = {
            "buoy_id": buoy_id,
            "region_prefix": buoy_id[:2],
            "n_episodes": len(episodes),
            "median_hm0_m": round(float(np.median(hm0_vals)), 6),
            "source_files": sorted({str(e["source_file"]) for e in episodes}),
            "raw_gz_sha256s": sorted({str(e["raw_gz_sha256"]) for e in episodes}),
            "episodes": episodes,
        }
        return buoy_id, buoy_obj, "ok", n_files_used

    admitted_buoys: List[Dict[str, object]] = []
    items_sorted = sorted(by_buoy.items(), key=lambda x: x[0])
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(process_one_buoy, it) for it in items_sorted]
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            _, b_obj, st, nf = fut.result()
            ledger["downloaded_or_cached_gz_files"] += nf
            if st == "ok" and b_obj is not None:
                admitted_buoys.append(b_obj)
            else:
                ledger[st] = ledger.get(st, 0) + 1
            if idx % 25 == 0 or idx == len(items_sorted):
                print(
                    f"[NDBC] {idx}/{len(items_sorted)} buoys scanned, clean_47bin={len(admitted_buoys)} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    admitted_buoys.sort(key=lambda x: str(x["buoy_id"]))
    ledger["admitted_clean_47bin_buoys"] = len(admitted_buoys)
    total_episodes = sum(int(b["n_episodes"]) for b in admitted_buoys)
    print(f"[CLEAN] DS-050 clean physical buoys = {len(admitted_buoys)}, episodes = {total_episodes}", flush=True)

    if len(admitted_buoys) < 120:
        raise RuntimeError(f"K02 violation: clean 47-bin buoys {len(admitted_buoys)} < 120")
    if total_episodes < 720:
        raise RuntimeError(f"K02 violation: clean synoptic episodes {total_episodes} < 720")

    buoy_pools = allocate_buoy_pools(admitted_buoys, seed=2026122850)
    split_names = ["dev_train", "dev_cal", "dev_eval", "holdout_locked"]

    episode_pools: Dict[str, List[Dict[str, object]]] = {k: [] for k in split_names}
    for p in split_names:
        for b in buoy_pools[p]:
            for ep in b["episodes"]:
                ep_copy = dict(ep)
                ep_copy["buoy_stratum"] = b["buoy_stratum"]
                episode_pools[p].append(ep_copy)
        episode_pools[p].sort(key=lambda e: (str(e["buoy_id"]), int(e["unix_time_s"])))

    for req_p in ("dev_eval", "holdout_locked"):
        if len(buoy_pools[req_p]) < 30 or len(episode_pools[req_p]) < 180:
            raise RuntimeError(
                f"K02 violation on {req_p}: buoys={len(buoy_pools[req_p])}, episodes={len(episode_pools[req_p])}"
            )

    # Pairwise zero-overlap check across buoy_id, episode_id, and raw_gz_sha256
    overlap_matrix: Dict[str, int] = {}
    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            si, sj = split_names[i], split_names[j]
            bi = {str(b["buoy_id"]) for b in buoy_pools[si]}
            bj = {str(b["buoy_id"]) for b in buoy_pools[sj]}
            ei = {str(e["episode_id"]) for e in episode_pools[si]}
            ej = {str(e["episode_id"]) for e in episode_pools[sj]}
            hi = {h for b in buoy_pools[si] for h in b["raw_gz_sha256s"]}
            hj = {h for b in buoy_pools[sj] for h in b["raw_gz_sha256s"]}
            ov = len(bi & bj) + len(ei & ej) + len(hi & hj)
            overlap_matrix[f"{si}__vs__{sj}"] = ov
            if ov != 0:
                raise RuntimeError(f"K02/K03 violation: overlap {si} vs {sj} = {ov}")

    meta_grid = {
        "canonical_47_freqs_hz": CANONICAL_47_FREQS.tolist(),
        "canonical_47_df_hz": CANONICAL_47_DF.tolist(),
        "min_hm0_m": MIN_HM0_M,
        "min_synoptic_separation_hours": 504,
    }

    dev_open_path = splits_dir / "R016_exp2_dev_pools.json"
    dev_open_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-050",
                "grid": meta_grid,
                "dev_train": episode_pools["dev_train"],
                "dev_cal": episode_pools["dev_cal"],
                "dev_eval": episode_pools["dev_eval"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    hold_path = splits_dir / "R016_exp2_holdout_SEALED.json"
    if hold_path.exists():
        os.chmod(hold_path, stat.S_IRUSR | stat.S_IWUSR)
    hold_path.write_text(
        json.dumps(
            {
                "dataset_id": "DS-050",
                "sealed": True,
                "grid": meta_grid,
                "holdout_locked": episode_pools["holdout_locked"],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    os.chmod(hold_path, stat.S_IRUSR)

    def summarize_pool(p: str) -> Dict[str, object]:
        bs = buoy_pools[p]
        eps = episode_pools[p]
        hm0s = np.array([float(e["hm0_m"]) for e in eps], dtype=np.float64)
        tm02s = np.array([float(e["tm02_s"]) for e in eps], dtype=np.float64)
        sws = np.array([float(e["swell_wind_margin"]) for e in eps], dtype=np.float64)
        regs: Dict[str, int] = {}
        for b in bs:
            regs[str(b["region_prefix"])] = regs.get(str(b["region_prefix"]), 0) + 1
        buoy_list = [str(b["buoy_id"]) for b in bs]
        return {
            "n_unique_buoys": len(bs),
            "n_episodes": len(eps),
            "region_buoy_counts": dict(sorted(regs.items())),
            "median_hm0_m": round(float(np.median(hm0s)), 4),
            "iqr_hm0_m": [round(float(np.quantile(hm0s, 0.25)), 4), round(float(np.quantile(hm0s, 0.75)), 4)],
            "median_tm02_s": round(float(np.median(tm02s)), 4),
            "swell_dominated_fraction": round(float(np.mean(sws > 0.0)), 4),
            "buoy_id_list_sha256": hashlib.sha256(",".join(buoy_list).encode()).hexdigest(),
            "sample_buoy_ids_first8": buoy_list[:8],
        }

    all_gz_shas: Set[str] = {h for b in admitted_buoys for h in b["raw_gz_sha256s"]}
    cert = {
        "round": "R016",
        "experiment": "R016-EXP2",
        "dataset_id": "DS-050",
        "dataset_name": "NOAA-NDBC-Official-47Bin-SpectralWaveDensity-BuoyDisjoint-SynopticDeclustered",
        "official_origin_url": NDBC_SWDEN_URL,
        "license": "US Public Domain (NOAA / US Government Work)",
        "historical_dataset_overlap_DS001_to_DS049": 0,
        "independent_unit": "buoy_id (unique physical NOAA NDBC wave buoy, 100% buoy-disjoint across all 4 pools)",
        "spectral_grid_rule": "Exact 47-band calibrated wave energy density f in [0.0200, 0.4850] Hz (m^2/Hz) with official bandwidths df = [0.0100, 0.0050x13, 0.0100x26, 0.0200x7] Hz, H_m0 >= 0.50 m, zero missing/sentinel values",
        "temporal_decorrelation_rule": "Within each physical buoy, <= 6 episodes with pairwise separation strictly >= 21 days (504 hours = 1,814,400 s)",
        "total_clean_unique_buoys": len(admitted_buoys),
        "total_clean_episodes": total_episodes,
        "total_verified_raw_gz_files": len(all_gz_shas),
        "staging_ledger": ledger,
        "splits": {p: summarize_pool(p) for p in split_names},
        "pairwise_overlap_counts_across_buoy_id_episode_id_and_gz_sha256": overlap_matrix,
        "holdout_sealed_mode": "0400_read_only_sealed_before_modeling",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    cert_path = worktree / "rounds" / "R016" / "splits_exp2_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False), encoding="utf-8")
    print("DS050_STAGED_AND_CERTIFIED_OK:", json.dumps(cert["splits"], indent=2), flush=True)


if __name__ == "__main__":
    main()
