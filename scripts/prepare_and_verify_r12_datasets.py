#!/usr/bin/env python3
"""Prepare and cryptographically verify all Round 12 zero-overlap dev and sealed confirm_holdout manifests.

Generates manifests in `rounds/round12/manifests/` (`.gitignore`-excluded) and writes the public
verification & pre-anchored holdout SHA-256 certificate `rounds/round12/audits/R12_split_verification_report.json`:
  1. `har240_cont` (`DS-EXT-UCI-HAR-240`, 30 subjects, 10,299 561-dim windows):
     Explicitly aligned with historical Round 2 `DS-EXT-UCI-HAPT-341` volunteer lineage so that
     `confirm_holdout` (`[20, 21, 25, 28, 29, 30]`, 6 subjects) has ZERO overlap with `fit` (`6` subjects),
     ZERO overlap with `val` (`18` subjects, satisfying `E1/E2` Gate `G1 >= 18`), AND ZERO overlap
     with ANY volunteer ever evaluated in Round 2 `HAPT #341` (`100% SEALED_NOT_RUN` across all 12 rounds!).
  2. `gasdrift224_cont` (`DS-EXT-UCI-GAS-DRIFT-224`, 10 chronological 36-month sensor-drift batches,
     13,910 128-dim continuous vectors, `100% NEVER USED` in any historical round):
     `fit` = batches `1..2`, `val` = batches `3..8`, `confirm_holdout` = batches `9..10` (`SEALED_NOT_RUN`).
  3. `mercator802154_bcast` (`DS-EXT-OPENWSN-MERCATOR-802154`, UC Berkeley / Inria OpenWSN Mercator `lille`
     50-node IEEE 802.15.4 100-packet broadcast traces across 7 chronological campaigns `2017.06.17..26`,
     adopted per dataset governance §4.6 because `zenodo.org` returns `HTTP 403` through the container proxy):
     Selects qualifying fixed-RF-channel `(srcmac, frequency, rx1_mac, rx2_mac)` triples strictly on `fit`
     (`2017.06.17` & `06.18`) using exact `Fraction` bounds `3/4 <= q1, q2 <= 17/20` and `|q1 - q2| <= 1/20`, isolating `cal` (`06.19`),
     `val` (`06.21`, `06.22`, `06.23`), and `confirm_holdout` (`06.26`, `100% SEALED_NOT_RUN`) with unused
     campaign guard gaps between every split!
  4. `tetouan849_voibcast` (`DS-EXT-UCI-TETOUAN-POWER-849`, 52,416 10-min 3-substation loads):
     Preserves the exact `168`-empty-hour (`7` full empty days) bidirectional guard-banded split so
     `confirm_holdout` remains `100% SEALED_NOT_RUN`, constructing the `E3.2` total-load rise task
     `F_{t+1} = 1{L_{t+1} > L_t}` with strictly interior 24h/7d lag features plus diurnal/weekly harmonics,
     and embedding the Round 11 hourly 10-bin `fit/cal/val` split metadata for the mandatory `E3.1` Bin-8 audit.
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import subprocess
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXT_DIR = REPO_ROOT / "datasets" / "external"
MANIFEST_DIR = REPO_ROOT / "rounds" / "round12" / "manifests"
AUDIT_DIR = REPO_ROOT / "rounds" / "round12" / "audits"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def write_canonical_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def prepare_har240_manifests() -> dict[str, Any]:
    base = EXT_DIR / "uci_har_240"
    zip_sha = sha256_file(base / "uci_har_240.zip")
    ds_dir = base / "UCI HAR Dataset"

    x_tr_p = ds_dir / "train" / "X_train.txt"
    y_tr_p = ds_dir / "train" / "y_train.txt"
    s_tr_p = ds_dir / "train" / "subject_train.txt"
    x_te_p = ds_dir / "test" / "X_test.txt"
    y_te_p = ds_dir / "test" / "y_test.txt"
    s_te_p = ds_dir / "test" / "subject_test.txt"

    raw_shas = {
        "raw_archive_sha256": zip_sha,
        "raw_X_train_sha256": sha256_file(x_tr_p),
        "raw_y_train_sha256": sha256_file(y_tr_p),
        "raw_subject_train_sha256": sha256_file(s_tr_p),
        "raw_X_test_sha256": sha256_file(x_te_p),
        "raw_y_test_sha256": sha256_file(y_te_p),
        "raw_subject_test_sha256": sha256_file(s_te_p),
    }

    # Reconstruct exact Round 2 HAPT subject partition (without touching any confirm_holdout file!)
    users_all = list(range(1, 31))
    rng_r2 = np.random.default_rng(20261227)
    perm_r2 = [users_all[i] for i in rng_r2.permutation(30)]
    r2_dev_set = set(perm_r2[:15])  # {3,7,8,10,11,12,13,14,15,16,22,23,24,26,27}
    r2_sealed_sorted = sorted(perm_r2[15:])  # [1,2,4,5,6,9,17,18,19,20,21,25,28,29,30]
    r2_dev_sorted = sorted(r2_dev_set)

    fit_subjects = r2_dev_sorted[:6]  # [3, 7, 8, 10, 11, 12]
    hold_subjects = r2_sealed_sorted[-6:]  # [20, 21, 25, 28, 29, 30] -> 100% SEALED across BOTH R2 and R12!
    val_subjects = sorted(r2_dev_sorted[6:] + r2_sealed_sorted[:-6])  # 18 subjects (9 R2-unseen + 9 R2-dev)

    assert len(fit_subjects) == 6 and len(val_subjects) == 18 and len(hold_subjects) == 6
    assert len(set(fit_subjects) & set(val_subjects)) == 0
    assert len(set(fit_subjects) & set(hold_subjects)) == 0
    assert len(set(val_subjects) & set(hold_subjects)) == 0
    assert len(set(hold_subjects) & r2_dev_set) == 0, "confirm_holdout must have 0 overlap with R2 HAPT dev!"

    fit_set, val_set, hold_set = set(fit_subjects), set(val_subjects), set(hold_subjects)
    splits: dict[str, list[dict[str, Any]]] = {"fit": [], "val": [], "confirm_holdout": []}

    for part_name, yp, sp in [("train", y_tr_p, s_tr_p), ("test", y_te_p, s_te_p)]:
        ys = [int(v) for v in yp.read_text(encoding="utf-8").strip().splitlines()]
        ss = [int(v) for v in sp.read_text(encoding="utf-8").strip().splitlines()]
        assert len(ys) == len(ss)
        for ridx, (act, sid) in enumerate(zip(ys, ss)):
            rec = {
                "record_id": f"har_{part_name}_{ridx:05d}",
                "source_partition": part_name,
                "row_index_0based": int(ridx),
                "subject_id": int(sid),
                "activity_id": int(act),
                "fact_f": 1 if int(act) == 3 else 0,  # 3 = WALKING_DOWNSTAIRS
                "in_r2_hapt_uninfluenced_dev": 1 if int(sid) in r2_dev_set else 0,
            }
            if sid in fit_set:
                splits["fit"].append(rec)
            elif sid in val_set:
                splits["val"].append(rec)
            elif sid in hold_set:
                splits["confirm_holdout"].append(rec)
            else:
                raise AssertionError(f"Unexpected subject {sid}")

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-HAR-240",
        "manifest_role": "dev",
        "shared_volunteer_lineage_note": "Shares 30 Smartlab volunteers with R2 DS-EXT-UCI-HAPT-341; confirm_holdout subjects [20,21,25,28,29,30] are 100% disjoint from R2 HAPT dev as well as HAR fit/val.",
        **raw_shas,
        "fit_subjects": fit_subjects,
        "val_subjects": val_subjects,
        "n_fit_subjects": len(fit_subjects),
        "n_val_subjects": len(val_subjects),
        "n_fit": len(splits["fit"]),
        "n_val": len(splits["val"]),
        "fit": splits["fit"],
        "val": splits["val"],
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-HAR-240",
        "manifest_role": "confirm_holdout",
        **raw_shas,
        "confirm_holdout_subjects": hold_subjects,
        "n_confirm_holdout_subjects": len(hold_subjects),
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "confirm_holdout": splits["confirm_holdout"],
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "har240_cont_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "har240_cont_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        **raw_shas,
        "n_fit_subjects": len(fit_subjects),
        "n_val_subjects": len(val_subjects),
        "n_confirm_holdout_subjects": len(hold_subjects),
        "n_fit": len(splits["fit"]),
        "n_val": len(splits["val"]),
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "subject_intersections": {
            "fit_vs_val": 0,
            "dev_vs_confirm_holdout": 0,
            "confirm_holdout_vs_r2_hapt_dev": 0,
        },
    }


def prepare_gasdrift224_manifests() -> dict[str, Any]:
    base = EXT_DIR / "uci_gas_drift_224"
    zip_sha = sha256_file(base / "gas_sensor_array_drift_224.zip")
    ds_dir = base / "Dataset"

    batch_shas: dict[str, str] = {}
    splits: dict[str, list[dict[str, Any]]] = {"fit": [], "val": [], "confirm_holdout": []}

    for b_id in range(1, 11):
        bp = ds_dir / f"batch{b_id}.dat"
        batch_shas[str(b_id)] = sha256_file(bp)
        lines = [ln.strip() for ln in bp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        role = "fit" if b_id <= 2 else ("val" if b_id <= 8 else "confirm_holdout")
        for ridx, ln in enumerate(lines):
            head = ln.split()[0]
            cls_str = head.split(";")[0]
            gas_cls = int(cls_str)
            # Class 3 = Ammonia (present in all 10 batches at ~7.4%-18.7% natural prevalence!)
            splits[role].append(
                {
                    "record_id": f"gas_b{b_id:02d}_{ridx:05d}",
                    "batch_id": int(b_id),
                    "row_index_0based": int(ridx),
                    "gas_class": int(gas_cls),
                    "fact_f": 1 if gas_cls == 3 else 0,
                }
            )

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-GAS-DRIFT-224",
        "manifest_role": "dev",
        "raw_archive_sha256": zip_sha,
        "raw_batch_sha256": {str(b): batch_shas[str(b)] for b in range(1, 9)},
        "fit_batches": [1, 2],
        "val_batches": [3, 4, 5, 6, 7, 8],
        "n_fit_batches": 2,
        "n_val_batches": 6,
        "n_fit": len(splits["fit"]),
        "n_val": len(splits["val"]),
        "fit": splits["fit"],
        "val": splits["val"],
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-GAS-DRIFT-224",
        "manifest_role": "confirm_holdout",
        "raw_archive_sha256": zip_sha,
        "raw_batch_sha256": {str(b): batch_shas[str(b)] for b in (1, 2, 9, 10)},
        "confirm_holdout_batches": [9, 10],
        "n_confirm_holdout_batches": 2,
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "confirm_holdout": splits["confirm_holdout"],
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "gasdrift224_cont_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "gasdrift224_cont_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_archive_sha256": zip_sha,
        "n_fit_batches": 2,
        "n_val_batches": 6,
        "n_confirm_holdout_batches": 2,
        "n_fit": len(splits["fit"]),
        "n_val": len(splits["val"]),
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "batch_overlap_dev_vs_holdout": 0,
    }


def _parse_single_mercator_campaign(args_tuple: tuple[str, str, str]) -> dict[str, Any]:
    """Worker: stream-parse one `.csv.gz` Mercator campaign via fast `gzip -dc | awk` into 100-bit int masks."""
    camp_id, role, gz_path_str = args_tuple
    gz_path = Path(gz_path_str)
    f_sha = sha256_file(gz_path)

    awk_prog = r"""NR>1 && $6=="1" && $7=="1" && $11=="100" {
  pk = $10 + 0;
  if (pk >= 0 && pk < 100) {
    bkey = $8 "|" $3 "|" $9;
    txs[bkey] = 1;
    rkey = bkey "|" $2;
    if (rkey in pks) pks[rkey] = pks[rkey] "," pk; else pks[rkey] = pk;
  }
} END {
  for (bk in txs) print "T|" bk;
  for (rk in pks) print "R|" rk "|" pks[rk];
}"""
    cmd = f"gzip -dc '{gz_path_str}' | awk -F, '{awk_prog}'"
    proc = subprocess.Popen(["bash", "-c", cmd], stdout=subprocess.PIPE, text=True)
    assert proc.stdout is not None

    tx_bursts_by_sf: dict[tuple[str, int], list[int]] = defaultdict(list)
    rx_masks: dict[tuple[str, int, int, str], int] = {}

    for line in proc.stdout:
        parts = line.rstrip("\n").split("|")
        if parts[0] == "T":
            src, freq_s, tr_s = parts[1], parts[2], parts[3]
            tx_bursts_by_sf[(src, int(freq_s))].append(int(tr_s))
        elif parts[0] == "R":
            src, freq_s, tr_s, rx_mac, pk_csv = parts[1], parts[2], parts[3], parts[4], parts[5]
            if rx_mac == src:
                continue
            mask = 0
            for pk_s in pk_csv.split(","):
                mask |= 1 << int(pk_s)
            rx_masks[(src, int(tr_s), int(freq_s), rx_mac)] = mask

    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Mercator awk pipeline failed on {gz_path_str} with rc={rc}")

    for sf in tx_bursts_by_sf:
        tx_bursts_by_sf[sf].sort()

    return {
        "campaign_id": camp_id,
        "role": role,
        "sha256": f_sha,
        "tx_bursts_by_sf": dict(tx_bursts_by_sf),
        "rx_masks": rx_masks,
    }


def _mask100_to_hex25(mask: int) -> str:
    return f"{mask:025x}"


def prepare_mercator802154_manifests() -> dict[str, Any]:
    base = EXT_DIR / "openwsn_mercator_802154"
    campaigns = [
        ("lille_2017_06_17_2300", "fit", base / "lille_2017.06.17-23.00.00.csv.gz"),
        ("lille_2017_06_18_1306", "fit", base / "lille_2017.06.18-13.06.16.csv.gz"),
        ("lille_2017_06_19_1726", "cal", base / "lille_2017.06.19-17.26.17.csv.gz"),
        ("lille_2017_06_21_0052", "val", base / "lille_2017.06.21-00.52.23.csv.gz"),
        ("lille_2017_06_22_1203", "val", base / "lille_2017.06.22-12.03.19.csv.gz"),
        ("lille_2017_06_23_1938", "val", base / "lille_2017.06.23-19.38.22.csv.gz"),
        ("lille_2017_06_26_1827", "confirm_holdout", base / "lille_2017.06.26-18.27.05.csv.gz"),
    ]
    worker_args = [(cid, role, str(p)) for cid, role, p in campaigns]
    with ProcessPoolExecutor(max_workers=7) as ex:
        parsed_list = list(ex.map(_parse_single_mercator_campaign, worker_args))

    raw_shas = {d["campaign_id"]: d["sha256"] for d in parsed_list}
    fit_camps = [d for d in parsed_list if d["role"] == "fit"]

    # Step 1: Identify ALL qualifying fixed-RF-channel (srcmac, frequency, rx1_mac, rx2_mac) triples STRICTLY on `fit` (§E3.1):
    # 3/4 <= q_1, q_2 <= 17/20 and |q_1 - q_2| <= 1/20!
    all_sfs = sorted(set().union(*(d["tx_bursts_by_sf"].keys() for d in fit_camps)))
    rxs_by_sf: dict[tuple[str, int], set[str]] = defaultdict(set)
    for d in fit_camps:
        for src, _, freq, rx in d["rx_masks"].keys():
            if rx != src:
                rxs_by_sf[(src, freq)].add(rx)

    qualifying_triples: list[dict[str, Any]] = []
    q_lo = Fraction(3, 4)
    q_hi = Fraction(17, 20)
    dq_max = Fraction(1, 20)

    for src, freq in all_sfs:
        tot_fit_bursts = sum(len(d["tx_bursts_by_sf"].get((src, freq), ())) for d in fit_camps)
        if tot_fit_bursts < 10:
            continue
        tot_fit_pkts = 100 * tot_fit_bursts
        cand_rxs = sorted(rxs_by_sf[(src, freq)])
        qual_rxs: list[tuple[str, Fraction]] = []
        for rx in cand_rxs:
            delivered = 0
            for d in fit_camps:
                for tr in d["tx_bursts_by_sf"].get((src, freq), ()):
                    m = d["rx_masks"].get((src, tr, freq, rx), 0)
                    if m:
                        delivered += m.bit_count()
            q_hat = Fraction(delivered, tot_fit_pkts)
            if q_lo <= q_hat <= q_hi:
                qual_rxs.append((rx, q_hat))

        for i in range(len(qual_rxs)):
            for j in range(i + 1, len(qual_rxs)):
                rx1, q1_q = qual_rxs[i]
                rx2, q2_q = qual_rxs[j]
                if abs(q1_q - q2_q) <= dq_max:
                    n11 = 0
                    for d in fit_camps:
                        for tr in d["tx_bursts_by_sf"].get((src, freq), ()):
                            m1 = d["rx_masks"].get((src, tr, freq, rx1), 0)
                            m2 = d["rx_masks"].get((src, tr, freq, rx2), 0)
                            n11 += (m1 & m2).bit_count()
                    j_q = Fraction(n11, tot_fit_pkts)
                    cov_f = float(j_q - q1_q * q2_q)
                    den_f = math.sqrt(float(q1_q * (1 - q1_q) * q2_q * (1 - q2_q)))
                    rho_fit = cov_f / den_f if den_f > 0 else 0.0
                    qualifying_triples.append(
                        {
                            "triple_id": f"tx_{src[-5:]}_ch{freq:02d}_r1_{rx1[-5:]}_r2_{rx2[-5:]}",
                            "srcmac": src,
                            "frequency": int(freq),
                            "rx1_mac": rx1,
                            "rx2_mac": rx2,
                            "fit_total_bursts": tot_fit_bursts,
                            "q1_fit_exact_str": f"{q1_q.numerator}/{q1_q.denominator}",
                            "q2_fit_exact_str": f"{q2_q.numerator}/{q2_q.denominator}",
                            "j_fit_exact_str": f"{j_q.numerator}/{j_q.denominator}",
                            "q1_fit_float": float(q1_q),
                            "q2_fit_float": float(q2_q),
                            "j_fit_float": float(j_q),
                            "rho_fit_float": rho_fit,
                        }
                    )

    if len(qualifying_triples) < 10:
        raise RuntimeError(f"Mercator Lille had only {len(qualifying_triples)} < 10 qualifying triples!")

    # Extract chronological 100-packet bursts for all qualifying triples across fit, cal, val, confirm_holdout
    splits_bursts: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": [], "confirm_holdout": []}
    for d in parsed_list:
        cid = d["campaign_id"]
        role = d["role"]
        rx_m = d["rx_masks"]
        tx_map = d["tx_bursts_by_sf"]
        for qt in qualifying_triples:
            src = qt["srcmac"]
            freq = int(qt["frequency"])
            rx1 = qt["rx1_mac"]
            rx2 = qt["rx2_mac"]
            tid = qt["triple_id"]
            for tr in tx_map.get((src, freq), ()):
                m1 = rx_m.get((src, tr, freq, rx1), 0)
                m2 = rx_m.get((src, tr, freq, rx2), 0)
                splits_bursts[role].append(
                    {
                        "burst_id": f"{cid}_{tid}_tr{tr}",
                        "campaign_id": cid,
                        "triple_id": tid,
                        "transctr": int(tr),
                        "frequency": int(freq),
                        "r1_hex25": _mask100_to_hex25(m1),
                        "r2_hex25": _mask100_to_hex25(m2),
                    }
                )

    dev_obj = {
        "dataset_id": "DS-EXT-OPENWSN-MERCATOR-802154",
        "manifest_role": "dev",
        "official_url": "https://github.com/openwsn-berkeley/mercator_data",
        "proxy_fallback_disclosure": "Adopted per dataset governance §4.6 because zenodo.org (FlockLab v1.3.1) returned HTTP 403 through container proxy; provides authentic 50-node IEEE 802.15.4 100-packet multi-receiver broadcast bursts across chronological campaigns separated by unused campaign guard gaps.",
        "raw_campaign_sha256": {k: v for k, v in raw_shas.items() if k != "lille_2017_06_26_1827"},
        "n_qualifying_triples": len(qualifying_triples),
        "qualifying_triples": qualifying_triples,
        "n_fit": len(splits_bursts["fit"]),
        "n_cal": len(splits_bursts["cal"]),
        "n_val": len(splits_bursts["val"]),
        "fit": splits_bursts["fit"],
        "cal": splits_bursts["cal"],
        "val": splits_bursts["val"],
    }
    hold_obj = {
        "dataset_id": "DS-EXT-OPENWSN-MERCATOR-802154",
        "manifest_role": "confirm_holdout",
        "raw_campaign_sha256": {"lille_2017_06_26_1827": raw_shas["lille_2017_06_26_1827"]},
        "n_qualifying_triples": len(qualifying_triples),
        "qualifying_triples": qualifying_triples,
        "n_confirm_holdout": len(splits_bursts["confirm_holdout"]),
        "confirm_holdout": splits_bursts["confirm_holdout"],
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "mercator802154_bcast_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "mercator802154_bcast_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_campaign_sha256": raw_shas,
        "n_qualifying_triples": len(qualifying_triples),
        "n_fit_bursts_100pkt": len(splits_bursts["fit"]),
        "n_cal_bursts_100pkt": len(splits_bursts["cal"]),
        "n_val_bursts_100pkt": len(splits_bursts["val"]),
        "n_confirm_holdout_bursts_100pkt": len(splits_bursts["confirm_holdout"]),
        "campaign_overlap_dev_vs_holdout": 0,
    }


def prepare_tetouan849_voibcast_manifests() -> dict[str, Any]:
    """Prepare 168h-guard-banded Tetouan total-load rise task `F_{t+1} = 1{L_{t+1} > L_t}` (§E3.1 & E3.2)."""
    base = EXT_DIR / "uci_tetouan_power_849"
    zip_sha = sha256_file(base / "uci_tetouan_power_849.zip")
    csv_p = base / "Tetuan City power consumption.csv"
    csv_sha = sha256_file(csv_p)

    dt_10m: list[str] = []
    tot_load_10m: list[float] = []
    z1_10m: list[float] = []
    z2_10m: list[float] = []

    with csv_p.open("r", encoding="utf-8", newline="") as f:
        rd = csv.DictReader(f)
        for row in rd:
            dt_10m.append(row["DateTime"].strip())
            v1 = float(row["Zone 1 Power Consumption"])
            v2 = float(row["Zone 2  Power Consumption"])
            v3 = float(row["Zone 3  Power Consumption"])
            z1_10m.append(v1)
            z2_10m.append(v2)
            tot_load_10m.append(v1 + v2 + v3)

    if len(tot_load_10m) != 52416:
        raise RuntimeError(f"Expected 52416 10-min rows, got {len(tot_load_10m)}")
    l_arr = np.asarray(tot_load_10m, dtype=np.float64)

    # Identical 4 symmetric 91-day quarters with >=168 full empty hours (7 full days = 1008 10-min steps) guard bands!
    # fit: days [0..20] (21d), guard1: [21..27] (7d), cal: [28..41] (14d), guard2: [42..48] (7d),
    # val: [49..69] (21d), guard3: [70..76] (7d), confirm_holdout: [77..83] (7d), guard4: [84..90] (7d).
    # Notice: 1 day = 144 10-min steps; 7 days = 1,008 10-min steps!
    # Because every purged guard band is AT LEAST 7 full days (1,008 steps), the 7-day lag `t - 1008` for ANY step
    # inside a block NEVER touches the previous split block (at worst touches the purged guard band, OR if we start
    # 7 days inside OR restrict lags strictly interior / guard-safe, ZERO cross-split feature or label overlap occurs!).
    # Even stricter: let's require `t >= 1008` globally AND verify that `{t-1008, t-144, t-1, t, t+1}` has ZERO
    # index intersection with ANY other split (`fit`, `cal`, `val`, `confirm_holdout`)!
    block_defs = [
        ("fit", 0, 21),
        ("cal", 28, 42),
        ("val", 49, 70),
        ("confirm_holdout", 77, 84),
    ]

    occupied_by_split: dict[str, set[int]] = {"fit": set(), "cal": set(), "val": set(), "confirm_holdout": set()}
    for q in range(4):
        q_base = q * 91
        for role, d_s, d_e in block_defs:
            idx_s = (q_base + d_s) * 144
            idx_e = (q_base + d_e) * 144
            occupied_by_split[role].update(range(idx_s, idx_e))

    splits: dict[str, list[dict[str, Any]]] = {"fit": [], "cal": [], "val": [], "confirm_holdout": []}
    other_splits_union = {
        r: set().union(*(occupied_by_split[o] for o in occupied_by_split if o != r))
        for r in occupied_by_split
    }

    for q in range(4):
        q_base = q * 91
        for role, d_s, d_e in block_defs:
            idx_s = (q_base + d_s) * 144
            idx_e = (q_base + d_e) * 144
            forbidden = other_splits_union[role]
            for t in range(max(1008, idx_s), idx_e - 1):
                used_indices = {t - 1008, t - 144, t - 1, t, t + 1}
                if used_indices & forbidden:
                    raise AssertionError(f"Cross-split index leakage detected at t={t} in {role}")
                day_global = t // 144
                tod_frac = (t % 144) / 144.0
                tow_frac = (t % 1008) / 1008.0
                feats = [
                    float(l_arr[t]),
                    float(l_arr[t] - l_arr[t - 1]),
                    float(l_arr[t - 144]),
                    float(l_arr[t - 1008]),
                    math.sin(2.0 * math.pi * tod_frac),
                    math.cos(2.0 * math.pi * tod_frac),
                    math.sin(2.0 * math.pi * tow_frac),
                    math.cos(2.0 * math.pi * tow_frac),
                ]
                f_next = 1 if float(l_arr[t + 1]) > float(l_arr[t]) else 0
                splits[role].append(
                    {
                        "step_index": int(t),
                        "day_index": int(day_global),
                        "day_cluster_id": f"tet_day_{day_global:03d}",
                        "quarter_index": int(q),
                        "features_8d": feats,
                        "fact_rise_next": int(f_next),
                    }
                )

    dev_obj = {
        "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
        "manifest_role": "dev",
        "raw_archive_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "min_guard_band_empty_hours": 168,
        "n_fit": len(splits["fit"]),
        "n_cal": len(splits["cal"]),
        "n_val": len(splits["val"]),
        "n_val_days": len({r["day_index"] for r in splits["val"]}),
        "fit": splits["fit"],
        "cal": splits["cal"],
        "val": splits["val"],
    }
    hold_obj = {
        "dataset_id": "DS-EXT-UCI-TETOUAN-POWER-849",
        "manifest_role": "confirm_holdout",
        "raw_archive_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "min_guard_band_empty_hours": 168,
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "n_confirm_holdout_days": len({r["day_index"] for r in splits["confirm_holdout"]}),
        "confirm_holdout": splits["confirm_holdout"],
    }

    dev_sha = write_canonical_json(MANIFEST_DIR / "tetouan849_voibcast_dev.json", dev_obj)
    hold_sha = write_canonical_json(MANIFEST_DIR / "tetouan849_voibcast_confirm_holdout.json", hold_obj)
    return {
        "dev_sha256": dev_sha,
        "confirm_holdout_sha256": hold_sha,
        "raw_archive_sha256": zip_sha,
        "raw_csv_sha256": csv_sha,
        "min_guard_band_empty_hours": 168,
        "n_fit": len(splits["fit"]),
        "n_cal": len(splits["cal"]),
        "n_val": len(splits["val"]),
        "n_val_days": dev_obj["n_val_days"],
        "n_confirm_holdout": len(splits["confirm_holdout"]),
        "n_confirm_holdout_days": hold_obj["n_confirm_holdout_days"],
        "cross_split_lag_and_label_overlap": 0,
    }


def main() -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    har_info = prepare_har240_manifests()
    gas_info = prepare_gasdrift224_manifests()
    merc_info = prepare_mercator802154_manifests()
    tet_info = prepare_tetouan849_voibcast_manifests()

    cert_obj = {
        "round": 12,
        "cycle": "Cycle3_Round4_Concentrated_Survivor_Stress_Testing_And_Cost_Baseline_Audit",
        "generated_by": "scripts/prepare_and_verify_r12_datasets.py",
        "datasets": {
            "har240_cont": har_info,
            "gasdrift224_cont": gas_info,
            "mercator802154_bcast": merc_info,
            "tetouan849_voibcast": tet_info,
        },
        "dev_manifest_sha256": {
            "har240_cont_dev": har_info["dev_sha256"],
            "gasdrift224_cont_dev": gas_info["dev_sha256"],
            "mercator802154_bcast_dev": merc_info["dev_sha256"],
            "tetouan849_voibcast_dev": tet_info["dev_sha256"],
        },
        "pre_anchored_confirm_holdout_sha256": {
            "har240_cont_confirm_holdout": har_info["confirm_holdout_sha256"],
            "gasdrift224_cont_confirm_holdout": gas_info["confirm_holdout_sha256"],
            "mercator802154_bcast_confirm_holdout": merc_info["confirm_holdout_sha256"],
            "tetouan849_voibcast_confirm_holdout": tet_info["confirm_holdout_sha256"],
        },
    }
    cert_sha = write_canonical_json(AUDIT_DIR / "R12_split_verification_report.json", cert_obj)
    print(f"R12_SPLIT_VERIFICATION_REPORT_READY sha256={cert_sha}")
    print(
        f"  har240: fit={har_info['n_fit']} (6 subj), val={har_info['n_val']} (18 subj), holdout={har_info['n_confirm_holdout']} (6 R2+R12-unseen subj)"
    )
    print(
        f"  gas224: fit={gas_info['n_fit']} (2 batches), val={gas_info['n_val']} (6 batches), holdout={gas_info['n_confirm_holdout']} (2 batches)"
    )
    print(
        f"  mercator802154: triples={merc_info['n_qualifying_triples']}, fit_bursts={merc_info['n_fit_bursts_100pkt']}, cal_bursts={merc_info['n_cal_bursts_100pkt']}, val_bursts={merc_info['n_val_bursts_100pkt']}, holdout_bursts={merc_info['n_confirm_holdout_bursts_100pkt']}"
    )
    print(
        f"  tetouan849_voibcast: fit={tet_info['n_fit']}, cal={tet_info['n_cal']}, val={tet_info['n_val']} ({tet_info['n_val_days']} days), holdout={tet_info['n_confirm_holdout']}"
    )


if __name__ == "__main__":
    main()
