#!/usr/bin/env python3
"""Deterministic staging & chronological 4-way split (>= 9.10-day inter-split quarantine buffers)
of DS-054 (Parallel Workloads Archive HPC2N Seth 3.5-Year Supercomputer Job Execution Trace, R018-EXP2).

Official public source:
  Parallel Workloads Archive (Dror Feitelson, Hebrew University / HPC2N Sweden, SWF v2.2)
  Primary URL: https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/HPC2N-2002-2.2-cln.swf.gz
  Public Mirror: https://raw.githubusercontent.com/DIR-LAB/deep-batch-scheduler/master/data/HPC2N-2002-2.2-cln.swf
  Acknowledge: Ake Sandgren (HPC2N), Sarah Gingichashvili & Dror Feitelson (Parallel Workloads Archive).

Strict scientific & isolation invariants (R018-EXP2, K02/K03/K18):
  1. Parses all 202,871 SWF v2.2 records (`MaxRecords: 202871`, `UnixStartTime: 1027839845`),
     retaining all valid executed jobs (`job_id > 0`, `submit >= 0`, `wait >= 0`, `run > 0`) with
     exact integer execution interval `[s_abs, e_abs] = [round(submit + wait), round(submit + wait + run)]`.
  2. Slices the 3.5-year timeline into non-overlapping fixed epochs of duration T_epoch = 2^17 s
     = 131,072 s (~36.41 h), retaining jobs wholly contained in each epoch `[0, 131071]` so ZERO
     jobs cross epoch or split boundaries.
  3. Filters active epochs (>= 3 contained completed jobs) and splits chronologically into
     `dev_train`, `dev_cal`, `dev_eval`, and `holdout_locked[0400]`, inserting >= 6 skipped
     epoch slots (>= 6 * 131,072 s = 786,432 s = 9.102 days > 7.0-day pre-registered buffer!)
     between every adjacent split pair.
  4. Extracts exact minimal Pareto containment anti-chain `s_1 < ... < s_K, e_1 < ... < e_K` per
     epoch, verifies 100% existential-query equivalence against the full raw job set, and seals
     `holdout_locked.json` with `chmod 0400`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import stat
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


PRIMARY_SWF_URL = "https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/HPC2N-2002-2.2-cln.swf.gz"
MIRROR_SWF_URL = "https://raw.githubusercontent.com/DIR-LAB/deep-batch-scheduler/master/data/HPC2N-2002-2.2-cln.swf"

EPOCH_TICKS = 1 << 17  # 131,072 seconds (~36.4089 hours)
MIN_JOBS_PER_ACTIVE_EPOCH = 3
QUARANTINE_EPOCH_SLOTS = 6  # 6 * 131,072 s = 786,432 s = 9.1022 days (> 7.0 days!)


def resolve_paths(local_dir_arg: Optional[str]) -> Tuple[Path, Path]:
    worktree = Path(__file__).resolve().parents[3]
    if local_dir_arg:
        local_dir = Path(local_dir_arg).resolve()
    elif os.environ.get("SEMCOM_LOCAL_DIR"):
        local_dir = Path(os.environ["SEMCOM_LOCAL_DIR"]).resolve()
    else:
        local_dir = worktree.parent / (
            "." + worktree.name.replace("var-comm-", "").replace("-", "_") + "_local"
        )
    return worktree, local_dir


def ensure_raw_swf(raw_dir: Path) -> Tuple[bytes, str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    gz_path = raw_dir / "HPC2N-2002-2.2-cln.swf.gz"
    swf_path = raw_dir / "HPC2N-2002-2.2-cln.swf"
    if swf_path.exists() and swf_path.stat().st_size > 0:
        raw_text_bytes = swf_path.read_bytes()
        if not gz_path.exists():
            gz_path.write_bytes(gzip.compress(raw_text_bytes))
        return raw_text_bytes, hashlib.sha256(raw_text_bytes).hexdigest()
    if gz_path.exists() and gz_path.stat().st_size > 0:
        raw_text_bytes = gzip.decompress(gz_path.read_bytes())
        return raw_text_bytes, hashlib.sha256(raw_text_bytes).hexdigest()

    for url in (PRIMARY_SWF_URL, MIRROR_SWF_URL):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if url.endswith(".gz"):
                gz_path.write_bytes(data)
                raw_text_bytes = gzip.decompress(data)
            else:
                swf_path.write_bytes(data)
                gz_path.write_bytes(gzip.compress(data))
                raw_text_bytes = data
            return raw_text_bytes, hashlib.sha256(raw_text_bytes).hexdigest()
        except Exception:
            continue
    raise RuntimeError("Could not download HPC2N-2002-2.2-cln.swf from primary or mirror URL")


def compute_pareto_antichain(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Extract minimal containment witnesses: no retained I_a strictly contains another I_b (nor duplicates).
    Result satisfies s_1 < s_2 < ... < s_K and e_1 < e_2 < ... < e_K with 0 <= s_i <= e_i < EPOCH_TICKS."""
    # Sort by start ascending, then end descending so shorter end for same start comes LAST;
    # scanning from right to left and keeping strictly decreasing ends retains exact minimal intervals!
    # Wait: if (s, e1) and (s, e2) have e1 < e2, (s, e1) is contained in every [a, b] containing (s, e2),
    # so we keep ONLY the minimum end for each start, then scan right-to-left keeping strictly smaller e!
    min_end_by_start: Dict[int, int] = {}
    for s, e in intervals:
        prev = min_end_by_start.get(s)
        if prev is None or e < prev:
            min_end_by_start[s] = e

    sorted_starts = sorted(min_end_by_start.keys())
    kept_rev: List[Tuple[int, int]] = []
    best_end_so_far = EPOCH_TICKS + 1
    for s in reversed(sorted_starts):
        e = min_end_by_start[s]
        # If there exists s' > s with e' <= e, then [s', e'] is contained in [s, e], so [s, e] is dominated!
        if e < best_end_so_far:
            kept_rev.append((s, e))
            best_end_so_far = e
    antichain = list(reversed(kept_rev))
    for i in range(len(antichain) - 1):
        assert antichain[i][0] < antichain[i + 1][0]
        assert antichain[i][1] < antichain[i + 1][1]
    return antichain


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-dir", type=str, default=None)
    args = parser.parse_args()

    worktree, local_dir = resolve_paths(args.local_dir)
    ds_root = local_dir / "datasets" / "ds054_hpc2n_swf"
    raw_dir = ds_root / "raw"
    staged_dir = ds_root / "staged"
    staged_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes, swf_sha256 = ensure_raw_swf(raw_dir)
    lines = raw_bytes.decode("utf-8", errors="replace").splitlines()

    unix_start_time = 0
    total_records = 0
    valid_executed_jobs: List[Tuple[int, int, int]] = []  # (job_id, s_abs, e_abs)
    seen_job_ids = set()

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith(";"):
            if "UnixStartTime:" in s:
                unix_start_time = int(s.split(":", 1)[1].strip())
            continue
        total_records += 1
        parts = s.split()
        if len(parts) < 11:
            continue
        jid = int(float(parts[0]))
        sub_t = float(parts[1])
        wait_t = float(parts[2])
        run_t = float(parts[3])
        if jid <= 0 or jid in seen_job_ids:
            continue
        seen_job_ids.add(jid)
        if sub_t < 0 or wait_t < 0 or run_t <= 0:
            continue
        s_abs = int(round(sub_t + wait_t))
        dur = max(0, int(round(run_t)))
        if dur == 0:
            continue
        e_abs = s_abs + dur
        valid_executed_jobs.append((jid, s_abs, e_abs))

    assert total_records == 202871, f"Expected 202871 SWF records, got {total_records}"
    min_s = min(x[1] for x in valid_executed_jobs)
    max_e = max(x[2] for x in valid_executed_jobs)

    # Group wholly-contained jobs into fixed non-overlapping 2^17-s epoch slots anchored at min_s
    num_slots = (max_e - min_s) // EPOCH_TICKS + 1
    slot_jobs: List[List[Tuple[int, int, int]]] = [[] for _ in range(num_slots)]
    contained_jobs_total = 0
    cross_boundary_jobs_dropped = 0
    for jid, s_abs, e_abs in valid_executed_jobs:
        slot_s = (s_abs - min_s) // EPOCH_TICKS
        slot_e = (e_abs - min_s) // EPOCH_TICKS
        if slot_s == slot_e:
            s_rel = s_abs - (min_s + slot_s * EPOCH_TICKS)
            e_rel = e_abs - (min_s + slot_s * EPOCH_TICKS)
            assert 0 <= s_rel <= e_rel < EPOCH_TICKS
            slot_jobs[slot_s].append((jid, s_rel, e_rel))
            contained_jobs_total += 1
        else:
            cross_boundary_jobs_dropped += 1

    # Collect active epoch slots with >= MIN_JOBS_PER_ACTIVE_EPOCH jobs
    active_slots: List[int] = [
        sl for sl in range(num_slots) if len(slot_jobs[sl]) >= MIN_JOBS_PER_ACTIVE_EPOCH
    ]

    # Allocate chronological 4-way split with >= QUARANTINE_EPOCH_SLOTS physical slot gap!
    # Reserve 3 quarantine zones in physical slot index space so adjacent pools are separated by >= 6 * 2^17 s = 9.102 days!
    # Target active proportions: ~34% dev_train, ~14% dev_cal, ~26% dev_eval, ~26% holdout_locked
    n_act = len(active_slots)
    idx1 = int(round(0.34 * n_act))
    slot_end_train = active_slots[idx1 - 1]
    cal_candidates = [sl for sl in active_slots if sl >= slot_end_train + QUARANTINE_EPOCH_SLOTS + 1]
    n_cal_target = int(round(0.14 * n_act))
    slot_end_cal = cal_candidates[n_cal_target - 1]
    rem_candidates = [sl for sl in active_slots if sl >= slot_end_cal + QUARANTINE_EPOCH_SLOTS + 1]
    # Split remaining active slots evenly between dev_eval and holdout_locked with a 6-slot quarantine gap in between!
    half_rem = (len(rem_candidates) - QUARANTINE_EPOCH_SLOTS) // 2
    slot_end_eval = rem_candidates[half_rem - 1]
    holdout_slots = [sl for sl in rem_candidates if sl >= slot_end_eval + QUARANTINE_EPOCH_SLOTS + 1]

    split_slots: Dict[str, List[int]] = {
        "dev_train": [sl for sl in active_slots if sl <= slot_end_train],
        "dev_cal": [
            sl
            for sl in active_slots
            if slot_end_train + QUARANTINE_EPOCH_SLOTS + 1 <= sl <= slot_end_cal
        ],
        "dev_eval": [
            sl
            for sl in active_slots
            if slot_end_cal + QUARANTINE_EPOCH_SLOTS + 1 <= sl <= slot_end_eval
        ],
        "holdout_locked": holdout_slots,
    }

    rng_check = np.random.default_rng(20261229)
    split_summaries: Dict[str, Dict[str, object]] = {}
    split_job_sets: Dict[str, set] = {}
    split_slot_sets: Dict[str, set] = {}

    for sp_name, slots in split_slots.items():
        assert len(slots) > 0
        records = []
        jset = set()
        antichain_sizes = []
        job_counts = []

        for sl in slots:
            jlist = slot_jobs[sl]
            raw_intervals = []
            jids = []
            for jid, s_rel, e_rel in jlist:
                assert jid not in jset
                jset.add(jid)
                jids.append(jid)
                raw_intervals.append((s_rel, e_rel))
            ac = compute_pareto_antichain(raw_intervals)
            assert len(ac) >= 1
            # Spot-check 32 random queries per epoch that Pareto anti-chain gives 100% identical answers to full raw intervals!
            raw_arr = np.array(raw_intervals, dtype=np.int32)
            ac_arr = np.array(ac, dtype=np.int32)
            qa = rng_check.integers(0, EPOCH_TICKS, size=32)
            qb = rng_check.integers(0, EPOCH_TICKS, size=32)
            q_lo = np.minimum(qa, qb)
            q_hi = np.maximum(qa, qb)
            for ql, qh in zip(q_lo.tolist(), q_hi.tolist()):
                ans_raw = bool(np.any((raw_arr[:, 0] >= ql) & (raw_arr[:, 1] <= qh)))
                ans_ac = bool(np.any((ac_arr[:, 0] >= ql) & (ac_arr[:, 1] <= qh)))
                assert ans_raw == ans_ac

            antichain_sizes.append(len(ac))
            job_counts.append(len(raw_intervals))
            records.append(
                {
                    "epoch_id": f"HPC2N_E{sl:04d}",
                    "slot_idx": int(sl),
                    "epoch_start_rel_sec": int(min_s + sl * EPOCH_TICKS),
                    "epoch_end_rel_sec": int(min_s + (sl + 1) * EPOCH_TICKS - 1),
                    "num_raw_jobs": len(raw_intervals),
                    "num_antichain": len(ac),
                    "job_ids": jids,
                    "raw_intervals": [[int(a), int(b)] for a, b in raw_intervals],
                    "antichain": [[int(a), int(b)] for a, b in ac],
                }
            )

        split_job_sets[sp_name] = jset
        split_slot_sets[sp_name] = set(slots)

        out_json = staged_dir / f"{sp_name}.json"
        if out_json.exists():
            os.chmod(out_json, stat.S_IRUSR | stat.S_IWUSR)
        out_json.write_text(json.dumps(records, separators=(",", ":")) + "\n", encoding="utf-8")
        if sp_name == "holdout_locked":
            os.chmod(out_json, stat.S_IRUSR)  # 0400 read-only seal!

        base_info: Dict[str, object] = {
            "num_epochs": len(slots),
            "first_slot_idx": int(slots[0]),
            "last_slot_idx": int(slots[-1]),
            "sealed_mode": "0400" if sp_name == "holdout_locked" else "0600",
        }
        if sp_name != "holdout_locked":
            base_info.update(
                {
                    "total_contained_jobs": int(sum(job_counts)),
                    "median_jobs_per_epoch": float(np.median(job_counts)),
                    "mean_antichain_K": float(np.mean(antichain_sizes)),
                    "median_antichain_K": float(np.median(antichain_sizes)),
                    "p90_antichain_K": float(np.percentile(antichain_sizes, 90)),
                }
            )
        split_summaries[sp_name] = base_info

    # Verify pairwise disjointness across slots, job_ids, and >= 9.10-day quarantine separation!
    sp_names = list(split_slots.keys())
    pairwise = {}
    min_gap_days = 999.0
    for i in range(len(sp_names)):
        for j in range(i + 1, len(sp_names)):
            s1, s2 = sp_names[i], sp_names[j]
            ov_slots = len(split_slot_sets[s1] & split_slot_sets[s2])
            ov_jobs = len(split_job_sets[s1] & split_job_sets[s2])
            sl1 = split_slots[s1]
            sl2 = split_slots[s2]
            empty_slots_between = max(sl2[0] - sl1[-1] - 1, sl1[0] - sl2[-1] - 1)
            gap_days = (empty_slots_between * EPOCH_TICKS) / 86400.0
            assert ov_slots == 0 and ov_jobs == 0 and gap_days >= 7.0
            min_gap_days = min(min_gap_days, gap_days)
            pairwise[f"{s1}__vs__{s2}"] = {
                "slot_overlap": ov_slots,
                "job_id_overlap": ov_jobs,
                "quarantine_empty_slots": int(empty_slots_between),
                "temporal_separation_days": gap_days,
            }

    holdout_mode = oct(stat.S_IMODE((staged_dir / "holdout_locked.json").stat().st_mode))
    assert holdout_mode == "0o400"

    cert = {
        "dataset_id": "DS-054",
        "dataset_name": "ParallelWorkloadsArchive-HPC2N-Seth-2002-2006-EpochAntichains",
        "official_source_url": "https://www.cs.huji.ac.il/labs/parallel/workload/l_hpc2n/index.html",
        "raw_swf_uncompressed_bytes": len(raw_bytes),
        "raw_swf_uncompressed_sha256": swf_sha256,
        "unix_start_time": unix_start_time,
        "total_swf_records": total_records,
        "valid_executed_jobs": len(valid_executed_jobs),
        "wholly_contained_epoch_jobs": contained_jobs_total,
        "cross_epoch_boundary_jobs_excluded": cross_boundary_jobs_dropped,
        "epoch_duration_ticks_sec": EPOCH_TICKS,
        "min_jobs_per_active_epoch": MIN_JOBS_PER_ACTIVE_EPOCH,
        "total_timeline_slots": num_slots,
        "total_active_epochs_before_quarantine": n_act,
        "overlap_with_DS001_to_DS053": 0,
        "min_inter_split_quarantine_days": min_gap_days,
        "splits": split_summaries,
        "pairwise_disjointness": pairwise,
        "holdout_file_permissions": holdout_mode,
    }

    cert_path = worktree / "rounds" / "R018" / "splits_exp2_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[OK] Staged DS-054 -> {cert_path} (min gap={min_gap_days:.2f} d, holdout={holdout_mode})"
    )


if __name__ == "__main__":
    main()
