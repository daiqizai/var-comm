#!/usr/bin/env python3
"""External append-only supervisor for R29-P1 (Blind-5: Streaming Speech Self-Conditioning).

Enforces R29_adversarial_review.md Blind-5 strict cumulative compute cap:
- <= 15.0 GPU-minutes (900.0 s CUMULATIVE external wall ceiling across ALL attempts, 15 s teardown margin).
- Reads prior attempt elapsed seconds from append-only supervisor_receipts.jsonl.
- Appends immutable start & end receipts (NEVER truncates or overwrites prior receipts).
"""
import json
import os
import signal
import subprocess
import sys
import time

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
PY = "<PYTHON_BIN>"
OVERLAY = "<PRIVATE_CACHE>/py_overlay_r19"
TOTAL_CAP_S = 900.0
TEARDOWN_MARGIN_S = 15.0


def compute_prior_charged_s(rec_path: str) -> float:
    if not os.path.exists(rec_path):
        return 0.0
    total = 0.0
    for line in open(rec_path, encoding="utf-8"):
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if "elapsed_wall_s" in obj:
            total += float(obj["elapsed_wall_s"])
    return total


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rec_path = os.path.join(OUT_DIR, "supervisor_receipts.jsonl")
    prior_s = compute_prior_charged_s(rec_path)
    rem_hard_cap = TOTAL_CAP_S - TEARDOWN_MARGIN_S - prior_s
    if rem_hard_cap <= 30.0:
        raise RuntimeError(f"Insufficient cumulative budget remaining: prior={prior_s:.2f}s / {TOTAL_CAP_S}s")

    t0 = time.monotonic()
    utc0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    gpu_id = os.environ.get("CUDA_VISIBLE_DEVICES", "unset")

    start_rec = {
        "event": "supervisor_start_attempt2_batched",
        "utc_ts": utc0,
        "start_mono_s": t0,
        "cuda_visible_devices": gpu_id,
        "prior_charged_wall_s": round(prior_s, 4),
        "remaining_hard_cap_s": round(rem_hard_cap, 4),
        "authorized_cumulative_gpu_cap_s": TOTAL_CAP_S,
    }
    with open(rec_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(start_rec) + "\n")

    env = os.environ.copy()
    env["PYTHONPATH"] = OVERLAY + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["R29_P1_SUPERVISOR_START_MONO"] = f"{t0:.9f}"
    env["R29_P1_PRIOR_CHARGED_S"] = f"{prior_s:.4f}"
    env["R29_P1_HARD_CAP_S"] = f"{rem_hard_cap:.3f}"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
    env["OMP_NUM_THREADS"] = "4"
    env["TOKENIZERS_PARALLELISM"] = "false"

    cmd = [PY, "-u", os.path.join(OUT_DIR, "run_r29_p1.py")]
    proc = subprocess.Popen(cmd, env=env)
    timed_out = False
    try:
        rc = proc.wait(timeout=rem_hard_cap)
    except subprocess.TimeoutExpired:
        timed_out = True
        proc.send_signal(signal.SIGTERM)
        try:
            rc = proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            rc = proc.wait()

    elapsed = time.monotonic() - t0
    cum_elapsed = prior_s + elapsed
    end_rec = {
        "event": "supervisor_end_attempt2_batched",
        "utc_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_wall_s": round(elapsed, 4),
        "cumulative_wall_s": round(cum_elapsed, 4),
        "cumulative_gpu_hours_charged": round(cum_elapsed / 3600.0, 6),
        "return_code": int(rc),
        "timed_out": timed_out,
        "within_900s_cumulative_cap": (cum_elapsed <= TOTAL_CAP_S and not timed_out),
    }
    with open(rec_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(end_rec) + "\n")
    print(json.dumps(end_rec))
    sys.exit(124 if timed_out else rc)


if __name__ == "__main__":
    main()
