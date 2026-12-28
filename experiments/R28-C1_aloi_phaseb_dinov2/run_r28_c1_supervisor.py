#!/usr/bin/env python3
"""
External Monotonic-Clock & Process-Group Watchdog Supervisor for R28-C1.
Starts CLOCK_MONOTONIC BEFORE pilot imports or GPU initialization, spawns run_r28_c1.py
in its own process group, enforces the 720.000 s total wall cap (SIGTERM at 705 s,
SIGKILL at 719.5 s), and never mutates sealed artifacts after run_r28_c1.py completes.
"""
import os
import sys
import json
import time
import signal
import subprocess
from datetime import datetime, timezone
from pathlib import Path

WORK = Path(__file__).resolve().parent
PYTHON_BIN = "<PYTHON_BIN>"
PY_OVERLAY = "<PRIVATE_CACHE>/py_overlay_r19"
TMPDIR = "<PRIVATE_CACHE>/tmp"
HARD_CAP_S = 720.0
SOFT_TERM_S = 705.0
KILL_S = 719.5


def main():
    t0_mono = time.monotonic()
    t0_utc = datetime.now(timezone.utc).isoformat()

    env = dict(os.environ)
    env.update(
        CUDA_VISIBLE_DEVICES="1",
        PYTHONPATH=PY_OVERLAY,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        BLIS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:128,expandable_segments:True",
        TMPDIR=TMPDIR,
        R28_START_MONOTONIC=repr(t0_mono),
    )

    # Record pre-launch supervisor receipt BEFORE pilot starts so sha256_ledger.json hashes it with zero post-seal mutation
    start_receipt = dict(
        experiment="R28-C1",
        supervisor="run_r28_c1_supervisor.py",
        start_utc=t0_utc,
        start_monotonic=t0_mono,
        hard_cap_s=HARD_CAP_S,
        soft_term_s=SOFT_TERM_S,
        cuda_visible_devices="1",
        alloc_conf=env["PYTORCH_CUDA_ALLOC_CONF"],
    )
    (WORK / "supervisor_start_receipt.json").write_text(json.dumps(start_receipt, indent=2), encoding="utf-8")

    proc = subprocess.Popen(
        [PYTHON_BIN, "-B", str(WORK / "run_r28_c1.py")],
        cwd=str(WORK),
        env=env,
        start_new_session=True,
    )
    pgid = os.getpgid(proc.pid)
    sent_term = False
    sent_kill = False

    while True:
        rc = proc.poll()
        elapsed = time.monotonic() - t0_mono
        if rc is not None:
            break
        if elapsed >= KILL_S and not sent_kill:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            sent_kill = True
        elif elapsed >= SOFT_TERM_S and not sent_term:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            sent_term = True
        time.sleep(0.25)

    elapsed = time.monotonic() - t0_mono
    print(
        json.dumps(
            dict(
                supervisor_done=True,
                returncode=rc,
                external_elapsed_s=round(elapsed, 4),
                within_720s_cap=(elapsed <= HARD_CAP_S),
                sent_term=sent_term,
                sent_kill=sent_kill,
            )
        ),
        flush=True,
    )
    if rc != 0 or elapsed > HARD_CAP_S:
        sys.exit(rc if rc != 0 else 2)


if __name__ == "__main__":
    main()
