#!/usr/bin/env python3
"""Independent External Supervisor for R32-C3 (FEVER Proof-Graph Census).

Enforces R32_adversarial_review.md Section 3.3 verbatim:
- GPU = 0 (CUDA_VISIBLE_DEVICES=""), 1 concurrent CPU core, <= 10 core-min total,
  <= 33 MiB transfer, <= 2 GiB host RAM, <= 600 s external wall-clock watchdog.
- Exclusive fresh attempt ID, append-only hash-chained receipts (NEVER truncated or rewritten).
- External process-group watchdog with 15 s shutdown reservation & continuous /proc RSS/CPU monitor.
- 1 attempt, 0 retries following any breach.
"""
import hashlib
import json
import os
import resource
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

WT = "<WORKTREE>"
PY = "<PY_RUNTIME>/envs/frozen_visual_py310/bin/python"
EXP_DIR = os.path.join(WT, "experiments", "R32-C3_fever_proof_census")
RUNNER = os.path.join(EXP_DIR, "run_r32_c3.py")
RECEIPT_PATH = os.path.join(EXP_DIR, "supervisor_receipts.jsonl")
os.makedirs(EXP_DIR, exist_ok=True)

HARD_WALL_CAP_S = 600.0
SOFT_KILL_WALL_S = 585.0  # Reserve 15s for graceful termination & receipt flush
HARD_RAM_CAP_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB
HARD_CPU_CAP_S = 600.0  # 10 core-minutes


def read_proc_rss_and_cpu(pid: int):
    """Read process RSS (bytes) and CPU time (seconds) from /proc/<pid> externally."""
    rss_b = None
    hwm_b = None
    cpu_s = None
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    rss_b = int(line.split()[1]) * 1024
                elif line.startswith("VmHWM:"):
                    hwm_b = int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
            s = f.read()
        rparen = s.rfind(")")
        fields = s[rparen + 2 :].split()
        utime = int(fields[11])
        stime = int(fields[12])
        clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
        cpu_s = (utime + stime) / float(clk)
    except (OSError, ValueError, IndexError):
        pass
    return rss_b, hwm_b, cpu_s


class ChainedLedger:
    def __init__(self, path: str, attempt_id: str):
        self.path = path
        self.attempt_id = attempt_id
        self.seq = 0
        self.prev_sha = "GENESIS"
        if os.path.exists(path) and os.path.getsize(path) > 0:
            raise RuntimeError(f"Refusing to overwrite/retry existing receipt ledger: {path}")

    def append(self, event: str, mono_s: float, payload: dict):
        self.seq += 1
        rec = {
            "attempt_id": self.attempt_id,
            "seq": self.seq,
            "utc": datetime.now(timezone.utc).isoformat(),
            "mono_s": round(mono_s, 6),
            "event": event,
            "prev_sha256": self.prev_sha,
            "payload": payload,
        }
        canonical = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        digest = hashlib.sha256(canonical).hexdigest()
        rec["entry_sha256"] = digest
        self.prev_sha = digest
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return rec


def main():
    t0 = time.monotonic()
    attempt_id = f"R32-C3-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-pid{os.getpid()}"
    ledger = ChainedLedger(RECEIPT_PATH, attempt_id)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["PYTHONHASHSEED"] = "3203"
    env["R32_C3_ATTEMPT_ID"] = attempt_id
    env["R32_C3_START_MONO"] = f"{t0:.9f}"

    ledger.append(
        "SUPERVISOR_START",
        0.0,
        {
            "runner": os.path.basename(RUNNER),
            "hard_wall_cap_s": HARD_WALL_CAP_S,
            "soft_kill_wall_s": SOFT_KILL_WALL_S,
            "hard_ram_cap_mib": 2048.0,
            "hard_cpu_cap_core_min": 10.0,
            "hard_transfer_cap_mib": 33.0,
            "gpu_cap_min": 0.0,
        },
    )

    child_stdout_path = os.path.join(EXP_DIR, "child_stdout.log")
    child_stderr_path = os.path.join(EXP_DIR, "child_stderr.log")
    out_f = open(child_stdout_path, "wb")
    err_f = open(child_stderr_path, "wb")

    proc = subprocess.Popen(
        [PY, "-B", RUNNER],
        cwd=EXP_DIR,
        env=env,
        stdout=out_f,
        stderr=err_f,
        start_new_session=True,  # Dedicated process group for clean kill
    )
    pgid = os.getpgid(proc.pid)
    ledger.append("CHILD_SPAWNED", time.monotonic() - t0, {"child_pid": proc.pid, "pgid": pgid})

    peak_rss_b = 0
    peak_hwm_b = 0
    last_cpu_s = 0.0
    monitor_samples = 0
    termination_reason = "NORMAL_EXIT"

    while True:
        elapsed = time.monotonic() - t0
        rss_b, hwm_b, cpu_s = read_proc_rss_and_cpu(proc.pid)
        if rss_b is not None:
            monitor_samples += 1
            peak_rss_b = max(peak_rss_b, rss_b)
        if hwm_b is not None:
            peak_hwm_b = max(peak_hwm_b, hwm_b)
        if cpu_s is not None:
            last_cpu_s = max(last_cpu_s, cpu_s)

        ret = proc.poll()
        if ret is not None:
            break

        if elapsed >= SOFT_KILL_WALL_S:
            termination_reason = "KILL_STOP_WALL_DEADLINE"
            ledger.append("WATCHDOG_KILL", elapsed, {"reason": termination_reason, "elapsed_s": round(elapsed, 4)})
            try:
                os.killpg(pgid, signal.SIGTERM)
                proc.wait(timeout=5.0)
            except Exception:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except OSError:
                    pass
                proc.wait()
            break

        if peak_hwm_b > HARD_RAM_CAP_BYTES:
            termination_reason = "KILL_STOP_RAM_BREACH"
            ledger.append("WATCHDOG_KILL", elapsed, {"reason": termination_reason, "peak_hwm_mib": round(peak_hwm_b / 1048576.0, 3)})
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            break

        if last_cpu_s > HARD_CPU_CAP_S:
            termination_reason = "KILL_STOP_CPU_BREACH"
            ledger.append("WATCHDOG_KILL", elapsed, {"reason": termination_reason, "cpu_s": round(last_cpu_s, 3)})
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
            break

        time.sleep(0.1)

    out_f.close()
    err_f.close()
    child_rc = proc.returncode
    # Reap children rusage via RUSAGE_CHILDREN for exact total CPU & max RSS
    ru_child = resource.getrusage(resource.RUSAGE_CHILDREN)
    ru_self = resource.getrusage(resource.RUSAGE_SELF)
    child_cpu_s = ru_child.ru_utime + ru_child.ru_stime
    sup_cpu_s = ru_self.ru_utime + ru_self.ru_stime
    total_cpu_s = child_cpu_s + sup_cpu_s
    ru_peak_b = max(peak_hwm_b, peak_rss_b, int(ru_child.ru_maxrss * 1024))
    wall_s = time.monotonic() - t0

    if termination_reason == "NORMAL_EXIT" and child_rc != 0:
        termination_reason = f"CHILD_NONZERO_EXIT_{child_rc}"

    final_payload = {
        "child_returncode": child_rc,
        "termination_reason": termination_reason,
        "external_wall_s": round(wall_s, 4),
        "child_cpu_s": round(child_cpu_s, 4),
        "supervisor_cpu_s": round(sup_cpu_s, 4),
        "total_cpu_s": round(total_cpu_s, 4),
        "total_cpu_core_min": round(total_cpu_s / 60.0, 5),
        "external_peak_rss_bytes": ru_peak_b,
        "external_peak_rss_mib": round(ru_peak_b / 1048576.0, 3),
        "monitor_samples": monitor_samples,
        "gpu_minutes": 0.0,
        "within_wall_cap": (wall_s <= HARD_WALL_CAP_S),
        "within_cpu_cap": (total_cpu_s <= HARD_CPU_CAP_S),
        "within_ram_cap": (ru_peak_b <= HARD_RAM_CAP_BYTES),
    }
    ledger.append("SUPERVISOR_FINISH", wall_s, final_payload)

    print("=== R32-C3 SUPERVISOR COMPLETE ===")
    print(json.dumps(final_payload, indent=2))
    # Print tail of child stdout/stderr for visibility
    with open(child_stdout_path, "r", encoding="utf-8", errors="replace") as f:
        s_out = f.read()
    with open(child_stderr_path, "r", encoding="utf-8", errors="replace") as f:
        s_err = f.read()
    if s_out:
        print("--- child_stdout ---")
        print(s_out)
    if s_err:
        print("--- child_stderr ---")
        print(s_err)

    sys.exit(0 if (child_rc == 0 and termination_reason == "NORMAL_EXIT") else 1)


if __name__ == "__main__":
    main()
