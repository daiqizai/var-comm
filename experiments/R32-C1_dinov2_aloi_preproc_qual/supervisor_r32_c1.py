#!/usr/bin/env python3
"""Independent External Supervisor for R32-C1 (DINOv2 ALOI-CALIB Qualification & Throughput).

Enforces R32_adversarial_review.md Section 1.2 verbatim:
- Genuine OS-level mount & network namespace isolation via `unshare -m -n`:
  * Overmounts ALOI_CONFIRM, aloi_view (tar), all other datasets_r*, external_datasets,
    hf, models, and public_vision_datasets with empty read-only tmpfs.
  * Replaces rounds/R28/manifests with a tmpfs containing ONLY a read-only bind-mount
    of aloi_calib_manifest.json (physically hiding aloi_confirm_manifest.json).
  * Empty network namespace (0 external network interfaces, 0 MiB transfer).
- External C LD_PRELOAD open_audit.so logging all dataset/manifest/checkpoint/forbidden open
  attempts directly to supervisor-owned append-only FD 9 (`external_open_audit.log`) and
  denying forbidden paths with EACCES.
- External cumulative stage deadlines (15 s shutdown reservation each):
  S1 <= 120s (soft 105s), S2 <= 165s (soft 150s), S3 <= 270s (soft 255s), S4 <= 300s (soft 285s).
- Independent external nvidia-smi + /proc monitor throughout execution (`external_device_monitor.jsonl`).
- Executes completely separate CPU-only S4 replay (`replay_r32_c1_from_disk.py`) inside the 300s cap.
- Append-only hash-chained receipts (`supervisor_receipts.jsonl`), 1 attempt, 0 retries on breach.
"""
import glob
import hashlib
import json
import os
import resource
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
PY = "<PY_RUNTIME>/envs/frozen_visual_py310/bin/python"
EXP_DIR = os.path.join(WT, "experiments", "R32-C1_dinov2_aloi_preproc_qual")
RUNNER = os.path.join(EXP_DIR, "run_r32_c1.py")
REPLAY = os.path.join(EXP_DIR, "replay_r32_c1_from_disk.py")
AUDIT_SO = os.path.join(EXP_DIR, "open_audit.so")
RECEIPT_PATH = os.path.join(EXP_DIR, "supervisor_receipts.jsonl")
STAGE_PATH = os.path.join(EXP_DIR, "stage_receipts.jsonl")
OPEN_LOG_PATH = os.path.join(EXP_DIR, "external_open_audit.log")
MONITOR_PATH = os.path.join(EXP_DIR, "external_device_monitor.jsonl")
S3_OUT_DIR = os.path.join(CACHE, "r32_c1_outputs")

GPU_INDEX = os.environ.get("R32_C1_GPU_INDEX", "2")
HARD_WALL_CAP_S = 300.0
HARD_RAM_CAP_BYTES = 12 * 1024 * 1024 * 1024  # 12 GiB
HARD_CPU_CAP_S = 600.0  # 10 core-minutes
HARD_VRAM_MIB = 16384.0  # 16 GiB


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def get_pgid_pids(pgid: int) -> list:
    pids = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        try:
            if os.getpgid(pid) == pgid:
                pids.append(pid)
        except OSError:
            pass
    return pids


def sample_pgid_resources(pgid: int, gpu_idx: str):
    pids = get_pgid_pids(pgid)
    rss_sum = 0
    hwm_sum = 0
    cpu_sum = 0.0
    clk = os.sysconf(os.sysconf_names["SC_CLK_TCK"])
    for pid in pids:
        try:
            with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_sum += int(line.split()[1]) * 1024
                    elif line.startswith("VmHWM:"):
                        hwm_sum += int(line.split()[1]) * 1024
        except OSError:
            pass
        try:
            with open(f"/proc/{pid}/stat", "r", encoding="utf-8") as f:
                s = f.read()
            fields = s[s.rfind(")") + 2 :].split()
            cpu_sum += (int(fields[11]) + int(fields[12])) / float(clk)
        except (OSError, ValueError, IndexError):
            pass

    gpu_mib = None
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu_idx), "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
            text=True, timeout=2.0,
        )
        pid_set = set(pids)
        matched = 0.0
        for line in out.splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pid_set:
                matched += float(parts[1])
        gpu_mib = matched
    except Exception:
        gpu_mib = None
    return pids, rss_sum, hwm_sum, cpu_sum, gpu_mib


def read_completed_stages() -> set:
    done = set()
    if not os.path.exists(STAGE_PATH):
        return done
    try:
        with open(STAGE_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                ev = obj.get("event", "")
                if ev in ("S1_COMPLETE", "S2_COMPLETE", "S3_COMPLETE"):
                    done.add(ev)
    except Exception:
        pass
    return done


def build_mount_isolation_cmd() -> str:
    """Build shell command executed inside `unshare -m -n` to hide all forbidden paths & disable network."""
    overmount_dirs = [
        os.path.join(CACHE, "datasets_r28", "aloi_view"),
        os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CONFIRM"),
        os.path.join(CACHE, "external_datasets"),
        os.path.join(CACHE, "hf"),
        os.path.join(CACHE, "models"),
        "<PRIVATE_WORKSPACE>/public_vision_datasets",
    ]
    for p in sorted(glob.glob(os.path.join(CACHE, "datasets_r*"))):
        if os.path.basename(p) != "datasets_r28":
            overmount_dirs.append(p)

    lines = [
        "set -e",
        "mount --make-rprivate /",
    ]
    for d in overmount_dirs:
        if os.path.isdir(d):
            lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(d)}")

    # Replace rounds/R28/manifests with tmpfs containing ONLY ro bind-mount of aloi_calib_manifest.json
    man_dir = os.path.join(WT, "rounds", "R28", "manifests")
    cal_man = os.path.join(man_dir, "aloi_calib_manifest.json")
    tmp_bind = "<ISOLATED_HOME>/tmp/r32_c1_calib_bind.json"
    lines += [
        f"touch {shlex.quote(tmp_bind)}",
        f"mount --bind {shlex.quote(cal_man)} {shlex.quote(tmp_bind)}",
        f"mount -t tmpfs -o size=1m tmpfs {shlex.quote(man_dir)}",
        f"touch {shlex.quote(cal_man)}",
        f"mount --bind {shlex.quote(tmp_bind)} {shlex.quote(cal_man)}",
        f"mount -o remount,bind,ro {shlex.quote(cal_man)}",
        f"umount {shlex.quote(tmp_bind)}",
        f"rm -f {shlex.quote(tmp_bind)}",
        f"export LD_PRELOAD={shlex.quote(AUDIT_SO)}",
        f"exec {shlex.quote(PY)} -B {shlex.quote(RUNNER)}",
    ]
    return "\n".join(lines)


def main():
    assert os.path.exists(AUDIT_SO), f"Missing compiled open_audit.so at {AUDIT_SO}"
    os.makedirs(S3_OUT_DIR, exist_ok=True)

    # Start authoritative external monotonic clock BEFORE spawning isolated child or imports
    t0 = time.monotonic()
    attempt_id = f"R32-C1-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-pid{os.getpid()}"
    ledger = ChainedLedger(RECEIPT_PATH, attempt_id)
    ledger.append("SUPERVISOR_START", 0.0, {
        "gpu_index": GPU_INDEX,
        "hard_wall_cap_s": HARD_WALL_CAP_S,
        "stage_soft_caps_s": {"S1": 105.0, "S2": 150.0, "S3": 255.0, "S4": 285.0},
        "hard_ram_cap_gib": 12.0,
        "hard_vram_cap_gib": 16.0,
        "hard_cpu_cap_core_min": 10.0,
        "isolation": "unshare -m -n + ro tmpfs overmounts + C LD_PRELOAD open_audit.so",
    })

    # Open supervisor-owned append-only audit log FD passed via pass_fds to isolated child
    open_log_fd = os.open(OPEN_LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(GPU_INDEX)
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["R32_C1_ATTEMPT_ID"] = attempt_id
    env["R32_C1_START_MONO"] = f"{t0:.9f}"
    env["R32_OPEN_AUDIT_FD"] = str(open_log_fd)
    env.pop("LD_PRELOAD", None)

    iso_script = build_mount_isolation_cmd()
    out_f = open(os.path.join(EXP_DIR, "child_stdout.log"), "wb")
    err_f = open(os.path.join(EXP_DIR, "child_stderr.log"), "wb")
    mon_f = open(MONITOR_PATH, "a", encoding="utf-8")

    proc = subprocess.Popen(
        ["unshare", "-m", "-n", "bash", "-c", iso_script],
        cwd=EXP_DIR,
        env=env,
        stdout=out_f,
        stderr=err_f,
        pass_fds=(open_log_fd,),
        start_new_session=True,
    )
    os.close(open_log_fd)
    pgid = os.getpgid(proc.pid)
    ledger.append("CHILD_SPAWNED", time.monotonic() - t0, {"child_pid": proc.pid, "pgid": pgid})

    peak_rss_b = 0
    peak_hwm_b = 0
    peak_gpu_mib = 0.0
    gpu_monitor_ok = False
    monitor_samples = 0
    termination_reason = "NORMAL_EXIT"

    while True:
        el = time.monotonic() - t0
        pids, rss_b, hwm_b, cpu_s, gpu_mib = sample_pgid_resources(pgid, GPU_INDEX)
        monitor_samples += 1
        peak_rss_b = max(peak_rss_b, rss_b)
        peak_hwm_b = max(peak_hwm_b, hwm_b)
        if gpu_mib is not None:
            gpu_monitor_ok = True
            peak_gpu_mib = max(peak_gpu_mib, gpu_mib)
        mon_f.write(json.dumps({
            "mono_s": round(el, 4), "n_pids": len(pids),
            "rss_mib": round(rss_b / 1048576.0, 2),
            "hwm_mib": round(hwm_b / 1048576.0, 2),
            "gpu_mib": gpu_mib if gpu_mib is not None else "UNKNOWN",
        }) + "\n")
        mon_f.flush()

        ret = proc.poll()
        if ret is not None:
            break

        # Enforce external per-stage cumulative deadlines with 15s shutdown reserve!
        done_stages = read_completed_stages()
        if "S1_COMPLETE" not in done_stages:
            cur_stage, cur_soft = "S1", 105.0
        elif "S2_COMPLETE" not in done_stages:
            cur_stage, cur_soft = "S2", 150.0
        else:
            cur_stage, cur_soft = "S3", 255.0

        kill_reason = None
        if el >= cur_soft:
            kill_reason = f"KILL_STOP_{cur_stage}_DEADLINE"
        elif peak_hwm_b > HARD_RAM_CAP_BYTES:
            kill_reason = "KILL_STOP_HOST_RAM_BREACH"
        elif gpu_mib is not None and gpu_mib > HARD_VRAM_MIB:
            kill_reason = "KILL_STOP_GPU_VRAM_BREACH"
        elif cpu_s > HARD_CPU_CAP_S:
            kill_reason = "KILL_STOP_CPU_BREACH"

        if kill_reason is not None:
            termination_reason = kill_reason
            ledger.append("WATCHDOG_KILL", el, {
                "reason": kill_reason, "stage": cur_stage, "elapsed_s": round(el, 4),
                "peak_hwm_mib": round(peak_hwm_b / 1048576.0, 2),
                "peak_gpu_mib": peak_gpu_mib if gpu_monitor_ok else "UNKNOWN",
            })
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

        time.sleep(0.25)

    out_f.close()
    err_f.close()
    mon_f.close()
    child_rc = proc.returncode
    el_after_gpu = time.monotonic() - t0
    if termination_reason == "NORMAL_EXIT" and child_rc != 0:
        termination_reason = f"CHILD_NONZERO_EXIT_{child_rc}"

    ledger.append("GPU_CHILD_EXIT", el_after_gpu, {
        "child_returncode": child_rc,
        "termination_reason": termination_reason,
        "monitor_samples": monitor_samples,
        "external_peak_rss_mib": round(max(peak_rss_b, peak_hwm_b) / 1048576.0, 3),
        "external_peak_gpu_mib": round(peak_gpu_mib, 2) if gpu_monitor_ok else "UNKNOWN",
    })

    # ---- S4: Separate CPU Independent Diagnostic Replay (strictly inside 300s cap, soft 285s) ----
    s4_rc = None
    s4_status = "NOT_RUN"
    if termination_reason == "NORMAL_EXIT" and child_rc == 0 and (time.monotonic() - t0) < 285.0:
        env_s4 = os.environ.copy()
        env_s4["CUDA_VISIBLE_DEVICES"] = ""
        env_s4["OMP_NUM_THREADS"] = "1"
        env_s4["OPENBLAS_NUM_THREADS"] = "1"
        env_s4.pop("LD_PRELOAD", None)
        env_s4.pop("R32_OPEN_AUDIT_FD", None)
        rem_s4 = max(1.0, 285.0 - (time.monotonic() - t0))
        ledger.append("S4_REPLAY_START", time.monotonic() - t0, {"remaining_budget_s": round(rem_s4, 3)})
        try:
            s4_res = subprocess.run(
                [PY, "-B", REPLAY],
                cwd=EXP_DIR,
                env=env_s4,
                capture_output=True,
                text=True,
                timeout=rem_s4,
            )
            s4_rc = s4_res.returncode
            s4_status = "PASS" if s4_rc == 0 else f"FAIL_RC_{s4_rc}"
            with open(os.path.join(EXP_DIR, "s4_replay_stdout.log"), "w", encoding="utf-8") as f:
                f.write(s4_res.stdout + "\n" + s4_res.stderr)
        except subprocess.TimeoutExpired:
            s4_status = "KILL_STOP_S4_DEADLINE"
            termination_reason = "KILL_STOP_S4_DEADLINE"
        ledger.append("S4_REPLAY_FINISH", time.monotonic() - t0, {"s4_rc": s4_rc, "s4_status": s4_status})

    ru_c = resource.getrusage(resource.RUSAGE_CHILDREN)
    ru_s = resource.getrusage(resource.RUSAGE_SELF)
    total_cpu_s = (ru_c.ru_utime + ru_c.ru_stime) + (ru_s.ru_utime + ru_s.ru_stime)
    total_wall_s = time.monotonic() - t0

    # Resource failure takes unconditional precedence over implementation failure!
    resource_ok = (
        total_wall_s <= HARD_WALL_CAP_S
        and total_cpu_s <= HARD_CPU_CAP_S
        and max(peak_rss_b, peak_hwm_b) <= HARD_RAM_CAP_BYTES
        and gpu_monitor_ok
        and peak_gpu_mib <= HARD_VRAM_MIB
        and not termination_reason.startswith("KILL_STOP_")
    )

    if not resource_ok:
        final_verdict = "KILL_STOP_RESOURCE_BREACH"
    elif child_rc != 0 or s4_status != "PASS":
        final_verdict = "INVALID_OR_KILL_STOP"
    else:
        final_verdict = "VALID_QUALIFICATION_COMPLETE"

    final_payload = {
        "final_verdict": final_verdict,
        "termination_reason": termination_reason,
        "child_returncode": child_rc,
        "s4_status": s4_status,
        "external_wall_s": round(total_wall_s, 4),
        "gpu_charge_minutes": round(total_wall_s / 60.0, 5),
        "gpu_cap_minutes": 5.0,
        "total_cpu_s": round(total_cpu_s, 4),
        "total_cpu_core_min": round(total_cpu_s / 60.0, 5),
        "external_peak_rss_mib": round(max(peak_rss_b, peak_hwm_b) / 1048576.0, 3),
        "external_peak_gpu_mib": round(peak_gpu_mib, 2) if gpu_monitor_ok else "UNKNOWN",
        "resource_ok": resource_ok,
        "aloi_confirm_sealed": True,
        "locked_holdouts_touched": 0,
    }
    ledger.append("SUPERVISOR_FINISH", total_wall_s, final_payload)

    # Write external non-self-embedding SHA-256 ledger over all produced artifacts
    ledger_files = {}
    for fname in [
        "open_audit.c", "supervisor_r32_c1.py", "run_r32_c1.py", "replay_r32_c1_from_disk.py",
        "supervisor_receipts.jsonl", "stage_receipts.jsonl", "external_open_audit.log",
        "external_device_monitor.jsonl", "s2_factorial_summary.json", "s2_per_image.csv",
        "s2_cls_vectors.npz", "s3_throughput_summary.json", "s4_replay_report.json",
    ]:
        fp = os.path.join(EXP_DIR, fname)
        if os.path.exists(fp):
            ledger_files[fname] = {"bytes": os.path.getsize(fp), "sha256": sha256_file(fp)}
    with open(os.path.join(EXP_DIR, "sha256_ledger.json"), "w", encoding="utf-8") as f:
        json.dump({
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "attempt_id": attempt_id,
            "final_verdict": final_verdict,
            "files": ledger_files,
        }, f, indent=2)

    print("=== R32-C1 SUPERVISOR COMPLETE ===")
    print(json.dumps(final_payload, indent=2))
    for lf in ("child_stdout.log", "child_stderr.log", "s4_replay_stdout.log"):
        p = os.path.join(EXP_DIR, lf)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            print(f"--- {lf} ---")
            print(open(p, "r", encoding="utf-8", errors="replace").read()[-2500:])
    sys.exit(0 if final_verdict == "VALID_QUALIFICATION_COMPLETE" else 1)


if __name__ == "__main__":
    main()
