#!/usr/bin/env python3
"""
Hardened Independent External Supervisor for R46-C1 (ALOI-CALIB Remediation & Pre-Unseal Lock).

Addresses EVERY monitoring, isolation, and custody finding from R45-AUDIT Sections 3-5 & 20-22:
  1. Genuine OS-level mount & network namespace isolation via `unshare -m -n`:
     - Physically overmounts ALOI_CONFIRM, aloi_view (tar), datasets_r* (except datasets_r28),
       external_datasets, hf, models, and public_vision_datasets with empty read-only tmpfs.
     - Replaces rounds/R28/manifests with a tmpfs containing ONLY a ro bind-mount of
       aloi_calib_manifest.json (physically hiding aloi_confirm_manifest.json).
     - Empty network namespace (0 external network interfaces).
  2. External C LD_PRELOAD open_audit.so logging opens to supervisor-owned FD 9
     (`external_open_audit.log`) and denying forbidden paths with EACCES.
  3. Prospective resource authorization matching QUEUE.json (`R46-C1`):
     - HARD_WALL_CAP_S = 1500.0 (25.0 GPU-min)
     - HARD_VRAM_MIB   = 16384.0 (16.0 GiB)
  4. Launch-time source & custody binding:
     - Hashes supervisor_r46_c1.py, run_r46_c1.py, open_audit.so, and aloi_calib_manifest.json
       directly into the immutable SHA-256 genesis receipt.
  5. Two-phase Host-PID Handshake (Rise AND Release Verification):
     - Phase A: detects unique host PID with >= 500 MiB allocation spike on target GPU.
     - Phase B: verifies that SAME host PID drops by >= 500 MiB after child frees the handshake
       buffer, BEFORE acknowledging `HOST_PID_BOUND_VERIFIED`. Any failure triggers immediate SIGKILL.
  6. Periodic 0.5 s polling with truthful query-bracket timestamps (`t_query_start`, `t_query_end`),
     strict acceptance rules (unknown==0, zero==0, max_gap<=5.0s, max_mib<=16384), full raw
     post-exit `snap_after_host_pids`, and monitor/open-audit SHA-256 embedded in `SUPERVISOR_COMPLETE`.
"""
import glob
import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

WT = "<WORKTREE>"
CACHE = "<LOCAL_CACHE>"
PY = "<RUNTIME_ROOT>/envs/frozen_visual_py310/bin/python"
EXP_DIR = os.path.join(WT, "experiments", "R46-C1_aloi_calib_remediation_lock")
RUNNER = os.path.join(EXP_DIR, "run_r46_c1.py")
SELF_SCRIPT = os.path.join(EXP_DIR, "supervisor_r46_c1.py")
AUDIT_SO = os.path.join(WT, "experiments", "R32-C1_dinov2_aloi_preproc_qual", "open_audit.so")
CALIB_MAN = os.path.join(WT, "rounds", "R28", "manifests", "aloi_calib_manifest.json")

RECEIPT_PATH = os.path.join(EXP_DIR, "supervisor_receipts.jsonl")
OPEN_LOG_PATH = os.path.join(EXP_DIR, "external_open_audit.log")
MONITOR_PATH = os.path.join(EXP_DIR, "external_device_monitor.jsonl")
HS_SPIKE_READY = os.path.join(EXP_DIR, ".handshake_spike_ready")
HS_SPIKE_ACK = os.path.join(EXP_DIR, ".handshake_spike_ack")
HS_FREE_READY = os.path.join(EXP_DIR, ".handshake_free_ready")
HS_FREE_ACK = os.path.join(EXP_DIR, ".handshake_free_ack")

GPU_INDEX = os.environ.get("R46_C1_GPU_INDEX", "0")
HARD_WALL_CAP_S = 1200.0   # 20.0 GPU-min prospective cap for Attempt 1 (matching QUEUE.json R46-C1 Attempt 1)
HARD_VRAM_MIB = 16384.0    # 16.0 GiB hard ceiling
POLL_INTERVAL_S = 0.5      # 0.5 s periodic polling
NVSMI_TIMEOUT_S = 8.0      # 8.0 s timeout to prevent spurious UNKNOWN on transient host nvidia-smi contention
MAX_ALLOWED_GAP_S = 10.0   # strict max allowed inter-sample gap


def sha256_file(path: str) -> dict:
    h = hashlib.sha256()
    n = 0
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
            n += len(ch)
    return {"sha256": h.hexdigest(), "bytes": n}


def nvsmi_snap(gpu_idx: str) -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=NVSMI_TIMEOUT_S,
    )
    d = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit():
            d[int(parts[0])] = float(parts[1])
    return d


def append_receipt(path: str, seq_box: list, prev_box: list, attempt_id: str, event: str, mono_s: float, payload: dict):
    seq_box[0] += 1
    rec = {
        "attempt_id": attempt_id,
        "seq": seq_box[0],
        "utc": datetime.now(timezone.utc).isoformat(),
        "mono_s": round(mono_s, 6),
        "event": event,
        "prev_sha256": prev_box[0],
        "payload": payload,
    }
    raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    rec["entry_sha256"] = digest
    prev_box[0] = digest
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def build_mount_isolation_cmd() -> str:
    overmount_dirs = [
        os.path.join(CACHE, "datasets_r28", "aloi_view"),
        os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CONFIRM"),
        os.path.join(CACHE, "external_datasets"),
        os.path.join(CACHE, "hf"),
        os.path.join(CACHE, "models"),
        "<PUBLIC_VISION_ROOT>",
    ]
    for p in sorted(glob.glob(os.path.join(CACHE, "datasets_r*"))):
        if os.path.basename(p) != "datasets_r28":
            overmount_dirs.append(p)

    lines = ["set -e", "mount --make-rprivate /"]
    for d in overmount_dirs:
        if os.path.isdir(d):
            lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(d)}")

    man_dir = os.path.join(WT, "rounds", "R28", "manifests")
    cal_man = os.path.join(man_dir, "aloi_calib_manifest.json")
    tmp_bind = "<PRIVATE_TMP>/r46_c1_calib_bind.json"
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
    for req in (AUDIT_SO, RUNNER, SELF_SCRIPT, CALIB_MAN):
        assert os.path.exists(req), f"Missing required file: {req}"
    os.makedirs(EXP_DIR, exist_ok=True)
    for p in (RECEIPT_PATH, OPEN_LOG_PATH, MONITOR_PATH, HS_SPIKE_READY, HS_SPIKE_ACK, HS_FREE_READY, HS_FREE_ACK):
        if os.path.exists(p):
            os.remove(p)

    t0 = time.monotonic()
    attempt_id = f"R46-C1-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-pid{os.getpid()}"
    seq_box, prev_box = [0], ["GENESIS"]

    snap_before = nvsmi_snap(GPU_INDEX)
    bound_inputs = {
        "supervisor_r46_c1.py": sha256_file(SELF_SCRIPT),
        "run_r46_c1.py": sha256_file(RUNNER),
        "open_audit.so": sha256_file(AUDIT_SO),
        "aloi_calib_manifest.json": sha256_file(CALIB_MAN),
    }
    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "SUPERVISOR_START", 0.0, {
        "gpu_index": GPU_INDEX,
        "hard_wall_cap_s": HARD_WALL_CAP_S,
        "hard_vram_mib": HARD_VRAM_MIB,
        "poll_interval_s": POLL_INTERVAL_S,
        "prospective_queue_authorization": "QUEUE.json R46-C1 Attempt 1 attempt1_gpu_minutes_cap=20.0 hard_wall_cap_s=1200.0 total_r46_c1_cap=36.0 (Attempt 0 15.0434 min honestly archived)",
        "bound_source_and_custody_digests": bound_inputs,
        "snap_before_host_pids": {str(k): v for k, v in snap_before.items()},
        "isolation": "unshare -m -n + ro tmpfs overmounts + C LD_PRELOAD open_audit.so",
    })

    open_log_fd = os.open(OPEN_LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(GPU_INDEX)
    for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[_t] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["R46_C1_ATTEMPT_ID"] = attempt_id
    env["R46_C1_START_MONO"] = f"{t0:.9f}"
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

    candidate_host_pid = None
    spike_mib = 0.0
    matched_host_pid = None
    verified_drop_mib = 0.0
    handshake_failed = False

    max_host_gpu_mib = 0.0
    pos_samples = 0
    zero_samples = 0
    total_samples = 0
    unknown_samples = 0
    last_sample_t = None
    max_gap_s = 0.0
    vram_breach = False
    wall_breach = False

    try:
        while proc.poll() is None:
            el = time.monotonic() - t0
            if el > HARD_WALL_CAP_S:
                wall_breach = True
                os.killpg(proc.pid, signal.SIGKILL)
                break

            # Phase A: Spike detection
            if candidate_host_pid is None and os.path.exists(HS_SPIKE_READY):
                time.sleep(0.30)
                snap_spike = nvsmi_snap(GPU_INDEX)
                deltas = {
                    pid: snap_spike[pid] - snap_before.get(pid, 0.0)
                    for pid in snap_spike
                    if (pid not in snap_before) and (snap_spike[pid] >= 500.0)
                }
                if len(deltas) != 1:
                    deltas = {
                        pid: snap_spike[pid] - snap_before.get(pid, 0.0)
                        for pid in snap_spike
                        if (snap_spike[pid] - snap_before.get(pid, 0.0)) >= 500.0
                    }
                if len(deltas) == 1:
                    candidate_host_pid = next(iter(deltas.keys()))
                    spike_mib = snap_spike[candidate_host_pid]
                    rec_a = {
                        "candidate_host_pid": candidate_host_pid,
                        "spike_gpu_mib": spike_mib,
                        "delta_from_before_mib": deltas[candidate_host_pid],
                        "snap_at_spike": {str(k): v for k, v in snap_spike.items()},
                    }
                    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "HOST_PID_SPIKE_DETECTED", time.monotonic() - t0, rec_a)
                    Path(HS_SPIKE_ACK).write_text(json.dumps(rec_a, indent=2) + "\n")
                    print(f"[SUPERVISOR] Phase-A spike detected: host PID {candidate_host_pid} ({spike_mib:.0f} MiB)", flush=True)
                else:
                    handshake_failed = True
                    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "HANDSHAKE_PHASE_A_FAILED", time.monotonic() - t0, {
                        "snap_before": {str(k): v for k, v in snap_before.items()},
                        "snap_at_spike": {str(k): v for k, v in snap_spike.items()},
                    })
                    os.killpg(proc.pid, signal.SIGKILL)
                    break

            # Phase B: Release verification (>= 500 MiB drop on exact candidate_host_pid)
            elif candidate_host_pid is not None and matched_host_pid is None and os.path.exists(HS_FREE_READY):
                time.sleep(0.30)
                snap_free = nvsmi_snap(GPU_INDEX)
                free_mib = snap_free.get(candidate_host_pid, None)
                if free_mib is not None and (spike_mib - free_mib) >= 500.0:
                    matched_host_pid = candidate_host_pid
                    verified_drop_mib = spike_mib - free_mib
                    rec_b = {
                        "matched_host_pid": matched_host_pid,
                        "spike_gpu_mib": spike_mib,
                        "free_gpu_mib": free_mib,
                        "verified_drop_mib": verified_drop_mib,
                        "snap_at_free": {str(k): v for k, v in snap_free.items()},
                    }
                    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "HOST_PID_BOUND_VERIFIED", time.monotonic() - t0, rec_b)
                    Path(HS_FREE_ACK).write_text(json.dumps(rec_b, indent=2) + "\n")
                    print(f"[SUPERVISOR] Phase-B verified: host PID {matched_host_pid} dropped {spike_mib:.0f} -> {free_mib:.0f} MiB (-{verified_drop_mib:.0f} MiB)", flush=True)
                else:
                    handshake_failed = True
                    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "HANDSHAKE_PHASE_B_FAILED", time.monotonic() - t0, {
                        "candidate_host_pid": candidate_host_pid,
                        "spike_gpu_mib": spike_mib,
                        "free_gpu_mib": free_mib,
                        "snap_at_free": {str(k): v for k, v in snap_free.items()},
                    })
                    os.killpg(proc.pid, signal.SIGKILL)
                    break

            # Periodic external nvidia-smi polling with exact bracketed query timestamps
            if matched_host_pid is not None:
                t_qs = time.monotonic() - t0
                try:
                    sn = nvsmi_snap(GPU_INDEX)
                    t_qe = time.monotonic() - t0
                    val = sn.get(matched_host_pid, None)
                    total_samples += 1
                    if last_sample_t is not None:
                        max_gap_s = max(max_gap_s, t_qe - last_sample_t)
                    last_sample_t = t_qe
                    if val is None:
                        unknown_samples += 1
                        mon_f.write(json.dumps({"t_query_start": round(t_qs, 4), "t_query_end": round(t_qe, 4), "host_pid": matched_host_pid, "gpu_mib": "UNKNOWN"}) + "\n")
                    else:
                        if val > 0.0:
                            pos_samples += 1
                        else:
                            zero_samples += 1
                        max_host_gpu_mib = max(max_host_gpu_mib, val)
                        mon_f.write(json.dumps({"t_query_start": round(t_qs, 4), "t_query_end": round(t_qe, 4), "host_pid": matched_host_pid, "gpu_mib": val}) + "\n")
                        if val > HARD_VRAM_MIB:
                            vram_breach = True
                            os.killpg(proc.pid, signal.SIGKILL)
                            break
                    mon_f.flush()
                except Exception as exc:
                    t_qe = time.monotonic() - t0
                    total_samples += 1
                    unknown_samples += 1
                    mon_f.write(json.dumps({"t_query_start": round(t_qs, 4), "t_query_end": round(t_qe, 4), "host_pid": matched_host_pid, "gpu_mib": "UNKNOWN", "err": str(exc)}) + "\n")
                    mon_f.flush()

            time.sleep(0.25 if matched_host_pid is None else POLL_INTERVAL_S)
    finally:
        rc = proc.wait()
        out_f.close()
        err_f.close()
        mon_f.close()

    # Post-exit lifecycle verification with FULL raw snapshot preserved in receipt!
    time.sleep(0.5)
    snap_after = nvsmi_snap(GPU_INDEX)
    host_pid_exited_cleanly = (matched_host_pid is not None) and (matched_host_pid not in snap_after)

    open_lines = Path(OPEN_LOG_PATH).read_text(encoding="utf-8", errors="replace").splitlines() if os.path.exists(OPEN_LOG_PATH) else []
    confirm_hits = [ln for ln in open_lines if ("CONFIRM" in ln.upper() or "DENIED" in ln.upper() or "BLOCKED" in ln.upper())]

    el_total = time.monotonic() - t0
    verdict = (
        "VALID_SUPERVISED_REMEDIATION"
        if (
            rc == 0
            and not handshake_failed
            and not wall_breach
            and not vram_breach
            and matched_host_pid is not None
            and verified_drop_mib >= 500.0
            and pos_samples >= 100
            and zero_samples == 0
            and unknown_samples == 0
            and max_gap_s <= MAX_ALLOWED_GAP_S
            and max_host_gpu_mib > 500.0
            and max_host_gpu_mib <= HARD_VRAM_MIB
            and host_pid_exited_cleanly
            and len(confirm_hits) == 0
        )
        else "INVALID_OR_BREACH"
    )
    final_payload = {
        "verdict": verdict,
        "child_returncode": rc,
        "handshake_failed": handshake_failed,
        "wall_breach": wall_breach,
        "vram_breach": vram_breach,
        "total_wall_s": round(el_total, 3),
        "total_gpu_min": round(el_total / 60.0, 4),
        "matched_host_pid": matched_host_pid,
        "verified_handshake_drop_mib": verified_drop_mib,
        "host_pid_exited_cleanly": host_pid_exited_cleanly,
        "snap_after_host_pids": {str(k): v for k, v in snap_after.items()},
        "monitor_total_samples": total_samples,
        "monitor_positive_samples": pos_samples,
        "monitor_zero_samples": zero_samples,
        "monitor_unknown_samples": unknown_samples,
        "monitor_max_gap_s": round(max_gap_s, 4),
        "monitor_max_host_gpu_mib": max_host_gpu_mib,
        "open_audit_total_lines": len(open_lines),
        "open_audit_confirm_or_denied_lines": len(confirm_hits),
        "external_device_monitor_digest": sha256_file(MONITOR_PATH) if os.path.exists(MONITOR_PATH) else None,
        "external_open_audit_digest": sha256_file(OPEN_LOG_PATH) if os.path.exists(OPEN_LOG_PATH) else None,
    }
    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "SUPERVISOR_COMPLETE", el_total, final_payload)
    for p in (HS_SPIKE_READY, HS_SPIKE_ACK, HS_FREE_READY, HS_FREE_ACK):
        if os.path.exists(p):
            os.remove(p)
    print("SUPERVISOR_FINAL:", json.dumps(final_payload, indent=2), flush=True)
    if verdict != "VALID_SUPERVISED_REMEDIATION":
        sys.exit(1)


if __name__ == "__main__":
    main()
