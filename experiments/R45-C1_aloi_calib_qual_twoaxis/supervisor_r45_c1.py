#!/usr/bin/env python3
"""
Independent External Supervisor for R45-C1 (ALOI-CALIB Qualification & Prospective Two-Axis Evaluation).

Fixes R32-C1's P0 audit failure while retaining 100% of R32's OS-level isolation:
  1. Genuine OS-level mount & network namespace isolation via `unshare -m -n`:
     - Physically overmounts ALOI_CONFIRM, aloi_view (tar), datasets_r*, external_datasets,
       hf, models, and public_vision_datasets with empty read-only tmpfs.
     - Replaces rounds/R28/manifests with a tmpfs containing ONLY a ro bind-mount of
       aloi_calib_manifest.json (physically hiding aloi_confirm_manifest.json).
     - Empty network namespace (0 external network interfaces).
  2. External C LD_PRELOAD open_audit.so logging every dataset/manifest/checkpoint/forbidden
     open directly to supervisor-owned append-only FD 9 (`external_open_audit.log`) and denying
     forbidden paths with EACCES.
  3. FIXED Independent External GPU Memory Monitor (PID-namespace-safe!):
     - Snapshots `nvidia-smi -i <GPU> --query-compute-apps=pid,used_gpu_memory` BEFORE launch.
     - Detects child's unique host PID during its controlled +768 MiB CUDA handshake window
       (delta >= 500 MiB on target GPU), verifies uniqueness, polls THAT host PID every 1.0 s
       in `external_device_monitor.jsonl` (missing -> "UNKNOWN", NEVER 0.0!), and verifies
       clean host-PID disappearance after child exit!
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
PY = "<FROZEN_RUNTIME>/envs/frozen_visual_py310/bin/python"
EXP_DIR = os.path.join(WT, "experiments", "R45-C1_aloi_calib_qual_twoaxis")
RUNNER = os.path.join(EXP_DIR, "run_r45_c1.py")
AUDIT_SO = os.path.join(WT, "experiments", "R32-C1_dinov2_aloi_preproc_qual", "open_audit.so")

RECEIPT_PATH = os.path.join(EXP_DIR, "supervisor_receipts.jsonl")
OPEN_LOG_PATH = os.path.join(EXP_DIR, "external_open_audit.log")
MONITOR_PATH = os.path.join(EXP_DIR, "external_device_monitor.jsonl")
HANDSHAKE_READY = os.path.join(EXP_DIR, ".handshake_ready")
HANDSHAKE_ACK = os.path.join(EXP_DIR, ".handshake_ack")

GPU_INDEX = os.environ.get("R45_C1_GPU_INDEX", "0")
HARD_WALL_CAP_S = 1200.0  # 20.0 GPU-min generous hard cap (expected ~10-12 min pure FP32)
HARD_VRAM_MIB = 16384.0   # 16.0 GiB hard ceiling


def nvsmi_snap(gpu_idx: str) -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
        text=True, timeout=3.0,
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
        "<PUBLIC_DATASETS>",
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
    tmp_bind = "<TMPDIR>/r45_c1_calib_bind.json"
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
    assert os.path.exists(AUDIT_SO), f"Missing open_audit.so at {AUDIT_SO}"
    os.makedirs(EXP_DIR, exist_ok=True)
    for p in (RECEIPT_PATH, OPEN_LOG_PATH, MONITOR_PATH, HANDSHAKE_READY, HANDSHAKE_ACK):
        if os.path.exists(p):
            os.remove(p)

    t0 = time.monotonic()
    attempt_id = f"R45-C1-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-pid{os.getpid()}"
    seq_box, prev_box = [0], ["GENESIS"]

    snap_before = nvsmi_snap(GPU_INDEX)
    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "SUPERVISOR_START", 0.0, {
        "gpu_index": GPU_INDEX,
        "hard_wall_cap_s": HARD_WALL_CAP_S,
        "hard_vram_mib": HARD_VRAM_MIB,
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
    env["R45_C1_ATTEMPT_ID"] = attempt_id
    env["R45_C1_START_MONO"] = f"{t0:.9f}"
    env["R32_OPEN_AUDIT_FD"] = str(open_log_fd)  # open_audit.so reads R32_OPEN_AUDIT_FD!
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

    matched_host_pid = None
    max_host_gpu_mib = 0.0
    pos_samples = 0
    total_samples = 0
    unknown_samples = 0
    vram_breach = False
    wall_breach = False

    try:
        while proc.poll() is None:
            el = time.monotonic() - t0
            if el > HARD_WALL_CAP_S:
                wall_breach = True
                os.killpg(proc.pid, signal.SIGKILL)
                break

            # Perform external host-PID binding once child signals HANDSHAKE_READY
            if matched_host_pid is None and os.path.exists(HANDSHAKE_READY):
                time.sleep(0.35)
                snap_now = nvsmi_snap(GPU_INDEX)
                deltas = {
                    pid: snap_now[pid] - snap_before.get(pid, 0.0)
                    for pid in snap_now
                    if (pid not in snap_before) and (snap_now[pid] >= 500.0)
                }
                if len(deltas) == 1:
                    matched_host_pid = next(iter(deltas.keys()))
                    hs_rec = {
                        "matched_host_pid": matched_host_pid,
                        "handshake_gpu_mib": snap_now[matched_host_pid],
                        "snap_before": {str(k): v for k, v in snap_before.items()},
                        "snap_at_handshake": {str(k): v for k, v in snap_now.items()},
                    }
                    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "HOST_PID_BOUND", el, hs_rec)
                    Path(HANDSHAKE_ACK).write_text(json.dumps(hs_rec, indent=2) + "\n")
                    print(f"[SUPERVISOR] Bound host PID {matched_host_pid} ({snap_now[matched_host_pid]:.0f} MiB) at {el:.2f}s", flush=True)
                else:
                    # Fallback delta >= 500 MiB even if reused PID
                    deltas2 = {pid: snap_now[pid] - snap_before.get(pid, 0.0) for pid in snap_now if snap_now[pid] - snap_before.get(pid, 0.0) >= 500.0}
                    if len(deltas2) == 1:
                        matched_host_pid = next(iter(deltas2.keys()))
                        hs_rec = {"matched_host_pid": matched_host_pid, "handshake_gpu_mib": snap_now[matched_host_pid], "delta_mib": deltas2[matched_host_pid]}
                        append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "HOST_PID_BOUND", el, hs_rec)
                        Path(HANDSHAKE_ACK).write_text(json.dumps(hs_rec, indent=2) + "\n")
                        print(f"[SUPERVISOR] Bound host PID {matched_host_pid} (delta {deltas2[matched_host_pid]:.0f} MiB) at {el:.2f}s", flush=True)

            if matched_host_pid is not None:
                try:
                    sn = nvsmi_snap(GPU_INDEX)
                    val = sn.get(matched_host_pid, None)
                    total_samples += 1
                    if val is None:
                        unknown_samples += 1
                        mon_f.write(json.dumps({"t": round(el, 3), "host_pid": matched_host_pid, "gpu_mib": "UNKNOWN"}) + "\n")
                    else:
                        if val > 0.0:
                            pos_samples += 1
                        max_host_gpu_mib = max(max_host_gpu_mib, val)
                        mon_f.write(json.dumps({"t": round(el, 3), "host_pid": matched_host_pid, "gpu_mib": val}) + "\n")
                        if val > HARD_VRAM_MIB:
                            vram_breach = True
                            os.killpg(proc.pid, signal.SIGKILL)
                            break
                    mon_f.flush()
                except Exception as exc:
                    total_samples += 1
                    unknown_samples += 1
                    mon_f.write(json.dumps({"t": round(el, 3), "host_pid": matched_host_pid, "gpu_mib": "UNKNOWN", "err": str(exc)}) + "\n")
                    mon_f.flush()

            time.sleep(0.5 if matched_host_pid is None else 1.0)
    finally:
        rc = proc.wait()
        out_f.close()
        err_f.close()
        mon_f.close()

    # Post-exit lifecycle verification: confirm matched_host_pid disappeared from nvidia-smi!
    time.sleep(0.5)
    snap_after = nvsmi_snap(GPU_INDEX)
    host_pid_exited_cleanly = (matched_host_pid is not None) and (matched_host_pid not in snap_after)

    # Audit external_open_audit.log for ZERO ALOI_CONFIRM / forbidden opens
    open_lines = Path(OPEN_LOG_PATH).read_text(encoding="utf-8", errors="replace").splitlines() if os.path.exists(OPEN_LOG_PATH) else []
    confirm_hits = [ln for ln in open_lines if ("CONFIRM" in ln.upper() or "DENIED" in ln.upper() or "BLOCKED" in ln.upper())]

    el_total = time.monotonic() - t0
    verdict = (
        "VALID_SUPERVISED_QUALIFICATION"
        if (
            rc == 0
            and not wall_breach
            and not vram_breach
            and matched_host_pid is not None
            and pos_samples >= 30
            and unknown_samples == 0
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
        "wall_breach": wall_breach,
        "vram_breach": vram_breach,
        "total_wall_s": round(el_total, 3),
        "total_gpu_min": round(el_total / 60.0, 4),
        "matched_host_pid": matched_host_pid,
        "host_pid_exited_cleanly": host_pid_exited_cleanly,
        "monitor_total_samples": total_samples,
        "monitor_positive_samples": pos_samples,
        "monitor_unknown_samples": unknown_samples,
        "monitor_max_host_gpu_mib": max_host_gpu_mib,
        "open_audit_total_lines": len(open_lines),
        "open_audit_confirm_or_denied_lines": len(confirm_hits),
    }
    append_receipt(RECEIPT_PATH, seq_box, prev_box, attempt_id, "SUPERVISOR_COMPLETE", el_total, final_payload)
    for p in (HANDSHAKE_READY, HANDSHAKE_ACK):
        if os.path.exists(p):
            os.remove(p)
    print("SUPERVISOR_FINAL:", json.dumps(final_payload, indent=2), flush=True)
    if verdict != "VALID_SUPERVISED_QUALIFICATION":
        sys.exit(1)


if __name__ == "__main__":
    main()
