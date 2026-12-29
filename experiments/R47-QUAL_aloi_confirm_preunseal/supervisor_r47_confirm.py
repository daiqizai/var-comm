#!/usr/bin/env python3
"""
Confirmation-Specific Hardened External Supervisor for ALOI-CONFIRM (Patches 2, 14, 16).

Supports TWO explicit modes:
  1. Production Confirmation Mode (ONLY authorized after independent xhigh GO on R47-QUAL!):
       - Uses `unshare -m -n` + RO tmpfs overmounts physically hiding ALOI_CALIB, aloi_calib_manifest.json,
         aloi_view tar, r32_c1_outputs, r46_c1_raw_scores, datasets_r* (except datasets_r28/extracted/ALOI_CONFIRM),
         external_datasets, hf, models, and public_vision_datasets.
       - Binds ONLY aloi_confirm_manifest.json (RO), ALOI_CONFIRM/ PNGs (RO), frozen dinov2_wreg_base (RO),
         hashed parameter-only calib_transport_bundle.json (RO), immutable attempt-specific OUT_DIR, and RAW_DIR.
       - Enforces `open_audit_confirm.so` deny-by-default firewall (`R47_ALLOW_*`).
       - Enforces prospective S1-S5 cumulative stage caps (360/660/1180/1320/1500 s, 25.0 GPU-min hard wall cap,
         30 s shutdown margin, 16,384 MiB hard VRAM cap), two-phase +768/-768 MiB host-PID handshake,
         0.5 s polling (8.0 s timeout, 0 UNKNOWN, 0 ZERO, max_gap <= 10.0 s), exact 7,200 unique ALOI_CONFIRM
         PNG reads, 0 BLOCKED_EACCES, raw post-exit snap_after_host_pids, and immutable attempt directory.
  2. `--synthetic-dir <path>` Qualification Mode (0.0 GPU-min, ZERO ALOI-CONFIRM access!):
       - Runs the EXACT same `unshare -m -n` + `open_audit_confirm.so` firewall + receipt chain + monitor
         verdict validator on synthetic dummy fixtures to qualify Patch 16!
"""
import argparse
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
CACHE = "<PRIVATE_CACHE>"
PY = "<PY_RUNTIME>/envs/frozen_visual_py310/bin/python"
CODE_DIR = os.path.join(WT, "experiments", "R47-QUAL_aloi_confirm_preunseal")
RUNNER = os.path.join(CODE_DIR, "run_r47_confirm.py")
REPLAYER = os.path.join(CODE_DIR, "replay_r47_confirm.py")
CORE_PY = os.path.join(CODE_DIR, "confirm_core.py")
SELF_SCRIPT = os.path.join(CODE_DIR, "supervisor_r47_confirm.py")
AUDIT_SO = os.path.join(CODE_DIR, "open_audit_confirm.so")
TRANSPORT_BUNDLE = os.path.join(CODE_DIR, "calib_transport_bundle.json")

CONFIRM_DIR_PROD = os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CONFIRM")
CONFIRM_MAN_PROD = os.path.join(WT, "rounds", "R28", "manifests", "aloi_confirm_manifest.json")
DINO_DIR_PROD = "<CHECKPOINTS_ROOT>/checkpoints/dinov2_wreg_base"

# Prospective Engineering Amendment Stage Caps (Patch 14: supersedes legacy 720s BF16 cap!)
STAGE_CAPS_S = {"S1": 360.0, "S2": 660.0, "S3": 1180.0, "S4": 1320.0, "S5": 1500.0}
HARD_WALL_CAP_S = 1500.0      # 25.0 GPU-min hard wall cap (forecast ~16.0 min)
SHUTDOWN_MARGIN_S = 30.0
HARD_VRAM_MIB = 16384.0       # 16.0 GiB hard ceiling
POLL_INTERVAL_S = 0.5
NVSMI_TIMEOUT_S = 8.0
MAX_ALLOWED_GAP_S = 10.0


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


def evaluate_supervisor_verdict(
    rc: int,
    handshake_failed: bool,
    wall_breach: bool,
    vram_breach: bool,
    matched_host_pid,
    verified_drop_mib: float,
    pos_samples: int,
    zero_samples: int,
    unknown_samples: int,
    max_gap_s: float,
    max_host_gpu_mib: float,
    host_pid_exited_cleanly: bool,
    open_lines: list,
    expected_confirm_png_count: int,
    allow_confirm_dir: str,
    synthetic_cpu: bool = False,
    stage_cap_breach: bool = False,
    mount_receipt_valid: bool = True,
) -> tuple:
    """Pure, testable supervisor verdict evaluator (exercised by Patch 16 synthetic fault-injection tests!)."""
    reasons = []
    if rc != 0:
        reasons.append(f"CHILD_NONZERO_RC_{rc}")
    if wall_breach:
        reasons.append("WALL_CAP_BREACH")
    if stage_cap_breach:
        reasons.append("STAGE_CAP_BREACH")
    if vram_breach:
        reasons.append("VRAM_CAP_BREACH")
    if not mount_receipt_valid:
        reasons.append("MOUNT_RECEIPT_INVALID_OR_MISSING")

    blocked_lines = [ln for ln in open_lines if "BLOCKED_EACCES" in ln]
    calib_lines = [ln for ln in open_lines if ("ALOI_CALIB" in ln or "aloi_calib" in ln)]
    if blocked_lines:
        reasons.append(f"FIREWALL_BLOCKED_ATTEMPTS_{len(blocked_lines)}")
    if calib_lines:
        reasons.append(f"FORBIDDEN_CALIB_ACCESS_{len(calib_lines)}")

    confirm_png_paths = []
    prefix = allow_confirm_dir.rstrip("/") + "/"
    for ln in open_lines:
        parts = ln.split("\t")
        if len(parts) == 3 and parts[1] == "ALLOWED" and parts[2].startswith(prefix) and parts[2].endswith(".png"):
            confirm_png_paths.append(parts[2])
    if len(confirm_png_paths) != expected_confirm_png_count or len(set(confirm_png_paths)) != expected_confirm_png_count:
        reasons.append(f"PNG_READ_COUNT_MISMATCH_total{len(confirm_png_paths)}_uniq{len(set(confirm_png_paths))}_exp{expected_confirm_png_count}")

    if not synthetic_cpu:
        if handshake_failed or matched_host_pid is None or verified_drop_mib < 500.0:
            reasons.append("HOST_PID_HANDSHAKE_UNVERIFIED")
        if pos_samples < 100:
            reasons.append(f"INSUFFICIENT_MONITOR_SAMPLES_{pos_samples}")
        if zero_samples > 0:
            reasons.append(f"ZERO_MONITOR_SAMPLES_{zero_samples}")
        if unknown_samples > 0:
            reasons.append(f"UNKNOWN_MONITOR_SAMPLES_{unknown_samples}")
        if max_gap_s > MAX_ALLOWED_GAP_S:
            reasons.append(f"MONITOR_MAX_GAP_EXCEEDED_{max_gap_s:.3f}s")
        if not (500.0 < max_host_gpu_mib <= HARD_VRAM_MIB):
            reasons.append(f"PEAK_VRAM_OUT_OF_RANGE_{max_host_gpu_mib}")
        if not host_pid_exited_cleanly:
            reasons.append("HOST_PID_STILL_PRESENT_POST_EXIT")

    verdict = "VALID_SUPERVISED_CONFIRMATION" if len(reasons) == 0 else "INVALID_OR_KILL_STOP"
    return verdict, reasons, {
        "open_audit_total_lines": len(open_lines),
        "open_audit_blocked_lines": len(blocked_lines),
        "open_audit_calib_lines": len(calib_lines),
        "open_audit_confirm_png_total": len(confirm_png_paths),
        "open_audit_confirm_png_unique": len(set(confirm_png_paths)),
    }


def build_mount_isolation_cmd(
    confirm_dir: str,
    manifest_path: str,
    mount_receipt_path: str,
    runner_cmd_args: list,
    synthetic_mode: bool,
) -> str:
    overmount_dirs = [
        os.path.join(CACHE, "datasets_r28", "aloi_view"),
        os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CALIB"),
        os.path.join(CACHE, "r32_c1_outputs"),
        os.path.join(CACHE, "r46_c1_raw_scores"),
        os.path.join(CACHE, "external_datasets"),
        os.path.join(CACHE, "hf"),
        os.path.join(CACHE, "models"),
        "<PUBLIC_DATASETS>",
    ]
    if synthetic_mode:
        # In synthetic mode, ALSO physically overmount REAL ALOI_CONFIRM so synthetic tests have ZERO access!
        overmount_dirs.append(CONFIRM_DIR_PROD)

    for p in sorted(glob.glob(os.path.join(CACHE, "datasets_r*"))):
        if os.path.basename(p) != "datasets_r28":
            overmount_dirs.append(p)

    lines = ["set -e", "mount --make-rprivate /"]
    for d in overmount_dirs:
        if os.path.isdir(d):
            lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(d)}")

    # Overmount rounds/R28/manifests with tmpfs; in production bind ONLY aloi_confirm_manifest.json RO!
    man_dir = os.path.join(WT, "rounds", "R28", "manifests")
    if synthetic_mode:
        if os.path.isdir(man_dir):
            lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(man_dir)}")
    else:
        tmp_bind = f"<ISOLATED_TMP>/r47_confirm_man_bind_{os.getpid()}.json"
        lines += [
            f"touch {shlex.quote(tmp_bind)}",
            f"mount --bind {shlex.quote(manifest_path)} {shlex.quote(tmp_bind)}",
            f"mount -t tmpfs -o size=1m tmpfs {shlex.quote(man_dir)}",
            f"touch {shlex.quote(manifest_path)}",
            f"mount --bind {shlex.quote(tmp_bind)} {shlex.quote(manifest_path)}",
            f"mount -o remount,bind,ro {shlex.quote(manifest_path)}",
            f"umount {shlex.quote(tmp_bind)}",
            f"rm -f {shlex.quote(tmp_bind)}",
        ]

    lines += [
        f"cat /proc/self/mountinfo > {shlex.quote(mount_receipt_path)}",
        f"export LD_PRELOAD={shlex.quote(AUDIT_SO)}",
        "exec " + " ".join(shlex.quote(a) for a in runner_cmd_args),
    ]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True, help="Parent directory where immutable attempt dir is created")
    ap.add_argument("--raw-root", required=True, help="Parent directory where immutable S5 raw archive dir is created")
    ap.add_argument("--gpu-index", default="0")
    ap.add_argument("--synthetic-dir", default=None, help="Run in 0-GPU synthetic fixture qualification mode (ALOI_CONFIRM physically hidden!)")
    ap.add_argument("--expected-png-count", type=int, default=7200)
    ap.add_argument("--extra-runner-arg", action="append", default=[])
    ap.add_argument("--wall-cap-s", type=float, default=HARD_WALL_CAP_S)
    args = ap.parse_args()

    synthetic_mode = args.synthetic_dir is not None
    if not synthetic_mode:
        # Hard guard: production confirmation requires explicit env unlock token so accidental runs cannot open CONFIRM!
        if os.environ.get("R48_CONFIRM_AUTHORIZED_AFTER_XHIGH_GO", "") != "YES_CONFIRMED_GO":
            print("ABORT: Production ALOI-CONFIRM access requires explicit R48_CONFIRM_AUTHORIZED_AFTER_XHIGH_GO=YES_CONFIRMED_GO after R47-QUAL xhigh GO!", file=sys.stderr)
            sys.exit(2)

    for req in (AUDIT_SO, RUNNER, REPLAYER, CORE_PY, SELF_SCRIPT, TRANSPORT_BUNDLE):
        assert os.path.exists(req), f"Missing required artifact: {req}"

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt_id = f"{'R47-SYNTH' if synthetic_mode else 'R48-CONFIRM'}-{ts_tag}-pid{os.getpid()}"
    # Immutable attempt-specific directories (NEVER overwrite previous attempts!)
    out_dir = os.path.join(args.out_root, attempt_id)
    raw_dir = os.path.join(args.raw_root, attempt_id)
    os.makedirs(out_dir, exist_ok=False)
    os.makedirs(raw_dir, exist_ok=False)

    if synthetic_mode:
        confirm_dir = os.path.join(args.synthetic_dir, "SYNTH_CONFIRM")
        manifest_path = os.path.join(args.synthetic_dir, "synth_confirm_manifest.json")
        dino_dir = os.path.join(args.synthetic_dir, "SYNTH_DINO")
    else:
        confirm_dir = CONFIRM_DIR_PROD
        manifest_path = CONFIRM_MAN_PROD
        dino_dir = DINO_DIR_PROD

    receipt_path = os.path.join(out_dir, "supervisor_receipts.jsonl")
    open_log_path = os.path.join(out_dir, "external_open_audit.log")
    monitor_path = os.path.join(out_dir, "external_device_monitor.jsonl")
    mount_receipt_path = os.path.join(out_dir, "mount_receipt.txt")
    hs_spike_ready = os.path.join(out_dir, ".handshake_spike_ready")
    hs_spike_ack = os.path.join(out_dir, ".handshake_spike_ack")
    hs_free_ready = os.path.join(out_dir, ".handshake_free_ready")
    hs_free_ack = os.path.join(out_dir, ".handshake_free_ack")

    t0 = time.monotonic()
    seq_box, prev_box = [0], ["GENESIS"]
    snap_before = {} if synthetic_mode else nvsmi_snap(args.gpu_index)

    bound_digests = {
        "supervisor_r47_confirm.py": sha256_file(SELF_SCRIPT),
        "run_r47_confirm.py": sha256_file(RUNNER),
        "replay_r47_confirm.py": sha256_file(REPLAYER),
        "confirm_core.py": sha256_file(CORE_PY),
        "open_audit_confirm.so": sha256_file(AUDIT_SO),
        "calib_transport_bundle.json": sha256_file(TRANSPORT_BUNDLE),
        "manifest": sha256_file(manifest_path),
    }
    append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SUPERVISOR_START", 0.0, {
        "mode": ("SYNTHETIC_QUALIFICATION" if synthetic_mode else "PRODUCTION_ALOI_CONFIRM"),
        "gpu_index": ("CPU_ONLY" if synthetic_mode else args.gpu_index),
        "stage_caps_s": STAGE_CAPS_S,
        "hard_wall_cap_s": args.wall_cap_s,
        "shutdown_margin_s": SHUTDOWN_MARGIN_S,
        "hard_vram_mib": HARD_VRAM_MIB,
        "poll_interval_s": POLL_INTERVAL_S,
        "nvsmi_timeout_s": NVSMI_TIMEOUT_S,
        "max_allowed_gap_s": MAX_ALLOWED_GAP_S,
        "immutable_out_dir": out_dir,
        "immutable_raw_dir": raw_dir,
        "bound_source_and_custody_digests": bound_digests,
        "snap_before_host_pids": {str(k): v for k, v in snap_before.items()},
    })

    open_log_fd = os.open(open_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "" if synthetic_mode else str(args.gpu_index)
    for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[_t] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["R47_ATTEMPT_ID"] = attempt_id
    env["R47_START_MONO"] = f"{t0:.9f}"
    env["R47_OPEN_AUDIT_FD"] = str(open_log_fd)
    env["R47_ALLOW_CONFIRM_DIR"] = confirm_dir
    env["R47_ALLOW_MANIFEST"] = manifest_path
    env["R47_ALLOW_DINO_DIR"] = dino_dir
    env["R47_ALLOW_TRANSPORT_BUNDLE"] = TRANSPORT_BUNDLE
    env["R47_ALLOW_OUT_DIR"] = out_dir
    env["R47_ALLOW_RAW_EXPORT_DIR"] = raw_dir
    env["R47_ALLOW_CODE_DIR"] = CODE_DIR
    env.pop("LD_PRELOAD", None)

    runner_args = [
        PY, "-B", RUNNER,
        "--out-dir", out_dir,
        "--raw-dir", raw_dir,
        "--confirm-dir", confirm_dir,
        "--manifest", manifest_path,
        "--dino-dir", dino_dir,
        "--transport-bundle", TRANSPORT_BUNDLE,
    ]
    if synthetic_mode:
        runner_args.append("--synthetic-mode")
    runner_args.extend(args.extra_runner_arg)

    iso_script = build_mount_isolation_cmd(confirm_dir, manifest_path, mount_receipt_path, runner_args, synthetic_mode)
    out_f = open(os.path.join(out_dir, "child_stdout.log"), "wb")
    err_f = open(os.path.join(out_dir, "child_stderr.log"), "wb")
    mon_f = open(monitor_path, "a", encoding="utf-8")

    proc = subprocess.Popen(
        ["unshare", "-m", "-n", "bash", "-c", iso_script],
        cwd=out_dir,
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
    stage_cap_breach = False
    soft_term_sent = False
    stages_seen = {}

    try:
        while proc.poll() is None:
            el = time.monotonic() - t0
            for stg in ("S1", "S2", "S3", "S4"):
                if stg not in stages_seen and os.path.exists(os.path.join(out_dir, f".stage_{stg}_done")):
                    stages_seen[stg] = round(el, 4)
                    append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_COMPLETED", el, {"stage": stg, "elapsed_s": round(el, 4), "cap_s": STAGE_CAPS_S[stg]})

            if (not synthetic_mode):
                for stg in ("S1", "S2", "S3", "S4"):
                    if (stg not in stages_seen) and (el > STAGE_CAPS_S[stg]):
                        stage_cap_breach = True
                        os.killpg(proc.pid, signal.SIGKILL)
                        break
                if stage_cap_breach:
                    break
                if (not soft_term_sent) and (el > (args.wall_cap_s - SHUTDOWN_MARGIN_S)):
                    soft_term_sent = True
                    wall_breach = True
                    append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SHUTDOWN_MARGIN_SIGTERM", el, {"elapsed_s": round(el, 4), "wall_cap_s": args.wall_cap_s})
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

            if el > args.wall_cap_s:
                wall_breach = True
                os.killpg(proc.pid, signal.SIGKILL)
                break

            if not synthetic_mode:
                if candidate_host_pid is None and os.path.exists(hs_spike_ready):
                    time.sleep(0.30)
                    snap_spike = nvsmi_snap(args.gpu_index)
                    deltas = {p: snap_spike[p] - snap_before.get(p, 0.0) for p in snap_spike if (p not in snap_before) and (snap_spike[p] >= 500.0)}
                    if len(deltas) != 1:
                        deltas = {p: snap_spike[p] - snap_before.get(p, 0.0) for p in snap_spike if (snap_spike[p] - snap_before.get(p, 0.0)) >= 500.0}
                    if len(deltas) == 1:
                        candidate_host_pid = next(iter(deltas.keys()))
                        spike_mib = snap_spike[candidate_host_pid]
                        rec_a = {"candidate_host_pid": candidate_host_pid, "spike_gpu_mib": spike_mib, "snap_at_spike": {str(k): v for k, v in snap_spike.items()}}
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "HOST_PID_SPIKE_DETECTED", time.monotonic() - t0, rec_a)
                        Path(hs_spike_ack).write_text(json.dumps(rec_a, indent=2) + "\n")
                    else:
                        handshake_failed = True
                        os.killpg(proc.pid, signal.SIGKILL)
                        break
                elif candidate_host_pid is not None and matched_host_pid is None and os.path.exists(hs_free_ready):
                    time.sleep(0.30)
                    snap_free = nvsmi_snap(args.gpu_index)
                    free_mib = snap_free.get(candidate_host_pid, None)
                    if free_mib is not None and (spike_mib - free_mib) >= 500.0:
                        matched_host_pid = candidate_host_pid
                        verified_drop_mib = spike_mib - free_mib
                        rec_b = {"matched_host_pid": matched_host_pid, "spike_gpu_mib": spike_mib, "free_gpu_mib": free_mib, "verified_drop_mib": verified_drop_mib, "snap_at_free": {str(k): v for k, v in snap_free.items()}}
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "HOST_PID_BOUND_VERIFIED", time.monotonic() - t0, rec_b)
                        Path(hs_free_ack).write_text(json.dumps(rec_b, indent=2) + "\n")
                    else:
                        handshake_failed = True
                        os.killpg(proc.pid, signal.SIGKILL)
                        break

                if matched_host_pid is not None:
                    t_qs = time.monotonic() - t0
                    try:
                        sn = nvsmi_snap(args.gpu_index)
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

            time.sleep(0.10 if synthetic_mode else (0.25 if matched_host_pid is None else POLL_INTERVAL_S))
    finally:
        rc = proc.wait()
        out_f.close()
        err_f.close()
        mon_f.close()

    snap_after = {}
    host_pid_exited_cleanly = True
    if not synthetic_mode:
        time.sleep(0.5)
        snap_after = nvsmi_snap(args.gpu_index)
        host_pid_exited_cleanly = (matched_host_pid is not None) and (matched_host_pid not in snap_after)

    open_lines = Path(open_log_path).read_text(encoding="utf-8", errors="replace").splitlines() if os.path.exists(open_log_path) else []
    mount_txt = Path(mount_receipt_path).read_text(encoding="utf-8", errors="replace") if os.path.exists(mount_receipt_path) else ""
    mount_receipt_valid = bool(os.path.exists(mount_receipt_path) and ("tmpfs" in mount_txt) and ("ALOI_CALIB" in mount_txt))
    verdict, reasons, open_stats = evaluate_supervisor_verdict(
        rc=rc, handshake_failed=handshake_failed, wall_breach=wall_breach, vram_breach=vram_breach,
        matched_host_pid=matched_host_pid, verified_drop_mib=verified_drop_mib,
        pos_samples=pos_samples, zero_samples=zero_samples, unknown_samples=unknown_samples,
        max_gap_s=max_gap_s, max_host_gpu_mib=max_host_gpu_mib,
        host_pid_exited_cleanly=host_pid_exited_cleanly, open_lines=open_lines,
        expected_confirm_png_count=args.expected_png_count, allow_confirm_dir=confirm_dir,
        synthetic_cpu=synthetic_mode, stage_cap_breach=stage_cap_breach, mount_receipt_valid=mount_receipt_valid,
    )

    el_total = time.monotonic() - t0
    final_payload = {
        "verdict": verdict,
        "reasons": reasons,
        "child_returncode": rc,
        "wall_breach": wall_breach,
        "stage_cap_breach": stage_cap_breach,
        "stages_completed_s": stages_seen,
        "vram_breach": vram_breach,
        "mount_receipt_valid": mount_receipt_valid,
        "mount_receipt_digest": sha256_file(mount_receipt_path) if os.path.exists(mount_receipt_path) else None,
        "total_wall_s": round(el_total, 4),
        "total_gpu_min": 0.0 if synthetic_mode else round(el_total / 60.0, 4),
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
        "open_audit_stats": open_stats,
        "external_device_monitor_digest": sha256_file(monitor_path) if os.path.exists(monitor_path) else None,
        "external_open_audit_digest": sha256_file(open_log_path) if os.path.exists(open_log_path) else None,
        "out_dir": out_dir,
        "raw_dir": raw_dir,
    }
    append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SUPERVISOR_COMPLETE", el_total, final_payload)
    for p in (hs_spike_ready, hs_spike_ack, hs_free_ready, hs_free_ack):
        if os.path.exists(p):
            os.remove(p)
    print("SUPERVISOR_FINAL:", json.dumps(final_payload, indent=2), flush=True)
    if verdict != "VALID_SUPERVISED_CONFIRMATION":
        sys.exit(1)


if __name__ == "__main__":
    main()
