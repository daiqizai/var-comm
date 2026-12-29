#!/usr/bin/env python3
"""
Confirmation-Specific Hardened External Supervisor & Single Final Adjudicator for ALOI-CONFIRM
(`R48-QUAL2`; Resolves P0-01, P0-03, P0-04, P0-10, P0-12, P0-13, P0-14).

Supports TWO strictly separated modes:
  1. Production Confirmation Mode (ZERO flag overrides; requires `--auth-approval-json` signed GO,
     ledger hash verification, rolling GPU quota >= 25.0 min, idle GPU >= 24 GiB, and atomic one-shot
     lock `.r48_c1_oneshot_consumed.lock`!).
  2. `--synthetic-dir <path>` Qualification Mode (0.0 GPU-min, ZERO real ALOI-CONFIRM access; physically
     overmounts real ALOI_CONFIRM and rounds/R28/manifests; supports live deadline-race testing!).
"""
import argparse
import glob
import hashlib
import json
import math
import os
import shlex
import signal
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = os.path.realpath("<WORKTREE>")
CACHE = os.path.realpath("<LOCAL_CACHE>")
PY = os.path.realpath("<FROZEN_RUNTIME>/envs/frozen_visual_py310/bin/python")
RT_ENVS = os.path.realpath("<FROZEN_RUNTIME>/envs")
RT_ASSETS = os.path.realpath("<FROZEN_RUNTIME>/assets/frozen_namespace_v1")
RT_OVERLAY = os.path.realpath(os.path.join(CACHE, "py_overlay_r19"))
CODE_DIR = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

import confirm_core_v2 as cc

RUNNER = os.path.join(CODE_DIR, "run_r48_confirm.py")
REPLAYER = os.path.join(CODE_DIR, "replay_r48_confirm.py")
CORE_PY = os.path.join(CODE_DIR, "confirm_core_v2.py")
SELF_SCRIPT = os.path.join(CODE_DIR, "supervisor_r48_confirm.py")
AUDIT_SO = os.path.join(CODE_DIR, "open_audit_confirm_v2.so")
TRANSPORT_BUNDLE = os.path.join(CODE_DIR, "calib_transport_bundle.json")
PKG_LEDGER = os.path.join(CODE_DIR, "sha256_ledger.json")
QUEUE_JSON = os.path.join(WT, "QUEUE.json")

CONFIRM_DIR_PROD = os.path.realpath(os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CONFIRM"))
CONFIRM_MAN_PROD = os.path.realpath(os.path.join(WT, "rounds", "R28", "manifests", "aloi_confirm_manifest.json"))
DINO_DIR_PROD = os.path.realpath("<FROZEN_CHECKPOINTS>/checkpoints/dinov2_wreg_base")

# Conservative Prospective Engineering Amendment Stage Caps (P0-14: grounded in R46 FP32 93.6s+70.8s+~53s S1 ~218s!)
STAGE_CAPS_S = {"S1": 420.0, "S2": 780.0, "S3": 1200.0, "S4": 1350.0, "S5": 1500.0}
HARD_WALL_CAP_S = 1500.0      # 25.0 GPU-min hard wall cap (forecast ~18.0 min, +39% headroom)
SHUTDOWN_MARGIN_S = 30.0
HARD_VRAM_MIB = 16384.0
MIN_IDLE_GPU_FREE_MIB = 24576.0
POLL_INTERVAL_S = 0.5
NVSMI_TIMEOUT_S = 8.0
MAX_ALLOWED_GAP_S = 10.0
RC_EXEC_FAIL = 10

VALID_SYSCALLS = frozenset({"open", "open64", "openat", "openat64", "fopen", "fopen64"})
VALID_OPEN_STATUSES = frozenset({"ALLOWED_OK", "ALLOWED_ERR", "BLOCKED_EACCES"})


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


def nvsmi_free_mib(gpu_idx: str) -> float:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True, timeout=NVSMI_TIMEOUT_S,
    )
    return float(out.strip().splitlines()[0].strip())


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


def verify_mount_receipt(mount_txt: str, required_tmpfs_targets: list, required_ro_binds: list) -> tuple:
    """Structurally parse /proc/self/mountinfo (P0-04 FIXED!) verifying every tmpfs overmount & RO bind."""
    if not mount_txt.strip():
        return False, ["MOUNT_RECEIPT_EMPTY"]
    by_mp = {}
    for line in mount_txt.splitlines():
        if " - " not in line:
            continue
        left, right = line.split(" - ", 1)
        lf = left.split()
        rf = right.split()
        if len(lf) < 6 or len(rf) < 2:
            continue
        mp = lf[4].replace("\\040", " ")
        m_opts = set(lf[5].split(","))
        fs_type = rf[0]
        sb_opts = set(rf[2].split(",")) if len(rf) >= 3 else set()
        # Keep the LAST (top-most) mount at each mount point!
        by_mp[mp] = (fs_type, m_opts, sb_opts)

    errs = []
    for t in required_tmpfs_targets:
        rt = os.path.realpath(t)
        info = by_mp.get(rt)
        if info is None:
            errs.append(f"MISSING_TMPFS_OVERMOUNT:{rt}")
        else:
            fs_t, m_opts, sb_opts = info
            if fs_t != "tmpfs" or ("ro" not in m_opts and "ro" not in sb_opts):
                errs.append(f"INVALID_TMPFS_OVERMOUNT:{rt}:fs={fs_t}:opts={sorted(m_opts)}")
    for b in required_ro_binds:
        rb = os.path.realpath(b)
        info = by_mp.get(rb)
        if info is None:
            errs.append(f"MISSING_RO_BIND:{rb}")
        else:
            _, m_opts, sb_opts = info
            if ("ro" not in m_opts) and ("ro" not in sb_opts):
                errs.append(f"BIND_NOT_READONLY:{rb}:opts={sorted(m_opts)}")
    return (len(errs) == 0), errs


def verify_open_audit_log(open_lines: list, expected_confirm_png_count: int, allowed_roots: dict) -> tuple:
    """Strict line-by-line validator for open_audit_confirm_v2.so log (P0-03 FIXED!)."""
    reasons = []
    blocked_cnt = 0
    malformed_cnt = 0
    unexpected_cnt = 0
    calib_cnt = 0
    confirm_png_ok = []

    confirm_pfx = os.path.realpath(allowed_roots["confirm_dir"]).rstrip("/") + "/"
    manifest_eq = os.path.realpath(allowed_roots["manifest"])
    transport_eq = os.path.realpath(allowed_roots["transport"])
    dir_pfxs = [
        os.path.realpath(allowed_roots[k]).rstrip("/")
        for k in ("confirm_dir", "dino_dir", "code_dir", "out_dir", "raw_dir", "tmp_dir")
    ]

    def _in_allowed(p: str) -> bool:
        if ".." in Path(p).parts or not p.startswith("/"):
            return False
        if p == manifest_eq or p == transport_eq:
            return True
        return any(p == d or p.startswith(d + "/") for d in dir_pfxs)

    for ln in open_lines:
        if "[TRUNCATED]" in ln:
            malformed_cnt += 1
            continue
        parts = ln.split("\t")
        if len(parts) != 3 or parts[0] not in VALID_SYSCALLS or parts[1] not in VALID_OPEN_STATUSES:
            malformed_cnt += 1
            continue
        _, st, path = parts
        if "ALOI_CALIB" in path or "aloi_calib" in path:
            calib_cnt += 1
        if st == "BLOCKED_EACCES":
            blocked_cnt += 1
            continue
        if not _in_allowed(path):
            unexpected_cnt += 1
            continue
        if st == "ALLOWED_OK" and path.startswith(confirm_pfx) and path.endswith(".png"):
            confirm_png_ok.append(path)

    if malformed_cnt > 0:
        reasons.append(f"AUDIT_LOG_MALFORMED_LINES_{malformed_cnt}")
    if blocked_cnt > 0:
        reasons.append(f"FIREWALL_BLOCKED_ATTEMPTS_{blocked_cnt}")
    if calib_cnt > 0:
        reasons.append(f"FORBIDDEN_CALIB_ACCESS_{calib_cnt}")
    if unexpected_cnt > 0:
        reasons.append(f"UNEXPECTED_EXPERIMENT_PATH_OPENS_{unexpected_cnt}")
    if len(confirm_png_ok) != expected_confirm_png_count or len(set(confirm_png_ok)) != expected_confirm_png_count:
        reasons.append(f"PNG_READ_COUNT_MISMATCH_ok{len(confirm_png_ok)}_uniq{len(set(confirm_png_ok))}_exp{expected_confirm_png_count}")

    stats = dict(
        open_audit_total_lines=len(open_lines),
        open_audit_malformed_lines=malformed_cnt,
        open_audit_blocked_lines=blocked_cnt,
        open_audit_calib_lines=calib_cnt,
        open_audit_unexpected_lines=unexpected_cnt,
        open_audit_confirm_png_ok_total=len(confirm_png_ok),
        open_audit_confirm_png_ok_unique=len(set(confirm_png_ok)),
    )
    return (len(reasons) == 0), reasons, stats


def evaluate_supervisor_custody(
    rc: int,
    handshake_failed: bool,
    wall_breach: bool,
    stage_cap_breach: bool,
    vram_breach: bool,
    el_total: float,
    wall_cap_s: float,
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
    allowed_roots: dict,
    mount_ok: bool,
    mount_errs: list,
    cal_freeze_attested: bool,
    synthetic_cpu: bool = False,
) -> tuple:
    """
    Pure, testable Priority-1 custody/watchdog/resource evaluator (P0-12 & P0-13 FIXED!):
      - Rejects NaN/Inf on all numeric telemetry inputs.
      - Distinguishes RC_EXEC_FAIL (10) as Priority-2 execution failure rather than Priority-1 custody breach!
    """
    reasons = []
    if rc not in (0, RC_EXEC_FAIL):
        reasons.append(f"CHILD_ABNORMAL_RC_{rc}")
    if wall_breach or (not math.isfinite(el_total)) or (el_total > wall_cap_s):
        reasons.append(f"WALL_CAP_BREACH_{el_total}")
    if stage_cap_breach:
        reasons.append("STAGE_CAP_BREACH")
    if vram_breach:
        reasons.append("VRAM_CAP_BREACH")
    if not mount_ok:
        reasons.append(f"MOUNT_ISOLATION_INVALID:{mount_errs[:3]}")

    open_ok, open_reasons, open_stats = verify_open_audit_log(open_lines, expected_confirm_png_count, allowed_roots)
    # Note: if child aborted early with RC_EXEC_FAIL (e.g., parity < 0.995 before Phase B or during S1),
    # only enforce zero blocked/malformed/calib/unexpected (not full 7,200 PNG count if aborted before load)!
    if rc == RC_EXEC_FAIL:
        for r in open_reasons:
            if not r.startswith("PNG_READ_COUNT_MISMATCH"):
                reasons.append(r)
    else:
        reasons.extend(open_reasons)
        if not cal_freeze_attested:
            reasons.append("CAL_POLICY_FREEZE_NOT_ATTESTED")

    if not synthetic_cpu:
        for nm, val in (("verified_drop_mib", verified_drop_mib), ("max_gap_s", max_gap_s), ("max_host_gpu_mib", max_host_gpu_mib)):
            if not (isinstance(val, (int, float)) and math.isfinite(float(val))):
                reasons.append(f"NONFINITE_TELEMETRY_{nm}")
        if handshake_failed or matched_host_pid is None or (not math.isfinite(verified_drop_mib)) or verified_drop_mib < 500.0:
            reasons.append("HOST_PID_HANDSHAKE_UNVERIFIED")
        if rc == 0 and pos_samples < 100:
            reasons.append(f"INSUFFICIENT_MONITOR_SAMPLES_{pos_samples}")
        if zero_samples > 0:
            reasons.append(f"ZERO_MONITOR_SAMPLES_{zero_samples}")
        if unknown_samples > 0:
            reasons.append(f"UNKNOWN_MONITOR_SAMPLES_{unknown_samples}")
        if (not math.isfinite(max_gap_s)) or max_gap_s > MAX_ALLOWED_GAP_S:
            reasons.append(f"MONITOR_MAX_GAP_EXCEEDED_{max_gap_s}")
        if rc == 0 and ((not math.isfinite(max_host_gpu_mib)) or not (500.0 < max_host_gpu_mib <= HARD_VRAM_MIB)):
            reasons.append(f"PEAK_VRAM_OUT_OF_RANGE_{max_host_gpu_mib}")
        if not host_pid_exited_cleanly:
            reasons.append("HOST_PID_STILL_PRESENT_POST_EXIT")

    return (len(reasons) == 0), reasons, open_stats


def build_mount_isolation_cmd(
    confirm_dir: str,
    manifest_path: str,
    dino_dir: str,
    transport_bundle: str,
    code_dir: str,
    mount_receipt_path: str,
    runner_cmd_args: list,
    synthetic_mode: bool,
) -> tuple:
    """Build unshare -m -n mount script with ALL tmpfs overmounts + ALL 5 RO bind mounts (P0-01, P0-04!)."""
    overmount_dirs = [
        os.path.join(CACHE, "datasets_r28", "aloi_view"),
        os.path.join(CACHE, "datasets_r28", "extracted", "ALOI_CALIB"),
        os.path.join(CACHE, "r32_c1_outputs"),
        os.path.join(CACHE, "r46_c1_raw_scores"),
        os.path.join(CACHE, "external_datasets"),
        os.path.join(CACHE, "hf"),
        os.path.join(CACHE, "models"),
        "<PRIVATE_WORKSPACE>/public_vision_datasets",
    ]
    if synthetic_mode:
        overmount_dirs.append(CONFIRM_DIR_PROD)

    for p in sorted(glob.glob(os.path.join(CACHE, "datasets_r*"))):
        if os.path.basename(p) != "datasets_r28":
            overmount_dirs.append(p)

    active_tmpfs = [os.path.realpath(d) for d in overmount_dirs if os.path.isdir(d)]
    lines = ["set -e", "mount --make-rprivate /"]
    for d in active_tmpfs:
        lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(d)}")

    man_dir = os.path.realpath(os.path.join(WT, "rounds", "R28", "manifests"))
    if synthetic_mode:
        if os.path.isdir(man_dir):
            active_tmpfs.append(man_dir)
            lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(man_dir)}")
        # Bind synthetic manifest RO in-place
        lines += [
            f"mount --bind {shlex.quote(manifest_path)} {shlex.quote(manifest_path)}",
            f"mount -o remount,bind,ro {shlex.quote(manifest_path)}",
        ]
    else:
        tmp_bind = f"<PRIVATE_ISOLATED_ROOT>/tmp/r48_confirm_man_bind_{os.getpid()}.json"
        active_tmpfs.append(man_dir)
        lines += [
            f"touch {shlex.quote(tmp_bind)}",
            f"mount --bind {shlex.quote(manifest_path)} {shlex.quote(tmp_bind)}",
            f"mount -t tmpfs -o size=1m tmpfs {shlex.quote(man_dir)}",
            f"touch {shlex.quote(manifest_path)}",
            f"mount --bind {shlex.quote(tmp_bind)} {shlex.quote(manifest_path)}",
            f"mount -o remount,bind,ro {shlex.quote(manifest_path)}",
            f"mount -o remount,ro {shlex.quote(man_dir)}",
            f"umount {shlex.quote(tmp_bind)}",
            f"rm -f {shlex.quote(tmp_bind)}",
        ]

    # Bind ALL remaining 4 RO inputs read-only (confirm_dir, dino_dir, transport_bundle, code_dir) (P0-04!)
    ro_binds = [os.path.realpath(p) for p in (confirm_dir, manifest_path, dino_dir, transport_bundle, code_dir)]
    for bp in (confirm_dir, dino_dir, transport_bundle, code_dir):
        rbp = os.path.realpath(bp)
        lines += [
            f"mount --bind {shlex.quote(rbp)} {shlex.quote(rbp)}",
            f"mount -o remount,bind,ro {shlex.quote(rbp)}",
        ]

    # Always write mount_receipt.txt to CANONICAL ABSOLUTE path (P0-01 FIXED!)
    lines += [
        f"cat /proc/self/mountinfo > {shlex.quote(os.path.realpath(mount_receipt_path))}",
        f"export LD_PRELOAD={shlex.quote(AUDIT_SO)}",
        "exec " + " ".join(shlex.quote(a) for a in runner_cmd_args),
    ]
    return "\n".join(lines), active_tmpfs, ro_binds


def verify_production_authorization(auth_path: str, gpu_idx: str):
    """Enforce signed GO approval, exact ledger digest match, rolling GPU quota & idle GPU (P0-14!)."""
    ap = Path(os.path.realpath(auth_path))
    assert ap.exists(), f"Missing --auth-approval-json: {ap}"
    auth = json.loads(ap.read_text(encoding="utf-8"))
    assert auth.get("decision") == "GO", f"Authorization decision != GO: {auth.get('decision')}"
    assert os.path.exists(PKG_LEDGER), f"Missing package ledger: {PKG_LEDGER}"
    got_led_sha = sha256_file(PKG_LEDGER)["sha256"]
    assert got_led_sha == auth.get("approved_package_ledger_sha256"), f"Package ledger SHA mismatch: {got_led_sha} != {auth.get('approved_package_ledger_sha256')}"

    pkg_led = json.loads(Path(PKG_LEDGER).read_text(encoding="utf-8"))
    for fn, meta in pkg_led.items():
        fp = os.path.join(CODE_DIR, fn)
        assert os.path.exists(fp), f"Missing ledger file: {fn}"
        got = sha256_file(fp)
        assert got["bytes"] == meta["bytes"] and got["sha256"] == meta["sha256"], f"Tampered package file vs approved ledger: {fn}"
    prereg_name = "PREREGISTRATION_R48_ALOI_CONFIRM_v3.md"
    assert pkg_led[prereg_name]["sha256"] == auth.get("approved_preregistration_sha256"), "Preregistration SHA mismatch vs auth approval!"

    # Check live rolling 6.00 GPU-h budget headroom >= 25.0 GPU-min
    q = json.loads(Path(QUEUE_JSON).read_text(encoding="utf-8"))
    rem_min = 360.0 - float(q["gpu_minutes_used_exact"])
    assert rem_min >= 25.0, f"Insufficient rolling GPU quota: {rem_min:.2f} < 25.0 min"

    # Affirmative idle GPU check (>= 24 GiB free!)
    free_mib = nvsmi_free_mib(gpu_idx)
    assert free_mib >= MIN_IDLE_GPU_FREE_MIB, f"GPU {gpu_idx} not idle: free={free_mib:.0f} MiB < {MIN_IDLE_GPU_FREE_MIB:.0f} MiB"
    return auth, got_led_sha, rem_min, free_mib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--gpu-index", default="0")
    ap.add_argument("--auth-approval-json", default=None, help="Mandatory signed GO authorization JSON for production mode")
    ap.add_argument("--synthetic-dir", default=None, help="0-GPU synthetic qualification mode (ALOI_CONFIRM physically hidden!)")
    ap.add_argument("--expected-png-count", type=int, default=7200)
    # Synthetic-ONLY testing overrides (HARD FORBIDDEN in production mode!)
    ap.add_argument("--extra-runner-arg", action="append", default=[])
    ap.add_argument("--wall-cap-s", type=float, default=None)
    ap.add_argument("--synth-stage-caps-json", default=None)
    args = ap.parse_args()

    synthetic_mode = args.synthetic_dir is not None
    if not synthetic_mode:
        # P0-14: Production mode FORBIDS all runtime/cap/arg overrides!
        if args.extra_runner_arg or (args.wall_cap_s is not None) or (args.synth_stage_caps_json is not None):
            print("ABORT: Production mode forbids --extra-runner-arg, --wall-cap-s, and --synth-stage-caps-json!", file=sys.stderr)
            sys.exit(2)
        if not args.auth_approval_json:
            print("ABORT: Production ALOI-CONFIRM launch requires --auth-approval-json from independent xhigh GO!", file=sys.stderr)
            sys.exit(2)
        if args.expected_png_count != 7200:
            print("ABORT: Production mode requires exact --expected-png-count 7200!", file=sys.stderr)
            sys.exit(2)

    # P0-01: IMMEDIATELY canonicalize ALL paths BEFORE mkdir/cwd/mount-script!
    out_root = os.path.realpath(os.path.abspath(args.out_root))
    raw_root = os.path.realpath(os.path.abspath(args.raw_root))
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(raw_root, exist_ok=True)

    auth_meta = None
    if not synthetic_mode:
        auth_obj, led_sha, rem_min, free_mib = verify_production_authorization(args.auth_approval_json, args.gpu_index)
        auth_meta = dict(approved_ledger_sha256=led_sha, approved_preregistration_sha256=auth_obj["approved_preregistration_sha256"], rolling_remaining_gpu_min=rem_min, gpu_free_mib_before=free_mib)
        # Atomic one-shot consumption lock (O_CREAT|O_EXCL — physically prevents unapproved retry!)
        lock_path = os.path.join(out_root, ".r48_c1_oneshot_consumed.lock")
        try:
            lfd = os.open(lock_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        except FileExistsError:
            print(f"ABORT: One-shot lock already consumed at {lock_path}! Post-exposure auto-retry is strictly prohibited!", file=sys.stderr)
            sys.exit(3)
        os.write(lfd, (json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), auth=auth_meta), indent=2) + "\n").encode("utf-8"))
        os.close(lfd)

    for req in (AUDIT_SO, RUNNER, REPLAYER, CORE_PY, SELF_SCRIPT, TRANSPORT_BUNDLE):
        assert os.path.exists(req), f"Missing required artifact: {req}"

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt_id = f"{'R48-SYNTH' if synthetic_mode else 'R48-CONFIRM'}-{ts_tag}-pid{os.getpid()}"
    out_dir = os.path.join(out_root, attempt_id)
    raw_dir = os.path.join(raw_root, attempt_id)
    tmp_dir = os.path.join(out_dir, ".attempt_tmp")
    os.makedirs(out_dir, exist_ok=False)
    os.makedirs(raw_dir, exist_ok=False)
    os.makedirs(tmp_dir, exist_ok=False)

    if synthetic_mode:
        synth_root = os.path.realpath(os.path.abspath(args.synthetic_dir))
        confirm_dir = os.path.realpath(os.path.join(synth_root, "SYNTH_CONFIRM"))
        manifest_path = os.path.realpath(os.path.join(synth_root, "synth_confirm_manifest.json"))
        dino_dir = os.path.realpath(os.path.join(synth_root, "SYNTH_DINO"))
        stage_caps = json.loads(args.synth_stage_caps_json) if args.synth_stage_caps_json else None
        wall_cap_s = float(args.wall_cap_s) if args.wall_cap_s is not None else HARD_WALL_CAP_S
    else:
        confirm_dir = CONFIRM_DIR_PROD
        manifest_path = CONFIRM_MAN_PROD
        dino_dir = DINO_DIR_PROD
        stage_caps = dict(STAGE_CAPS_S)
        wall_cap_s = HARD_WALL_CAP_S

    receipt_path = os.path.join(out_dir, "supervisor_receipts.jsonl")
    open_log_path = os.path.join(out_dir, "external_open_audit.log")
    monitor_path = os.path.join(out_dir, "external_device_monitor.jsonl")
    mount_receipt_path = os.path.join(out_dir, "mount_receipt.txt")
    hs_spike_ready = os.path.join(out_dir, ".handshake_spike_ready")
    hs_spike_ack = os.path.join(out_dir, ".handshake_spike_ack")
    hs_free_ready = os.path.join(out_dir, ".handshake_free_ready")
    hs_free_ack = os.path.join(out_dir, ".handshake_free_ack")
    cf_ready = os.path.join(out_dir, ".cal_freeze_ready")
    cf_ack = os.path.join(out_dir, ".cal_freeze_ack")

    t0 = time.monotonic()
    seq_box, prev_box = [0], ["GENESIS"]
    snap_before = {}
    proc = None
    rc = -999
    candidate_host_pid = None
    spike_mib = 0.0
    matched_host_pid = None
    verified_drop_mib = 0.0
    handshake_failed = False
    cal_freeze_attested = False
    cal_freeze_attested_sha = None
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
    sup_exc_msg = None
    active_tmpfs, ro_binds = [], []

    allowed_roots = dict(
        confirm_dir=confirm_dir, manifest=manifest_path, dino_dir=dino_dir,
        transport=TRANSPORT_BUNDLE, code_dir=CODE_DIR, out_dir=out_dir, raw_dir=raw_dir, tmp_dir=tmp_dir,
    )

    try:
        if not synthetic_mode:
            snap_before = nvsmi_snap(args.gpu_index)

        bound_digests = {
            "supervisor_r48_confirm.py": sha256_file(SELF_SCRIPT),
            "run_r48_confirm.py": sha256_file(RUNNER),
            "replay_r48_confirm.py": sha256_file(REPLAYER),
            "confirm_core_v2.py": sha256_file(CORE_PY),
            "open_audit_confirm_v2.so": sha256_file(AUDIT_SO),
            "calib_transport_bundle.json": sha256_file(TRANSPORT_BUNDLE),
            "expected_confirm_manifest_sha256": cc.EXPECTED_CONFIRM_MANIFEST_SHA256,
        }
        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SUPERVISOR_START", 0.0, {
            "mode": ("SYNTHETIC_QUALIFICATION" if synthetic_mode else "PRODUCTION_ALOI_CONFIRM"),
            "gpu_index": ("CPU_ONLY" if synthetic_mode else args.gpu_index),
            "stage_caps_s": stage_caps,
            "hard_wall_cap_s": wall_cap_s,
            "shutdown_margin_s": SHUTDOWN_MARGIN_S,
            "hard_vram_mib": HARD_VRAM_MIB,
            "poll_interval_s": POLL_INTERVAL_S,
            "nvsmi_timeout_s": NVSMI_TIMEOUT_S,
            "max_allowed_gap_s": MAX_ALLOWED_GAP_S,
            "immutable_out_dir": out_dir,
            "immutable_raw_dir": raw_dir,
            "auth_meta": auth_meta,
            "bound_source_and_custody_digests": bound_digests,
            "snap_before_host_pids": {str(k): v for k, v in snap_before.items()},
        })

        open_log_fd = os.open(open_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "" if synthetic_mode else str(args.gpu_index)
        env["TMPDIR"] = tmp_dir
        # Isolate ALL implicit HOME / CUDA / Torch / HF / XDG cache paths inside attempt-scoped tmp_dir
        # so the default-deny open_audit_confirm_v2.so firewall NEVER blocks CUDA/HF runtime cache writes!
        env["HOME"] = tmp_dir
        env["XDG_CACHE_HOME"] = tmp_dir
        env["CUDA_CACHE_PATH"] = os.path.join(tmp_dir, "nv_cache")
        env["TORCH_HOME"] = os.path.join(tmp_dir, "torch_cache")
        env["HF_HOME"] = os.path.join(tmp_dir, "hf_cache")
        for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
            env[_t] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["R48_ATTEMPT_ID"] = attempt_id
        env["R48_START_MONO"] = f"{t0:.9f}"
        env["R48_OPEN_AUDIT_FD"] = str(open_log_fd)
        env["R48_ALLOW_CONFIRM_DIR"] = confirm_dir
        env["R48_ALLOW_MANIFEST"] = manifest_path
        env["R48_ALLOW_DINO_DIR"] = dino_dir
        env["R48_ALLOW_TRANSPORT_BUNDLE"] = TRANSPORT_BUNDLE
        env["R48_ALLOW_CODE_DIR"] = CODE_DIR
        env["R48_ALLOW_OUT_DIR"] = out_dir
        env["R48_ALLOW_RAW_EXPORT_DIR"] = raw_dir
        env["R48_ALLOW_TMP_DIR"] = tmp_dir
        env["R48_ALLOW_RT_ENVS"] = RT_ENVS
        env["R48_ALLOW_RT_ASSETS"] = RT_ASSETS
        env["R48_ALLOW_RT_OVERLAY"] = RT_OVERLAY
        env.pop("LD_PRELOAD", None)

        runner_args = [
            PY, "-B", RUNNER,
            "--out-dir", out_dir, "--raw-dir", raw_dir,
            "--confirm-dir", confirm_dir, "--manifest", manifest_path,
            "--dino-dir", dino_dir, "--transport-bundle", TRANSPORT_BUNDLE,
        ]
        if synthetic_mode:
            runner_args.append("--synthetic-mode")
            runner_args.extend(args.extra_runner_arg)

        iso_script, active_tmpfs, ro_binds = build_mount_isolation_cmd(
            confirm_dir, manifest_path, dino_dir, TRANSPORT_BUNDLE, CODE_DIR, mount_receipt_path, runner_args, synthetic_mode
        )
        out_f = open(os.path.join(out_dir, "child_stdout.log"), "wb")
        err_f = open(os.path.join(out_dir, "child_stderr.log"), "wb")
        mon_f = open(monitor_path, "a", encoding="utf-8")

        try:
            proc = subprocess.Popen(
                ["unshare", "-m", "-n", "bash", "-c", iso_script],
                cwd=out_dir, env=env, stdout=out_f, stderr=err_f,
                pass_fds=(open_log_fd,), start_new_session=True,
            )
            os.close(open_log_fd)

            while proc.poll() is None:
                el = time.monotonic() - t0
                # 1. DEADLINE-BEFORE-ACCEPT stage-cap enforcement (P0-13 FIXED!)
                for stg in ("S1", "S2", "S3", "S4"):
                    if stg in stages_seen:
                        continue
                    cap_v = float(stage_caps[stg]) if stage_caps is not None else None
                    if cap_v is not None and el > cap_v:
                        stage_cap_breach = True
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_CAP_BREACH", el, {"stage": stg, "elapsed_s": round(el, 4), "cap_s": cap_v})
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        break
                    mp_stg = os.path.join(out_dir, f".stage_{stg}_done")
                    if os.path.exists(mp_stg):
                        try:
                            child_ts = float(Path(mp_stg).read_text().strip())
                        except Exception:
                            child_ts = float("inf")
                        if (not math.isfinite(child_ts)) or (cap_v is not None and ((child_ts > cap_v) or (el > cap_v))):
                            stage_cap_breach = True
                            append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_LATE_MARKER_BREACH", el, {"stage": stg, "elapsed_s": round(el, 4), "child_ts": child_ts, "cap_s": cap_v})
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            break
                        stages_seen[stg] = round(el, 4)
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_COMPLETED", el, {"stage": stg, "elapsed_s": round(el, 4), "child_ts": child_ts, "cap_s": cap_v})
                if stage_cap_breach:
                    break

                # Shutdown margin & hard wall cap
                if (not synthetic_mode) and (not soft_term_sent) and (el > (wall_cap_s - SHUTDOWN_MARGIN_S)):
                    soft_term_sent = True
                    wall_breach = True
                    append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SHUTDOWN_MARGIN_SIGTERM", el, {"elapsed_s": round(el, 4), "wall_cap_s": wall_cap_s})
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                if el > wall_cap_s:
                    wall_breach = True
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break

                # 2. Live Supervisor Calibration-Freeze Attestation BEFORE eval (P0-10!)
                if (not cal_freeze_attested) and os.path.exists(cf_ready):
                    frz_p = os.path.join(out_dir, "calibration_policy_freeze_receipt.json")
                    if os.path.exists(frz_p):
                        st_mode = stat.S_IMODE(os.stat(frz_p).st_mode)
                        got_sha = sha256_file(frz_p)["sha256"]
                        decl_sha = Path(cf_ready).read_text(encoding="utf-8").strip()
                        if (st_mode & 0o222) == 0 and got_sha == decl_sha:
                            cal_freeze_attested = True
                            cal_freeze_attested_sha = got_sha
                            append_receipt(receipt_path, seq_box, prev_box, attempt_id, "CAL_POLICY_FREEZE_ATTESTED", time.monotonic() - t0, {"sha256": got_sha, "mode_octal": oct(st_mode)})
                            Path(cf_ack).write_text(f"{got_sha}\n", encoding="utf-8")
                        else:
                            append_receipt(receipt_path, seq_box, prev_box, attempt_id, "CAL_POLICY_FREEZE_INVALID", time.monotonic() - t0, {"got_sha": got_sha, "decl_sha": decl_sha, "mode_octal": oct(st_mode)})
                            try:
                                os.killpg(proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            break

                # 3. GPU two-phase handshake & external nvidia-smi polling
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

                time.sleep(0.05 if synthetic_mode else (0.25 if matched_host_pid is None else POLL_INTERVAL_S))
        finally:
            if proc is not None:
                try:
                    rc = proc.wait(timeout=15.0)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    rc = proc.wait(timeout=10.0)
            out_f.close()
            err_f.close()
            mon_f.close()
    except Exception as exc:
        sup_exc_msg = f"SUPERVISOR_EXCEPTION:{type(exc).__name__}:{exc}"
        handshake_failed = True
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait(timeout=10.0)
            except Exception:
                rc = -9

    # Post-exit GPU snapshot (guarded so exceptions never escape final receipt!)
    snap_after = {}
    host_pid_exited_cleanly = True
    if not synthetic_mode:
        try:
            time.sleep(0.5)
            snap_after = nvsmi_snap(args.gpu_index)
            host_pid_exited_cleanly = (matched_host_pid is not None) and (matched_host_pid not in snap_after)
        except Exception as exc:
            host_pid_exited_cleanly = False
            sup_exc_msg = (sup_exc_msg or "") + f";POST_EXIT_NVSMI_ERR:{exc}"

    # 4. Run Standalone Exhaustive Fresh-Disk Replayer OUTSIDE child LD_PRELOAD (P0-12 & P0-15!)
    replay_ok = False
    replay_rc = -1
    replay_stdout = ""
    replay_stderr = ""
    if rc == 0 and sup_exc_msg is None:
        rep_p = subprocess.run(
            [PY, "-B", REPLAYER, "--run-dir", out_dir, "--raw-dir", raw_dir, "--transport-bundle", TRANSPORT_BUNDLE, "--write-receipt"],
            capture_output=True, text=True,
        )
        replay_rc = rep_p.returncode
        replay_stdout = rep_p.stdout.strip()
        replay_stderr = rep_p.stderr.strip()
        replay_ok = (replay_rc == 0)

    el_total = time.monotonic() - t0
    mount_txt = Path(mount_receipt_path).read_text(encoding="utf-8", errors="replace") if os.path.exists(mount_receipt_path) else ""
    mount_ok, mount_errs = verify_mount_receipt(mount_txt, active_tmpfs, ro_binds)
    open_lines = Path(open_log_path).read_text(encoding="utf-8", errors="replace").splitlines() if os.path.exists(open_log_path) else []

    custody_ok, custody_reasons, open_stats = evaluate_supervisor_custody(
        rc=rc, handshake_failed=handshake_failed, wall_breach=wall_breach, stage_cap_breach=stage_cap_breach,
        vram_breach=vram_breach, el_total=el_total, wall_cap_s=wall_cap_s,
        matched_host_pid=matched_host_pid, verified_drop_mib=verified_drop_mib,
        pos_samples=pos_samples, zero_samples=zero_samples, unknown_samples=unknown_samples,
        max_gap_s=max_gap_s, max_host_gpu_mib=max_host_gpu_mib,
        host_pid_exited_cleanly=host_pid_exited_cleanly, open_lines=open_lines,
        expected_confirm_png_count=args.expected_png_count, allowed_roots=allowed_roots,
        mount_ok=mount_ok, mount_errs=mount_errs, cal_freeze_attested=cal_freeze_attested,
        synthetic_cpu=synthetic_mode,
    )
    if sup_exc_msg:
        custody_ok = False
        custody_reasons.append(sup_exc_msg)

    # 5. SINGLE FINAL MASTER ADJUDICATION consuming ACTUAL custody + execution + replay (P0-12 FIXED!)
    exec_reasons = []
    prov_gt_p = os.path.join(out_dir, "provisional_scientific_results.json")
    prov_gt = json.loads(Path(prov_gt_p).read_text(encoding="utf-8")) if os.path.exists(prov_gt_p) else None
    exec_fail_p = os.path.join(out_dir, "execution_failure_receipt.json")
    if os.path.exists(exec_fail_p):
        exec_reasons.append(json.loads(Path(exec_fail_p).read_text(encoding="utf-8")).get("reason", "EXECUTION_FAILURE"))
    if rc == RC_EXEC_FAIL and not exec_reasons:
        exec_reasons.append("CHILD_RC_EXEC_FAIL_10")
    if prov_gt is None:
        exec_reasons.append("MISSING_PROVISIONAL_SCIENTIFIC_RESULTS")
    else:
        exec_reasons.extend(prov_gt.get("execution_integrity_reasons", []))
    if rc == 0 and not replay_ok:
        exec_reasons.append(f"STANDALONE_REPLAY_FAILED_RC_{replay_rc}:{replay_stderr[-200:]}")

    exec_ok = (len(exec_reasons) == 0) and (rc == 0) and replay_ok
    if prov_gt is not None:
        master = cc.evaluate_master_decision(
            custody_and_resource_ok=custody_ok, custody_reasons=custody_reasons,
            execution_integrity_ok=exec_ok, execution_reasons=exec_reasons,
            optical_elig=prov_gt["optical_eligibility"],
            track1_gate_a=prov_gt["gates"]["gate_a"]["L2"]["r28_locked_fa_w023"],
            track1_gate_b=prov_gt["gates"]["gate_b"]["L2"],
            track1_gate_c_codec=prov_gt["gates"]["gate_c"]["r28_locked_fa_w023"],
            interleaver_verdict=prov_gt["gates"]["gate_c"]["l2_interleaver_1blk"]["verdict"],
            track2_result=prov_gt["track2"],
        )
    else:
        master = cc.evaluate_master_decision(
            custody_and_resource_ok=custody_ok, custody_reasons=custody_reasons,
            execution_integrity_ok=False, execution_reasons=exec_reasons,
            optical_elig={"optical_eligible": False},
            track1_gate_a={}, track1_gate_b={}, track1_gate_c_codec={},
            interleaver_verdict="INVALID", track2_result={"track2_verdict": "INVALID"},
        )

    final_payload = dict(
        attempt_id=attempt_id,
        custody_and_resource_ok=custody_ok,
        custody_reasons=custody_reasons,
        execution_integrity_ok=exec_ok,
        execution_reasons=exec_reasons,
        standalone_replay_ok=replay_ok,
        standalone_replay_stdout=replay_stdout,
        master_decision=master,
        child_returncode=rc,
        wall_breach=wall_breach,
        stage_cap_breach=stage_cap_breach,
        stages_completed_s=stages_seen,
        vram_breach=vram_breach,
        mount_receipt_valid=mount_ok,
        mount_errs=mount_errs,
        cal_freeze_attested=cal_freeze_attested,
        cal_freeze_attested_sha256=cal_freeze_attested_sha,
        total_wall_s=round(el_total, 4),
        total_gpu_min=0.0 if synthetic_mode else round(el_total / 60.0, 4),
        matched_host_pid=matched_host_pid,
        verified_handshake_drop_mib=verified_drop_mib,
        host_pid_exited_cleanly=host_pid_exited_cleanly,
        snap_after_host_pids={str(k): v for k, v in snap_after.items()},
        monitor_total_samples=total_samples,
        monitor_positive_samples=pos_samples,
        monitor_zero_samples=zero_samples,
        monitor_unknown_samples=unknown_samples,
        monitor_max_gap_s=round(max_gap_s, 4),
        monitor_max_host_gpu_mib=max_host_gpu_mib,
        open_audit_stats=open_stats,
        mount_receipt_digest=sha256_file(mount_receipt_path) if os.path.exists(mount_receipt_path) else None,
        external_device_monitor_digest=sha256_file(monitor_path) if os.path.exists(monitor_path) else None,
        external_open_audit_digest=sha256_file(open_log_path) if os.path.exists(open_log_path) else None,
        out_dir=out_dir,
        raw_dir=raw_dir,
    )
    append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SUPERVISOR_COMPLETE", el_total, final_payload)
    Path(os.path.join(out_dir, "FINAL_ADJUDICATION.json")).write_text(json.dumps(final_payload, indent=2) + "\n")
    if (not custody_ok) or (not exec_ok) or (not synthetic_mode):
        Path(os.path.join(out_dir, "compute_charge_receipt.json")).write_text(json.dumps(dict(
            attempt_id=attempt_id, utc=datetime.now(timezone.utc).isoformat(),
            wall_seconds=round(el_total, 4), gpu_minutes=final_payload["total_gpu_min"],
            overall_status=master["overall_status"], custody_ok=custody_ok, exec_ok=exec_ok,
        ), indent=2) + "\n")

    # Build final non-self-embedding sha256_ledger.json AFTER replay & FINAL_ADJUDICATION! (P0-12 & P0-15!)
    ledger = {}
    for fn in sorted(os.listdir(out_dir)):
        fp = os.path.join(out_dir, fn)
        if fn.startswith(".") or fn == "sha256_ledger.json" or (not os.path.isfile(fp)):
            continue
        ledger[fn] = sha256_file(fp)
    Path(os.path.join(out_dir, "sha256_ledger.json")).write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")

    for p in (hs_spike_ready, hs_spike_ack, hs_free_ready, hs_free_ack, cf_ready, cf_ack):
        if os.path.exists(p):
            os.remove(p)

    print("SUPERVISOR_FINAL:", json.dumps(final_payload, indent=2), flush=True)
    if (not custody_ok) or (not exec_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
