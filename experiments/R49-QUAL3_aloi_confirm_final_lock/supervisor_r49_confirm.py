#!/usr/bin/env python3
"""
Hardened External Supervisor & Single Final Adjudicator for ALOI-CONFIRM (`R49-QUAL3`).
Permanently closes P0-01, P0-03, P0-04, P0-10, P0-12, P0-13, P0-14, P0-19:
  1. ZERO Pre-Authorization Protected-Path Resolution (`P0-19`):
       Module initialization NEVER calls `os.path.realpath()` on protected production paths!
       Protected paths live strictly inside `get_production_paths()`, invoked ONLY in production mode
       AFTER non-assert authorization verification succeeds!
  2. Sibling `supervisor_custody/` Outside Child RW Grant (`P0-03`):
       Child gets RW allowlist ONLY on `<attempt>/child_artifacts/`, `<raw>`, and `<attempt>/.attempt_tmp`.
       ALL supervisor logs, receipts, audit log, mount receipt, replay receipt, FINAL_ADJUDICATION,
       compute charge receipt, and sha256_ledger live in `<attempt>/supervisor_custody/` -> child gets EACCES!
  3. PRE-EXEC Mount Verification & Exact Hierarchy (`P0-04`):
       Mounts enclosing `code_dir` RO BEFORE nested `transport_bundle` RO; child writes `/proc/self/mountinfo`
       and BLOCKS BEFORE `LD_PRELOAD`/`exec` until supervisor verifies EVERY `ro tmpfs` & EVERY RO bind
       (`"ro" in m_opts` AND `transport_bundle.parent_id == code_dir.mount_id`!) and sends `.mounts_verified_ack`!
  4. Strict Exact-Path Open Audit Log Verification (`P0-03`):
       Authenticates the EXACT expected set of 7,200 canonical `ALOI_CONFIRM/{oid:04d}/{oid:04d}_r{5*vi:03d}.png`
       paths (or exact synthetic manifest paths), rejects any extra non-PNG under `confirm_dir`, and rejects
       duplicate PNG reads even on early execution failures!
  5. Complete Lifecycle Supervision & Bounded Replay (`P0-13`):
       Clock `BOOT_T0 = time.monotonic()` recorded at top of file BEFORE imports; ENTIRE lifecycle (launch,
       stages S1..S4 completeness check, bounded-timeout replay, adjudication from replayed scientific objects,
       ledger & compute_charge_receipt.json) wrapped inside ONE global `try..finally`; tighter `S4: 1,240 s`!
  6. Genuine Non-Assert Production Authorization & Global One-Shot Lock (`P0-14`):
       Explicit `AuthorizationError` checks (never `assert`); verifies independent `R49_qual3_audit_codex.md`
       GO verdict & SHA-256 + package ledger + prereg v4 + live `QUEUE.json` `authorized_go` status + GPU UUID/A800/0 foreign PIDs/>=24 GiB free + FIXED experiment-wide atomic lock `.semcom_lead_cache/.r49_c1_global_oneshot_consumed.lock`!
"""
import time
BOOT_T0 = time.monotonic()  # P0-13: start clock BEFORE heavy imports!

import argparse
import glob
import hashlib
import json
import math
import os
import secrets
import shlex
import signal
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

CODE_DIR = os.path.realpath(os.path.dirname(os.path.abspath(__file__)))
if CODE_DIR not in sys.path:
    sys.path.insert(0, CODE_DIR)

WT_DIR = os.path.realpath(os.path.dirname(os.path.dirname(CODE_DIR)))
CACHE_DIR = os.path.realpath(os.path.join(os.path.dirname(WT_DIR), ".semcom_lead_cache"))
PY = os.path.realpath("<FROZEN_RUNTIME>/envs/frozen_visual_py310/bin/python")
RT_ENVS = os.path.realpath("<FROZEN_RUNTIME>/envs")
RT_ASSETS = os.path.realpath("<FROZEN_RUNTIME>/assets/frozen_namespace_v1")
RT_OVERLAY = os.path.realpath(os.path.join(CACHE_DIR, "py_overlay_r19"))
if RT_OVERLAY not in sys.path:
    sys.path.insert(0, RT_OVERLAY)

import confirm_core_v3 as cc

RUNNER = os.path.join(CODE_DIR, "run_r49_confirm.py")
REPLAYER = os.path.join(CODE_DIR, "replay_r49_confirm.py")
CORE_PY = os.path.join(CODE_DIR, "confirm_core_v3.py")
SELF_SCRIPT = os.path.join(CODE_DIR, "supervisor_r49_confirm.py")
AUDIT_SO = os.path.join(CODE_DIR, "open_audit_confirm_v3.so")
TRANSPORT_BUNDLE = os.path.join(CODE_DIR, "calib_transport_bundle.json")
PKG_LEDGER = os.path.join(CODE_DIR, "sha256_ledger.json")
QUEUE_JSON = os.path.join(WT_DIR, "QUEUE.json")
GLOBAL_ONESHOT_LOCK = os.path.join(CACHE_DIR, ".r49_c1_global_oneshot_consumed.lock")

# Conservative Grounded FP32 Stage Caps (P0-13 & P0-14: S4=1,240s leaves 260s for ~80s replay + teardown inside 1,500s!)
STAGE_CAPS_S = {"S1": 420.0, "S2": 780.0, "S3": 1140.0, "S4": 1240.0, "S5": 1500.0}
HARD_WALL_CAP_S = 1500.0
SHUTDOWN_MARGIN_S = 30.0
HARD_VRAM_MIB = 16384.0
MIN_IDLE_GPU_FREE_MIB = 24576.0
POLL_INTERVAL_S = 0.5
NVSMI_TIMEOUT_S = 8.0
MAX_ALLOWED_GAP_S = 10.0

VALID_SYSCALLS = frozenset({"open", "open64", "openat", "openat64", "fopen", "fopen64"})
VALID_OPEN_STATUSES = frozenset({"ALLOWED_OK", "ALLOWED_ERR", "BLOCKED_EACCES"})


class AuthorizationError(RuntimeError):
    """Explicit non-assert production authorization failure (never disabled by python -O!)."""


def get_production_paths() -> dict:
    """Lazy protected-path resolver called ONLY in production mode AFTER authorization succeeds! (P0-19 FIXED!)"""
    return dict(
        confirm_dir=os.path.realpath(os.path.join(CACHE_DIR, "datasets_r28", "extracted", "ALOI_CONFIRM")),
        manifest=os.path.realpath(os.path.join(WT_DIR, "rounds", "R28", "manifests", "aloi_confirm_manifest.json")),
        dino_dir=os.path.realpath("<LOCAL_CHECKPOINTS>/checkpoints/dinov2_wreg_base"),
        man_dir=os.path.realpath(os.path.join(WT_DIR, "rounds", "R28", "manifests")),
    )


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


def nvsmi_gpu_identity_and_free(gpu_idx: str) -> dict:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_idx), "--query-gpu=name,uuid,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True, timeout=NVSMI_TIMEOUT_S,
    )
    parts = [x.strip() for x in out.strip().splitlines()[0].split(",")]
    return dict(name=parts[0], uuid=parts[1], free_mib=float(parts[2]), total_mib=float(parts[3]))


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


def verify_mount_receipt(mount_txt: str, required_tmpfs_targets: list, required_ro_binds: list, nested_parent_pairs: list = ()) -> tuple:
    """
    Strict structural `/proc/self/mountinfo` verifier (P0-04 FIXED!):
      - Requires `"ro" in m_opts` (the mount option itself, NOT merely superblock!) on EVERY required tmpfs & RO bind!
      - Verifies nested bind mount parent hierarchy (e.g., `transport_bundle` parent_id == `code_dir` mount_id)!
    """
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
        mid = int(lf[0])
        pid = int(lf[1])
        root_sub = lf[3]
        mp = lf[4].replace("\\040", " ")
        m_opts = set(lf[5].split(","))
        fs_type = rf[0]
        sb_opts = set(rf[2].split(",")) if len(rf) >= 3 else set()
        by_mp[mp] = dict(mid=mid, pid=pid, root=root_sub, fs_type=fs_type, m_opts=m_opts, sb_opts=sb_opts)

    errs = []
    for t in required_tmpfs_targets:
        rt = os.path.realpath(t)
        info = by_mp.get(rt)
        if info is None:
            errs.append(f"MISSING_TMPFS_OVERMOUNT:{rt}")
        elif info["fs_type"] != "tmpfs" or ("ro" not in info["m_opts"]):
            errs.append(f"INVALID_TMPFS_OVERMOUNT:{rt}:fs={info['fs_type']}:m_opts={sorted(info['m_opts'])}")
    for b in required_ro_binds:
        rb = os.path.realpath(b)
        info = by_mp.get(rb)
        if info is None:
            errs.append(f"MISSING_RO_BIND:{rb}")
        elif "ro" not in info["m_opts"]:
            errs.append(f"BIND_NOT_MOUNT_RO:{rb}:m_opts={sorted(info['m_opts'])}")
    for child_mp, parent_mp in nested_parent_pairs:
        rc = os.path.realpath(child_mp)
        rp = os.path.realpath(parent_mp)
        ic, ip = by_mp.get(rc), by_mp.get(rp)
        if ic is None or ip is None:
            errs.append(f"MISSING_NESTED_PAIR:{rc}<-{rp}")
        elif ic["pid"] != ip["mid"]:
            errs.append(f"NESTED_MOUNT_ORDER_INVALID:{rc}(pid={ic['pid']})!=parent({rp},mid={ip['mid']})")
    return (len(errs) == 0), errs


def verify_open_audit_log(open_lines: list, expected_confirm_canon_paths: frozenset, allowed_roots: dict, early_exec_fail: bool = False) -> tuple:
    """
    Exact-set open-audit log validator (P0-03 FIXED!):
      - Authenticates EVERY opened path under `confirm_dir` against the EXACT expected canonical PNG set!
      - Rejects ANY non-PNG or unexpected file under `confirm_dir`, and rejects duplicate PNG reads even on early exec fail!
      - Rejects ANY open of `supervisor_custody/`!
    """
    reasons = []
    blocked_cnt = 0
    malformed_cnt = 0
    unexpected_cnt = 0
    calib_cnt = 0
    confirm_png_ok = []
    confirm_unexpected = []

    confirm_dir_r = os.path.realpath(allowed_roots["confirm_dir"]).rstrip("/")
    confirm_pfx = confirm_dir_r + "/"
    manifest_eq = os.path.realpath(allowed_roots["manifest"])
    transport_eq = os.path.realpath(allowed_roots["transport"])
    dir_pfxs = [
        os.path.realpath(allowed_roots[k]).rstrip("/")
        for k in ("dino_dir", "code_dir", "out_dir", "raw_dir", "tmp_dir")
    ]

    def _in_other_allowed(p: str) -> bool:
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
        if path == confirm_dir_r or path.startswith(confirm_pfx):
            if st == "ALLOWED_OK" and path in expected_confirm_canon_paths:
                confirm_png_ok.append(path)
            else:
                confirm_unexpected.append(path)
            continue
        if not _in_other_allowed(path):
            unexpected_cnt += 1

    if malformed_cnt > 0:
        reasons.append(f"AUDIT_LOG_MALFORMED_LINES_{malformed_cnt}")
    if blocked_cnt > 0:
        reasons.append(f"FIREWALL_BLOCKED_ATTEMPTS_{blocked_cnt}")
    if calib_cnt > 0:
        reasons.append(f"FORBIDDEN_CALIB_ACCESS_{calib_cnt}")
    if unexpected_cnt > 0:
        reasons.append(f"UNEXPECTED_EXPERIMENT_PATH_OPENS_{unexpected_cnt}")
    if confirm_unexpected:
        reasons.append(f"UNEXPECTED_CONFIRM_DIR_OPENS_{len(confirm_unexpected)}")
    # Reject ANY duplicate PNG read even on early execution failure!
    if len(confirm_png_ok) != len(set(confirm_png_ok)):
        reasons.append(f"DUPLICATE_CONFIRM_PNG_READS_total{len(confirm_png_ok)}_uniq{len(set(confirm_png_ok))}")
    if not early_exec_fail:
        if set(confirm_png_ok) != expected_confirm_canon_paths:
            reasons.append(f"EXACT_CONFIRM_PNG_SET_MISMATCH_got{len(set(confirm_png_ok))}_exp{len(expected_confirm_canon_paths)}")

    stats = dict(
        open_audit_total_lines=len(open_lines),
        open_audit_malformed_lines=malformed_cnt,
        open_audit_blocked_lines=blocked_cnt,
        open_audit_calib_lines=calib_cnt,
        open_audit_unexpected_lines=unexpected_cnt,
        open_audit_confirm_unexpected=len(confirm_unexpected),
        open_audit_confirm_png_ok_total=len(confirm_png_ok),
        open_audit_confirm_png_ok_unique=len(set(confirm_png_ok)),
        open_audit_expected_confirm_png_count=len(expected_confirm_canon_paths),
    )
    return (len(reasons) == 0), reasons, stats


def evaluate_supervisor_custody(
    rc: int,
    handshake_failed: bool,
    wall_breach: bool,
    stage_cap_breach: bool,
    stages_seen: dict,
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
    expected_confirm_canon_paths: frozenset,
    allowed_roots: dict,
    mount_ok: bool,
    mount_errs: list,
    cal_freeze_attested: bool,
    synthetic_cpu: bool = False,
) -> tuple:
    """
    Pure, testable Priority-1 custody/watchdog/resource evaluator (P0-12 & P0-13 FIXED!):
      - Maps RC_RESOURCE_FAIL (11) to Priority 1!
      - Maps RC_EXEC_FAIL (10) cleanly to Priority 2 (while STILL enforcing zero blocked/malformed/duplicate PNGs)!
      - Requires ALL 4 ordered stages (S1, S2, S3, S4) completed for normal rc==0 exit!
    """
    reasons = []
    if rc == cc.RC_RESOURCE_FAIL:
        reasons.append("RUNNER_REPORTED_RESOURCE_CAP_BREACH_RC_11")
    elif rc not in (0, cc.RC_EXEC_FAIL):
        reasons.append(f"CHILD_ABNORMAL_RC_{rc}")
    if wall_breach or (not math.isfinite(el_total)) or (el_total > wall_cap_s):
        reasons.append(f"WALL_CAP_BREACH_{el_total}")
    if stage_cap_breach:
        reasons.append("STAGE_CAP_BREACH")
    if vram_breach:
        reasons.append("VRAM_CAP_BREACH")
    if not mount_ok:
        reasons.append(f"MOUNT_ISOLATION_INVALID:{mount_errs[:3]}")
    if rc == 0:
        missing_stages = [s for s in ("S1", "S2", "S3", "S4") if s not in stages_seen]
        if missing_stages:
            reasons.append(f"MISSING_COMPLETED_STAGES:{missing_stages}")
        if not cal_freeze_attested:
            reasons.append("CAL_POLICY_FREEZE_NOT_ATTESTED")

    open_ok, open_reasons, open_stats = verify_open_audit_log(
        open_lines, expected_confirm_canon_paths, allowed_roots, early_exec_fail=(rc == cc.RC_EXEC_FAIL)
    )
    reasons.extend(open_reasons)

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
    child_dir: str,
    sup_dir: str,
    runner_cmd_args: list,
    synthetic_mode: bool,
    man_dir_prod: str = None,
) -> tuple:
    """
    Build `unshare -m -n` mount script with PRE-EXEC verification barrier (P0-04 & P0-19 FIXED!):
      - In synthetic mode: ZERO reference to protected production paths! Overmounts `sup_dir` with `ro tmpfs`
        inside the child namespace so child physically CANNOT see `supervisor_custody/`!
      - Mounts enclosing `code_dir` RO bind STRICTLY BEFORE nested `transport_bundle` RO bind!
      - Writes `/proc/self/mountinfo` to `child_dir/.preexec_mountinfo.txt` + `.preexec_mountinfo.ready` and
        BLOCKS waiting for supervisor's `.mounts_verified_ack` BEFORE enabling `LD_PRELOAD` and `exec`ing runner!
    """
    active_tmpfs = []
    if not synthetic_mode:
        overmount_dirs = [
            os.path.join(CACHE_DIR, "datasets_r28", "aloi_view"),
            os.path.join(CACHE_DIR, "datasets_r28", "extracted", "ALOI_CALIB"),
            os.path.join(CACHE_DIR, "r32_c1_outputs"),
            os.path.join(CACHE_DIR, "r46_c1_raw_scores"),
            os.path.join(CACHE_DIR, "external_datasets"),
            os.path.join(CACHE_DIR, "hf"),
            os.path.join(CACHE_DIR, "models"),
            "<PUBLIC_DATASETS>",
        ]
        for p in sorted(glob.glob(os.path.join(CACHE_DIR, "datasets_r*"))):
            if os.path.basename(p) != "datasets_r28":
                overmount_dirs.append(p)
        active_tmpfs = [os.path.realpath(d) for d in overmount_dirs if os.path.isdir(d)]

    # ALWAYS physically hide sibling `supervisor_custody/` from child namespace with an empty `ro tmpfs`! (P0-03!)
    r_sup = os.path.realpath(sup_dir)
    active_tmpfs.append(r_sup)

    lines = ["set -e", "mount --make-rprivate /"]
    for d in active_tmpfs:
        lines.append(f"mount -t tmpfs -o ro,size=1m tmpfs {shlex.quote(d)}")

    if synthetic_mode:
        # Bind synthetic manifest RO in-place (ZERO reference to real rounds/R28/manifests!)
        lines += [
            f"mount --bind {shlex.quote(manifest_path)} {shlex.quote(manifest_path)}",
            f"mount -o remount,bind,ro {shlex.quote(manifest_path)}",
        ]
    else:
        tmp_bind = f"<ISOLATED_TMP>/r49_confirm_man_bind_{os.getpid()}.json"
        active_tmpfs.append(man_dir_prod)
        lines += [
            f"touch {shlex.quote(tmp_bind)}",
            f"mount --bind {shlex.quote(manifest_path)} {shlex.quote(tmp_bind)}",
            f"mount -t tmpfs -o size=1m tmpfs {shlex.quote(man_dir_prod)}",
            f"touch {shlex.quote(manifest_path)}",
            f"mount --bind {shlex.quote(tmp_bind)} {shlex.quote(manifest_path)}",
            f"mount -o remount,bind,ro {shlex.quote(manifest_path)}",
            f"mount -o remount,ro {shlex.quote(man_dir_prod)}",
            f"umount {shlex.quote(tmp_bind)}",
            f"rm -f {shlex.quote(tmp_bind)}",
        ]

    # Bind ALL 4 remaining RO inputs — ENCLOSING `code_dir` STRICTLY BEFORE NESTED `transport_bundle`! (P0-04!)
    r_confirm = os.path.realpath(confirm_dir)
    r_dino = os.path.realpath(dino_dir)
    r_code = os.path.realpath(code_dir)
    r_trans = os.path.realpath(transport_bundle)
    r_man = os.path.realpath(manifest_path)
    ro_binds = [r_confirm, r_man, r_dino, r_code, r_trans]
    nested_pairs = []
    if r_trans.startswith(r_code + "/"):
        nested_pairs.append((r_trans, r_code))
    if (not synthetic_mode) and r_man.startswith(man_dir_prod + "/"):
        nested_pairs.append((r_man, man_dir_prod))

    for bp in (r_confirm, r_dino, r_code, r_trans):
        lines += [
            f"mount --bind {shlex.quote(bp)} {shlex.quote(bp)}",
            f"mount -o remount,bind,ro {shlex.quote(bp)}",
        ]

    # PRE-EXEC BARRIER: export mountinfo and WAIT for supervisor verification BEFORE LD_PRELOAD + exec!
    mi_tmp = os.path.join(child_dir, ".preexec_mountinfo.txt")
    mi_rdy = os.path.join(child_dir, ".preexec_mountinfo.ready")
    mi_ack = os.path.join(child_dir, ".mounts_verified_ack")
    lines += [
        f"cat /proc/self/mountinfo > {shlex.quote(mi_tmp)}",
        f"touch {shlex.quote(mi_rdy)}",
        f"for _i in $(seq 1 600); do [ -f {shlex.quote(mi_ack)} ] && break; sleep 0.05; done",
        f"[ -f {shlex.quote(mi_ack)} ] || exit 97",
        f"export LD_PRELOAD={shlex.quote(AUDIT_SO)}",
        "exec " + " ".join(shlex.quote(a) for a in runner_cmd_args),
    ]
    return "\n".join(lines), active_tmpfs, ro_binds, nested_pairs


def verify_production_authorization(auth_path: str, gpu_idx: str) -> tuple:
    """
    Genuine non-assert production release gate (P0-14 FIXED!):
      1. Explicit AuthorizationError checks (NEVER Python `assert`).
      2. Verifies independent xhigh audit report file exists, matches `audit_report_sha256`, explicitly
         states `Binding verdict — GO`, and contains ZERO `Binding verdict — NO-GO`.
      3. Verifies exact `sha256_ledger.json` digest AND every file in the ledger on disk + `PREREGISTRATION_R49_ALOI_CONFIRM_v4.md`!
      4. Verifies `QUEUE.json` task `R49-C1` status == `"authorized_go"` AND rolling quota remaining >= 25.0 GPU-min!
      5. Verifies GPU identity (A800 UUID), ZERO foreign compute PIDs on selected GPU, AND >= 24 GiB free VRAM!
    """
    ap = Path(os.path.realpath(auth_path))
    if not ap.exists():
        raise AuthorizationError(f"Missing --auth-approval-json: {ap}")
    auth = json.loads(ap.read_text(encoding="utf-8"))
    if auth.get("decision") != "GO":
        raise AuthorizationError(f"Authorization decision != GO: {auth.get('decision')}")

    # Verify bound independent xhigh audit report on disk!
    audit_rel = auth.get("audit_report_relpath", "")
    audit_p = Path(os.path.realpath(os.path.join(WT_DIR, audit_rel)))
    if (not audit_rel) or (not audit_p.exists()) or (not str(audit_p).startswith(WT_DIR + "/")):
        raise AuthorizationError(f"Invalid or missing audit_report_relpath: {audit_rel}")
    audit_sha = sha256_file(str(audit_p))["sha256"]
    if audit_sha != auth.get("audit_report_sha256"):
        raise AuthorizationError(f"Audit report SHA mismatch: {audit_sha} != {auth.get('audit_report_sha256')}")
    audit_txt = audit_p.read_text(encoding="utf-8")
    if ("Binding verdict — GO" not in audit_txt) or ("Binding verdict — NO-GO" in audit_txt):
        raise AuthorizationError("Audit report does not contain an unambiguous `Binding verdict — GO`!")

    if not os.path.exists(PKG_LEDGER):
        raise AuthorizationError(f"Missing package ledger: {PKG_LEDGER}")
    got_led_sha = sha256_file(PKG_LEDGER)["sha256"]
    if got_led_sha != auth.get("approved_package_ledger_sha256"):
        raise AuthorizationError(f"Package ledger SHA mismatch: {got_led_sha} != {auth.get('approved_package_ledger_sha256')}")

    pkg_led = json.loads(Path(PKG_LEDGER).read_text(encoding="utf-8"))
    for fn, meta in pkg_led.items():
        fp = os.path.join(CODE_DIR, fn)
        if not os.path.exists(fp):
            raise AuthorizationError(f"Missing ledger file: {fn}")
        got = sha256_file(fp)
        if got["bytes"] != meta["bytes"] or got["sha256"] != meta["sha256"]:
            raise AuthorizationError(f"Tampered package file vs approved ledger: {fn}")
    prereg_name = "PREREGISTRATION_R49_ALOI_CONFIRM_v4.md"
    if pkg_led.get(prereg_name, {}).get("sha256") != auth.get("approved_preregistration_sha256"):
        raise AuthorizationError("Preregistration SHA mismatch vs auth approval!")

    # Check live QUEUE.json state & rolling 6.00 GPU-h headroom >= 25.0 GPU-min
    q = json.loads(Path(QUEUE_JSON).read_text(encoding="utf-8"))
    r49_tasks = [t for t in q.get("tasks", []) if t.get("id") == "R49-C1"]
    if (not r49_tasks) or r49_tasks[0].get("status") != "authorized_go":
        raise AuthorizationError(f"QUEUE.json task R49-C1 status != authorized_go: {r49_tasks[0].get('status') if r49_tasks else 'MISSING'}")
    rem_min = 360.0 - float(q["gpu_minutes_used_exact"])
    if rem_min < 25.0:
        raise AuthorizationError(f"Insufficient rolling GPU quota: {rem_min:.2f} < 25.0 min")

    # Verify exclusive idle A800 GPU (identity, 0 foreign compute PIDs, >= 24 GiB free!)
    ginfo = nvsmi_gpu_identity_and_free(gpu_idx)
    if "A800" not in ginfo["name"]:
        raise AuthorizationError(f"GPU {gpu_idx} is not an A800: {ginfo}")
    if ginfo["free_mib"] < MIN_IDLE_GPU_FREE_MIB:
        raise AuthorizationError(f"GPU {gpu_idx} insufficient free VRAM: {ginfo['free_mib']:.0f} < {MIN_IDLE_GPU_FREE_MIB:.0f}")
    foreign = nvsmi_snap(gpu_idx)
    if len(foreign) > 0:
        raise AuthorizationError(f"GPU {gpu_idx} is NOT exclusively idle (active foreign compute PIDs: {foreign})")
    return auth, got_led_sha, rem_min, ginfo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--raw-root", required=True)
    ap.add_argument("--gpu-index", default="1")
    ap.add_argument("--auth-approval-json", default=None)
    ap.add_argument("--synthetic-dir", default=None)
    ap.add_argument("--expected-png-count", type=int, default=7200)
    # Synthetic-ONLY testing overrides (HARD FORBIDDEN in production mode!)
    ap.add_argument("--extra-runner-arg", action="append", default=[])
    ap.add_argument("--wall-cap-s", type=float, default=None)
    ap.add_argument("--synth-stage-caps-json", default=None)
    ap.add_argument("--synth-replay-timeout-s", type=float, default=None)
    args = ap.parse_args()

    synthetic_mode = args.synthetic_dir is not None
    if not synthetic_mode:
        if args.extra_runner_arg or (args.wall_cap_s is not None) or (args.synth_stage_caps_json is not None) or (args.synth_replay_timeout_s is not None):
            print("ABORT: Production mode forbids all runtime/cap/replay-timeout/runner-arg overrides!", file=sys.stderr)
            sys.exit(2)
        if not args.auth_approval_json:
            print("ABORT: Production ALOI-CONFIRM launch requires --auth-approval-json from independent xhigh GO!", file=sys.stderr)
            sys.exit(2)
        if args.expected_png_count != 7200:
            print("ABORT: Production mode requires exact --expected-png-count 7200!", file=sys.stderr)
            sys.exit(2)

    out_root = os.path.realpath(os.path.abspath(args.out_root))
    raw_root = os.path.realpath(os.path.abspath(args.raw_root))
    os.makedirs(out_root, exist_ok=True)
    os.makedirs(raw_root, exist_ok=True)

    auth_meta = None
    if not synthetic_mode:
        try:
            auth_obj, led_sha, rem_min, ginfo = verify_production_authorization(args.auth_approval_json, args.gpu_index)
        except AuthorizationError as exc:
            print(f"ABORT_AUTHORIZATION: {exc}", file=sys.stderr)
            sys.exit(2)
        auth_meta = dict(
            approved_ledger_sha256=led_sha,
            approved_preregistration_sha256=auth_obj["approved_preregistration_sha256"],
            audit_report_sha256=auth_obj["audit_report_sha256"],
            rolling_remaining_gpu_min=rem_min,
            gpu_identity=ginfo,
        )
        # FIXED EXPERIMENT-WIDE ATOMIC ONE-SHOT LOCK (P0-14 FIXED! Independent of --out-root!)
        try:
            lfd = os.open(GLOBAL_ONESHOT_LOCK, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        except FileExistsError:
            print(f"ABORT: Global one-shot lock already consumed at {GLOBAL_ONESHOT_LOCK}! Post-exposure auto-retry is strictly prohibited!", file=sys.stderr)
            sys.exit(3)
        os.write(lfd, (json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), auth=auth_meta), indent=2) + "\n").encode("utf-8"))
        os.fsync(lfd)
        os.close(lfd)

    for req in (AUDIT_SO, RUNNER, REPLAYER, CORE_PY, SELF_SCRIPT, TRANSPORT_BUNDLE):
        if not os.path.exists(req):
            print(f"ABORT: Missing required artifact: {req}", file=sys.stderr)
            sys.exit(2)

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    attempt_id = f"{'R49-SYNTH' if synthetic_mode else 'R49-CONFIRM'}-{ts_tag}-pid{os.getpid()}"
    att_dir = os.path.join(out_root, attempt_id)
    child_dir = os.path.join(att_dir, "child_artifacts")
    sup_dir = os.path.join(att_dir, "supervisor_custody")
    raw_dir = os.path.join(raw_root, attempt_id)
    tmp_dir = os.path.join(att_dir, ".attempt_tmp")
    os.makedirs(att_dir, exist_ok=False)
    os.makedirs(child_dir, exist_ok=False)
    os.makedirs(sup_dir, exist_ok=False)
    os.makedirs(raw_dir, exist_ok=False)
    os.makedirs(tmp_dir, exist_ok=False)

    if synthetic_mode:
        synth_root = os.path.realpath(os.path.abspath(args.synthetic_dir))
        confirm_dir = os.path.realpath(os.path.join(synth_root, "SYNTH_CONFIRM"))
        manifest_path = os.path.realpath(os.path.join(synth_root, "synth_confirm_manifest.json"))
        dino_dir = os.path.realpath(os.path.join(synth_root, "SYNTH_DINO"))
        man_dir_prod = None
        stage_caps = json.loads(args.synth_stage_caps_json) if args.synth_stage_caps_json else None
        wall_cap_s = float(args.wall_cap_s) if args.wall_cap_s is not None else HARD_WALL_CAP_S
        # Exact expected synthetic PNG canonical paths
        s_man = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        expected_png_set = frozenset(os.path.realpath(os.path.join(confirm_dir, r["rel_path"])) for r in s_man["images"])
    else:
        ppaths = get_production_paths()
        confirm_dir = ppaths["confirm_dir"]
        manifest_path = ppaths["manifest"]
        dino_dir = ppaths["dino_dir"]
        man_dir_prod = ppaths["man_dir"]
        stage_caps = dict(STAGE_CAPS_S)
        wall_cap_s = HARD_WALL_CAP_S
        expected_png_set = frozenset(os.path.join(confirm_dir, rel) for rel in cc.expected_aloi_confirm_rel_paths())

    # ALL supervisor custody files live strictly in sibling `supervisor_custody/`! (P0-03 FIXED!)
    receipt_path = os.path.join(sup_dir, "supervisor_receipts.jsonl")
    open_log_path = os.path.join(sup_dir, "external_open_audit.log")
    monitor_path = os.path.join(sup_dir, "external_device_monitor.jsonl")
    mount_receipt_path = os.path.join(sup_dir, "mount_receipt.txt")
    child_out_log = os.path.join(sup_dir, "child_stdout.log")
    child_err_log = os.path.join(sup_dir, "child_stderr.log")

    # Handshake/barrier files inside child_dir
    mi_tmp = os.path.join(child_dir, ".preexec_mountinfo.txt")
    mi_rdy = os.path.join(child_dir, ".preexec_mountinfo.ready")
    mi_ack = os.path.join(child_dir, ".mounts_verified_ack")
    hs_spike_ready = os.path.join(child_dir, ".handshake_spike_ready")
    hs_spike_ack = os.path.join(child_dir, ".handshake_spike_ack")
    hs_free_ready = os.path.join(child_dir, ".handshake_free_ready")
    hs_free_ack = os.path.join(child_dir, ".handshake_free_ack")
    cf_ready = os.path.join(child_dir, ".cal_freeze_ready")
    cf_ack = os.path.join(child_dir, ".cal_freeze_ack")
    tok_file = os.path.join(child_dir, ".supervisor_admission_token")

    sup_token = secrets.token_hex(32)
    Path(tok_file).write_text(f"{sup_token}\n", encoding="utf-8")

    t0 = BOOT_T0
    seq_box, prev_box = [0], ["GENESIS"]
    snap_before = {}
    proc = None
    rc = -999
    candidate_host_pid = None
    spike_mib = 0.0
    matched_host_pid = None
    verified_drop_mib = 0.0
    handshake_failed = False
    preexec_mount_verified = False
    mount_ok = False
    mount_errs = ["PREEXEC_MOUNTS_NOT_YET_VERIFIED"]
    cal_freeze_attested = False
    cal_freeze_attested_sha = None
    confirm_betas_attested_sha = None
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
    replay_ok = False
    replay_rc = -1
    replay_stdout = ""
    replay_stderr = ""
    snap_after = {}
    host_pid_exited_cleanly = True
    final_payload = None
    custody_ok = False
    exec_ok = False

    allowed_roots = dict(
        confirm_dir=confirm_dir, manifest=manifest_path, dino_dir=dino_dir,
        transport=TRANSPORT_BUNDLE, code_dir=CODE_DIR, out_dir=child_dir, raw_dir=raw_dir, tmp_dir=tmp_dir,
    )

    def _check_stages(now_el: float) -> bool:
        nonlocal stage_cap_breach
        for stg in ("S1", "S2", "S3", "S4"):
            if stg in stages_seen:
                continue
            cap_v = float(stage_caps[stg]) if stage_caps is not None else None
            mp_stg = os.path.join(child_dir, f".stage_{stg}_done")
            if cap_v is not None and now_el > cap_v and (not os.path.exists(mp_stg)):
                stage_cap_breach = True
                append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_CAP_BREACH", now_el, {"stage": stg, "elapsed_s": round(now_el, 4), "cap_s": cap_v})
                return False
            if os.path.exists(mp_stg):
                try:
                    child_ts = float(Path(mp_stg).read_text().strip())
                except Exception:
                    child_ts = float("inf")
                if (not math.isfinite(child_ts)) or (cap_v is not None and ((child_ts > cap_v) or (now_el > cap_v))):
                    stage_cap_breach = True
                    append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_LATE_MARKER_BREACH", now_el, {"stage": stg, "elapsed_s": round(now_el, 4), "child_ts": child_ts, "cap_s": cap_v})
                    return False
                stages_seen[stg] = round(now_el, 4)
                append_receipt(receipt_path, seq_box, prev_box, attempt_id, f"STAGE_{stg}_COMPLETED", now_el, {"stage": stg, "elapsed_s": round(now_el, 4), "child_ts": child_ts, "cap_s": cap_v})
        return True

    # ONE GLOBAL `try..finally` covering ENTIRE lifecycle -> GUARANTEED receipts & compute charge on EVERY path! (P0-13!)
    try:
        if not synthetic_mode:
            snap_before = nvsmi_snap(args.gpu_index)

        bound_digests = {
            "supervisor_r49_confirm.py": sha256_file(SELF_SCRIPT),
            "run_r49_confirm.py": sha256_file(RUNNER),
            "replay_r49_confirm.py": sha256_file(REPLAYER),
            "confirm_core_v3.py": sha256_file(CORE_PY),
            "open_audit_confirm_v3.so": sha256_file(AUDIT_SO),
            "calib_transport_bundle.json": sha256_file(TRANSPORT_BUNDLE),
            "expected_confirm_manifest_sha256": cc.EXPECTED_CONFIRM_MANIFEST_SHA256,
        }
        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SUPERVISOR_START", time.monotonic() - t0, {
            "mode": ("SYNTHETIC_QUALIFICATION" if synthetic_mode else "PRODUCTION_ALOI_CONFIRM"),
            "gpu_index": ("CPU_ONLY" if synthetic_mode else args.gpu_index),
            "stage_caps_s": stage_caps,
            "hard_wall_cap_s": wall_cap_s,
            "shutdown_margin_s": SHUTDOWN_MARGIN_S,
            "hard_vram_mib": HARD_VRAM_MIB,
            "immutable_attempt_dir": att_dir,
            "immutable_child_dir": child_dir,
            "immutable_sup_dir": sup_dir,
            "immutable_raw_dir": raw_dir,
            "auth_meta": auth_meta,
            "bound_source_and_custody_digests": bound_digests,
            "snap_before_host_pids": {str(k): v for k, v in snap_before.items()},
        })

        open_log_fd = os.open(open_log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = "" if synthetic_mode else str(args.gpu_index)
        env["TMPDIR"] = tmp_dir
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
        env["R49_ATTEMPT_ID"] = attempt_id
        env["R49_START_MONO"] = f"{t0:.9f}"
        env["R49_SUPERVISOR_TOKEN"] = sup_token
        env["R49_OPEN_AUDIT_FD"] = str(open_log_fd)
        env["R49_ALLOW_CONFIRM_DIR"] = confirm_dir
        env["R49_ALLOW_MANIFEST"] = manifest_path
        env["R49_ALLOW_DINO_DIR"] = dino_dir
        env["R49_ALLOW_TRANSPORT_BUNDLE"] = TRANSPORT_BUNDLE
        env["R49_ALLOW_CODE_DIR"] = CODE_DIR
        env["R49_ALLOW_OUT_DIR"] = child_dir
        env["R49_ALLOW_RAW_EXPORT_DIR"] = raw_dir
        env["R49_ALLOW_TMP_DIR"] = tmp_dir
        env["R49_ALLOW_RT_ENVS"] = RT_ENVS
        env["R49_ALLOW_RT_ASSETS"] = RT_ASSETS
        env["R49_ALLOW_RT_OVERLAY"] = RT_OVERLAY
        env.pop("LD_PRELOAD", None)

        # Invoke Python with `-I -B` (isolated mode + no bytecode write -> closes P1 bytecode finding!)
        runner_args = [
            PY, "-I", "-B", RUNNER,
            "--out-dir", child_dir, "--raw-dir", raw_dir,
            "--confirm-dir", confirm_dir, "--manifest", manifest_path,
            "--dino-dir", dino_dir, "--transport-bundle", TRANSPORT_BUNDLE,
        ]
        if synthetic_mode:
            runner_args.append("--synthetic-mode")
            runner_args.extend(args.extra_runner_arg)

        iso_script, active_tmpfs, ro_binds, nested_pairs = build_mount_isolation_cmd(
            confirm_dir, manifest_path, dino_dir, TRANSPORT_BUNDLE, CODE_DIR, child_dir, sup_dir, runner_args, synthetic_mode, man_dir_prod
        )
        out_f = open(child_out_log, "wb")
        err_f = open(child_err_log, "wb")
        mon_f = open(monitor_path, "a", encoding="utf-8")

        try:
            proc = subprocess.Popen(
                ["unshare", "-m", "-n", "bash", "-c", iso_script],
                cwd=child_dir, env=env, stdout=out_f, stderr=err_f,
                pass_fds=(open_log_fd,), start_new_session=True,
            )
            os.close(open_log_fd)

            while proc.poll() is None:
                el = time.monotonic() - t0

                # 0. PRE-EXEC MOUNT VERIFICATION BEFORE RELEASING CHILD TO EXEC RUNNER! (P0-04!)
                if (not preexec_mount_verified) and os.path.exists(mi_rdy):
                    m_txt = Path(mi_tmp).read_text(encoding="utf-8", errors="replace") if os.path.exists(mi_tmp) else ""
                    Path(mount_receipt_path).write_text(m_txt, encoding="utf-8")
                    mount_ok, mount_errs = verify_mount_receipt(m_txt, active_tmpfs, ro_binds, nested_pairs)
                    if mount_ok:
                        preexec_mount_verified = True
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "PREEXEC_MOUNTS_VERIFIED", time.monotonic() - t0, {
                            "mount_receipt_sha256": sha256_file(mount_receipt_path)["sha256"],
                            "tmpfs_count": len(active_tmpfs), "ro_binds_count": len(ro_binds), "nested_pairs_count": len(nested_pairs),
                        })
                        Path(mi_ack).write_text("MOUNTS_OK\n", encoding="utf-8")
                    else:
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "PREEXEC_MOUNTS_REJECTED", time.monotonic() - t0, {"errs": mount_errs})
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        break

                # 1. DEADLINE-BEFORE-ACCEPT stage-cap enforcement! (P0-13!)
                if not _check_stages(el):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    break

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

                # 2. LIVE SUPERVISOR CALIBRATION-FREEZE ATTESTATION (exact 0o444 on BOTH freeze & betas CSV! P0-10!)
                if (not cal_freeze_attested) and os.path.exists(cf_ready):
                    frz_p = os.path.join(child_dir, "calibration_policy_freeze_receipt.json")
                    betas_p = os.path.join(child_dir, "confirm_betas.csv")
                    if os.path.exists(frz_p) and os.path.exists(betas_p):
                        st_f = stat.S_IMODE(os.stat(frz_p).st_mode)
                        st_b = stat.S_IMODE(os.stat(betas_p).st_mode)
                        got_f = sha256_file(frz_p)["sha256"]
                        got_b = sha256_file(betas_p)["sha256"]
                        decl = [ln.strip() for ln in Path(cf_ready).read_text(encoding="utf-8").splitlines() if ln.strip()]
                        if st_f == 0o444 and st_b == 0o444 and len(decl) == 2 and got_f == decl[0] and got_b == decl[1]:
                            cal_freeze_attested = True
                            cal_freeze_attested_sha = got_f
                            confirm_betas_attested_sha = got_b
                            append_receipt(receipt_path, seq_box, prev_box, attempt_id, "CAL_POLICY_FREEZE_ATTESTED", time.monotonic() - t0, {
                                "sha256": got_f, "mode_octal": oct(st_f),
                                "betas_csv_sha256": got_b, "betas_mode_octal": oct(st_b),
                            })
                            Path(cf_ack).write_text(f"{got_f}\n{got_b}\n", encoding="utf-8")
                        else:
                            append_receipt(receipt_path, seq_box, prev_box, attempt_id, "CAL_POLICY_FREEZE_INVALID", time.monotonic() - t0, {
                                "got_f": got_f, "got_b": got_b, "decl": decl, "st_f": oct(st_f), "st_b": oct(st_b),
                            })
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

        # Post-exit final check of any stage markers written right before child exit! (P0-13 FIXED!)
        _check_stages(time.monotonic() - t0)

        if not synthetic_mode:
            time.sleep(0.5)
            snap_after = nvsmi_snap(args.gpu_index)
            host_pid_exited_cleanly = (matched_host_pid is not None) and (matched_host_pid not in snap_after)

        # 4. BOUNDED-TIMEOUT Standalone Exhaustive Full-Tree Replayer OUTSIDE child LD_PRELOAD! (P0-13 & P0-15!)
        if rc == 0 and (not stage_cap_breach) and (not wall_breach) and (not vram_breach):
            rem_s = wall_cap_s - (time.monotonic() - t0) - 10.0
            rep_timeout = float(args.synth_replay_timeout_s) if (synthetic_mode and args.synth_replay_timeout_s is not None) else max(5.0, rem_s)
            if rem_s <= 0.0:
                wall_breach = True
                replay_stderr = "NO_WALL_BUDGET_LEFT_FOR_REPLAY"
            else:
                try:
                    rep_p = subprocess.run(
                        [PY, "-I", "-B", REPLAYER, "--attempt-dir", att_dir, "--raw-dir", raw_dir, "--transport-bundle", TRANSPORT_BUNDLE, "--write-receipt"],
                        capture_output=True, text=True, timeout=rep_timeout,
                    )
                    replay_rc = rep_p.returncode
                    replay_stdout = rep_p.stdout.strip()
                    replay_stderr = rep_p.stderr.strip()
                    replay_ok = (replay_rc == 0)
                    if replay_ok:
                        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "REPLAY_VERIFIED", time.monotonic() - t0, {"stdout": replay_stdout})
                except subprocess.TimeoutExpired:
                    wall_breach = True
                    replay_rc = -124
                    replay_stderr = f"STANDALONE_REPLAY_TIMEOUT_{rep_timeout:.2f}s"
                    append_receipt(receipt_path, seq_box, prev_box, attempt_id, "REPLAY_TIMEOUT_BREACH", time.monotonic() - t0, {"timeout_s": round(rep_timeout, 4)})
    except Exception as exc:
        sup_exc_msg = f"SUPERVISOR_EXCEPTION:{type(exc).__name__}:{exc}"
        handshake_failed = True
        if proc is not None and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
                rc = proc.wait(timeout=10.0)
            except Exception:
                rc = -9
    finally:
        # GUARANTEED FINALIZATION, ADJUDICATION, COMPUTE CHARGE & LEDGER ON EVERY EXIT PATH! (P0-12 & P0-13!)
        el_total = time.monotonic() - t0
        open_lines = Path(open_log_path).read_text(encoding="utf-8", errors="replace").splitlines() if os.path.exists(open_log_path) else []

        custody_ok, custody_reasons, open_stats = evaluate_supervisor_custody(
            rc=rc, handshake_failed=handshake_failed, wall_breach=wall_breach, stage_cap_breach=stage_cap_breach,
            stages_seen=stages_seen, vram_breach=vram_breach, el_total=el_total, wall_cap_s=wall_cap_s,
            matched_host_pid=matched_host_pid, verified_drop_mib=verified_drop_mib,
            pos_samples=pos_samples, zero_samples=zero_samples, unknown_samples=unknown_samples,
            max_gap_s=max_gap_s, max_host_gpu_mib=max_host_gpu_mib,
            host_pid_exited_cleanly=host_pid_exited_cleanly, open_lines=open_lines,
            expected_confirm_canon_paths=expected_png_set, allowed_roots=allowed_roots,
            mount_ok=mount_ok, mount_errs=mount_errs, cal_freeze_attested=cal_freeze_attested,
            synthetic_cpu=synthetic_mode,
        )
        if sup_exc_msg:
            custody_ok = False
            custody_reasons.append(sup_exc_msg)

        # Adjudicate strictly from REPLAY-VERIFIED scientific objects when replay passed! (P0-12 FIXED!)
        exec_reasons = []
        rep_obj_p = os.path.join(sup_dir, "replayed_scientific_objects.json")
        exec_fail_p = os.path.join(child_dir, "execution_failure_receipt.json")
        if os.path.exists(exec_fail_p):
            exec_reasons.append(json.loads(Path(exec_fail_p).read_text(encoding="utf-8")).get("reason", "EXECUTION_FAILURE"))
        if rc == cc.RC_EXEC_FAIL and not exec_reasons:
            exec_reasons.append("CHILD_RC_EXEC_FAIL_10")
        if rc == 0 and not replay_ok:
            exec_reasons.append(f"STANDALONE_REPLAY_FAILED_RC_{replay_rc}:{replay_stderr[-200:]}")
        rep_gt = json.loads(Path(rep_obj_p).read_text(encoding="utf-8")) if (replay_ok and os.path.exists(rep_obj_p)) else None
        if rep_gt is None and rc == 0:
            exec_reasons.append("MISSING_REPLAYED_SCIENTIFIC_OBJECTS")
        elif rep_gt is not None:
            exec_reasons.extend(rep_gt.get("execution_integrity_reasons", []))

        exec_ok = (len(exec_reasons) == 0) and (rc == 0) and replay_ok and (rep_gt is not None)
        if rep_gt is not None:
            master = cc.evaluate_master_decision(
                custody_and_resource_ok=custody_ok, custody_reasons=custody_reasons,
                execution_integrity_ok=exec_ok, execution_reasons=exec_reasons,
                optical_elig=rep_gt["optical_eligibility"],
                track1_gate_a=rep_gt["gates"]["gate_a"]["L2"]["r28_locked_fa_w023"],
                track1_gate_b=rep_gt["gates"]["gate_b"]["L2"],
                track1_gate_c_codec=rep_gt["gates"]["gate_c"]["r28_locked_fa_w023"],
                interleaver_verdict=rep_gt["gates"]["gate_c"]["l2_interleaver_1blk"]["verdict"],
                track2_result=rep_gt["track2"],
            )
        else:
            master = cc.evaluate_master_decision(
                custody_and_resource_ok=custody_ok, custody_reasons=custody_reasons,
                execution_integrity_ok=False, execution_reasons=exec_reasons,
                optical_elig={"optical_eligible": False},
                track1_gate_a={}, track1_gate_b={}, track1_gate_c_codec={},
                interleaver_verdict="INVALID", track2_result={"track2_verdict": "INVALID"},
            )

        # Clean up transient handshake dotfiles inside child_dir BEFORE final ledger & wall timestamp!
        for p in (mi_tmp, mi_rdy, mi_ack, hs_spike_ready, hs_spike_ack, hs_free_ready, hs_free_ack, cf_ready, cf_ack, tok_file):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

        el_final = time.monotonic() - t0
        if el_final > wall_cap_s and custody_ok:
            custody_ok = False
            custody_reasons.append(f"FINAL_WALL_CAP_BREACH_{el_final:.4f}")
            master = cc.evaluate_master_decision(
                custody_and_resource_ok=False, custody_reasons=custody_reasons,
                execution_integrity_ok=exec_ok, execution_reasons=exec_reasons,
                optical_elig={"optical_eligible": False},
                track1_gate_a={}, track1_gate_b={}, track1_gate_c_codec={},
                interleaver_verdict="INVALID", track2_result={"track2_verdict": "INVALID"},
            )

        final_payload = dict(
            schema_version="R49_QUAL3_V1",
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
            confirm_betas_attested_sha256=confirm_betas_attested_sha,
            total_wall_s=round(el_final, 4),
            total_gpu_min=0.0 if synthetic_mode else round(el_final / 60.0, 4),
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
            attempt_dir=att_dir,
            child_dir=child_dir,
            sup_dir=sup_dir,
            raw_dir=raw_dir,
        )
        append_receipt(receipt_path, seq_box, prev_box, attempt_id, "SUPERVISOR_COMPLETE", el_final, final_payload)
        Path(os.path.join(sup_dir, "FINAL_ADJUDICATION.json")).write_text(json.dumps(final_payload, indent=2, sort_keys=True) + "\n")
        Path(os.path.join(sup_dir, "compute_charge_receipt.json")).write_text(json.dumps(dict(
            attempt_id=attempt_id, utc=datetime.now(timezone.utc).isoformat(),
            wall_seconds=round(el_final, 4), gpu_minutes=final_payload["total_gpu_min"],
            overall_status=master["overall_status"], custody_ok=custody_ok, exec_ok=exec_ok,
        ), indent=2, sort_keys=True) + "\n")

        # Build FINAL non-self-embedding sha256_ledger.json covering BOTH child_artifacts/ & supervisor_custody/!
        ledger = {}
        for sub_name, sub_dir in (("child_artifacts", child_dir), ("supervisor_custody", sup_dir)):
            for fn in sorted(os.listdir(sub_dir)):
                fp = os.path.join(sub_dir, fn)
                if fn.startswith(".") or (sub_name == "supervisor_custody" and fn == "sha256_ledger.json") or (not os.path.isfile(fp)):
                    continue
                ledger[f"{sub_name}/{fn}"] = sha256_file(fp)
        Path(os.path.join(sup_dir, "sha256_ledger.json")).write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n")

        print("SUPERVISOR_FINAL:", json.dumps(final_payload, indent=2), flush=True)

    if (not custody_ok) or (not exec_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
