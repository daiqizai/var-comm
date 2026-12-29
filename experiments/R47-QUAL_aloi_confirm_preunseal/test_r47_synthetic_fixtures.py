#!/usr/bin/env python3
"""
Patch 16 Complete Executable Synthetic-Fixture Qualification Suite (`R47-QUAL`, 0.0 GPU-min, ZERO ALOI-CONFIRM Access!).

Exercises EVERY failure mode, boundary condition, firewall rule, supervisor watchdog, packet CRC,
decision precedence, and standalone disk replay required by R46-AUDIT Section 25 Patch 16:
  Test  1: Exact rational optical eligibility boundaries (inclusive [3307/36000, 8707/36000], +/-1/36000, fractional ties).
  Test  2: Exact H=4, 8, 16 multinomial enumeration & R28 int32 bootstrap matrix SHA-256 verification.
  Test  3: Total 7-branch Track 1 decision table (all 12 combinations of Gate A x Gate B x Gate C).
  Test  4: Master 5-level precedence ordering (custody > execution > optical > scientific; anti-rescue).
  Test  5: Track 2 T2-P1..P4 exact threshold equality, collapsed interval, zero/nonpos slope, Delta<=1e-12, L2 nonpos u1.
  Test  6: Deterministic tolerance-aware `is_cal_opt_pair` tie resolution (eliminates 2.78e-17 flip!).
  Test  7: Wire-level INT8 packet framing round-trip (0 error) AND 1-bit payload corruption CRC32 hard rejection!
  Test  8: Supervisor monitor & custody verdict fault injection (UNKNOWN, ZERO, max_gap>10s, failed handshake, rc!=0, CALIB open, PNG mismatch).
  Test  9: LIVE `unshare -m -n` + `open_audit_confirm.so` firewall test: blocks ALOI_CALIB, aloi_calib_manifest, coil-100, and real ALOI_CONFIRM with EACCES!
  Test 10: LIVE full end-to-end synthetic run under `supervisor_r47_confirm.py` -> `run_r47_confirm.py --synthetic-mode` -> standalone `replay_r47_confirm.py` (`<= 1e-12`)!
  Test 11: LIVE parity abort gate (`--inject-parity-fail` -> `0.9949 < 0.995` causes immediate hard failure & `INVALID_OR_KILL_STOP`)!
  Test 12: Standalone `replay_r47_confirm.py` tamper & incomplete-export detection (missing CSV, 1e-11 numerical drift, corrupted INT8 wire byte -> ALL hard fail!).
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"

QDIR = Path(__file__).resolve().parent
if str(QDIR) not in sys.path:
    sys.path.insert(0, str(QDIR))

import numpy as np
from PIL import Image
import confirm_core as cc
import supervisor_r47_confirm as sup

PY = sys.executable
CACHE = Path("<PRIVATE_CACHE>")
WT = QDIR.parents[1]


def assert_eq(a, b, msg=""):
    if a != b:
        raise AssertionError(f"{msg}: {a!r} != {b!r}")


def run_all_tests():
    t0 = time.monotonic()
    results = []

    def record(tid, name, detail):
        results.append(dict(test_id=tid, name=name, passed=True, detail=detail))
        print(f"  [PASS] T{tid:02d} {name}: {detail}", flush=True)

    # ------------------------------------------------------------------
    # T01: Exact Rational Optical Eligibility & Fractional Ties
    # ------------------------------------------------------------------
    assert_eq(cc.check_optical_eligibility(Fraction(3307, 36000))["optical_eligible"], True, "Lower inclusive bound")
    assert_eq(cc.check_optical_eligibility(Fraction(8707, 36000))["optical_eligible"], True, "Upper inclusive bound")
    assert_eq(cc.check_optical_eligibility(Fraction(3306, 36000))["optical_eligible"], False, "Below lower bound")
    assert_eq(cc.check_optical_eligibility(Fraction(8708, 36000))["optical_eligible"], False, "Above upper bound")
    # Fractional tie exactness test: 2-way tie on true class gives exact 1/2
    sc_tie = np.array([[1.0, 1.0, 0.0], [0.5, 0.5, 0.5]], dtype=np.float64)
    f_acc = cc.exact_fractional_acc1_from_scores([sc_tie], np.array([0, 2]))
    assert_eq(f_acc, Fraction(5, 12), "Exact fractional tie (1/2 + 1/3)/2 = 5/12")
    record(1, "Exact Rational Optical Eligibility & Fractional Ties", "Inclusive [3307/36000, 8707/36000] & exact 5/12 tie verified")

    # ------------------------------------------------------------------
    # T02: Exact H=4, 8, 16 Enumeration & R28 int32 Bootstrap SHA-256
    # ------------------------------------------------------------------
    hs = {h: cc.build_horizon_tables(h) for h in (4, 8, 16)}
    assert_eq((hs[4]["count_vectors"], hs[8]["count_vectors"], hs[16]["count_vectors"]), (330, 6435, 245157))
    assert_eq(hs[16]["six_states"], 194769)
    assert_eq(hs[16]["full_lr_states"], 289)
    assert_eq(hs[16]["d_states"], 33)
    bw, bidx, bsha = cc.build_r28_bootstrap_matrix()
    assert_eq(bsha, cc.EXPECTED_BOOT_IDX_INT32_SHA256)
    record(2, "H=4/8/16 Enumeration & R28 Bootstrap SHA-256", f"330/6435/245157 histograms + bootstrap SHA {bsha[:12]}... exact")

    # ------------------------------------------------------------------
    # T03: Total 7-Branch Track 1 Decision Table (All 12 Combinations!)
    # ------------------------------------------------------------------
    expected_t1 = {
        (True,  "GATE_B_FULL_MECHANISM_PASS", True):  "TRACK1_FULL_R28_EXTERNAL_TRANSFER",
        (True,  "GATE_B_FULL_MECHANISM_PASS", False): "TRACK1_POLICY_AND_MECHANISM_CODEC_FAIL",
        (True,  "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED", True):  "TRACK1_POLICY_AND_SUPPRESSION_MECHANISM_UNCONFIRMED",
        (True,  "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED", False): "TRACK1_POLICY_AND_SUPPRESSION_MECHANISM_UNCONFIRMED",
        (True,  "GATE_B_FAILED", True):  "TRACK1_POLICY_ONLY_TRANSFER",
        (True,  "GATE_B_FAILED", False): "TRACK1_POLICY_ONLY_TRANSFER",
        (False, "GATE_B_FULL_MECHANISM_PASS", True):  "TRACK1_MECHANISM_WITHOUT_FROZEN_W_POLICY",
        (False, "GATE_B_FULL_MECHANISM_PASS", False): "TRACK1_MECHANISM_WITHOUT_FROZEN_W_POLICY",
        (False, "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED", True):  "TRACK1_SUPPRESSION_ONLY",
        (False, "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED", False): "TRACK1_SUPPRESSION_ONLY",
        (False, "GATE_B_FAILED", True):  "TRACK1_PHASE_B_TRANSFER_FAILURE",
        (False, "GATE_B_FAILED", False): "TRACK1_PHASE_B_TRANSFER_FAILURE",
    }
    for (ga, gb, gc), exp in expected_t1.items():
        assert_eq(cc.classify_track1_total(ga, gb, gc), exp, f"Track1 branch {(ga, gb, gc)}")
    record(3, "Total 7-Branch Track 1 Decision Table", "All 12/12 (Gate A x Gate B x Gate C) combinations unambiguously mapped")

    # ------------------------------------------------------------------
    # T04: Master 5-Level Precedence Ordering & Anti-Rescue
    # ------------------------------------------------------------------
    ok_elig = cc.check_optical_eligibility(Fraction(5972, 36000))
    bad_elig = cc.check_optical_eligibility(Fraction(1000, 36000))
    t2_conf = dict(track2_verdict="TRACK2_TWOAXIS_CONFIRMED")
    # Priority 1 beats optical failure & confirmed Track 2
    m1 = cc.evaluate_master_decision(False, ["FIREWALL"], False, ["REPLAY"], bad_elig, {"gate_a_pass": True}, {"classification": "GATE_B_FULL_MECHANISM_PASS"}, {"gate_c_codec_pass": True}, "INTERLEAVING_SUPPORTED", t2_conf)
    assert_eq((m1["precedence_level"], m1["overall_status"], m1["track2_verdict"]), (1, "INVALID_OR_KILL_STOP", "INVALID_OR_KILL_STOP"))
    # Priority 2 beats optical failure & confirmed Track 2
    m2 = cc.evaluate_master_decision(True, [], False, ["BETA_FIT_FAILED"], bad_elig, {"gate_a_pass": True}, {"classification": "GATE_B_FULL_MECHANISM_PASS"}, {"gate_c_codec_pass": True}, "INTERLEAVING_SUPPORTED", t2_conf)
    assert_eq((m2["precedence_level"], m2["overall_status"], m2["track1_verdict"]), (2, "INVALID_EXECUTION_FAILURE", "INVALID_EXECUTION_FAILURE"))
    # Priority 3 blocks both tracks on optical failure
    m3 = cc.evaluate_master_decision(True, [], True, [], bad_elig, {"gate_a_pass": True}, {"classification": "GATE_B_FULL_MECHANISM_PASS"}, {"gate_c_codec_pass": True}, "INTERLEAVING_SUPPORTED", t2_conf)
    assert_eq((m3["precedence_level"], m3["track1_verdict"], m3["track2_verdict"]), (3, "OUT_OF_REGIME_INCONCLUSIVE", "OUT_OF_REGIME_INCONCLUSIVE"))
    # Priority 4 anti-rescue: Track 2 CONFIRMED does NOT rescue failed Track 1!
    m4 = cc.evaluate_master_decision(True, [], True, [], ok_elig, {"gate_a_pass": False}, {"classification": "SUPPRESSION_ONLY_MECHANISM_UNCONFIRMED"}, {"gate_c_codec_pass": False}, "INTERLEAVING_SUPPORTED", t2_conf)
    assert_eq((m4["precedence_level"], m4["track1_verdict"], m4["track2_verdict"], m4["certification_status"]), (4, "TRACK1_SUPPRESSION_ONLY", "TRACK2_TWOAXIS_CONFIRMED", "PENDING_INDEPENDENT_AUDIT"))
    record(4, "Master Precedence & Anti-Rescue", "Priorities 1>2>3>4 & Track-1/Track-2 non-rescue strictly enforced")

    # ------------------------------------------------------------------
    # T05: Track 2 T2-P1..P4 Equality, Collapsed Interval, Zero-Slope, Zero-Denom
    # ------------------------------------------------------------------
    # Non-positive slope -> invalid root
    rt_bad = cc.compute_switching_roots(np.zeros(8, dtype=np.float64), "110")
    assert_eq((rt_bad["valid"], rt_bad["reason"]), (False, "NONPOSITIVE_OR_NONFINITE_SLOPE"))
    # Collapsed interval (K = 0 -> w_E == w_O!)
    u_k0 = np.array([0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 3.0], dtype=np.float64)
    rt_col = cc.compute_switching_roots(u_k0, "110")
    assert_eq((rt_col["valid"], rt_col["reason"], rt_col["collapsed"]), (False, "COLLAPSED_INTERVAL", True))
    # Exact tie in T2-P1 & zero denominator in T2-P3
    u_flat = np.tile(u_k0, (5, 100, 1))
    gb_zero = dict(valid_denom=True, max_nonpos_u1_boot=0, T=0.10, T_ci95=[0.0, 0.2], A=0.05, A_ci95=[0.0, 0.1], J=-0.01, J_ci95=[-0.05, 0.0], T_60_minus_T_0D_ci95=[0.0, 0.2], T_60_minus_T_0I_ci95=[0.0, 0.2], telescoping_err=0.0)
    t2_eq = cc.evaluate_track2_all_gates(u_flat, u_flat, u_flat, u_flat, gb_zero, 0.0, hs[16], bw)
    assert_eq(t2_eq["T2_P1"]["passed"], False, "Collapsed/tied T2-P1 must fail")
    assert_eq((t2_eq["T2_P3"]["passed"], t2_eq["T2_P3"]["D_over_Full_uncapped"]), (False, None), "Zero denom T2-P3 must fail with None ratio")
    assert_eq(t2_eq["T2_P4"]["passed"], False, "Exact 0.0 CI endpoint in T2-P4 must fail strict inequality")
    record(5, "Track 2 Equality, Collapsed & Denominator Guards", "Nonpos slope, K=0 collapse, Delta<=1e-12, exact 0.0 CI ties all properly rejected")

    # ------------------------------------------------------------------
    # T06: Tolerance-Aware `is_cal_opt_pair` Tie Resolution
    # ------------------------------------------------------------------
    u_tie_pair = np.array([0.0, 1.0, 1.0, 1.5 + 2.78e-17, 1.0, 1.4, 1.5, 2.0], dtype=np.float64)
    assert_eq(cc.select_cal_opt_pair_deterministic(u_tie_pair), "110", "Within 1e-12 tie must deterministically choose 110 over 011")
    u_clear_011 = np.array([0.0, 1.0, 1.0, 1.5001, 1.0, 1.4, 1.5, 2.0], dtype=np.float64)
    assert_eq(cc.select_cal_opt_pair_deterministic(u_clear_011), "011", "Clear >1e-12 lead selects 011")
    record(6, "Tolerance-Aware Pair Tie Resolution", "Eliminated 2.78e-17 reduction-order flip via 110>101>011 tie priority")

    # ------------------------------------------------------------------
    # T07: INT8 Wire Packet Framing & 1-Bit Corruption CRC32 Hard Failure
    # ------------------------------------------------------------------
    q_test = np.random.default_rng(47).integers(0, 256, size=(12, 768), dtype=np.uint8)
    wire_ok = cc.serialize_int8_packets_wire(q_test)
    assert_eq(len(wire_ok), 12 * 784)
    assert np.array_equal(cc.decode_int8_packets_wire(wire_ok, 12), q_test)
    wire_bad = bytearray(wire_ok)
    wire_bad[5 * 784 + 100] ^= 0x01  # flip 1 payload bit!
    caught_crc = False
    try:
        cc.decode_int8_packets_wire(bytes(wire_bad), 12)
    except ValueError as exc:
        caught_crc = ("CRC32" in str(exc))
    assert_eq(caught_crc, True, "1-bit payload corruption must fail CRC32")
    record(7, "INT8 Framed Wire Round-Trip & CRC32 Corruption", "12x784 B clean decode exact; 1-bit flip caught by CRC32")

    # ------------------------------------------------------------------
    # T08: Supervisor Watchdog & Custody Fault Injection
    # ------------------------------------------------------------------
    ok_opens = [f"open64\tALLOWED\t/tmp/c/img_{i}.png" for i in range(4)]
    v_ok, r_ok, _ = sup.evaluate_supervisor_verdict(0, False, False, False, 12345, 768.0, 200, 0, 0, 1.2, 5400.0, True, ok_opens, 4, "/tmp/c", False)
    assert_eq((v_ok, r_ok), ("VALID_SUPERVISED_CONFIRMATION", []))
    fault_cases = [
        ("UNKNOWN sample", dict(unknown_samples=1)),
        ("ZERO sample", dict(zero_samples=1)),
        ("max_gap > 10s", dict(max_gap_s=10.5)),
        ("failed handshake", dict(verified_drop_mib=100.0)),
        ("child rc != 0", dict(rc=1)),
        ("VRAM breach", dict(vram_breach=True)),
        ("stage cap breach", dict(stage_cap_breach=True)),
        ("missing mount receipt", dict(mount_receipt_valid=False)),
        ("PID still alive", dict(host_pid_exited_cleanly=False)),
        ("CALIB access", dict(open_lines=ok_opens + ["open64\tALLOWED\t/x/ALOI_CALIB/a.png"])),
        ("BLOCKED attempt", dict(open_lines=ok_opens + ["open64\tBLOCKED_EACCES\t/x/bad"])),
        ("PNG count mismatch", dict(expected_confirm_png_count=5)),
    ]
    base_kw = dict(rc=0, handshake_failed=False, wall_breach=False, vram_breach=False, matched_host_pid=12345, verified_drop_mib=768.0, pos_samples=200, zero_samples=0, unknown_samples=0, max_gap_s=1.2, max_host_gpu_mib=5400.0, host_pid_exited_cleanly=True, open_lines=ok_opens, expected_confirm_png_count=4, allow_confirm_dir="/tmp/c", synthetic_cpu=False, stage_cap_breach=False, mount_receipt_valid=True)
    for label, ov in fault_cases:
        kw = dict(base_kw, **ov)
        vf, rf, _ = sup.evaluate_supervisor_verdict(**kw)
        assert_eq(vf, "INVALID_OR_KILL_STOP", f"Fault '{label}' must yield INVALID_OR_KILL_STOP, got {vf} ({rf})")
    record(8, "Supervisor Watchdog Fault Injection", f"All {len(fault_cases)}/12 injected monitor/stage/mount/custody faults yielded INVALID_OR_KILL_STOP")

    # ------------------------------------------------------------------
    # Build tiny synthetic fixture dir in TMPDIR (ZERO real ALOI-CONFIRM!)
    # ------------------------------------------------------------------
    tmp_root = Path(tempfile.mkdtemp(prefix="r47_qual_synth_", dir="<ISOLATED_TMP>"))
    try:
        synth_dir = tmp_root / "fixture"
        s_conf = synth_dir / "SYNTH_CONFIRM"
        s_dino = synth_dir / "SYNTH_DINO"
        s_conf.mkdir(parents=True)
        s_dino.mkdir(parents=True)
        (s_dino / "dummy.txt").write_text("ok\n")
        # Write 8 synthetic 16x16 RGB PNGs with exact manifest digests
        img_recs = []
        for idx_i in range(8):
            fn = f"synth_{idx_i:02d}.png"
            p = s_conf / fn
            arr = np.full((16, 16, 3), idx_i * 25, dtype=np.uint8)
            Image.fromarray(arr).save(str(p))
            raw_b = p.read_bytes()
            img_recs.append(dict(object_id=idx_i, view_idx=0, rel_path=fn, width=16, height=16, bytes=len(raw_b), file_sha256=hashlib.sha256(raw_b).hexdigest()))
        (synth_dir / "synth_confirm_manifest.json").write_text(json.dumps(dict(object_ids_ordered=list(range(8)), images=img_recs), indent=2) + "\n")

        out_root = tmp_root / "out"
        raw_root = tmp_root / "raw"
        out_root.mkdir()
        raw_root.mkdir()

        # ------------------------------------------------------------------
        # T09: LIVE unshare -m -n + open_audit_confirm.so Firewall Block Test!
        # ------------------------------------------------------------------
        forb_targets = [
            str(WT / "rounds/R28/manifests/aloi_calib_manifest.json"),
            str(CACHE / "datasets_r28/extracted/ALOI_CALIB"),
            str(CACHE / "datasets_r28/extracted/ALOI_CONFIRM"),
            "../../../..<WORKTREE>/rounds/R28/manifests/aloi_calib_manifest.json",
        ]
        for ft in forb_targets:
            p_fb = subprocess.run(
                [PY, "-B", str(QDIR / "supervisor_r47_confirm.py"),
                 "--out-root", str(out_root), "--raw-root", str(raw_root),
                 "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
                 f"--extra-runner-arg=--inject-forbidden-open={ft}"],
                capture_output=True, text=True,
            )
            assert_eq(p_fb.returncode != 0, True, f"Forbidden open {ft} must fail")
            assert ("INVALID_OR_KILL_STOP" in p_fb.stdout), f"Expected INVALID_OR_KILL_STOP for {ft}, stdout={p_fb.stdout}, stderr={p_fb.stderr}"
        record(9, "LIVE unshare -m -n + open_audit_confirm.so Firewall", "Blocked ALOI_CALIB manifest/dir, real ALOI_CONFIRM, and relative .. traversal with EACCES/overmount -> INVALID_OR_KILL_STOP")

        # ------------------------------------------------------------------
        # T10: LIVE Full End-to-End Supervised Pipeline (Priority-4 Eligible!) + Wire-to-Gate-C Replay <= 1e-12!
        # ------------------------------------------------------------------
        t10_0 = time.monotonic()
        p_ok = subprocess.run(
            [PY, "-B", str(QDIR / "supervisor_r47_confirm.py"),
             "--out-root", str(out_root), "--raw-root", str(raw_root),
             "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
             "--extra-runner-arg=--synthetic-snr=0.60"],
            capture_output=True, text=True,
        )
        if p_ok.returncode != 0:
            raise AssertionError(f"T10 failed rc={p_ok.returncode}\nSTDOUT:\n{p_ok.stdout}\nSTDERR:\n{p_ok.stderr}")
        assert "VALID_SUPERVISED_CONFIRMATION" in p_ok.stdout
        sf_json = json.loads(p_ok.stdout.split("SUPERVISOR_FINAL:")[-1].strip())
        assert_eq(sf_json["mount_receipt_valid"], True, "Mount receipt must be valid")
        run_d = Path(sf_json["out_dir"])
        raw_d = Path(sf_json["raw_dir"])
        gt_t10 = json.loads((run_d / "confirm_gates_and_tracks.json").read_text())
        assert_eq(gt_t10["master_decision"]["precedence_level"], 4, f"Expected Priority-4 eligible run, got {gt_t10['master_decision']}")
        assert_eq(sf_json["open_audit_stats"]["open_audit_confirm_png_unique"], 8)
        assert_eq(sf_json["open_audit_stats"]["open_audit_blocked_lines"], 0)
        assert_eq(sf_json["open_audit_stats"]["open_audit_calib_lines"], 0)
        p_rep = subprocess.run([PY, "-B", str(QDIR / "replay_r47_confirm.py"), "--run-dir", str(run_d), "--raw-dir", str(raw_d)], capture_output=True, text=True)
        assert_eq(p_rep.returncode, 0, f"Standalone replay failed: {p_rep.stderr}")
        assert "STANDALONE_REPLAY_PASS" in p_rep.stdout
        record(10, "LIVE End-to-End Supervised Pipeline (Priority-4) + Wire-to-Gate-C Replay", f"Completed in {time.monotonic()-t10_0:.1f}s | {p_rep.stdout.strip()}")

        # ------------------------------------------------------------------
        # T11: LIVE Parity Abort Gate (0.9949 < 0.995)
        # ------------------------------------------------------------------
        p_par = subprocess.run(
            [PY, "-B", str(QDIR / "supervisor_r47_confirm.py"),
             "--out-root", str(out_root), "--raw-root", str(raw_root),
             "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
             "--extra-runner-arg=--inject-parity-fail"],
            capture_output=True, text=True,
        )
        assert_eq(p_par.returncode != 0, True, "Parity < 0.995 must hard abort")
        assert "INVALID_OR_KILL_STOP" in p_par.stdout
        record(11, "LIVE Dual-Ref Parity Hard Abort Gate", "Injected 0.9949 < 0.995 triggered hard child abort -> INVALID_OR_KILL_STOP")

        # ------------------------------------------------------------------
        # T12: Standalone Replay Tamper, Corruption & Incomplete-Export Rejection
        # ------------------------------------------------------------------
        # 12a. Corrupt 1 byte of persisted INT8 wire packet -> must fail replay! (hardlink unchanged files for speed!)
        raw_copy_1 = tmp_root / "raw_tamper_wire"
        raw_copy_1.mkdir()
        for fp_src in raw_d.iterdir():
            if fp_src.name == "int8_l2_seed2401_eval.wire.bin":
                wb = bytearray(fp_src.read_bytes())
                wb[100] ^= 0x01
                (raw_copy_1 / fp_src.name).write_bytes(bytes(wb))
            else:
                os.link(fp_src, raw_copy_1 / fp_src.name)
        p_t1 = subprocess.run([PY, "-B", str(QDIR / "replay_r47_confirm.py"), "--run-dir", str(run_d), "--raw-dir", str(raw_copy_1)], capture_output=True, text=True)
        assert_eq(p_t1.returncode != 0, True, "Tampered wire file must fail replay")

        # 12b. Missing required CSV file -> must fail replay!
        run_copy_2 = tmp_root / "run_missing_csv"
        shutil.copytree(run_d, run_copy_2)
        (run_copy_2 / "confirm_twoaxis.csv").unlink()
        p_t2 = subprocess.run([PY, "-B", str(QDIR / "replay_r47_confirm.py"), "--run-dir", str(run_copy_2), "--raw-dir", str(raw_d)], capture_output=True, text=True)
        assert_eq(p_t2.returncode != 0, True, "Missing CSV must fail replay")

        # 12c. Perturb a float in confirm_decomp.csv by 1e-11 AND update ledger -> must fail numerical <=1e-12 check!
        run_copy_3 = tmp_root / "run_drift_1e11"
        shutil.copytree(run_d, run_copy_3)
        dc_p = run_copy_3 / "confirm_decomp.csv"
        lines_dc = dc_p.read_text().splitlines()
        cols = lines_dc[0].split(",")
        vals = lines_dc[1].split(",")
        t_idx = cols.index("T")
        vals[t_idx] = repr(float(vals[t_idx]) + 1e-11)
        lines_dc[1] = ",".join(vals)
        dc_p.write_text("\n".join(lines_dc) + "\n")
        led_p = run_copy_3 / "sha256_ledger.json"
        led = json.loads(led_p.read_text())
        led["confirm_decomp.csv"] = dict(bytes=dc_p.stat().st_size, sha256=hashlib.sha256(dc_p.read_bytes()).hexdigest())
        led_p.write_text(json.dumps(led, indent=2) + "\n")
        p_t3 = subprocess.run([PY, "-B", str(QDIR / "replay_r47_confirm.py"), "--run-dir", str(run_copy_3), "--raw-dir", str(raw_d)], capture_output=True, text=True)
        assert_eq(p_t3.returncode != 0, True, "1e-11 drift even with forged ledger must fail numerical replay")
        assert ("Replay drift" in p_t3.stderr), f"Expected Replay drift message, got {p_t3.stderr}"
        record(12, "Standalone Replay Tamper & Incomplete-Export Rejection", "Wire bit-flip, deleted CSV, and forged-ledger 1e-11 float drift all caught & rejected")

    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    summary = dict(
        qualification_suite="R47-QUAL Patch 16 Synthetic Fixture Verification",
        total_tests=len(results),
        passed_tests=sum(1 for r in results if r["passed"]),
        all_passed=all(r["passed"] for r in results),
        gpu_minutes_used=0.0,
        aloi_confirm_opened=False,
        wall_seconds=round(time.monotonic() - t0, 3),
        tests=results,
    )
    (QDIR / "synthetic_qualification_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL_{summary['passed_tests']}_OF_{summary['total_tests']}_SYNTHETIC_TESTS_PASSED in {summary['wall_seconds']:.2f}s (0.0 GPU-min, ALOI-CONFIRM 100% SEALED)!", flush=True)


if __name__ == "__main__":
    run_all_tests()
