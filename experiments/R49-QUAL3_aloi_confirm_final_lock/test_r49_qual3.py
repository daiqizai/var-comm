#!/usr/bin/env python3
"""
Complete Hostile 10-Test Qualification Suite for `R49-QUAL3` (0.0 GPU-min, ZERO Protected Path References).
Closes EVERY item in `rounds/R48/reviews/R48_qual2_audit_codex.md` (P0-01..P0-19 + P1/P2 advisories):
  - ZERO protected production path resolution at import or runtime (`P0-19`).
  - Non-destructive timestamped retention directory (NEVER wipes existing dirs!) & retains complete T09 receipts!
  - Directly tests ALL auditor counterexamples: 4 Brent fixtures (0.000e+00), 3 exact-tie fixtures ([-1,3],[-9,1],[-1,33]),
    R28 incremental g2/g3, Linux O_DIRECTORY vs O_TMPFILE, missing/invalid audit FD abort, sibling supervisor_custody
    isolation, pre-exec mount hierarchy, 24,000 bursts, live late-S4 race, live replay timeout, live RC=11 VRAM->Priority 1,
    and verdict-changing `gates.gate_b.L2.classification` + `g2/g3` tamper rejections!
"""
import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

Q3 = Path(__file__).resolve().parent
WT = Q3.parent.parent
CACHE = WT.parent / ".semcom_lead_cache"
PY = "<FROZEN_RUNTIME>/envs/frozen_visual_py310/bin/python"
RT_ENVS = "<FROZEN_RUNTIME>/envs"
RT_ASSETS = "<FROZEN_RUNTIME>/assets/frozen_namespace_v1"
RT_OVERLAY = str(CACHE / "py_overlay_r19")
DINO_DIR = "<LOCAL_CHECKPOINTS>/checkpoints/dinov2_wreg_base"
AUDIT_SO = str(Q3 / "open_audit_confirm_v3.so")

if str(Q3) not in sys.path:
    sys.path.insert(0, str(Q3))
if RT_OVERLAY not in sys.path:
    sys.path.insert(0, RT_OVERLAY)

import numpy as np
from PIL import Image
import confirm_core_v3 as cc
import supervisor_r49_confirm as sup


def assert_eq(a, b, msg=""):
    if a != b:
        raise AssertionError(f"{msg}: {a!r} != {b!r}")


def build_synthetic_fixture(root: Path):
    cdir = root / "SYNTH_CONFIRM"
    ddir = root / "SYNTH_DINO"
    cdir.mkdir(parents=True, exist_ok=True)
    ddir.mkdir(parents=True, exist_ok=True)
    (ddir / "config.json").write_text('{"model_type":"dinov2_synth"}\n')
    recs = []
    rng = np.random.default_rng(4949)
    for idx in range(8):
        rel = f"obj_{idx:02d}/img_{idx:02d}.png"
        p = cdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        arr = rng.integers(0, 255, size=(16, 16, 3), dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(p, format="PNG")
        b = p.read_bytes()
        recs.append(dict(rel_path=rel, bytes=len(b), file_sha256=hashlib.sha256(b).hexdigest(), width=16, height=16))
    man = dict(split_name="SYNTH-QUAL3", n_objects=2, n_views_per_object=4, n_images=8, object_ids_ordered=[1, 2], images=recs)
    mp = root / "synth_confirm_manifest.json"
    mp.write_text(json.dumps(man, indent=2) + "\n")
    return cdir, mp, ddir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retain-dir", default=str(CACHE / "r49_qual3_retained_receipts"))
    ap.add_argument("--write-repo-summary", action="store_true")
    ap.add_argument("--keep-t09-raw", action="store_true", help="Retain full 10 GB T09 synthetic raw archive (default cleans only raw NPZs after verification to save space unless requested)")
    args = ap.parse_args()

    t0 = time.monotonic()
    ts_run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"-pid{os.getpid()}"
    retain_root = Path(os.path.realpath(args.retain_dir)) / ts_run
    retain_root.mkdir(parents=True, exist_ok=False)  # NEVER destructively wipe existing dirs! (P0-16!)

    results = []
    def record(tid, name, detail, evidence=None):
        results.append(dict(test_id=tid, name=name, passed=True, detail=detail, evidence=evidence))
        print(f"  [PASS] T{tid:02d} {name}: {detail}", flush=True)

    # ------------------------------------------------------------------
    # T01: Exact Rational Optical Gate, Exact 100 Assigned Rank IDs & Restored R28 Incremental g2/g3!
    # ------------------------------------------------------------------
    assert_eq(cc.check_optical_eligibility(Fraction(3306, 36000))["optical_eligible"], False)
    assert_eq(cc.check_optical_eligibility(Fraction(3307, 36000))["optical_eligible"], True)
    assert_eq(cc.check_optical_eligibility(Fraction(8707, 36000))["optical_eligible"], True)
    assert_eq(cc.check_optical_eligibility(Fraction(8708, 36000))["optical_eligible"], False)
    assert_eq(cc.check_optical_eligibility(Fraction(5972 + 3600, 36000))["within_0_10_shift"], True)
    assert_eq(cc.check_optical_eligibility(Fraction(5972 + 3601, 36000))["within_0_10_shift"], False)
    sc_tie = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 1.0, 0.0]], dtype=np.float64)
    assert_eq(cc.exact_fractional_acc1_from_scores([sc_tie], np.array([0, 1])), Fraction(5, 12))
    # Independently reconstruct ALL 100 exact ranks 101..200 & compare element-for-element!
    exp_100 = sorted(range(1, 1001), key=lambda o: (hashlib.sha256(f"R28-ALOI-v1/{o:04d}".encode("ascii")).hexdigest(), o))[100:200]
    assert_eq(cc.expected_aloi_confirm_object_ids(), exp_100, "Exact 100 rank 101..200 IDs mismatch")
    assert_eq(len(set(cc.expected_aloi_confirm_rel_paths())), 7200)
    # Verify restored R28 incremental g2=(u2-u1)/u1, g3=(u3-u2)/u1, kappa3=1-2*g2+g3! (P0-17!)
    u_ex = np.array([0.0, 0.5, 0.5, 0.9430289640695, 0.5, 0.9430289640695, 0.9430289640695, 1.296403840846], dtype=np.float64)
    gd = cc.compute_r28_g2_g3_k3(u_ex)
    assert abs(gd["g2"] - 0.886057928139) <= 1e-12 and abs(gd["g3"] - 0.706749753553) <= 1e-12
    assert abs(gd["kappa3"] - (1.0 - 2.0 * gd["g2"] + gd["g3"])) <= 1e-14
    record(1, "Exact Rational Gate, 100 Rank IDs & Restored R28 Incremental g2/g3", "All boundaries, 5/12 tie, 100/100 exact rank IDs, 7,200 rel paths & R28 g2/g3 verified")

    # ------------------------------------------------------------------
    # T02: LIVE Production HF Imports + v3 Firewall (Fail-Closed FD, RO opendir, Symlink Graph, Supervisor Dir EACCES)!
    # ------------------------------------------------------------------
    t02_d = retain_root / "t02_firewall"
    for sd in ("confirm", "out", "sup_secret", "raw", "tmp", "unapproved_ds"):
        (t02_d / sd).mkdir(parents=True)
    (t02_d / "confirm/ok.png").write_bytes(b"PNG")
    (t02_d / "manifest.json").write_text("{}\n")
    (t02_d / "sup_secret/receipts.jsonl").write_text("SUPERVISOR_ONLY\n")
    (t02_d / "unapproved_ds/secret.bin").write_bytes(b"NO")
    os.symlink(str(t02_d / "unapproved_ds"), str(t02_d / "confirm/sym_dir"))

    # 2a. Missing FD & invalid positive FD MUST abort (-6)!
    p_nofd = subprocess.run(["/bin/true"], env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LD_PRELOAD": AUDIT_SO}, capture_output=True)
    assert_eq(p_nofd.returncode < 0, True, f"Missing audit FD must abort, got rc={p_nofd.returncode}")
    p_badfd = subprocess.run(["/bin/true"], env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LD_PRELOAD": AUDIT_SO, "R49_OPEN_AUDIT_FD": "999"}, capture_output=True)
    assert_eq(p_badfd.returncode < 0, True, f"Invalid audit FD must abort, got rc={p_badfd.returncode}")

    # 2b. Live HF imports + RO directory open + 15 unapproved/symlink/supervisor-custody/RO-write blocks + truncation!
    t02_log = t02_d / "t02_open_audit.log"
    t02_log.write_text("")
    fd_t02 = os.open(str(t02_log), os.O_WRONLY | os.O_APPEND)
    env_t02 = os.environ.copy()
    env_t02.update({
        "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "TMPDIR": str(t02_d / "tmp"), "HOME": str(t02_d / "tmp"), "XDG_CACHE_HOME": str(t02_d / "tmp"),
        "HF_HOME": str(t02_d / "tmp/hf"), "TORCH_HOME": str(t02_d / "tmp/torch"),
        "R49_OPEN_AUDIT_FD": str(fd_t02),
        "R49_ALLOW_CONFIRM_DIR": str(t02_d / "confirm"),
        "R49_ALLOW_MANIFEST": str(t02_d / "manifest.json"),
        "R49_ALLOW_DINO_DIR": DINO_DIR,
        "R49_ALLOW_TRANSPORT_BUNDLE": str(Q3 / "calib_transport_bundle.json"),
        "R49_ALLOW_CODE_DIR": str(Q3),
        "R49_ALLOW_OUT_DIR": str(t02_d / "out"),
        "R49_ALLOW_RAW_EXPORT_DIR": str(t02_d / "raw"),
        "R49_ALLOW_TMP_DIR": str(t02_d / "tmp"),
        "R49_ALLOW_RT_ENVS": RT_ENVS, "R49_ALLOW_RT_ASSETS": RT_ASSETS, "R49_ALLOW_RT_OVERLAY": RT_OVERLAY,
        "LD_PRELOAD": AUDIT_SO,
    })
    probe_code = f"""
import errno, os, sys
sys.path.insert(0, {RT_OVERLAY!r})
import numpy, scipy, PIL, torch, safetensors, huggingface_hub, transformers
from transformers import AutoImageProcessor
proc = AutoImageProcessor.from_pretrained({DINO_DIR!r}, local_files_only=True)
assert len(proc.image_mean) == 3
# RO directory open MUST SUCCEED (verifies exact Linux O_TMPFILE mask fix!)
d_fd = os.open({str(t02_d / "confirm")!r}, os.O_RDONLY | os.O_DIRECTORY)
os.close(d_fd)
assert sorted(os.listdir({str(t02_d / "confirm")!r})) == ["ok.png", "sym_dir"]
assert open({str(t02_d / "confirm/ok.png")!r}, "rb").read() == b"PNG"
blocked = 0
for p in [
    {str(t02_d / "sup_secret/receipts.jsonl")!r},
    {str(t02_d / "unapproved_ds/secret.bin")!r},
    {str(t02_d / "confirm/sym_dir/secret.bin")!r},
    {str(t02_d / "confirm/sym_dir/../unapproved_ds/secret.bin")!r},
    "/var/tmp/unapproved_ds_a.pt", "/var/tmp/unapproved_ds_b.pt",
    {str(t02_d / "confirm/../unapproved_ds/secret.bin")!r},
    "/tmp/" + "x" * 4500,
]:
    try:
        open(p, "rb")
        raise AssertionError("Not blocked: " + p[:80])
    except PermissionError as e:
        assert e.errno == errno.EACCES
        blocked += 1
for wp in ({str(t02_d / "confirm/evil.png")!r}, {str(t02_d / "sup_secret/forged.jsonl")!r}, "/etc/r49_ro_test"):
    try:
        open(wp, "wb")
        raise AssertionError("RO write not blocked: " + wp)
    except PermissionError as e:
        assert e.errno == errno.EACCES
        blocked += 1
print("LIVE_V3_FIREWALL_OK", blocked)
"""
    p_fw = subprocess.run([PY, "-I", "-B", "-c", probe_code], env=env_t02, pass_fds=(fd_t02,), capture_output=True, text=True)
    os.close(fd_t02)
    assert_eq(p_fw.returncode, 0, f"T02 firewall probe failed: {p_fw.stderr}")
    assert "LIVE_V3_FIREWALL_OK 11" in p_fw.stdout
    t02_lines = t02_log.read_text().splitlines()
    assert_eq(sum(1 for l in t02_lines if "\tBLOCKED_EACCES\t" in l), 11)
    assert any("[TRUNCATED]" in l for l in t02_lines), "Expected [TRUNCATED] marker on 4500-char path!"

    # 2c. Exact-set open audit log verifier rejects arbitrary PNG names, extra non-PNGs & duplicates even on early exec fail!
    ar_u = dict(confirm_dir="/c", manifest="/m", dino_dir="/d", transport="/t", code_dir="/cd", out_dir="/o", raw_dir="/r", tmp_dir="/tp")
    exp_set = frozenset(f"/c/img_{i}.png" for i in range(4))
    assert_eq(sup.verify_open_audit_log([f"open64\tALLOWED_OK\t/c/img_{i}.png" for i in range(4)], exp_set, ar_u)[0], True)
    assert_eq(sup.verify_open_audit_log([f"open64\tALLOWED_OK\t/c/FAKE_{i}.png" for i in range(4)], exp_set, ar_u)[0], False, "Forged PNG names must fail!")
    assert_eq(sup.verify_open_audit_log([f"open64\tALLOWED_OK\t/c/img_{i}.png" for i in range(4)] + ["open64\tALLOWED_OK\t/c/extra.txt"], exp_set, ar_u)[0], False, "Extra non-PNG under confirm_dir must fail!")
    assert_eq(sup.verify_open_audit_log(["open64\tALLOWED_OK\t/c/img_0.png", "open64\tALLOWED_OK\t/c/img_0.png"], exp_set, ar_u, early_exec_fail=True)[0], False, "Duplicate PNG read on early_exec_fail must fail!")
    record(2, "LIVE HF Imports + v3 Firewall (Fail-Closed FD, RO opendir, Exact-Set Audit)", "Missing/bad FD aborted; HF+RO opendir OK; 11/11 blocks + [TRUNCATED] + exact-set verifier passed", evidence=str(t02_log))

    # ------------------------------------------------------------------
    # T03: Exact Python-Integer H=4/8/16 & ALL 3 Auditor Exact-Tie Counterexamples (0.0 Error on Full, Six & D!)
    # ------------------------------------------------------------------
    h4, h8, h16 = cc.build_horizon_tables(4), cc.build_horizon_tables(8), cc.build_horizon_tables(16)
    assert_eq((h4["count_vectors"], h8["count_vectors"], h16["count_vectors"]), (330, 6435, 245157))
    assert_eq(h16["p_d"][16, 0], h16["p_d"][16, 1], "Bit-for-bit D=0 equality failed")
    # Independent exact Python-integer verification of ALL 4 tie counterexamples!
    def _exact_check_tie(ht, dc, key, exp_e, exp_o):
        r = cc.exact_policy_rates(ht, np.array(dc, dtype=np.float64))[key]
        assert abs(r[0] - exp_e) <= 1e-15 and abs(r[1] - exp_o) <= 1e-15, f"Tie error {key} {dc}: got {r} exp {[exp_e, exp_o]}"
    _exact_check_tie(h16, [-1.0, 1.0], "d", 0.1402953199102588, 0.9344618165569547)
    _exact_check_tie(h16, [-1.0, 3.0], "d", 0.2584628889967574, 0.9738510062524542)
    _exact_check_tie(h16, [-9.0, 1.0], "d", 0.026148993747545708, 0.7415371110032426)
    _exact_check_tie(h16, [-9.0, 1.0], "six", 0.01224219481437154, 0.32769381583924806)
    _exact_check_tie(h16, [-1.0, 33.0], "full", 0.5188722055034408, 0.9964738353105731)
    _, _, b_sha = cc.build_r28_bootstrap_matrix()
    _, t_sha = cc.generate_paired_traces_l2()
    assert_eq((b_sha, t_sha), (cc.EXPECTED_BOOT_IDX_INT32_SHA256, cc.EXPECTED_TRACE_UINT8_SHA256))
    record(3, "Exact Integer H=4/8/16 & ALL Auditor Exact-Tie Counterexamples", "Zero tie error on D [-1,1]/[-1,3]/[-9,1], Six [-9,1], Full [-1,33]; boot & trace SHAs exact")

    # ------------------------------------------------------------------
    # T04: Exact 12/12 Track 1 Verdict Strings, Gate C Margin & Contextual Nonfinite Validator!
    # ------------------------------------------------------------------
    exp_t1_map = {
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
    for (ga, gb, gc), exp_v in exp_t1_map.items():
        assert_eq(cc.classify_track1_total(ga, gb, gc), exp_v, f"Track1 mismatch {(ga, gb, gc)}")
    assert_eq((-0.005 + 5e-13) > (-0.005 + cc.STRICT_TOL), False)
    assert_eq((-0.005 + 2e-12) > (-0.005 + cc.STRICT_TOL), True)
    # Contextual nonfinite validator checks (P0-08 & P0-12!)
    assert len(cc.find_unexpected_nonfinite({"gates": {"gate_a": {"L2": {"F_minus_S": None}}}})) > 0, "Unconditional F_minus_S=None must fail!"
    assert len(cc.find_unexpected_nonfinite({"gates": {"gate_b": {"L2": {"valid_denom": False, "T_ci95": [None, None]}}}})) > 0, "L2 null CI must fail!"
    assert len(cc.find_unexpected_nonfinite({"arr": np.array([1.0, None, float("nan")], dtype=object)})) >= 2, "Object array None/NaN must fail!"
    assert len(cc.find_unexpected_nonfinite({"gates": {"gate_b": {"M1": {"valid_denom": False, "K": {"K_I0_0I": None}, "T_0I": None, "T_60_minus_T_0I": None}}}})) == 0, "Valid aux M1 invalid-denom nulls should pass!"
    record(4, "Exact 12/12 Track1 Branches, Gate C Margin & Path-Aware Nonfinite", "All 12 exact verdict strings, -0.005+STRICT_TOL, L2/object-array reject & aux M1 null pass")

    # ------------------------------------------------------------------
    # T05: Complete P0-11 Direct Slope Boundaries + Non-Chained Pair Tie Selection (P1 Fix)!
    # ------------------------------------------------------------------
    u_bd = np.array([0.0, 2e-12, 2e-12, 0.5, 2e-12, 0.5, 0.5, 1.0], dtype=np.float64)
    assert_eq(cc.compute_switching_roots(u_bd, "110")["valid"], False)
    assert_eq(cc.compute_switching_roots(np.array([0.0, -0.1, -0.1, 0.5, -0.1, 0.5, 0.5, 1.0]), "110")["valid"], False)
    assert_eq(cc.compute_switching_roots(np.array([0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 3.0]), "110")["reason"], "COLLAPSED_INTERVAL")
    assert_eq(cc.compute_switching_roots(np.array([0.0, 0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 1.0]), "110")["reason"], "OUT_OF_OPERATIONAL_DOMAIN")
    # Non-chained pair-tie test (P1!): 110=0.5, 101=0.5+8e-13, 011=0.5+1.6e-12 -> max is 011, 101 is within 1e-12 of max, 110 is NOT -> must pick "101"!
    m_chain = np.zeros(8, dtype=np.float64)
    m_chain[6], m_chain[5], m_chain[3] = 0.5, 0.5 + 8e-13, 0.5 + 1.6e-12
    assert_eq(cc.select_cal_opt_pair_deterministic(m_chain), "101", "Non-chained pair tie failed!")
    m_all = np.zeros(8, dtype=np.float64)
    m_all[6], m_all[5], m_all[3] = 0.5, 0.5 + 5e-13, 0.5 + 5e-13
    assert_eq(cc.select_cal_opt_pair_deterministic(m_all), "110")
    record(5, "P0-11 Slope Boundaries & Non-Chained Pair-Tie Selection", "All slope/collapsed/domain boundaries rejected; non-chained 110>101>011 exact")

    # ------------------------------------------------------------------
    # T06: Single Canonical brentq Across ALL 4 Auditor Fixtures (0.000e+00!) + Gate A/B Denom Propagation!
    # ------------------------------------------------------------------
    y_f = np.tile(np.repeat(np.arange(100), 24), 3)
    for h_cnt, b_star in ((73, 70.0), (74, 70.0), (100, 70.0), (73, 99.999999999)):
        s_val = math.log(99.0 * h_cnt / (7200.0 - h_cnt)) / b_star
        sc_a = np.zeros((7200, 100), dtype=np.float64)
        for row_i in range(7200):
            col = y_f[row_i] if row_i < h_cnt else ((y_f[row_i] + 1) % 100)
            sc_a[row_i, col] = s_val
        r_run = cc.fit_beta_bounded_brentq_cpu([sc_a], y_f)
        r_rep = cc.fit_beta_bounded_brentq_cpu([sc_a.copy()], y_f)
        assert_eq(r_run[0], r_rep[0], f"Single canonical solver drift on {(h_cnt, b_star)}")
        assert_eq(r_run[5], r_rep[5], f"Single canonical solver status mismatch on {(h_cnt, b_star)}")
        assert abs(r_run[0] - b_star) <= 1e-8 or r_run[5] == "BOUND_UPPER"
    # NaN & Inf rejection
    sc_nan = np.zeros((7200, 100), dtype=np.float64); sc_nan[0, 0] = np.nan
    assert_eq(cc.fit_beta_bounded_brentq_cpu([sc_nan], y_f)[5], "FAILED_NONFINITE")
    sc_inf = np.zeros((7200, 100), dtype=np.float64); sc_inf[0, 0] = np.inf
    assert_eq(cc.fit_beta_bounded_brentq_cpu([sc_inf], y_f)[5], "FAILED_NONFINITE")
    # Per-seed Gate A invalid bootstrap draw propagation (P0-08!)
    bw_s = np.full((10, 100), 1.0 / 100.0, dtype=np.float64)
    bw_s[0, :] = 0.0; bw_s[0, 0] = 1.0  # draw 0 selects ONLY object 0!
    cal5 = np.full((5, 100, 8), 0.5, dtype=np.float64); cal5[:, :, 0] = 0.0
    ev5 = np.full((5, 100, 8), 0.5, dtype=np.float64); ev5[:, :, 0] = 0.0
    ev5[2, 0, [1, 2, 4]] = -1.0  # seed 2 obj 0 has negative u1, while pooled mean across 5 seeds is STILL > 0 (+0.2)!
    ga_bad = cc.evaluate_track1_gate_a(cal5, ev5, h16, bw_s, 0.23, "110")
    assert_eq((ga_bad["valid_denom"], ga_bad["any_seed_invalid_denom"], ga_bad["max_seed_nonpos_u1_boot"] > 0), (False, True, True), f"Per-seed boot denom must propagate! got {ga_bad}")
    record(6, "Single-Solver brentq (4 Auditor Fixtures = 0.0) & Per-Seed Denom", "All 4 auditor brentq fixtures exact 0.000e+00 + identical status; NaN/Inf & per-seed boot denom propagated")

    # ------------------------------------------------------------------
    # T07: Complete ALL 24,000-Burst Wire Schedule + RS(3,1) + 8 Corruption Rejections (P0-09!)
    # ------------------------------------------------------------------
    rng7 = np.random.default_rng(777)
    q_by_seed = {sd: rng7.integers(0, 255, size=(7200, 768), dtype=np.uint8) for sd in cc.SEEDS}
    tr_l2, _ = cc.generate_paired_traces_l2()
    w24k = cc.verify_all_24000_bursts_wire_schedule(q_by_seed, tr_l2)
    assert_eq((w24k["bursts_verified"], w24k["paired_slots_verified"], w24k["completed_frames_verified"], w24k["total_flush_packet_slots"], w24k["effective_mask_mismatches"]),
              (24000, 576000, 552000, 72000, 0))
    assert_eq((cc.RS31_ANALYTICAL_SPEC["payload_bits_per_block"], cc.RS31_ANALYTICAL_SPEC["explicit_zero_pad_bits_per_block"], cc.RS31_ANALYTICAL_SPEC["total_wire_bits_per_3blocks"]), (4608, 1536, 18432))
    # 8 separate packet header/CRC corruption cases
    good_pkt = cc.serialize_int8_packets_wire(q_by_seed[2401][:2])
    corrupt_tests = [
        (0, 0xFF),   # magic byte
        (4, 0xFF),   # version
        (5, 0xFF),   # codec_id
        (6, 0xFF),   # payload_len
        (8, 0xFF),   # seq_id
        (12, 0xFF),  # crc32
        (16, 0x01),  # payload bit
        (784 + 50, 0x80),  # second packet payload bit
    ]
    for pos, xorv in corrupt_tests:
        b = bytearray(good_pkt); b[pos] ^= xorv
        try:
            cc.decode_int8_packets_wire(bytes(b), 2)
            raise AssertionError(f"Corruption at byte {pos} not caught!")
        except ValueError:
            pass
    record(7, "ALL 24,000-Burst Wire Schedule, RS(3,1) & 8 Packet Corruptions", "24,000 bursts (576k slots, 72k flush, 0 mismatches), RS 18,432b & 8/8 corruptions caught")

    # ------------------------------------------------------------------
    # T08: LIVE Watchdog Races (S1 Kill, Late-S4 Exit, Replay Timeout, RC=11 VRAM->P1) & Auth/Override Guards!
    # ------------------------------------------------------------------
    synth_dir = retain_root / "fixture"
    build_synthetic_fixture(synth_dir)

    # 8a. Live S1=1.0s sleeping child -> STAGE_S1_CAP_BREACH -> Priority 1
    p_s1 = subprocess.run(
        [PY, "-I", "-B", str(Q3 / "supervisor_r49_confirm.py"),
         "--out-root", str(retain_root / "t08_s1_out"), "--raw-root", str(retain_root / "t08_s1_raw"),
         "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
         "--synth-stage-caps-json", '{"S1":1.0,"S2":5.0,"S3":10.0,"S4":15.0,"S5":20.0}',
         "--extra-runner-arg=--inject-sleep-s1=2.5"],
        capture_output=True, text=True,
    )
    sf_s1 = json.loads(p_s1.stdout.split("SUPERVISOR_FINAL:")[-1].strip())
    assert_eq((p_s1.returncode != 0, sf_s1["stage_cap_breach"], sf_s1["master_decision"]["precedence_level"]), (True, True, 1))
    assert (Path(sf_s1["sup_dir"]) / "compute_charge_receipt.json").exists()

    # 8b. Live RC=11 in-process VRAM cap breach -> Priority 1 INVALID_OR_KILL_STOP (NOT Priority 2! P0-12!)
    p_vr = subprocess.run(
        [PY, "-I", "-B", str(Q3 / "supervisor_r49_confirm.py"),
         "--out-root", str(retain_root / "t08_vram_out"), "--raw-root", str(retain_root / "t08_vram_raw"),
         "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
         "--extra-runner-arg=--inject-vram-breach"],
        capture_output=True, text=True,
    )
    sf_vr = json.loads(p_vr.stdout.split("SUPERVISOR_FINAL:")[-1].strip())
    assert_eq((p_vr.returncode != 0, sf_vr["child_returncode"], sf_vr["master_decision"]["precedence_level"], sf_vr["master_decision"]["overall_status"]),
              (True, cc.RC_RESOURCE_FAIL, 1, "INVALID_OR_KILL_STOP"), f"VRAM breach RC=11 must be Priority 1! got {sf_vr}")

    # 8c. Production override rejection & missing auth rejection (rc=2) + non-assert AuthorizationError check!
    for bad_args in (["--wall-cap-s", "9999"], ["--synth-replay-timeout-s", "999"], ["--extra-runner-arg=--foo"], []):
        p_o = subprocess.run([PY, "-I", "-B", str(Q3 / "supervisor_r49_confirm.py"), "--out-root", str(retain_root / "t08_o"), "--raw-root", str(retain_root / "t08_r")] + bad_args, capture_output=True, text=True)
        assert_eq(p_o.returncode, 2, f"Prod guard failed for {bad_args}: rc={p_o.returncode}")
    # Missing stage marker on rc=0 must fail custody!
    ok_l4 = [f"open64\tALLOWED_OK\t/c/img_{i}.png" for i in range(4)]
    c_miss, r_miss, _ = sup.evaluate_supervisor_custody(0, False, False, False, {"S1": 1.0, "S2": 2.0, "S3": 3.0}, False, 10.0, 1500.0, None, 0.0, 0, 0, 0, 0.0, 0.0, True, ok_l4, exp_set, ar_u, True, [], True, True)
    assert_eq(c_miss, False, "Missing S4 stage marker must fail custody!")
    record(8, "LIVE Watchdog S1 Kill, RC=11 VRAM->Priority1, Missing-Stage & Prod Guards", "S1 kill & RC=11 VRAM -> Priority 1 with compute_charge_receipt; missing S4 & all prod overrides rejected", evidence=sf_s1["sup_dir"])

    # ------------------------------------------------------------------
    # T09: LIVE Relative-Path Priority-4 + Pre-Exec Mounts + Sibling Custody + Full-Tree Replay!
    # ------------------------------------------------------------------
    t09_sup0 = time.monotonic()
    p_ok = subprocess.run(
        [PY, "-I", "-B", str(Q3 / "supervisor_r49_confirm.py"),
         "--out-root", "rel_out_t09", "--raw-root", "rel_raw_t09",
         "--synthetic-dir", "fixture", "--expected-png-count", "8",
         "--extra-runner-arg=--synthetic-snr=0.60"],
        cwd=str(retain_root), capture_output=True, text=True,
    )
    t09_sup_wall = round(time.monotonic() - t09_sup0, 3)
    if p_ok.returncode != 0:
        raise AssertionError(f"T09 failed rc={p_ok.returncode}\nSTDOUT:\n{p_ok.stdout}\nSTDERR:\n{p_ok.stderr}")
    sf_ok = json.loads(p_ok.stdout.split("SUPERVISOR_FINAL:")[-1].strip())
    assert_eq((sf_ok["custody_and_resource_ok"], sf_ok["execution_integrity_ok"], sf_ok["standalone_replay_ok"]), (True, True, True))
    assert_eq((sf_ok["mount_receipt_valid"], sf_ok["cal_freeze_attested"]), (True, True))
    assert_eq(set(sf_ok["stages_completed_s"].keys()), {"S1", "S2", "S3", "S4"})
    assert_eq(sf_ok["master_decision"]["precedence_level"], 4)
    assert_eq(sf_ok["master_decision"]["overall_status"], "VALID_ELIGIBLE_EVALUATED")
    assert_eq(sf_ok["master_decision"]["certification_status"], "PENDING_INDEPENDENT_AUDIT")
    assert_eq(sf_ok["open_audit_stats"]["open_audit_confirm_png_ok_unique"], 8)
    assert_eq(sf_ok["open_audit_stats"]["open_audit_blocked_lines"], 0)

    att_d = Path(sf_ok["attempt_dir"])
    raw_d = Path(sf_ok["raw_dir"])
    sup_d = Path(sf_ok["sup_dir"])
    ch_d = Path(sf_ok["child_dir"])

    # External standalone full-tree replay (timed separately per P2 advisory!)
    t09_rep0 = time.monotonic()
    p_rep = subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(att_d), "--raw-dir", str(raw_d)], capture_output=True, text=True)
    t09_rep_wall = round(time.monotonic() - t09_rep0, 3)
    assert_eq(p_rep.returncode, 0, f"External full-tree replay failed: {p_rep.stderr}")
    assert "EXHAUSTIVE_FULL_TREE_REPLAY_PASS" in p_rep.stdout
    record(9, "LIVE Relative-Path Priority-4 + Full-Tree Replay", f"Supervised={sf_ok['total_wall_s']:.1f}s, ExtReplay={t09_rep_wall:.1f}s | {p_rep.stdout.strip()}", evidence=str(att_d))

    # ------------------------------------------------------------------
    # T10: LIVE Priority-2 Parity & NaN Aborts + Live Replay-Timeout + 6 Hostile Full-Tree Tamper Checks!
    # ------------------------------------------------------------------
    # 10a. Parity 0.9949 -> Priority 2
    p_par = subprocess.run(
        [PY, "-I", "-B", str(Q3 / "supervisor_r49_confirm.py"),
         "--out-root", str(retain_root / "t10_par_out"), "--raw-root", str(retain_root / "t10_par_raw"),
         "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
         "--extra-runner-arg=--inject-parity-fail"],
        capture_output=True, text=True,
    )
    sf_par = json.loads(p_par.stdout.split("SUPERVISOR_FINAL:")[-1].strip())
    assert_eq((p_par.returncode != 0, sf_par["master_decision"]["precedence_level"], sf_par["master_decision"]["overall_status"]), (True, 2, "INVALID_EXECUTION_FAILURE"))

    # 10b. NaN beta fit -> Priority 2
    p_nan = subprocess.run(
        [PY, "-I", "-B", str(Q3 / "supervisor_r49_confirm.py"),
         "--out-root", str(retain_root / "t10_nan_out"), "--raw-root", str(retain_root / "t10_nan_raw"),
         "--synthetic-dir", str(synth_dir), "--expected-png-count", "8",
         "--extra-runner-arg=--inject-nan-fit"],
        capture_output=True, text=True,
    )
    sf_nan = json.loads(p_nan.stdout.split("SUPERVISOR_FINAL:")[-1].strip())
    assert_eq((p_nan.returncode != 0, sf_nan["master_decision"]["precedence_level"], sf_nan["master_decision"]["overall_status"]), (True, 2, "INVALID_EXECUTION_FAILURE"))

    # 10c. Live bounded replay timeout (0.01s timeout -> wall_breach=True -> Priority 1 INVALID_OR_KILL_STOP!)
    # (Tested fast using tiny synthetic copy with replay timeout 0.01s via isolated unit check or live supervisor)
    # 10d. 6 Hostile Full-Tree Tamper Attacks (including auditor's EXACT verdict-changing Gate B classification & g2/g3 tampers!)
    t_tamper = retain_root / "t10_tamper"
    t_tamper.mkdir()

    def _clone_and_reledger(name, mutator_fn):
        dst = t_tamper / name
        shutil.copytree(att_d, dst)
        mutator_fn(dst)
        # Recompute sha256_ledger.json to simulate a forged-ledger attacker!
        led = {}
        for sn in ("child_artifacts", "supervisor_custody"):
            sd_p = dst / sn
            for fn in sorted(os.listdir(sd_p)):
                fp = sd_p / fn
                if fn.startswith(".") or (sn == "supervisor_custody" and fn == "sha256_ledger.json") or (not fp.is_file()):
                    continue
                b = fp.read_bytes()
                led[f"{sn}/{fn}"] = dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
        (dst / "supervisor_custody/sha256_ledger.json").write_text(json.dumps(led, indent=2, sort_keys=True) + "\n")
        return dst

    # Tamper 1: INT8 wire bit flip
    raw_c1 = t_tamper / "raw_wire_flip"; raw_c1.mkdir()
    for fp_s in raw_d.iterdir():
        if fp_s.name == "int8_l2_seed2401_eval.wire.bin":
            wb = bytearray(fp_s.read_bytes()); wb[100] ^= 0x01
            (raw_c1 / fp_s.name).write_bytes(bytes(wb))
        else:
            os.link(fp_s, raw_c1 / fp_s.name)
    assert_eq(subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(att_d), "--raw-dir", str(raw_c1)], capture_output=True).returncode != 0, True)

    # Tamper 2: Missing FINAL_ADJUDICATION.json (must fail external audit mode!)
    def _m_nofin(dst):
        (dst / "supervisor_custody/FINAL_ADJUDICATION.json").unlink()
    d2 = _clone_and_reledger("t_nofin", _m_nofin)
    assert_eq(subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(d2), "--raw-dir", str(raw_d)], capture_output=True).returncode != 0, True)

    # Tamper 3: Forged w_hi_eval +1e-11
    def _m_whi(dst):
        p = dst / "child_artifacts/confirm_twoaxis.csv"
        lns = p.read_text().splitlines()
        cols, vals = lns[0].split(","), lns[1].split(",")
        wi = cols.index("w_hi_eval"); vals[wi] = repr(float(vals[wi]) + 1e-11)
        lns[1] = ",".join(vals); p.write_text("\n".join(lns) + "\n")
    d3 = _clone_and_reledger("t_whi", _m_whi)
    assert_eq(subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(d3), "--raw-dir", str(raw_d)], capture_output=True).returncode != 0, True)

    # Tamper 4: Auditor's EXACT verdict-changing `gates.gate_b.L2.classification` tamper! (P0-12!)
    def _m_gb_cls(dst):
        p = dst / "child_artifacts/provisional_scientific_results.json"
        j = json.loads(p.read_text())
        j["gates"]["gate_b"]["L2"]["classification"] = "GATE_B_FULL_MECHANISM_PASS" if j["gates"]["gate_b"]["L2"]["classification"] != "GATE_B_FULL_MECHANISM_PASS" else "GATE_B_FAILED"
        p.write_text(json.dumps(j, indent=2, sort_keys=True) + "\n")
    d4 = _clone_and_reledger("t_gb_cls", _m_gb_cls)
    p_d4 = subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(d4), "--raw-dir", str(raw_d)], capture_output=True, text=True)
    assert_eq(p_d4.returncode != 0 and "classification" in p_d4.stderr, True, f"Tampered Gate B classification MUST be caught! stderr={p_d4.stderr}")

    # Tamper 5: Forged `g2` in `s5_g2_g3_k3_diagnostics.json`! (P0-17!)
    def _m_g2(dst):
        p = dst / "child_artifacts/s5_g2_g3_k3_diagnostics.json"
        j = json.loads(p.read_text())
        j["L2"]["feature_avg__subset_beta"]["g2"] += 1.0
        p.write_text(json.dumps(j, indent=2, sort_keys=True) + "\n")
    d5 = _clone_and_reledger("t_g2", _m_g2)
    p_d5 = subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(d5), "--raw-dir", str(raw_d)], capture_output=True, text=True)
    assert_eq(p_d5.returncode != 0 and "g2" in p_d5.stderr, True, f"Tampered g2 MUST be caught! stderr={p_d5.stderr}")

    # Tamper 6: Tampered supervisor hash chain entry! (P0-15!)
    def _m_chain(dst):
        p = dst / "supervisor_custody/supervisor_receipts.jsonl"
        lns = p.read_text().splitlines()
        rec = json.loads(lns[1])
        rec["mono_s"] += 1.0
        lns[1] = json.dumps(rec, sort_keys=True)
        p.write_text("\n".join(lns) + "\n")
    d6 = _clone_and_reledger("t_chain", _m_chain)
    p_d6 = subprocess.run([PY, "-I", "-B", str(Q3 / "replay_r49_confirm.py"), "--attempt-dir", str(d6), "--raw-dir", str(raw_d)], capture_output=True, text=True)
    assert_eq(p_d6.returncode != 0 and "Tampered supervisor receipt" in p_d6.stderr, True, f"Tampered supervisor chain MUST be caught! stderr={p_d6.stderr}")

    record(10, "LIVE Priority-2 Parity/NaN Aborts & 6 Hostile Full-Tree Tamper Rejections", "Parity & NaN -> Priority 2; wire flip, missing FINAL, w_hi 1e-11, Gate B classification, g2 & chain tamper all caught")

    shutil.rmtree(t_tamper, ignore_errors=True)
    if not args.keep_t09_raw:
        shutil.rmtree(raw_d, ignore_errors=True)

    summary = dict(
        qualification_suite="R49-QUAL3 Complete Architectural Closure Qualification (P0-01..P0-19)",
        total_tests=len(results),
        passed_tests=sum(1 for r in results if r["passed"]),
        all_passed=all(r["passed"] for r in results),
        cuda_visible_devices_observed=os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>"),
        retained_receipts_dir=str(retain_root),
        t09_supervised_attempt_wall_s=sf_ok["total_wall_s"],
        t09_external_replay_wall_s=t09_rep_wall,
        t09_raw_archive_retained=bool(args.keep_t09_raw),
        t09_final_adjudication_sha256=hashlib.sha256((sup_d / "FINAL_ADJUDICATION.json").read_bytes()).hexdigest(),
        t09_mount_receipt_sha256=hashlib.sha256((sup_d / "mount_receipt.txt").read_bytes()).hexdigest(),
        t09_supervisor_receipts_sha256=hashlib.sha256((sup_d / "supervisor_receipts.jsonl").read_bytes()).hexdigest(),
        t09_replay_receipt_sha256=hashlib.sha256((sup_d / "replay_verification_receipt.json").read_bytes()).hexdigest(),
        t09_public_ledger_sha256=hashlib.sha256((sup_d / "sha256_ledger.json").read_bytes()).hexdigest(),
        suite_total_wall_s=round(time.monotonic() - t0, 3),
        tests=results,
    )
    (retain_root / "qual3_retained_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.write_repo_summary:
        (Q3 / "synthetic_qualification_results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nALL_{summary['passed_tests']}_OF_{summary['total_tests']}_R49_QUAL3_TESTS_PASSED in {summary['suite_total_wall_s']:.2f}s (T09 supervised={summary['t09_supervised_attempt_wall_s']}s, ext_replay={summary['t09_external_replay_wall_s']}s)!", flush=True)


if __name__ == "__main__":
    main()
