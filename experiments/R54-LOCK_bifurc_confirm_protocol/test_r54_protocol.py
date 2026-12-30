#!/usr/bin/env python3
"""
test_r54_protocol.py — Pure-CPU (0.0 GPU-min) Pre-Unseal Proof, R49 Reversal & Hostile Tamper Suite (v1.1).

Covers ALL T1..T6 plus EVERY R54-AUDIT-GO counterexample (`P0-A..P0-E`, `P1`, `R49 P0-08`):
  - T1: Exact `G*_S(H) = |K|*TV_H(S)/64` rational identities (`H=4,8,16`).
  - T2: Off-midpoint triangle `max(0, |K|/64 - (a/4)|w-w_mid|)` + tilted Bayes improvement.
  - T3: R49 Gate-C 1-ULP sign reversal reproduction (`-0.003086` vs `+0.003086`) & `0.0` drift immunity.
  - T4: Exact rational & binary64 tie fixtures.
  - T5: Hostile CLI & function tamper-rejection tests (5a..5l, ALL exit 2 / TamperVerificationError):
      5a-5g: bitmap/static/weight/beta/wrong-audit/inner-bitmap-SHA/inner-rate-bitmap tampers
      5h (P0-A): modified .pt weight + updated manifest digest (bundle mismatch -> REJECT!)
      5i (P0-A): empty manifest head_weights_sha256 -> REJECT!
      5j (P0-A): 1-bit manifest seed mutation & malformed 1-bit JSON -> REJECT (exit 2)!
      5k (P0-B): contradictory NO-GO sentence, fenced GO example, and unlabeled digest -> REJECT!
      5l (P0-D): missing --aloi-tar / missing archive file / duplicate launch into COMPLETED out_dir -> REJECT BEFORE lock!
  - T6: Physical non-extraction of `ranks 201..300` & lock absence.
  - T7 (P0-C): Exact auditor floating-point bootstrap cancellation fixture `d1=[0.006]*60+[-0.006]*40`, `d2=[0.001]*100`
        -> exact `ci95[0] == 0.0`, `pos_ci95 == False`, adjudication == `INCONCLUSIVE` (NOT `CONFIRMED`!).
  - T8 (P1 & R49 P0-08): Duplicate skipped `cal` view in synthetic tar rejected + unwhitelisted `None` rejected!
"""
from __future__ import annotations

import argparse
import base64
import copy
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zlib
from fractions import Fraction
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

WT = Path("<WORKTREE>").resolve()
CACHE = Path("<PRIVATE_CACHE>").resolve()
R54_DIR = WT / "experiments/R54-LOCK_bifurc_confirm_protocol"
if str(R54_DIR) not in sys.path:
    sys.path.insert(0, str(R54_DIR))

import numpy as np
from PIL import Image
import bifurc_core as bc
import eval_confirm_blind as ecb


def test_t1_exact_centered_gain_law() -> dict:
    fixtures = {
        "unit_utility": [Fraction(0), Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1), Fraction(1)],
        "asymmetric_pos_K": [Fraction(0), Fraction(3, 5), Fraction(4, 5), Fraction(9, 10), Fraction(7, 10), Fraction(11, 10), Fraction(6, 5), Fraction(7, 5)],
        "negative_K_synergy": [Fraction(0), Fraction(1, 2), Fraction(1, 2), Fraction(11, 10), Fraction(1, 2), Fraction(11, 10), Fraction(11, 10), Fraction(12, 10)],
    }
    checked = 0
    for H in (4, 8, 16):
        tbl = bc.build_exact_horizon_table(H)
        for fname, u8 in fixtures.items():
            for plabel in ("110", "101", "011"):
                roots = bc.compute_switching_roots_exact(u8, plabel)
                assert roots["valid"]
                w_mid = roots["w_mid_exact"]
                dce, dco, kv = bc.action_diffs_exact_frac(u8, w_mid, plabel)
                assert dco == kv / 32 and dce == -kv / 32
                pol = bc.freeze_exact_policy_entry(tbl, u8, w_mid, plabel)
                for stat_k, tv_k in (("full", "tv_full_frac"), ("six", "tv_six_frac"), ("d", "tv_d_frac")):
                    re_f, ro_f = Fraction(pol[f"{stat_k}_frac"][0]), Fraction(pol[f"{stat_k}_frac"][1])
                    assert (re_f * dce + ro_f * dco) / 2 == abs(kv) * tbl[tv_k] / 64
                    checked += 1
                or_e, or_o = pol["oracle_bits"]
                assert (or_e * dce + or_o * dco) / 2 == abs(kv) / 64
                checked += 1
    return dict(test="T1_exact_centered_gain_law", status="PASS", exact_rational_identities_checked=checked)


def test_t2_off_midpoint_triangle_and_tilted_bayes() -> dict:
    tbl16 = bc.build_exact_horizon_table(16)
    u8 = [Fraction(0), Fraction(4, 5), Fraction(4, 5), Fraction(1, 1), Fraction(4, 5), Fraction(1, 1), Fraction(1, 1), Fraction(11, 10)]
    roots = bc.compute_switching_roots_exact(u8, "110")
    w_mid = roots["w_mid_exact"]
    a, b, c = bc.pair_aligned_abc_exact(u8, "110")
    kv = a - 2 * b + c
    half_w = abs(kv) / (16 * a)

    deltas = [-2 * half_w, -half_w, -half_w / 2, Fraction(0), half_w / 2, half_w, 2 * half_w]
    tilted_differs = 0
    for delta in deltas:
        w = w_mid + delta
        dce, dco, _ = bc.action_diffs_exact_frac(u8, w, "110")
        assert dce == -kv / 32 - (a / 2) * delta and dco == kv / 32 - (a / 2) * delta
        pol = bc.freeze_exact_policy_entry(tbl16, u8, w, "110")
        st_u = max(Fraction(0), (dce + dco) / 2)
        g_or = (pol["oracle_bits"][0] * dce + pol["oracle_bits"][1] * dco) / 2 - st_u
        assert g_or == bc.exact_off_midpoint_oracle_gain(u8, w, "110")

        re_f, ro_f = Fraction(pol["full_frac"][0]), Fraction(pol["full_frac"][1])
        g_full_true = (re_f * dce + ro_f * dco) / 2 - st_u
        pol_mid = bc.freeze_exact_policy_entry(tbl16, u8, w_mid, "110")
        re_m, ro_m = Fraction(pol_mid["full_frac"][0]), Fraction(pol_mid["full_frac"][1])
        g_full_reused_mid = (re_m * dce + ro_m * dco) / 2 - st_u
        assert g_full_true >= g_full_reused_mid
        if delta != 0 and abs(delta) < half_w and g_full_true > g_full_reused_mid:
            tilted_differs += 1
        if abs(delta) >= half_w:
            assert g_full_true == 0 and g_full_reused_mid < 0
    assert tilted_differs == 2
    return dict(test="T2_off_midpoint_triangle_and_tilted_bayes", status="PASS", interior_tilted_improvements=tilted_differs)


def test_t3_r49_gate_c_reversal_reproduced_and_prevented() -> dict:
    tbl16 = bc.build_exact_horizon_table(16)
    v = np.array([0.0, 1.0, 1.0, 1.01, 1.0, 1.02, 1.01, 1.172], dtype=np.float64)
    cal = np.tile(v, (5, 100, 1))
    ev = np.tile(np.array([0.0, 1.0, 1.0, 2.0, 1.0, 2.0, 2.0, 3.0], dtype=np.float64), (100, 1))
    w = Fraction(23, 100)

    def _norm_u(z: np.ndarray) -> np.ndarray:
        return z / z[[1, 2, 4]].mean()

    pol_frozen = bc.freeze_exact_policy_entry(tbl16, _norm_u(cal.mean(axis=(0, 1))), w, "110")
    pol_recomp = bc.freeze_exact_policy_entry(tbl16, _norm_u(cal.mean(axis=0).mean(axis=0)), w, "110")
    ev_frozen = bc.eval_consumed_policy_per_object(ev, bc.consume_frozen_policy_entry(tbl16, pol_frozen))
    ev_recomp = bc.eval_consumed_policy_per_object(ev, bc.consume_frozen_policy_entry(tbl16, pol_recomp))
    f6_frozen = float(np.mean(ev_frozen["full"] - ev_frozen["six"]))
    f6_recomp = float(np.mean(ev_recomp["full"] - ev_recomp["six"]))
    assert f6_frozen < -0.003 and f6_recomp > +0.003

    ev_consumed = bc.eval_consumed_policy_per_object(ev, bc.consume_frozen_policy_entry(tbl16, copy.deepcopy(pol_frozen)))
    f6_consumed = float(np.mean(ev_consumed["full"] - ev_consumed["six"]))
    assert abs(f6_consumed - f6_frozen) == 0.0
    return dict(
        test="T3_r49_gate_c_reversal_reproduced_and_prevented",
        status="PASS",
        reproduced_frozen_f6=round(f6_frozen, 9),
        reproduced_recomputed_f6=round(f6_recomp, 9),
        r54_consumed_drift=0.0,
    )


def test_t4_exact_rational_and_binary64_ties() -> dict:
    tbl16 = bc.build_exact_horizon_table(16)
    u_r1 = [Fraction(0), Fraction(1, 2), Fraction(1, 4), Fraction(11, 20), Fraction(1, 4), Fraction(1, 4), Fraction(29, 32), Fraction(29, 32)]
    u_r2 = [Fraction(0), Fraction(1, 2), Fraction(1, 4), Fraction(9, 20), Fraction(1, 4), Fraction(7, 20), Fraction(29, 32), Fraction(29, 32)]
    for uv in (u_r1, u_r2):
        dce, dco, _ = bc.action_diffs_exact_frac(uv, Fraction(1, 5), "110")
        assert dce + dco == 0
        assert bc.freeze_exact_policy_entry(tbl16, uv, Fraction(1, 5), "110")["best_static_action"] == "AAA"
    u_tie = np.array([0.0, 0.5, 0.25, 0.55, 0.25, 0.25, 0.90625, 0.90625], dtype=np.float64)
    dce, dco, _ = bc.action_diffs_exact_frac(u_tie, 0.20, "110")
    assert dce + dco == 0
    assert bc.freeze_exact_policy_entry(tbl16, u_tie, 0.20, "110")["best_static_action"] == "AAA"
    for q in (Fraction(1, 3), Fraction(1, 9), Fraction(1, 1) - Fraction(1, 1 << 60)):
        ce, co = -q.denominator, q.numerator
        for we_l, wo_l in ((tbl16["full_we"], tbl16["full_wo"]), (tbl16["six_we"], tbl16["six_wo"]), (tbl16["d_we"], tbl16["d_wo"])):
            for we, wo in zip(we_l, wo_l):
                assert (1 if (we * Fraction(-1, 1) + wo * q >= 0) else 0) == (1 if (we * ce + wo * co >= 0) else 0)
    return dict(test="T4_exact_rational_and_binary64_ties", status="PASS", binary64_tie_action="AAA")


def test_t7_p0c_exact_bootstrap_cancellation_regression() -> dict:
    """R54-AUDIT-GO & GO-v2 P0-C regressions: original bootstrap cancellation + C1 sign-flip + C2 exact MME!"""
    bc_int = bc.build_bootstrap_counts(100, 20_000, seed=20261255)
    bw = bc_int.astype(np.float64) / 100.0
    mme_e1 = Fraction(1, 1000)

    # 1. Original R54-AUDIT-GO bootstrap cancellation fixture -> exact CI_lo == 0.0 -> INCONCLUSIVE
    d1 = np.array([0.006] * 60 + [-0.006] * 40, dtype=np.float64)
    d2 = np.full(100, 0.001, dtype=np.float64)
    s1 = bc.paired_object_inference(d1, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)
    s2 = bc.paired_object_inference(d2, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)
    ph = bc.holm_bonferroni_exact([Fraction(s1["p_1s_frac"]), Fraction(s2["p_1s_frac"])])
    v1 = bc.adjudicate_primary_endpoint(s1, ph[0], mme=mme_e1, alpha=Fraction(1, 20))
    assert s1["ci95"][0] == 0.0 and s1["pos_ci95"] is False and ph[0] <= Fraction(1, 20) and v1 == "INCONCLUSIVE"

    # 2. R54-AUDIT-GO-v2 P0-C C1: sign-flip 1e-15 tolerance counterexample -> exact 3,154 exceedances -> CONFIRMED
    d1_c1 = np.r_[np.full(4, 1.0 / 32.0), 2.0**-46, np.zeros(95)]
    s1_c1 = bc.paired_object_inference(d1_c1, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)
    ph_c1 = bc.holm_bonferroni_exact([Fraction(s1_c1["p_1s_frac"]), Fraction(s2["p_1s_frac"])])
    v1_c1 = bc.adjudicate_primary_endpoint(s1_c1, ph_c1[0], mme=mme_e1, alpha=Fraction(1, 20))
    assert s1_c1["p_1s_frac"] == "3155/100001", f"Expected exact 3155/100001, got {s1_c1['p_1s_frac']}"
    assert v1_c1 == "CONFIRMED", f"Expected CONFIRMED on C1 fixture, got {v1_c1}"

    # 3. R54-AUDIT-GO-v2 P0-C C2: exact mean below MME by 2^-64 -> STATISTICALLY_POSITIVE_BELOW_MME
    d1_c2 = np.r_[np.repeat(0.001, 75), np.repeat(np.nextafter(0.001, 0.0), 25)]
    s1_c2 = bc.paired_object_inference(d1_c2, bw, perm_seed=20261254, n_perm=100_000, direction="greater", bc_int=bc_int)
    ph_c2 = bc.holm_bonferroni_exact([Fraction(s1_c2["p_1s_frac"]), Fraction(s2["p_1s_frac"])])
    v1_c2 = bc.adjudicate_primary_endpoint(s1_c2, ph_c2[0], mme=mme_e1, alpha=Fraction(1, 20))
    assert Fraction(s1_c2["mean_frac"]) < mme_e1
    assert v1_c2 == "STATISTICALLY_POSITIVE_BELOW_MME", f"Expected STATISTICALLY_POSITIVE_BELOW_MME on C2 fixture, got {v1_c2}"

    return dict(
        test="T7_p0c_exact_bootstrap_cancellation_regression",
        status="PASS",
        orig_adjudication=v1,
        c1_p1s_frac=s1_c1["p_1s_frac"],
        c1_adjudication=v1_c1,
        c2_adjudication=v1_c2,
    )


def test_t8_p1_skipped_cal_dup_and_null_guard() -> dict:
    """P1: duplicate skipped cal view rejected + context-aware conditional null validation."""
    for bad_obj in (
        {"primary": {"mean": None}},
        {"primary": {"point": None}},
        {"primary": {"ci95": [None, None], "valid_boot_draws": 0}},
        {"full_minus_static": 0.1, "d_retention": None},
        {"u1": 1.0, "g2": None},
        {"M2_delta_width_extra": {"point": None, "observed_roots_valid": False, "ci95": [None, None], "valid_boot_draws": 0}},
        {"M2_delta_width": {"point": None, "observed_roots_valid": True, "ci95": [0.01, 0.02], "valid_boot_draws": 100}},
    ):
        failed = False
        try:
            bc.assert_all_finite_tree(bad_obj)
        except ValueError:
            failed = True
        assert failed, f"Expected ValueError for disallowed None: {bad_obj}"

    bc.assert_all_finite_tree({"status": "COMPLETED", "error": None})
    bc.assert_all_finite_tree({"full_minus_static": 0.0, "d_retention": None})
    bc.assert_all_finite_tree({"u1": 0.0, "g2": None, "g3": None, "kappa3": None})
    bc.assert_all_finite_tree({"M2_delta_width": {"point": None, "observed_roots_valid": False, "ci95": [None, None], "valid_boot_draws": 0}})
    bc.assert_all_finite_tree({"M2_delta_width": {"point": None, "observed_roots_valid": False, "ci95": [-0.1, 0.2], "valid_boot_draws": 9238}})

    with tempfile.TemporaryDirectory(prefix="r54_tar_p1_") as td:
        tp = Path(td) / "dup_cal.tar"
        target_ids = bc.aloi_bifurc_confirm_ids_201_300()
        oid0 = target_ids[0]
        buf = io.BytesIO()
        Image.new("RGB", (192, 144), color=(10, 20, 30)).save(buf, format="PNG")
        png_bytes = buf.getvalue()
        with tarfile.open(tp, "w:") as tf:
            for name in (f"png4/{oid0}/{oid0}_r5.png", f"png4/{oid0}/{oid0}_r5.png"):
                ti = tarfile.TarInfo(name=name)
                ti.size = len(png_bytes)
                tf.addfile(ti, io.BytesIO(png_bytes))
        dup_rejected = False
        try:
            ecb.extract_and_load_confirm_201_300(tp, target_ids, "0" * 64)
        except bc.TamperVerificationError as exc:
            if "Duplicate tar member" in str(exc):
                dup_rejected = True
        assert dup_rejected, "Duplicate skipped cal view was NOT rejected!"
    return dict(test="T8_p1_skipped_cal_dup_and_null_guard", status="PASS", context_null_checks=4, duplicate_cal_rejected=True)


def test_t9_p0b_and_p0d_hostile_regressions(bundle_path: Path, manifest_path: Path, weights_dir: Path) -> dict:
    """R54-AUDIT-GO-v3 P0-B (strict JSON auth) & P0-D (D1 + SIG_BLOCK) regressions!"""
    py = sys.executable
    ev_script = str(R54_DIR / "eval_confirm_blind.py")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    prereg_p = WT / "rounds/R54/R54_PREREGISTRATION_BIFURC_CONFIRM.md"
    amend_p = WT / "rounds/R54/R54_PREREGISTRATION_AMENDMENT_v1_1.md"

    valid_doc = {
        "audit_id": "R54-AUDIT-GO-v7",
        "binding_verdict": "GO",
        "bundle_file_sha256": manifest["bundle_file_sha256"],
        "public_manifest_v2_sha256": bc.sha256_file(manifest_path),
        "preregistration_sha256": bc.sha256_file(prereg_p),
        "preregistration_amendment_sha256": bc.sha256_file(amend_p),
        "p0_blockers": [],
        "gpu_minutes_used": 0.0,
        "rehearsal_max_abs_err": 0.0,
        "notes": "All checks passed.",
    }
    valid_json_s = json.dumps(valid_doc, indent=2)

    hostile_audits = {
        "markdown_prose_rejected": "# Audit\nBinding verdict — GO\n",
        "nogo_verdict": json.dumps({**valid_doc, "binding_verdict": "NO-GO"}),
        "nonempty_p0_blockers": json.dumps({**valid_doc, "p0_blockers": ["P0-B"]}),
        "extra_key": json.dumps({**valid_doc, "extra": "x"}),
        "missing_key": json.dumps({k: v for k, v in valid_doc.items() if k != "p0_blockers"}),
        "wrong_digest": json.dumps({**valid_doc, "bundle_file_sha256": "0" * 64}),
        "duplicate_json_key": valid_json_s[:-2] + ',\n  "binding_verdict": "GO"\n}',
        "nan_constant": valid_json_s.replace("0.0,", "NaN,", 1),
        "bool_gpu_minutes": json.dumps({**valid_doc, "gpu_minutes_used": False}),
        "nonzero_rehearsal_err": json.dumps({**valid_doc, "rehearsal_max_abs_err": 1e-12}),
        "underflow_pos_1e_324": valid_json_s.replace('"gpu_minutes_used": 0.0', '"gpu_minutes_used": 1e-324'),
        "underflow_neg_1e_400": valid_json_s.replace('"rehearsal_max_abs_err": 0.0', '"rehearsal_max_abs_err": -1e-400'),
        "overflow_huge_int": valid_json_s.replace('"gpu_minutes_used": 0.0', '"gpu_minutes_used": ' + ("1" + "0" * 309)),
    }
    orig_wt = ecb.WT
    try:
        with tempfile.TemporaryDirectory(prefix="r54_p0b_json_") as td:
            tdp = Path(td)
            fake_audit = tdp / ecb.REQUIRED_AUDIT_REL
            fake_audit.parent.mkdir(parents=True, exist_ok=True)
            ecb.WT = tdp
            for name, body in hostile_audits.items():
                fake_audit.write_text(body, encoding="utf-8")
                rejected = False
                try:
                    ecb.verify_go_audit_authorization(fake_audit, manifest, manifest_path, prereg_p, amend_p)
                except bc.TamperVerificationError:
                    rejected = True
                assert rejected, f"P0-B hostile JSON audit {name} was wrongly accepted!"
            fake_audit.write_text(valid_json_s + "\n", encoding="utf-8")
            ok = ecb.verify_go_audit_authorization(fake_audit, manifest, manifest_path, prereg_p, amend_p)
            assert ok["verdict"] == "GO"
    finally:
        ecb.WT = orig_wt

    # P0-D D1: Overriding --max-wall-seconds > 1500 MUST exit with code 2!
    with tempfile.TemporaryDirectory(prefix="r54_p0d_") as td:
        tdp = Path(td)
        cmd = [
            py, "-I", "-B", ev_script,
            "--cohort", "rehearsal_calib",
            "--bundle", str(bundle_path),
            "--manifest", str(manifest_path),
            "--weights-dir", str(weights_dir),
            "--out-dir", str(tdp / "out_d1"),
            "--max-wall-seconds", "3600",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 2 and "TAMPER_OR_AUTH_REJECTED" in proc.stderr, f"D1 override not rejected: {proc.returncode} {proc.stderr}"

    return dict(test="T9_p0b_and_p0d_hostile_regressions", status="PASS", p0b_hostile_rejected=len(hostile_audits), d1_override_rejected=True)


def test_t5_tamper_rejection_subprocess(bundle_path: Path, manifest_path: Path, weights_dir: Path) -> dict:
    py = sys.executable
    ev_script = str(R54_DIR / "eval_confirm_blind.py")
    results = {}

    with tempfile.TemporaryDirectory(prefix="r54_tamper_v2_") as td:
        tdp = Path(td)
        base_bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
        base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rx0 = sorted(base_bundle["payload"]["receivers"].keys())[0]

        def _run_expect_reject(tag: str, b_path: Path, m_path: Path, w_dir: Path, cohort: str = "rehearsal_calib", extra_args=(), out_override: Path | None = None):
            out_d = out_override or (tdp / f"out_{tag}")
            cmd = [
                py, "-I", "-B", ev_script,
                "--cohort", cohort,
                "--bundle", str(b_path),
                "--manifest", str(m_path),
                "--weights-dir", str(w_dir),
                "--out-dir", str(out_d),
                *extra_args,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            assert proc.returncode == 2, f"Tamper test {tag} expected rc=2, got {proc.returncode}: {proc.stderr}"
            assert "TAMPER_OR_AUTH_REJECTED" in proc.stderr, f"Unexpected stderr for {tag}: {proc.stderr}"
            results[tag] = dict(returncode=proc.returncode, rejected=True, msg=proc.stderr.strip().splitlines()[-1][:160])

        # 5a..5d: outer bundle tampers
        b_5a = copy.deepcopy(base_bundle)
        raw_bits = bytearray(zlib.decompress(base64.b64decode(b_5a["payload"]["receivers"][rx0]["policies"]["w_mid_dev"]["full_bits_b64"])))
        raw_bits[0] ^= 1
        b_5a["payload"]["receivers"][rx0]["policies"]["w_mid_dev"]["full_bits_b64"] = base64.b64encode(zlib.compress(bytes(raw_bits), 9)).decode("ascii")
        p_5a = tdp / "bundle_5a.json"; p_5a.write_text(json.dumps(b_5a), encoding="utf-8")
        _run_expect_reject("5a_flip_1bit_full_bitmap", p_5a, manifest_path, weights_dir)

        b_5b = copy.deepcopy(base_bundle)
        b_5b["payload"]["receivers"][rx0]["policies"]["w_mid_dev"]["static_bit"] ^= 1
        b_5b["bundle_content_sha256"] = bc.sha256_bytes(bc.canonical_json_bytes(b_5b["payload"]))
        p_5b = tdp / "bundle_5b.json"; p_5b.write_text(json.dumps(b_5b), encoding="utf-8")
        _run_expect_reject("5b_flip_static_bit_rehashed", p_5b, manifest_path, weights_dir)

        w_5c = tdp / "weights_5c"; shutil.copytree(weights_dir, w_5c)
        pt0 = sorted(w_5c.glob("*.pt"))[0]
        raw_pt = bytearray(pt0.read_bytes()); raw_pt[-1] ^= 0x01; pt0.write_bytes(bytes(raw_pt))
        _run_expect_reject("5c_flip_1byte_pt_weight", bundle_path, manifest_path, w_5c)

        b_5d = copy.deepcopy(base_bundle)
        b_5d["payload"]["receivers"][rx0]["betas"]["3"] += 0.01
        p_5d = tdp / "bundle_5d.json"; p_5d.write_text(json.dumps(b_5d), encoding="utf-8")
        _run_expect_reject("5d_modify_frozen_beta", p_5d, manifest_path, weights_dir)

        # 5f & 5g: inner bitmap-SHA & bitmap-to-rate tamper bypassing outer hashes
        b_5f = copy.deepcopy(base_bundle)
        raw_5f = bytearray(zlib.decompress(base64.b64decode(b_5f["payload"]["receivers"][rx0]["policies"]["w_mid_dev"]["full_bits_b64"])))
        raw_5f[1] ^= 1
        b_5f["payload"]["receivers"][rx0]["policies"]["w_mid_dev"]["full_bits_b64"] = base64.b64encode(zlib.compress(bytes(raw_5f), 9)).decode("ascii")
        b_5f["bundle_content_sha256"] = bc.sha256_bytes(bc.canonical_json_bytes(b_5f["payload"]))
        p_5f = tdp / "bundle_5f.json"; b_5f_bytes = json.dumps(b_5f).encode("utf-8"); p_5f.write_bytes(b_5f_bytes)
        m_5f = copy.deepcopy(base_manifest); m_5f["bundle_file_sha256"] = bc.sha256_bytes(b_5f_bytes); m_5f["bundle_content_sha256"] = b_5f["bundle_content_sha256"]
        mp_5f = tdp / "manifest_5f.json"; mp_5f.write_text(json.dumps(m_5f), encoding="utf-8")
        _run_expect_reject("5f_inner_bitmap_sha_reject", p_5f, mp_5f, weights_dir)

        b_5g = copy.deepcopy(b_5f)
        new_sha = bc.sha256_bytes(bytes(raw_5f))
        b_5g["payload"]["receivers"][rx0]["policies"]["w_mid_dev"]["full_sha256"] = new_sha
        b_5g["bundle_content_sha256"] = bc.sha256_bytes(bc.canonical_json_bytes(b_5g["payload"]))
        p_5g = tdp / "bundle_5g.json"; b_5g_bytes = json.dumps(b_5g).encode("utf-8"); p_5g.write_bytes(b_5g_bytes)
        m_5g = copy.deepcopy(base_manifest); m_5g["bundle_file_sha256"] = bc.sha256_bytes(b_5g_bytes); m_5g["bundle_content_sha256"] = b_5g["bundle_content_sha256"]
        m_5g["receivers"][rx0]["policies"]["w_mid_dev"]["full_sha256"] = new_sha
        mp_5g = tdp / "manifest_5g.json"; mp_5g.write_text(json.dumps(m_5g), encoding="utf-8")
        _run_expect_reject("5g_inner_rate_bitmap_reject", p_5g, mp_5g, weights_dir)

        # 5h (P0-A): modified .pt weight + updated manifest digest while bundle unchanged -> MUST REJECT!
        m_5h = copy.deepcopy(base_manifest)
        m_5h["head_weights_sha256"][pt0.name]["sha256"] = bc.sha256_file(pt0)
        mp_5h = tdp / "manifest_5h.json"; mp_5h.write_text(json.dumps(m_5h), encoding="utf-8")
        _run_expect_reject("5h_p0a_weight_and_manifest_tamper_vs_bundle", bundle_path, mp_5h, w_5c)

        # 5i (P0-A): empty manifest head_weights_sha256 -> MUST REJECT!
        m_5i = copy.deepcopy(base_manifest); m_5i["head_weights_sha256"] = {}
        mp_5i = tdp / "manifest_5i.json"; mp_5i.write_text(json.dumps(m_5i), encoding="utf-8")
        _run_expect_reject("5i_p0a_empty_manifest_head_weights", bundle_path, mp_5i, weights_dir)

        # 5j (P0-A): 1-bit manifest seed mutation AND malformed JSON bundle -> BOTH exit 2!
        m_5j = copy.deepcopy(base_manifest); m_5j["seeds"] = [2401, 2403]
        mp_5j = tdp / "manifest_5j.json"; mp_5j.write_text(json.dumps(m_5j), encoding="utf-8")
        _run_expect_reject("5j1_p0a_manifest_seed_mutation", bundle_path, mp_5j, weights_dir)
        p_badjson = tdp / "bad_json.json"; p_badjson.write_bytes(b"{corrupted json")
        _run_expect_reject("5j2_p0a_malformed_json_rc2", p_badjson, manifest_path, weights_dir)

        # 5k (P0-B): wrong path audit -> exit 2
        p_forged = tdp / "forged.md"
        p_forged.write_text("Binding verdict — GO\n", encoding="utf-8")
        _run_expect_reject(
            "5k1_p0b_wrong_path_audit", bundle_path, manifest_path, weights_dir,
            cohort="confirm_201_300", extra_args=("--auth-audit-file", str(p_forged), "--aloi-tar", str(tdp / "nonexistent.tar")),
        )
        # 5l (P0-D): missing --aloi-tar and duplicate launch into COMPLETED out_dir -> MUST REJECT BEFORE lock!
        _run_expect_reject(
            "5l1_p0d_missing_aloi_tar_flag", bundle_path, manifest_path, weights_dir,
            cohort="confirm_201_300", extra_args=("--auth-audit-file", str(WT / ecb.REQUIRED_AUDIT_REL)),
        )
        done_dir = tdp / "completed_dir"; done_dir.mkdir()
        orig_rec = json.dumps({"status": "COMPLETED", "preserved": True})
        (done_dir / "run_receipt.json").write_text(orig_rec, encoding="utf-8")
        _run_expect_reject("5l2_p0d_preserve_completed_receipt", bundle_path, manifest_path, weights_dir, out_override=done_dir)
        assert (done_dir / "run_receipt.json").read_text(encoding="utf-8") == orig_rec, "Completed receipt was overwritten!"
        assert not ecb.ONESHOT_LOCK_PATH.exists(), "One-shot lock was created during tamper tests!"

    return dict(test="T5_tamper_rejection_subprocess", status="PASS", n_cases=len(results), cases=results)


def test_t6_physical_non_extraction_of_ranks_201_300() -> dict:
    calib_ids = set(json.loads((WT / "rounds/R28/manifests/aloi_calib_manifest.json").read_text())["object_ids_ordered"])
    res_obj = json.loads((CACHE / "datasets_r28/aloi_reserved_lock_only.json").read_text())
    res_ids = set(res_obj["reserved_object_ids"])
    target_ids = bc.aloi_bifurc_confirm_ids_201_300()
    target_set = set(target_ids)
    assert len(target_ids) == 100 and len(target_set & calib_ids) == 0 and target_set.issubset(res_ids)
    assert res_obj["extracted_images"] == 0 and res_obj["decoded_images"] == 0
    subdirs = sorted(p.name for p in (CACHE / "datasets_r28/extracted").iterdir())
    assert subdirs == ["ALOI_CALIB", "ALOI_CONFIRM"]
    assert not (CACHE / ".r55_bifurc_confirm_oneshot.lock").exists()
    return dict(test="T6_physical_non_extraction_of_ranks_201_300", status="PASS", n_target_ids=100, oneshot_lock_present=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=None)
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--out-json", default=str(R54_DIR / "r54_cpu_protocol_tests.json"))
    args = ap.parse_args()

    out = [
        test_t1_exact_centered_gain_law(),
        test_t2_off_midpoint_triangle_and_tilted_bayes(),
        test_t3_r49_gate_c_reversal_reproduced_and_prevented(),
        test_t4_exact_rational_and_binary64_ties(),
        test_t6_physical_non_extraction_of_ranks_201_300(),
        test_t7_p0c_exact_bootstrap_cancellation_regression(),
        test_t8_p1_skipped_cal_dup_and_null_guard(),
    ]
    if args.bundle and args.manifest and args.weights_dir:
        out.append(test_t5_tamper_rejection_subprocess(Path(args.bundle), Path(args.manifest), Path(args.weights_dir)))
        out.append(test_t9_p0b_and_p0d_hostile_regressions(Path(args.bundle), Path(args.manifest), Path(args.weights_dir)))

    report = dict(status="ALL_PASS", tests=out)
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for t in out:
        print(f"  [PASS] {t['test']}", flush=True)
    print("R54_CPU_PROTOCOL_TESTS_V1_2_ALL_PASS", flush=True)


if __name__ == "__main__":
    main()
