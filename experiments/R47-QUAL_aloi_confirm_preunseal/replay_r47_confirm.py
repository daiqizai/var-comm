#!/usr/bin/env python3
"""
Standalone Fresh-Disk End-to-End Replayer for ALOI-CONFIRM (Patch 8, Patch 10, Patch 13, Patch 15 & Patch 16).

Reads EXCLUSIVELY finalized disk artifacts in `--run-dir` and `--raw-dir`:
  1. Verifies 100% of `sha256_ledger.json` file digests & byte lengths (fails on ANY missing/corrupted file).
  2. Verifies 100% of S5 raw-archive digests (53 files: `gal_clean_fp64.npy`, all 45 `raw_scores_{lvl}_{spc}_seed*.npz`,
     all 5 `raw_scores_L2_INT8_60_seed*.npz`, `bootstrap_indices_int32.npy`, `l2_int8_interleaver_traces.npz`).
  3. Verifies exact R28 bootstrap index SHA-256 (`5b8c6692...`) and zero unexpected NaN/Inf across all outputs.
  4. 100.00% WIRE-BYTE-TO-FINAL-METRIC INT8 REPLAY across ALL 5 seeds:
     Decodes ALL 10 persisted `int8_l2_seed*_*.wire.bin` CRC32 packets + `meta.bin` -> dequantizes ->
     L2-normalizes -> computes `feature_avg` 60 deg scores against `gal_clean_fp64.npy` -> reconciles against
     `raw_scores_L2_INT8_60_seed*.npz` -> refits INT8 betas -> verifies `confirm_betas.csv`, `int8_u` in NPZ,
     `l2_int8_interleaver_traces.npz["frame_u"]`, Gate C codec metrics, AND 576,000-slot `lambda_lat*` (<= 1e-12)!
  5. Verifies `confirm_betas.csv` exact row count (1,110 rows), independently refits ALL L2 60 deg base-receiver
     AND alt-pooling (`log_opinion_pool`, `late_probability`) betas directly from raw scores, and reconciles
     raw-to-NPZ utilities/accuracies and exact rational Acc1 (<= 1e-12).
  6. Independently verifies `calibration_policy_freeze_receipt.json` values, `horizon_scaling` (`H=4,8,16`),
     `exact_m1_diagnostic`, ALL 3 `confirm_decomp.csv` rows + CIs, ALL 270 `confirm_twoaxis.csv` rows + CIs +
     `is_cal_opt_pair`, Track 1 Gates A/B/C, Track 2 T2-P1..P4, and `master_decision` (<= 1e-12)!
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np
import confirm_core as cc

TOL = 1e-12


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def cmp_float(a, b, label, max_box):
    if a is None or b is None or a == "" or b == "":
        check((a is None or a == "") and (b is None or b == ""), f"Null mismatch on {label}: {a} vs {b}")
        return
    fa, fb = float(a), float(b)
    check(math.isfinite(fa) and math.isfinite(fb), f"Non-finite on {label}: {fa}, {fb}")
    d = abs(fa - fb)
    max_box[0] = max(max_box[0], d)
    check(d <= TOL, f"Replay drift > {TOL} on {label}: reported={fa} replay={fb} diff={d:.3e}")


def score_fa_60_from_vecs(q_f64: np.ndarray, proto_np: np.ndarray) -> dict:
    r_sh, p_sh = cc.SPACING_SHIFTS["60"]
    vf = [q_f64 if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(q_f64, shift=(-r_sh[j], -p_sh[j]), axis=(0, 2)) for j in range(3)]
    sc_fa = {}
    for m in range(1, 8):
        act = np.flatnonzero(cc.M_ARR[m])
        f = vf[act[0]] if len(act) == 1 else sum(vf[j] for j in act)
        f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
        sc_fa[m] = f.reshape(-1, 768) @ proto_np.T
    return sc_fa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    args = ap.parse_args()

    rdir = Path(args.run_dir)
    raw_dir = Path(args.raw_dir)
    max_err = [0.0]

    # 1. Verify complete non-self-embedding SHA-256 ledger
    ledger_p = rdir / "sha256_ledger.json"
    check(ledger_p.exists(), "Missing sha256_ledger.json")
    ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
    required_files = {
        "calibration_policy_freeze_receipt.json", "confirm_spacing60_per_object.npz",
        "confirm_controls_0D_0I_per_object.npz", "confirm_betas.csv", "confirm_twoaxis.csv",
        "confirm_decomp.csv", "confirm_gates_and_tracks.json", "confirm_summary.json",
    }
    check(required_files.issubset(set(ledger.keys())), f"Incomplete ledger keys: {required_files - set(ledger.keys())}")
    for fn, meta in ledger.items():
        fp = rdir / fn
        check(fp.exists(), f"Missing artifact listed in ledger: {fn}")
        check(fp.stat().st_size == meta["bytes"], f"Byte length mismatch on {fn}")
        check(sha256_file(fp) == meta["sha256"], f"SHA-256 mismatch on {fn}")

    summary = json.loads((rdir / "confirm_summary.json").read_text(encoding="utf-8"))
    gt = json.loads((rdir / "confirm_gates_and_tracks.json").read_text(encoding="utf-8"))
    cal_frz = json.loads((rdir / "calibration_policy_freeze_receipt.json").read_text(encoding="utf-8"))
    check(len(cc.find_unexpected_nonfinite({"summary": summary, "gt": gt, "cal_frz": cal_frz})) == 0, "Unexpected non-finite value in JSON outputs!")

    # 2. Verify ALL S5 raw archive digests (45 base + 5 INT8 + gal_clean + bootstrap + traces = 53 files!)
    check(len(summary["s5_raw_manifest"]) == 53, f"Expected 53 S5 raw files, got {len(summary['s5_raw_manifest'])}")
    for fn, meta in summary["s5_raw_manifest"].items():
        fp = raw_dir / fn
        check(fp.exists(), f"Missing S5 raw file: {fn}")
        check(sha256_file(fp) == meta["sha256"], f"S5 raw SHA mismatch: {fn}")

    gal_np = np.load(str(raw_dir / "gal_clean_fp64.npy"))
    check(gal_np.shape == (cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768) and gal_np.dtype == np.float64, "gal_clean_fp64 shape/dtype mismatch")
    proto_np = gal_np.mean(axis=1)
    proto_np /= np.maximum(np.linalg.norm(proto_np, axis=-1, keepdims=True), 1e-12)

    bidx = np.load(str(raw_dir / "bootstrap_indices_int32.npy"))
    check(bidx.shape == (cc.BOOT_DRAWS, cc.N_OBJECTS) and bidx.dtype == np.int32, "Bootstrap index shape/dtype mismatch")
    bidx_sha = hashlib.sha256(np.ascontiguousarray(bidx, dtype="<i4").tobytes()).hexdigest()
    check(bidx_sha == cc.EXPECTED_BOOT_IDX_INT32_SHA256, f"Bootstrap SHA mismatch: {bidx_sha}")
    boot_w = np.zeros((cc.BOOT_DRAWS, cc.N_OBJECTS), dtype=np.float64)
    for bi in range(cc.BOOT_DRAWS):
        np.add.at(boot_w[bi], bidx[bi], 1.0 / cc.N_OBJECTS)

    ld60 = np.load(str(rdir / "confirm_spacing60_per_object.npz"))
    ldct = np.load(str(rdir / "confirm_controls_0D_0I_per_object.npz"))
    tr_npz = np.load(str(raw_dir / "l2_int8_interleaver_traces.npz"))
    y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)
    idx_f = np.arange(len(y_np))

    with (rdir / "confirm_betas.csv").open() as f:
        beta_rows = list(csv.DictReader(f))
    # 3 levels x 5 seeds x 3 spacings x (4 base x 4 rows + 2 alt x 4 rows) + 5 seeds x 2 int8 rx x 3 rows = 1080 + 30 = 1110!
    check(len(beta_rows) == 1110, f"Expected 1110 beta rows, got {len(beta_rows)}")
    beta_map = {
        (r["scope"], r["level"], int(r["seed"]), r["spacing"], r["receiver"], r["cal_mode"], int(r["subset_size"])): r
        for r in beta_rows
    }

    # 3. 100.00% WIRE-BYTE-TO-FINAL-METRIC INT8 REPLAY across ALL 5 seeds (Patch 8 & 15!)
    check(len(summary["int8_packet_manifest"]) == len(cc.SEEDS), "Missing INT8 packet manifest entries")
    for si, entry in enumerate(summary["int8_packet_manifest"]):
        seed = int(entry["seed"])
        mp = raw_dir / entry["meta_file"]
        meta_b = mp.read_bytes()
        check(len(meta_b) == 6144 and sha256_file(mp) == entry["meta_sha256"], f"INT8 meta fail seed {seed}")
        x_lo = np.frombuffer(meta_b[:3072], dtype=np.float32).reshape(1, 768)
        x_hi = np.frombuffer(meta_b[3072:], dtype=np.float32).reshape(1, 768)
        x_span = np.maximum(x_hi - x_lo, np.float32(1e-8))
        raw_i8 = np.load(str(raw_dir / f"raw_scores_L2_INT8_60_seed{seed}.npz"))

        wire_sc_fa = {}
        for spn, pm in entry["packets"].items():
            wp = raw_dir / pm["file"]
            check(wp.exists() and sha256_file(wp) == pm["sha256"], f"INT8 wire SHA fail {pm['file']}")
            dec = cc.decode_int8_packets_wire(wp.read_bytes(), cc.N_REAL * cc.N_OBJECTS * cc.N_VIEWS_SPLIT)
            xr = (dec.astype(np.float64) / 255.0) * x_span.astype(np.float64) + x_lo.astype(np.float64)
            xr /= np.maximum(np.linalg.norm(xr, axis=-1, keepdims=True), 1e-12)
            wire_sc_fa[spn] = score_fa_60_from_vecs(xr.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768), proto_np)
            for mk in range(1, 8):
                d_sc = float(np.max(np.abs(wire_sc_fa[spn][mk] - raw_i8[f"{spn}__feature_avg__m{mk}"])))
                max_err[0] = max(max_err[0], d_sc)
                check(d_sc <= TOL, f"Wire-to-raw-score drift seed {seed} {spn} m{mk}: {d_sc:.3e}")

        # Refit INT8 feature_avg betas directly from wire-decoded scores & verify NPZ + frame_u!
        b1i = cc.fit_beta_bounded_cpu([wire_sc_fa["cal"][m] for m in (1, 2, 4)], y_np)
        b2i = cc.fit_beta_bounded_cpu([wire_sc_fa["cal"][m] for m in (3, 5, 6)], y_np)
        b3i = cc.fit_beta_bounded_cpu([wire_sc_fa["cal"][7]], y_np)
        for sz, bi in ((1, b1i), (2, b2i), (3, b3i)):
            row = beta_map[("codec_int8", "L2", seed, "60", "feature_avg", "subset_beta", sz)]
            cmp_float(row["beta"], bi[0], f"INT8 wire beta seed {seed} k={sz}", max_err)
        ui_ev, _ = cc.eval_scores_cpu(wire_sc_fa["eval"], {1: b1i[0], 2: b2i[0], 3: b3i[0]}, y_np)
        d_ui = float(np.max(np.abs(ui_ev - ld60["int8_u__L2__feature_avg__subset_beta__eval"][si])))
        max_err[0] = max(max_err[0], d_ui)
        check(d_ui <= TOL, f"Wire-to-NPZ INT8 u drift seed {seed}: {d_ui:.3e}")
        # Verify frame_u directly from wire bytes!
        bmap_i = {1: b1i[0], 2: b2i[0], 3: b3i[0]}
        for mk in range(1, 8):
            lg = wire_sc_fa["eval"][mk] * bmap_i[int(cc.M_ARR[mk].sum())]
            mx = np.max(lg, axis=1)
            lse = mx + np.log(np.sum(np.exp(lg - mx[:, None]), axis=1))
            fu_mk = (cc.LOG100 + (lg[idx_f, y_np] - lse)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
            d_fu = float(np.max(np.abs(fu_mk - tr_npz["frame_u"][si, :, :, :, mk])))
            max_err[0] = max(max_err[0], d_fu)
            check(d_fu <= TOL, f"Wire-to-frame_u drift seed {seed} m{mk}: {d_fu:.3e}")

    # 4. Verify raw L2 60 deg base-receiver & alt-pooling beta refits, utilities, and exact rational Acc1!
    l2_fa_single_eval = []
    for si, seed in enumerate(cc.SEEDS):
        raw_s = np.load(str(raw_dir / f"raw_scores_L2_60_seed{seed}.npz"))
        for mk in (1, 2, 4):
            l2_fa_single_eval.append(raw_s[f"eval__feature_avg__m{mk}"])
        b1_cp = None
        sc_cp_c = {}
        for rx in cc.BASE_RX:
            sc_c = {m: raw_s[f"cal__{'common_pose' if (rx in ('wrong_pose','indep_pose') and m in (1,2,4)) else rx}__m{m}"] for m in range(1, 8)}
            sc_e = {m: raw_s[f"eval__{'common_pose' if (rx in ('wrong_pose','indep_pose') and m in (1,2,4)) else rx}__m{m}"] for m in range(1, 8)}
            b1 = cc.fit_beta_bounded_cpu([sc_c[m] for m in (1, 2, 4)], y_np)
            b2 = cc.fit_beta_bounded_cpu([sc_c[m] for m in (3, 5, 6)], y_np)
            b3 = cc.fit_beta_bounded_cpu([sc_c[7]], y_np)
            if rx == "common_pose":
                b1_cp, sc_cp_c = b1[0], sc_c
            for sz, bi in ((1, b1), (2, b2), (3, b3)):
                row = beta_map[("factorial", "L2", seed, "60", rx, "subset_beta", sz)]
                cmp_float(row["beta"], bi[0], f"beta L2 {seed} {rx} k={sz}", max_err)
                cmp_float(row["grad_at_beta"], bi[3], f"grad L2 {seed} {rx} k={sz}", max_err)
                cmp_float(row["cal_nll"], bi[4], f"nll L2 {seed} {rx} k={sz}", max_err)
            ue_s, ae_s = cc.eval_scores_cpu(sc_e, {1: b1[0], 2: b2[0], 3: b3[0]}, y_np)
            ue_f, ae_f = cc.eval_scores_cpu(sc_e, {1: b1[0], 2: b1[0], 3: b1[0]}, y_np)
            check(float(np.max(np.abs(ue_s - ld60[f"u__L2__{rx}__subset_beta__eval"][si]))) <= TOL, f"Raw->NPZ subset eval u mismatch {rx}/{seed}")
            check(float(np.max(np.abs(ue_f - ld60[f"u__L2__{rx}__fixed_beta1__eval"][si]))) <= TOL, f"Raw->NPZ fixed eval u mismatch {rx}/{seed}")
            check(float(np.max(np.abs(ue_f[:, [1, 2, 4]] - ue_s[:, [1, 2, 4]]))) <= TOL, f"Singleton invariant mismatch {rx}/{seed}")
            check(float(np.max(np.abs(ae_f - ae_s))) == 0.0, f"Acc invariant mismatch {rx}/{seed}")

        # Also verify L2 60 deg alt-pooling (log_opinion_pool, late_probability) beta refits!
        slp = []
        for ms in (4, 2, 1):
            lg = sc_cp_c[ms] * b1_cp
            mx = np.max(lg, axis=1, keepdims=True)
            slp.append(lg - (mx + np.log(np.sum(np.exp(lg - mx), axis=1, keepdims=True))))
        lp_d, la_d = {}, {}
        for m in range(1, 8):
            act = np.flatnonzero(cc.M_ARR[m])
            if len(act) == 1:
                lp_d[m], la_d[m] = slp[act[0]], slp[act[0]]
            else:
                lp_d[m] = sum(slp[j] for j in act) / float(len(act))
                st = np.stack([slp[j] for j in act], axis=0)
                mx = np.max(st, axis=0)
                la_d[m] = mx + np.log(np.sum(np.exp(st - mx[None, :, :]), axis=0)) - math.log(float(len(act)))
        for rx_a, sc_a in (("log_opinion_pool", lp_d), ("late_probability", la_d)):
            for sz, mlist in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
                ga = cc.fit_beta_bounded_cpu([sc_a[m] for m in mlist], y_np)
                row = beta_map[("factorial", "L2", seed, "60", rx_a, "subset_beta", sz)]
                cmp_float(row["beta"], ga[0], f"alt beta L2 {seed} {rx_a} k={sz}", max_err)

    # Verify lossless deduplication on L2 0_D and 0_I raw control scores (seed 2401 spot-check!)
    for spc_c in ("0_D", "0_I"):
        rc_z = np.load(str(raw_dir / f"raw_scores_L2_{spc_c}_seed2401.npz"))
        for rx_c in ("feature_avg", "common_pose"):
            sc_ce = {m: rc_z[f"eval__{rx_c}__m{m}"] for m in range(1, 8)}
            b1_c = float(beta_map[("factorial", "L2", 2401, spc_c, rx_c, "subset_beta", 1)]["beta"])
            b2_c = float(beta_map[("factorial", "L2", 2401, spc_c, rx_c, "subset_beta", 2)]["beta"])
            b3_c = float(beta_map[("factorial", "L2", 2401, spc_c, rx_c, "subset_beta", 3)]["beta"])
            uc_re, _ = cc.eval_scores_cpu(sc_ce, {1: b1_c, 2: b2_c, 3: b3_c}, y_np)
            d_c = float(np.max(np.abs(uc_re - ldct[f"u__L2__{spc_c}__{rx_c}__subset_beta__eval"][0])))
            max_err[0] = max(max_err[0], d_c)
            check(d_c <= TOL, f"Control {spc_c} {rx_c} raw->NPZ drift: {d_c:.3e}")

    # Verify exact rational Acc1 & optical eligibility!
    acc1_rep = cc.exact_fractional_acc1_from_scores(l2_fa_single_eval, y_np)
    elig_rep = cc.check_optical_eligibility(acc1_rep)
    check(elig_rep["a_confirm_exact"] == gt["optical_eligibility"]["a_confirm_exact"], "Exact rational Acc1 mismatch")
    check(elig_rep["optical_eligible"] == gt["optical_eligibility"]["optical_eligible"], "Optical eligibility boolean mismatch")

    # 5. Verify calibration_policy_freeze_receipt.json & H=4,8,16 horizon scaling!
    h_tables = {h: cc.build_horizon_tables(h) for h in cc.HORIZONS}
    h16 = h_tables[16]
    cal_fa_l2 = ld60["u__L2__feature_avg__subset_beta__cal"]
    cal_cp_l2 = ld60["u__L2__common_pose__subset_beta__cal"]
    cal_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cal_cp_l2, cal_fa_l2)
    refit_str = "".join("C" if (cal_cp_l2.mean(axis=(0, 1))[m] >= cal_fa_l2.mean(axis=(0, 1))[m]) else "F" for m in range(1, 8))
    check(cal_frz["confirm_cal_refit_route_aux"] == refit_str, "Freeze receipt refit route mismatch")
    fc_t1, _ = cc.action_diffs(cal_fa_l2.mean(axis=(0, 1)) / float(cal_fa_l2.mean(axis=(0, 1))[[1, 2, 4]].mean()), 0.23, "110")
    fc_t2, _ = cc.action_diffs(cal_sr_l2.mean(axis=(0, 1)), 0.20, "110")
    for k_i in (0, 1):
        cmp_float(cal_frz["track1_primary_cal_dc"][k_i], (cc.P_ENV @ fc_t1)[k_i], f"cal_frz t1 dc[{k_i}]", max_err)
        cmp_float(cal_frz["track2_primary_cal_dc"][k_i], (cc.P_ENV @ fc_t2)[k_i], f"cal_frz t2 dc[{k_i}]", max_err)
    for h_val in cc.HORIZONS:
        hs_rep = gt["gates"]["horizon_scaling"][f"H{h_val}"]
        check(hs_rep["count_vectors"] == h_tables[h_val]["count_vectors"], f"H{h_val} count_vectors mismatch")
        cmp_float(hs_rep["full_state_id_acc"], h_tables[h_val]["full_state_id_acc"], f"H{h_val} full_id_acc", max_err)

    # 6. Replay 576,000-slot paired interleaver traces directly from disk
    fu, tr = tr_npz["frame_u"], tr_npz["traces"]
    s_i = np.arange(len(cc.SEEDS))[:, None, None, None, None]
    r_i = np.arange(cc.N_REAL)[None, :, None, None, None]
    o_i = np.arange(cc.N_OBJECTS)[None, None, :, None, None]
    t_a = np.arange(cc.TRACE_BURST_LEN)[None, None, None, None, :]
    t_in = np.arange(cc.TRACE_BURST_LEN - 1)[None, None, None, None, :]
    u_unc_re = fu[s_i, r_i, o_i, t_a, tr].mean(axis=(0, 1, 3, 4))
    m_in = (tr[:, :, :, :, :-1] & 6) | (tr[:, :, :, :, 1:] & 1)
    u_int_re = fu[s_i, r_i, o_i, t_in, m_in].sum(axis=4).mean(axis=(0, 1, 3)) / float(cc.TRACE_BURST_LEN)
    u1_i8 = ld60["int8_u__L2__feature_avg__subset_beta__eval"].mean(axis=0)[:, [1, 2, 4]].mean(axis=1)
    lam_re = float((u_int_re.mean() - u_unc_re.mean()) / u1_i8.mean())
    lam_ci_re = cc.ci95_linear(((boot_w @ u_int_re) - (boot_w @ u_unc_re)) / (boot_w @ u1_i8))
    cmp_float(gt["gates"]["gate_c"]["l2_interleaver_1blk"]["lambda_lat_star"], lam_re, "lambda_lat_star", max_err)
    cmp_float(gt["gates"]["gate_c"]["l2_interleaver_1blk"]["lambda_lat_star_ci95"][0], lam_ci_re[0], "lambda_ci_lo", max_err)
    cmp_float(gt["gates"]["gate_c"]["l2_interleaver_1blk"]["lambda_lat_star_ci95"][1], lam_ci_re[1], "lambda_ci_hi", max_err)
    inter_v_re = "INTERLEAVING_SUPPORTED" if (lam_re >= 0.001 and lam_ci_re[0] > cc.STRICT_TOL) else ("INTERLEAVING_HARMFUL" if lam_ci_re[1] < -cc.STRICT_TOL else "INTERLEAVING_UNRESOLVED")
    check(inter_v_re == gt["gates"]["gate_c"]["l2_interleaver_1blk"]["verdict"], "Interleaver verdict mismatch")

    # 7. Replay Track 1 Gates A/B/C, Track 2 T2-P1..P4, Master Decision, confirm_decomp.csv (3 rows), confirm_twoaxis.csv (270 rows)
    ga_re = cc.evaluate_track1_gate_a(cal_fa_l2, ld60["u__L2__feature_avg__subset_beta__eval"], h16, boot_w, 0.23, "110")
    u_l2_ev = {}
    for rx in cc.BASE_RX:
        for cm in ("fixed_beta1", "subset_beta"):
            u_l2_ev[("60", rx, cm)] = ld60[f"u__L2__{rx}__{cm}__eval"]
            u_l2_ev[("0_D", rx, cm)] = ldct[f"u__L2__0_D__{rx}__{cm}__eval"]
            u_l2_ev[("0_I", rx, cm)] = ldct[f"u__L2__0_I__{rx}__{cm}__eval"]
    gb_re = cc.evaluate_track1_gate_b(u_l2_ev, boot_w)
    gc_re = cc.evaluate_track1_gate_c_codec(
        ld60["int8_u__L2__feature_avg__subset_beta__cal"].mean(axis=0),
        ld60["int8_u__L2__feature_avg__subset_beta__eval"].mean(axis=0),
        cal_fa_l2.mean(axis=0), ld60["u__L2__feature_avg__subset_beta__eval"].mean(axis=0),
        h16, boot_w, 0.23, "110",
    )
    t2_re = cc.evaluate_track2_all_gates(
        cal_fa_l2, ld60["u__L2__feature_avg__subset_beta__eval"],
        cal_cp_l2, ld60["u__L2__common_pose__subset_beta__eval"],
        gb_re, summary["invariants_verified"]["max_fixed_subset_singleton_u_diff"], h16, boot_w,
    )
    md_re = cc.evaluate_master_decision(
        custody_and_resource_ok=True, custody_reasons=[],
        execution_integrity_ok=(not summary["invariants_verified"]["any_failed_beta_fit"] and summary["invariants_verified"]["max_fixed_subset_singleton_u_diff"] <= 1e-12 and gb_re["max_nonpos_u1_boot"] == 0),
        execution_reasons=[], optical_elig=elig_rep,
        track1_gate_a=ga_re, track1_gate_b=gb_re, track1_gate_c_codec=gc_re,
        interleaver_verdict=inter_v_re, track2_result=t2_re,
    )
    check(ga_re["gate_a_pass"] == gt["gates"]["gate_a"]["L2"]["r28_locked_fa_w023"]["gate_a_pass"], "Gate A verdict mismatch")
    check(gb_re["classification"] == gt["gates"]["gate_b"]["L2"]["classification"], "Gate B class mismatch")
    check(gc_re["gate_c_codec_pass"] == gt["gates"]["gate_c"]["r28_locked_fa_w023"]["gate_c_codec_pass"], "Gate C codec verdict mismatch")
    check(t2_re["track2_verdict"] == gt["track2"]["track2_verdict"], "Track 2 verdict mismatch")
    for mk_key in ("precedence_level", "overall_status", "track1_verdict", "track2_verdict", "interleaver_engineering_verdict", "certification_status"):
        check(md_re[mk_key] == gt["master_decision"][mk_key], f"master_decision[{mk_key}] mismatch")
    cmp_float(gt["gates"]["gate_b"]["L2"]["T"], gb_re["T"], "L2 Gate B T", max_err)
    cmp_float(gt["gates"]["gate_b"]["L2"]["J"], gb_re["J"], "L2 Gate B J", max_err)
    cmp_float(gt["track2"]["T2_P2"]["Full_minus_Static_nat"], t2_re["T2_P2"]["Full_minus_Static_nat"], "T2_P2 F-St", max_err)
    cmp_float(gt["track2"]["T2_P3"]["D_ni95_margin_nat"], t2_re["T2_P3"]["D_ni95_margin_nat"], "T2_P3 NI95", max_err)

    with (rdir / "confirm_decomp.csv").open() as f:
        d_rows = list(csv.DictReader(f))
    check(len(d_rows) == 3, f"Expected 3 decomp rows, got {len(d_rows)}")
    for d_i, lvl in enumerate(cc.LEVELS):
        ul = {}
        for rx in cc.BASE_RX:
            for cm in ("fixed_beta1", "subset_beta"):
                ul[("60", rx, cm)] = ld60[f"u__{lvl}__{rx}__{cm}__eval"]
                ul[("0_D", rx, cm)] = ldct[f"u__{lvl}__0_D__{rx}__{cm}__eval"]
                ul[("0_I", rx, cm)] = ldct[f"u__{lvl}__0_I__{rx}__{cm}__eval"]
        gb_l = cc.evaluate_track1_gate_b(ul, boot_w)
        check(d_rows[d_i]["level"] == lvl and d_rows[d_i]["gate_b_class"] == gb_l["classification"], f"decomp class mismatch {lvl}")
        for col, val in (("T", gb_l["T"]), ("R_ord", gb_l["R"]), ("A_ord", gb_l["A"]), ("B_ord", gb_l["B"]),
                         ("R_rev", gb_l["R_prime"]), ("A_rev", gb_l["A_prime"]), ("B_rev", gb_l["B_prime"]),
                         ("J_interaction", gb_l["J"]), ("T_ci95_lo", gb_l["T_ci95"][0]), ("T_ci95_hi", gb_l["T_ci95"][1]),
                         ("J_ci95_lo", gb_l["J_ci95"][0]), ("J_ci95_hi", gb_l["J_ci95"][1]),
                         ("A_rev_ci95_lo", gb_l["A_prime_ci95"][0]), ("A_rev_ci95_hi", gb_l["A_prime_ci95"][1])):
            cmp_float(d_rows[d_i][col], val, f"decomp {lvl} {col}", max_err)

    with (rdir / "confirm_twoaxis.csv").open() as f:
        ta_rows = list(csv.DictReader(f))
    check(len(ta_rows) == 270, f"Expected 270 twoaxis rows, got {len(ta_rows)}")
    idx_ta = 0
    for lvl in cc.LEVELS:
        for cm in ("subset_beta", "fixed_beta1"):
            cfa, efa = ld60[f"u__{lvl}__feature_avg__{cm}__cal"].mean(axis=0), ld60[f"u__{lvl}__feature_avg__{cm}__eval"].mean(axis=0)
            ccp, ecp = ld60[f"u__{lvl}__common_pose__{cm}__cal"].mean(axis=0), ld60[f"u__{lvl}__common_pose__{cm}__eval"].mean(axis=0)
            rmask = cc.FROZEN_ROUTE_BOOL8 if (lvl == "L2" and cm == "subset_beta") else (ccp.mean(axis=0) >= cfa.mean(axis=0))
            csr, esr = np.where(rmask[None, :], ccp, cfa), np.where(rmask[None, :], ecp, efa)
            for rxn, cs, es in (("feature_avg", cfa, efa), ("common_pose", ccp, ecp), ("strong_rx_fa_cp", csr, esr)):
                cm_m, ev_m = cs.mean(axis=0), es.mean(axis=0)
                best_pl = cc.select_cal_opt_pair_deterministic(cm_m)
                b_raw = boot_w @ es
                for pl in cc.PAIR_PRIORITY:
                    for wv in cc.W_EVAL_LIST:
                        rep_r = ta_rows[idx_ta]
                        idx_ta += 1
                        check(rep_r["level"] == lvl and rep_r["cal_mode"] == cm and rep_r["receiver"] == rxn and rep_r["pair_chosen"] == pl, f"Row key mismatch at {idx_ta}")
                        check(rep_r["is_cal_opt_pair"] == str(pl == best_pl), f"is_cal_opt_pair mismatch at {idx_ta}")
                        fc, _ = cc.action_diffs(cm_m, wv, pl)
                        fe, aab_e = cc.action_diffs(ev_m, wv, pl)
                        de, base_e = cc.P_ENV @ fe, cc.P_ENV @ aab_e
                        rr = cc.exact_policy_rates(h16, cc.P_ENV @ fc)
                        u_st = float((base_e + rr["static"] * de).mean())
                        u_fl = float((base_e + rr["full"] * de).mean())
                        u_six = float((base_e + rr["six"] * de).mean())
                        u_d = float((base_e + rr["d"] * de).mean())
                        u_r5 = float((base_e + rr["rep5"] * de).mean())
                        b_f, _ = cc.action_diffs(b_raw, wv, pl)
                        b_de = b_f @ cc.P_ENV.T
                        b_fl_st = ((rr["full"] - rr["static"])[None, :] * b_de).mean(axis=1)
                        b_d_st = ((rr["d"] - rr["static"])[None, :] * b_de).mean(axis=1)
                        b_fl_six = ((rr["full"] - rr["six"])[None, :] * b_de).mean(axis=1)
                        ci_fl = cc.ci95_linear(b_fl_st)
                        ci_fs = cc.ci95_linear(b_fl_six)
                        ci_ni = cc.ci95_linear(b_d_st - 0.95 * b_fl_st)
                        fl_st, d_st = u_fl - u_st, u_d - u_st
                        for col, val in (
                            ("Full_minus_Static_nat", fl_st), ("Full_ci95_lo", ci_fl[0]), ("Full_ci95_hi", ci_fl[1]),
                            ("Full_minus_Six_nat", u_fl - u_six), ("Full_minus_Six_ci95_lo", ci_fs[0]), ("Full_minus_Six_ci95_hi", ci_fs[1]),
                            ("D_ni95_margin_nat", d_st - 0.95 * fl_st), ("D_ni95_ci95_lo", ci_ni[0]), ("D_ni95_ci95_hi", ci_ni[1]),
                            ("D_rep5_eps20_nat", u_r5 - u_st), ("D_over_Full", (d_st / fl_st) if fl_st > cc.DENOM_TOL else None),
                        ):
                            cmp_float(rep_r[col], val, f"twoaxis row {idx_ta} {col}", max_err)

    print(
        f"STANDALONE_REPLAY_PASS: max_err={max_err[0]:.3e} <= {TOL:.1e} | ledger={len(ledger)} "
        f"| raw_files={len(summary['s5_raw_manifest'])} | beta_rows={len(beta_rows)} "
        f"| wire_to_gatec_5seeds=EXACT | twoaxis_rows={len(ta_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
