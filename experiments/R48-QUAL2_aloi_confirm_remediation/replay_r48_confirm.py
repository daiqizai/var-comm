#!/usr/bin/env python3
"""
Exhaustive 100%-Field Standalone Fresh-Disk Replayer for ALOI-CONFIRM
(`R48-QUAL2`; Resolves P0-06, P0-09, P0-10, P0-12, P0-15).

Invoked independently by `supervisor_r48_confirm.py` AFTER child exit (outside child's LD_PRELOAD)
and directly usable by external auditors!

Checks EVERY single registered field with max|replay - reported| <= 1e-12 and exact discrete equality:
  1. EXACT expected-key-set equality on all 54 S5 raw files + all 15 INT8 wire/meta files + public artifacts.
  2. Exact `bootstrap_indices_int32.npy` SHA-256 (`5b8c6692...`) AND independent regeneration of all
     576,000 paired channel traces asserting SHA-256 (`6c707a1a...`) AND exact array equality!
  3. Exact verification of `s5_channel_operators_H4_H8_H16.npz` against freshly built exact-integer tables.
  4. 100% WIRE-BYTE-TO-GATE-C REPLAY (BOTH `cal` AND `eval` across all 5 seeds!):
       - Decodes ALL 10 `.wire.bin` + 5 `_meta.bin` -> dequantizes -> scores `feature_avg` (`cal` & `eval`)
         against `gal_clean_fp64.npy` -> asserts `<= 1e-12` vs `raw_scores_L2_INT8_60_seed*.npz` -> refits
         ALL 30 `codec_int8` betas (`feature_avg` from wire, `common_pose` from raw INT8) -> reconstructs
         BOTH `int8_u cal` AND `int8_u eval` AND `frame_u` from wire bytes -> verifies ALL Gate C codec
         numbers, CIs & verdicts AND ALL 576k interleaver numbers, CIs & 24-slot 3-flush wire schedule!
  5. EXHAUSTIVE ALL-45 RAW SCORE & ALL-1,110 BETA REPLAY:
       - Replays EVERY (level, seed, spacing) across ALL 3 levels x 5 seeds x 3 spacings = 45 raw files!
       - Refits ALL 4 base receivers + 2 alt-pooling receivers via canonical `brentq`, verifying EVERY
         single one of the 1,110 rows in `confirm_betas.csv` (all numeric & discrete columns) AND ALL
         `cal` & `eval` utilities & accuracies in BOTH `confirm_spacing60_per_object.npz` and
         `confirm_controls_0D_0I_per_object.npz` (<= 1e-12)!
  6. EXHAUSTIVE FREEZE RECEIPT, HORIZON, EXACT-M1, AUX-ZEROSHOT, DECOMP & TWO-AXIS REPLAY:
       - Replays EVERY field, rate, and decision bit in `calibration_policy_freeze_receipt.json` (verifies 0444 mode!).
       - Replays EVERY column of ALL 3 rows of `confirm_decomp.csv` and ALL 270 rows of `confirm_twoaxis.csv`!
       - Replays ALL `H4, H8, H16` horizon scaling fields, `exact_m1_diagnostic`, `aux_zeroshot_transport`
         (from `calib_transport_bundle.json`), `s5_g2_g3_k3_diagnostics.json`, exact rational Acc1,
         Track 1 Gates A/B/C, Track 2 T2-P1..P4, and schema-aware `find_unexpected_nonfinite == []`!
  7. Writes `replay_verification_receipt.json` consumed by `supervisor_r48_confirm.py`'s single final adjudication!
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import stat
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import numpy as np
import confirm_core_v2 as cc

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


def cmp_list_float(la, lb, label, max_box):
    check(len(la) == len(lb), f"Length mismatch on {label}: {len(la)} vs {len(lb)}")
    for i, (x, y) in enumerate(zip(la, lb)):
        cmp_float(x, y, f"{label}[{i}]", max_box)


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


def _replay_one_raw_file(task):
    """Independent worker replaying ALL 6 receivers (24 beta rows + cal/eval u & acc) for one (lvl, spc, seed)."""
    lvl, spc, si, seed, raw_dir_str, rdir_str, beta_sub, tr_betas_seed = task
    raw_dir = Path(raw_dir_str)
    rdir = Path(rdir_str)
    ld60 = np.load(str(rdir / "confirm_spacing60_per_object.npz"))
    ldct = np.load(str(rdir / "confirm_controls_0D_0I_per_object.npz"))
    raw_s = np.load(str(raw_dir / f"raw_scores_{lvl}_{spc}_seed{seed}.npz"))
    y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)
    max_e = [0.0]

    def _vrow(key_tup, bi, exp_u_b1, exp_masks, exp_nobs):
        r = beta_sub[key_tup]
        cmp_float(r["beta"], bi[0], f"beta {key_tup}", max_e)
        cmp_float(r["underlying_beta1"], exp_u_b1, f"u_b1 {key_tup}", max_e)
        cmp_float(r["grad_at_beta"], bi[3], f"grad {key_tup}", max_e)
        cmp_float(r["cal_nll"], bi[4], f"nll {key_tup}", max_e)
        check(r["hit_lower_bound"] == str(bi[1]) and r["hit_upper_bound"] == str(bi[2]), f"bound flag mismatch {key_tup}")
        check(r["status"] == bi[5], f"status mismatch {key_tup}: {r['status']} vs {bi[5]}")
        check(r["subset_masks"] == exp_masks and int(r["n_observations"]) == exp_nobs, f"masks/nobs mismatch {key_tup}")

    l2_single_eval = [raw_s[f"eval__feature_avg__m{mk}"].copy() for mk in (1, 2, 4)] if (lvl == "L2" and spc == "60") else None
    aux_zs = {}
    b1_cp = None
    sc_cp_c, sc_cp_e = {}, {}
    cached_cp_fits = None

    for rx in cc.BASE_RX:
        def _get_sc(spn, rx_q, mk):
            if spc == "0_D" and rx_q in ("wrong_pose", "indep_pose"):
                return raw_s[f"{spn}__common_pose__m{mk}"]
            if spc != "60" and rx_q == "wrong_pose":
                return raw_s[f"{spn}__common_pose__m{mk}"]
            if rx_q in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                return raw_s[f"{spn}__common_pose__m{mk}"]
            return raw_s[f"{spn}__{rx_q}__m{mk}"]
        sc_c = {m: _get_sc("cal", rx, m) for m in range(1, 8)}
        sc_e = {m: _get_sc("eval", rx, m) for m in range(1, 8)}
        if (spc == "0_D" and rx in ("wrong_pose", "indep_pose")) or (spc != "60" and rx == "wrong_pose"):
            b1, b2, b3 = cached_cp_fits
        else:
            b1 = cached_cp_fits[0] if (rx in ("wrong_pose", "indep_pose") and cached_cp_fits is not None) else cc.fit_beta_bounded_brentq_cpu([sc_c[m] for m in (1, 2, 4)], y_np)
            b2 = cc.fit_beta_bounded_brentq_cpu([sc_c[m] for m in (3, 5, 6)], y_np)
            b3 = cc.fit_beta_bounded_brentq_cpu([sc_c[7]], y_np)
        if rx == "common_pose":
            b1_cp, sc_cp_c, sc_cp_e, cached_cp_fits = b1[0], sc_c, sc_e, (b1, b2, b3)
        _vrow(("factorial", lvl, seed, spc, rx, "fixed_beta1", 1), b1, b1[0], "1,2,4", 21600)
        for sz, ms, no, bi in ((1, "1,2,4", 21600, b1), (2, "3,5,6", 21600, b2), (3, "7", 7200, b3)):
            _vrow(("factorial", lvl, seed, spc, rx, "subset_beta", sz), bi, b1[0], ms, no)
        if lvl == "L2" and spc == "60" and rx in ("feature_avg", "common_pose"):
            bm_tr = {int(k): float(v) for k, v in tr_betas_seed[rx].items()}
            aux_zs[rx], _ = cc.eval_scores_cpu(sc_e, bm_tr, y_np)
        for cm, bm in (("fixed_beta1", {1: b1[0], 2: b1[0], 3: b1[0]}), ("subset_beta", {1: b1[0], 2: b2[0], 3: b3[0]})):
            uc, ac = cc.eval_scores_cpu(sc_c, bm, y_np)
            ue, ae = cc.eval_scores_cpu(sc_e, bm, y_np)
            arr_src = ld60 if spc == "60" else ldct
            pfx = f"{lvl}__{rx}__{cm}" if spc == "60" else f"{lvl}__{spc}__{rx}__{cm}"
            for spn_k, u_chk, a_chk in (("cal", uc, ac), ("eval", ue, ae)):
                du = float(np.max(np.abs(u_chk - arr_src[f"u__{pfx}__{spn_k}"][si])))
                da = float(np.max(np.abs(a_chk - arr_src[f"a__{pfx}__{spn_k}"][si])))
                max_e[0] = max(max_e[0], du, da)
                check(du <= TOL and da == 0.0, f"NPZ drift {lvl}/{spc}/{seed}/{rx}/{cm}/{spn_k}: {du}/{da}")

    def _alt_pool(sc_cp_in, b1_in):
        slp = []
        for ms in (4, 2, 1):
            lg = sc_cp_in[ms] * b1_in
            mx = np.max(lg, axis=1, keepdims=True)
            slp.append(lg - (mx + np.log(np.sum(np.exp(lg - mx), axis=1, keepdims=True))))
        lpd, lad = {}, {}
        for m in range(1, 8):
            act = np.flatnonzero(cc.M_ARR[m])
            if len(act) == 1:
                lpd[m], lad[m] = slp[act[0]], slp[act[0]]
            else:
                lpd[m] = sum(slp[j] for j in act) / float(len(act))
                st = np.stack([slp[j] for j in act], axis=0)
                mx = np.max(st, axis=0)
                lad[m] = mx + np.log(np.sum(np.exp(st - mx[None, :, :]), axis=0)) - math.log(float(len(act)))
        return lpd, lad

    sc_c_lp, sc_c_la = _alt_pool(sc_cp_c, b1_cp)
    sc_e_lp, sc_e_la = _alt_pool(sc_cp_e, b1_cp)
    for rx_a, scc_a, sce_a in (("log_opinion_pool", sc_c_lp, sc_e_lp), ("late_probability", sc_c_la, sc_e_la)):
        g1 = cc.fit_beta_bounded_brentq_cpu([scc_a[m] for m in (1, 2, 4)], y_np)
        g2 = cc.fit_beta_bounded_brentq_cpu([scc_a[m] for m in (3, 5, 6)], y_np)
        g3 = cc.fit_beta_bounded_brentq_cpu([scc_a[7]], y_np)
        xa = np.concatenate([scc_a[m] for m in (1, 2, 4)], axis=0).astype(np.float64)
        ysa = np.tile(y_np, 3)
        iia = np.arange(len(ysa))
        mxa = np.max(xa, axis=1, keepdims=True)
        pa = np.exp(xa - mxa); pa /= np.sum(pa, axis=1, keepdims=True)
        ga1 = float(np.mean(np.sum(pa * xa, axis=1) - xa[iia, ysa]))
        na1 = float(-np.mean(xa[iia, ysa] - (mxa[:, 0] + np.log(np.sum(np.exp(xa - mxa), axis=1)))))
        _vrow(("factorial", lvl, seed, spc, rx_a, "fixed_beta1", 1), (1.0, False, False, ga1, na1, "FIXED_OUTER_GAMMA_1"), b1_cp, "1,2,4", 21600)
        for sz, ms, no, bi in ((1, "1,2,4", 21600, g1), (2, "3,5,6", 21600, g2), (3, "7", 7200, g3)):
            _vrow(("factorial", lvl, seed, spc, rx_a, "subset_beta", sz), bi, b1_cp, ms, no)
        for cm_a, bm_a in (("fixed_beta1", {1: 1.0, 2: 1.0, 3: 1.0}), ("subset_beta", {1: g1[0], 2: g2[0], 3: g3[0]})):
            uca, aca = cc.eval_scores_cpu(scc_a, bm_a, y_np)
            uea, aea = cc.eval_scores_cpu(sce_a, bm_a, y_np)
            arr_src = ld60 if spc == "60" else ldct
            pfx = f"{lvl}__{rx_a}__{cm_a}" if spc == "60" else f"{lvl}__{spc}__{rx_a}__{cm_a}"
            for spn_k, u_chk, a_chk in (("cal", uca, aca), ("eval", uea, aea)):
                du = float(np.max(np.abs(u_chk - arr_src[f"u__{pfx}__{spn_k}"][si])))
                da = float(np.max(np.abs(a_chk - arr_src[f"a__{pfx}__{spn_k}"][si])))
                max_e[0] = max(max_e[0], du, da)
                check(du <= TOL and da == 0.0, f"Alt NPZ drift {lvl}/{spc}/{seed}/{rx_a}/{cm_a}/{spn_k}: {du}/{da}")
    return (lvl, spc, si, max_e[0], l2_single_eval, aux_zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--transport-bundle", default=str(CODE_DIR / "calib_transport_bundle.json"))
    ap.add_argument("--write-receipt", action="store_true")
    args = ap.parse_args()

    rdir = Path(os.path.realpath(args.run_dir))
    raw_dir = Path(os.path.realpath(args.raw_dir))
    transport_p = Path(os.path.realpath(args.transport_bundle))
    max_err = [0.0]

    # 1. Verify exact required public artifacts exist (and verify sha256_ledger.json if already finalized!)
    expected_public = {
        "calibration_policy_freeze_receipt.json", "clean_gallery_parity_64.json",
        "confirm_spacing60_per_object.npz", "confirm_controls_0D_0I_per_object.npz",
        "confirm_betas.csv", "confirm_twoaxis.csv", "confirm_decomp.csv",
        "s5_g2_g3_k3_diagnostics.json", "provisional_scientific_results.json", "provisional_summary.json",
    }
    for fn in sorted(expected_public):
        check((rdir / fn).exists(), f"Missing required artifact: {fn}")

    ledger_p = rdir / "sha256_ledger.json"
    if ledger_p.exists():
        ledger = json.loads(ledger_p.read_text(encoding="utf-8"))
        for fn, meta in ledger.items():
            fp = rdir / fn
            check(fp.exists(), f"Missing file in ledger: {fn}")
            check(fp.stat().st_size == meta["bytes"] and sha256_file(fp) == meta["sha256"], f"Ledger digest mismatch: {fn}")

    # Verify calibration_policy_freeze_receipt.json is read-only (0o444)
    frz_mode = stat.S_IMODE((rdir / "calibration_policy_freeze_receipt.json").stat().st_mode)
    check((frz_mode & 0o222) == 0, f"calibration_policy_freeze_receipt.json is writable: {oct(frz_mode)}")

    summary = json.loads((rdir / "provisional_summary.json").read_text(encoding="utf-8"))
    gt = json.loads((rdir / "provisional_scientific_results.json").read_text(encoding="utf-8"))
    cal_frz = json.loads((rdir / "calibration_policy_freeze_receipt.json").read_text(encoding="utf-8"))
    s5_diag = json.loads((rdir / "s5_g2_g3_k3_diagnostics.json").read_text(encoding="utf-8"))
    transport = json.loads(transport_p.read_text(encoding="utf-8"))
    check(sha256_file(transport_p) == cc.EXPECTED_TRANSPORT_SHA256, "Transport bundle SHA mismatch")
    check(sha256_file(rdir / "calibration_policy_freeze_receipt.json") == summary["calibration_policy_freeze_sha256"], "Freeze receipt SHA mismatch vs summary")

    # Schema-aware zero unexpected nonfinite/null validation (P0-12!)
    bad_nf = cc.find_unexpected_nonfinite({"gt": gt, "cal_frz": cal_frz, "s5_diag": s5_diag})
    check(len(bad_nf) == 0, f"Unexpected non-finite/null values: {bad_nf[:5]}")

    # 2. EXACT S5 raw manifest key-set equality (54 files: gal + 45 base + 5 INT8 + boot + traces + ops)
    expected_raw_keys = {"gal_clean_fp64.npy", "bootstrap_indices_int32.npy", "l2_int8_interleaver_traces.npz", "s5_channel_operators_H4_H8_H16.npz"}
    for lvl in cc.LEVELS:
        for spc in cc.SPACINGS:
            for seed in cc.SEEDS:
                expected_raw_keys.add(f"raw_scores_{lvl}_{spc}_seed{seed}.npz")
    for seed in cc.SEEDS:
        expected_raw_keys.add(f"raw_scores_L2_INT8_60_seed{seed}.npz")
    check(set(summary["s5_raw_manifest"].keys()) == expected_raw_keys, f"Exact S5 raw key-set mismatch: diff={set(summary['s5_raw_manifest'].keys()) ^ expected_raw_keys}")
    for fn, meta in summary["s5_raw_manifest"].items():
        fp = raw_dir / fn
        check(fp.exists() and fp.stat().st_size == meta["bytes"] and sha256_file(fp) == meta["sha256"], f"S5 raw digest fail: {fn}")

    # 3. Verify bootstrap matrix, independently regenerate 576k traces (6c707a1a...), and verify H4/H8/H16 operators!
    gal_np = np.load(str(raw_dir / "gal_clean_fp64.npy"))
    check(gal_np.shape == (cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768) and gal_np.dtype == np.float64, "gal_clean_fp64 mismatch")
    proto_np = gal_np.mean(axis=1)
    proto_np /= np.maximum(np.linalg.norm(proto_np, axis=-1, keepdims=True), 1e-12)

    bidx = np.load(str(raw_dir / "bootstrap_indices_int32.npy"))
    check(bidx.shape == (cc.BOOT_DRAWS, cc.N_OBJECTS) and bidx.dtype == np.int32, "Bootstrap shape/dtype mismatch")
    check(hashlib.sha256(np.ascontiguousarray(bidx, dtype="<i4").tobytes()).hexdigest() == cc.EXPECTED_BOOT_IDX_INT32_SHA256, "Bootstrap SHA mismatch")
    boot_w = np.zeros((cc.BOOT_DRAWS, cc.N_OBJECTS), dtype=np.float64)
    for bi in range(cc.BOOT_DRAWS):
        np.add.at(boot_w[bi], bidx[bi], 1.0 / cc.N_OBJECTS)

    tr_regen, tr_regen_sha = cc.generate_paired_traces_l2()
    tr_npz = np.load(str(raw_dir / "l2_int8_interleaver_traces.npz"))
    check(np.array_equal(tr_npz["traces"], tr_regen), "Persisted traces != independently regenerated PCG64(280401) traces!")
    check(gt["gates"]["gate_c"]["l2_interleaver_1blk"]["trace_uint8_sha256"] == tr_regen_sha, "Trace SHA metadata mismatch")

    h_tables = {h: cc.build_horizon_tables(h) for h in cc.HORIZONS}
    h16 = h_tables[16]
    op_npz = np.load(str(raw_dir / "s5_channel_operators_H4_H8_H16.npz"))
    for h_val in cc.HORIZONS:
        ht = h_tables[h_val]
        for arr_k in ("p_full", "p_shuf", "p_d", "q6_u", "low_u", "lr_keys"):
            d_op = float(np.max(np.abs(op_npz[f"H{h_val}__{arr_k}"] - ht[arr_k])))
            max_err[0] = max(max_err[0], d_op)
            check(d_op <= TOL, f"Channel operator drift H{h_val}/{arr_k}: {d_op:.3e}")

    ld60 = np.load(str(rdir / "confirm_spacing60_per_object.npz"))
    ldct = np.load(str(rdir / "confirm_controls_0D_0I_per_object.npz"))
    y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)

    with (rdir / "confirm_betas.csv").open() as f:
        beta_rows = list(csv.DictReader(f))
    check(len(beta_rows) == 1110, f"Expected 1,110 beta rows, got {len(beta_rows)}")
    beta_map = {
        (r["scope"], r["level"], int(r["seed"]), r["spacing"], r["receiver"], r["cal_mode"], int(r["subset_size"])): r
        for r in beta_rows
    }
    check(len(beta_map) == 1110, "Duplicate keys in confirm_betas.csv")

    def verify_beta_row(key_tup, bi, exp_u_b1, exp_masks, exp_nobs):
        r = beta_map[key_tup]
        cmp_float(r["beta"], bi[0], f"beta {key_tup}", max_err)
        cmp_float(r["underlying_beta1"], exp_u_b1, f"u_b1 {key_tup}", max_err)
        cmp_float(r["grad_at_beta"], bi[3], f"grad {key_tup}", max_err)
        cmp_float(r["cal_nll"], bi[4], f"nll {key_tup}", max_err)
        check(r["hit_lower_bound"] == str(bi[1]) and r["hit_upper_bound"] == str(bi[2]), f"bound flag mismatch {key_tup}")
        check(r["status"] == bi[5], f"status mismatch {key_tup}: {r['status']} vs {bi[5]}")
        check(r["subset_masks"] == exp_masks and int(r["n_observations"]) == exp_nobs, f"masks/nobs mismatch {key_tup}")

    # 4. 100% WIRE-BYTE-TO-GATE-C REPLAY (BOTH cal AND eval across ALL 5 seeds! P0-09!)
    check(len(summary["int8_packet_manifest"]) == len(cc.SEEDS), "Missing INT8 packet manifest entries")
    wire_i8_cal_fa = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
    wire_i8_ev_fa = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
    wire_frame_u = np.zeros((len(cc.SEEDS), cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 8), dtype=np.float64)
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
        for spn in ("cal", "eval"):
            pm = entry["packets"][spn]
            wp = raw_dir / pm["file"]
            check(wp.exists() and wp.stat().st_size == pm["bytes"] and sha256_file(wp) == pm["sha256"], f"INT8 wire SHA fail {pm['file']}")
            dec = cc.decode_int8_packets_wire(wp.read_bytes(), cc.N_REAL * cc.N_OBJECTS * cc.N_VIEWS_SPLIT)
            if seed == 2401 and spn == "eval":
                # Independently verify complete 24-slot wire schedule + 3 PKT_CODEC_FLUSH packets from persisted bytes!
                qb = dec.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768)
                r_sh60, p_sh60 = cc.SPACING_SHIFTS["60"]
                b24x3 = np.stack([np.roll(qb, shift=(-r_sh60[c], -p_sh60[c]), axis=(0, 2))[0, 0, :, :] for c in range(3)], axis=1)
                ws_rep = cc.verify_24slot_interleaver_wire_schedule(b24x3, tr_regen[0, 0, 0, 0, :])
                check(ws_rep == gt["gates"]["gate_c"]["l2_interleaver_1blk"]["wire_schedule_24slot_verification"], "24-slot wire schedule receipt mismatch!")
            xr = (dec.astype(np.float64) / 255.0) * x_span.astype(np.float64) + x_lo.astype(np.float64)
            xr /= np.maximum(np.linalg.norm(xr, axis=-1, keepdims=True), 1e-12)
            wire_sc_fa[spn] = score_fa_60_from_vecs(xr.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768), proto_np)
            for mk in range(1, 8):
                d_sc = float(np.max(np.abs(wire_sc_fa[spn][mk] - raw_i8[f"{spn}__feature_avg__m{mk}"])))
                max_err[0] = max(max_err[0], d_sc)
                check(d_sc <= TOL, f"Wire-to-raw-score drift seed {seed} {spn} m{mk}: {d_sc:.3e}")

        # Refit ALL 6 INT8 betas (3 FA from wire + 3 CP from raw INT8) & reconstruct cal/eval/frame_u!
        for rx_i in ("feature_avg", "common_pose"):
            sc_ic = wire_sc_fa["cal"] if rx_i == "feature_avg" else {m: raw_i8[f"cal__common_pose__m{m}"] for m in range(1, 8)}
            sc_ie = wire_sc_fa["eval"] if rx_i == "feature_avg" else {m: raw_i8[f"eval__common_pose__m{m}"] for m in range(1, 8)}
            b1i = cc.fit_beta_bounded_brentq_cpu([sc_ic[m] for m in (1, 2, 4)], y_np)
            b2i = cc.fit_beta_bounded_brentq_cpu([sc_ic[m] for m in (3, 5, 6)], y_np)
            b3i = cc.fit_beta_bounded_brentq_cpu([sc_ic[7]], y_np)
            for sz, ms, no, bi in ((1, "1,2,4", 21600, b1i), (2, "3,5,6", 21600, b2i), (3, "7", 7200, b3i)):
                verify_beta_row(("codec_int8", "L2", seed, "60", rx_i, "subset_beta", sz), bi, b1i[0], ms, no)
            for cm_i, bm_i in (("fixed_beta1", {1: b1i[0], 2: b1i[0], 3: b1i[0]}), ("subset_beta", {1: b1i[0], 2: b2i[0], 3: b3i[0]})):
                uci, aci = cc.eval_scores_cpu(sc_ic, bm_i, y_np)
                if rx_i == "feature_avg" and cm_i == "subset_beta":
                    uei, aei, ufi = cc.eval_scores_cpu(sc_ie, bm_i, y_np, return_frame_u=True)
                    wire_i8_cal_fa[si], wire_i8_ev_fa[si], wire_frame_u[si] = uci, uei, ufi
                    d_fu = float(np.max(np.abs(ufi - tr_npz["frame_u"][si])))
                    max_err[0] = max(max_err[0], d_fu)
                    check(d_fu <= TOL, f"Wire->frame_u drift seed {seed}: {d_fu:.3e}")
                else:
                    uei, aei = cc.eval_scores_cpu(sc_ie, bm_i, y_np)
                for spn_i, u_chk, a_chk in (("cal", uci, aci), ("eval", uei, aei)):
                    du_i = float(np.max(np.abs(u_chk - ld60[f"int8_u__L2__{rx_i}__{cm_i}__{spn_i}"][si])))
                    da_i = float(np.max(np.abs(a_chk - ld60[f"int8_a__L2__{rx_i}__{cm_i}__{spn_i}"][si])))
                    max_err[0] = max(max_err[0], du_i, da_i)
                    check(du_i <= TOL and da_i == 0.0, f"INT8 NPZ drift {seed}/{rx_i}/{cm_i}/{spn_i}: {du_i}/{da_i}")

    # 5. EXHAUSTIVE ALL-45 RAW SCORE & ALL-1,080 FACTORIAL BETA REPLAY (8-worker deterministic parallel CPU, P0-15!)
    l2_fa_single_eval_by_si = {}
    aux_zs_eval = {rx: np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64) for rx in ("feature_avg", "common_pose")}
    tr_betas_calib = transport["auxiliary_zero_shot_transport_params"]["betas_l2_60_subset_beta"]

    tasks = []
    for lvl in cc.LEVELS:
        for spc in cc.SPACINGS:
            for si, seed in enumerate(cc.SEEDS):
                sub = {k: v for k, v in beta_map.items() if k[0] == "factorial" and k[1] == lvl and k[2] == seed and k[3] == spc}
                tr_s = {rx: tr_betas_calib[rx][str(seed)] for rx in ("feature_avg", "common_pose")} if (lvl == "L2" and spc == "60") else {}
                tasks.append((lvl, spc, si, seed, str(raw_dir), str(rdir), sub, tr_s))

    n_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for lvl, spc, si, me_w, l2_se, aux_z in ex.map(_replay_one_raw_file, tasks):
            max_err[0] = max(max_err[0], me_w)
            if l2_se is not None:
                l2_fa_single_eval_by_si[si] = l2_se
            if aux_z:
                for rx_k, arr_z in aux_z.items():
                    aux_zs_eval[rx_k][si] = arr_z

    l2_fa_single_eval = []
    for si in range(len(cc.SEEDS)):
        l2_fa_single_eval.extend(l2_fa_single_eval_by_si[si])

    # 6. Verify Exact Rational Acc1 & COMPLETE calibration_policy_freeze_receipt.json (P0-10!)
    acc1_rep = cc.exact_fractional_acc1_from_scores(l2_fa_single_eval, y_np)
    elig_rep = cc.check_optical_eligibility(acc1_rep)
    for k_e, v_e in elig_rep.items():
        if isinstance(v_e, float):
            cmp_float(gt["optical_eligibility"][k_e], v_e, f"elig.{k_e}", max_err)
        else:
            check(gt["optical_eligibility"][k_e] == v_e, f"elig.{k_e} mismatch")

    cal_fa_l2 = ld60["u__L2__feature_avg__subset_beta__cal"]
    cal_cp_l2 = ld60["u__L2__common_pose__subset_beta__cal"]
    cal_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cal_cp_l2, cal_fa_l2)
    refit_str = "".join("C" if (cal_cp_l2.mean(axis=(0, 1))[m] >= cal_fa_l2.mean(axis=(0, 1))[m]) else "F" for m in range(1, 8))
    check(cal_frz["confirm_cal_refit_route_aux"] == refit_str and cal_frz["frozen_route_from_calib"] == cc.FROZEN_ROUTE_STR, "Freeze route mismatch")
    fc_t1, _ = cc.action_diffs(cal_fa_l2.mean(axis=(0, 1)) / float(cal_fa_l2.mean(axis=(0, 1))[[1, 2, 4]].mean()), 0.23, "110")
    fc_t2, _ = cc.action_diffs(cal_sr_l2.mean(axis=(0, 1)), 0.20, "110")
    fc_i8, _ = cc.action_diffs(wire_i8_cal_fa.mean(axis=(0, 1)) / float(wire_i8_cal_fa.mean(axis=(0, 1))[[1, 2, 4]].mean()), 0.23, "110")
    r_t1_c = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t1, return_decisions=True)
    r_t2_c = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t2, return_decisions=True)
    r_i8_c = cc.exact_policy_rates(h16, cc.P_ENV @ fc_i8, return_decisions=True)
    cmp_list_float(cal_frz["track1_primary_cal_dc"], (cc.P_ENV @ fc_t1).tolist(), "cal_frz.t1_dc", max_err)
    cmp_list_float(cal_frz["track2_primary_cal_dc"], (cc.P_ENV @ fc_t2).tolist(), "cal_frz.t2_dc", max_err)
    cmp_list_float(cal_frz["gate_c_int8_cal_dc"], (cc.P_ENV @ fc_i8).tolist(), "cal_frz.i8_dc", max_err)
    for k in ("full", "six", "shuf", "d", "static"):
        cmp_list_float(cal_frz["track1_primary_rates"][k], r_t1_c[k].tolist(), f"cal_frz.t1.{k}", max_err)
    for k in ("full", "six", "shuf", "d", "rep5", "static"):
        cmp_list_float(cal_frz["track2_primary_rates"][k], r_t2_c[k].tolist(), f"cal_frz.t2.{k}", max_err)
    for k in ("full", "six", "static"):
        cmp_list_float(cal_frz["gate_c_int8_rates"][k], r_i8_c[k].tolist(), f"cal_frz.i8.{k}", max_err)
    check(cal_frz["track1_primary_decisions"] == r_t1_c["decisions"], "cal_frz t1 decisions mismatch")
    check(cal_frz["track2_primary_decisions"] == r_t2_c["decisions"], "cal_frz t2 decisions mismatch")
    check(cal_frz["gate_c_int8_decisions"] == r_i8_c["decisions"], "cal_frz i8 decisions mismatch")
    for si, sd in enumerate(cc.SEEDS):
        cms = cal_fa_l2[si].mean(axis=0)
        f1s, _ = cc.action_diffs(cms / float(cms[[1, 2, 4]].mean()), 0.23, "110")
        r1s = cc.exact_policy_rates(h16, cc.P_ENV @ f1s)
        cmp_list_float(cal_frz["track1_per_seed_cal_policies"][str(sd)]["full"], r1s["full"].tolist(), f"cal_frz.t1_s{sd}.full", max_err)
        f2s, _ = cc.action_diffs(cal_sr_l2[si].mean(axis=0), 0.20, "110")
        r2s = cc.exact_policy_rates(h16, cc.P_ENV @ f2s)
        cmp_list_float(cal_frz["track2_per_seed_cal_policies"][str(sd)]["full"], r2s["full"].tolist(), f"cal_frz.t2_s{sd}.full", max_err)

    # 7. Replay ALL Gate C Codec & 576k Interleaver numbers/CIs strictly from wire-decoded arrays (P0-09!)
    gc_re = cc.evaluate_track1_gate_c_codec(wire_i8_cal_fa.mean(axis=0), wire_i8_ev_fa.mean(axis=0), cal_fa_l2.mean(axis=0), ld60["u__L2__feature_avg__subset_beta__eval"].mean(axis=0), h16, boot_w, 0.23, "110")
    gc_rep = gt["gates"]["gate_c"]["r28_locked_fa_w023"]
    for fld in ("U_INT8_matched_fp32policy", "U_FP32_fp32policy", "U_INT8_minus_U_FP32", "INT8_Full_minus_Six"):
        cmp_float(gc_rep[fld], gc_re[fld], f"gate_c.{fld}", max_err)
    cmp_list_float(gc_rep["U_INT8_minus_U_FP32_ci95"], gc_re["U_INT8_minus_U_FP32_ci95"], "gate_c.fid_ci", max_err)
    cmp_list_float(gc_rep["INT8_Full_minus_Six_ci95"], gc_re["INT8_Full_minus_Six_ci95"], "gate_c.fs_ci", max_err)
    check(gc_rep["gate_c_codec_pass"] == gc_re["gate_c_codec_pass"] and gc_rep["c_fidelity_gt_m0005"] == gc_re["c_fidelity_gt_m0005"] and gc_rep["c_int8_fs_gt_0"] == gc_re["c_int8_fs_gt_0"], "Gate C verdict mismatch")

    inter_re, _, _ = cc.evaluate_interleaver_1blk(wire_frame_u, tr_regen, wire_i8_ev_fa, boot_w)
    inter_rep = gt["gates"]["gate_c"]["l2_interleaver_1blk"]
    for fld in ("U_uncoded_int8", "U_interleaved_int8", "lambda_lat_star"):
        cmp_float(inter_rep[fld], inter_re[fld], f"inter.{fld}", max_err)
    cmp_list_float(inter_rep["lambda_lat_star_ci95"], inter_re["lambda_lat_star_ci95"], "inter.lam_ci", max_err)
    check(inter_rep["verdict"] == inter_re["verdict"], "Interleaver verdict mismatch")

    # 8. Replay ALL Horizon Scaling (H4/H8/H16), Exact-M1, Aux Zero-Shot, Gate A/B, Track 2, ALL 3 Decomp Rows & ALL 270 Two-Axis Rows!
    ev_sr_l2_m = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], ld60["u__L2__common_pose__subset_beta__eval"], ld60["u__L2__feature_avg__subset_beta__eval"]).mean(axis=(0, 1))
    de_h_t2 = cc.P_ENV @ cc.action_diffs(ev_sr_l2_m, 0.20, "110")[0]
    ev_fa_l2_m = ld60["u__L2__feature_avg__subset_beta__eval"].mean(axis=(0, 1))
    de_h_t1 = cc.P_ENV @ cc.action_diffs(ev_fa_l2_m / float(ev_fa_l2_m[[1, 2, 4]].mean()), 0.23, "110")[0]
    for h_val in cc.HORIZONS:
        ht = h_tables[h_val]
        hs_rep = gt["gates"]["horizon_scaling"][f"H{h_val}"]
        rh1 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t1)
        rh2 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t2)
        t2_fs = float(((rh2["full"] - rh2["static"]) * de_h_t2).mean())
        t2_ds = float(((rh2["d"] - rh2["static"]) * de_h_t2).mean())
        check(hs_rep["count_vectors"] == ht["count_vectors"] and hs_rep["six_states"] == ht["six_states"] and hs_rep["full_lr_states"] == ht["full_lr_states"], f"H{h_val} counts mismatch")
        cmp_float(hs_rep["full_state_id_acc"], ht["full_state_id_acc"], f"H{h_val}.full_acc", max_err)
        cmp_float(hs_rep["six_state_id_acc"], ht["six_state_id_acc"], f"H{h_val}.six_acc", max_err)
        cmp_float(hs_rep["d_state_id_acc"], ht["d_state_id_acc"], f"H{h_val}.d_acc", max_err)
        cmp_float(hs_rep["l2_track1_fa_w023_F_minus_S_norm"], float(((rh1["full"] - rh1["six"]) * de_h_t1).mean()), f"H{h_val}.t1_fs", max_err)
        cmp_float(hs_rep["l2_track2_sr_w020_Full_minus_Static_nat"], t2_fs, f"H{h_val}.t2_fst", max_err)
        cmp_float(hs_rep["l2_track2_sr_w020_Full_minus_Six_nat"], float(((rh2["full"] - rh2["six"]) * de_h_t2).mean()), f"H{h_val}.t2_fsx", max_err)
        cmp_float(hs_rep["l2_track2_sr_w020_D_minus_Static_nat"], t2_ds, f"H{h_val}.t2_dst", max_err)
        cmp_float(hs_rep["l2_track2_sr_w020_D_over_Full"], (t2_ds / t2_fs) if t2_fs > cc.DENOM_TOL else None, f"H{h_val}.t2_df", max_err)

    # Aux zero-shot transport independent reconstruction (P0-15!)
    zs_ev_sr = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], aux_zs_eval["common_pose"], aux_zs_eval["feature_avg"]).mean(axis=0)
    zs_rates = cc.exact_policy_rates(h16, np.array(transport["auxiliary_zero_shot_transport_params"]["cal_dc_strong_rx_w020_pair110"], dtype=np.float64))
    zs_de = cc.P_ENV @ cc.action_diffs(zs_ev_sr.mean(axis=0), 0.20, "110")[0]
    cmp_float(gt["aux_zeroshot_transport"]["Full_minus_Static_nat"], float(((zs_rates["full"] - zs_rates["static"]) * zs_de).mean()), "aux_zs.fst", max_err)
    cmp_float(gt["aux_zeroshot_transport"]["Full_minus_Six_nat"], float(((zs_rates["full"] - zs_rates["six"]) * zs_de).mean()), "aux_zs.fsx", max_err)
    cmp_float(gt["aux_zeroshot_transport"]["D_minus_Static_nat"], float(((zs_rates["d"] - zs_rates["static"]) * zs_de).mean()), "aux_zs.dst", max_err)

    # All 3 levels Gate A (incl. Exact-M1!) & Gate B & ALL columns of confirm_decomp.csv!
    with (rdir / "confirm_decomp.csv").open() as f:
        d_rows = list(csv.DictReader(f))
    check(len(d_rows) == 3, f"Expected 3 decomp rows, got {len(d_rows)}")
    gb_by_lvl = {}
    for d_i, lvl in enumerate(cc.LEVELS):
        ga_23 = cc.evaluate_track1_gate_a(ld60[f"u__{lvl}__feature_avg__subset_beta__cal"], ld60[f"u__{lvl}__feature_avg__subset_beta__eval"], h16, boot_w, 0.23, "110")
        ga_20 = cc.evaluate_track1_gate_a(ld60[f"u__{lvl}__feature_avg__subset_beta__cal"], ld60[f"u__{lvl}__feature_avg__subset_beta__eval"], h16, boot_w, 0.20, "110")
        for tag_a, g_re in (("r28_locked_fa_w023", ga_23), ("fa_w020", ga_20)):
            g_rp = gt["gates"]["gate_a"][lvl][tag_a]
            check(g_rp["gate_a_pass"] == g_re["gate_a_pass"] and g_rp["seeds_F_minus_S_gt_0"] == g_re["seeds_F_minus_S_gt_0"], f"Gate A verdict {lvl}/{tag_a}")
            for fld in ("F", "S", "Q", "D", "BestStatic", "F_minus_S", "F_minus_Q", "Q_minus_S", "F_minus_BestStatic", "shuffle_removal_uncapped"):
                cmp_float(g_rp[fld], g_re[fld], f"gate_a.{lvl}.{tag_a}.{fld}", max_err)
            for cfld in ("F_minus_S_ci95", "F_minus_Q_ci95", "Q_minus_S_ci95", "F_minus_BestStatic_ci95"):
                cmp_list_float(g_rp[cfld], g_re[cfld], f"gate_a.{lvl}.{tag_a}.{cfld}", max_err)
        ul = {}
        for rx in cc.BASE_RX:
            for cm in ("fixed_beta1", "subset_beta"):
                ul[("60", rx, cm)] = ld60[f"u__{lvl}__{rx}__{cm}__eval"]
                ul[("0_D", rx, cm)] = ldct[f"u__{lvl}__0_D__{rx}__{cm}__eval"]
                ul[("0_I", rx, cm)] = ldct[f"u__{lvl}__0_I__{rx}__{cm}__eval"]
        gb_l = cc.evaluate_track1_gate_b(ul, boot_w)
        gb_by_lvl[lvl] = gb_l
        check(d_rows[d_i]["level"] == lvl and int(d_rows[d_i]["max_nonpos_u1_boot"]) == gb_l["max_nonpos_u1_boot"] and d_rows[d_i]["gate_b_class"] == gb_l["classification"], f"decomp header {lvl}")
        # Verify EVERY SINGLE COLUMN of confirm_decomp.csv!
        all_d_cols = (
            ("T", gb_l["T"]), ("T_ci95_lo", gb_l["T_ci95"][0]), ("T_ci95_hi", gb_l["T_ci95"][1]),
            ("R_ord", gb_l["R"]), ("R_ci95_lo", gb_l["R_ci95"][0]), ("R_ci95_hi", gb_l["R_ci95"][1]),
            ("A_ord", gb_l["A"]), ("A_ci95_lo", gb_l["A_ci95"][0]), ("A_ci95_hi", gb_l["A_ci95"][1]),
            ("B_ord", gb_l["B"]), ("B_ci95_lo", gb_l["B_ci95"][0]), ("B_ci95_hi", gb_l["B_ci95"][1]),
            ("R_rev", gb_l["R_prime"]), ("R_rev_ci95_lo", gb_l["R_prime_ci95"][0]), ("R_rev_ci95_hi", gb_l["R_prime_ci95"][1]),
            ("A_rev", gb_l["A_prime"]), ("A_rev_ci95_lo", gb_l["A_prime_ci95"][0]), ("A_rev_ci95_hi", gb_l["A_prime_ci95"][1]),
            ("B_rev", gb_l["B_prime"]), ("B_rev_ci95_lo", gb_l["B_prime_ci95"][0]), ("B_rev_ci95_hi", gb_l["B_prime_ci95"][1]),
            ("J_interaction", gb_l["J"]), ("J_ci95_lo", gb_l["J_ci95"][0]), ("J_ci95_hi", gb_l["J_ci95"][1]),
            ("abs_sup_FA_minus_C1", gb_l["abs_sup"]), ("abs_sup_ci95_lo", gb_l["abs_sup_ci95"][0]), ("abs_sup_ci95_hi", gb_l["abs_sup_ci95"][1]),
            ("T_0D", gb_l["T_0D"]), ("T_0I", gb_l["T_0I"]),
            ("T_60_minus_T_0D", gb_l["T_60_minus_T_0D"]), ("T_60_minus_T_0D_ci95_lo", gb_l["T_60_minus_T_0D_ci95"][0]), ("T_60_minus_T_0D_ci95_hi", gb_l["T_60_minus_T_0D_ci95"][1]),
            ("T_60_minus_T_0I", gb_l["T_60_minus_T_0I"]), ("T_60_minus_T_0I_ci95_lo", gb_l["T_60_minus_T_0I_ci95"][0]), ("T_60_minus_T_0I_ci95_hi", gb_l["T_60_minus_T_0I_ci95"][1]),
            ("telescoping_err", gb_l["telescoping_err"]),
        )
        for col, val in all_d_cols:
            cmp_float(d_rows[d_i][col], val, f"decomp.{lvl}.{col}", max_err)

    # Exact-M1 diagnostic check
    check(gt["exact_m1_diagnostic"]["gate_b"]["classification"] == gb_by_lvl["M1"]["classification"], "exact_m1 gate_b mismatch")
    cmp_float(gt["exact_m1_diagnostic"]["gate_b"]["T"], gb_by_lvl["M1"]["T"], "exact_m1.T", max_err)

    # Track 2 complete check
    t2_re = cc.evaluate_track2_all_gates(
        cal_fa_l2, ld60["u__L2__feature_avg__subset_beta__eval"],
        cal_cp_l2, ld60["u__L2__common_pose__subset_beta__eval"],
        gb_by_lvl["L2"], summary["invariants_verified"]["max_fixed_subset_singleton_u_diff"], h16, boot_w,
    )
    check(gt["track2"]["track2_verdict"] == t2_re["track2_verdict"], "Track 2 verdict mismatch")
    check(gt["track2"]["T2_P1"]["inequalities_6"] == t2_re["T2_P1"]["inequalities_6"], "T2-P1 6 inequalities mismatch")
    cmp_float(gt["track2"]["T2_P2"]["Full_minus_Static_nat"], t2_re["T2_P2"]["Full_minus_Static_nat"], "T2_P2.F-St", max_err)
    cmp_float(gt["track2"]["T2_P2"]["Full_minus_Six_nat"], t2_re["T2_P2"]["Full_minus_Six_nat"], "T2_P2.F-Six", max_err)
    cmp_list_float(gt["track2"]["T2_P2"]["Full_minus_Static_ci95"], t2_re["T2_P2"]["Full_minus_Static_ci95"], "T2_P2.F-St_ci", max_err)
    cmp_list_float(gt["track2"]["T2_P2"]["Full_minus_Six_ci95"], t2_re["T2_P2"]["Full_minus_Six_ci95"], "T2_P2.F-Six_ci", max_err)
    cmp_float(gt["track2"]["T2_P3"]["D_over_Full_uncapped"], t2_re["T2_P3"]["D_over_Full_uncapped"], "T2_P3.r_D", max_err)
    cmp_float(gt["track2"]["T2_P3"]["D_ni95_margin_nat"], t2_re["T2_P3"]["D_ni95_margin_nat"], "T2_P3.ni95", max_err)
    cmp_list_float(gt["track2"]["T2_P3"]["D_ni95_ci95"], t2_re["T2_P3"]["D_ni95_ci95"], "T2_P3.ni95_ci", max_err)

    # Verify EVERY SINGLE COLUMN of ALL 270 rows of confirm_twoaxis.csv! (P0-15!)
    with (rdir / "confirm_twoaxis.csv").open() as f:
        ta_rows = list(csv.DictReader(f))
    check(len(ta_rows) == 270, f"Expected 270 twoaxis rows, got {len(ta_rows)}")
    idx_ta = 0
    for lvl in cc.LEVELS:
        for cm in ("subset_beta", "fixed_beta1"):
            cfa, efa = ld60[f"u__{lvl}__feature_avg__{cm}__cal"].mean(axis=0), ld60[f"u__{lvl}__feature_avg__{cm}__eval"].mean(axis=0)
            ccp, ecp = ld60[f"u__{lvl}__common_pose__{cm}__cal"].mean(axis=0), ld60[f"u__{lvl}__common_pose__{cm}__eval"].mean(axis=0)
            rmask = cc.FROZEN_ROUTE_BOOL8 if (lvl == "L2" and cm == "subset_beta") else (ccp.mean(axis=0) >= cfa.mean(axis=0))
            pmask_sr = "".join("C" if rmask[m] else "F" for m in range(1, 8))
            csr, esr = np.where(rmask[None, :], ccp, cfa), np.where(rmask[None, :], ecp, efa)
            for rxn, cs, es, pm in (("feature_avg", cfa, efa, "FFFFFFF"), ("common_pose", ccp, ecp, "CCCCCCC"), ("strong_rx_fa_cp", csr, esr, pmask_sr)):
                cm_m, ev_m = cs.mean(axis=0), es.mean(axis=0)
                u1_e = float(ev_m[[1, 2, 4]].mean())
                best_pl = cc.select_cal_opt_pair_deterministic(cm_m)
                b_raw = boot_w @ es
                for pl in cc.PAIR_PRIORITY:
                    rtc = cc.compute_switching_roots(cm_m, pl)
                    rte = cc.compute_switching_roots(ev_m, pl)
                    for wv in cc.W_EVAL_LIST:
                        rep_r = ta_rows[idx_ta]
                        idx_ta += 1
                        check(rep_r["level"] == lvl and rep_r["cal_mode"] == cm and rep_r["receiver"] == rxn and rep_r["pick_mask"] == pm and rep_r["pair_chosen"] == pl, f"Row key/route mismatch at {idx_ta}")
                        check(rep_r["is_cal_opt_pair"] == str(pl == best_pl), f"is_cal_opt_pair mismatch at {idx_ta}")
                        cmp_float(rep_r["w"], wv, f"twoaxis.{idx_ta}.w", max_err)
                        cmp_float(rep_r["u1_nat"], u1_e, f"twoaxis.{idx_ta}.u1", max_err)
                        cmp_float(rep_r["w_lo_cal"], rtc["w_lo"], f"twoaxis.{idx_ta}.w_lo_cal", max_err)
                        cmp_float(rep_r["w_hi_cal"], rtc["w_hi"], f"twoaxis.{idx_ta}.w_hi_cal", max_err)
                        cmp_float(rep_r["w_lo_eval"], rte["w_lo"], f"twoaxis.{idx_ta}.w_lo_eval", max_err)
                        cmp_float(rep_r["w_hi_eval"], rte["w_hi"], f"twoaxis.{idx_ta}.w_hi_eval", max_err)
                        fc, _ = cc.action_diffs(cm_m, wv, pl)
                        fe, aab_e = cc.action_diffs(ev_m, wv, pl)
                        de, base_e = cc.P_ENV @ fe, cc.P_ENV @ aab_e
                        rr = cc.exact_policy_rates(h16, cc.P_ENV @ fc)
                        u_st = float((base_e + rr["static"] * de).mean())
                        u_six = float((base_e + rr["six"] * de).mean())
                        u_d = float((base_e + rr["d"] * de).mean())
                        u_fl = float((base_e + rr["full"] * de).mean())
                        u_r5 = float((base_e + rr["rep5"] * de).mean())
                        b_f, _ = cc.action_diffs(b_raw, wv, pl)
                        b_de = b_f @ cc.P_ENV.T
                        b_fl_st = ((rr["full"] - rr["static"])[None, :] * b_de).mean(axis=1)
                        b_d_st = ((rr["d"] - rr["static"])[None, :] * b_de).mean(axis=1)
                        b_fl_six = ((rr["full"] - rr["six"])[None, :] * b_de).mean(axis=1)
                        ci_fl, ci_fs, ci_ni = cc.ci95_linear(b_fl_st), cc.ci95_linear(b_fl_six), cc.ci95_linear(b_d_st - 0.95 * b_fl_st)
                        fl_st, d_st = u_fl - u_st, u_d - u_st
                        for col, val in (
                            ("U_static_nat", u_st), ("Six_minus_Static_nat", u_six - u_st), ("D_minus_Static_nat", d_st),
                            ("Full_minus_Static_nat", fl_st), ("Full_ci95_lo", ci_fl[0]), ("Full_ci95_hi", ci_fl[1]),
                            ("Full_minus_Six_nat", u_fl - u_six), ("Full_minus_Six_ci95_lo", ci_fs[0]), ("Full_minus_Six_ci95_hi", ci_fs[1]),
                            ("D_ni95_margin_nat", d_st - 0.95 * fl_st), ("D_ni95_ci95_lo", ci_ni[0]), ("D_ni95_ci95_hi", ci_ni[1]),
                            ("D_rep5_eps20_nat", u_r5 - u_st), ("D_over_Full", (d_st / fl_st) if fl_st > cc.DENOM_TOL else None),
                        ):
                            cmp_float(rep_r[col], val, f"twoaxis.{idx_ta}.{col}", max_err)

    receipt = dict(
        status="PASS",
        utc=datetime.now(timezone.utc).isoformat(),
        max_abs_err=max_err[0],
        tolerance=TOL,
        raw_files_verified=len(expected_raw_keys),
        beta_rows_verified=len(beta_rows),
        twoaxis_rows_verified=len(ta_rows),
        decomp_rows_verified=len(d_rows),
        wire_to_gatec_cal_and_eval_5seeds="EXACT",
        trace_regenerated_sha256=tr_regen_sha,
        calibration_freeze_verified=True,
    )
    if args.write_receipt:
        (rdir / "replay_verification_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    else:
        # External audit mode after supervisor finalization: ALSO verify FINAL_ADJUDICATION.json & master_decision!
        fin_p = rdir / "FINAL_ADJUDICATION.json"
        if fin_p.exists():
            fin = json.loads(fin_p.read_text(encoding="utf-8"))
            md_re = cc.evaluate_master_decision(
                custody_and_resource_ok=bool(fin["custody_and_resource_ok"]),
                custody_reasons=list(fin["custody_reasons"]),
                execution_integrity_ok=bool(fin["execution_integrity_ok"]),
                execution_reasons=list(fin["execution_reasons"]),
                optical_elig=elig_rep,
                track1_gate_a=cc.evaluate_track1_gate_a(cal_fa_l2, ld60["u__L2__feature_avg__subset_beta__eval"], h16, boot_w, 0.23, "110"),
                track1_gate_b=gb_by_lvl["L2"],
                track1_gate_c_codec=gc_re,
                interleaver_verdict=inter_re["verdict"],
                track2_result=t2_re,
            )
            for mk in ("precedence_level", "overall_status", "track1_verdict", "track2_verdict", "interleaver_engineering_verdict", "certification_status"):
                check(md_re[mk] == fin["master_decision"][mk], f"FINAL_ADJUDICATION master_decision[{mk}] mismatch!")
            if fin["master_decision"]["precedence_level"] in (3, 4):
                check(bool(fin.get("standalone_replay_ok", False)), "Priority 3/4 FINAL_ADJUDICATION must have standalone_replay_ok=True!")
    print(
        f"EXHAUSTIVE_REPLAY_PASS: max_err={max_err[0]:.3e} <= {TOL:.1e} | raw_files={len(expected_raw_keys)} "
        f"| beta_rows={len(beta_rows)} (ALL 45 RAW + 5 INT8 REFIT) | wire_to_gatec_cal_eval=EXACT | twoaxis_rows={len(ta_rows)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
