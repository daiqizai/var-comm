#!/usr/bin/env python3
"""
Exhaustive 100%-Field Full-Tree Standalone Fresh-Disk Replayer (`R49-QUAL3`).
Permanently closes P0-06, P0-07, P0-09, P0-10, P0-12, P0-15, P0-17:
  1. Verifies exact expected file sets in `child_artifacts/` and (when finalized) `sha256_ledger.json`!
  2. Verifies exact mode `0o444` on BOTH `calibration_policy_freeze_receipt.json` AND `confirm_betas.csv`!
  3. Replays ALL 5 seeds x (cal + eval) INT8 wire streams (`10` `.wire.bin` + `5` `meta.bin`) -> CRC32 ->
     dequant -> BOTH `feature_avg` AND `common_pose` raw scores -> ALL `30` INT8 betas -> `frame_u` ->
     ALL `24,000` bursts wire schedule (`576,000` slots, `72,000` flush slots, `0` mismatches)!
  4. Runs 16-worker parallel replay across ALL `45` raw score files using the SINGLE canonical
     `confirm_core_v3.fit_beta_bounded_brentq_cpu` -> refits & verifies ALL `1,110` rows of
     `confirm_betas.csv` + ALL `450` NPZ arrays!
  5. Independently reconstructs 100% of:
       - `calibration_policy_freeze_receipt.json` (full tree!)
       - `s5_g2_g3_k3_diagnostics.json` (all 36 R28 incremental g2/g3/kappa3 rows!)
       - `provisional_scientific_results.json` (100% of every gate, Track 1, Track 2, H4/8/16, M1, aux!)
       - ALL `3` `confirm_decomp.csv` rows & ALL `270` `confirm_twoaxis.csv` rows (every column!)
     and enforces `confirm_core_v3.assert_tree_equal(..., tol=1e-12)` — ZERO unverified fields possible!
  6. Verifies complete `supervisor_receipts.jsonl` hash chain (`GENESIS` -> monotonic `entry_sha256` ->
     `PREEXEC_MOUNTS_VERIFIED` -> `CAL_POLICY_FREEZE_ATTESTED` -> `STAGE_S1..S4_COMPLETED`) and
     MANDATORY `FINAL_ADJUDICATION.json` in external audit mode!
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
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
PY_OVERLAY = Path("<PRIVATE_CACHE>/py_overlay_r19")
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

import numpy as np
import confirm_core_v3 as cc

TOL = 1e-12

EXPECTED_CHILD_PUBLIC_FILES = frozenset({
    "calibration_policy_freeze_receipt.json",
    "clean_gallery_parity_64.json",
    "confirm_betas.csv",
    "confirm_controls_0D_0I_per_object.npz",
    "confirm_decomp.csv",
    "confirm_spacing60_per_object.npz",
    "confirm_twoaxis.csv",
    "provisional_scientific_results.json",
    "provisional_summary.json",
    "s5_g2_g3_k3_diagnostics.json",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def cmp_float(a, b, label, max_err):
    if b is None:
        check(a in (None, "", "None"), f"Expected null at {label}, got {a!r}")
        return
    check(a not in (None, "", "None"), f"Unexpected null at {label}, expected {b}")
    fa, fb = float(a), float(b)
    check(math.isfinite(fa) and math.isfinite(fb), f"Non-finite at {label}: {a} vs {b}")
    d = abs(fa - fb)
    max_err[0] = max(max_err[0], d)
    check(d <= TOL, f"Replay drift at {label}: reported={fa:.16g} replayed={fb:.16g} diff={d:.3e} > {TOL:.1e}")


def score_fa_and_cp_60_from_vecs(q_4d: np.ndarray, gal_np: np.ndarray, proto_np: np.ndarray):
    """Independently compute BOTH feature_avg AND common_pose 60-deg scores from wire-decoded dequantized vectors!"""
    r_sh, p_sh = cc.SPACING_SHIFTS["60"]
    vf = [q_4d if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(q_4d, shift=(-r_sh[j], -p_sh[j]), axis=(0, 2)) for j in range(3)]
    sc_fa = {}
    for m in range(1, 8):
        act = np.flatnonzero(cc.M_ARR[m])
        f = vf[act[0]] if len(act) == 1 else sum(vf[j] for j in act)
        f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
        sc_fa[m] = f.reshape(-1, 768) @ proto_np.T

    dp = (1.0 - (q_4d.reshape(-1, 768) @ gal_np.reshape(-1, 768).T)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
    vs = [dp if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(dp, shift=(-r_sh[j], -p_sh[j], -p_sh[j]), axis=(0, 2, 4)) for j in range(3)]
    sc_cp = {}
    for m in range(1, 8):
        act = np.flatnonzero(cc.M_ARR[m])
        dm = vs[act[0]] if len(act) == 1 else (sum(vs[j] for j in act) / float(len(act)))
        sc_cp[m] = -dm.min(axis=4).reshape(-1, cc.N_OBJECTS)
    return sc_fa, sc_cp


def verify_supervisor_hash_chain(sup_dir: Path, expect_complete: bool, expected_freeze_sha: str, expected_betas_sha: str) -> dict:
    """Independently verify complete supervisor_receipts.jsonl hash chain, monotonicity, pre-exec mounts & freeze order!"""
    rp = sup_dir / "supervisor_receipts.jsonl"
    check(rp.exists(), f"Missing supervisor_receipts.jsonl in {sup_dir}")
    lines = [ln for ln in rp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    check(len(lines) >= 6, f"Supervisor chain too short: {len(lines)}")
    prev = "GENESIS"
    prev_seq = 0
    prev_mono = -1.0
    events = {}
    event_order = []
    for ln in lines:
        rec = json.loads(ln)
        got_sha = rec.pop("entry_sha256")
        check(rec["prev_sha256"] == prev, f"Broken prev_sha256 at seq {rec.get('seq')}")
        check(rec["seq"] == prev_seq + 1, f"Non-sequential seq {rec.get('seq')}")
        mono = float(rec["mono_s"])
        check(math.isfinite(mono) and mono >= prev_mono - 1e-9, f"Non-monotonic mono_s at seq {rec['seq']}")
        raw = json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8")
        calc_sha = hashlib.sha256(raw).hexdigest()
        check(calc_sha == got_sha, f"Tampered supervisor receipt digest at seq {rec['seq']} ({rec['event']})")
        prev = got_sha
        prev_seq = rec["seq"]
        prev_mono = mono
        ev = rec["event"]
        events[ev] = rec
        event_order.append(ev)

    for req_ev in ("SUPERVISOR_START", "PREEXEC_MOUNTS_VERIFIED", "STAGE_S1_COMPLETED", "CAL_POLICY_FREEZE_ATTESTED", "STAGE_S2_COMPLETED", "STAGE_S3_COMPLETED", "STAGE_S4_COMPLETED"):
        check(req_ev in events, f"Missing mandatory supervisor event: {req_ev}")
    # Verify strict causal ordering: PREEXEC_MOUNTS < S1 < CAL_FREEZE < S2 < S3 < S4!
    idx_ev = {ev: event_order.index(ev) for ev in ("SUPERVISOR_START", "PREEXEC_MOUNTS_VERIFIED", "STAGE_S1_COMPLETED", "CAL_POLICY_FREEZE_ATTESTED", "STAGE_S2_COMPLETED", "STAGE_S3_COMPLETED", "STAGE_S4_COMPLETED")}
    check(idx_ev["SUPERVISOR_START"] < idx_ev["PREEXEC_MOUNTS_VERIFIED"] < idx_ev["STAGE_S1_COMPLETED"] < idx_ev["CAL_POLICY_FREEZE_ATTESTED"] < idx_ev["STAGE_S2_COMPLETED"] < idx_ev["STAGE_S3_COMPLETED"] < idx_ev["STAGE_S4_COMPLETED"],
          f"Invalid supervisor event causal ordering: {idx_ev}")
    # Verify exact 0o444 mode & both digests in CAL_POLICY_FREEZE_ATTESTED!
    frz_pay = events["CAL_POLICY_FREEZE_ATTESTED"]["payload"]
    check(frz_pay["mode_octal"] == "0o444" and frz_pay["betas_mode_octal"] == "0o444", f"Freeze attestation mode != 0o444: {frz_pay}")
    check(frz_pay["sha256"] == expected_freeze_sha and frz_pay["betas_csv_sha256"] == expected_betas_sha, "Freeze attestation digest mismatch!")
    if expect_complete:
        check("SUPERVISOR_COMPLETE" in events, "Missing SUPERVISOR_COMPLETE in finalized audit mode!")
    return dict(entries=len(lines), head_sha256=prev, events=events)


def _replay_one_raw_file(args_tup):
    """Worker: independently refit ALL 24 beta rows & reconstruct ALL 12 (cal,eval) arrays for one (lvl, spc, seed)."""
    lvl, spc, si, seed, raw_dir_s, child_dir_s, sub_beta_map, tr_betas_s = args_tup
    raw_dir = Path(raw_dir_s)
    child_dir = Path(child_dir_s)
    y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)
    rf = np.load(str(raw_dir / f"raw_scores_{lvl}_{spc}_seed{seed}.npz"))
    npz_path = child_dir / ("confirm_spacing60_per_object.npz" if spc == "60" else "confirm_controls_0D_0I_per_object.npz")
    ld = np.load(str(npz_path))
    me = [0.0]

    def get_sc(spn, rx_s, mk):
        if rx_s == "wrong_pose" and (spc != "60" or mk in (1, 2, 4)):
            return rf[f"{spn}__common_pose__m{mk}"]
        if rx_s == "indep_pose" and (spc == "0_D" or mk in (1, 2, 4)):
            return rf[f"{spn}__common_pose__m{mk}"]
        return rf[f"{spn}__{rx_s}__m{mk}"]

    def v_beta(kt, bi, u_b1, masks, nobs):
        r = sub_beta_map[kt]
        cmp_float(r["beta"], bi[0], f"beta {kt}", me)
        cmp_float(r["underlying_beta1"], u_b1, f"u_b1 {kt}", me)
        cmp_float(r["grad_at_beta"], bi[3], f"grad {kt}", me)
        cmp_float(r["cal_nll"], bi[4], f"nll {kt}", me)
        check(r["hit_lower_bound"] == str(bi[1]) and r["hit_upper_bound"] == str(bi[2]), f"bound flag mismatch {kt}")
        check(r["status"] == bi[5], f"status mismatch {kt}: {r['status']} vs {bi[5]}")
        check(r["subset_masks"] == masks and int(r["n_observations"]) == nobs, f"masks/nobs mismatch {kt}")

    def npz_k(kind, rx, cm, spn):
        return f"{kind}__{lvl}__{rx}__{cm}__{spn}" if spc == "60" else f"{kind}__{lvl}__{spc}__{rx}__{cm}__{spn}"

    sc_cp_cal = {m: get_sc("cal", "common_pose", m) for m in range(1, 8)}
    sc_cp_ev = {m: get_sc("eval", "common_pose", m) for m in range(1, 8)}
    b1_cp = None
    cp_fit_cache = None
    cp_eval_cache = {}
    u_out = {}
    max_sing_u = 0.0

    for rx in cc.BASE_RX:
        sc_c = sc_cp_cal if rx == "common_pose" else {m: get_sc("cal", rx, m) for m in range(1, 8)}
        sc_e = sc_cp_ev if rx == "common_pose" else {m: get_sc("eval", rx, m) for m in range(1, 8)}
        same_as_cp = (rx == "wrong_pose" and spc != "60") or (rx == "indep_pose" and spc == "0_D")
        if same_as_cp and cp_fit_cache is not None:
            b1i, b2i, b3i = cp_fit_cache
        else:
            b1i = cp_fit_cache[0] if (rx in ("wrong_pose", "indep_pose") and cp_fit_cache is not None) else cc.fit_beta_bounded_brentq_cpu([sc_c[m] for m in (1, 2, 4)], y_np)
            b2i = cc.fit_beta_bounded_brentq_cpu([sc_c[m] for m in (3, 5, 6)], y_np)
            b3i = cc.fit_beta_bounded_brentq_cpu([sc_c[7]], y_np)
        if rx == "common_pose":
            b1_cp = b1i[0]
            cp_fit_cache = (b1i, b2i, b3i)
        v_beta(("factorial", lvl, seed, spc, rx, "fixed_beta1", 1), b1i, b1i[0], "1,2,4", 21600)
        for sz, ms, no, bi in ((1, "1,2,4", 21600, b1i), (2, "3,5,6", 21600, b2i), (3, "7", 7200, b3i)):
            v_beta(("factorial", lvl, seed, spc, rx, "subset_beta", sz), bi, b1i[0], ms, no)

        b_maps = {"fixed_beta1": {1: b1i[0], 2: b1i[0], 3: b1i[0]}, "subset_beta": {1: b1i[0], 2: b2i[0], 3: b3i[0]}}
        for spn, sc_d in (("cal", sc_c), ("eval", sc_e)):
            for cm_k, bm in b_maps.items():
                if same_as_cp and (spn, cm_k) in cp_eval_cache:
                    u_c, a_c = cp_eval_cache[(spn, cm_k)]
                else:
                    u_c, a_c = cc.eval_scores_cpu(sc_d, bm, y_np)
                    if rx == "common_pose":
                        cp_eval_cache[(spn, cm_k)] = (u_c, a_c)
                du = float(np.max(np.abs(u_c - ld[npz_k("u", rx, cm_k, spn)][si])))
                da = float(np.max(np.abs(a_c - ld[npz_k("a", rx, cm_k, spn)][si])))
                me[0] = max(me[0], du, da)
                check(du <= TOL and da == 0.0, f"NPZ drift {lvl}/{spc}/{seed}/{rx}/{cm_k}/{spn}: {du}/{da}")
                u_out[(rx, cm_k, spn)] = u_c
            max_sing_u = max(max_sing_u, float(np.max(np.abs(u_out[(rx, "fixed_beta1", spn)][:, [1, 2, 4]] - u_out[(rx, "subset_beta", spn)][:, [1, 2, 4]]))))

    # Alt-pooling receivers
    sc_c_lp, sc_c_la = cc.alt_pool_from_cp_cpu(sc_cp_cal, b1_cp)
    sc_e_lp, sc_e_la = cc.alt_pool_from_cp_cpu(sc_cp_ev, b1_cp)
    for rx_a, scc, sce in (("log_opinion_pool", sc_c_lp, sc_e_lp), ("late_probability", sc_c_la, sc_e_la)):
        g1 = cc.fit_beta_bounded_brentq_cpu([scc[m] for m in (1, 2, 4)], y_np)
        g2 = cc.fit_beta_bounded_brentq_cpu([scc[m] for m in (3, 5, 6)], y_np)
        g3 = cc.fit_beta_bounded_brentq_cpu([scc[7]], y_np)
        g1_at1, nll_at1 = cc.grad_nll_at_1_cpu([scc[m] for m in (1, 2, 4)], y_np)
        v_beta(("factorial", lvl, seed, spc, rx_a, "fixed_beta1", 1), (1.0, False, False, g1_at1, nll_at1, "FIXED_OUTER_GAMMA_1"), b1_cp, "1,2,4", 21600)
        for sz, ms, no, bi in ((1, "1,2,4", 21600, g1), (2, "3,5,6", 21600, g2), (3, "7", 7200, g3)):
            v_beta(("factorial", lvl, seed, spc, rx_a, "subset_beta", sz), bi, b1_cp, ms, no)
        for spn, sc_d in (("cal", scc), ("eval", sce)):
            for cm_k, bm in (("fixed_beta1", {1: 1.0, 2: 1.0, 3: 1.0}), ("subset_beta", {1: g1[0], 2: g2[0], 3: g3[0]})):
                u_c, a_c = cc.eval_scores_cpu(sc_d, bm, y_np)
                du = float(np.max(np.abs(u_c - ld[npz_k("u", rx_a, cm_k, spn)][si])))
                da = float(np.max(np.abs(a_c - ld[npz_k("a", rx_a, cm_k, spn)][si])))
                me[0] = max(me[0], du, da)
                check(du <= TOL and da == 0.0, f"Alt NPZ drift {lvl}/{spc}/{seed}/{rx_a}/{cm_k}/{spn}: {du}/{da}")
                u_out[(rx_a, cm_k, spn)] = u_c

    l2_sing = [rf[f"eval__feature_avg__m{mk}"] for mk in (1, 2, 4)] if (lvl == "L2" and spc == "60") else None
    aux_zs = {}
    if lvl == "L2" and spc == "60":
        for rx_tr in ("feature_avg", "common_pose"):
            bm_tr = {int(k): float(v) for k, v in tr_betas_s[rx_tr].items()}
            sc_tr = {m: get_sc("eval", rx_tr, m) for m in range(1, 8)}
            aux_zs[rx_tr], _ = cc.eval_scores_cpu(sc_tr, bm_tr, y_np)
    return (lvl, spc, si, me[0], max_sing_u, u_out, l2_sing, aux_zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempt-dir", required=True, help="Attempt directory containing child_artifacts/ and supervisor_custody/")
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--transport-bundle", default=str(CODE_DIR / "calib_transport_bundle.json"))
    ap.add_argument("--write-receipt", action="store_true", help="Supervisor internal call before FINAL_ADJUDICATION; writes replay receipt & replayed scientific objects to supervisor_custody/")
    args = ap.parse_args()

    att_dir = Path(os.path.realpath(args.attempt_dir))
    cdir = att_dir / "child_artifacts"
    sdir = att_dir / "supervisor_custody"
    raw_dir = Path(os.path.realpath(args.raw_dir))
    transport_p = Path(os.path.realpath(args.transport_bundle))
    max_err = [0.0]

    # 1. Exact child artifact presence & exact 0o444 permissions on freeze & betas CSV!
    check(cdir.is_dir() and sdir.is_dir(), f"Missing child_artifacts/ or supervisor_custody/ in {att_dir}")
    actual_child_public = {p.name for p in cdir.iterdir() if p.is_file() and (not p.name.startswith("."))}
    check(actual_child_public == EXPECTED_CHILD_PUBLIC_FILES, f"Unexpected child_artifacts file set: diff={actual_child_public ^ EXPECTED_CHILD_PUBLIC_FILES}")

    frz_p = cdir / "calibration_policy_freeze_receipt.json"
    betas_p = cdir / "confirm_betas.csv"
    check(stat.S_IMODE(frz_p.stat().st_mode) == 0o444, f"Freeze receipt mode != 0o444: {oct(stat.S_IMODE(frz_p.stat().st_mode))}")
    check(stat.S_IMODE(betas_p.stat().st_mode) == 0o444, f"confirm_betas.csv mode != 0o444: {oct(stat.S_IMODE(betas_p.stat().st_mode))}")

    frz_sha = sha256_file(frz_p)
    betas_sha = sha256_file(betas_p)

    # In finalized external audit mode (--write-receipt NOT set), REQUIRE FINAL_ADJUDICATION.json & full exact sha256_ledger.json!
    if not args.write_receipt:
        led_p = sdir / "sha256_ledger.json"
        fin_p = sdir / "FINAL_ADJUDICATION.json"
        check(led_p.exists() and fin_p.exists(), "Finalized audit mode requires FINAL_ADJUDICATION.json and sha256_ledger.json in supervisor_custody/!")
        ledger = json.loads(led_p.read_text(encoding="utf-8"))
        # Verify exact ledger key-set equals all child_artifacts + all finalized supervisor_custody files (excluding ledger itself)
        exp_keys = {f"child_artifacts/{fn}" for fn in EXPECTED_CHILD_PUBLIC_FILES}
        for fn in sorted(os.listdir(sdir)):
            fp = sdir / fn
            if fn.startswith(".") or fn == "sha256_ledger.json" or (not fp.is_file()):
                continue
            exp_keys.add(f"supervisor_custody/{fn}")
        check(set(ledger.keys()) == exp_keys, f"Public ledger key-set mismatch: diff={set(ledger.keys()) ^ exp_keys}")
        for rel, meta in ledger.items():
            check(".." not in Path(rel).parts and not rel.startswith("/"), f"Unsafe ledger key: {rel}")
            fp = att_dir / rel
            check(fp.exists() and fp.stat().st_size == meta["bytes"] and sha256_file(fp) == meta["sha256"], f"Ledger digest mismatch: {rel}")

    # Verify supervisor hash chain & causal event ordering! (P0-10 & P0-15!)
    chain_info = verify_supervisor_hash_chain(sdir, expect_complete=(not args.write_receipt), expected_freeze_sha=frz_sha, expected_betas_sha=betas_sha)

    summary = json.loads((cdir / "provisional_summary.json").read_text(encoding="utf-8"))
    gt_rep = json.loads((cdir / "provisional_scientific_results.json").read_text(encoding="utf-8"))
    cal_frz_rep = json.loads(frz_p.read_text(encoding="utf-8"))
    g2g3_rep = json.loads((cdir / "s5_g2_g3_k3_diagnostics.json").read_text(encoding="utf-8"))
    transport = json.loads(transport_p.read_text(encoding="utf-8"))
    check(sha256_file(transport_p) == cc.EXPECTED_TRANSPORT_SHA256, "Transport bundle SHA mismatch")
    check(summary["calibration_policy_freeze_sha256"] == frz_sha, "Summary freeze SHA mismatch")
    check(summary["confirm_betas_csv_sha256"] == betas_sha, "Summary confirm_betas.csv SHA mismatch")

    bad_nf = cc.find_unexpected_nonfinite({"provisional_gt": gt_rep, "cal_freeze": cal_frz_rep, "g2_g3_k3": g2g3_rep})
    check(len(bad_nf) == 0, f"Unexpected non-finite/null values: {bad_nf[:5]}")

    # 2. EXACT 54-file S5 raw manifest key-set & digest verification!
    expected_raw_keys = {"gal_clean_fp64.npy", "bootstrap_indices_int32.npy", "l2_int8_interleaver_traces.npz", "s5_channel_operators_H4_H8_H16.npz"}
    for lvl in cc.LEVELS:
        for spc in cc.SPACINGS:
            for seed in cc.SEEDS:
                expected_raw_keys.add(f"raw_scores_{lvl}_{spc}_seed{seed}.npz")
    for seed in cc.SEEDS:
        expected_raw_keys.add(f"raw_scores_L2_INT8_60_seed{seed}.npz")
    check(set(summary["s5_raw_manifest"].keys()) == expected_raw_keys, f"S5 raw key-set mismatch: {set(summary['s5_raw_manifest'].keys()) ^ expected_raw_keys}")
    for fn, meta in summary["s5_raw_manifest"].items():
        fp = raw_dir / fn
        check(fp.exists() and fp.stat().st_size == meta["bytes"] and sha256_file(fp) == meta["sha256"], f"S5 raw digest fail: {fn}")

    # 3. Verify gallery, bootstrap, 576k traces, and exact Python-integer H=4/8/16 operators!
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
    check(np.array_equal(tr_npz["traces"], tr_regen), "Persisted traces != regenerated PCG64(280401) traces!")

    h_tables = {h: cc.build_horizon_tables(h) for h in cc.HORIZONS}
    h16 = h_tables[16]
    op_npz = np.load(str(raw_dir / "s5_channel_operators_H4_H8_H16.npz"))
    for h_val in cc.HORIZONS:
        ht = h_tables[h_val]
        for arr_k in ("p_full", "p_shuf", "p_d", "six_bucket_f", "lr_keys"):
            d_op = float(np.max(np.abs(op_npz[f"H{h_val}__{arr_k}"] - ht[arr_k])))
            max_err[0] = max(max_err[0], d_op)
            check(d_op <= TOL, f"Channel operator drift H{h_val}/{arr_k}: {d_op:.3e}")
        exp_mc = np.array([ht["count_vectors"], ht["six_states"], ht["six_exact_ratio_buckets"], ht["full_lr_states"], ht["d_states"]], dtype=np.int64)
        check(np.array_equal(op_npz[f"H{h_val}__meta_counts"], exp_mc), f"Channel meta counts mismatch H{h_val}")

    ld60 = np.load(str(cdir / "confirm_spacing60_per_object.npz"))
    y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)

    with betas_p.open() as f:
        beta_rows = list(csv.DictReader(f))
    check(len(beta_rows) == 1110, f"Expected 1,110 beta rows, got {len(beta_rows)}")
    beta_map = {
        (r["scope"], r["level"], int(r["seed"]), r["spacing"], r["receiver"], r["cal_mode"], int(r["subset_size"])): r
        for r in beta_rows
    }
    check(len(beta_map) == 1110, "Duplicate keys in confirm_betas.csv")

    def verify_beta_row(kt, bi, u_b1, masks, nobs):
        r = beta_map[kt]
        cmp_float(r["beta"], bi[0], f"beta {kt}", max_err)
        cmp_float(r["underlying_beta1"], u_b1, f"u_b1 {kt}", max_err)
        cmp_float(r["grad_at_beta"], bi[3], f"grad {kt}", max_err)
        cmp_float(r["cal_nll"], bi[4], f"nll {kt}", max_err)
        check(r["hit_lower_bound"] == str(bi[1]) and r["hit_upper_bound"] == str(bi[2]), f"bound flag mismatch {kt}")
        check(r["status"] == bi[5], f"status mismatch {kt}")
        check(r["subset_masks"] == masks and int(r["n_observations"]) == nobs, f"masks/nobs mismatch {kt}")

    # 4. 100% WIRE-BYTE-TO-SCORES (BOTH feature_avg AND common_pose! BOTH cal & eval!) + ALL 24,000 BURSTS! (P0-09!)
    check(len(summary["int8_packet_manifest"]) == len(cc.SEEDS), "INT8 manifest count mismatch")
    seen_i8_seeds = []
    wire_i8_u = {(rx_i, spn): np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64) for rx_i in ("feature_avg", "common_pose") for spn in ("cal", "eval")}
    wire_frame_u = np.zeros((len(cc.SEEDS), cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 8), dtype=np.float64)
    q_u8_eval_by_seed = {}

    for si, entry in enumerate(summary["int8_packet_manifest"]):
        seed = int(entry["seed"])
        seen_i8_seeds.append(seed)
        check(seed == cc.SEEDS[si], f"Unexpected INT8 seed order: {seed}")
        exp_meta = f"int8_l2_seed{seed}_meta.bin"
        check(entry["meta_file"] == exp_meta and entry["meta_bytes"] == 6144, f"INT8 meta identity fail seed {seed}")
        mp = raw_dir / exp_meta
        meta_b = mp.read_bytes()
        check(len(meta_b) == 6144 and sha256_file(mp) == entry["meta_sha256"], f"INT8 meta digest fail seed {seed}")
        x_lo = np.frombuffer(meta_b[:3072], dtype=np.float32).reshape(1, 768)
        x_hi = np.frombuffer(meta_b[3072:], dtype=np.float32).reshape(1, 768)
        x_span = np.maximum(x_hi - x_lo, np.float32(1e-8))
        raw_i8 = np.load(str(raw_dir / f"raw_scores_L2_INT8_60_seed{seed}.npz"))

        wire_sc = {}
        for spn in ("cal", "eval"):
            pm = entry["packets"][spn]
            exp_wf = f"int8_l2_seed{seed}_{spn}.wire.bin"
            check(pm["file"] == exp_wf, f"INT8 wire filename mismatch: {pm['file']} != {exp_wf}")
            wp = raw_dir / exp_wf
            check(wp.exists() and wp.stat().st_size == pm["bytes"] and sha256_file(wp) == pm["sha256"], f"INT8 wire SHA fail {exp_wf}")
            dec = cc.decode_int8_packets_wire(wp.read_bytes(), cc.N_REAL * cc.N_OBJECTS * cc.N_VIEWS_SPLIT)
            if spn == "eval":
                q_u8_eval_by_seed[seed] = dec
            xr = (dec.astype(np.float64) / 255.0) * x_span.astype(np.float64) + x_lo.astype(np.float64)
            xr /= np.maximum(np.linalg.norm(xr, axis=-1, keepdims=True), 1e-12)
            sc_fa_w, sc_cp_w = score_fa_and_cp_60_from_vecs(xr.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768), gal_np, proto_np)
            wire_sc[(spn, "feature_avg")] = sc_fa_w
            wire_sc[(spn, "common_pose")] = sc_cp_w
            for rx_i, sc_w in (("feature_avg", sc_fa_w), ("common_pose", sc_cp_w)):
                for mk in range(1, 8):
                    d_sc = float(np.max(np.abs(sc_w[mk] - raw_i8[f"{spn}__{rx_i}__m{mk}"])))
                    max_err[0] = max(max_err[0], d_sc)
                    check(d_sc <= TOL, f"Wire-to-raw-score drift seed {seed} {spn} {rx_i} m{mk}: {d_sc:.3e}")

        for rx_i in ("feature_avg", "common_pose"):
            sc_ic = wire_sc[("cal", rx_i)]
            sc_ie = wire_sc[("eval", rx_i)]
            b1i = cc.fit_beta_bounded_brentq_cpu([sc_ic[m] for m in (1, 2, 4)], y_np)
            b2i = cc.fit_beta_bounded_brentq_cpu([sc_ic[m] for m in (3, 5, 6)], y_np)
            b3i = cc.fit_beta_bounded_brentq_cpu([sc_ic[7]], y_np)
            for sz, ms, no, bi in ((1, "1,2,4", 21600, b1i), (2, "3,5,6", 21600, b2i), (3, "7", 7200, b3i)):
                verify_beta_row(("codec_int8", "L2", seed, "60", rx_i, "subset_beta", sz), bi, b1i[0], ms, no)
            for cm_i, bm_i in (("fixed_beta1", {1: b1i[0], 2: b1i[0], 3: b1i[0]}), ("subset_beta", {1: b1i[0], 2: b2i[0], 3: b3i[0]})):
                uci, aci = cc.eval_scores_cpu(sc_ic, bm_i, y_np)
                if rx_i == "feature_avg" and cm_i == "subset_beta":
                    uei, aei, ufi = cc.eval_scores_cpu(sc_ie, bm_i, y_np, return_frame_u=True)
                    wire_frame_u[si] = ufi
                    d_fu = float(np.max(np.abs(ufi - tr_npz["frame_u"][si])))
                    max_err[0] = max(max_err[0], d_fu)
                    check(d_fu <= TOL, f"Wire->frame_u drift seed {seed}: {d_fu:.3e}")
                else:
                    uei, aei = cc.eval_scores_cpu(sc_ie, bm_i, y_np)
                if cm_i == "subset_beta":
                    wire_i8_u[(rx_i, "cal")][si] = uci
                    wire_i8_u[(rx_i, "eval")][si] = uei
                for spn_i, u_chk, a_chk in (("cal", uci, aci), ("eval", uei, aei)):
                    du_i = float(np.max(np.abs(u_chk - ld60[f"int8_u__L2__{rx_i}__{cm_i}__{spn_i}"][si])))
                    da_i = float(np.max(np.abs(a_chk - ld60[f"int8_a__L2__{rx_i}__{cm_i}__{spn_i}"][si])))
                    max_err[0] = max(max_err[0], du_i, da_i)
                    check(du_i <= TOL and da_i == 0.0, f"INT8 NPZ drift {seed}/{rx_i}/{cm_i}/{spn_i}: {du_i}/{da_i}")
    check(tuple(seen_i8_seeds) == cc.SEEDS, f"INT8 seeds mismatch: {seen_i8_seeds}")

    # Verify ALL 24,000 bursts (576,000 slots, 72,000 flush pkts, 0 mismatches) from persisted wire bytes!
    wire_all24k_re = cc.verify_all_24000_bursts_wire_schedule(q_u8_eval_by_seed, tr_regen)

    # 5. EXHAUSTIVE ALL-45 RAW SCORE & ALL-1,080 FACTORIAL BETA REPLAY (16-worker parallel!)
    l2_fa_single_eval_by_si = {}
    aux_zs_eval = {rx: np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64) for rx in ("feature_avg", "common_pose")}
    tr_betas_calib = transport["auxiliary_zero_shot_transport_params"]["betas_l2_60_subset_beta"]
    per_obj_u_re = {}
    for lvl in cc.LEVELS:
        for spc in cc.SPACINGS:
            for rx in cc.ALL_RX:
                for cm in ("fixed_beta1", "subset_beta"):
                    for sp in ("cal", "eval"):
                        per_obj_u_re[(lvl, spc, rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)

    tasks = []
    for lvl in cc.LEVELS:
        for spc in cc.SPACINGS:
            for si, seed in enumerate(cc.SEEDS):
                sub = {k: v for k, v in beta_map.items() if k[0] == "factorial" and k[1] == lvl and k[2] == seed and k[3] == spc}
                tr_s = {rx: tr_betas_calib[rx][str(seed)] for rx in ("feature_avg", "common_pose")} if (lvl == "L2" and spc == "60") else {}
                tasks.append((lvl, spc, si, seed, str(raw_dir), str(cdir), sub, tr_s))

    max_sing_u_re = 0.0
    n_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as ex:
        for lvl, spc, si, me_w, msu_w, u_out_w, l2_se, aux_z in ex.map(_replay_one_raw_file, tasks):
            max_err[0] = max(max_err[0], me_w)
            max_sing_u_re = max(max_sing_u_re, msu_w)
            for (rx, cm, spn), arr in u_out_w.items():
                per_obj_u_re[(lvl, spc, rx, cm, spn)][si] = arr
            if l2_se is not None:
                l2_fa_single_eval_by_si[si] = l2_se
            if aux_z:
                for rx_k, arr_z in aux_z.items():
                    aux_zs_eval[rx_k][si] = arr_z

    l2_fa_single_eval = []
    for si in range(len(cc.SEEDS)):
        l2_fa_single_eval.extend(l2_fa_single_eval_by_si[si])

    # 6. RECONSTRUCT 100% OF `calibration_policy_freeze_receipt.json` & ASSERT FULL-TREE EQUALITY! (P0-10!)
    cal_fa_l2 = per_obj_u_re[("L2", "60", "feature_avg", "subset_beta", "cal")]
    cal_cp_l2 = per_obj_u_re[("L2", "60", "common_pose", "subset_beta", "cal")]
    cal_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cal_cp_l2, cal_fa_l2)
    refit_mask_l2 = (cal_cp_l2.mean(axis=(0, 1)) >= cal_fa_l2.mean(axis=(0, 1)))
    u1_cal_fa = float(cal_fa_l2.mean(axis=(0, 1))[[1, 2, 4]].mean())
    fc_t1, _ = cc.action_diffs(cal_fa_l2.mean(axis=(0, 1)) / u1_cal_fa, 0.23, "110")
    r_t1_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t1, return_decisions=True)
    fc_t2, _ = cc.action_diffs(cal_sr_l2.mean(axis=(0, 1)), 0.20, "110")
    r_t2_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t2, return_decisions=True)
    u1_cal_i8 = float(wire_i8_u[("feature_avg", "cal")].mean(axis=(0, 1))[[1, 2, 4]].mean())
    fc_i8, _ = cc.action_diffs(wire_i8_u[("feature_avg", "cal")].mean(axis=(0, 1)) / u1_cal_i8, 0.23, "110")
    r_i8_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_i8, return_decisions=True)

    t1_ps_re, t2_ps_re = {}, {}
    for si, sd in enumerate(cc.SEEDS):
        cms = cal_fa_l2[si].mean(axis=0)
        fcs_1, _ = cc.action_diffs(cms / float(cms[[1, 2, 4]].mean()), 0.23, "110")
        rs_1 = cc.exact_policy_rates(h16, cc.P_ENV @ fcs_1, return_decisions=True)
        t1_ps_re[str(sd)] = dict(cal_dc=(cc.P_ENV @ fcs_1).tolist(), rates={k: rs_1[k].tolist() for k in ("full", "six", "static")}, decisions=rs_1["decisions"])
        fcs_2, _ = cc.action_diffs(cal_sr_l2[si].mean(axis=0), 0.20, "110")
        rs_2 = cc.exact_policy_rates(h16, cc.P_ENV @ fcs_2, return_decisions=True)
        t2_ps_re[str(sd)] = dict(cal_dc=(cc.P_ENV @ fcs_2).tolist(), rates={k: rs_2[k].tolist() for k in ("full", "six", "d", "static")}, decisions=rs_2["decisions"])

    hor_frz_re = {}
    for h_val in cc.HORIZONS:
        rh1 = cc.exact_policy_rates(h_tables[h_val], cc.P_ENV @ fc_t1, return_decisions=True)
        rh2 = cc.exact_policy_rates(h_tables[h_val], cc.P_ENV @ fc_t2, return_decisions=True)
        hor_frz_re[f"H{h_val}"] = dict(
            t1_rates={k: rh1[k].tolist() for k in ("full", "six", "static")}, t1_decisions=rh1["decisions"],
            t2_rates={k: rh2[k].tolist() for k in ("full", "six", "d", "static")}, t2_decisions=rh2["decisions"],
        )

    cal_frz_re = dict(
        eval_views_extracted_or_scored=False,
        eval_degraded_parity_deferred_to_phase_b=True,
        confirm_betas_csv_sha256=betas_sha,
        confirm_betas_row_count=1110,
        frozen_route_from_calib=cc.FROZEN_ROUTE_STR,
        confirm_cal_refit_route_aux="".join("C" if refit_mask_l2[m] else "F" for m in range(1, 8)),
        track1_primary_cal_dc=(cc.P_ENV @ fc_t1).tolist(),
        track1_primary_rates={k: r_t1_cal[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
        track1_primary_decisions=r_t1_cal["decisions"],
        track1_per_seed_cal_policies=t1_ps_re,
        track2_primary_cal_dc=(cc.P_ENV @ fc_t2).tolist(),
        track2_primary_rates={k: r_t2_cal[k].tolist() for k in ("full", "six", "shuf", "d", "rep5", "static")},
        track2_primary_decisions=r_t2_cal["decisions"],
        track2_per_seed_cal_policies=t2_ps_re,
        gate_c_int8_cal_dc=(cc.P_ENV @ fc_i8).tolist(),
        gate_c_int8_rates={k: r_i8_cal[k].tolist() for k in ("full", "six", "static")},
        gate_c_int8_decisions=r_i8_cal["decisions"],
        horizon_cal_policies=hor_frz_re,
    )
    cc.assert_tree_equal(cal_frz_rep, cal_frz_re, "calibration_policy_freeze_receipt", TOL, max_err)

    # 7. RECONSTRUCT 100% OF `s5_g2_g3_k3_diagnostics.json` (ALL 36 R28 INCREMENTAL ROWS!) & ASSERT FULL-TREE EQUALITY! (P0-17!)
    g2g3_re = {}
    for lvl in cc.LEVELS:
        g2g3_re[lvl] = {}
        for rx in cc.ALL_RX:
            for cm in ("fixed_beta1", "subset_beta"):
                u8_m = per_obj_u_re[(lvl, "60", rx, cm, "eval")].mean(axis=(0, 1))
                g2g3_re[lvl][f"{rx}__{cm}"] = cc.compute_r28_g2_g3_k3(u8_m)
    cc.assert_tree_equal(g2g3_rep, g2g3_re, "s5_g2_g3_k3_diagnostics", TOL, max_err)

    # 8. RECONSTRUCT 100% OF `provisional_scientific_results.json` & ASSERT FULL-TREE EQUALITY! (P0-12 & P0-15!)
    acc1_rep = cc.exact_fractional_acc1_from_scores(l2_fa_single_eval, y_np)
    elig_re = cc.check_optical_eligibility(acc1_rep)

    gates_re = {"gate_a": {}, "gate_b": {}, "gate_c": {}, "horizon_scaling": {}}
    for lvl in cc.LEVELS:
        u_lvl_ev = {(spc, rx, cm): per_obj_u_re[(lvl, spc, rx, cm, "eval")] for spc in cc.SPACINGS for rx in cc.BASE_RX for cm in ("fixed_beta1", "subset_beta")}
        gates_re["gate_b"][lvl] = cc.evaluate_track1_gate_b(u_lvl_ev, boot_w)

    ga_l2_re = cc.evaluate_track1_gate_a(cal_fa_l2, per_obj_u_re[("L2", "60", "feature_avg", "subset_beta", "eval")], h16, boot_w, 0.23, "110")
    ga_m1_re = cc.evaluate_track1_gate_a(per_obj_u_re[("M1", "60", "feature_avg", "subset_beta", "cal")], per_obj_u_re[("M1", "60", "feature_avg", "subset_beta", "eval")], h16, boot_w, 0.23, "110")
    gates_re["gate_a"]["L2"] = dict(r28_locked_fa_w023=ga_l2_re)
    gates_re["gate_a"]["M1"] = dict(r28_locked_fa_w023=ga_m1_re)

    gc_l2_re = cc.evaluate_track1_gate_c_codec(wire_i8_u[("feature_avg", "cal")].mean(axis=0), wire_i8_u[("feature_avg", "eval")].mean(axis=0), cal_fa_l2.mean(axis=0), per_obj_u_re[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=0), h16, boot_w, 0.23, "110")
    i8_sr_c = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], wire_i8_u[("common_pose", "cal")], wire_i8_u[("feature_avg", "cal")])
    i8_sr_e = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], wire_i8_u[("common_pose", "eval")], wire_i8_u[("feature_avg", "eval")])
    ev_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], per_obj_u_re[("L2", "60", "common_pose", "subset_beta", "eval")], per_obj_u_re[("L2", "60", "feature_avg", "subset_beta", "eval")])
    gc_sr_re = cc.evaluate_track1_gate_c_codec(i8_sr_c.mean(axis=0), i8_sr_e.mean(axis=0), cal_sr_l2.mean(axis=0), ev_sr_l2.mean(axis=0), h16, boot_w, 0.20, "110")

    inter_re, _, _ = cc.evaluate_interleaver_1blk(wire_frame_u, tr_regen, wire_i8_u[("feature_avg", "eval")], boot_w)
    inter_re["trace_uint8_sha256"] = tr_regen_sha
    inter_re["wire_schedule_all_24000_bursts"] = wire_all24k_re
    gates_re["gate_c"] = dict(r28_locked_fa_w023=gc_l2_re, aux_track2_sr_w020=gc_sr_re, l2_interleaver_1blk=inter_re)

    ev_sr_l2_m = ev_sr_l2.mean(axis=(0, 1))
    de_h_t2 = cc.P_ENV @ cc.action_diffs(ev_sr_l2_m, 0.20, "110")[0]
    for h_val in cc.HORIZONS:
        ht = h_tables[h_val]
        rh_t1 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t1)
        rh_t2 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t2)
        fl_h2 = float(((rh_t2["full"] - rh_t2["static"]) * de_h_t2).mean())
        d_h2 = float(((rh_t2["d"] - rh_t2["static"]) * de_h_t2).mean())
        fs_h2 = float(((rh_t2["full"] - rh_t2["six"]) * de_h_t2).mean())
        gates_re["horizon_scaling"][f"H{h_val}"] = dict(
            count_vectors=ht["count_vectors"], six_states=ht["six_states"], six_exact_ratio_buckets=ht["six_exact_ratio_buckets"],
            full_lr_states=ht["full_lr_states"], d_states=ht["d_states"],
            track1_l2_fa_w023_policy_rates={k: rh_t1[k].tolist() for k in ("full", "six", "static")},
            track2_l2_sr_w020=dict(Full_minus_Static_nat=fl_h2, Full_minus_Six_nat=fs_h2, D_minus_Static_nat=d_h2, D_over_Full=(float(d_h2 / fl_h2) if fl_h2 > cc.DENOM_TOL else None)),
        )

    t2_re = cc.evaluate_track2_all_gates(
        cal_fa_l2, per_obj_u_re[("L2", "60", "feature_avg", "subset_beta", "eval")],
        cal_cp_l2, per_obj_u_re[("L2", "60", "common_pose", "subset_beta", "eval")],
        gates_re["gate_b"]["L2"], max_sing_u_re, h16, boot_w,
    )

    aux_zs_sr_ev = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], aux_zs_eval["common_pose"], aux_zs_eval["feature_avg"]).mean(axis=(0, 1))
    tr_sr_cal = np.array(transport["auxiliary_zero_shot_transport_params"]["cal_mean_u_8_float64"]["strong_rx_FFCFFCC"], dtype=np.float64)
    rs_zs = cc.exact_policy_rates(h16, cc.P_ENV @ cc.action_diffs(tr_sr_cal, 0.20, "110")[0])
    de_zs = cc.P_ENV @ cc.action_diffs(aux_zs_sr_ev, 0.20, "110")[0]
    aux_zs_re = dict(
        classification="STRICTLY_NON_GATING_AUXILIARY_DIAGNOSTIC",
        source_bundle_sha256=cc.EXPECTED_TRANSPORT_SHA256,
        Full_minus_Static_nat=float(((rs_zs["full"] - rs_zs["static"]) * de_zs).mean()),
        Full_minus_Six_nat=float(((rs_zs["full"] - rs_zs["six"]) * de_zs).mean()),
        D_minus_Static_nat=float(((rs_zs["d"] - rs_zs["static"]) * de_zs).mean()),
    )

    exec_reasons_re = []
    if not ga_l2_re["valid_denom"] or ga_l2_re["n_nonpos_u1_boot"] > 0:
        exec_reasons_re.append(f"L2_GATE_A_INVALID_DENOM:{ga_l2_re['n_nonpos_u1_boot']}")
    if not gates_re["gate_b"]["L2"]["valid_denom"] or gates_re["gate_b"]["L2"]["max_nonpos_u1_boot"] > 0:
        exec_reasons_re.append(f"L2_GATE_B_INVALID_DENOM:{gates_re['gate_b']['L2']['max_nonpos_u1_boot']}")
    if not gc_l2_re["valid_denom"] or gc_l2_re["n_nonpos_u1_boot"] > 0:
        exec_reasons_re.append("L2_GATE_C_INVALID_DENOM")
    if not inter_re["valid_denom"] or inter_re["n_nonpos_u1_boot"] > 0:
        exec_reasons_re.append("L2_INTERLEAVER_INVALID_DENOM")

    gt_re = dict(
        schema_version="R49_QUAL3_V1",
        status="PROVISIONAL_AWAITING_SUPERVISOR_REPLAY_AND_FINAL_ADJUDICATION",
        optical_eligibility=elig_re,
        gates=gates_re,
        track2=t2_re,
        exact_m1_diagnostic=dict(classification="SEPARATE_ZERO_TUNING_M1_DIAGNOSTIC", gate_a_m1_r28=ga_m1_re, gate_b_m1=gates_re["gate_b"]["M1"]),
        aux_zeroshot_transport=aux_zs_re,
        rep5_feedback_spec=cc.REP5_FEEDBACK_SPEC,
        rs31_analytical_spec=cc.RS31_ANALYTICAL_SPEC,
        execution_integrity_reasons=exec_reasons_re,
    )
    cc.assert_tree_equal(gt_rep, gt_re, "provisional_scientific_results", TOL, max_err)

    # 9. Verify EVERY column of all 3 confirm_decomp.csv rows & ALL 270 confirm_twoaxis.csv rows!
    with (cdir / "confirm_decomp.csv").open() as f:
        d_rows = list(csv.DictReader(f))
    check(len(d_rows) == 3, f"Expected 3 decomp rows, got {len(d_rows)}")
    for dr in d_rows:
        gb = gates_re["gate_b"][dr["level"]]
        check(int(dr["max_nonpos_u1_boot"]) == gb["max_nonpos_u1_boot"] and dr["gate_b_class"] == gb["classification"], f"Decomp class/boot mismatch {dr['level']}")
        for col, val in (
            ("T", gb["T"]), ("T_ci95_lo", gb["T_ci95"][0]), ("T_ci95_hi", gb["T_ci95"][1]),
            ("R_ord", gb["R"]), ("R_ci95_lo", gb["R_ci95"][0]), ("R_ci95_hi", gb["R_ci95"][1]),
            ("A_ord", gb["A"]), ("A_ci95_lo", gb["A_ci95"][0]), ("A_ci95_hi", gb["A_ci95"][1]),
            ("B_ord", gb["B"]), ("B_ci95_lo", gb["B_ci95"][0]), ("B_ci95_hi", gb["B_ci95"][1]),
            ("R_rev", gb["R_prime"]), ("R_rev_ci95_lo", gb["R_prime_ci95"][0]), ("R_rev_ci95_hi", gb["R_prime_ci95"][1]),
            ("A_rev", gb["A_prime"]), ("A_rev_ci95_lo", gb["A_prime_ci95"][0]), ("A_rev_ci95_hi", gb["A_prime_ci95"][1]),
            ("B_rev", gb["B_prime"]), ("B_rev_ci95_lo", gb["B_prime_ci95"][0]), ("B_rev_ci95_hi", gb["B_prime_ci95"][1]),
            ("J_interaction", gb["J"]), ("J_ci95_lo", gb["J_ci95"][0]), ("J_ci95_hi", gb["J_ci95"][1]),
            ("abs_sup_FA_minus_C1", gb["abs_sup"]), ("abs_sup_ci95_lo", gb["abs_sup_ci95"][0]), ("abs_sup_ci95_hi", gb["abs_sup_ci95"][1]),
            ("T_0D", gb["T_0D"]), ("T_0I", gb["T_0I"]),
            ("T_60_minus_T_0D", gb["T_60_minus_T_0D"]), ("T_60_minus_T_0D_ci95_lo", gb["T_60_minus_T_0D_ci95"][0]), ("T_60_minus_T_0D_ci95_hi", gb["T_60_minus_T_0D_ci95"][1]),
            ("T_60_minus_T_0I", gb["T_60_minus_T_0I"]), ("T_60_minus_T_0I_ci95_lo", gb["T_60_minus_T_0I_ci95"][0]), ("T_60_minus_T_0I_ci95_hi", gb["T_60_minus_T_0I_ci95"][1]),
            ("telescoping_err", gb["telescoping_err"]),
        ):
            cmp_float(dr[col], val, f"decomp.{dr['level']}.{col}", max_err)

    with (cdir / "confirm_twoaxis.csv").open() as f:
        ta_rows = list(csv.DictReader(f))
    check(len(ta_rows) == 270, f"Expected 270 two-axis rows, got {len(ta_rows)}")
    idx_ta = 0
    for lvl in cc.LEVELS:
        for cm in ("fixed_beta1", "subset_beta"):
            cf5 = per_obj_u_re[(lvl, "60", "feature_avg", cm, "cal")]
            ef5 = per_obj_u_re[(lvl, "60", "feature_avg", cm, "eval")]
            cc5 = per_obj_u_re[(lvl, "60", "common_pose", cm, "cal")]
            ec5 = per_obj_u_re[(lvl, "60", "common_pose", cm, "eval")]
            cs5 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cc5, cf5)
            es5 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], ec5, ef5)
            for rxn, pm, cs, es in (("feature_avg", "FFFFFFF", cf5.mean(axis=0), ef5.mean(axis=0)), ("common_pose", "CCCCCCC", cc5.mean(axis=0), ec5.mean(axis=0)), ("strong_rx_fa_cp", cc.FROZEN_ROUTE_STR, cs5.mean(axis=0), es5.mean(axis=0))):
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
                        check(rep_r["level"] == lvl and rep_r["cal_mode"] == cm and rep_r["receiver"] == rxn and rep_r["pick_mask"] == pm and rep_r["pair_chosen"] == pl, f"Two-axis key mismatch at {idx_ta}")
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
        schema_version="R49_QUAL3_V1",
        utc=datetime.now(timezone.utc).isoformat(),
        max_abs_err=max_err[0],
        tolerance=TOL,
        raw_files_verified=len(expected_raw_keys),
        beta_rows_verified=len(beta_rows),
        twoaxis_rows_verified=len(ta_rows),
        decomp_rows_verified=len(d_rows),
        g2_g3_k3_rows_verified=36,
        wire_to_scores_fa_and_cp_cal_eval_5seeds="EXACT",
        all_24000_bursts_verified=wire_all24k_re["bursts_verified"],
        trace_regenerated_sha256=tr_regen_sha,
        calibration_freeze_full_tree_verified=True,
        provisional_gt_full_tree_verified=True,
        supervisor_chain_entries_verified=chain_info["entries"],
    )

    if args.write_receipt:
        # Write verified receipt AND replayed scientific objects directly into supervisor_custody/
        # so supervisor adjudicates STRICTLY from verified replayed objects! (P0-12!)
        (sdir / "replay_verification_receipt.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        (sdir / "replayed_scientific_objects.json").write_text(json.dumps(gt_re, indent=2, sort_keys=True) + "\n")
    else:
        # External audit mode: REQUIRE FINAL_ADJUDICATION.json & verify COMPLETE master_decision & custody digests!
        fin = json.loads((sdir / "FINAL_ADJUDICATION.json").read_text(encoding="utf-8"))
        check(fin["cal_freeze_attested"] is True and fin["cal_freeze_attested_sha256"] == frz_sha, "FINAL_ADJUDICATION freeze mismatch")
        check(fin["confirm_betas_attested_sha256"] == betas_sha, "FINAL_ADJUDICATION betas SHA mismatch")
        check(fin["mount_receipt_valid"] is True, "FINAL_ADJUDICATION mount_receipt_valid != True")
        md_re = cc.evaluate_master_decision(
            custody_and_resource_ok=bool(fin["custody_and_resource_ok"]),
            custody_reasons=list(fin["custody_reasons"]),
            execution_integrity_ok=bool(fin["execution_integrity_ok"]),
            execution_reasons=list(fin["execution_reasons"]),
            optical_elig=elig_re,
            track1_gate_a=ga_l2_re,
            track1_gate_b=gates_re["gate_b"]["L2"],
            track1_gate_c_codec=gc_l2_re,
            interleaver_verdict=inter_re["verdict"],
            track2_result=t2_re,
        )
        cc.assert_tree_equal(fin["master_decision"], md_re, "FINAL_ADJUDICATION.master_decision", TOL, max_err)
        if fin["master_decision"]["precedence_level"] in (3, 4):
            check(bool(fin.get("standalone_replay_ok", False)), "Priority 3/4 FINAL_ADJUDICATION must have standalone_replay_ok=True!")

    print(
        f"EXHAUSTIVE_FULL_TREE_REPLAY_PASS: max_err={max_err[0]:.3e} <= {TOL:.1e} | raw_files={len(expected_raw_keys)} "
        f"| beta_rows={len(beta_rows)} | bursts=24000 | g2g3_rows=36 | twoaxis_rows={len(ta_rows)} | chain={chain_info['entries']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
