#!/usr/bin/env python3
"""
Production & Synthetic-Qualification Runner for ALOI-CONFIRM One-Shot External Confirmation
(`R49-QUAL3` — Architectural Simplification & Zero-Ambiguity Closure of ALL P0 Blockers).

Six Key Architectural Simplifications:
  1. SINGLE CANONICAL CPU NUMPY `brentq` SOLVER (`P0-06`):
       Production GPU AND standalone replayer execute the EXACT SAME `confirm_core_v3.fit_beta_bounded_brentq_cpu`
       (16-worker parallel in Phase A, ~35 s total) -> mathematically 0.000e+00 drift on every interior & boundary case!
  2. TRUE ZERO-EVAL-EXTRACTION BEFORE FREEZE (`P0-10`):
       - Phase A (S1-S2) extracts/scores ONLY clean gallery (0::3) + cal (1::3) views!
       - Clean gallery parity (0::3) runs in S1; degraded eval-view parity (2::3) runs strictly in Phase B AFTER freeze!
       - Even synthetic eval embeddings are NOT generated until Phase B AFTER supervisor `CAL_POLICY_FREEZE_ATTESTED`!
       - Writes BOTH `confirm_betas.csv` (1,110 rows) AND `calibration_policy_freeze_receipt.json` atomically (`O_CREAT|O_EXCL`,
         mode `0o444`) in Phase A, verifies exact digest match in `.cal_freeze_ack`, then enters Phase B!
  3. RESTORED R28 INCREMENTAL `g2/g3` DIAGNOSTICS (`P0-17`):
       `g2 = (u2 - u1)/u1`, `g3 = (u3 - u2)/u1`, `kappa3 = 1 - 2*g2 + g3` verified in runner AND replayer!
  4. COMPLETE ALL-24,000-BURST WIRE SCHEDULE VERIFICATION (`P0-09`):
       Verifies all 5 seeds x 3 reals x 100 objs x 16 episodes = 24,000 bursts (576,000 slots, 72,000 flush pkts, 0 mismatches)!
  5. SINGLE-READ MANIFEST + DISTINCT PHYSICAL INODE CHECK + SUPERVISOR ADMISSION TOKEN (`P0-04`, `P0-14`):
       Verifies `R49_SUPERVISOR_TOKEN`, hashes & parses the EXACT SAME manifest bytes buffer, checks distinct `(st_dev, st_ino)`
       across all 7,200 PNGs on the single read FD!
  6. SEPARATE RESOURCE vs EXECUTION EXIT CODES (`P0-12`):
       In-process GPU VRAM cap breach exits `RC_RESOURCE_FAIL = 11` (-> Priority 1); execution/parity/fit/denom failures exit
       `RC_EXEC_FAIL = 10` (-> Priority 2). Runner writes ONLY provisional artifacts into `child_artifacts/`.
"""
import argparse
import concurrent.futures
import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))
PY_OVERLAY = Path("<PRIVATE_CACHE>/py_overlay_r19")
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))

import numpy as np
import confirm_core_v3 as cc

BATCH_SIZE = 128
HARD_VRAM_GIB = 16.0
PARITY_THRESHOLD = 0.995
PARITY_64_DEGRADED_PAIRS = [(r, v) for v in (2, 20, 38, 56) for r in range(16)]
PARITY_64_CLEAN_GAL_PAIRS = [(r, v) for v in (0, 18, 36, 54) for r in range(16)]


class ExecutionIntegrityError(RuntimeError):
    """Priority-2 execution/parity/beta/denom/invariant failure -> RC_EXEC_FAIL = 10."""


class ResourceCapBreachError(RuntimeError):
    """Priority-1 in-process resource cap breach (VRAM > 16 GiB) -> RC_RESOURCE_FAIL = 11."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def check_exec(cond, msg):
    if not cond:
        raise ExecutionIntegrityError(msg)


def check_resource(cond, msg):
    if not cond:
        raise ResourceCapBreachError(msg)


def write_csv_atomic_ro(path: Path, rows: list, readonly: bool = False) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
    raw = buf.getvalue().encode("utf-8")
    if readonly:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
        try:
            os.write(fd, raw)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.chmod(str(path), 0o444)
    else:
        path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()


def write_immutable_json(path: Path, payload: dict) -> str:
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
    try:
        os.write(fd, raw)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(str(path), 0o444)
    return hashlib.sha256(raw).hexdigest()


def synthetic_generate_gal_and_cal(level_snr: float, n_real=cc.N_REAL, n_obj=cc.N_OBJECTS, n_views=cc.N_VIEWS_SPLIT, dim=768):
    """Phase-A ONLY synthetic generator (produces gal & cal; ZERO eval embeddings exist in Phase A! P0-10!)."""
    rng = np.random.default_rng(49001)
    proto = rng.standard_normal((n_obj, dim)).astype(np.float64)
    proto /= np.linalg.norm(proto, axis=-1, keepdims=True)
    pose_basis = rng.standard_normal((n_obj, 2, dim)).astype(np.float64)
    pose_basis /= np.linalg.norm(pose_basis, axis=-1, keepdims=True)
    angles = np.linspace(0.0, 2.0 * math.pi, n_views, endpoint=False)
    gal = proto[:, None, :] + 0.45 * (np.cos(angles)[None, :, None] * pose_basis[:, 0:1, :] + np.sin(angles)[None, :, None] * pose_basis[:, 1:2, :])
    gal /= np.linalg.norm(gal, axis=-1, keepdims=True)

    noise_sd = {"L2": level_snr, "L3": level_snr * 1.45, "M1": level_snr * 2.10}
    out_cal = {}
    for lvl in cc.LEVELS:
        sd = noise_sd[lvl]
        out_cal[lvl] = {}
        for seed in cc.SEEDS:
            rs = np.random.default_rng(seed * 1000 + {"L2": 2, "L3": 3, "M1": 0}[lvl] * 10 + 1)
            qc = gal[None, :, :, :] + sd * rs.standard_normal((n_real, n_obj, n_views, dim))
            qc /= np.linalg.norm(qc, axis=-1, keepdims=True)
            out_cal[lvl][seed] = qc.astype(np.float32)
    return gal.astype(np.float64), out_cal


def synthetic_generate_eval(gal: np.ndarray, level_snr: float, n_real=cc.N_REAL, n_obj=cc.N_OBJECTS, n_views=cc.N_VIEWS_SPLIT, dim=768):
    """Phase-B ONLY synthetic eval generator (called strictly AFTER CAL_POLICY_FREEZE_ATTESTED!)."""
    noise_sd = {"L2": level_snr, "L3": level_snr * 1.45, "M1": level_snr * 2.10}
    out_eval = {}
    for lvl in cc.LEVELS:
        sd = noise_sd[lvl]
        out_eval[lvl] = {}
        for seed in cc.SEEDS:
            rs = np.random.default_rng(seed * 1000 + {"L2": 2, "L3": 3, "M1": 0}[lvl] * 10 + 2)
            qe = gal[None, :, :, :] + sd * rs.standard_normal((n_real, n_obj, n_views, dim))
            qe /= np.linalg.norm(qe, axis=-1, keepdims=True)
            out_eval[lvl][seed] = qe.astype(np.float32)
    return out_eval


def collect_runtime_digests(mods: dict) -> dict:
    out = dict(
        python_executable=os.path.realpath(sys.executable),
        python_executable_sha256=sha256_file(Path(os.path.realpath(sys.executable))),
        python_version=sys.version.split()[0],
    )
    for name, mod in mods.items():
        fp = Path(os.path.realpath(mod.__file__))
        out[f"{name}_version"] = getattr(mod, "__version__", "unknown")
        out[f"{name}_init_path"] = str(fp)
        out[f"{name}_init_sha256"] = sha256_file(fp)
    return out


def _fit_one_cal_task(task):
    """
    Worker for 16-way parallel canonical CPU NumPy `brentq` fitting (IDENTICAL to replay_r49_confirm.py!).
    Input: (task_kind, lvl, si, seed, spc, sc_cal_dict, y_np)
    """
    kind, lvl, si, seed, spc, sc_cal, y_np = task
    n_obs1 = 3 * len(y_np)
    n_obs3 = len(y_np)
    betas_rows = []
    fitted = {}
    u_cal = {}
    acc_cal = {}
    max_sing_u = 0.0
    max_sing_a = 0.0
    max_grad = 0.0
    sing_checks = 0

    if kind == "factorial":
        b1_g24 = None
        cp_fit_cache = None
        cp_eval_cache = None
        for rx in cc.BASE_RX:
            same_as_cp = (rx == "wrong_pose" and spc != "60") or (rx == "indep_pose" and spc == "0_D")
            if same_as_cp and cp_fit_cache is not None:
                b1_i, b2_i, b3_i = cp_fit_cache
            else:
                if rx in ("wrong_pose", "indep_pose") and cp_fit_cache is not None:
                    for mk_s in (1, 2, 4):
                        if not np.array_equal(sc_cal[rx][mk_s], sc_cal["common_pose"][mk_s]):
                            return ("ERR", f"Singleton score mismatch {lvl}/{seed}/{spc}/{rx}/m{mk_s}")
                    b1_i = cp_fit_cache[0]
                else:
                    b1_i = cc.fit_beta_bounded_brentq_cpu([sc_cal[rx][m] for m in (1, 2, 4)], y_np)
                b2_i = cc.fit_beta_bounded_brentq_cpu([sc_cal[rx][m] for m in (3, 5, 6)], y_np)
                b3_i = cc.fit_beta_bounded_brentq_cpu([sc_cal[rx][7]], y_np)
            if rx == "common_pose":
                b1_g24 = b1_i[0]
                cp_fit_cache = (b1_i, b2_i, b3_i)
            for sz_k, bi in ((1, b1_i), (2, b2_i), (3, b3_i)):
                if bi[5].startswith("FAILED"):
                    return ("ERR", f"BETA_FIT_FAILED:factorial/{lvl}/{seed}/{spc}/{rx}/k{sz_k}:{bi[5]}")
                if bi[5] == "INTERIOR_CONVERGED":
                    max_grad = max(max_grad, abs(bi[3]))
            b1 = b1_i[0]
            bf = {1: b1, 2: b1, 3: b1}
            bs = {1: b1, 2: b2_i[0], 3: b3_i[0]}
            fitted[(rx, "fixed_beta1")] = bf
            fitted[(rx, "subset_beta")] = bs
            betas_rows.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx, cal_mode="fixed_beta1", subset_size=1, subset_masks="1,2,4", n_observations=n_obs1, beta=b1, underlying_beta1=b1, hit_lower_bound=b1_i[1], hit_upper_bound=b1_i[2], grad_at_beta=b1_i[3], cal_nll=b1_i[4], status=b1_i[5]))
            for sz, mstr, nobs, bi in ((1, "1,2,4", n_obs1, b1_i), (2, "3,5,6", n_obs1, b2_i), (3, "7", n_obs3, b3_i)):
                betas_rows.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1, hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
            if same_as_cp and cp_eval_cache is not None:
                uc_f, ac_f, uc_s, ac_s = cp_eval_cache
            else:
                uc_f, ac_f = cc.eval_scores_cpu(sc_cal[rx], bf, y_np)
                uc_s, ac_s = cc.eval_scores_cpu(sc_cal[rx], bs, y_np)
                if rx == "common_pose":
                    cp_eval_cache = (uc_f, ac_f, uc_s, ac_s)
            du = float(np.max(np.abs(uc_f[:, [1, 2, 4]] - uc_s[:, [1, 2, 4]])))
            da = float(np.max(np.abs(ac_f - ac_s)))
            if du > 1e-12 or da != 0.0:
                return ("ERR", f"Cal singleton invariant breach {lvl}/{seed}/{spc}/{rx}: {du}/{da}")
            max_sing_u = max(max_sing_u, du)
            max_sing_a = max(max_sing_a, da)
            sing_checks += 300
            u_cal[(rx, "fixed_beta1")] = uc_f
            acc_cal[(rx, "fixed_beta1")] = ac_f
            u_cal[(rx, "subset_beta")] = uc_s
            acc_cal[(rx, "subset_beta")] = ac_s

        # Alt-pooling receivers using ALL 3 singleton masks (1,2,4) for fixed-gamma diagnostics
        sc_lp, sc_la = cc.alt_pool_from_cp_cpu(sc_cal["common_pose"], b1_g24)
        for rx_a, scc_a in (("log_opinion_pool", sc_lp), ("late_probability", sc_la)):
            g1 = cc.fit_beta_bounded_brentq_cpu([scc_a[m] for m in (1, 2, 4)], y_np)
            g2 = cc.fit_beta_bounded_brentq_cpu([scc_a[m] for m in (3, 5, 6)], y_np)
            g3 = cc.fit_beta_bounded_brentq_cpu([scc_a[7]], y_np)
            for sz_k, bi in ((1, g1), (2, g2), (3, g3)):
                if bi[5].startswith("FAILED"):
                    return ("ERR", f"BETA_FIT_FAILED:factorial/{lvl}/{seed}/{spc}/{rx_a}/k{sz_k}:{bi[5]}")
                if bi[5] == "INTERIOR_CONVERGED":
                    max_grad = max(max_grad, abs(bi[3]))
            g_at_1, nll_at_1 = cc.grad_nll_at_1_cpu([scc_a[m] for m in (1, 2, 4)], y_np)
            fitted[(rx_a, "fixed_beta1")] = {1: 1.0, 2: 1.0, 3: 1.0}
            fitted[(rx_a, "subset_beta")] = {1: g1[0], 2: g2[0], 3: g3[0]}
            betas_rows.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx_a, cal_mode="fixed_beta1", subset_size=1, subset_masks="1,2,4", n_observations=n_obs1, beta=1.0, underlying_beta1=b1_g24, hit_lower_bound=False, hit_upper_bound=False, grad_at_beta=g_at_1, cal_nll=nll_at_1, status="FIXED_OUTER_GAMMA_1"))
            for sz, mstr, nobs, bi in ((1, "1,2,4", n_obs1, g1), (2, "3,5,6", n_obs1, g2), (3, "7", n_obs3, g3)):
                betas_rows.append(dict(scope="factorial", level=lvl, seed=seed, spacing=spc, receiver=rx_a, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1_g24, hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
            for cm_a, bmap_a in (("fixed_beta1", {1: 1.0, 2: 1.0, 3: 1.0}), ("subset_beta", {1: g1[0], 2: g2[0], 3: g3[0]})):
                uca, aca = cc.eval_scores_cpu(scc_a, bmap_a, y_np)
                u_cal[(rx_a, cm_a)] = uca
                acc_cal[(rx_a, cm_a)] = aca
        return ("OK", kind, lvl, si, seed, spc, betas_rows, fitted, u_cal, acc_cal, max_sing_u, max_sing_a, max_grad, sing_checks)

    else:
        # codec_int8 (L2, spacing 60, feature_avg & common_pose)
        for rx_i in ("feature_avg", "common_pose"):
            b1i = cc.fit_beta_bounded_brentq_cpu([sc_cal[rx_i][m] for m in (1, 2, 4)], y_np)
            b2i = cc.fit_beta_bounded_brentq_cpu([sc_cal[rx_i][m] for m in (3, 5, 6)], y_np)
            b3i = cc.fit_beta_bounded_brentq_cpu([sc_cal[rx_i][7]], y_np)
            for sz_k, bi in ((1, b1i), (2, b2i), (3, b3i)):
                if bi[5].startswith("FAILED"):
                    return ("ERR", f"BETA_FIT_FAILED:codec_int8/L2/{seed}/60/{rx_i}/k{sz_k}:{bi[5]}")
                if bi[5] == "INTERIOR_CONVERGED":
                    max_grad = max(max_grad, abs(bi[3]))
            fitted[(rx_i, "fixed_beta1")] = {1: b1i[0], 2: b1i[0], 3: b1i[0]}
            fitted[(rx_i, "subset_beta")] = {1: b1i[0], 2: b2i[0], 3: b3i[0]}
            for sz, mstr, nobs, bi in ((1, "1,2,4", n_obs1, b1i), (2, "3,5,6", n_obs1, b2i), (3, "7", n_obs3, b3i)):
                betas_rows.append(dict(scope="codec_int8", level="L2", seed=seed, spacing="60", receiver=rx_i, cal_mode="subset_beta", subset_size=sz, subset_masks=mstr, n_observations=nobs, beta=bi[0], underlying_beta1=b1i[0], hit_lower_bound=bi[1], hit_upper_bound=bi[2], grad_at_beta=bi[3], cal_nll=bi[4], status=bi[5]))
            for cm_i in ("fixed_beta1", "subset_beta"):
                uci, aci = cc.eval_scores_cpu(sc_cal[rx_i], fitted[(rx_i, cm_i)], y_np)
                u_cal[(rx_i, cm_i)] = uci
                acc_cal[(rx_i, cm_i)] = aci
        return ("OK", kind, lvl, si, seed, spc, betas_rows, fitted, u_cal, acc_cal, 0.0, 0.0, max_grad, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--confirm-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--dino-dir", required=True)
    ap.add_argument("--transport-bundle", required=True)
    ap.add_argument("--synthetic-mode", action="store_true")
    ap.add_argument("--synthetic-snr", type=float, default=0.60)
    ap.add_argument("--inject-parity-fail", action="store_true")
    ap.add_argument("--inject-nan-fit", action="store_true")
    ap.add_argument("--inject-vram-breach", action="store_true")
    ap.add_argument("--inject-sleep-s1", type=float, default=0.0)
    ap.add_argument("--inject-late-s4-sleep", type=float, default=0.0)
    args = ap.parse_args()

    t0 = float(os.environ.get("R49_START_MONO", repr(time.monotonic())))
    out_dir = Path(os.path.realpath(args.out_dir))
    raw_dir = Path(os.path.realpath(args.raw_dir))
    confirm_dir = Path(os.path.realpath(args.confirm_dir))
    manifest_path = Path(os.path.realpath(args.manifest))
    dino_dir = Path(os.path.realpath(args.dino_dir))
    transport_path = Path(os.path.realpath(args.transport_bundle))

    def mark_stage(stg: str, stage_times: dict):
        el = round(time.monotonic() - t0, 6)
        stage_times[f"{stg}_s"] = el
        mp = out_dir / f".stage_{stg}_done"
        fd = os.open(str(mp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, f"{el:.6f}\n".encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)

    try:
        # 0. Verify Supervisor Admission Token BEFORE reading ANY protected inputs! (P0-14!)
        tok_env = os.environ.get("R49_SUPERVISOR_TOKEN", "")
        tok_file = out_dir / ".supervisor_admission_token"
        check_exec(bool(tok_env) and tok_file.exists() and tok_file.read_text(encoding="utf-8").strip() == tok_env, "MISSING_OR_INVALID_SUPERVISOR_ADMISSION_TOKEN")

        if args.inject_sleep_s1 > 0.0:
            time.sleep(args.inject_sleep_s1)
        if args.inject_vram_breach:
            raise ResourceCapBreachError("INJECTED_VRAM_CAP_BREACH_17.5_GIB")

        # 1. Verify transport bundle & SINGLE-READ manifest bytes (zero TOCTOU! P0-04!)
        transport_bytes = transport_path.read_bytes()
        transport_sha = hashlib.sha256(transport_bytes).hexdigest()
        check_exec(transport_sha == cc.EXPECTED_TRANSPORT_SHA256, f"Transport bundle SHA mismatch: {transport_sha}")
        transport = json.loads(transport_bytes.decode("utf-8"))
        check_exec(transport["contains_images"] is False, "Transport bundle must contain ZERO images!")
        check_exec(transport["frozen_structural_transfer"]["frozen_route_bool_8"] == cc.FROZEN_ROUTE_BOOL8.tolist(), "Transport route mismatch vs core!")

        manifest_bytes = manifest_path.read_bytes()
        manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        oids = manifest["object_ids_ordered"]
        img_recs = manifest["images"]

        import PIL
        from PIL import Image
        import scipy
        runtime_mods = {"numpy": np, "scipy": scipy, "PIL": PIL}

        stage_times = {}
        lifetime_vram = dict(max_allocated_gib=0.0, max_reserved_gib=0.0, enforced_cap_gib=HARD_VRAM_GIB)

        # =====================================================================
        # STAGE S1 (PHASE A PART 1): Load PNGs + Clean Gallery (0::3) ONLY! ZERO EVAL PARITY HERE!
        # =====================================================================
        if args.synthetic_mode:
            seen_canon = set()
            seen_inodes = set()
            for rec in img_recs:
                rel_p = rec["rel_path"]
                check_exec((".." not in Path(rel_p).parts) and (not rel_p.startswith("/")), f"Unsafe synth rel_path: {rel_p}")
                fp = confirm_dir / rel_p
                rp = os.path.realpath(str(fp))
                check_exec(rp.startswith(str(confirm_dir) + "/"), f"Synth path escape: {rp}")
                with open(rp, "rb") as f:
                    st = os.fstat(f.fileno())
                    raw = f.read()
                ino_key = (int(st.st_dev), int(st.st_ino))
                check_exec(rp not in seen_canon and ino_key not in seen_inodes, f"Duplicate physical synth PNG: {rel_p}")
                seen_canon.add(rp)
                seen_inodes.add(ino_key)
                check_exec(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Synth PNG digest fail: {rel_p}")
                with Image.open(io.BytesIO(raw)) as im:
                    check_exec(im.size == (rec["width"], rec["height"]) and im.mode == "RGB", "Synth PNG geometry fail")
            check_exec(len(seen_canon) == len(img_recs), "Duplicate canonical synth PNG paths")

            # Generate ONLY gal & cal in Phase A — ZERO eval embeddings exist before freeze! (P0-10!)
            gal_np, synth_cal = synthetic_generate_gal_and_cal(args.synthetic_snr)
            rs_p = np.random.default_rng(49002)
            clean_par_torch = (0.9992 + 0.0005 * rs_p.random(64)).clip(0.995, 0.999999)
            clean_par_cont = (0.9995 + 0.0003 * rs_p.random(64)).clip(0.995, 0.999999)
            clean_gal_parity = dict(
                provenance="SYNTHETIC_CLEAN_GALLERY_FIXTURE",
                pairs_64=PARITY_64_CLEAN_GAL_PAIRS,
                hf_pil_vs_gpu_bicubic_min_cos=float(clean_par_torch.min()),
                hf_pil_vs_gpu_bicubic_mean_cos=float(clean_par_torch.mean()),
                hf_pil_vs_gpu_bicubic_per_sample=[float(x) for x in clean_par_torch],
                hf_pil_vs_hf_cont_min_cos=float(clean_par_cont.min()),
                hf_pil_vs_hf_cont_mean_cos=float(clean_par_cont.mean()),
                hf_pil_vs_hf_cont_per_sample=[float(x) for x in clean_par_cont],
            )
            runtime_digests = collect_runtime_digests(runtime_mods)
            runtime_digests.update(dict(manifest_sha256=manifest_sha, transport_bundle_sha256=transport_sha, tf32_matmul_allowed=False, tf32_cudnn_allowed=False, all_model_params_fp32=True))
            use_gpu = False
        else:
            import torch
            import torch.nn.functional as F
            import transformers
            import safetensors
            import huggingface_hub
            from transformers import AutoModel, AutoImageProcessor

            runtime_mods.update({"torch": torch, "transformers": transformers, "safetensors": safetensors, "huggingface_hub": huggingface_hub})

            # Complete historical manifest authentication (from single read buffer!)
            check_exec(manifest_sha == cc.EXPECTED_CONFIRM_MANIFEST_SHA256, f"CONFIRM manifest SHA mismatch: {manifest_sha}")
            check_exec(manifest.get("split_name") == "ALOI-CONFIRM", f"Wrong split_name: {manifest.get('split_name')}")
            check_exec(manifest.get("n_objects") == 100 and manifest.get("n_views_per_object") == 72 and manifest.get("n_images") == 7200, "Manifest header counts mismatch")
            check_exec(oids == cc.expected_aloi_confirm_object_ids(), "Manifest object_ids_ordered failed R28-ALOI-v1 rank 101..200 check!")
            check_exec(len(img_recs) == 7200, f"Expected 7,200 image records, got {len(img_recs)}")

            # Verify DINOv2 checkpoint & config digests
            m_sha = sha256_file(dino_dir / "model.safetensors")
            c_sha = sha256_file(dino_dir / "config.json")
            p_sha = sha256_file(dino_dir / "preprocessor_config.json")
            check_exec(m_sha == cc.EXPECTED_DINO_SHA256, f"model.safetensors SHA mismatch: {m_sha}")
            check_exec(c_sha == cc.EXPECTED_DINO_CONFIG_SHA256, f"config.json SHA mismatch: {c_sha}")
            check_exec(p_sha == cc.EXPECTED_DINO_PROC_SHA256, f"preprocessor_config.json SHA mismatch: {p_sha}")

            # Pure FP32 + Two-phase +768/-768 MiB host-PID handshake
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.set_float32_matmul_precision("highest")
            torch.cuda.set_per_process_memory_fraction(0.20, 0)

            hs_buf = torch.empty((192, 1024, 1024), dtype=torch.float32, device="cuda:0")
            torch.cuda.synchronize()
            (out_dir / ".handshake_spike_ready").write_text("SPIKE_READY\n")
            tw = time.monotonic()
            while not (out_dir / ".handshake_spike_ack").exists() and (time.monotonic() - tw) < 30.0:
                time.sleep(0.05)
            check_exec((out_dir / ".handshake_spike_ack").exists(), "Phase-A handshake ack timeout")
            del hs_buf
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            (out_dir / ".handshake_free_ready").write_text("FREE_READY\n")
            tw2 = time.monotonic()
            while not (out_dir / ".handshake_free_ack").exists() and (time.monotonic() - tw2) < 30.0:
                time.sleep(0.05)
            check_exec((out_dir / ".handshake_free_ack").exists(), "Phase-B handshake ack timeout")

            dino = AutoModel.from_pretrained(str(dino_dir), local_files_only=True).eval().cuda()
            all_fp32 = all(p.dtype == torch.float32 for p in dino.parameters())
            check_exec(all_fp32, "Non-FP32 parameter detected in DINOv2 model!")
            proc = AutoImageProcessor.from_pretrained(str(dino_dir), local_files_only=True)
            mean_t = torch.tensor(proc.image_mean, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)
            std_t = torch.tensor(proc.image_std, dtype=torch.float32, device="cuda:0").view(1, 3, 1, 1)

            runtime_digests = collect_runtime_digests(runtime_mods)
            runtime_digests.update(dict(
                manifest_sha256=manifest_sha, transport_bundle_sha256=transport_sha,
                model_safetensors_sha256=m_sha, model_config_sha256=c_sha, preprocessor_config_sha256=p_sha,
                tf32_matmul_allowed=False, tf32_cudnn_allowed=False, all_model_params_fp32=all_fp32,
            ))

            # Single-read schema + distinct physical inode verification of all 7,200 PNGs!
            img_map = {(r["object_id"], r["view_idx"]): r for r in img_recs}
            check_exec(len(img_map) == 7200, "Duplicate (object_id, view_idx) key in manifest!")
            imgs_128 = np.empty((100, 72, 128, 128, 3), dtype=np.uint8)
            seen_canon = set()
            seen_inodes = set()
            for ci, oid in enumerate(oids):
                oid_str = f"{oid:04d}"
                for vi in range(72):
                    rec = img_map[(oid, vi)]
                    check_exec(rec["class_idx"] == ci, f"class_idx mismatch: {rec['class_idx']} != {ci}")
                    check_exec(rec["object_id"] == oid and rec["object_id_str"] == oid_str, f"object_id_str mismatch: {rec}")
                    check_exec("angle_deg" in rec and rec["angle_deg"] == vi * 5, f"Missing or wrong angle_deg: {rec}")
                    exp_rel = f"ALOI_CONFIRM/{oid_str}/{oid_str}_r{vi * 5:03d}.png"
                    check_exec(rec["rel_path"] == exp_rel, f"Canonical rel_path mismatch: {rec['rel_path']} != {exp_rel}")
                    fp = confirm_dir / f"{oid_str}/{oid_str}_r{vi * 5:03d}.png"
                    rp = os.path.realpath(str(fp))
                    check_exec(rp.startswith(str(confirm_dir) + "/"), f"Canonical escape: {rp}")
                    with open(rp, "rb") as f:
                        st = os.fstat(f.fileno())
                        raw = f.read()
                    ino_key = (int(st.st_dev), int(st.st_ino))
                    check_exec(rp not in seen_canon and ino_key not in seen_inodes, f"Duplicate physical file/inode: {rp}")
                    seen_canon.add(rp)
                    seen_inodes.add(ino_key)
                    check_exec(len(raw) == rec["bytes"] and hashlib.sha256(raw).hexdigest() == rec["file_sha256"], f"Digest fail: {exp_rel}")
                    with Image.open(io.BytesIO(raw)) as im:
                        check_exec(im.format == "PNG" and im.size == (192, 144) and im.mode == "RGB", f"Geometry fail: {im.format}/{im.size}/{im.mode}")
                        arr144 = np.asarray(im, dtype=np.uint8)
                    padded = np.zeros((192, 192, 3), dtype=np.uint8)
                    padded[24:168, :, :] = arr144
                    imgs_128[ci, vi] = np.asarray(Image.fromarray(padded).resize((128, 128), Image.Resampling.BICUBIC), dtype=np.uint8)
            check_exec(len(seen_canon) == 7200 and len(seen_inodes) == 7200, f"Expected 7,200 unique physical PNGs, got {len(seen_inodes)}")

            def extract_hf_fp32_pil(arr_u8):
                outs = []
                with torch.no_grad():
                    for i in range(0, len(arr_u8), BATCH_SIZE):
                        pils = [Image.fromarray(arr_u8[k]) for k in range(i, min(i + BATCH_SIZE, len(arr_u8)))]
                        pv = proc(images=pils, return_tensors="pt")["pixel_values"].to("cuda:0", dtype=torch.float32)
                        outs.append(F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
                return np.concatenate(outs, axis=0)

            def extract_hf_fp32_cont(arr_f32):
                outs = []
                with torch.no_grad():
                    for i in range(0, len(arr_f32), BATCH_SIZE):
                        pv = proc(images=[arr_f32[k] for k in range(i, min(i + BATCH_SIZE, len(arr_f32)))],
                                  do_rescale=False, input_data_format="channels_last", return_tensors="pt")["pixel_values"].to("cuda:0", dtype=torch.float32)
                        outs.append(F.normalize(dino(pixel_values=pv).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
                return np.concatenate(outs, axis=0)

            def extract_gpu_fp32(x_01):
                outs = []
                with torch.no_grad():
                    for i in range(0, x_01.shape[0], BATCH_SIZE):
                        b = x_01[i:i + BATCH_SIZE]
                        r = F.interpolate(b, size=(256, 256), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
                        r = (r[:, :, 16:240, 16:240] - mean_t) / std_t
                        outs.append(F.normalize(dino(pixel_values=r).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy())
                return np.concatenate(outs, axis=0)

            def gauss_blur_gpu(x, sigma):
                if sigma <= 0.0:
                    return x.clone()
                rad = int(math.ceil(3.0 * sigma))
                coords = torch.arange(-rad, rad + 1, device=x.device, dtype=torch.float32)
                k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
                k1 = k1 / k1.sum()
                kh = k1.view(1, 1, 1, -1).expand(3, 1, 1, -1)
                kv = k1.view(1, 1, -1, 1).expand(3, 1, -1, 1)
                return F.conv2d(F.pad(F.conv2d(F.pad(x, (rad, rad, 0, 0), mode="reflect"), kh, groups=3), (0, 0, rad, rad), mode="reflect"), kv, groups=3)

            def degrade_gpu(x_01, blur_sigma, cut_size, noise_sigma, gen):
                N = x_01.shape[0]
                y = gauss_blur_gpu(x_01, blur_sigma)
                cy = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
                cx = torch.randint(16, 113, (N,), generator=gen, device=x_01.device)
                half = cut_size // 2
                yy = torch.arange(128, device=x_01.device).view(1, 128, 1)
                xx = torch.arange(128, device=x_01.device).view(1, 1, 128)
                mask = ((yy >= (cy.view(N, 1, 1) - half)) & (yy < (cy.view(N, 1, 1) - half + cut_size))
                        & (xx >= (cx.view(N, 1, 1) - half)) & (xx < (cx.view(N, 1, 1) - half + cut_size)))
                y = y.masked_fill(mask.unsqueeze(1), 0.0)
                return (y + torch.randn(y.shape, generator=gen, device=x_01.device, dtype=torch.float32) * noise_sigma).clamp_(0.0, 1.0)

            # Live canonical HF-FP32 clean gallery (0::3 ONLY!) + ACTUAL 64-image clean gallery parity!
            gal_u8 = np.ascontiguousarray(imgs_128[:, 0::3, :, :, :]).reshape(2400, 128, 128, 3)
            gal_np = extract_hf_fp32_pil(gal_u8).astype(np.float64).reshape(100, 24, 768)
            gal_np /= np.maximum(np.linalg.norm(gal_np, axis=-1, keepdims=True), 1e-12)

            clean64_u8 = np.stack([imgs_128[r, v] for (r, v) in PARITY_64_CLEAN_GAL_PAIRS], axis=0)
            clean64_x = torch.from_numpy(clean64_u8).permute(0, 3, 1, 2).float().cuda() / 255.0
            f_gal_pil = np.stack([gal_np[r, v // 3] for (r, v) in PARITY_64_CLEAN_GAL_PAIRS], axis=0)
            f_gal_gpu = extract_gpu_fp32(clean64_x).astype(np.float64)
            f_gal_cont = extract_hf_fp32_cont((clean64_u8.astype(np.float32) / 255.0)).astype(np.float64)
            c_vs_gpu = (f_gal_pil * f_gal_gpu).sum(axis=-1)
            c_vs_cont = (f_gal_pil * f_gal_cont).sum(axis=-1)
            clean_gal_parity = dict(
                provenance="LIVE_CANONICAL_HF_FP32_PIL_VS_GPU_AND_CONT",
                pairs_64=PARITY_64_CLEAN_GAL_PAIRS,
                hf_pil_vs_gpu_bicubic_min_cos=float(c_vs_gpu.min()),
                hf_pil_vs_gpu_bicubic_mean_cos=float(c_vs_gpu.mean()),
                hf_pil_vs_gpu_bicubic_per_sample=[float(x) for x in c_vs_gpu],
                hf_pil_vs_hf_cont_min_cos=float(c_vs_cont.min()),
                hf_pil_vs_hf_cont_mean_cos=float(c_vs_cont.mean()),
                hf_pil_vs_hf_cont_per_sample=[float(x) for x in c_vs_cont],
            )
            del clean64_x

            # Split cal (1::3) to GPU; keep eval (2::3) UNTOUCHED in uint8 RAM until Phase B AFTER freeze! (P0-10!)
            cal_x = torch.from_numpy(np.ascontiguousarray(imgs_128[:, 1::3])).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0
            eval_x_u8 = np.ascontiguousarray(imgs_128[:, 2::3])
            del imgs_128
            use_gpu = True

        (out_dir / "clean_gallery_parity_64.json").write_text(json.dumps(clean_gal_parity, indent=2) + "\n")
        gal_path = raw_dir / "gal_clean_fp64.npy"
        np.save(str(gal_path), np.ascontiguousarray(gal_np, dtype=np.float64))
        s5_raw_manifest = {"gal_clean_fp64.npy": dict(sha256=sha256_file(gal_path), bytes=gal_path.stat().st_size)}
        mark_stage("S1", stage_times)

        # 2. Score matrix helpers (always produces float64 NumPy arrays for canonical CPU brentq!)
        y_np = np.tile(np.repeat(np.arange(cc.N_OBJECTS), cc.N_VIEWS_SPLIT), cc.N_REAL)
        proto_np = gal_np.mean(axis=1)
        proto_np /= np.maximum(np.linalg.norm(proto_np, axis=-1, keepdims=True), 1e-12)

        if use_gpu:
            import torch
            gf_t = torch.from_numpy(np.ascontiguousarray(gal_np)).cuda()
            proto_t = torch.from_numpy(np.ascontiguousarray(proto_np)).cuda()

            def build_dphase_any(q_f64):
                qt = torch.from_numpy(np.ascontiguousarray(q_f64)).cuda()
                dp = (1.0 - (qt.reshape(-1, 768) @ gf_t.reshape(-1, 768).T)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
                return qt, dp, dp.min(dim=4).values

            def score_from_precomp_np(qt, dp, dmin, spc):
                r_sh, p_sh = cc.SPACING_SHIFTS[spc]
                vf = [torch.roll(qt, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2)) for j in range(3)]
                sc_fa = {}
                for m in range(1, 8):
                    act = np.flatnonzero(cc.M_ARR[m])
                    f = vf[act[0]]
                    for j in act[1:]:
                        f = f + vf[j]
                    f = f / f.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    sc_fa[m] = (f.reshape(-1, 768) @ proto_t.T).cpu().numpy()
                del vf
                if spc == "0_D":
                    s0 = (-dmin.reshape(-1, cc.N_OBJECTS)).cpu().numpy()
                    sc_cp = {m: s0 for m in range(1, 8)}
                    return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_cp, indep_pose=sc_cp)
                def _sh(g_ov=None):
                    g_sh = p_sh if g_ov is None else g_ov
                    vs = [torch.roll(dp, shifts=(-r_sh[j], -p_sh[j], -g_sh[j]), dims=(0, 2, 4)) for j in range(3)]
                    o = {}
                    for m in range(1, 8):
                        act = np.flatnonzero(cc.M_ARR[m])
                        dm = vs[act[0]]
                        for j in act[1:]:
                            dm = dm + vs[j]
                        if len(act) > 1:
                            dm = dm / float(len(act))
                        o[m] = (-dm.min(dim=4).values.reshape(-1, cc.N_OBJECTS)).cpu().numpy()
                    del vs
                    return o
                sc_cp = _sh(None)
                sc_wp = _sh(cc.WRONG_POSE_G_SHIFT_60) if spc == "60" else sc_cp
                vi = [torch.roll(dmin, shifts=(-r_sh[j], -p_sh[j]), dims=(0, 2)) for j in range(3)]
                sc_ip = {}
                for m in range(1, 8):
                    act = np.flatnonzero(cc.M_ARR[m])
                    dm = vi[act[0]]
                    for j in act[1:]:
                        dm = dm + vi[j]
                    if len(act) > 1:
                        dm = dm / float(len(act))
                    sc_ip[m] = (-dm.reshape(-1, cc.N_OBJECTS)).cpu().numpy()
                del vi
                return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_wp, indep_pose=sc_ip)
        else:
            def build_dphase_any(q_f64):
                dp = (1.0 - (q_f64.reshape(-1, 768) @ gal_np.reshape(-1, 768).T)).reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, cc.N_OBJECTS, cc.N_VIEWS_SPLIT)
                return q_f64, dp, dp.min(axis=4)

            def score_from_precomp_np(q_f64, dp, dmin, spc):
                r_sh, p_sh = cc.SPACING_SHIFTS[spc]
                vf = [q_f64 if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(q_f64, shift=(-r_sh[j], -p_sh[j]), axis=(0, 2)) for j in range(3)]
                sc_fa = {}
                for m in range(1, 8):
                    act = np.flatnonzero(cc.M_ARR[m])
                    f = vf[act[0]] if len(act) == 1 else sum(vf[j] for j in act)
                    f = f / np.maximum(np.linalg.norm(f, axis=-1, keepdims=True), 1e-12)
                    sc_fa[m] = f.reshape(-1, 768) @ proto_np.T
                if spc == "0_D":
                    s0 = -dmin.reshape(-1, cc.N_OBJECTS)
                    sc_cp = {m: s0 for m in range(1, 8)}
                    return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_cp, indep_pose=sc_cp)
                def _sh(g_ov=None):
                    g_sh = p_sh if g_ov is None else g_ov
                    vs = [dp if (r_sh[j] == 0 and p_sh[j] == 0 and g_sh[j] == 0) else np.roll(dp, shift=(-r_sh[j], -p_sh[j], -g_sh[j]), axis=(0, 2, 4)) for j in range(3)]
                    o = {}
                    for m in range(1, 8):
                        act = np.flatnonzero(cc.M_ARR[m])
                        dm = vs[act[0]] if len(act) == 1 else (sum(vs[j] for j in act) / float(len(act)))
                        o[m] = -dm.min(axis=4).reshape(-1, cc.N_OBJECTS)
                    return o
                sc_cp = _sh(None)
                sc_wp = _sh(cc.WRONG_POSE_G_SHIFT_60) if spc == "60" else sc_cp
                vi = [dmin if (r_sh[j] == 0 and p_sh[j] == 0) else np.roll(dmin, shift=(-r_sh[j], -p_sh[j]), axis=(0, 2)) for j in range(3)]
                sc_ip = {m: -(vi[np.flatnonzero(cc.M_ARR[m])[0]] if cc.M_ARR[m].sum() == 1 else (sum(vi[j] for j in np.flatnonzero(cc.M_ARR[m])) / float(cc.M_ARR[m].sum()))).reshape(-1, cc.N_OBJECTS) for m in range(1, 8)}
                return dict(feature_avg=sc_fa, common_pose=sc_cp, wrong_pose=sc_wp, indep_pose=sc_ip)

        # =====================================================================
        # STAGE S2 (PHASE A PART 2): CALIBRATION-ONLY EXTRACTION, PARALLEL CANONICAL
        # CPU BRENTQ FITTING, IMMUTABLE `confirm_betas.csv` + COMPLETE FREEZE RECEIPT!
        # =====================================================================
        per_obj_u, per_obj_acc = {}, {}
        for lvl in cc.LEVELS:
            for spc in cc.SPACINGS:
                for rx in cc.ALL_RX:
                    for cm in ("fixed_beta1", "subset_beta"):
                        for sp in ("cal", "eval"):
                            per_obj_u[(lvl, spc, rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
                            per_obj_acc[(lvl, spc, rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)

        int8_u, int8_acc = {}, {}
        for rx in ("feature_avg", "common_pose"):
            for cm in ("fixed_beta1", "subset_beta"):
                for sp in ("cal", "eval"):
                    int8_u[("L2", rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
                    int8_acc[("L2", rx, cm, sp)] = np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64)
        int8_l2_fa_frame_u = np.zeros((len(cc.SEEDS), cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 8), dtype=np.float64)

        fitted_betas_store = {}
        fitted_int8_betas = {}
        int8_quant_bounds = {}
        cal_raw_cache = {}

        inv_stats = dict(
            max_fixed_subset_singleton_u_diff=0.0,
            max_fixed_subset_acc_diff=0.0,
            max_interior_beta_grad=0.0,
            any_failed_beta_fit=False,
            failed_beta_records=[],
            max_0D_fa_pred_diff=0,
            max_0D_fa_score_diff=0.0,
            max_0D_kappa3_err=0.0,
            min_60_wp_vs_cp_max_diff=float("inf"),
            singleton_comparisons_checked=0,
        )

        # Build all 45 + 5 cal score dicts & fit in parallel via single canonical CPU NumPy brentq!
        n_fit_workers = min(16, max(4, (os.cpu_count() or 8) // 2))
        betas_rec_all = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=n_fit_workers) as pool:
            for lvl in cc.LEVELS:
                cfg = cc.DEGRADATION_LADDER[lvl]
                slot = cfg["seed_slot"]
                batch_tasks = []
                for si, seed in enumerate(cc.SEEDS):
                    if use_gpu:
                        import torch
                        gen_c = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 1)
                        qc_np = np.stack([extract_gpu_fp32(degrade_gpu(cal_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_c)).reshape(100, 24, 768) for _ in range(cc.N_REAL)], axis=0)
                        torch.cuda.synchronize()
                        lifetime_vram["max_allocated_gib"] = max(lifetime_vram["max_allocated_gib"], float(torch.cuda.max_memory_allocated()) / (1024 ** 3))
                        lifetime_vram["max_reserved_gib"] = max(lifetime_vram["max_reserved_gib"], float(torch.cuda.max_memory_reserved()) / (1024 ** 3))
                        check_resource(lifetime_vram["max_allocated_gib"] <= HARD_VRAM_GIB and lifetime_vram["max_reserved_gib"] <= HARD_VRAM_GIB, f"VRAM breach: {lifetime_vram}")
                    else:
                        qc_np = synth_cal[lvl][seed]

                    qc_obj, dp_c, dmin_c = build_dphase_any(qc_np.astype(np.float64))
                    for spc in cc.SPACINGS:
                        sc_cal = score_from_precomp_np(qc_obj, dp_c, dmin_c, spc)
                        if args.inject_nan_fit and lvl == "L2" and seed == 2401 and spc == "60":
                            sc_cal["feature_avg"][7] = sc_cal["feature_avg"][7].copy()
                            sc_cal["feature_avg"][7][0, 0] = np.nan
                        cal_d = {}
                        for rx_s in cc.BASE_RX:
                            for mk in range(1, 8):
                                if rx_s in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                                    continue
                                if spc != "60" and rx_s == "wrong_pose":
                                    continue
                                if spc == "0_D" and rx_s == "indep_pose":
                                    continue
                                cal_d[f"cal__{rx_s}__m{mk}"] = sc_cal[rx_s][mk]
                        cal_raw_cache[(lvl, spc, seed)] = cal_d
                        batch_tasks.append(("factorial", lvl, si, seed, spc, sc_cal, y_np))
                    del qc_obj, dp_c, dmin_c

                    if lvl == "L2":
                        cal_f32 = np.ascontiguousarray(qc_np.reshape(-1, 768), dtype=np.float32)
                        x8_lo = np.quantile(cal_f32.astype(np.float64), 0.001, axis=0, keepdims=True).astype(np.float32)
                        x8_hi = np.quantile(cal_f32.astype(np.float64), 0.999, axis=0, keepdims=True).astype(np.float32)
                        meta_bytes = x8_lo.tobytes() + x8_hi.tobytes()
                        check_exec(len(meta_bytes) == 6144, "INT8 meta != 6144 B")
                        meta_path = raw_dir / f"int8_l2_seed{seed}_meta.bin"
                        meta_path.write_bytes(meta_bytes)
                        x8_lo_u = np.frombuffer(meta_bytes[:3072], dtype=np.float32).reshape(1, 768).copy()
                        x8_hi_u = np.frombuffer(meta_bytes[3072:], dtype=np.float32).reshape(1, 768).copy()
                        x8_span_u = np.maximum(x8_hi_u - x8_lo_u, np.float32(1e-8))
                        q_u8_c = np.clip(np.round((cal_f32 - x8_lo_u) / x8_span_u * 255.0), 0.0, 255.0).astype(np.uint8)
                        wire_c = cc.serialize_int8_packets_wire(q_u8_c)
                        wire_c_path = raw_dir / f"int8_l2_seed{seed}_cal.wire.bin"
                        wire_c_path.write_bytes(wire_c)
                        q_dec_c = cc.decode_int8_packets_wire(wire_c, q_u8_c.shape[0])
                        check_exec(np.array_equal(q_dec_c, q_u8_c), "INT8 cal wire decode mismatch")
                        xr_c = (q_dec_c.astype(np.float64) / 255.0) * x8_span_u.astype(np.float64) + x8_lo_u.astype(np.float64)
                        xr_c /= np.maximum(np.linalg.norm(xr_c, axis=-1, keepdims=True), 1e-12)
                        ic_obj, idp_c, idm_c = build_dphase_any(xr_c.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768))
                        sc_i8_c = score_from_precomp_np(ic_obj, idp_c, idm_c, "60")
                        cal_raw_cache[("L2_INT8", "60", seed)] = {f"cal__{rx_i}__m{mk}": sc_i8_c[rx_i][mk] for rx_i in ("feature_avg", "common_pose") for mk in range(1, 8)}
                        int8_quant_bounds[seed] = (x8_lo_u, x8_hi_u, x8_span_u, meta_path, dict(file=wire_c_path.name, sha256=sha256_file(wire_c_path), bytes=len(wire_c)))
                        batch_tasks.append(("codec_int8", "L2", si, seed, "60", {rx_i: sc_i8_c[rx_i] for rx_i in ("feature_avg", "common_pose")}, y_np))
                        del ic_obj, idp_c, idm_c, sc_i8_c

                for res in pool.map(_fit_one_cal_task, batch_tasks):
                    if res[0] != "OK":
                        inv_stats["any_failed_beta_fit"] = True
                        inv_stats["failed_beta_records"].append(res[1])
                        raise ExecutionIntegrityError(res[1])
                    _, kind, lv, si, sd, spc, b_rows, fit_d, uc_d, ac_d, msu, msa, mg, scnt = res
                    betas_rec_all.extend(b_rows)
                    inv_stats["max_fixed_subset_singleton_u_diff"] = max(inv_stats["max_fixed_subset_singleton_u_diff"], msu)
                    inv_stats["max_fixed_subset_acc_diff"] = max(inv_stats["max_fixed_subset_acc_diff"], msa)
                    inv_stats["max_interior_beta_grad"] = max(inv_stats["max_interior_beta_grad"], mg)
                    inv_stats["singleton_comparisons_checked"] += scnt
                    if kind == "factorial":
                        for (rx, cm), bm in fit_d.items():
                            fitted_betas_store[(lv, si, spc, rx, cm)] = bm
                        for (rx, cm), arr in uc_d.items():
                            per_obj_u[(lv, spc, rx, cm, "cal")][si] = arr
                        for (rx, cm), arr in ac_d.items():
                            per_obj_acc[(lv, spc, rx, cm, "cal")][si] = arr
                    else:
                        for (rx_i, cm_i), bm in fit_d.items():
                            fitted_int8_betas[(si, rx_i, cm_i)] = bm
                        for (rx_i, cm_i), arr in uc_d.items():
                            int8_u[("L2", rx_i, cm_i, "cal")][si] = arr
                        for (rx_i, cm_i), arr in ac_d.items():
                            int8_acc[("L2", rx_i, cm_i, "cal")][si] = arr

        # Sort confirm_betas.csv deterministically & freeze atomically as mode 0o444 IN PHASE A! (P0-10!)
        betas_rec_all.sort(key=lambda r: (0 if r["scope"] == "factorial" else 1, cc.LEVELS.index(r["level"]), int(r["seed"]), cc.SPACINGS.index(r["spacing"]), cc.ALL_RX.index(r["receiver"]), 0 if r["cal_mode"] == "fixed_beta1" else 1, int(r["subset_size"])))
        check_exec(len(betas_rec_all) == 1110, f"Expected 1,110 beta rows, got {len(betas_rec_all)}")
        betas_csv_path = out_dir / "confirm_betas.csv"
        betas_csv_sha = write_csv_atomic_ro(betas_csv_path, betas_rec_all, readonly=True)

        # Build exact Python-integer H=4/8/16 operators & save to S5 raw archive
        h_tables = {h: cc.build_horizon_tables(h) for h in cc.HORIZONS}
        h16 = h_tables[16]
        op_save = {}
        for h_val in cc.HORIZONS:
            ht = h_tables[h_val]
            op_save[f"H{h_val}__p_full"] = ht["p_full"]
            op_save[f"H{h_val}__p_shuf"] = ht["p_shuf"]
            op_save[f"H{h_val}__p_d"] = ht["p_d"]
            op_save[f"H{h_val}__six_bucket_f"] = ht["six_bucket_f"]
            op_save[f"H{h_val}__lr_keys"] = ht["lr_keys"]
            op_save[f"H{h_val}__meta_counts"] = np.array([ht["count_vectors"], ht["six_states"], ht["six_exact_ratio_buckets"], ht["full_lr_states"], ht["d_states"]], dtype=np.int64)
        op_path = raw_dir / "s5_channel_operators_H4_H8_H16.npz"
        np.savez_compressed(str(op_path), **op_save)
        s5_raw_manifest[op_path.name] = dict(sha256=sha256_file(op_path), bytes=op_path.stat().st_size)

        # Complete Calibration Policy Freeze Receipt covering ALL pooled, per-seed, horizon, codec & betas! (P0-10!)
        cal_fa_l2 = per_obj_u[("L2", "60", "feature_avg", "subset_beta", "cal")]
        cal_cp_l2 = per_obj_u[("L2", "60", "common_pose", "subset_beta", "cal")]
        cal_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], cal_cp_l2, cal_fa_l2)
        refit_mask_l2 = (cal_cp_l2.mean(axis=(0, 1)) >= cal_fa_l2.mean(axis=(0, 1)))

        u1_cal_fa = float(cal_fa_l2.mean(axis=(0, 1))[[1, 2, 4]].mean())
        check_exec(u1_cal_fa > cc.DENOM_TOL, f"L2_CAL_FA_NONPOS_U1:{u1_cal_fa}")
        fc_t1, _ = cc.action_diffs(cal_fa_l2.mean(axis=(0, 1)) / u1_cal_fa, 0.23, "110")
        r_t1_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t1, return_decisions=True)

        fc_t2, _ = cc.action_diffs(cal_sr_l2.mean(axis=(0, 1)), 0.20, "110")
        r_t2_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_t2, return_decisions=True)

        u1_cal_i8 = float(int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=(0, 1))[[1, 2, 4]].mean())
        check_exec(u1_cal_i8 > cc.DENOM_TOL, f"L2_CAL_INT8_NONPOS_U1:{u1_cal_i8}")
        fc_i8, _ = cc.action_diffs(int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=(0, 1)) / u1_cal_i8, 0.23, "110")
        r_i8_cal = cc.exact_policy_rates(h16, cc.P_ENV @ fc_i8, return_decisions=True)

        t1_per_seed_freeze, t2_per_seed_freeze = {}, {}
        for si, sd in enumerate(cc.SEEDS):
            cms = cal_fa_l2[si].mean(axis=0)
            u1s = float(cms[[1, 2, 4]].mean())
            check_exec(u1s > cc.DENOM_TOL, f"L2_CAL_SEED_{sd}_NONPOS_U1:{u1s}")
            fcs_1, _ = cc.action_diffs(cms / u1s, 0.23, "110")
            rs_1 = cc.exact_policy_rates(h16, cc.P_ENV @ fcs_1, return_decisions=True)
            t1_per_seed_freeze[str(sd)] = dict(
                cal_dc=(cc.P_ENV @ fcs_1).tolist(),
                rates={k: rs_1[k].tolist() for k in ("full", "six", "static")},
                decisions=rs_1["decisions"],
            )
            fcs_2, _ = cc.action_diffs(cal_sr_l2[si].mean(axis=0), 0.20, "110")
            rs_2 = cc.exact_policy_rates(h16, cc.P_ENV @ fcs_2, return_decisions=True)
            t2_per_seed_freeze[str(sd)] = dict(
                cal_dc=(cc.P_ENV @ fcs_2).tolist(),
                rates={k: rs_2[k].tolist() for k in ("full", "six", "d", "static")},
                decisions=rs_2["decisions"],
            )

        horizon_cal_freeze = {}
        for h_val in cc.HORIZONS:
            rh1 = cc.exact_policy_rates(h_tables[h_val], cc.P_ENV @ fc_t1, return_decisions=True)
            rh2 = cc.exact_policy_rates(h_tables[h_val], cc.P_ENV @ fc_t2, return_decisions=True)
            horizon_cal_freeze[f"H{h_val}"] = dict(
                t1_rates={k: rh1[k].tolist() for k in ("full", "six", "static")},
                t1_decisions=rh1["decisions"],
                t2_rates={k: rh2[k].tolist() for k in ("full", "six", "d", "static")},
                t2_decisions=rh2["decisions"],
            )

        cal_freeze = dict(
            eval_views_extracted_or_scored=False,
            eval_degraded_parity_deferred_to_phase_b=True,
            confirm_betas_csv_sha256=betas_csv_sha,
            confirm_betas_row_count=len(betas_rec_all),
            frozen_route_from_calib=cc.FROZEN_ROUTE_STR,
            confirm_cal_refit_route_aux="".join("C" if refit_mask_l2[m] else "F" for m in range(1, 8)),
            track1_primary_cal_dc=(cc.P_ENV @ fc_t1).tolist(),
            track1_primary_rates={k: r_t1_cal[k].tolist() for k in ("full", "six", "shuf", "d", "static")},
            track1_primary_decisions=r_t1_cal["decisions"],
            track1_per_seed_cal_policies=t1_per_seed_freeze,
            track2_primary_cal_dc=(cc.P_ENV @ fc_t2).tolist(),
            track2_primary_rates={k: r_t2_cal[k].tolist() for k in ("full", "six", "shuf", "d", "rep5", "static")},
            track2_primary_decisions=r_t2_cal["decisions"],
            track2_per_seed_cal_policies=t2_per_seed_freeze,
            gate_c_int8_cal_dc=(cc.P_ENV @ fc_i8).tolist(),
            gate_c_int8_rates={k: r_i8_cal[k].tolist() for k in ("full", "six", "static")},
            gate_c_int8_decisions=r_i8_cal["decisions"],
            horizon_cal_policies=horizon_cal_freeze,
        )
        cal_freeze_path = out_dir / "calibration_policy_freeze_receipt.json"
        cal_freeze_sha = write_immutable_json(cal_freeze_path, cal_freeze)
        (out_dir / ".cal_freeze_ready").write_text(f"{cal_freeze_sha}\n{betas_csv_sha}\n", encoding="utf-8")
        tw_f = time.monotonic()
        ack_path = out_dir / ".cal_freeze_ack"
        while (not ack_path.exists()) and (time.monotonic() - tw_f) < 30.0:
            time.sleep(0.05)
        check_exec(ack_path.exists(), "Supervisor CAL_POLICY_FREEZE_ATTESTED ack timeout!")
        ack_lines = [ln.strip() for ln in ack_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        check_exec(len(ack_lines) == 2 and ack_lines[0] == cal_freeze_sha and ack_lines[1] == betas_csv_sha, f"CAL_FREEZE_ACK_DIGEST_MISMATCH:{ack_lines}")
        mark_stage("S2", stage_times)

        # =====================================================================
        # STAGE S3 (PHASE B): EVAL (2::3) DEGRADED PARITY + EXTRACTION + SCORING!
        # Strictly AFTER Supervisor `CAL_POLICY_FREEZE_ATTESTED` (mode 0o444)! (P0-10!)
        # =====================================================================
        deg_parity = {}
        if use_gpu:
            import torch
            eval_x = torch.from_numpy(eval_x_u8).permute(0, 1, 4, 2, 3).reshape(2400, 3, 128, 128).float().cuda() / 255.0
            # Reconstruct exact 64 stratified eval views (r, v) where v in (2,20,38,56) -> eval index v//3 in (0,6,12,18)!
            strat_deg_u8 = np.stack([eval_x_u8[r, v // 3] for (r, v) in PARITY_64_DEGRADED_PAIRS], axis=0)
            del eval_x_u8
            strat_x = torch.from_numpy(strat_deg_u8).permute(0, 3, 1, 2).float().cuda() / 255.0
            for tag, pseed in (("L2", 240102), ("L3", 240103), ("M1", 240100), ("M1_r32seed240102", 240102)):
                cfg = cc.DEGRADATION_LADDER[tag.split("_")[0]]
                gp = torch.Generator(device="cuda:0").manual_seed(pseed)
                xd = degrade_gpu(strat_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gp)
                xd_f32 = xd.permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)
                xd_u8 = np.round(xd_f32 * 255.0).clip(0, 255).astype(np.uint8)
                f_gpu = extract_gpu_fp32(xd)
                cs_pil = (extract_hf_fp32_pil(xd_u8) * f_gpu).sum(axis=-1)
                cs_f32 = (extract_hf_fp32_cont(xd_f32) * f_gpu).sum(axis=-1)
                deg_parity[tag] = dict(
                    seed=pseed,
                    hf_pil_uint8_min_cos=float(cs_pil.min()), hf_pil_uint8_mean_cos=float(cs_pil.mean()), hf_pil_uint8_pass_0995=bool(cs_pil.min() >= PARITY_THRESHOLD),
                    hf_cont_fp32_min_cos=float(cs_f32.min()), hf_cont_fp32_mean_cos=float(cs_f32.mean()), hf_cont_fp32_pass_0995=bool(cs_f32.min() >= PARITY_THRESHOLD),
                    per_sample_hf_pil_min5=[float(x) for x in np.sort(cs_pil)[:5]],
                )
                check_exec(float(cs_pil.min()) >= PARITY_THRESHOLD and float(cs_f32.min()) >= PARITY_THRESHOLD, f"PARITY_BELOW_0995:{tag}")
            del strat_x
        else:
            # Generate synthetic eval embeddings strictly HERE in Phase B! (P0-10!)
            synth_eval = synthetic_generate_eval(gal_np, args.synthetic_snr)
            for tag, pseed in (("L2", 240102), ("L3", 240103), ("M1", 240100), ("M1_r32seed240102", 240102)):
                val = 0.9949 if args.inject_parity_fail else 0.9985
                arr_p = np.full(64, val, dtype=np.float64)
                deg_parity[tag] = dict(
                    seed=pseed,
                    hf_pil_uint8_min_cos=float(arr_p.min()), hf_pil_uint8_mean_cos=float(arr_p.mean()), hf_pil_uint8_pass_0995=bool(arr_p.min() >= PARITY_THRESHOLD),
                    hf_cont_fp32_min_cos=float(arr_p.min()), hf_cont_fp32_mean_cos=float(arr_p.mean()), hf_cont_fp32_pass_0995=bool(arr_p.min() >= PARITY_THRESHOLD),
                    per_sample_hf_pil_min5=[float(x) for x in np.sort(arr_p)[:5]],
                )
                check_exec(float(arr_p.min()) >= PARITY_THRESHOLD, f"PARITY_BELOW_0995:{tag}:{val}")

        traces_l2, trace_sha = cc.generate_paired_traces_l2()
        l2_fa_singleton_eval_scores = []
        aux_zeroshot_u_eval = {rx: np.zeros((len(cc.SEEDS), cc.N_OBJECTS, 8), dtype=np.float64) for rx in ("feature_avg", "common_pose")}
        int8_packet_manifest = []
        q_u8_eval_by_seed = {}

        for lvl in cc.LEVELS:
            cfg = cc.DEGRADATION_LADDER[lvl]
            slot = cfg["seed_slot"]
            for si, seed in enumerate(cc.SEEDS):
                if use_gpu:
                    import torch
                    gen_e = torch.Generator(device="cuda:0").manual_seed(seed * 100 + slot * 10 + 2)
                    qe_np = np.stack([extract_gpu_fp32(degrade_gpu(eval_x, cfg["blur_sigma"], cfg["cutout"], cfg["noise_sigma"], gen_e)).reshape(100, 24, 768) for _ in range(cc.N_REAL)], axis=0)
                    torch.cuda.synchronize()
                    lifetime_vram["max_allocated_gib"] = max(lifetime_vram["max_allocated_gib"], float(torch.cuda.max_memory_allocated()) / (1024 ** 3))
                    lifetime_vram["max_reserved_gib"] = max(lifetime_vram["max_reserved_gib"], float(torch.cuda.max_memory_reserved()) / (1024 ** 3))
                    check_resource(lifetime_vram["max_allocated_gib"] <= HARD_VRAM_GIB and lifetime_vram["max_reserved_gib"] <= HARD_VRAM_GIB, f"VRAM breach: {lifetime_vram}")
                else:
                    qe_np = synth_eval[lvl][seed]

                qe_obj, dp_e, dmin_e = build_dphase_any(qe_np.astype(np.float64))
                for spc in cc.SPACINGS:
                    sc_eval = score_from_precomp_np(qe_obj, dp_e, dmin_e, spc)
                    if spc == "60":
                        wp_diff = float(np.max(np.abs(sc_eval["wrong_pose"][7] - sc_eval["common_pose"][7])))
                        check_exec(wp_diff > 1e-3, f"wrong_pose misalignment fail: {wp_diff}")
                        inv_stats["min_60_wp_vs_cp_max_diff"] = min(inv_stats["min_60_wp_vs_cp_max_diff"], wp_diff)

                    save_d = dict(cal_raw_cache.pop((lvl, spc, seed)))
                    for rx_s in cc.BASE_RX:
                        for mk in range(1, 8):
                            if rx_s in ("wrong_pose", "indep_pose") and mk in (1, 2, 4):
                                continue
                            if spc != "60" and rx_s == "wrong_pose":
                                continue
                            if spc == "0_D" and rx_s == "indep_pose":
                                continue
                            save_d[f"eval__{rx_s}__m{mk}"] = sc_eval[rx_s][mk]
                    rf_name = f"raw_scores_{lvl}_{spc}_seed{seed}.npz"
                    rf_path = raw_dir / rf_name
                    np.savez(str(rf_path), **save_d)
                    s5_raw_manifest[rf_name] = dict(sha256=sha256_file(rf_path), bytes=rf_path.stat().st_size)

                    if lvl == "L2" and spc == "60":
                        for mk in (1, 2, 4):
                            l2_fa_singleton_eval_scores.append(sc_eval["feature_avg"][mk])
                        tr_b = transport["auxiliary_zero_shot_transport_params"]["betas_l2_60_subset_beta"]
                        for rx_tr in ("feature_avg", "common_pose"):
                            bm_tr = {int(k): float(v) for k, v in tr_b[rx_tr][str(seed)].items()}
                            u_tr, _ = cc.eval_scores_cpu(sc_eval[rx_tr], bm_tr, y_np)
                            aux_zeroshot_u_eval[rx_tr][si] = u_tr

                    cp_ev_cache = None
                    for rx in cc.BASE_RX:
                        bf = fitted_betas_store[(lvl, si, spc, rx, "fixed_beta1")]
                        bs = fitted_betas_store[(lvl, si, spc, rx, "subset_beta")]
                        same_as_cp = (rx == "wrong_pose" and spc != "60") or (rx == "indep_pose" and spc == "0_D")
                        if same_as_cp and cp_ev_cache is not None:
                            ue_f, ae_f, ue_s, ae_s = cp_ev_cache
                        else:
                            ue_f, ae_f = cc.eval_scores_cpu(sc_eval[rx], bf, y_np)
                            ue_s, ae_s = cc.eval_scores_cpu(sc_eval[rx], bs, y_np)
                            if rx == "common_pose":
                                cp_ev_cache = (ue_f, ae_f, ue_s, ae_s)
                        du = float(np.max(np.abs(ue_f[:, [1, 2, 4]] - ue_s[:, [1, 2, 4]])))
                        da = float(np.max(np.abs(ae_f - ae_s)))
                        check_exec(du <= 1e-12 and da == 0.0, f"Eval singleton invariant breach {lvl}/{seed}/{spc}/{rx}: {du}/{da}")
                        inv_stats["max_fixed_subset_singleton_u_diff"] = max(inv_stats["max_fixed_subset_singleton_u_diff"], du)
                        inv_stats["max_fixed_subset_acc_diff"] = max(inv_stats["max_fixed_subset_acc_diff"], da)
                        inv_stats["singleton_comparisons_checked"] += 300

                        if spc == "0_D":
                            if rx == "feature_avg":
                                ref_arr = sc_eval[rx][4]
                                b1_v = bf[1]
                                ref_p = np.argmax(ref_arr * b1_v, axis=1)
                                for mk in range(1, 8):
                                    m_arr = sc_eval[rx][mk]
                                    inv_stats["max_0D_fa_pred_diff"] = max(inv_stats["max_0D_fa_pred_diff"], int(np.sum(np.argmax(m_arr * b1_v, axis=1) != ref_p)))
                                    inv_stats["max_0D_fa_score_diff"] = max(inv_stats["max_0D_fa_score_diff"], float(np.max(np.abs(m_arr - ref_arr))))
                                check_exec(inv_stats["max_0D_fa_pred_diff"] == 0 and inv_stats["max_0D_fa_score_diff"] <= 1e-13, "0_D idempotence fail")
                            mf = ue_f.mean(axis=0)
                            u1_0d = float(mf[[1, 2, 4]].mean())
                            if u1_0d > cc.DENOM_TOL:
                                k3_0d = float((mf / u1_0d) @ cc.SIGNS)
                                inv_stats["max_0D_kappa3_err"] = max(inv_stats["max_0D_kappa3_err"], abs(k3_0d - 1.0))
                                check_exec(abs(k3_0d - 1.0) <= 1e-10, f"0_D kappa3 != 1.0: {k3_0d}")
                            elif lvl == "L2":
                                raise ExecutionIntegrityError(f"L2_0D_NONPOS_U1:{u1_0d}")

                        per_obj_u[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ue_f
                        per_obj_acc[(lvl, spc, rx, "fixed_beta1", "eval")][si] = ae_f
                        per_obj_u[(lvl, spc, rx, "subset_beta", "eval")][si] = ue_s
                        per_obj_acc[(lvl, spc, rx, "subset_beta", "eval")][si] = ae_s

                    b1_cp = fitted_betas_store[(lvl, si, spc, "common_pose", "fixed_beta1")][1]
                    sc_e_lp, sc_e_la = cc.alt_pool_from_cp_cpu(sc_eval["common_pose"], b1_cp)
                    for rx_a, sce_a in (("log_opinion_pool", sc_e_lp), ("late_probability", sc_e_la)):
                        for cm_a in ("fixed_beta1", "subset_beta"):
                            uea, aea = cc.eval_scores_cpu(sce_a, fitted_betas_store[(lvl, si, spc, rx_a, cm_a)], y_np)
                            per_obj_u[(lvl, spc, rx_a, cm_a, "eval")][si] = uea
                            per_obj_acc[(lvl, spc, rx_a, cm_a, "eval")][si] = aea
                    del sc_eval, sc_e_lp, sc_e_la
                del qe_obj, dp_e, dmin_e

                if lvl == "L2":
                    x8_lo_u, x8_hi_u, x8_span_u, meta_path, cal_pkt_info = int8_quant_bounds[seed]
                    ev_f32 = np.ascontiguousarray(qe_np.reshape(-1, 768), dtype=np.float32)
                    q_u8_e = np.clip(np.round((ev_f32 - x8_lo_u) / x8_span_u * 255.0), 0.0, 255.0).astype(np.uint8)
                    wire_e = cc.serialize_int8_packets_wire(q_u8_e)
                    wire_e_path = raw_dir / f"int8_l2_seed{seed}_eval.wire.bin"
                    wire_e_path.write_bytes(wire_e)
                    q_dec_e = cc.decode_int8_packets_wire(wire_e, q_u8_e.shape[0])
                    check_exec(np.array_equal(q_dec_e, q_u8_e), "INT8 eval wire decode mismatch")
                    q_u8_eval_by_seed[seed] = q_dec_e

                    xr_e = (q_dec_e.astype(np.float64) / 255.0) * x8_span_u.astype(np.float64) + x8_lo_u.astype(np.float64)
                    xr_e /= np.maximum(np.linalg.norm(xr_e, axis=-1, keepdims=True), 1e-12)
                    ie_obj, idp_e, idm_e = build_dphase_any(xr_e.reshape(cc.N_REAL, cc.N_OBJECTS, cc.N_VIEWS_SPLIT, 768))
                    sc_i8_e = score_from_precomp_np(ie_obj, idp_e, idm_e, "60")

                    save_i8 = dict(cal_raw_cache.pop(("L2_INT8", "60", seed)))
                    for rx_i in ("feature_avg", "common_pose"):
                        for mk in range(1, 8):
                            save_i8[f"eval__{rx_i}__m{mk}"] = sc_i8_e[rx_i][mk]
                    rf_i8_name = f"raw_scores_L2_INT8_60_seed{seed}.npz"
                    rf_i8_path = raw_dir / rf_i8_name
                    np.savez(str(rf_i8_path), **save_i8)
                    s5_raw_manifest[rf_i8_name] = dict(sha256=sha256_file(rf_i8_path), bytes=rf_i8_path.stat().st_size)
                    int8_packet_manifest.append(dict(
                        seed=seed, meta_file=meta_path.name, meta_sha256=sha256_file(meta_path), meta_bytes=6144,
                        packets=dict(cal=cal_pkt_info, eval=dict(file=wire_e_path.name, sha256=sha256_file(wire_e_path), bytes=len(wire_e))),
                    ))
                    for rx_i in ("feature_avg", "common_pose"):
                        for cm_i in ("fixed_beta1", "subset_beta"):
                            bmap_i = fitted_int8_betas[(si, rx_i, cm_i)]
                            if rx_i == "feature_avg" and cm_i == "subset_beta":
                                uei, aei, ufi = cc.eval_scores_cpu(sc_i8_e[rx_i], bmap_i, y_np, return_frame_u=True)
                                int8_l2_fa_frame_u[si] = ufi
                            else:
                                uei, aei = cc.eval_scores_cpu(sc_i8_e[rx_i], bmap_i, y_np)
                            int8_u[("L2", rx_i, cm_i, "eval")][si] = uei
                            int8_acc[("L2", rx_i, cm_i, "eval")][si] = aei
                    del ie_obj, idp_e, idm_e, sc_i8_e

        if use_gpu:
            import torch
            torch.cuda.synchronize()
            lifetime_vram["max_allocated_gib"] = max(lifetime_vram["max_allocated_gib"], float(torch.cuda.max_memory_allocated()) / (1024 ** 3))
            lifetime_vram["max_reserved_gib"] = max(lifetime_vram["max_reserved_gib"], float(torch.cuda.max_memory_reserved()) / (1024 ** 3))
            check_resource(lifetime_vram["max_allocated_gib"] <= HARD_VRAM_GIB and lifetime_vram["max_reserved_gib"] <= HARD_VRAM_GIB, f"Final lifetime VRAM breach: {lifetime_vram}")

        # Verify ALL 24,000 bursts (576,000 slots, 72,000 flush pkts, 0 mismatches) from persisted wire bytes! (P0-09!)
        wire_all24k_receipt = cc.verify_all_24000_bursts_wire_schedule(q_u8_eval_by_seed, traces_l2)
        mark_stage("S3", stage_times)

        # =====================================================================
        # STAGE S4: Evaluate ALL Scientific Gates, Restored R28 g2/g3, Two-Axis & Provisional Exports
        # =====================================================================
        acc1_l2_frac = cc.exact_fractional_acc1_from_scores(l2_fa_singleton_eval_scores, y_np)
        optical_elig = cc.check_optical_eligibility(acc1_l2_frac)

        boot_w, boot_idx_i32, boot_idx_sha = cc.build_r28_bootstrap_matrix()
        b_path = raw_dir / "bootstrap_indices_int32.npy"
        np.save(str(b_path), np.ascontiguousarray(boot_idx_i32, dtype="<i4"))
        s5_raw_manifest[b_path.name] = dict(sha256=sha256_file(b_path), bytes=b_path.stat().st_size, raw_bytes_sha256=boot_idx_sha)

        gates = {"gate_a": {}, "gate_b": {}, "gate_c": {}, "horizon_scaling": {}}
        decomp_rows = []
        g2_g3_k3 = {}
        for lvl in cc.LEVELS:
            u_lvl_ev = {(spc, rx, cm): per_obj_u[(lvl, spc, rx, cm, "eval")] for spc in cc.SPACINGS for rx in cc.BASE_RX for cm in ("fixed_beta1", "subset_beta")}
            gb = cc.evaluate_track1_gate_b(u_lvl_ev, boot_w)
            gates["gate_b"][lvl] = gb
            decomp_rows.append(dict(
                level=lvl, max_nonpos_u1_boot=gb["max_nonpos_u1_boot"],
                T=gb["T"], T_ci95_lo=gb["T_ci95"][0], T_ci95_hi=gb["T_ci95"][1],
                R_ord=gb["R"], R_ci95_lo=gb["R_ci95"][0], R_ci95_hi=gb["R_ci95"][1],
                A_ord=gb["A"], A_ci95_lo=gb["A_ci95"][0], A_ci95_hi=gb["A_ci95"][1],
                B_ord=gb["B"], B_ci95_lo=gb["B_ci95"][0], B_ci95_hi=gb["B_ci95"][1],
                R_rev=gb["R_prime"], R_rev_ci95_lo=gb["R_prime_ci95"][0], R_rev_ci95_hi=gb["R_prime_ci95"][1],
                A_rev=gb["A_prime"], A_rev_ci95_lo=gb["A_prime_ci95"][0], A_rev_ci95_hi=gb["A_prime_ci95"][1],
                B_rev=gb["B_prime"], B_rev_ci95_lo=gb["B_prime_ci95"][0], B_rev_ci95_hi=gb["B_prime_ci95"][1],
                J_interaction=gb["J"], J_ci95_lo=gb["J_ci95"][0], J_ci95_hi=gb["J_ci95"][1],
                abs_sup_FA_minus_C1=gb["abs_sup"], abs_sup_ci95_lo=gb["abs_sup_ci95"][0], abs_sup_ci95_hi=gb["abs_sup_ci95"][1],
                T_0D=gb["T_0D"], T_0I=gb["T_0I"],
                T_60_minus_T_0D=gb["T_60_minus_T_0D"], T_60_minus_T_0D_ci95_lo=gb["T_60_minus_T_0D_ci95"][0], T_60_minus_T_0D_ci95_hi=gb["T_60_minus_T_0D_ci95"][1],
                T_60_minus_T_0I=gb["T_60_minus_T_0I"], T_60_minus_T_0I_ci95_lo=gb["T_60_minus_T_0I_ci95"][0], T_60_minus_T_0I_ci95_hi=gb["T_60_minus_T_0I_ci95"][1],
                telescoping_err=gb["telescoping_err"], gate_b_class=gb["classification"],
            ))
            # Restored registered R28 incremental g2, g3, kappa3 diagnostics! (P0-17 FIXED!)
            g2_g3_k3[lvl] = {}
            for rx in cc.ALL_RX:
                for cm in ("fixed_beta1", "subset_beta"):
                    u8_m = per_obj_u[(lvl, "60", rx, cm, "eval")].mean(axis=(0, 1))
                    g2_g3_k3[lvl][f"{rx}__{cm}"] = cc.compute_r28_g2_g3_k3(u8_m)

        ga_l2_r28 = cc.evaluate_track1_gate_a(cal_fa_l2, per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")], h16, boot_w, 0.23, "110")
        ga_m1_r28 = cc.evaluate_track1_gate_a(per_obj_u[("M1", "60", "feature_avg", "subset_beta", "cal")], per_obj_u[("M1", "60", "feature_avg", "subset_beta", "eval")], h16, boot_w, 0.23, "110")
        gates["gate_a"]["L2"] = dict(r28_locked_fa_w023=ga_l2_r28)
        gates["gate_a"]["M1"] = dict(r28_locked_fa_w023=ga_m1_r28)

        gc_l2_r28 = cc.evaluate_track1_gate_c_codec(
            int8_u[("L2", "feature_avg", "subset_beta", "cal")].mean(axis=0),
            int8_u[("L2", "feature_avg", "subset_beta", "eval")].mean(axis=0),
            cal_fa_l2.mean(axis=0), per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")].mean(axis=0),
            h16, boot_w, 0.23, "110",
        )
        i8_sr_c = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], int8_u[("L2", "common_pose", "subset_beta", "cal")], int8_u[("L2", "feature_avg", "subset_beta", "cal")])
        i8_sr_e = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], int8_u[("L2", "common_pose", "subset_beta", "eval")], int8_u[("L2", "feature_avg", "subset_beta", "eval")])
        ev_sr_l2 = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], per_obj_u[("L2", "60", "common_pose", "subset_beta", "eval")], per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")])
        gc_l2_sr_aux = cc.evaluate_track1_gate_c_codec(i8_sr_c.mean(axis=0), i8_sr_e.mean(axis=0), cal_sr_l2.mean(axis=0), ev_sr_l2.mean(axis=0), h16, boot_w, 0.20, "110")

        inter_res, u_unc_obj, u_int_obj = cc.evaluate_interleaver_1blk(int8_l2_fa_frame_u, traces_l2, int8_u[("L2", "feature_avg", "subset_beta", "eval")], boot_w)
        inter_res["trace_uint8_sha256"] = trace_sha
        inter_res["wire_schedule_all_24000_bursts"] = wire_all24k_receipt
        tr_path = raw_dir / "l2_int8_interleaver_traces.npz"
        np.savez_compressed(str(tr_path), frame_u=int8_l2_fa_frame_u, traces=traces_l2, u_unc_obj=u_unc_obj, u_int_obj=u_int_obj)
        s5_raw_manifest[tr_path.name] = dict(sha256=sha256_file(tr_path), bytes=tr_path.stat().st_size, trace_uint8_sha256=trace_sha)
        gates["gate_c"] = dict(r28_locked_fa_w023=gc_l2_r28, aux_track2_sr_w020=gc_l2_sr_aux, l2_interleaver_1blk=inter_res)

        ev_sr_l2_m = ev_sr_l2.mean(axis=(0, 1))
        de_h_t2 = cc.P_ENV @ cc.action_diffs(ev_sr_l2_m, 0.20, "110")[0]
        for h_val in cc.HORIZONS:
            ht = h_tables[h_val]
            rh_t1 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t1)
            rh_t2 = cc.exact_policy_rates(ht, cc.P_ENV @ fc_t2)
            fl_h2 = float(((rh_t2["full"] - rh_t2["static"]) * de_h_t2).mean())
            d_h2 = float(((rh_t2["d"] - rh_t2["static"]) * de_h_t2).mean())
            fs_h2 = float(((rh_t2["full"] - rh_t2["six"]) * de_h_t2).mean())
            gates["horizon_scaling"][f"H{h_val}"] = dict(
                count_vectors=ht["count_vectors"], six_states=ht["six_states"], six_exact_ratio_buckets=ht["six_exact_ratio_buckets"],
                full_lr_states=ht["full_lr_states"], d_states=ht["d_states"],
                track1_l2_fa_w023_policy_rates={k: rh_t1[k].tolist() for k in ("full", "six", "static")},
                track2_l2_sr_w020=dict(Full_minus_Static_nat=fl_h2, Full_minus_Six_nat=fs_h2, D_minus_Static_nat=d_h2, D_over_Full=(float(d_h2 / fl_h2) if fl_h2 > cc.DENOM_TOL else None)),
            )

        t2_res = cc.evaluate_track2_all_gates(
            cal_fa_l2, per_obj_u[("L2", "60", "feature_avg", "subset_beta", "eval")],
            cal_cp_l2, per_obj_u[("L2", "60", "common_pose", "subset_beta", "eval")],
            gates["gate_b"]["L2"], inv_stats["max_fixed_subset_singleton_u_diff"], h16, boot_w,
        )

        # Strictly non-gating auxiliary zero-shot CALIB transport diagnostic
        aux_zs_sr_ev = np.where(cc.FROZEN_ROUTE_BOOL8[None, None, :], aux_zeroshot_u_eval["common_pose"], aux_zeroshot_u_eval["feature_avg"]).mean(axis=(0, 1))
        tr_sr_cal = np.array(transport["auxiliary_zero_shot_transport_params"]["cal_mean_u_8_float64"]["strong_rx_FFCFFCC"], dtype=np.float64)
        rs_zs = cc.exact_policy_rates(h16, cc.P_ENV @ cc.action_diffs(tr_sr_cal, 0.20, "110")[0])
        de_zs = cc.P_ENV @ cc.action_diffs(aux_zs_sr_ev, 0.20, "110")[0]
        aux_zeroshot = dict(
            classification="STRICTLY_NON_GATING_AUXILIARY_DIAGNOSTIC",
            source_bundle_sha256=transport_sha,
            Full_minus_Static_nat=float(((rs_zs["full"] - rs_zs["static"]) * de_zs).mean()),
            Full_minus_Six_nat=float(((rs_zs["full"] - rs_zs["six"]) * de_zs).mean()),
            D_minus_Static_nat=float(((rs_zs["d"] - rs_zs["static"]) * de_zs).mean()),
        )

        exact_m1_diag = dict(
            classification="SEPARATE_ZERO_TUNING_M1_DIAGNOSTIC",
            gate_a_m1_r28=ga_m1_r28,
            gate_b_m1=gates["gate_b"]["M1"],
        )

        # Complete 270-row Two-Axis table (3 levels x 2 cal_modes x 3 receivers x 3 pairs x 5 weights)
        twoaxis_rows = []
        for lvl in cc.LEVELS:
            for cm in ("fixed_beta1", "subset_beta"):
                cf5 = per_obj_u[(lvl, "60", "feature_avg", cm, "cal")]
                ef5 = per_obj_u[(lvl, "60", "feature_avg", cm, "eval")]
                cc5 = per_obj_u[(lvl, "60", "common_pose", cm, "cal")]
                ec5 = per_obj_u[(lvl, "60", "common_pose", cm, "eval")]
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
                            twoaxis_rows.append(dict(
                                level=lvl, cal_mode=cm, receiver=rxn, pick_mask=pm, pair_chosen=pl,
                                is_cal_opt_pair=(pl == best_pl), w=wv, u1_nat=u1_e,
                                w_lo_cal=rtc["w_lo"], w_hi_cal=rtc["w_hi"], w_lo_eval=rte["w_lo"], w_hi_eval=rte["w_hi"],
                                U_static_nat=u_st, Six_minus_Static_nat=u_six - u_st, D_minus_Static_nat=d_st,
                                Full_minus_Static_nat=fl_st, Full_ci95_lo=ci_fl[0], Full_ci95_hi=ci_fl[1],
                                Full_minus_Six_nat=u_fl - u_six, Full_minus_Six_ci95_lo=ci_fs[0], Full_minus_Six_ci95_hi=ci_fs[1],
                                D_ni95_margin_nat=d_st - 0.95 * fl_st, D_ni95_ci95_lo=ci_ni[0], D_ni95_ci95_hi=ci_ni[1],
                                D_rep5_eps20_nat=u_r5 - u_st, D_over_Full=(float(d_st / fl_st) if fl_st > cc.DENOM_TOL else None),
                            ))

        # Check ALL Priority-2 execution integrity criteria on primary L2!
        exec_reasons = []
        if inv_stats["any_failed_beta_fit"]:
            exec_reasons.append("BETA_FIT_FAILED")
        if not ga_l2_r28["valid_denom"] or ga_l2_r28["n_nonpos_u1_boot"] > 0:
            exec_reasons.append(f"L2_GATE_A_INVALID_DENOM:{ga_l2_r28['n_nonpos_u1_boot']}")
        if not gates["gate_b"]["L2"]["valid_denom"] or gates["gate_b"]["L2"]["max_nonpos_u1_boot"] > 0:
            exec_reasons.append(f"L2_GATE_B_INVALID_DENOM:{gates['gate_b']['L2']['max_nonpos_u1_boot']}")
        if not gc_l2_r28["valid_denom"] or gc_l2_r28["n_nonpos_u1_boot"] > 0:
            exec_reasons.append("L2_GATE_C_INVALID_DENOM")
        if not inter_res["valid_denom"] or inter_res["n_nonpos_u1_boot"] > 0:
            exec_reasons.append("L2_INTERLEAVER_INVALID_DENOM")

        provisional_gt = dict(
            schema_version="R49_QUAL3_V1",
            status="PROVISIONAL_AWAITING_SUPERVISOR_REPLAY_AND_FINAL_ADJUDICATION",
            optical_eligibility=optical_elig,
            gates=gates,
            track2=t2_res,
            exact_m1_diagnostic=exact_m1_diag,
            aux_zeroshot_transport=aux_zeroshot,
            rep5_feedback_spec=cc.REP5_FEEDBACK_SPEC,
            rs31_analytical_spec=cc.RS31_ANALYTICAL_SPEC,
            execution_integrity_reasons=exec_reasons,
        )
        bad_nf = cc.find_unexpected_nonfinite({"provisional_gt": provisional_gt, "cal_freeze": cal_freeze, "g2_g3_k3": g2_g3_k3})
        if bad_nf:
            exec_reasons.append(f"UNEXPECTED_NONFINITE:{bad_nf[:5]}")
            provisional_gt["execution_integrity_reasons"] = exec_reasons

        # Export public NPZs (< 2 MB each), CSVs & provisional JSONs into child_artifacts/
        npz60 = {}
        for lvl in cc.LEVELS:
            for rx in cc.ALL_RX:
                for cm in ("fixed_beta1", "subset_beta"):
                    for sp in ("cal", "eval"):
                        npz60[f"u__{lvl}__{rx}__{cm}__{sp}"] = per_obj_u[(lvl, "60", rx, cm, sp)]
                        npz60[f"a__{lvl}__{rx}__{cm}__{sp}"] = per_obj_acc[(lvl, "60", rx, cm, sp)]
        for rx_i in ("feature_avg", "common_pose"):
            for cm_i in ("fixed_beta1", "subset_beta"):
                for sp in ("cal", "eval"):
                    npz60[f"int8_u__L2__{rx_i}__{cm_i}__{sp}"] = int8_u[("L2", rx_i, cm_i, sp)]
                    npz60[f"int8_a__L2__{rx_i}__{cm_i}__{sp}"] = int8_acc[("L2", rx_i, cm_i, sp)]
        np.savez_compressed(str(out_dir / "confirm_spacing60_per_object.npz"), **npz60)

        npz_ctrl = {}
        for lvl in cc.LEVELS:
            for spc in ("0_D", "0_I"):
                for rx in cc.ALL_RX:
                    for cm in ("fixed_beta1", "subset_beta"):
                        for sp in ("cal", "eval"):
                            npz_ctrl[f"u__{lvl}__{spc}__{rx}__{cm}__{sp}"] = per_obj_u[(lvl, spc, rx, cm, sp)]
                            npz_ctrl[f"a__{lvl}__{spc}__{rx}__{cm}__{sp}"] = per_obj_acc[(lvl, spc, rx, cm, sp)]
        np.savez_compressed(str(out_dir / "confirm_controls_0D_0I_per_object.npz"), **npz_ctrl)

        write_csv_atomic_ro(out_dir / "confirm_decomp.csv", decomp_rows, readonly=False)
        write_csv_atomic_ro(out_dir / "confirm_twoaxis.csv", twoaxis_rows, readonly=False)
        (out_dir / "s5_g2_g3_k3_diagnostics.json").write_text(json.dumps(g2_g3_k3, indent=2, sort_keys=True) + "\n")
        (out_dir / "provisional_scientific_results.json").write_text(json.dumps(provisional_gt, indent=2, sort_keys=True) + "\n")

        provisional_summary = dict(
            schema_version="R49_QUAL3_V1",
            attempt_id=os.environ.get("R49_ATTEMPT_ID", "STANDALONE"),
            synthetic_mode=bool(args.synthetic_mode),
            utc=datetime.now(timezone.utc).isoformat(),
            stage_times=stage_times,
            runtime_digests=runtime_digests,
            lifetime_gpu_vram=lifetime_vram,
            clean_gallery_parity_64_file="clean_gallery_parity_64.json",
            degraded_parity_64_phase_b=deg_parity,
            invariants=inv_stats,
            calibration_policy_freeze_sha256=cal_freeze_sha,
            confirm_betas_csv_sha256=betas_csv_sha,
            bootstrap_indices_int32_sha256=boot_idx_sha,
            trace_uint8_sha256=trace_sha,
            int8_packet_manifest=int8_packet_manifest,
            s5_raw_manifest=s5_raw_manifest,
            administrative_disclosures=dict(
                rs31_cooperative_restriction=cc.RS31_ANALYTICAL_SPEC["disclaimer"],
                r25_l1_probe_disclosure="Historical R25 83.83% L1 probe receipt remains unavailable; R26 84.54% is a separately charged replacement measurement (0.71 pp discrepancy).",
            ),
            execution_integrity_reasons=exec_reasons,
        )
        (out_dir / "provisional_summary.json").write_text(json.dumps(provisional_summary, indent=2, sort_keys=True) + "\n")

        if args.inject_late_s4_sleep > 0.0:
            time.sleep(args.inject_late_s4_sleep)
        mark_stage("S4", stage_times)
        if exec_reasons:
            raise ExecutionIntegrityError("; ".join(exec_reasons))

    except ResourceCapBreachError as exc:
        (out_dir / "resource_failure_receipt.json").write_text(json.dumps(dict(
            utc=datetime.now(timezone.utc).isoformat(), elapsed_s=round(time.monotonic() - t0, 4),
            failure_type="RESOURCE_CAP_BREACH", reason=str(exc),
        ), indent=2) + "\n")
        print(f"RESOURCE_CAP_BREACH: {exc}", file=sys.stderr, flush=True)
        sys.exit(cc.RC_RESOURCE_FAIL)
    except ExecutionIntegrityError as exc:
        (out_dir / "execution_failure_receipt.json").write_text(json.dumps(dict(
            utc=datetime.now(timezone.utc).isoformat(), elapsed_s=round(time.monotonic() - t0, 4),
            failure_type="EXECUTION_INTEGRITY_ERROR", reason=str(exc),
        ), indent=2) + "\n")
        print(f"EXECUTION_INTEGRITY_ERROR: {exc}", file=sys.stderr, flush=True)
        sys.exit(cc.RC_EXEC_FAIL)


if __name__ == "__main__":
    main()
