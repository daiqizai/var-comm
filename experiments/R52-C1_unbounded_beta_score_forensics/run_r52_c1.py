#!/usr/bin/env python3
"""
R52-C1 (Main Track ~80%, ZERO ALOI-CONFIRM Touch):
Unbounded Inverse-Temperature Sensitivity Sweep (`beta_cap in {50, 100, 300, 1000, 5000}`)
& Direct Raw-Score Prototype-Attraction Forensics on ALOI-CALIB (N=100) + COIL-100.

Directly closes R51-AUDIT-C1 P1-02 (prototype-attraction hypothesis) and P1-03 (VGGT 71/96 beta=100 cap):
  1. Sweeps `beta_cap in {50, 100, 300, 1000, 5000}` on exact raw 100-class cosine score tensors
     for 10 receivers across DINOv2-B & VGGT-DINOv2-L:
       {Frozen_FA, QualityGate_3Way, QualityGate_COILtoALOI, LearnedAttn_3Way, LearnedAttn_COILtoALOI}.
  2. Verifies exact parity at `beta_cap = 100` against R51-C1, checks whether `beta_cap = 5000` achieves
     0/12 saturation, and re-tests ALL key paired contrasts (u3, K, eval width, eval mid, F-St, F-BestEv, F-6)
     at every `beta_cap`!
  3. Direct raw-score prototype-attraction forensics on eval queries:
       - Fraction of wrong top-1 predictions landing in the 50 head-training classes (`train_idx`)
         vs the 50 non-training classes (`cal_idx U eval_idx`, chance = 50.0%).
       - Mean raw cosine shift `E[max_{train50} s - max_{unseen50} s]` and `E[mean_{train50} s - mean_{unseen50} s]`.
       - Mean & median true-class rank (1..100), plus top-1 accuracy restricted to the 50 unseen classes
         (and cal-mean-centered class debiasing counterfactual!).
  4. Persists full lossless per-object utilities `u_eval_obj_8` & `u_cal_folds_8` at ALL 5 `beta_cap` values
     plus raw forensic metrics for independent xhigh recomputation (0.0 error).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import sys
import time
from fractions import Fraction
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

T0 = time.monotonic()
WT = Path("<WORKTREE>")
CACHE = Path("<PRIVATE_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
R50_C1_DIR = WT / "experiments/R50-C1_cross_arch_strong_fusion"
R51_C1_DIR = WT / "experiments/R51-C1_threeway_crossdomain_fusion"
VGGT_REPO = Path("<PRIVATE_PFS_ROOT>/external_l1_l2_parallel_verify_20261226/repos/vggt")
OUT_DIR = WT / "experiments/R52-C1_unbounded_beta_score_forensics"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(R51_C1_DIR), str(R50_C1_DIR), str(PY_OVERLAY), str(VGGT_REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch

import exact_policy_core as epc1
import exact_policy_core_v2 as epc2
import run_r51_c1 as r51

BETA_CAPS = (50.0, 100.0, 300.0, 1000.0, 5000.0)
BOOT_DRAWS = 20000
BOOT_SEED = 20261232


def compute_prototype_forensics(fold_specs: list) -> dict:
    """
    Direct raw-score forensics on 3-view (mask 7) and 1-view (masks 1,2,4) eval queries across all 4 folds!
    Measures whether wrong top-1 predictions disproportionately land in the 50 head-training classes (`train_idx`)
    vs the 50 non-training classes (`cal_idx U eval_idx`), plus mean true rank, raw cosine shift,
    unseen-50 restricted Acc, and cal-centered counterfactual Acc!
    """
    n_s = fold_specs[0]["eval_scores"][7].shape[0]
    n_v = fold_specs[0]["eval_scores"][7].shape[2]

    out = {}
    for label, masks in (("m1_single", (1, 2, 4)), ("m7_threeview", (7,))):
        total_q = 0
        correct_100 = 0
        wrong_total = 0
        wrong_in_train50 = 0
        wrong_in_non_train50 = 0
        correct_unseen50_only = 0
        correct_cal_centered = 0
        true_ranks = []
        max_tr_minus_un = []
        mean_tr_minus_un = []
        # Per-object arrays (100,) for paired CIs
        obj_acc100 = np.zeros(100, dtype=np.float64)
        obj_wrong_tr_frac = np.full(100, np.nan, dtype=np.float64)
        obj_true_rank = np.zeros(100, dtype=np.float64)
        obj_unseen50_acc = np.zeros(100, dtype=np.float64)
        obj_centered_acc = np.zeros(100, dtype=np.float64)

        for fi, fd in enumerate(fold_specs):
            tr_idx = np.asarray(fd["train_idx"], dtype=np.int64)
            ev_idx = np.asarray(fd["eval_idx"], dtype=np.int64)
            tr_mask = np.zeros(100, dtype=bool)
            tr_mask[tr_idx] = True
            un_mask = ~tr_mask  # cal_idx U eval_idx (50 classes never seen in ALOI head training!)

            # Per-class mean cosine bias estimated strictly on cal_scores (25 unseen cal objects)
            cal_cat = np.concatenate([fd["cal_scores"][m].reshape(-1, 100) for m in masks], axis=0)
            cal_class_mean = cal_cat.mean(axis=0, keepdims=True)  # (1, 100)

            for oi_local, obj_id in enumerate(ev_idx):
                s_obj = np.concatenate([fd["eval_scores"][m][:, oi_local, :, :].reshape(-1, 100) for m in masks], axis=0)
                n_q = s_obj.shape[0]
                total_q += n_q
                pred = np.argmax(s_obj, axis=1)
                is_cor = (pred == obj_id)
                n_cor = int(np.sum(is_cor))
                correct_100 += n_cor
                obj_acc100[obj_id] = n_cor / float(n_q)

                wr = pred[~is_cor]
                wrong_total += len(wr)
                if len(wr) > 0:
                    w_tr = int(np.sum(tr_mask[wr]))
                    wrong_in_train50 += w_tr
                    wrong_in_non_train50 += (len(wr) - w_tr)
                    obj_wrong_tr_frac[obj_id] = w_tr / float(len(wr))

                # Exact true-class rank (1 = best, 100 = worst; tie-conservative strict >)
                s_true = s_obj[:, obj_id:obj_id + 1]
                ranks = 1 + np.sum(s_obj > s_true, axis=1)
                true_ranks.append(ranks)
                obj_true_rank[obj_id] = float(np.mean(ranks))

                # Cosine margin shift between train50 and unseen50 classes
                max_tr_minus_un.append(np.max(s_obj[:, tr_mask], axis=1) - np.max(s_obj[:, un_mask], axis=1))
                mean_tr_minus_un.append(np.mean(s_obj[:, tr_mask], axis=1) - np.mean(s_obj[:, un_mask], axis=1))

                # Counterfactual 1: argmax restricted to 50 non-training classes (cal U eval)
                s_un = s_obj.copy()
                s_un[:, tr_mask] = -1e9
                c_un = int(np.sum(np.argmax(s_un, axis=1) == obj_id))
                correct_unseen50_only += c_un
                obj_unseen50_acc[obj_id] = c_un / float(n_q)

                # Counterfactual 2: subtract cal-set per-class mean cosine bias (zero-label unsupervised centering!)
                s_cen = s_obj - cal_class_mean
                c_cen = int(np.sum(np.argmax(s_cen, axis=1) == obj_id))
                correct_cal_centered += c_cen
                obj_centered_acc[obj_id] = c_cen / float(n_q)

        all_ranks = np.concatenate(true_ranks)
        all_max_sh = np.concatenate(max_tr_minus_un)
        all_mean_sh = np.concatenate(mean_tr_minus_un)
        out[label] = dict(
            total_queries=total_q,
            acc100=correct_100 / float(total_q),
            wrong_total=wrong_total,
            wrong_in_train50=wrong_in_train50,
            wrong_in_train50_rate=(wrong_in_train50 / float(wrong_total)) if wrong_total > 0 else None,
            mean_true_rank=float(np.mean(all_ranks)),
            median_true_rank=float(np.median(all_ranks)),
            mean_max_train_minus_unseen_cos=float(np.mean(all_max_sh)),
            mean_avg_train_minus_unseen_cos=float(np.mean(all_mean_sh)),
            acc_restricted_unseen50=correct_unseen50_only / float(total_q),
            acc_cal_mean_centered_100=correct_cal_centered / float(total_q),
            obj_acc100=obj_acc100,
            obj_centered_acc=obj_centered_acc,
            obj_unseen50_acc=obj_unseen50_acc,
            obj_true_rank=obj_true_rank,
        )
    return out


def evaluate_receiver_4fold_with_beta_cap(
    name: str,
    fold_specs: list,
    b_hi: float,
    tbl16: dict,
    bw: np.ndarray,
) -> tuple:
    """Exact 4-fold Freeze-Then-Consume parameterized by inverse-temperature upper bound `b_hi`."""
    n_s = fold_specs[0]["cal_scores"][1].shape[0]
    n_v = fold_specs[0]["cal_scores"][1].shape[2]

    u_eval_obj_8 = np.zeros((100, 8), dtype=np.float64)
    acc_eval_obj_8 = np.zeros((100, 8), dtype=np.float64)
    u_cal_folds_8 = np.zeros((4, 8), dtype=np.float64)
    fold_summaries = []
    mid_obj = {k: np.zeros(100, dtype=np.float64) for k in ("full", "six", "d", "static", "oracle", "shuf", "aaa", "aab")}
    fold_mid_valid = []

    for fi, fd in enumerate(fold_specs):
        cal_idx = np.asarray(fd["cal_idx"], dtype=np.int64)
        ev_idx = np.asarray(fd["eval_idx"], dtype=np.int64)
        y_cal = np.tile(np.repeat(cal_idx, n_v), n_s)
        y_ev = np.tile(np.repeat(ev_idx, n_v), n_s)

        betas, beta_status = {}, {}
        for k, masks_k in ((1, (1, 2, 4)), (2, (3, 5, 6)), (3, (7,))):
            s_cat = np.concatenate([fd["cal_scores"][m].reshape(-1, 100) for m in masks_k], axis=0)
            y_cat = np.tile(y_cal, len(masks_k))
            bk, st = epc1.fit_beta_bounded_brentq_cpu(s_cat, y_cat, b_lo=1e-3, b_hi=b_hi)
            betas[k] = bk
            beta_status[k] = st

        u_cal_8 = np.zeros(8, dtype=np.float64)
        u_ev_8 = np.zeros((25, 8), dtype=np.float64)
        a_ev_8 = np.zeros((25, 8), dtype=np.float64)
        for m in range(1, 8):
            k = int(sum(epc2.MASKS[m]))
            uc, _ = epc1.eval_logprob_utility_nat(fd["cal_scores"][m].reshape(-1, 100), y_cal, betas[k])
            u_cal_8[m] = float(np.mean(uc))
            ue, ae = epc1.eval_logprob_utility_nat(fd["eval_scores"][m].reshape(-1, 100), y_ev, betas[k])
            u_ev_8[:, m] = ue.reshape(n_s, 25, n_v).mean(axis=(0, 2))
            a_ev_8[:, m] = ae.reshape(n_s, 25, n_v).mean(axis=(0, 2))

        u_cal_folds_8[fi] = u_cal_8
        u_eval_obj_8[ev_idx] = u_ev_8
        acc_eval_obj_8[ev_idx] = a_ev_8

        roots_cal = epc2.compute_switching_roots_exact(u_cal_8, "110")
        roots_ev = epc2.compute_switching_roots_exact(u_ev_8.mean(axis=0), "110")
        fold_mid_valid.append(bool(roots_cal["valid"]))
        mid_pol_meta = None
        if roots_cal["valid"]:
            wf = roots_cal["w_mid_frac"]
            dc_e, dc_o, _ = epc2.action_diffs_exact_frac(u_cal_8, wf, "110")
            fpol = r51.freeze_exact_policies_fast(tbl16, dc_e, dc_o)
            fe, fo = fpol["full"]
            p_bar = 0.5 * (fe + fo)
            rates = dict(
                full=fpol["full"], six=fpol["six"], d=fpol["d"], static=fpol["static"],
                oracle=(1.0 if dc_e >= 0 else 0.0, 1.0 if dc_o >= 0 else 0.0),
                shuf=(p_bar, p_bar), aaa=(1.0, 1.0), aab=(0.0, 0.0),
            )
            f_obj, aab_obj = epc1.action_diffs_f64(u_ev_8, float(wf), "110")
            f_env = f_obj @ epc1.P_ENV_F64.T
            aab_env = aab_obj @ epc1.P_ENV_F64.T
            for pk, (re, ro) in rates.items():
                mid_obj[pk][ev_idx] = 0.5 * ((aab_env[:, 0] + re * f_env[:, 0]) + (aab_env[:, 1] + ro * f_env[:, 1]))
            mid_pol_meta = dict(
                best_static_action=fpol["best_static_action"],
                full_sha256=fpol["full_sha256"], six_sha256=fpol["six_sha256"], d_sha256=fpol["d_sha256"],
            )

        fold_summaries.append(dict(
            fold=fi,
            betas={str(k): float(v) for k, v in betas.items()},
            beta_status={str(k): v for k, v in beta_status.items()},
            n_betas_at_cap=int(sum(1 for st in beta_status.values() if st == "upper_bound")),
            cal_w_mid=roots_cal["w_mid"],
            eval_fold_w_lo=roots_ev["w_lo"],
            eval_fold_w_hi=roots_ev["w_hi"],
            cal_mid_in_eval_fold=bool(roots_cal["valid"] and roots_ev["valid"] and (roots_ev["w_lo"] <= roots_cal["w_mid"] <= roots_ev["w_hi"])),
            cal_mid_policy=mid_pol_meta,
        ))

    u_mean_8 = u_eval_obj_8.mean(axis=0)
    a_mean_8 = acc_eval_obj_8.mean(axis=0)
    g2g3 = epc1.compute_r28_g2_g3_k3(u_mean_8)
    eval_roots = epc2.compute_switching_roots_exact(u_mean_8, "110")
    _, _, k_frac = epc2.action_diffs_exact_frac(u_mean_8, Fraction(0, 1), "110")

    def _boot_diff(a: np.ndarray, b: np.ndarray) -> dict:
        d = a - b
        lo, hi = np.quantile(bw @ d, [0.025, 0.975], method="linear")
        return dict(mean=float(np.mean(d)), ci95=[float(lo), float(hi)], pos_ci=bool(lo > 0.0))

    safe_mid = epc2.aggregate_fold_midpoints_safe(fold_mid_valid, mid_obj)
    if safe_mid is None:
        mid_res = dict(valid_all_folds=False)
    else:
        best_act = "AAA" if float(np.mean(safe_mid["aaa"])) >= float(np.mean(safe_mid["aab"])) else "AAB"
        best_arr = safe_mid["aaa"] if best_act == "AAA" else safe_mid["aab"]
        fs = _boot_diff(safe_mid["full"], safe_mid["static"])
        fb = _boot_diff(safe_mid["full"], best_arr)
        f6 = _boot_diff(safe_mid["full"], safe_mid["six"])
        ds = _boot_diff(safe_mid["d"], safe_mid["static"])
        mid_res = dict(
            valid_all_folds=True,
            mean_cal_w_mid=float(np.mean([f["cal_w_mid"] for f in fold_summaries])),
            folds_in_band=int(sum(1 for f in fold_summaries if f["cal_mid_in_eval_fold"])),
            full_minus_static=fs,
            full_minus_best_fixed_eval=fb,
            best_fixed_eval_action=best_act,
            full_minus_six=f6,
            d_minus_static=ds,
            d_retention=(ds["mean"] / fs["mean"]) if fs["mean"] > 1e-12 else None,
        )

    rec_summary = dict(
        receiver=name,
        beta_cap=b_hi,
        total_betas_at_cap=int(sum(f["n_betas_at_cap"] for f in fold_summaries)),
        max_beta_fit=float(max(v for f in fold_summaries for v in f["betas"].values())),
        acc1=float(np.mean([a_mean_8[1], a_mean_8[2], a_mean_8[4]])),
        acc3=float(a_mean_8[7]),
        u1=float(np.mean([u_mean_8[1], u_mean_8[2], u_mean_8[4]])),
        u2=float(np.mean([u_mean_8[3], u_mean_8[5], u_mean_8[6]])),
        u3=float(u_mean_8[7]),
        K_eval=float(k_frac),
        g2g3=g2g3,
        eval_roots={k: v for k, v in eval_roots.items() if k != "w_mid_frac"},
        at_cal_midpoint=mid_res,
        folds=fold_summaries,
    )
    return rec_summary, u_eval_obj_8, u_cal_folds_8, mid_obj


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")
    print(f"[R52-C1] Starting on {torch.cuda.get_device_name(0)} (25% VRAM cap)", flush=True)

    tbl16 = epc2.build_exact_horizon_table(16)
    rng_b = np.random.default_rng(BOOT_SEED)
    bw = np.zeros((BOOT_DRAWS, 100), dtype=np.float64)
    idx_b = rng_b.integers(0, 100, size=(BOOT_DRAWS, 100))
    for d in range(BOOT_DRAWS):
        np.add.at(bw[d], idx_b[d], 0.01)

    t_ld = time.monotonic()
    _, aloi_gal, aloi_cal, aloi_evl = r51.load_aloi_calib_128()
    _, coil_gal, coil_cal, coil_evl = r51.load_coil100_128()
    print(f"[R52-C1] Loaded & verified ALOI-CALIB + COIL-100 (14,400 PNGs) in {time.monotonic()-t_ld:.1f}s", flush=True)

    # Load R51-C1 summary to verify exact parity at beta_cap=100!
    r51_ref = {r["receiver"]: r for r in json.loads((R51_C1_DIR / "r51_c1_summary.json").read_text())["receivers"]}

    sweep_rows = []
    forensic_rows = []
    paired_bifurcation_by_cap = {}
    npz_dump = {}

    for bname in ("DINOv2-B", "VGGT-DINOv2-L"):
        al_gal, al_qcal, al_qevl, _ = r51.extract_single_view_embeddings(bname, aloi_gal, aloi_cal, aloi_evl, device, seed_offset=0)
        co_gal, co_qcal, _, _ = r51.extract_single_view_embeddings(bname, coil_gal, coil_cal, coil_evl, device, seed_offset=500)

        proto_al = al_gal.mean(axis=1)
        proto_al = proto_al / np.maximum(np.linalg.norm(proto_al, axis=-1, keepdims=True), 1e-12)
        proto_al_t = torch.from_numpy(proto_al).float().to(device)
        lf_cal = r51.compute_late_fusion_scores(al_qcal, al_gal)
        lf_evl = r51.compute_late_fusion_scores(al_qevl, al_gal)

        # Build exact same 4-fold specs WITH explicit train_idx for prototype-attraction forensics!
        specs_map = {}

        # 1. Frozen_FA
        specs_map[f"{bname}_Frozen_FA"] = [
            dict(train_idx=tr, cal_idx=cal, eval_idx=ev,
                 cal_scores={m: lf_cal["feature_avg"][m][:, cal] for m in range(1, 8)},
                 eval_scores={m: lf_evl["feature_avg"][m][:, ev] for m in range(1, 8)})
            for tr, cal, ev in r51.FOLDS_4
        ]

        # 2. QualityGate_3Way
        qg3 = []
        for fi, (tr, cal, ev) in enumerate(r51.FOLDS_4):
            hd, _, _ = r51.train_head_on_objects(r51.SubspaceQualityGateHead, al_qcal[:, tr], al_gal[tr], (3, 5, 6, 7), 5100 + fi, device, 18, 2e-3)
            cs, _ = r51.score_head_on_subset(hd, al_qcal[:, cal], proto_al_t, device)
            es, _ = r51.score_head_on_subset(hd, al_qevl[:, ev], proto_al_t, device)
            qg3.append(dict(train_idx=tr, cal_idx=cal, eval_idx=ev, cal_scores=cs, eval_scores=es))
            del hd
        specs_map[f"{bname}_QualityGate_3Way"] = qg3

        # 3. QualityGate_COILtoALOI
        hd_qgc, _, _ = r51.train_head_on_objects(r51.SubspaceQualityGateHead, co_qcal, co_gal, (3, 5, 6, 7), 5200, device, 18, 2e-3)
        cs_a, _ = r51.score_head_on_subset(hd_qgc, al_qcal, proto_al_t, device)
        es_a, _ = r51.score_head_on_subset(hd_qgc, al_qevl, proto_al_t, device)
        specs_map[f"{bname}_QualityGate_COILtoALOI"] = [
            dict(train_idx=tr, cal_idx=cal, eval_idx=ev,
                 cal_scores={m: cs_a[m][:, cal] for m in range(1, 8)},
                 eval_scores={m: es_a[m][:, ev] for m in range(1, 8)})
            for tr, cal, ev in r51.FOLDS_4
        ]
        del hd_qgc

        # 4. LearnedAttn_3Way
        la3 = []
        for fi, (tr, cal, ev) in enumerate(r51.FOLDS_4):
            hd, _, _ = r51.train_head_on_objects(r51.ResidualCrossViewAttentionHead, al_qcal[:, tr], al_gal[tr], (1, 2, 3, 4, 5, 6, 7), 5300 + fi, device, 18, 1.5e-3)
            cs, _ = r51.score_head_on_subset(hd, al_qcal[:, cal], proto_al_t, device)
            es, _ = r51.score_head_on_subset(hd, al_qevl[:, ev], proto_al_t, device)
            la3.append(dict(train_idx=tr, cal_idx=cal, eval_idx=ev, cal_scores=cs, eval_scores=es))
            del hd
        specs_map[f"{bname}_LearnedAttn_3Way"] = la3

        # 5. LearnedAttn_COILtoALOI
        hd_lac, _, _ = r51.train_head_on_objects(r51.ResidualCrossViewAttentionHead, co_qcal, co_gal, (1, 2, 3, 4, 5, 6, 7), 5400, device, 18, 1.5e-3)
        cs_a, _ = r51.score_head_on_subset(hd_lac, al_qcal, proto_al_t, device)
        es_a, _ = r51.score_head_on_subset(hd_lac, al_qevl, proto_al_t, device)
        specs_map[f"{bname}_LearnedAttn_COILtoALOI"] = [
            dict(train_idx=tr, cal_idx=cal, eval_idx=ev,
                 cal_scores={m: cs_a[m][:, cal] for m in range(1, 8)},
                 eval_scores={m: es_a[m][:, ev] for m in range(1, 8)})
            for tr, cal, ev in r51.FOLDS_4
        ]
        del hd_lac
        torch.cuda.empty_cache()

        # Run prototype-attraction forensics + beta_cap sweep!
        cap_store = {bc: {} for bc in BETA_CAPS}
        for rname, specs in specs_map.items():
            fdiag = compute_prototype_forensics(specs)
            m7 = fdiag["m7_threeview"]
            m1 = fdiag["m1_single"]
            forensic_rows.append(dict(
                receiver=rname,
                m1_acc100=m1["acc100"], m1_wrong_in_train50_rate=m1["wrong_in_train50_rate"],
                m1_mean_true_rank=m1["mean_true_rank"], m1_acc_unseen50=m1["acc_restricted_unseen50"],
                m1_acc_cal_centered=m1["acc_cal_mean_centered_100"],
                m1_max_tr_minus_un=m1["mean_max_train_minus_unseen_cos"],
                m1_avg_tr_minus_un=m1["mean_avg_train_minus_unseen_cos"],
                m7_acc100=m7["acc100"], m7_wrong_in_train50_rate=m7["wrong_in_train50_rate"],
                m7_mean_true_rank=m7["mean_true_rank"], m7_median_true_rank=m7["median_true_rank"],
                m7_acc_unseen50=m7["acc_restricted_unseen50"], m7_acc_cal_centered=m7["acc_cal_mean_centered_100"],
                m7_max_tr_minus_un=m7["mean_max_train_minus_unseen_cos"],
                m7_avg_tr_minus_un=m7["mean_avg_train_minus_unseen_cos"],
            ))
            print(
                f"  [FORENSICS] {rname:34s} | Acc3={100*m7['acc100']:5.2f}% | "
                f"WrongInTrain50={100*m7['wrong_in_train50_rate']:5.1f}% | TrueRank={m7['mean_true_rank']:5.1f} | "
                f"CosShift(max/avg)={m7['mean_max_train_minus_unseen_cos']:+.4f}/{m7['mean_avg_train_minus_unseen_cos']:+.4f} | "
                f"Unseen50Acc={100*m7['acc_restricted_unseen50']:5.2f}% | CalCenteredAcc={100*m7['acc_cal_mean_centered_100']:5.2f}%",
                flush=True,
            )

            for bc in BETA_CAPS:
                sm, ue, uc, mobj = evaluate_receiver_4fold_with_beta_cap(rname, specs, bc, tbl16, bw)
                sweep_rows.append(sm)
                cap_store[bc][rname] = (sm, ue, mobj)
                key = f"{rname.replace('-', '_')}__bcap{int(bc)}"
                npz_dump[f"{key}__u_eval_obj_8"] = ue
                npz_dump[f"{key}__u_cal_folds_8"] = uc
                if bc == 100.0 and rname in r51_ref:
                    du3 = abs(sm["u3"] - r51_ref[rname]["u_eval_mean_8"][7])
                    print(f"    [bcap=100 PARITY vs R51] {rname}: |du3|={du3:.2e} | capB={sm['total_betas_at_cap']}/12 maxB={sm['max_beta_fit']:.1f} u3={sm['u3']:.4f}", flush=True)
                elif bc in (300.0, 1000.0, 5000.0):
                    m = sm["at_cal_midpoint"]
                    fs_s = f"{m['full_minus_static']['mean']:+.5f}" if m.get("valid_all_folds") else "INV"
                    fb_s = f"{m['full_minus_best_fixed_eval']['mean']:+.5f}" if m.get("valid_all_folds") else "INV"
                    print(f"    [bcap={int(bc):4d}] {rname:34s}: capB={sm['total_betas_at_cap']:2d}/12 maxB={sm['max_beta_fit']:6.1f} u3={sm['u3']:+.4f} width={sm['eval_roots']['width']:.4f} F-St={fs_s} F-BestEv={fb_s}", flush=True)

        # Paired cross-domain & bifurcation contrasts at EVERY beta_cap!
        for bc in BETA_CAPS:
            fa_sm, fa_ue, fa_mo = cap_store[bc][f"{bname}_Frozen_FA"]
            qg_sm, qg_ue, qg_mo = cap_store[bc][f"{bname}_QualityGate_COILtoALOI"]
            la_sm, la_ue, la_mo = cap_store[bc][f"{bname}_LearnedAttn_COILtoALOI"]
            l3_sm, l3_ue, l3_mo = cap_store[bc][f"{bname}_LearnedAttn_3Way"]

            def _p_ci(arr_a, arr_b):
                d = arr_a - arr_b
                lo, hi = np.quantile(bw @ d, [0.025, 0.975], method="linear")
                return dict(mean=float(np.mean(d)), ci95=[float(lo), float(hi)], pos_ci=bool(lo > 0.0))

            def _boot_width_diff(ue_a, ue_b):
                # Paired object-bootstrap of eval width = |K|/(8*U1)
                wa_l, wb_l, ma_l, mb_l = [], [], [], []
                for di in range(2000):  # fast exact 2,000 paired draws for geometric ratio CIs
                    w_vec = bw[di]
                    ua = w_vec @ ue_a
                    ub = w_vec @ ue_b
                    ra = epc2.compute_switching_roots_exact(ua, "110")
                    rb = epc2.compute_switching_roots_exact(ub, "110")
                    if ra["valid"] and rb["valid"]:
                        wa_l.append(ra["width"]); wb_l.append(rb["width"])
                        ma_l.append(ra["w_mid"]); mb_l.append(rb["w_mid"])
                dw = np.array(wa_l) - np.array(wb_l)
                dm = np.array(ma_l) - np.array(mb_l)
                return dict(
                    width_diff_pt=float(la_sm["eval_roots"]["width"] - qg_sm["eval_roots"]["width"]),
                    width_diff_ci95=[float(x) for x in np.quantile(dw, [0.025, 0.975], method="linear")],
                    mid_diff_pt=float(la_sm["eval_roots"]["w_mid"] - qg_sm["eval_roots"]["w_mid"]),
                    mid_diff_ci95=[float(x) for x in np.quantile(dm, [0.025, 0.975], method="linear")],
                )

            paired_bifurcation_by_cap[f"{bname}__bcap{int(bc)}"] = dict(
                LA_COIL_minus_FA_u3=_p_ci(la_ue[:, 7], fa_ue[:, 7]),
                QG_COIL_minus_FA_u3=_p_ci(qg_ue[:, 7], fa_ue[:, 7]),
                LA_3Way_minus_FA_u3=_p_ci(l3_ue[:, 7], fa_ue[:, 7]),
                LA_COIL_minus_FA_FSt=_p_ci(la_mo["full"] - la_mo["static"], fa_mo["full"] - fa_mo["static"]),
                LA_3Way_minus_FA_FSt=_p_ci(l3_mo["full"] - l3_mo["static"], fa_mo["full"] - fa_mo["static"]),
                LA_COIL_minus_QG_COIL_F6=_p_ci(la_mo["full"] - la_mo["six"], qg_mo["full"] - qg_mo["six"]),
                LA_COIL_minus_QG_COIL_FSt=_p_ci(la_mo["full"] - la_mo["static"], qg_mo["full"] - qg_mo["static"]),
                LA_COIL_minus_QG_COIL_geom=_boot_width_diff(la_ue, qg_ue),
            )

    # Save lossless NPZ, flat CSVs, and JSON
    np.savez_compressed(OUT_DIR / "r52_c1_beta_sweep_utilities.npz", **npz_dump)

    with (OUT_DIR / "r52_c1_prototype_forensics.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(forensic_rows[0].keys()))
        w.writeheader()
        w.writerows(forensic_rows)

    csv_cols = [
        "receiver", "beta_cap", "total_betas_at_cap", "max_beta_fit", "acc1", "acc3",
        "u1", "u2", "u3", "K_eval", "kappa3", "eval_w_lo", "eval_w_hi", "eval_width",
        "cal_w_mid", "folds_in_band", "full_minus_static", "fs_ci_lo", "fs_ci_hi", "fs_pos_ci",
        "full_minus_best_fixed_eval", "best_fixed_eval_action", "full_minus_six", "f6_ci_lo", "f6_ci_hi",
        "d_retention",
    ]
    with (OUT_DIR / "r52_c1_beta_sweep.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in sweep_rows:
            m = r["at_cal_midpoint"]
            er = r["eval_roots"]
            w.writerow(dict(
                receiver=r["receiver"], beta_cap=r["beta_cap"], total_betas_at_cap=r["total_betas_at_cap"],
                max_beta_fit=r["max_beta_fit"], acc1=r["acc1"], acc3=r["acc3"],
                u1=r["u1"], u2=r["u2"], u3=r["u3"], K_eval=r["K_eval"], kappa3=r["g2g3"]["kappa3"],
                eval_w_lo=er["w_lo"], eval_w_hi=er["w_hi"], eval_width=er["width"],
                cal_w_mid=m.get("mean_cal_w_mid", ""), folds_in_band=m.get("folds_in_band", ""),
                full_minus_static=m["full_minus_static"]["mean"] if m.get("valid_all_folds") else "",
                fs_ci_lo=m["full_minus_static"]["ci95"][0] if m.get("valid_all_folds") else "",
                fs_ci_hi=m["full_minus_static"]["ci95"][1] if m.get("valid_all_folds") else "",
                fs_pos_ci=int(m["full_minus_static"]["pos_ci"]) if m.get("valid_all_folds") else "",
                full_minus_best_fixed_eval=m["full_minus_best_fixed_eval"]["mean"] if m.get("valid_all_folds") else "",
                best_fixed_eval_action=m.get("best_fixed_eval_action", ""),
                full_minus_six=m["full_minus_six"]["mean"] if m.get("valid_all_folds") else "",
                f6_ci_lo=m["full_minus_six"]["ci95"][0] if m.get("valid_all_folds") else "",
                f6_ci_hi=m["full_minus_six"]["ci95"][1] if m.get("valid_all_folds") else "",
                d_retention=m.get("d_retention", ""),
            ))

    wall = time.monotonic() - T0
    summary = dict(
        experiment="R52-C1_unbounded_beta_score_forensics",
        status="COMPLETED",
        beta_caps=list(BETA_CAPS),
        boot_draws=BOOT_DRAWS,
        boot_seed=BOOT_SEED,
        total_wall_s=round(wall, 2),
        gpu_minutes=round(wall / 60.0, 4),
        prototype_forensics=forensic_rows,
        paired_by_cap=paired_bifurcation_by_cap,
        sweep=sweep_rows,
    )
    (OUT_DIR / "r52_c1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[R52-C1] DONE! 10 receivers x 5 beta_caps + raw-score forensics in {wall:.1f}s ({wall/60.0:.4f} GPU-min)", flush=True)


if __name__ == "__main__":
    main()
