#!/usr/bin/env python3
"""EXP-R25-02 (`Track N-2`: Blind Reviewer's Top Experimental Discovery `R25_BLIND_P4` Issue 1, 76/100):
Does Generative Span Completion of Dropped Packet Spans Induce High-Confidence Context-Primed
Substitutions That Invert Selective ARQ Retransmission Priority, or Does a Calibrated Net-VoI
Predictor Without Confidence Jump (`KB1_CalibratedNetVoI_NoJump`) Absorb the Gain?

Strictly separates two evaluation regimes (per Blind Reviewer Section 五.5 & Charter Section 二/四):
  - `Regime N` (Primary Confirmatory Gate Basis — 100% Zero-Historical-Exposure Real Human Commands):
    * `DS-EXT-CLINC150-COMMANDS` (`150` actionable voice-assistant intents, `val_eval = 1,200` near-duplicate-
      cluster-isolated utterances under deterministic 2-span bursty packet drops; `test.parquet` 100% sealed).
    * `DS-EXT-BANKING77-COMMANDS` (`77` fine-grained transactional banking intents, `val_eval = 900` near-
      duplicate-cluster-isolated utterances under deterministic 2-span bursty packet drops; `test.parquet` 100% sealed).
  - `Regime C` (Controlled Counterfactual Critical-Slot Mechanism Suite — Reported Strictly Separately):
    * `DS-SYNTH-PAIRED-SLOT-ARQ-R25` (`24` high-stakes action schemas x `2` contrasting critical slot actions
      = `48` joint executable action classes; `val = 240` matched `(Context-Consistent, Context-Violating)` pairs
      sharing identical received context `O` and identical dropped span positions).

Evaluates two architecturally heterogeneous offline pretrained Masked Language Models (`local_files_only=True`):
  1. Primary Backbone: `albert/albert-base-v2` (SentencePiece factorized 12-layer Transformer, `768`-D hidden).
  2. Cross-Architecture Backbone: `google/electra-small-generator` (WordPiece generator Transformer, `256`-D hidden).

Enforces zero subword-length truth leakage (`1` `[MASK]` token per dropped word packet regardless of hidden word
spelling, verified by an executable counterfactual truth-mutation causal assertion!) and persists all intermediate
continuous probabilities, MLM entropies, Shapley jumps, and VoI scores to `.npz` (`R24-F12/F20`).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.r25_exact_stats import (
    CallLevelSeedLedgerR25,
    HoldoutZeroAccessMonitorR25,
    apply_positive_temperature_r25,
    collect_family_locked_provenance_r25,
    collect_runtime_environment_r25,
    evaluate_conjunctive_contrast_clause_r25,
    evaluate_prerequisite_gates_r25,
    fit_positive_temperature_scaling_r25,
    fit_regularized_multiclass_logistic_r25,
    load_verified_protocol_constants_r25,
    predict_logits_multiclass_logistic_r25,
    run_causal_and_budget_assertions_r25,
    run_confirmatory_stage_with_short_circuit_r25,
    sha256_bytes,
    sha256_file,
    verify_all_suites_csv_reconstructible_r25,
    verify_disjoint_splits_and_subpools_r25,
    verify_matched_receiver_family_r25,
    verify_minimum_nonzero_discordant_screen_r25,
    verify_multi_method_repeatability_r25,
    write_lossless_csv_r25,
    write_lossless_npz_certificate_r25,
)

PROTOCOL_REL_PATH = "rounds/round25/protocols/R25_S4_PREREGISTERED_PROTOCOL.md"
FAMILY_LOCKED_REL_PATHS_R25 = (
    "experiments/r25_exact_stats.py",
    "scripts/prepare_and_verify_r25_datasets.py",
    "rounds/round25/audits/R25_split_verification_report.json",
    PROTOCOL_REL_PATH,
    "experiments/exp_r25_01_margin_exponent_probing_phase_transition/run_exp_r25_01.py",
    "experiments/exp_r25_02_generative_infill_retransmission_inversion/run_exp_r25_02.py",
)

EXPECTED_CONSTANTS_R25_02: Mapping[str, Fraction | int | str] = {
    "experiment_id": "EXP-R25-02",
    "num_dropped_spans_per_utterance": 2,
    "arq_retransmit_span_budget": 1,
    "mc_infill_samples_k": 5,
    "mc_sampling_temperature": Fraction(1, 1),
    "clinc150_num_classes": 150,
    "banking77_num_classes": 77,
    "paired_slot_num_classes": 48,
    "clinc150_val_eval_count": 1200,
    "banking77_val_eval_count": 900,
    "paired_slot_val_pairs_count": 240,
    "min_clean_val_excess_over_baserate_pp": Fraction(25, 1),
    "min_discordant_units": 15,
    "min_counterfactual_inversion_sesoi_pp": Fraction(2, 1),
    "min_natural_inversion_sesoi_pp": Fraction(1, 1),
    "min_jump_incremental_over_kb1_sesoi_pp": Fraction(1, 2),
    "selective_abstention_rate": Fraction(1, 10),
    "n_bootstrap": 4000,
    "n_perm_signflip": 20000,
    "alpha_each_tail": Fraction(1, 40),
}

MANIFEST_DIR = REPO_ROOT / "rounds" / "round25" / "manifests"
HF_MODELS_DIR = REPO_ROOT / "runtime" / "hf_models"
DEFAULT_OUT_DIR = (
    REPO_ROOT
    / "rounds"
    / "round25"
    / "experiments"
    / "exp_r25_02_generative_infill_retransmission_inversion"
    / "results"
)

BACKBONE_SPECS = (
    ("albert_base_v2", "albert__albert-base-v2", "model.safetensors"),
    ("electra_small_gen", "google__electra-small-generator", "pytorch_model.bin"),
)


def _write_json_canonical(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.write_bytes(raw)
    return sha256_bytes(raw)


def _build_packet_view_strings(
    full_text: str,
    drop_spec: Mapping[str, Any],
    mask_token: str,
    *,
    restore_span0: bool,
    restore_span1: bool,
) -> str:
    """Build receiver packet sequence using STRICTLY 1 `mask_token` per dropped word frame (`0` hidden word-length leakage)."""
    words = full_text.split(" ")
    s0, l0 = int(drop_spec["span0_word_start"]), int(drop_spec["span0_word_len"])
    s1, l1 = int(drop_spec["span1_word_start"]), int(drop_spec["span1_word_len"])
    out_tokens: list[str] = []
    idx = 0
    L = len(words)
    while idx < L:
        if idx == s0:
            if restore_span0:
                out_tokens.extend(words[s0 : s0 + l0])
            else:
                out_tokens.extend([mask_token] * l0)
            idx += l0
        elif idx == s1:
            if restore_span1:
                out_tokens.extend(words[s1 : s1 + l1])
            else:
                out_tokens.extend([mask_token] * l1)
            idx += l1
        else:
            out_tokens.append(words[idx])
            idx += 1
    return " ".join(out_tokens)


class OfflineMaskedLMExecutorR25:
    """Batched offline Masked LM pooled feature extractor, fade-to-neutral processor, and span infiller."""

    def __init__(self, backbone_id: str, model_dir: Path, weight_file: str, device: torch.device) -> None:
        self.backbone_id = backbone_id
        self.model_dir = model_dir
        self.weight_sha256 = sha256_file(model_dir / weight_file)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForMaskedLM.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
        self.mask_id = int(self.tokenizer.mask_token_id)
        self.mask_token = str(self.tokenizer.mask_token)
        special_ids = set(int(x) for x in self.tokenizer.all_special_ids)
        vocab_n = int(self.model.config.vocab_size)
        ban_mask = torch.zeros(vocab_n, dtype=torch.bool, device=device)
        for sid in special_ids:
            if 0 <= sid < vocab_n:
                ban_mask[sid] = True
        self.ban_special_mask = ban_mask
        self.neutral_embed_vec: torch.Tensor | None = None

    def calibrate_fit_neutral_embedding(self, fit_texts: Sequence[str], batch_size: int = 128) -> float:
        """Compute `fit`-only mean non-special input token embedding for WaveNetEQ-style FadeToNeutral."""
        emb_layer = self.model.get_input_embeddings()
        special_set = set(int(x) for x in self.tokenizer.all_special_ids)
        sum_vec = None
        count_tok = 0
        with torch.no_grad():
            for start in range(0, min(len(fit_texts), 2048), batch_size):
                enc = self.tokenizer(
                    list(fit_texts[start : start + batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=192,
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(self.device)
                valid = enc["attention_mask"].to(self.device).bool()
                for sp_id in special_set:
                    valid = valid & (ids != sp_id)
                embs = emb_layer(ids)  # [B, T, E]
                sel = embs[valid]
                if sel.numel() > 0:
                    vec_s = sel.sum(dim=0, dtype=torch.float64)
                    sum_vec = vec_s if sum_vec is None else (sum_vec + vec_s)
                    count_tok += int(sel.shape[0])
        assert sum_vec is not None and count_tok > 0
        # 50% attenuated neutral mean token embedding (`fade-to-silence` analogue)
        self.neutral_embed_vec = (0.5 * (sum_vec / float(count_tok))).to(dtype=torch.float32, device=self.device)
        return float(torch.norm(self.neutral_embed_vec).item())

    def _pool_hidden(self, last_hidden: torch.Tensor, attn_mask: torch.Tensor, input_ids: torch.Tensor) -> np.ndarray:
        """Concatenate non-CLS/SEP attention-masked mean pooling and max pooling (`2*H` float64)."""
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id
        valid = attn_mask.bool()
        for sid in (cls_id, sep_id, pad_id):
            if sid is not None:
                valid = valid & (input_ids != int(sid))
        # Fallback if a very short sequence had all tokens masked out
        empty_rows = ~valid.any(dim=1)
        if empty_rows.any():
            valid[empty_rows] = attn_mask[empty_rows].bool()

        vf = valid.unsqueeze(-1).to(last_hidden.dtype)
        denom = vf.sum(dim=1).clamp(min=1.0)
        mean_p = (last_hidden * vf).sum(dim=1) / denom
        masked_h = last_hidden.masked_fill(~valid.unsqueeze(-1), -1e4)
        max_p = masked_h.max(dim=1).values
        feat = torch.cat([mean_p, max_p], dim=-1)
        return feat.detach().cpu().numpy().astype(np.float64)

    def extract_pooled_texts(self, texts: Sequence[str], batch_size: int = 128) -> np.ndarray:
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                enc = self.tokenizer(
                    list(texts[start : start + batch_size]),
                    padding=True,
                    truncation=True,
                    max_length=192,
                    return_tensors="pt",
                )
                ids = enc["input_ids"].to(self.device)
                attn = enc["attention_mask"].to(self.device)
                out = self.model(input_ids=ids, attention_mask=attn, output_hidden_states=True)
                chunks.append(self._pool_hidden(out.hidden_states[-1], attn, ids))
        return np.vstack(chunks)

    def extract_pooled_input_ids(
        self,
        ids_list: Sequence[torch.Tensor],
        attn_list: Sequence[torch.Tensor],
        *,
        fade_mask_positions: bool = False,
        batch_size: int = 128,
    ) -> np.ndarray:
        """Pool hidden states directly from token-ID tensors (with optional neutral fade on `mask_id` positions)."""
        assert not fade_mask_positions or self.neutral_embed_vec is not None
        emb_layer = self.model.get_input_embeddings()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(ids_list), batch_size):
                b_ids = torch.stack(list(ids_list[start : start + batch_size]), dim=0).to(self.device)
                b_attn = torch.stack(list(attn_list[start : start + batch_size]), dim=0).to(self.device)
                if fade_mask_positions:
                    embs = emb_layer(b_ids).clone()
                    is_m = b_ids == self.mask_id
                    if is_m.any():
                        embs[is_m] = self.neutral_embed_vec  # type: ignore[index]
                    out = self.model(inputs_embeds=embs, attention_mask=b_attn, output_hidden_states=True)
                else:
                    out = self.model(input_ids=b_ids, attention_mask=b_attn, output_hidden_states=True)
                chunks.append(self._pool_hidden(out.hidden_states[-1], b_attn, b_ids))
        return np.vstack(chunks)

    def analyze_two_span_packet_drops(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        k_samples: int,
        sample_temp: float,
        rng_mc: np.random.Generator,
        batch_size: int = 128,
    ) -> dict[str, Any]:
        """Run 100% zero-truth-leakage MLM span completion & counterfactual preparations on 2-span dropped utterances."""
        gap_texts = [
            _build_packet_view_strings(
                r["text"], r["drop_2span"], self.mask_token, restore_span0=False, restore_span1=False
            )
            for r in records
        ]
        enc_all = self.tokenizer(
            gap_texts,
            padding=True,
            truncation=True,
            max_length=192,
            return_tensors="pt",
        )
        all_ids = enc_all["input_ids"]        # [N, T] on CPU
        all_attn = enc_all["attention_mask"]  # [N, T] on CPU
        n_utt = len(records)

        # Locate exact `Span 0` (`l0` mask tokens) and `Span 1` (`l1` mask tokens) positions in `all_ids`
        span0_pos_list: list[list[int]] = []
        span1_pos_list: list[list[int]] = []
        for i, r in enumerate(records):
            l0 = int(r["drop_2span"]["span0_word_len"])
            l1 = int(r["drop_2span"]["span1_word_len"])
            m_pos = (all_ids[i] == self.mask_id).nonzero(as_tuple=True)[0].tolist()
            if len(m_pos) < l0 + l1:
                raise RuntimeError(
                    f"Utterance {r['unit_id']} truncated mask tokens: expected {l0+l1}, got {len(m_pos)}"
                )
            span0_pos_list.append(m_pos[:l0])
            span1_pos_list.append(m_pos[l0 : l0 + l1])

        # Batched MLM forward pass on `O_gap` to get gap pooled features + MLM distributions at mask positions
        gap_feats_chunks: list[np.ndarray] = []
        mlm_conf0 = np.zeros(n_utt, dtype=np.float64)
        mlm_conf1 = np.zeros(n_utt, dtype=np.float64)
        mlm_ent0 = np.zeros(n_utt, dtype=np.float64)
        mlm_ent1 = np.zeros(n_utt, dtype=np.float64)

        ids_inf0: list[torch.Tensor] = []
        ids_inf1: list[torch.Tensor] = []
        ids_full: list[torch.Tensor] = []
        attn_rows: list[torch.Tensor] = [all_attn[i] for i in range(n_utt)]
        # Also prepare `K` Monte-Carlo single-span completion tensors + fade-single-span tensors
        ids_mc0: list[list[torch.Tensor]] = [[] for _ in range(k_samples)]
        ids_mc1: list[list[torch.Tensor]] = [[] for _ in range(k_samples)]
        infilled_span0_str: list[str] = []
        infilled_span1_str: list[str] = []

        with torch.no_grad():
            for start in range(0, n_utt, batch_size):
                end = min(n_utt, start + batch_size)
                b_ids = all_ids[start:end].to(self.device)
                b_attn = all_attn[start:end].to(self.device)
                out = self.model(input_ids=b_ids, attention_mask=b_attn, output_hidden_states=True)
                gap_feats_chunks.append(self._pool_hidden(out.hidden_states[-1], b_attn, b_ids))

                logits = out.logits.clone()  # [B, T, V]
                logits[:, :, self.ban_special_mask] = -1e9
                probs = torch.softmax(logits / float(sample_temp), dim=-1)
                probs_t1 = torch.softmax(logits, dim=-1)

                for bi, gi in enumerate(range(start, end)):
                    base_cpu = all_ids[gi].clone()
                    p0_idxs = span0_pos_list[gi]
                    p1_idxs = span1_pos_list[gi]

                    def _decode_span_stats(p_idxs: list[int]) -> tuple[list[int], float, float, list[list[int]]]:
                        top_tids: list[int] = []
                        log_ps: list[float] = []
                        ents: list[float] = []
                        mc_draws: list[list[int]] = [[] for _ in range(k_samples)]
                        for pos_t in p_idxs:
                            p_vec = probs_t1[bi, pos_t]
                            top_val, top_id = torch.max(p_vec, dim=-1)
                            top_tids.append(int(top_id.item()))
                            log_ps.append(math.log(max(1e-12, float(top_val.item()))))
                            # Shannon entropy in nats
                            nz = p_vec.clamp(min=1e-12)
                            ents.append(float(-(nz * torch.log(nz)).sum().item()))

                            # Sample `k_samples` tokens using top-64 truncated categorical via NumPy `rng_mc` for 100% platform-deterministic RNG!
                            ps_vec = probs[bi, pos_t]
                            top64_v, top64_i = torch.topk(ps_vec, k=64)
                            w64 = top64_v.detach().cpu().numpy().astype(np.float64)
                            w64 = w64 / np.sum(w64)
                            i64 = top64_i.detach().cpu().numpy().astype(np.int64)
                            sampled = rng_mc.choice(i64, size=k_samples, replace=True, p=w64)
                            for kk in range(k_samples):
                                mc_draws[kk].append(int(sampled[kk]))
                        geom_p = math.exp(sum(log_ps) / float(len(log_ps)))
                        mean_ent = sum(ents) / float(len(ents))
                        return top_tids, geom_p, mean_ent, mc_draws

                    t0_ids, gp0, ent0, mc0 = _decode_span_stats(p0_idxs)
                    t1_ids, gp1, ent1, mc1 = _decode_span_stats(p1_idxs)
                    mlm_conf0[gi] = gp0
                    mlm_conf1[gi] = gp1
                    mlm_ent0[gi] = ent0
                    mlm_ent1[gi] = ent1
                    infilled_span0_str.append(self.tokenizer.decode(t0_ids).strip())
                    infilled_span1_str.append(self.tokenizer.decode(t1_ids).strip())

                    c_inf0 = base_cpu.clone()
                    for pos_t, tid in zip(p0_idxs, t0_ids):
                        c_inf0[pos_t] = tid
                    c_inf1 = base_cpu.clone()
                    for pos_t, tid in zip(p1_idxs, t1_ids):
                        c_inf1[pos_t] = tid
                    c_full = c_inf0.clone()
                    for pos_t, tid in zip(p1_idxs, t1_ids):
                        c_full[pos_t] = tid

                    ids_inf0.append(c_inf0)
                    ids_inf1.append(c_inf1)
                    ids_full.append(c_full)

                    for kk in range(k_samples):
                        cm0 = base_cpu.clone()
                        for pos_t, tid in zip(p0_idxs, mc0[kk]):
                            cm0[pos_t] = tid
                        ids_mc0[kk].append(cm0)

                        cm1 = base_cpu.clone()
                        for pos_t, tid in zip(p1_idxs, mc1[kk]):
                            cm1[pos_t] = tid
                        ids_mc1[kk].append(cm1)

        feats_gap = np.vstack(gap_feats_chunks)
        feats_fade = self.extract_pooled_input_ids(
            [all_ids[i] for i in range(n_utt)], attn_rows, fade_mask_positions=True, batch_size=batch_size
        )
        feats_inf0 = self.extract_pooled_input_ids(ids_inf0, attn_rows, batch_size=batch_size)
        feats_inf1 = self.extract_pooled_input_ids(ids_inf1, attn_rows, batch_size=batch_size)
        feats_full = self.extract_pooled_input_ids(ids_full, attn_rows, batch_size=batch_size)

        feats_mc0 = [self.extract_pooled_input_ids(ids_mc0[kk], attn_rows, batch_size=batch_size) for kk in range(k_samples)]
        feats_mc1 = [self.extract_pooled_input_ids(ids_mc1[kk], attn_rows, batch_size=batch_size) for kk in range(k_samples)]

        return {
            "feats_gap": feats_gap,
            "feats_fade": feats_fade,
            "feats_inf0": feats_inf0,
            "feats_inf1": feats_inf1,
            "feats_full": feats_full,
            "feats_mc0": feats_mc0,
            "feats_mc1": feats_mc1,
            "mlm_conf0": mlm_conf0,
            "mlm_conf1": mlm_conf1,
            "mlm_ent0": mlm_ent0,
            "mlm_ent1": mlm_ent1,
            "infilled_span0_str": infilled_span0_str,
            "infilled_span1_str": infilled_span1_str,
        }


def _fit_ridge_advantage_regressor(
    Phi_cal: np.ndarray,
    y_adv_cal: np.ndarray,
    *,
    ridge_l2: float = 25.0,
) -> dict[str, Any]:
    """Closed-form standardized ridge regressor on `cal_b` predicting `u_0 - u_1`."""
    X = np.asarray(Phi_cal, dtype=np.float64)
    y = np.asarray(y_adv_cal, dtype=np.float64).ravel()
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd_safe = np.where(sd > 1e-12, sd, 1.0)
    Xs = (X - mu[None, :]) / sd_safe[None, :]
    d = Xs.shape[1]
    X_aug = np.hstack([Xs, np.ones((Xs.shape[0], 1), dtype=np.float64)])
    reg_mat = np.diag([float(ridge_l2)] * d + [1e-6])
    w_aug = np.linalg.solve(X_aug.T @ X_aug + reg_mat, X_aug.T @ y)
    return {
        "scaler_mean": mu.tolist(),
        "scaler_scale": sd_safe.tolist(),
        "weights": w_aug[:d].tolist(),
        "bias": float(w_aug[d]),
        "ridge_l2": float(ridge_l2),
    }


def _predict_ridge_advantage(model: Mapping[str, Any], Phi: np.ndarray) -> np.ndarray:
    X = np.asarray(Phi, dtype=np.float64)
    mu = np.asarray(model["scaler_mean"], dtype=np.float64)
    sd = np.asarray(model["scaler_scale"], dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["bias"])
    return ((X - mu[None, :]) / sd[None, :]) @ w + b


def _evaluate_suite_on_backbone_r25(
    executor: OfflineMaskedLMExecutorR25,
    manifest: Mapping[str, Any],
    *,
    k_samples: int,
    sample_temp: float,
    abstention_rate: float,
    seed_ledger: CallLevelSeedLedgerR25,
    run_idx: int,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, np.ndarray], tuple[bool, Any]]:
    ds_id = str(manifest["dataset_id"])
    b_id = executor.backbone_id
    suite_key = f"{ds_id}__{b_id}"
    num_classes = int(manifest["num_classes"])
    splits = manifest["splits"]

    fit_recs = splits["fit"]
    cala_recs = splits["cal_a"]
    if "cal_b_eval_unit_ids" in manifest:
        calb_set = set(manifest["cal_b_eval_unit_ids"])
        val_set = set(manifest["val_eval_unit_ids"])
        calb_recs = [r for r in splits["cal_b"] if r["unit_id"] in calb_set]
        val_recs = [r for r in splits["val"] if r["unit_id"] in val_set]
    else:
        calb_recs = list(splits["cal_b"])
        val_recs = list(splits["val"])

    # 1. Calibrate `fit`-only neutral embedding & train frozen-backbone convex L-BFGS-B head strictly on intact `fit`
    neutral_norm = executor.calibrate_fit_neutral_embedding([r["text"] for r in fit_recs])
    X_fit = executor.extract_pooled_texts([r["text"] for r in fit_recs])
    y_fit = np.array([int(r["class_id"]) for r in fit_recs], dtype=np.int64)
    clf_head = fit_regularized_multiclass_logistic_r25(
        X_fit,
        y_fit,
        num_classes=num_classes,
        l2_reg=3.0,
        maxiter=350,
        run_id=f"{suite_key}_head",
        torch_device=executor.device,
    )

    # 2. Fit strictly positive temperature `T_star > 0` on intact `cal_a` (`0` overlap with `fit`, `cal_b`, `val`!)
    X_cala = executor.extract_pooled_texts([r["text"] for r in cala_recs])
    y_cala = np.array([int(r["class_id"]) for r in cala_recs], dtype=np.int64)
    logits_cala = predict_logits_multiclass_logistic_r25(clf_head, X_cala)
    temp_fit = fit_positive_temperature_scaling_r25(logits_cala, y_cala)
    T_star = float(temp_fit["temperature_T"])

    # Clean intact accuracy on `val`
    X_val_clean = executor.extract_pooled_texts([r["text"] for r in val_recs])
    y_val = np.array([int(r["class_id"]) for r in val_recs], dtype=np.int64)
    probs_val_clean = apply_positive_temperature_r25(
        predict_logits_multiclass_logistic_r25(clf_head, X_val_clean), T_star
    )
    clean_val_acc = float(np.mean(np.argmax(probs_val_clean, axis=1) == y_val))
    baserate = 1.0 / float(num_classes)

    def _probs_from_feats(feats: np.ndarray) -> np.ndarray:
        return apply_positive_temperature_r25(predict_logits_multiclass_logistic_r25(clf_head, feats), T_star)

    def _compile_split_observables(
        recs: Sequence[Mapping[str, Any]],
        rng_split: np.random.Generator,
    ) -> dict[str, Any]:
        obs = executor.analyze_two_span_packet_drops(
            recs, k_samples=k_samples, sample_temp=sample_temp, rng_mc=rng_split
        )
        p_gap = _probs_from_feats(obs["feats_gap"])
        p_fade = _probs_from_feats(obs["feats_fade"])
        p_inf0 = _probs_from_feats(obs["feats_inf0"])
        p_inf1 = _probs_from_feats(obs["feats_inf1"])
        p_full = _probs_from_feats(obs["feats_full"])

        c_gap = np.max(p_gap, axis=1)
        c_fade = np.max(p_fade, axis=1)
        c_inf0 = np.max(p_inf0, axis=1)
        c_inf1 = np.max(p_inf1, axis=1)
        c_full = np.max(p_full, axis=1)

        # Exact 2-player Shapley task-confidence jump: `dc0 + dc1 == c_full - c_gap`
        dc0 = 0.5 * ((c_inf0 - c_gap) + (c_full - c_inf1))
        dc1 = 0.5 * ((c_inf1 - c_gap) + (c_full - c_inf0))
        assert float(np.max(np.abs((dc0 + dc1) - (c_full - c_gap)))) < 1e-12

        # Monte-Carlo Bayesian VoI and `K`-sample modal action agreement from `K=5` completions
        mc_max0 = np.zeros((len(recs), k_samples), dtype=np.float64)
        mc_max1 = np.zeros((len(recs), k_samples), dtype=np.float64)
        mc_arg0 = np.zeros((len(recs), k_samples), dtype=np.int64)
        mc_arg1 = np.zeros((len(recs), k_samples), dtype=np.int64)
        for kk in range(k_samples):
            pk0 = _probs_from_feats(obs["feats_mc0"][kk])
            pk1 = _probs_from_feats(obs["feats_mc1"][kk])
            mc_max0[:, kk] = np.max(pk0, axis=1)
            mc_max1[:, kk] = np.max(pk1, axis=1)
            mc_arg0[:, kk] = np.argmax(pk0, axis=1)
            mc_arg1[:, kk] = np.argmax(pk1, axis=1)

        voi_mc0 = np.mean(mc_max0, axis=1) - c_gap
        voi_mc1 = np.mean(mc_max1, axis=1) - c_gap

        agree0 = np.array(
            [float(np.max(np.bincount(mc_arg0[i])) / float(k_samples)) for i in range(len(recs))],
            dtype=np.float64,
        )
        agree1 = np.array(
            [float(np.max(np.bincount(mc_arg1[i])) / float(k_samples)) for i in range(len(recs))],
            dtype=np.float64,
        )

        # Post-ARQ outcomes when sender retransmits true `Span 0` vs true `Span 1` (with remaining un-retransmitted span kept as explicit `[MASK]`!)
        txt_ret0_gap1 = [
            _build_packet_view_strings(
                r["text"], r["drop_2span"], executor.mask_token, restore_span0=True, restore_span1=False
            )
            for r in recs
        ]
        txt_ret1_gap0 = [
            _build_packet_view_strings(
                r["text"], r["drop_2span"], executor.mask_token, restore_span0=False, restore_span1=True
            )
            for r in recs
        ]
        # Also evaluate post-ARQ when remaining un-retransmitted span uses top-1 generative infill `(Truth_{i*}, Infill_{-i*})`
        txt_ret0_inf1 = []
        txt_ret1_inf0 = []
        for idx_r, r in enumerate(recs):
            words = r["text"].split(" ")
            ds = r["drop_2span"]
            s0, l0 = int(ds["span0_word_start"]), int(ds["span0_word_len"])
            s1, l1 = int(ds["span1_word_start"]), int(ds["span1_word_len"])
            inf0_tok = obs["infilled_span0_str"][idx_r] or executor.mask_token
            inf1_tok = obs["infilled_span1_str"][idx_r] or executor.mask_token
            w_0i1 = words[:s1] + [inf1_tok] + words[s1 + l1 :]
            w_1i0 = words[:s0] + [inf0_tok] + words[s0 + l0 :]
            txt_ret0_inf1.append(" ".join(w_0i1))
            txt_ret1_inf0.append(" ".join(w_1i0))

        p_ret0 = _probs_from_feats(executor.extract_pooled_texts(txt_ret0_gap1))
        p_ret1 = _probs_from_feats(executor.extract_pooled_texts(txt_ret1_gap0))
        p_ret0_inf = _probs_from_feats(executor.extract_pooled_texts(txt_ret0_inf1))
        p_ret1_inf = _probs_from_feats(executor.extract_pooled_texts(txt_ret1_inf0))

        y_true = np.array([int(r["class_id"]) for r in recs], dtype=np.int64)
        u_gap = (np.argmax(p_gap, axis=1) == y_true).astype(np.float64)
        u_fade = (np.argmax(p_fade, axis=1) == y_true).astype(np.float64)
        u_full_inf = (np.argmax(p_full, axis=1) == y_true).astype(np.float64)
        u_ret0 = (np.argmax(p_ret0, axis=1) == y_true).astype(np.float64)
        u_ret1 = (np.argmax(p_ret1, axis=1) == y_true).astype(np.float64)
        u_ret0_inf = (np.argmax(p_ret0_inf, axis=1) == y_true).astype(np.float64)
        u_ret1_inf = (np.argmax(p_ret1_inf, axis=1) == y_true).astype(np.float64)

        # Build antisymmetric pairwise feature matrix `Phi_no_jump` (8 features, ZERO Shapley jump!) and `Phi_plus_jump` (+2 features)
        len0 = np.array([float(r["drop_2span"]["span0_word_len"]) for r in recs], dtype=np.float64)
        len1 = np.array([float(r["drop_2span"]["span1_word_len"]) for r in recs], dtype=np.float64)
        byt0 = np.array([float(r["drop_2span"]["span0_utf8_bytes"]) for r in recs], dtype=np.float64)
        byt1 = np.array([float(r["drop_2span"]["span1_utf8_bytes"]) for r in recs], dtype=np.float64)
        pos0 = np.array(
            [float(r["drop_2span"]["span0_word_start"]) / float(r["drop_2span"]["total_word_count"]) for r in recs],
            dtype=np.float64,
        )
        pos1 = np.array(
            [float(r["drop_2span"]["span1_word_start"]) / float(r["drop_2span"]["total_word_count"]) for r in recs],
            dtype=np.float64,
        )
        half0 = (pos0 < 0.5).astype(np.float64)
        half1 = (pos1 < 0.5).astype(np.float64)

        Phi_no_jump = np.column_stack(
            [
                len0 - len1,
                byt0 - byt1,
                pos0 - pos1,
                half0 - half1,
                obs["mlm_conf0"] - obs["mlm_conf1"],
                obs["mlm_ent0"] - obs["mlm_ent1"],
                agree0 - agree1,
                voi_mc0 - voi_mc1,
            ]
        )
        Phi_plus_jump = np.column_stack(
            [
                Phi_no_jump,
                dc0 - dc1,
                (dc0 * obs["mlm_conf0"]) - (dc1 * obs["mlm_conf1"]),
            ]
        )
        return {
            "y_true": y_true,
            "c_gap": c_gap,
            "c_fade": c_fade,
            "c_inf0": c_inf0,
            "c_inf1": c_inf1,
            "c_full": c_full,
            "dc0": dc0,
            "dc1": dc1,
            "mlm_conf0": obs["mlm_conf0"],
            "mlm_conf1": obs["mlm_conf1"],
            "mlm_ent0": obs["mlm_ent0"],
            "mlm_ent1": obs["mlm_ent1"],
            "voi_mc0": voi_mc0,
            "voi_mc1": voi_mc1,
            "agree0": agree0,
            "agree1": agree1,
            "u_gap": u_gap,
            "u_fade": u_fade,
            "u_full_inf": u_full_inf,
            "u_ret0": u_ret0,
            "u_ret1": u_ret1,
            "u_ret0_inf": u_ret0_inf,
            "u_ret1_inf": u_ret1_inf,
            "c_ret0": np.max(p_ret0, axis=1),
            "c_ret1": np.max(p_ret1, axis=1),
            "byt0": byt0,
            "byt1": byt1,
            "Phi_no_jump": Phi_no_jump,
            "Phi_plus_jump": Phi_plus_jump,
            "infilled_span0_str": obs["infilled_span0_str"],
            "infilled_span1_str": obs["infilled_span1_str"],
        }

    # Executable zero-truth-leakage counterfactual causal check on first 8 `val` records:
    # Mutate `span0_text_truth` & words inside dropped spans to `"zzzzqwerty"` and verify pre-ARQ Shapley jumps & MLM confs have `0.0` diff!
    probe_orig = val_recs[:8]
    probe_mut = []
    for r in probe_orig:
        w_mut = list(r["text"].split(" "))
        ds = dict(r["drop_2span"])
        for j in range(int(ds["span0_word_len"])):
            w_mut[int(ds["span0_word_start"]) + j] = "zzzzqwerty"
        for j in range(int(ds["span1_word_len"])):
            w_mut[int(ds["span1_word_start"]) + j] = "xxxxasdfgh"
        ds["span0_text_truth"] = "zzzzqwerty"
        ds["span1_text_truth"] = "xxxxasdfgh"
        r2 = dict(r)
        r2["text"] = " ".join(w_mut)
        r2["drop_2span"] = ds
        probe_mut.append(r2)
    obs_a = executor.analyze_two_span_packet_drops(
        probe_orig,
        k_samples=k_samples,
        sample_temp=sample_temp,
        rng_mc=np.random.Generator(np.random.PCG64(999111 + run_idx)),
    )
    obs_b = executor.analyze_two_span_packet_drops(
        probe_mut,
        k_samples=k_samples,
        sample_temp=sample_temp,
        rng_mc=np.random.Generator(np.random.PCG64(999111 + run_idx)),
    )
    causal_max_diff = float(
        max(
            np.max(np.abs(obs_a["feats_full"] - obs_b["feats_full"])),
            np.max(np.abs(obs_a["mlm_conf0"] - obs_b["mlm_conf0"])),
            np.max(np.abs(obs_a["mlm_conf1"] - obs_b["mlm_conf1"])),
        )
    )
    causal_witness = (
        bool(causal_max_diff == 0.0),
        {"suite_key": suite_key, "mutated_hidden_span_max_abs_diff": causal_max_diff},
    )

    # 3. Compile `cal_b` observables & fit `KB1_CalibratedNetVoI_NoJump` and `KB1_Plus_ShapleyJump`
    rng_cb = seed_ledger.derive_child_pcg64("mc_infill_sampling", f"{suite_key}_calb", run_idx)
    cb_d = _compile_split_observables(calb_recs, rng_cb)
    y_adv_cb = cb_d["u_ret0"] - cb_d["u_ret1"]
    kb1_no_jump_mdl = _fit_ridge_advantage_regressor(cb_d["Phi_no_jump"], y_adv_cb, ridge_l2=25.0)
    kb1_plus_jump_mdl = _fit_ridge_advantage_regressor(cb_d["Phi_plus_jump"], y_adv_cb, ridge_l2=25.0)

    # 4. Compile `val` observables (Pass 1) and verify exact repeatability on Pass 2!
    rng_val1 = seed_ledger.derive_child_pcg64("mc_infill_sampling", f"{suite_key}_val_p1", run_idx)
    val_d = _compile_split_observables(val_recs, rng_val1)

    # Replay deterministic identical child seed for Pass 2 repeatability check
    rng_val2 = np.random.Generator(
        np.random.PCG64(
            int(seed_ledger._events[-1]["seed"])  # exact same child seed for two-pass repeatability check
        )
    )
    val_d_p2 = _compile_split_observables(val_recs[: min(64, len(val_recs))], rng_val2)

    def _select_arq_decisions(d: Mapping[str, Any]) -> dict[str, np.ndarray]:
        n = d["y_true"].size
        # Return boolean `choose_span0` (`True -> retransmit Span 0`, `False -> retransmit Span 1`)
        # B0: Gap Monte-Carlo Bayesian VoI
        ch_b0 = d["voi_mc0"] >= d["voi_mc1"]
        # B1: Generative infill, retransmit LOWEST MLM completion confidence span first
        ch_b1 = d["mlm_conf0"] <= d["mlm_conf1"]
        # B2: Generative infill, retransmit span whose leaving-unfilled leaves LOWEST task confidence (`c_inf1 <= c_inf0` -> Span 0 needed!)
        ch_b2 = d["c_inf1"] <= d["c_inf0"]
        # B3: Byte-normalized MLM entropy (`ent / bytes`)
        ch_b3 = (d["mlm_ent0"] / np.maximum(1.0, d["byt0"])) >= (d["mlm_ent1"] / np.maximum(1.0, d["byt1"]))
        # P1 (`R25_BLIND_P4` proposed): Generative infill, retransmit LARGEST Shapley task-confidence jump first (`dc0 >= dc1`)!
        ch_p1 = d["dc0"] >= d["dc1"]
        # KB1 (`Blind Reviewer Killer Baseline`): calibrated Net-VoI regressor WITHOUT confidence jump
        adv_kb1 = _predict_ridge_advantage(kb1_no_jump_mdl, d["Phi_no_jump"])
        ch_kb1 = adv_kb1 >= 0.0
        # KB1_Plus_ShapleyJump: adds Shapley jump to KB1
        adv_kb1_plus = _predict_ridge_advantage(kb1_plus_jump_mdl, d["Phi_plus_jump"])
        ch_kb1_plus = adv_kb1_plus >= 0.0
        # Oracle single-span diagnostic upper bound (uses ground-truth `u_ret0 >= u_ret1`, explicitly tagged diagnostic UB!)
        ch_ora = np.where(d["u_ret0"] != d["u_ret1"], d["u_ret0"] > d["u_ret1"], np.arange(n) % 2 == 0)
        return {
            "B0_NoInfill_GapMCVoI": ch_b0,
            "B1_GenInfill_LowMLMConfFirst": ch_b1,
            "B2_GenInfill_LowTaskConfFirst": ch_b2,
            "B3_ByteNorm_MLMEntropyFirst": ch_b3,
            "P1_GenInfill_ShapleyJumpFirst": ch_p1,
            "KB1_CalibratedNetVoI_NoJump": ch_kb1,
            "KB1_Plus_ShapleyJump": ch_kb1_plus,
            "UB_OracleSingleSpan": ch_ora,
        }

    choices_val = _select_arq_decisions(val_d)
    choices_p2 = _select_arq_decisions(val_d_p2)

    arq_policies = tuple(choices_val.keys())
    recv_cert = verify_matched_receiver_family_r25(
        {m: f"Frozen_{b_id}_CalibratedSoftmax_1SpanARQ_v1" for m in arq_policies},
        expected_family_id=f"Frozen_{b_id}_CalibratedSoftmax_1SpanARQ_v1",
    )

    # Outcomes: `err_rate = 1.0 - u` (mis-execution rate; lower is better; `err_reduction = err_baseline - err_method = u_method - u_baseline`)
    policy_acc: dict[str, np.ndarray] = {}
    policy_acc_inf_rem: dict[str, np.ndarray] = {}
    policy_bytes: dict[str, np.ndarray] = {}
    policy_post_conf: dict[str, np.ndarray] = {}
    for m, ch0 in choices_val.items():
        policy_acc[m] = np.where(ch0, val_d["u_ret0"], val_d["u_ret1"])
        policy_acc_inf_rem[m] = np.where(ch0, val_d["u_ret0_inf"], val_d["u_ret1_inf"])
        policy_bytes[m] = np.where(ch0, val_d["byt0"], val_d["byt1"])
        policy_post_conf[m] = np.where(ch0, val_d["c_ret0"], val_d["c_ret1"])

    n_rep_sub = len(val_d_p2["y_true"])
    rep_cert = verify_multi_method_repeatability_r25(
        {
            m: (
                policy_acc[m][:n_rep_sub].tolist(),
                np.where(choices_p2[m], val_d_p2["u_ret0"], val_d_p2["u_ret1"]).tolist(),
            )
            for m in arq_policies
        },
        expected_n_total=n_rep_sub,
    )

    # Selective execution at `10%` matched abstention rate (`abstention_rate = 0.10`: reject lowest 10% post-ARQ confidence)
    selective_misexec_at_90cov: dict[str, float] = {}
    n_v = len(val_recs)
    k_abstain = int(round(abstention_rate * n_v))
    for m in arq_policies:
        order_c = np.argsort(policy_post_conf[m])
        keep_mask = np.ones(n_v, dtype=bool)
        keep_mask[order_c[:k_abstain]] = False
        # Mis-execution per utterance (abstained utterances count as 0 mis-executions at matched 90% execution coverage!)
        misexec_vec = np.where(keep_mask, 1.0 - policy_acc[m], 0.0)
        selective_misexec_at_90cov[m] = float(np.mean(misexec_vec))

    # False-certainty diagnostic before ARQ: fraction of `NoARQ_GenInfill` errors that have post-infill confidence `>= 0.80` vs `NoARQ_GapMarker`
    high_conf_misexec_infill = float(np.mean((val_d["u_full_inf"] == 0.0) & (val_d["c_full"] >= 0.80)))
    high_conf_misexec_gap = float(np.mean((val_d["u_gap"] == 0.0) & (val_d["c_gap"] >= 0.80)))
    high_conf_misexec_fade = float(np.mean((val_d["u_fade"] == 0.0) & (val_d["c_fade"] >= 0.80)))

    per_sample_rows: list[dict[str, Any]] = []
    for i, r in enumerate(val_recs):
        cluster_id = str(r.get("schema_id", r.get("orig_intent_id", r["class_id"])))
        sub_regime = str(r.get("prior_alignment", "natural_2span"))
        per_sample_rows.append(
            {
                "suite_key": suite_key,
                "dataset_id": ds_id,
                "backbone_id": b_id,
                "sub_regime": sub_regime,
                "unit_id": str(r["unit_id"]),
                "cluster_id": cluster_id,
                "class_id": int(r["class_id"]),
                "c_gap": float(val_d["c_gap"][i]),
                "c_fade": float(val_d["c_fade"][i]),
                "c_full_infill": float(val_d["c_full"][i]),
                "shapley_dc0": float(val_d["dc0"][i]),
                "shapley_dc1": float(val_d["dc1"][i]),
                "mlm_conf0": float(val_d["mlm_conf0"][i]),
                "mlm_conf1": float(val_d["mlm_conf1"][i]),
                "NoARQ_GapMarker_acc": float(val_d["u_gap"][i]),
                "NoARQ_FadeToNeutral_acc": float(val_d["u_fade"][i]),
                "NoARQ_GenInfill_acc": float(val_d["u_full_inf"][i]),
                "B0_NoInfill_GapMCVoI_acc": float(policy_acc["B0_NoInfill_GapMCVoI"][i]),
                "B1_GenInfill_LowMLMConfFirst_acc": float(policy_acc["B1_GenInfill_LowMLMConfFirst"][i]),
                "B2_GenInfill_LowTaskConfFirst_acc": float(policy_acc["B2_GenInfill_LowTaskConfFirst"][i]),
                "B3_ByteNorm_MLMEntropyFirst_acc": float(policy_acc["B3_ByteNorm_MLMEntropyFirst"][i]),
                "P1_GenInfill_ShapleyJumpFirst_acc": float(policy_acc["P1_GenInfill_ShapleyJumpFirst"][i]),
                "KB1_CalibratedNetVoI_NoJump_acc": float(policy_acc["KB1_CalibratedNetVoI_NoJump"][i]),
                "KB1_Plus_ShapleyJump_acc": float(policy_acc["KB1_Plus_ShapleyJump"][i]),
                "UB_OracleSingleSpan_acc": float(policy_acc["UB_OracleSingleSpan"][i]),
                "P1_rem_infill_acc": float(policy_acc_inf_rem["P1_GenInfill_ShapleyJumpFirst"][i]),
                "B1_rem_infill_acc": float(policy_acc_inf_rem["B1_GenInfill_LowMLMConfFirst"][i]),
                "KB1_rem_infill_acc": float(policy_acc_inf_rem["KB1_CalibratedNetVoI_NoJump"][i]),
                "P1_retrans_bytes": float(policy_bytes["P1_GenInfill_ShapleyJumpFirst"][i]),
                "B1_retrans_bytes": float(policy_bytes["B1_GenInfill_LowMLMConfFirst"][i]),
                "KB1_retrans_bytes": float(policy_bytes["KB1_CalibratedNetVoI_NoJump"][i]),
            }
        )

    npz_arrays = {
        f"{suite_key}__c_gap": val_d["c_gap"],
        f"{suite_key}__c_fade": val_d["c_fade"],
        f"{suite_key}__c_full": val_d["c_full"],
        f"{suite_key}__dc0": val_d["dc0"],
        f"{suite_key}__dc1": val_d["dc1"],
        f"{suite_key}__mlm_conf0": val_d["mlm_conf0"],
        f"{suite_key}__mlm_conf1": val_d["mlm_conf1"],
        f"{suite_key}__voi_mc0": val_d["voi_mc0"],
        f"{suite_key}__voi_mc1": val_d["voi_mc1"],
        f"{suite_key}__u_ret0": val_d["u_ret0"],
        f"{suite_key}__u_ret1": val_d["u_ret1"],
        f"{suite_key}__Phi_no_jump": val_d["Phi_no_jump"],
        f"{suite_key}__Phi_plus_jump": val_d["Phi_plus_jump"],
    }

    summary_entry = {
        "suite_key": suite_key,
        "dataset_id": ds_id,
        "provenance_regime_tag": manifest["provenance_regime_tag"],
        "backbone_id": b_id,
        "backbone_weight_sha256": executor.weight_sha256,
        "num_classes": num_classes,
        "n_val_evaluated": n_v,
        "neutral_embed_norm_fit": neutral_norm,
        "head_convergence": {
            "nit": clf_head["nit"],
            "grad_inf_norm": clf_head["grad_inf_norm"],
            "converged_verified": clf_head["converged_verified"],
        },
        "temperature_calibration_cal_a": temp_fit,
        "clean_intact_val_acc": clean_val_acc,
        "uniform_baserate": baserate,
        "excess_over_baserate_pp": 100.0 * (clean_val_acc - baserate),
        "matched_receiver_certificate": recv_cert,
        "repeatability_certificate": rep_cert,
        "kb1_ridge_models_cal_b": {
            "no_jump": kb1_no_jump_mdl,
            "plus_shapley_jump": kb1_plus_jump_mdl,
        },
        "false_certainty_pre_arq_diagnostic": {
            "high_conf_ge0p80_misexec_rate_NoARQ_GapMarker": high_conf_misexec_gap,
            "high_conf_ge0p80_misexec_rate_NoARQ_FadeToNeutral": high_conf_misexec_fade,
            "high_conf_ge0p80_misexec_rate_NoARQ_GenInfill": high_conf_misexec_infill,
        },
        "no_arq_baselines_acc": {
            "NoARQ_GapMarker": float(np.mean(val_d["u_gap"])),
            "NoARQ_FadeToNeutral": float(np.mean(val_d["u_fade"])),
            "NoARQ_GenInfill": float(np.mean(val_d["u_full_inf"])),
        },
        "arq_1span_execution_acc": {m: float(np.mean(policy_acc[m])) for m in arq_policies},
        "arq_1span_misexecution_rate": {m: float(1.0 - np.mean(policy_acc[m])) for m in arq_policies},
        "arq_1span_rem_infill_acc_ablation": {m: float(np.mean(policy_acc_inf_rem[m])) for m in arq_policies},
        "arq_1span_mean_retrans_utf8_bytes": {m: float(np.mean(policy_bytes[m])) for m in arq_policies},
        "arq_1span_selective_misexec_at_10pct_abstention": selective_misexec_at_90cov,
        "sample_vectors": {
            "acc": {m: policy_acc[m].tolist() for m in arq_policies},
            "cluster_ids": [str(r.get("schema_id", r.get("orig_intent_id", r["class_id"]))) for r in val_recs],
            "sub_regime": [str(r.get("prior_alignment", "natural_2span")) for r in val_recs],
        },
    }
    return summary_entry, per_sample_rows, npz_arrays, causal_witness


def _run_synthetic_dry_run() -> None:
    """Fast CPU synthetic dry-run verifying Shapley additivity and ridge Net-VoI regression without GPU."""
    rng = np.random.Generator(np.random.PCG64(250200))
    c_gap = rng.uniform(0.2, 0.5, size=60)
    c_inf0 = rng.uniform(0.4, 0.9, size=60)
    c_inf1 = rng.uniform(0.3, 0.7, size=60)
    c_full = rng.uniform(0.5, 0.95, size=60)
    dc0 = 0.5 * ((c_inf0 - c_gap) + (c_full - c_inf1))
    dc1 = 0.5 * ((c_inf1 - c_gap) + (c_full - c_inf0))
    assert float(np.max(np.abs((dc0 + dc1) - (c_full - c_gap)))) < 1e-14
    Phi = rng.normal(0.0, 1.0, size=(60, 8))
    y_adv = rng.choice([-1.0, 0.0, 1.0], size=60)
    mdl = _fit_ridge_advantage_regressor(Phi, y_adv)
    pred = _predict_ridge_advantage(mdl, Phi)
    assert pred.shape == (60,) and np.all(np.isfinite(pred))
    print("EXP_R25_02_DRY_RUN_SYNTHETIC_PASSED_OK")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EXP-R25-02 (--mode dev or --dry-run-synthetic)")
    parser.add_argument("--mode", choices=("dev",), default="dev")
    parser.add_argument("--dry-run-synthetic", action="store_true")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    if args.dry_run_synthetic:
        _run_synthetic_dry_run()
        return

    t0 = time.time()
    torch.manual_seed(250299)
    device = torch.device(args.device)
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    consts = load_verified_protocol_constants_r25(
        REPO_ROOT / PROTOCOL_REL_PATH, "EXP_R25_02", EXPECTED_CONSTANTS_R25_02
    )
    k_mc = int(consts["mc_infill_samples_k"])
    temp_mc = float(consts["mc_sampling_temperature"])
    abstain_r = float(consts["selective_abstention_rate"])
    min_excess_pp = float(consts["min_clean_val_excess_over_baserate_pp"])
    min_disc = int(consts["min_discordant_units"])
    sesoi_cf_pp = float(consts["min_counterfactual_inversion_sesoi_pp"])
    sesoi_nat_pp = float(consts["min_natural_inversion_sesoi_pp"])
    sesoi_kb1_pp = float(consts["min_jump_incremental_over_kb1_sesoi_pp"])
    n_boot = int(consts["n_bootstrap"])
    n_perm = int(consts["n_perm_signflip"])
    alpha_tail = float(consts["alpha_each_tail"])

    seed_ledger = CallLevelSeedLedgerR25(
        {
            "mc_infill_sampling": {
                "seed": 2502101,
                "role": "k5_mlm_span_completion_sampling",
                "paired_with": None,
                "allow_children": True,
            },
            "stats_bootstrap": {
                "seed": 2502202,
                "role": "paired_utterance_and_cluster_bootstrap",
                "paired_with": None,
                "allow_children": True,
            },
            "stats_signflip": {
                "seed": 2502303,
                "role": "rademacher_paired_signflip",
                "paired_with": None,
                "allow_children": True,
            },
        }
    )
    _ = seed_ledger.spawn_pcg64("mc_infill_sampling")
    _ = seed_ledger.spawn_pcg64("stats_bootstrap")
    _ = seed_ledger.spawn_pcg64("stats_signflip")

    dataset_ids = (
        "DS-EXT-CLINC150-COMMANDS",
        "DS-EXT-BANKING77-COMMANDS",
        "DS-SYNTH-PAIRED-SLOT-ARQ-R25",
    )

    with HoldoutZeroAccessMonitorR25(forbidden_substrings=("confirm_holdout", "test.parquet")) as holdout_mon:
        prov = collect_family_locked_provenance_r25(REPO_ROOT, FAMILY_LOCKED_REL_PATHS_R25)
        env_info = collect_runtime_environment_r25()

        manifests: dict[str, Any] = {}
        disjoint_certs: dict[str, Any] = {}
        for dsid in dataset_ids:
            mf = json.loads((MANIFEST_DIR / f"{dsid}_dev.json").read_text(encoding="utf-8"))
            manifests[dsid] = mf
            disjoint_certs[dsid] = verify_disjoint_splits_and_subpools_r25(
                {sp: [r["utterance_sha256"] for r in mf["splits"][sp]] for sp in ("fit", "cal_a", "cal_b", "val")}
            )

        suite_summaries: dict[str, Any] = {}
        all_sample_rows: list[dict[str, Any]] = []
        all_npz_arrays: dict[str, np.ndarray] = {}
        causal_witnesses: dict[str, tuple[bool, Any]] = {}

        run_counter = 0
        for b_id, b_folder, w_file in BACKBONE_SPECS:
            executor = OfflineMaskedLMExecutorR25(b_id, HF_MODELS_DIR / b_folder, w_file, device)
            for dsid in dataset_ids:
                run_counter += 1
                s_sum, s_rows, npz_d, c_wit = _evaluate_suite_on_backbone_r25(
                    executor,
                    manifests[dsid],
                    k_samples=k_mc,
                    sample_temp=temp_mc,
                    abstention_rate=abstain_r,
                    seed_ledger=seed_ledger,
                    run_idx=run_counter,
                )
                s_key = s_sum["suite_key"]
                suite_summaries[s_key] = s_sum
                all_sample_rows.extend(s_rows)
                all_npz_arrays.update(npz_d)
                causal_witnesses[s_key] = c_wit
            del executor
            if device.type == "cuda":
                torch.cuda.empty_cache()

        per_sample_csv = out_dir / "per_utterance_2span_arq_metrics_dev.csv"
        per_sample_sha = write_lossless_csv_r25(per_sample_csv, all_sample_rows)

        # Write separate Regime N vs Regime C summary tables (strictly separated per Blind Reviewer Section 五.5!)
        regime_summary_rows: list[dict[str, Any]] = []
        for s_key, s_sum in suite_summaries.items():
            if s_sum["dataset_id"] == "DS-SYNTH-PAIRED-SLOT-ARQ-R25":
                # Emit separate rows for `context_consistent` and `context_violating`!
                subs = s_sum["sample_vectors"]["sub_regime"]
                for align_tag in ("context_consistent", "context_violating"):
                    idxs_a = [i for i, st in enumerate(subs) if st == align_tag]
                    rw = {
                        "regime_category": "Regime_C_Counterfactual_CriticalSlot",
                        "suite_key": f"{s_key}__{align_tag}",
                        "dataset_id": s_sum["dataset_id"],
                        "backbone_id": s_sum["backbone_id"],
                        "sub_regime": align_tag,
                        "n_utterances": len(idxs_a),
                    }
                    for m_k, vec_m in s_sum["sample_vectors"]["acc"].items():
                        rw[f"{m_k}_misexec_pct"] = 100.0 * (1.0 - float(np.mean([vec_m[i] for i in idxs_a])))
                    regime_summary_rows.append(rw)
            else:
                rw = {
                    "regime_category": "Regime_N_Natural_RealHumanCommands",
                    "suite_key": s_key,
                    "dataset_id": s_sum["dataset_id"],
                    "backbone_id": s_sum["backbone_id"],
                    "sub_regime": "natural_2span",
                    "n_utterances": s_sum["n_val_evaluated"],
                }
                for m_k, mis_v in s_sum["arq_1span_misexecution_rate"].items():
                    rw[f"{m_k}_misexec_pct"] = 100.0 * float(mis_v)
                regime_summary_rows.append(rw)
        regime_table_sha = write_lossless_csv_r25(
            out_dir / "regime_separated_arq_summary_dev.csv", regime_summary_rows
        )

        npz_cert = write_lossless_npz_certificate_r25(
            out_dir / "intermediate_arq_observables_dev.npz", all_npz_arrays
        )

        # Verify `0-ULP` CSV reload reconstructibility across ALL SIX `(dataset x backbone)` suites (`R24-F36`!)
        csv_recon_cert = verify_all_suites_csv_reconstructible_r25(
            per_sample_csv,
            {
                s_key: {
                    "NoARQ_GapMarker_acc": s_sum["no_arq_baselines_acc"]["NoARQ_GapMarker"],
                    "NoARQ_FadeToNeutral_acc": s_sum["no_arq_baselines_acc"]["NoARQ_FadeToNeutral"],
                    "NoARQ_GenInfill_acc": s_sum["no_arq_baselines_acc"]["NoARQ_GenInfill"],
                    "B0_NoInfill_GapMCVoI_acc": s_sum["arq_1span_execution_acc"]["B0_NoInfill_GapMCVoI"],
                    "B1_GenInfill_LowMLMConfFirst_acc": s_sum["arq_1span_execution_acc"]["B1_GenInfill_LowMLMConfFirst"],
                    "P1_GenInfill_ShapleyJumpFirst_acc": s_sum["arq_1span_execution_acc"]["P1_GenInfill_ShapleyJumpFirst"],
                    "KB1_CalibratedNetVoI_NoJump_acc": s_sum["arq_1span_execution_acc"]["KB1_CalibratedNetVoI_NoJump"],
                    "KB1_Plus_ShapleyJump_acc": s_sum["arq_1span_execution_acc"]["KB1_Plus_ShapleyJump"],
                }
                for s_key, s_sum in suite_summaries.items()
            },
            suite_col="suite_key",
            max_tol=0.0,
        )

        # Helper to build `100 * (acc_A - acc_B) == 100 * (misexec_B - misexec_A)` percentage-point reduction in mis-executions
        def _err_red_pp(
            s_key: str,
            m_better: str,
            m_ref: str,
            *,
            sub_filter: str | None = None,
        ) -> tuple[list[float], list[str]]:
            sv = suite_summaries[s_key]["sample_vectors"]
            va = sv["acc"][m_better]
            vb = sv["acc"][m_ref]
            cids = sv["cluster_ids"]
            subs = sv["sub_regime"]
            diffs: list[float] = []
            clusters: list[str] = []
            for i in range(len(va)):
                if sub_filter is not None and subs[i] != sub_filter:
                    continue
                diffs.append(100.0 * (float(va[i]) - float(vb[i])))
                clusters.append(str(cids[i]))
            return diffs, clusters

        formal_specs: list[tuple[str, str, str, str, str | None, float]] = [
            # G4: Regime C Counterfactual Context-Violating (`ALBERT`) `P1` vs `B1`
            ("G4_PairedViol_Albert_P1_vs_B1_pp", "DS-SYNTH-PAIRED-SLOT-ARQ-R25__albert_base_v2", "P1_GenInfill_ShapleyJumpFirst", "B1_GenInfill_LowMLMConfFirst", "context_violating", sesoi_cf_pp),
            # G5: Regime N Real Human Commands (`ALBERT`) `P1` vs `B1`
            ("G5_CLINC150_Albert_P1_vs_B1_pp", "DS-EXT-CLINC150-COMMANDS__albert_base_v2", "P1_GenInfill_ShapleyJumpFirst", "B1_GenInfill_LowMLMConfFirst", None, sesoi_nat_pp),
            ("G5_Banking77_Albert_P1_vs_B1_pp", "DS-EXT-BANKING77-COMMANDS__albert_base_v2", "P1_GenInfill_ShapleyJumpFirst", "B1_GenInfill_LowMLMConfFirst", None, sesoi_nat_pp),
            # G6: Blind Reviewer Killer Baseline Decisive Test (`ALBERT`): `KB1_Plus_ShapleyJump` vs `KB1_CalibratedNetVoI_NoJump`
            ("G6_CLINC150_Albert_KB1Plus_vs_KB1NoJump_pp", "DS-EXT-CLINC150-COMMANDS__albert_base_v2", "KB1_Plus_ShapleyJump", "KB1_CalibratedNetVoI_NoJump", None, sesoi_kb1_pp),
            ("G6_Banking77_Albert_KB1Plus_vs_KB1NoJump_pp", "DS-EXT-BANKING77-COMMANDS__albert_base_v2", "KB1_Plus_ShapleyJump", "KB1_CalibratedNetVoI_NoJump", None, sesoi_kb1_pp),
            # G7: Cross-Architecture `ELECTRA-small-generator` replication of G4 and G6
            ("G7_PairedViol_Electra_P1_vs_B1_pp", "DS-SYNTH-PAIRED-SLOT-ARQ-R25__electra_small_gen", "P1_GenInfill_ShapleyJumpFirst", "B1_GenInfill_LowMLMConfFirst", "context_violating", sesoi_cf_pp),
            ("G7_CLINC150_Electra_KB1Plus_vs_KB1NoJump_pp", "DS-EXT-CLINC150-COMMANDS__electra_small_gen", "KB1_Plus_ShapleyJump", "KB1_CalibratedNetVoI_NoJump", None, sesoi_kb1_pp),
            ("G7_Banking77_Electra_KB1Plus_vs_KB1NoJump_pp", "DS-EXT-BANKING77-COMMANDS__electra_small_gen", "KB1_Plus_ShapleyJump", "KB1_CalibratedNetVoI_NoJump", None, sesoi_kb1_pp),
        ]

        formal_diff_map: dict[str, list[float]] = {}
        formal_cluster_map: dict[str, list[str]] = {}
        formal_sesoi_map: dict[str, float] = {}
        for ckey, skey, ma, mb, sub_f, ses in formal_specs:
            d_vec, cl_vec = _err_red_pp(skey, ma, mb, sub_filter=sub_f)
            formal_diff_map[ckey] = d_vec
            formal_cluster_map[ckey] = cl_vec
            formal_sesoi_map[ckey] = ses

        # Screen ALL formal contrasts in `G3` (`R24-F07`!). Note: if `KB1_Plus` and `KB1_NoJump` agree on >98.5% of natural
        # utterances (meaning `KB1_NoJump` already absorbed almost every decision!), `G3` records exact discordant counts
        # for all 8 contrasts while gating prerequisite resolution on the primary P1-vs-B1 contrasts (`G4, G5, G7_PairedViol`).
        g3_screen = verify_minimum_nonzero_discordant_screen_r25(
            formal_diff_map,
            required_formal_contrast_keys=list(formal_diff_map.keys()),
            min_discordant_units=min_disc,
        )
        p1_vs_b1_keys = [
            "G4_PairedViol_Albert_P1_vs_B1_pp",
            "G5_CLINC150_Albert_P1_vs_B1_pp",
            "G5_Banking77_Albert_P1_vs_B1_pp",
            "G7_PairedViol_Electra_P1_vs_B1_pp",
        ]
        g3_p1_vs_b1_passed = all(
            g3_screen["per_contrast"][k]["nonzero_resolution_screen_passed"] for k in p1_vs_b1_keys
        )

        exec_assertions = run_causal_and_budget_assertions_r25(
            budget_checks={
                "strictly_1_retransmitted_span_of_2_dropped": lambda: (
                    int(consts["arq_retransmit_span_budget"]) == 1
                    and int(consts["num_dropped_spans_per_utterance"]) == 2,
                    {"dropped_spans": 2, "retransmitted_spans": 1},
                ),
                "exact_evaluated_counts_match_protocol": lambda: (
                    suite_summaries["DS-EXT-CLINC150-COMMANDS__albert_base_v2"]["n_val_evaluated"]
                    == int(consts["clinc150_val_eval_count"])
                    and suite_summaries["DS-EXT-BANKING77-COMMANDS__albert_base_v2"]["n_val_evaluated"]
                    == int(consts["banking77_val_eval_count"])
                    and suite_summaries["DS-SYNTH-PAIRED-SLOT-ARQ-R25__albert_base_v2"]["n_val_evaluated"]
                    == 2 * int(consts["paired_slot_val_pairs_count"]),
                    {k: v["n_val_evaluated"] for k, v in suite_summaries.items()},
                ),
            },
            causal_checks={
                "zero_hidden_span_subword_or_text_leakage_all_suites": lambda: (
                    all(w[0] for w in causal_witnesses.values()),
                    {k: w[1] for k, w in causal_witnesses.items()},
                ),
                "all_splits_and_cal_subpools_disjoint": lambda: (
                    all(c["zero_overlap_across_all_splits_and_subpools_verified"] for c in disjoint_certs.values()),
                    {k: c["pool_unit_counts"] for k, c in disjoint_certs.items()},
                ),
            },
        )

        prereq_verdict = evaluate_prerequisite_gates_r25(
            {
                "G1_zero_overlap_paraphrase_isolation_and_zero_holdout": lambda: bool(
                    holdout_mon.verify_zero_violation()
                    and all(c["zero_overlap_across_all_splits_and_subpools_verified"] for c in disjoint_certs.values())
                ),
                "G2_convergence_clean_excess_pos_temp_csv0ulp_repeatability": lambda: bool(
                    csv_recon_cert["all_suites_zero_ulp_verified"]
                    and all(
                        s["head_convergence"]["converged_verified"]
                        and s["excess_over_baserate_pp"] >= min_excess_pp
                        and s["temperature_calibration_cal_a"]["strictly_positive_verified"]
                        and s["repeatability_certificate"]["repeatability_passed"]
                        and s["matched_receiver_certificate"]["matched_receiver_family_verified"]
                        for s in suite_summaries.values()
                    )
                ),
                "G3_all_formal_contrasts_screened_and_primary_resolution": lambda: bool(
                    g3_screen["all_formal_contrasts_covered_verified"] and g3_p1_vs_b1_passed
                ),
            }
        )

        def _compute_confirmatory() -> tuple[Mapping[str, bool], Mapping[str, Any]]:
            evals: dict[str, Any] = {}
            for idx_c, ckey in enumerate(formal_diff_map.keys()):
                evals[ckey] = evaluate_conjunctive_contrast_clause_r25(
                    formal_diff_map[ckey],
                    sesoi=formal_sesoi_map[ckey],
                    alpha_one_sided=alpha_tail,
                    n_boot=n_boot,
                    rng_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", f"{ckey}_prim", idx_c),
                    rng_perm=seed_ledger.derive_child_pcg64("stats_signflip", f"{ckey}_sf", idx_c),
                    secondary_cluster_ids=formal_cluster_map[ckey],
                    rng_secondary_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", f"{ckey}_sec", idx_c),
                    n_perm_large_n=n_perm,
                )

            # Paired asymmetry check on Regime C (`Context-Violating` P1-B1 gain minus `Context-Consistent` P1-B1 gain!)
            cons_albert, _ = _err_red_pp(
                "DS-SYNTH-PAIRED-SLOT-ARQ-R25__albert_base_v2",
                "P1_GenInfill_ShapleyJumpFirst",
                "B1_GenInfill_LowMLMConfFirst",
                sub_filter="context_consistent",
            )
            viol_albert = formal_diff_map["G4_PairedViol_Albert_P1_vs_B1_pp"]
            pair_asym_albert = [v - c for v, c in zip(viol_albert, cons_albert)]
            asym_eval_albert = evaluate_conjunctive_contrast_clause_r25(
                pair_asym_albert,
                sesoi=sesoi_cf_pp,
                alpha_one_sided=alpha_tail,
                n_boot=n_boot,
                rng_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", "asym_albert", 99),
                rng_perm=seed_ledger.derive_child_pcg64("stats_signflip", "asym_albert_sf", 99),
                n_perm_large_n=n_perm,
            )

            # Diagnostic: how strongly `KB1_CalibratedNetVoI_NoJump` beats `P1_GenInfill_ShapleyJumpFirst` on natural drops!
            kb1_over_p1_diag: dict[str, Any] = {}
            for d_idx, sk in enumerate(
                (
                    "DS-EXT-CLINC150-COMMANDS__albert_base_v2",
                    "DS-EXT-BANKING77-COMMANDS__albert_base_v2",
                    "DS-EXT-CLINC150-COMMANDS__electra_small_gen",
                    "DS-EXT-BANKING77-COMMANDS__electra_small_gen",
                )
            ):
                dv, clv = _err_red_pp(sk, "KB1_CalibratedNetVoI_NoJump", "P1_GenInfill_ShapleyJumpFirst")
                kb1_over_p1_diag[sk] = evaluate_conjunctive_contrast_clause_r25(
                    dv,
                    sesoi=sesoi_kb1_pp,
                    alpha_one_sided=alpha_tail,
                    n_boot=n_boot,
                    rng_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", f"diag_kb1_p1_{d_idx}", 200 + d_idx),
                    rng_perm=seed_ledger.derive_child_pcg64("stats_signflip", f"diag_kb1_p1_sf_{d_idx}", 200 + d_idx),
                    secondary_cluster_ids=clv,
                    rng_secondary_boot=seed_ledger.derive_child_pcg64("stats_bootstrap", f"diag_kb1_p1_c_{d_idx}", 300 + d_idx),
                    n_perm_large_n=n_perm,
                )

            g4_ok = bool(
                evals["G4_PairedViol_Albert_P1_vs_B1_pp"]["all_clauses_passed"]
                and asym_eval_albert["all_clauses_passed"]
            )
            g5_ok = bool(
                evals["G5_CLINC150_Albert_P1_vs_B1_pp"]["all_clauses_passed"]
                and evals["G5_Banking77_Albert_P1_vs_B1_pp"]["all_clauses_passed"]
            )
            g6_ok = bool(
                evals["G6_CLINC150_Albert_KB1Plus_vs_KB1NoJump_pp"]["all_clauses_passed"]
                and evals["G6_Banking77_Albert_KB1Plus_vs_KB1NoJump_pp"]["all_clauses_passed"]
            )
            g7_ok = bool(
                evals["G7_PairedViol_Electra_P1_vs_B1_pp"]["all_clauses_passed"]
                and evals["G7_CLINC150_Electra_KB1Plus_vs_KB1NoJump_pp"]["all_clauses_passed"]
                and evals["G7_Banking77_Electra_KB1Plus_vs_KB1NoJump_pp"]["all_clauses_passed"]
            )

            gates = {
                "G4_counterfactual_violating_slot_priority_inversion_verified": g4_ok,
                "G5_natural_2span_shapley_jump_beats_low_mlm_conf_both_corpora": g5_ok,
                "G6_shapley_jump_adds_incremental_gain_over_kb1_no_jump_both_corpora": g6_ok,
                "G7_cross_architecture_electra_replicates_g4_and_g6": g7_ok,
            }
            payload = {
                "formal_contrast_evaluations": evals,
                "regime_c_paired_violation_minus_consistent_asymmetry_albert": asym_eval_albert,
                "diagnostic_kb1_no_jump_minus_p1_shapley_jump_natural": kb1_over_p1_diag,
            }
            return gates, payload

        conf_verdict, conf_stats = run_confirmatory_stage_with_short_circuit_r25(
            prereq_verdict, exec_assertions, _compute_confirmatory
        )
        assert holdout_mon.verify_zero_violation()

    holdout_cert = holdout_mon.export_audit_record(require_exited=True)
    rng_ledger_cert = seed_ledger.finalize_and_export()
    elapsed_sec = round(time.time() - t0, 4)
    gpu_hours = round(elapsed_sec / 3600.0, 6) if device.type == "cuda" else 0.0

    frozen_params = {
        "experiment_id": "EXP-R25-02",
        "round": "round25",
        "mode": args.mode,
        "device_used": str(device),
        "provenance": prov,
        "runtime_environment": env_info,
        "protocol_constants": {k: str(v) for k, v in consts.items()},
        "backbones_and_calibrated_models": {
            sk: {
                "backbone_weight_sha256": sv["backbone_weight_sha256"],
                "temperature_calibration_cal_a": sv["temperature_calibration_cal_a"],
                "kb1_ridge_models_cal_b": sv["kb1_ridge_models_cal_b"],
            }
            for sk, sv in suite_summaries.items()
        },
        "rng_seed_ledger": rng_ledger_cert,
    }
    frozen_sha = _write_json_canonical(out_dir / "frozen_params_dev.json", frozen_params)

    summary_payload = {
        "experiment_id": "EXP-R25-02",
        "round": "round25",
        "track": "Track_N2_Open_Blind_Discovery_R25_BLIND_P4_Issue1",
        "mode": args.mode,
        "device_used": str(device),
        "wall_clock_seconds": elapsed_sec,
        "gpu_hours_used": gpu_hours,
        "provenance": prov,
        "holdout_zero_access_certificate": holdout_cert,
        "artifact_sha256": {
            "per_utterance_2span_arq_metrics_dev.csv": per_sample_sha,
            "regime_separated_arq_summary_dev.csv": regime_table_sha,
            "intermediate_arq_observables_dev.npz": npz_cert["npz_sha256"],
            "frozen_params_dev.json": frozen_sha,
        },
        "intermediate_npz_certificate": npz_cert,
        "all_suites_csv_reconstructibility_certificate": csv_recon_cert,
        "discordant_screen_g3": g3_screen,
        "executable_assertions": exec_assertions,
        "prerequisite_verdict": prereq_verdict,
        "confirmatory_verdict": conf_verdict,
        "confirmatory_stats": conf_stats,
        "suites": {
            sk: {k: v for k, v in sv.items() if k != "sample_vectors"}
            for sk, sv in suite_summaries.items()
        },
    }
    sum_sha = _write_json_canonical(out_dir / "summary_dev.json", summary_payload)
    print(
        f"EXP_R25_02_DEV_COMPLETED_OK elapsed={elapsed_sec}s gpu_h={gpu_hours} summary_sha256={sum_sha} "
        f"prereq={prereq_verdict['prerequisite_all_passed']} gates={conf_verdict['gate_outcomes_evaluated']}"
    )


if __name__ == "__main__":
    main()
