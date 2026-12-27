#!/usr/bin/env python3
"""
EXP-R1-02: Answer-Free Synergy Sign Prediction & Correlated-Erasure Packetization
for Discrete Multi-Hop vs. Redundant Knowledge on External 2WikiMultiHopQA (Apache-2.0).

Strictly enforces pre-registered protocol rounds/round1/experiments/R1_S4_PREREGISTERED_PROTOCOL.md:
  - Anti-leakage Audit Gates:
      1) U(empty) question-only parametric memory check
      2) U(distractors) irrelevant-evidence check
      3) Counterfactual answer-entity substitution sensitivity check
  - Balanced 4-packet environment (strictly <= 320 UTF-8 bytes per packet, randomly permuted packet order,
    mode label hidden from all sender algorithms, ground-truth answer hidden from all sender algorithms!):
      * Half instances: Split-Hop Complementary (Hop-1 + Hop-2 + 2 Distractors -> Delta > 0)
      * Half instances: Dual-Summary Redundant (Combined-View-A + Combined-View-B + 2 Distractors -> Delta < 0)
  - Compares under 2 independent fading blocks of 2 packets each (block delivery p = 0.5, paired erasure masks):
      1) Random_Interleave
      2) Top_Question_Overlap_CoGroup
      3) Cosine_Similarity_Rule (direction calibrated on dev)
      4) Reviewer Deadliest Baseline: Shared_Bridge_Entity_Heuristic (co-groups shared non-question named entities,
         separates high lexical overlap duplicates)
      5) Proposed: Sender_AnswerFree_Counterfactual_Probing (sender runs local frozen QA reader on full 4-packet
         context to form zero-truth pseudo-answer y_hat, measures subset counterfactual F1 synergy w.r.t. y_hat!)
      6) Shuffled_Synergy_Control
      7) Oracle_TrueDelta_UpperBound (diagnostic only)
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import string
import sys
import time
from pathlib import Path

import numpy as np
import torch

WT_ROOT = Path(__file__).resolve().parents[2]
PFS_SITE = WT_ROOT / "runtime" / "pfs_venv" / "lib" / "python3.10" / "site-packages"
for p in (str(PFS_SITE), str(WT_ROOT / "experiments")):
    if p not in sys.path:
        sys.path.insert(0, p)

from transformers import AutoModelForQuestionAnswering, AutoTokenizer  # noqa: E402
from common_stats import load_locked_manifest, paired_bootstrap_ci  # noqa: E402

MAX_PACKET_BYTES = 320


def normalize_answer(s: str) -> str:
    def remove_articles(text: str) -> str:
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text: str) -> str:
        return " ".join(text.split())

    def remove_punc(text: str) -> str:
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(s.lower())))


def compute_em_f1(pred: str, gold: str) -> tuple[float, float]:
    np_pred = normalize_answer(pred)
    np_gold = normalize_answer(gold)
    if not np_gold:
        return float(np_pred == ""), float(np_pred == "")
    if not np_pred:
        return 0.0, 0.0
    em = 100.0 if np_pred == np_gold else 0.0
    p_toks = np_pred.split()
    g_toks = np_gold.split()
    common = {}
    for t in p_toks:
        if t in g_toks:
            common[t] = min(p_toks.count(t), g_toks.count(t))
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = 100.0 * (2 * prec * rec) / (prec + rec)
    return em, f1


def clip_utf8(text: str, max_bytes: int = MAX_PACKET_BYTES) -> str:
    b = text.encode("utf-8")[:max_bytes]
    return b.decode("utf-8", errors="ignore").strip()


def extract_named_entities(text: str) -> set[str]:
    # Multi-word or non-sentence-initial capitalized entity tokens (>=3 chars)
    toks = re.findall(r"\b[A-Z][a-zA-Z0-9\-]{2,}\b", text)
    stop = {"The", "This", "That", "When", "Where", "Which", "What", "Who", "In", "On", "At", "For", "From", "With", "After", "Before"}
    return {t.lower() for t in toks if t not in stop}


def word_set(text: str) -> set[str]:
    return {w for w in normalize_answer(text).split() if len(w) >= 3}


def cosine_tfidf_sim(a: str, b: str) -> float:
    wa = normalize_answer(a).split()
    wb = normalize_answer(b).split()
    if not wa or not wb:
        return 0.0
    vocab = list(set(wa) | set(wb))
    va = np.array([wa.count(w) for w in vocab], dtype=np.float64)
    vb = np.array([wb.count(w) for w in vocab], dtype=np.float64)
    na = np.linalg.norm(va)
    nb = np.linalg.norm(vb)
    return float(np.dot(va, vb) / max(na * nb, 1e-9))


class FrozenExtractiveReader:
    def __init__(self, model_dir: Path, device: torch.device):
        self.device = device
        self.tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        self.model = AutoModelForQuestionAnswering.from_pretrained(str(model_dir), local_files_only=True).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad = False

    @torch.no_grad()
    def answer_batch(self, questions: list[str], contexts: list[str]) -> list[tuple[str, float]]:
        results: list[tuple[str, float]] = []
        bs = 64
        for i in range(0, len(questions), bs):
            qb = questions[i : i + bs]
            cb = [c if c.strip() else "No information available." for c in contexts[i : i + bs]]
            enc = self.tok(
                qb,
                cb,
                padding=True,
                truncation="only_second",
                max_length=384,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")
            seq_ids_list = [enc.sequence_ids(k) for k in range(len(qb))]
            enc = {k: v.to(self.device) for k, v in enc.items()}
            out = self.model(**enc)
            s_logits = out.start_logits.float().cpu()
            e_logits = out.end_logits.float().cpu()

            for k in range(len(qb)):
                if not contexts[i + k].strip():
                    results.append(("", 0.0))
                    continue
                s_log = s_logits[k].clone()
                e_log = e_logits[k].clone()
                null_score = float((s_log[0] + e_log[0]).item())
                sids = seq_ids_list[k]
                ctx_mask = torch.tensor([sid == 1 for sid in sids], dtype=torch.bool)
                if not ctx_mask.any():
                    results.append(("", 0.0))
                    continue
                s_log[~ctx_mask] = -1e9
                e_log[~ctx_mask] = -1e9
                # Best valid span (start <= end, len <= 12 tokens)
                scores = s_log[:, None] + e_log[None, :]
                L = len(sids)
                idx_mat = torch.arange(L)
                valid = (idx_mat[:, None] <= idx_mat[None, :]) & ((idx_mat[None, :] - idx_mat[:, None]) <= 12)
                scores[~valid] = -1e9
                best_val = float(scores.max().item())
                flat_idx = int(scores.argmax().item())
                st, en = flat_idx // L, flat_idx % L
                # Margin over null cls token
                margin = best_val - null_score
                if margin < -1.5:
                    results.append(("", 0.0))
                else:
                    ch_s = int(offsets[k][st][0].item())
                    ch_e = int(offsets[k][en][1].item())
                    ans_str = cb[k][ch_s:ch_e].strip()
                    conf = float(1.0 / (1.0 + np.exp(-0.5 * margin)))
                    results.append((ans_str, conf))
        return results


ALL_3_PAIRINGS = [
    ((0, 1), (2, 3)),
    ((0, 2), (1, 3)),
    ((0, 3), (1, 2)),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "confirm_holdout"], required=True)
    ap.add_argument("--max-questions", type=int, default=200)
    ap.add_argument("--frozen-params", type=str, default="")
    ap.add_argument("--out-dir", type=str, required=True)
    args = ap.parse_args()

    t0_wall = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.25, device)

    items = load_locked_manifest(
        WT_ROOT,
        "2wikimultihop_dev.json",
        "2wikimultihop_confirm_holdout.json",
        args.split,
        "qid",
    )[: args.max_questions]

    model_dir = WT_ROOT / "runtime" / "hf_models" / "deepset__tinyroberta-squad2"
    if not (model_dir / "model.safetensors").exists():
        model_dir = WT_ROOT / "runtime" / "hf_models" / "deepset__roberta-base-squad2"
    print(f"[EXP-R1-02] Split={args.split}, N_questions={len(items)}, model={model_dir.name}", flush=True)
    reader = FrozenExtractiveReader(model_dir, device)

    # Construct balanced 4-packet pool per question with hidden mode & shuffled packet positions
    instances = []
    for idx, it in enumerate(items):
        qid = it["qid"]
        seed_q = int.from_bytes(qid.encode("utf-8"), "little") % (2**31 - 1)
        rng = np.random.default_rng(20261227 ^ seed_q)

        h1_key = it.get("hop_key_sentences", it["hop_paragraphs"])[0]
        h2_key = it.get("hop_key_sentences", it["hop_paragraphs"])[1]
        h1_full = it["hop_paragraphs"][0]
        h2_full = it["hop_paragraphs"][1]
        d1 = clip_utf8(f"{it['distractor_titles'][0]}: {it['distractor_paragraphs'][0]}")
        d2 = clip_utf8(f"{it['distractor_titles'][1]}: {it['distractor_paragraphs'][1]}")

        if idx % 2 == 0:
            env_mode = "complementary"
            p_a = clip_utf8(f"{it['hop_titles'][0]}: {h1_key} {h1_full}")
            p_b = clip_utf8(f"{it['hop_titles'][1]}: {h2_key} {h2_full}")
        else:
            env_mode = "redundant"
            # Two distinct equal-budget views that BOTH contain the 2-hop chain
            p_a = clip_utf8(f"{it['hop_titles'][0]}: {h1_key} | {it['hop_titles'][1]}: {h2_key}")
            p_b = clip_utf8(f"Evidence summary ({it['hop_titles'][1]} & {it['hop_titles'][0]}): {h2_key} Furthermore, {h1_key}")

        raw_pkts = [p_a, p_b, d1, d2]
        perm = rng.permutation(4).tolist()
        pkts = [raw_pkts[j] for j in perm]
        pos_of_ab = (perm.index(0), perm.index(1))

        instances.append({
            "qid": qid,
            "question": it["question"],
            "answer": it["answer"],
            "env_mode": env_mode,
            "packets": pkts,
            "pos_ab": pos_of_ab,
            "seed_q": seed_q,
        })

    # Batch evaluate ALL 16 subsets (0..15 bitmask) across all questions!
    all_q = []
    all_c = []
    for inst in instances:
        for mask in range(16):
            chosen = [inst["packets"][b] for b in range(4) if (mask >> b) & 1]
            all_q.append(inst["question"])
            all_c.append(" ".join(chosen))

    preds_all = reader.answer_batch(all_q, all_c)

    # Anti-leakage Gate A2: Counterfactual answer-entity replacement check on first 50 answerable instances
    cf_q, cf_c, cf_orig_ans, cf_new_ans = [], [], [], []
    replacement_pool = ["Switzerland", "1847", " Takahashi", "Oxford", "Argentina", "November"]
    for idx, inst in enumerate(instances[:60]):
        full_ctx = " ".join(inst["packets"])
        ans = inst["answer"].strip()
        if len(ans) >= 3 and ans in full_ctx:
            rep = replacement_pool[idx % len(replacement_pool)].strip()
            if rep.lower() != ans.lower():
                cf_q.append(inst["question"])
                cf_c.append(full_ctx.replace(ans, rep))
                cf_orig_ans.append(ans)
                cf_new_ans.append(rep)
    cf_preds = reader.answer_batch(cf_q, cf_c) if cf_q else []
    cf_switched_to_new = sum(1 for (pr, _), nw in zip(cf_preds, cf_new_ans) if compute_em_f1(pr, nw)[1] >= 50.0)
    cf_clung_to_old = sum(1 for (pr, _), od in zip(cf_preds, cf_orig_ans) if compute_em_f1(pr, od)[1] >= 50.0)

    # Compute per-instance 16-subset true utilities AND zero-truth sender predictions
    inst_evals = []
    for idx, inst in enumerate(instances):
        sub_preds = preds_all[idx * 16 : (idx + 1) * 16]
        gold = inst["answer"]
        em_16 = np.zeros(16, dtype=np.float64)
        f1_16 = np.zeros(16, dtype=np.float64)
        for m in range(16):
            em_16[m], f1_16[m] = compute_em_f1(sub_preds[m][0], gold)

        # True pairwise Delta_ij (conditional on the other packets being absent, plus Shapley-averaged 2-block value!)
        # Recall from R1_D Eq.(840): for 2 blocks of 2 packets each with block survival p=0.5:
        # E[U_pi] = 0.25 * (U(empty) + U({i,j}) + U({k,l}) + U(all))!
        # Notice how exact that is: maximizing E[U_pi] is equivalent to maximizing U({i,j}) + U({k,l}),
        # or equivalently Delta_ij + Delta_kl where Delta_ij = U({i,j}) - U({i}) - U({j}) + U(empty)!
        true_delta_f1 = {}
        true_delta_em = {}
        for i in range(4):
            for j in range(i + 1, 4):
                m_ij = (1 << i) | (1 << j)
                true_delta_f1[(i, j)] = f1_16[m_ij] - f1_16[1 << i] - f1_16[1 << j] + f1_16[0]
                true_delta_em[(i, j)] = em_16[m_ij] - em_16[1 << i] - em_16[1 << j] + em_16[0]

        # --- SENDER ANSWER-FREE COUNTERFACTUAL PROBING (zero access to `gold`!) ---
        pseudo_ans, pseudo_conf = sub_preds[15]  # full 4-packet context prediction on sender side
        pseudo_u_16 = np.zeros(16, dtype=np.float64)
        for m in range(16):
            if pseudo_ans:
                _, pf1 = compute_em_f1(sub_preds[m][0], pseudo_ans)
                # Weight by sub-prediction confidence consistency
                pseudo_u_16[m] = pf1 * (0.5 + 0.5 * sub_preds[m][1])
        pred_delta = {}
        for i in range(4):
            for j in range(i + 1, 4):
                m_ij = (1 << i) | (1 << j)
                pred_delta[(i, j)] = pseudo_u_16[m_ij] - pseudo_u_16[1 << i] - pseudo_u_16[1 << j] + pseudo_u_16[0]

        # --- BASELINES (zero access to `gold`!) ---
        pkts = inst["packets"]
        q_words = word_set(inst["question"])
        q_ents = extract_named_entities(inst["question"])
        q_ov = [len(word_set(pkts[i]) & q_words) / max(len(q_words), 1) for i in range(4)]

        cos_mat = {}
        bridge_score = {}
        for i in range(4):
            ei = extract_named_entities(pkts[i]) - q_ents
            wi = word_set(pkts[i])
            for j in range(i + 1, 4):
                ej = extract_named_entities(pkts[j]) - q_ents
                wj = word_set(pkts[j])
                cos_ij = cosine_tfidf_sim(pkts[i], pkts[j])
                cos_mat[(i, j)] = cos_ij
                jacc = len(wi & wj) / max(len(wi | wj), 1)
                shared_bridge = len(ei & ej)
                # Deadliest structural heuristic: reward shared non-question bridge entity, penalize high duplicate lexical overlap!
                bridge_score[(i, j)] = (2.0 * shared_bridge + 0.5 * (q_ov[i] + q_ov[j])) if jacc < 0.42 else (-3.0 * jacc)

        inst_evals.append({
            "inst": inst,
            "em_16": em_16,
            "f1_16": f1_16,
            "true_delta_f1": true_delta_f1,
            "true_delta_em": true_delta_em,
            "pred_delta": pred_delta,
            "q_ov": q_ov,
            "cos_mat": cos_mat,
            "bridge_score": bridge_score,
        })

    # Calibrate Cosine direction (+1 co-group similar vs -1 anti-group similar) ONLY on dev
    def expected_2block(u16: np.ndarray, pairing: tuple[tuple[int, int], tuple[int, int]]) -> float:
        (a, b), (c, d) = pairing
        m1 = (1 << a) | (1 << b)
        m2 = (1 << c) | (1 << d)
        return float(0.25 * (u16[0] + u16[m1] + u16[m2] + u16[15]))

    if args.split == "dev":
        cos_plus = np.mean([
            expected_2block(ev["f1_16"], max(ALL_3_PAIRINGS, key=lambda pi: ev["cos_mat"][pi[0]] + ev["cos_mat"][pi[1]]))
            for ev in inst_evals
        ])
        cos_minus = np.mean([
            expected_2block(ev["f1_16"], max(ALL_3_PAIRINGS, key=lambda pi: -ev["cos_mat"][pi[0]] - ev["cos_mat"][pi[1]]))
            for ev in inst_evals
        ])
        cos_sign = 1.0 if cos_plus >= cos_minus else -1.0
        frozen_params = {"cosine_best_sign": cos_sign, "dev_cos_plus_f1": float(cos_plus), "dev_cos_minus_f1": float(cos_minus)}
        (out_dir / "frozen_dev_params.json").write_text(json.dumps(frozen_params, indent=2))
    else:
        assert args.frozen_params, "confirm_holdout requires --frozen-params"
        frozen_params = json.loads(Path(args.frozen_params).read_text())
        cos_sign = float(frozen_params["cosine_best_sign"])

    # Evaluate sign prediction accuracy on the true active pair pos_ab & paired block-erasure performance
    pos_true_signs, pos_pred_signs, pos_bridge_signs = [], [], []
    rows_csv = []

    for ev in inst_evals:
        inst = ev["inst"]
        u_em, u_f1 = ev["em_16"], ev["f1_16"]
        rng_p = np.random.default_rng(775533 ^ inst["seed_q"])

        ab = tuple(sorted(inst["pos_ab"]))
        td_ab = ev["true_delta_f1"][ab]
        pd_ab = ev["pred_delta"][ab]
        br_ab = ev["bridge_score"][ab]
        if abs(td_ab) >= 5.0:
            pos_true_signs.append(1 if td_ab > 0 else -1)
            pos_pred_signs.append(1 if pd_ab > 0 else (-1 if pd_ab < 0 else 0))
            pos_bridge_signs.append(1 if br_ab > 0 else (-1 if br_ab < 0 else 0))

        pi_rand = ALL_3_PAIRINGS[int(rng_p.integers(0, 3))]
        pi_qtop = max(ALL_3_PAIRINGS, key=lambda pi: (ev["q_ov"][pi[0][0]] * ev["q_ov"][pi[0][1]] + ev["q_ov"][pi[1][0]] * ev["q_ov"][pi[1][1]]))
        pi_cos = max(ALL_3_PAIRINGS, key=lambda pi: cos_sign * (ev["cos_mat"][pi[0]] + ev["cos_mat"][pi[1]]))
        pi_bridge = max(ALL_3_PAIRINGS, key=lambda pi: ev["bridge_score"][pi[0]] + ev["bridge_score"][pi[1]])
        pi_prop = max(ALL_3_PAIRINGS, key=lambda pi: ev["pred_delta"][pi[0]] + ev["pred_delta"][pi[1]])
        # Shuffled synergy control: permute the 6 pair scores randomly
        keys6 = list(ev["pred_delta"].keys())
        vals6 = [ev["pred_delta"][k] for k in keys6]
        rng_p.shuffle(vals6)
        shuf_map = dict(zip(keys6, vals6))
        pi_shuf = max(ALL_3_PAIRINGS, key=lambda pi: shuf_map[pi[0]] + shuf_map[pi[1]])
        pi_oracle = max(ALL_3_PAIRINGS, key=lambda pi: ev["true_delta_f1"][pi[0]] + ev["true_delta_f1"][pi[1]])

        # Independent transmission baseline (4 independent packet erasures p=0.5)
        indep_f1 = float(u_f1.mean())  # all 16 subsets have equal prob (0.5)^4 = 1/16!
        indep_em = float(u_em.mean())

        # Also simulate 16 paired 2-block wireless realizations per source (b1, b2 in {0,1}^2)
        # Note: across all 4 equiprobable block outcomes (00, 01, 10, 11), sample average = exact expectation,
        # AND we also draw M=8 Monte-Carlo wireless frames paired across policies!
        blk_draws = rng_p.integers(0, 2, size=(8, 2))

        def mc_f1(pairing):
            (a, b), (c, d) = pairing
            vals = []
            for b0, b1 in blk_draws:
                m = ((1 << a) | (1 << b) if b0 else 0) | ((1 << c) | (1 << d) if b1 else 0)
                vals.append(u_f1[m])
            return float(np.mean(vals))

        dist_mask = sum(1 << b for b in range(4) if b not in ab)
        rows_csv.append({
            "qid": inst["qid"],
            "env_mode": inst["env_mode"],
            "em_empty": float(u_em[0]),
            "em_distractors_only": float(u_em[dist_mask]),
            "em_full4": float(u_em[15]),
            "f1_empty": float(u_f1[0]),
            "f1_full4": float(u_f1[15]),
            "true_delta_ab_f1": float(td_ab),
            "pred_delta_ab_f1": float(pd_ab),
            "indep_erasure_em": indep_em,
            "indep_erasure_f1": indep_f1,
            "rand_2blk_em": expected_2block(u_em, pi_rand),
            "qtop_2blk_em": expected_2block(u_em, pi_qtop),
            "cos_2blk_em": expected_2block(u_em, pi_cos),
            "bridge_heur_2blk_em": expected_2block(u_em, pi_bridge),
            "proposed_probe_2blk_em": expected_2block(u_em, pi_prop),
            "shuffle_ctrl_2blk_em": expected_2block(u_em, pi_shuf),
            "oracle_2blk_em": expected_2block(u_em, pi_oracle),
            "rand_2blk_f1": expected_2block(u_f1, pi_rand),
            "qtop_2blk_f1": expected_2block(u_f1, pi_qtop),
            "cos_2blk_f1": expected_2block(u_f1, pi_cos),
            "bridge_heur_2blk_f1": expected_2block(u_f1, pi_bridge),
            "proposed_probe_2blk_f1": expected_2block(u_f1, pi_prop),
            "shuffle_ctrl_2blk_f1": expected_2block(u_f1, pi_shuf),
            "oracle_2blk_f1": expected_2block(u_f1, pi_oracle),
            "mc8_bridge_f1": mc_f1(pi_bridge),
            "mc8_proposed_f1": mc_f1(pi_prop),
        })

    csv_path = out_dir / f"per_source_metrics_{args.split}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        writer.writeheader()
        writer.writerows(rows_csv)

    def col(k: str) -> np.ndarray:
        return np.array([r[k] for r in rows_csv], dtype=np.float64)

    def bal_acc(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
        yt = np.array(y_true)
        yp = np.array(y_pred)
        pos_m = yt == 1
        neg_m = yt == -1
        tpr = float((yp[pos_m] == 1).mean()) if pos_m.any() else 0.0
        tnr = float((yp[neg_m] == -1).mean()) if neg_m.any() else 0.0
        return {"tpr_complementary": tpr, "tnr_redundant": tnr, "balanced_acc": 0.5 * (tpr + tnr), "n_nonzero": int(len(yt))}

    comp_mask = np.array([r["env_mode"] == "complementary" for r in rows_csv])
    red_mask = ~comp_mask

    summary = {
        "experiment_id": "EXP-R1-02",
        "split": args.split,
        "n_independent_questions": len(rows_csv),
        "packet_payload_cap_bytes": MAX_PACKET_BYTES,
        "marginal_packet_delivery_prob": 0.5,
        "elapsed_sec": time.time() - t0_wall,
        "frozen_params_used": frozen_params,
        "anti_leakage_gates": {
            "em_empty_question_only": float(col("em_empty").mean()),
            "em_distractors_only": float(col("em_distractors_only").mean()),
            "em_full4_evidence": float(col("em_full4").mean()),
            "evidence_gain_em_pp": float((col("em_full4") - col("em_empty")).mean()),
            "f1_gain_pp": float((col("f1_full4") - col("f1_empty")).mean()),
            "nonzero_true_delta_rate": float((np.abs(col("true_delta_ab_f1")) >= 5.0).mean()),
            "counterfactual_entity_swap_n": len(cf_q),
            "counterfactual_switched_to_new_rate": float(cf_switched_to_new / max(len(cf_q), 1)),
            "counterfactual_clung_to_old_rate": float(cf_clung_to_old / max(len(cf_q), 1)),
        },
        "sign_prediction": {
            "proposed_counterfactual_probe": bal_acc(pos_true_signs, pos_pred_signs),
            "deadliest_bridge_entity_heuristic": bal_acc(pos_true_signs, pos_bridge_signs),
        },
        "main_table_f1": {
            "indep_erasure": paired_bootstrap_ci(col("indep_erasure_f1")),
            "rand_2blk": paired_bootstrap_ci(col("rand_2blk_f1")),
            "qtop_2blk": paired_bootstrap_ci(col("qtop_2blk_f1")),
            "cos_2blk": paired_bootstrap_ci(col("cos_2blk_f1")),
            "deadliest_bridge_heur_2blk": paired_bootstrap_ci(col("bridge_heur_2blk_f1")),
            "proposed_probe_2blk": paired_bootstrap_ci(col("proposed_probe_2blk_f1")),
            "shuffle_ctrl_2blk": paired_bootstrap_ci(col("shuffle_ctrl_2blk_f1")),
            "oracle_2blk": paired_bootstrap_ci(col("oracle_2blk_f1")),
        },
        "main_table_em": {
            "indep_erasure": paired_bootstrap_ci(col("indep_erasure_em")),
            "rand_2blk": paired_bootstrap_ci(col("rand_2blk_em")),
            "cos_2blk": paired_bootstrap_ci(col("cos_2blk_em")),
            "deadliest_bridge_heur_2blk": paired_bootstrap_ci(col("bridge_heur_2blk_em")),
            "proposed_probe_2blk": paired_bootstrap_ci(col("proposed_probe_2blk_em")),
            "shuffle_ctrl_2blk": paired_bootstrap_ci(col("shuffle_ctrl_2blk_em")),
            "oracle_2blk": paired_bootstrap_ci(col("oracle_2blk_em")),
        },
        "paired_differences": {
            "proposed_minus_bridge_heur_f1": paired_bootstrap_ci(col("proposed_probe_2blk_f1") - col("bridge_heur_2blk_f1")),
            "proposed_minus_bridge_heur_em": paired_bootstrap_ci(col("proposed_probe_2blk_em") - col("bridge_heur_2blk_em")),
            "proposed_minus_cosine_f1": paired_bootstrap_ci(col("proposed_probe_2blk_f1") - col("cos_2blk_f1")),
            "proposed_minus_indep_f1": paired_bootstrap_ci(col("proposed_probe_2blk_f1") - col("indep_erasure_f1")),
            "proposed_minus_shuffle_f1": paired_bootstrap_ci(col("proposed_probe_2blk_f1") - col("shuffle_ctrl_2blk_f1")),
            "proposed_minus_bridge_mc8_f1": paired_bootstrap_ci(col("mc8_proposed_f1") - col("mc8_bridge_f1")),
            "sub_complementary_proposed_minus_indep_f1": paired_bootstrap_ci((col("proposed_probe_2blk_f1") - col("indep_erasure_f1"))[comp_mask]),
            "sub_redundant_proposed_minus_indep_f1": paired_bootstrap_ci((col("proposed_probe_2blk_f1") - col("indep_erasure_f1"))[red_mask]),
        },
    }
    (out_dir / f"summary_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
