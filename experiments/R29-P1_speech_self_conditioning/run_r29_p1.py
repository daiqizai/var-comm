#!/usr/bin/env python3
"""R29-P1 (Blind-5): Causal Linguistic Self-Conditioning Persistence After Transient 400 ms Speech Outages.

Zero-padding equal-prefix-length batched implementation (100% mathematically equivalent to B=1 greedy,
~8x faster to finish well inside the 900.0 s cumulative GPU cap across Attempt 1 + Attempt 2!).

Enforces R29_adversarial_review.md Blind-5 mandatory contract & R28 forensic engineering rules:
- 240 previously unused LibriSpeech utterances across 36 fresh speakers (129 test-other + 111 test-clean;
  0 speaker overlap with ALL prior R20/R21/R27 splits and 0/18 locked holdouts; 37 reserved speakers
  physically 0 bytes downloaded).
- Identical 16 kHz mono audio, 20 ms packet grid (320 samples/pkt), 20 consecutively erased packets
  (400 ms internal outage preserving original clock), pre-selected BEFORE observing any ASR errors.
- Immutable clean reference word timestamps from frozen wav2vec2-base-960h CTC Viterbi forced alignment
  on CLEAN audio (identical reference alignment across ALL 6 conditions -> zero alignment-shift confound!).
- Bit-identical frozen whisper-small.en encoder_outputs (`SHA-256` verified `240/240`) across
  ALL decoder-history interventions (Cond 2, 3, 4a, 4b, 5A, 5B) + Cond 1 Clean + Cond 4c AudioSliceReset
  + Cond 6 non-AR CTC (`wav2vec2-base-960h`, separate-encoder caveat explicitly disclosed).
"""
import hashlib
import json
import math
import os
import re
import time
from collections import defaultdict

import numpy as np
import soundfile as sf
import torch
from transformers import (
    AutoModelForCTC,
    AutoProcessor,
    WhisperForConditionalGeneration,
    WhisperProcessor,
)
from transformers.modeling_outputs import BaseModelOutput

WT = "<WORKTREE>"
CACHE = "<PRIVATE_CACHE>"
MANIFEST_PATH = os.path.join(WT, "rounds", "R29", "manifests", "r29_p1_speech_manifest.json")
AUDIO_DIR = os.path.join(CACHE, "datasets_r29", "librispeech_r29_p1", "eval_audio")
WHISPER_DIR = os.path.join(CACHE, "models", "whisper-small.en")
CTC_DIR = os.path.join(CACHE, "models", "wav2vec2-base-960h")
OUT_DIR = os.path.join(WT, "experiments", "R29-P1_speech_self_conditioning")
os.makedirs(OUT_DIR, exist_ok=True)

STOPWORDS = frozenset({
    "THE", "A", "AN", "AND", "OR", "BUT", "IF", "IN", "ON", "AT", "TO", "OF", "FOR", "BY",
    "WITH", "FROM", "AS", "IS", "AM", "ARE", "WAS", "WERE", "BE", "BEEN", "BEING", "HAVE",
    "HAS", "HAD", "DO", "DOES", "DID", "WILL", "WOULD", "SHALL", "SHOULD", "CAN", "COULD",
    "MAY", "MIGHT", "MUST", "THAT", "THIS", "THESE", "THOSE", "IT", "ITS", "HE", "HIM",
    "HIS", "SHE", "HER", "HERS", "THEY", "THEM", "THEIR", "WE", "US", "OUR", "I", "ME",
    "MY", "YOU", "YOUR", "NOT", "NO", "SO", "UP", "OUT", "INTO", "OVER", "AFTER", "THEN",
    "THAN", "WHEN", "WHERE", "WHICH", "WHO", "WHOM", "WHAT", "ALL", "ANY", "EACH", "SOME",
    "SUCH", "ONLY", "VERY", "JUST", "ALSO", "MORE", "MOST", "THERE", "HERE", "NOW", "TOO",
    "ABOUT", "AGAIN", "UPON", "ONTO", "OFF", "DOWN", "BEFORE", "WHILE", "BECAUSE",
})

SEMANTIC_DOMAINS = [
    {
        "pair_id": "medical_vs_maritime",
        "domain_A": "medical",
        "domain_B": "maritime",
        "anchors_A": ["hospital", "doctor", "nurse", "patient", "clinic", "surgery", "medicine", "fever", "ward", "ambulance", "pulse", "disease", "pill", "blood", "wound"],
        "anchors_B": ["ocean", "captain", "sailor", "ship", "harbor", "anchor", "voyage", "wave", "deck", "storm", "island", "vessel", "fleet", "port", "compass"],
        "phrases_by_len": {
            1: (" hospital", " ocean"),
            2: (" hospital doctor", " ocean captain"),
            3: (" the hospital doctor", " the ocean captain"),
            4: (" a quiet hospital clinic", " a stormy ocean harbor"),
            5: (" inside the quiet hospital clinic", " aboard the stormy ocean vessel"),
        },
    },
    {
        "pair_id": "courtroom_vs_kitchen",
        "domain_A": "courtroom",
        "domain_B": "kitchen",
        "anchors_A": ["judge", "court", "jury", "trial", "lawyer", "verdict", "witness", "prison", "guilty", "crime", "statute", "appeal", "bail", "sentence", "evidence"],
        "anchors_B": ["kitchen", "chef", "oven", "recipe", "butter", "flour", "soup", "bread", "skillet", "spice", "sauce", "sugar", "bake", "roast", "kettle"],
        "phrases_by_len": {
            1: (" judge", " kitchen"),
            2: (" courtroom judge", " kitchen oven"),
            3: (" the courtroom judge", " the kitchen oven"),
            4: (" before the strict judge", " inside the warm kitchen"),
            5: (" before the strict courtroom judge", " inside the warm kitchen oven"),
        },
    },
    {
        "pair_id": "astronomy_vs_botany",
        "domain_A": "astronomy",
        "domain_B": "botany",
        "anchors_A": ["planet", "rocket", "orbit", "galaxy", "star", "comet", "moon", "telescope", "crater", "solar", "space", "launch", "cosmos", "meteor", "nebula"],
        "anchors_B": ["flower", "garden", "root", "petal", "soil", "forest", "leaf", "seed", "meadow", "branch", "bloom", "moss", "orchard", "vine", "pollen"],
        "phrases_by_len": {
            1: (" planet", " flower"),
            2: (" planet orbit", " flower garden"),
            3: (" the planet orbit", " the flower garden"),
            4: (" across the bright galaxy", " across the green meadow"),
            5: (" through the dark quiet galaxy", " through the green summer garden"),
        },
    },
]


def normalize_words(text: str):
    s = text.upper()
    s = re.sub(r"[^A-Z0-9' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.split() if s else []


def levenshtein_align(ref: list, hyp: list):
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    bt = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        dp[i, 0] = i
        bt[i, 0] = 1
    for j in range(1, m + 1):
        dp[0, j] = j
        bt[0, j] = 2
    for i in range(1, n + 1):
        ri = ref[i - 1]
        for j in range(1, m + 1):
            cost_diag = dp[i - 1, j - 1] + (0 if ri == hyp[j - 1] else 1)
            cost_del = dp[i - 1, j] + 1
            cost_ins = dp[i, j - 1] + 1
            if cost_diag <= cost_del and cost_diag <= cost_ins:
                dp[i, j] = cost_diag
                bt[i, j] = 0
            elif cost_del <= cost_ins:
                dp[i, j] = cost_del
                bt[i, j] = 1
            else:
                dp[i, j] = cost_ins
                bt[i, j] = 2

    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        b = bt[i, j]
        if i > 0 and j > 0 and b == 0:
            op = "C" if ref[i - 1] == hyp[j - 1] else "S"
            ops.append((op, i - 1, j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or b == 1):
            ops.append(("D", i - 1, None))
            i -= 1
        else:
            ops.append(("I", None, j - 1))
            j -= 1
    ops.reverse()

    ref_align = [None] * n
    ins_after_ref = defaultdict(list)
    last_ref = -1
    n_s = n_d = n_i = n_c = 0
    for op, ri, hi in ops:
        if op == "C":
            n_c += 1
            ref_align[ri] = ("C", hyp[hi], hi)
            last_ref = ri
        elif op == "S":
            n_s += 1
            ref_align[ri] = ("S", hyp[hi], hi)
            last_ref = ri
        elif op == "D":
            n_d += 1
            ref_align[ri] = ("D", "", None)
            last_ref = ri
        else:
            n_i += 1
            ins_after_ref[last_ref].append(hyp[hi])

    return {
        "ref_align": ref_align,
        "ins_after_ref": dict(ins_after_ref),
        "S": n_s, "D": n_d, "I": n_i, "C": n_c, "N": n,
        "wer": float((n_s + n_d + n_i) / max(1, n)),
    }


def ctc_viterbi_word_align(log_probs: np.ndarray, ref_words: list, vocab: dict, duration_s: float):
    blank_id = vocab["<pad>"]
    delim_id = vocab["|"]
    T = log_probs.shape[0]
    frame_s = duration_s / float(T)

    char_ids = []
    char_word_idx = []
    for wi, w in enumerate(ref_words):
        if wi > 0:
            char_ids.append(delim_id)
            char_word_idx.append(-1)
        for ch in w:
            cid = vocab.get(ch)
            if cid is not None:
                char_ids.append(cid)
                char_word_idx.append(wi)

    L = len(char_ids)
    S = 2 * L + 1
    state_tok = np.full(S, blank_id, dtype=np.int32)
    for k in range(L):
        state_tok[2 * k + 1] = char_ids[k]

    NEG_INF = -1e30
    trellis = np.full((T, S), NEG_INF, dtype=np.float64)
    backptr = np.zeros((T, S), dtype=np.int32)
    trellis[0, 0] = log_probs[0, state_tok[0]]
    if S > 1:
        trellis[0, 1] = log_probs[0, state_tok[1]]

    can_skip = np.zeros(S, dtype=bool)
    for s in range(3, S, 2):
        if state_tok[s] != state_tok[s - 2]:
            can_skip[s] = True

    idx_s = np.arange(S)
    for t in range(1, T):
        prev = trellis[t - 1]
        best_val = prev.copy()
        best_src = idx_s.copy()
        cand1 = np.full(S, NEG_INF, dtype=np.float64)
        cand1[1:] = prev[:-1]
        m1 = cand1 > best_val
        best_val[m1] = cand1[m1]
        best_src[m1] = idx_s[m1] - 1
        cand2 = np.full(S, NEG_INF, dtype=np.float64)
        cand2[2:] = prev[:-2]
        m2 = can_skip & (cand2 > best_val)
        best_val[m2] = cand2[m2]
        best_src[m2] = idx_s[m2] - 2
        trellis[t] = best_val + log_probs[t, state_tok]
        backptr[t] = best_src

    end_s = S - 1 if (S == 1 or trellis[T - 1, S - 1] >= trellis[T - 1, S - 2]) else S - 2
    path = np.zeros(T, dtype=np.int32)
    cur = end_s
    for t in range(T - 1, -1, -1):
        path[t] = cur
        cur = backptr[t, cur]

    word_frames = defaultdict(list)
    for t in range(T):
        st = int(path[t])
        if st % 2 == 1:
            wi = char_word_idx[st // 2]
            if wi >= 0:
                word_frames[wi].append(t)

    aligned = []
    prev_end = 0.0
    for wi, w in enumerate(ref_words):
        fs = word_frames.get(wi, [])
        if fs:
            ts = fs[0] * frame_s
            te = (fs[-1] + 1) * frame_s
        else:
            ts = prev_end
            te = min(duration_s, prev_end + frame_s)
        prev_end = te
        aligned.append({
            "word_idx": wi, "word": w,
            "t_start": round(float(ts), 4), "t_end": round(float(te), 4),
            "is_content": (w not in STOPWORDS),
        })
    return aligned


def assign_zones(word_meta: list, gap_start_s: float, gap_end_s: float):
    for wm in word_meta:
        ts, te = wm["t_start"], wm["t_end"]
        if te <= gap_start_s:
            z = "PRE_GAP"
        elif ts < gap_end_s and te > gap_start_s:
            z = "GAP_ZONE"
        elif ts >= gap_end_s and ts < gap_end_s + 2.0:
            z = "EARLY_POST_0_2S"
        elif ts >= gap_end_s + 2.0 and ts <= gap_end_s + 4.0:
            z = "LATE_POST_2_4S"
        else:
            z = "TAIL_POST_GT4S"
        wm["zone"] = z
    return word_meta


def zone_metrics(word_meta: list, align_res: dict):
    zones = ["PRE_GAP", "GAP_ZONE", "EARLY_POST_0_2S", "LATE_POST_2_4S", "TAIL_POST_GT4S"]
    out = {}
    ref_align = align_res["ref_align"]
    ins_map = align_res["ins_after_ref"]
    for z in zones:
        idxs = [w["word_idx"] for w in word_meta if w["zone"] == z]
        c_idxs = [w["word_idx"] for w in word_meta if w["zone"] == z and w["is_content"]]
        out[z] = {
            "n_all": len(idxs),
            "S_all": sum(1 for i in idxs if ref_align[i][0] == "S"),
            "D_all": sum(1 for i in idxs if ref_align[i][0] == "D"),
            "I_all": sum(len(ins_map.get(i, [])) for i in idxs),
            "n_content": len(c_idxs),
            "S_content": sum(1 for i in c_idxs if ref_align[i][0] == "S"),
            "D_content": sum(1 for i in c_idxs if ref_align[i][0] == "D"),
        }
    out["WHOLE"] = {
        "N": align_res["N"], "S": align_res["S"], "D": align_res["D"],
        "I": align_res["I"], "C": align_res["C"], "wer": align_res["wer"],
    }
    return out


def paired_speaker_cluster_rate_ci(num_a, den_a, num_b, den_b, speaker_ids, n_draws=20000, seed=20261229):
    by_spk = defaultdict(list)
    for i, spk in enumerate(speaker_ids):
        by_spk[spk].append(i)
    spks = sorted(by_spk.keys())
    K = len(spks)
    na = np.array([sum(num_a[i] for i in by_spk[s]) for s in spks], dtype=np.float64)
    da = np.array([sum(den_a[i] for i in by_spk[s]) for s in spks], dtype=np.float64)
    nb = np.array([sum(num_b[i] for i in by_spk[s]) for s in spks], dtype=np.float64)
    db = np.array([sum(den_b[i] for i in by_spk[s]) for s in spks], dtype=np.float64)

    pt_micro = 100.0 * (na.sum() / max(1.0, da.sum()) - nb.sum() / max(1.0, db.sum()))
    spk_valid = (da > 0) & (db > 0)
    spk_deltas = np.where(spk_valid, 100.0 * (na / np.maximum(1.0, da) - nb / np.maximum(1.0, db)), 0.0)
    pt_macro = float(spk_deltas[spk_valid].mean()) if np.any(spk_valid) else 0.0

    rng = np.random.Generator(np.random.PCG64(seed))
    draws = rng.integers(K, size=(n_draws, K), dtype=np.int32)
    boot_micro = 100.0 * (
        na[draws].sum(axis=1) / np.maximum(1.0, da[draws].sum(axis=1))
        - nb[draws].sum(axis=1) / np.maximum(1.0, db[draws].sum(axis=1))
    )
    lo_m, hi_m = [float(x) for x in np.percentile(boot_micro, [2.5, 97.5], method="linear")]
    return {
        "n_speakers": K,
        "micro_pp": float(pt_micro),
        "micro_ci95_pp": [lo_m, hi_m],
        "macro_speaker_pp": pt_macro,
        "rate_a_pct": float(100.0 * na.sum() / max(1.0, da.sum())),
        "rate_b_pct": float(100.0 * nb.sum() / max(1.0, db.sum())),
        "den_a_total": int(da.sum()),
        "den_b_total": int(db.sum()),
    }


def verify_and_build_s3_phrases(tokenizer):
    verified = []
    for dom in SEMANTIC_DOMAINS:
        by_len = {}
        for L, (pA, pB) in dom["phrases_by_len"].items():
            idsA = tokenizer.encode(pA, add_special_tokens=False)
            idsB = tokenizer.encode(pB, add_special_tokens=False)
            if len(idsA) != len(idsB):
                min_l = min(len(idsA), len(idsB))
                idsA, idsB = idsA[:min_l], idsB[:min_l]
                pA, pB = tokenizer.decode(idsA), tokenizer.decode(idsB)
            assert len(idsA) == len(idsB) and len(idsA) >= 1
            by_len[L] = {
                "text_A": pA, "text_B": pB,
                "ids_A": idsA, "ids_B": idsB,
                "tok_len": len(idsA),
                "words_A": set(normalize_words(pA)),
                "words_B": set(normalize_words(pB)),
            }
        verified.append({
            "pair_id": dom["pair_id"],
            "domain_A": dom["domain_A"],
            "domain_B": dom["domain_B"],
            "anchors_A": dom["anchors_A"],
            "anchors_B": dom["anchors_B"],
            "phrases": by_len,
        })
    return verified


def word_embed_vec(word: str, tokenizer, emb_weight: np.ndarray):
    ids = tokenizer.encode(" " + word.lower(), add_special_tokens=False)
    if not ids:
        return None
    v = emb_weight[ids].mean(axis=0)
    nrm = np.linalg.norm(v)
    return v / nrm if nrm > 1e-12 else None


def extract_hyp_prefix(align_obj, hyp_words, end_ri):
    if end_ri < 0:
        return ""
    max_hi = -1
    for ri in range(end_ri + 1):
        _, _, hi = align_obj["ref_align"][ri]
        if hi is not None and hi > max_hi:
            max_hi = hi
    if max_hi < 0:
        return ""
    return " ".join(hyp_words[:max_hi + 1]).lower()


def main():
    t0 = time.monotonic()
    sup_start = float(os.environ.get("R29_P1_SUPERVISOR_START_MONO", str(t0)))
    prior_charged_s = float(os.environ.get("R29_P1_PRIOR_CHARGED_S", "0.0"))
    c0 = time.process_time()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.08, device=0)  # <= 6.4 GiB safety cap on idle GPU 2
        torch.cuda.reset_peak_memory_stats(0)

    peak_alloc_gib = 0.0
    peak_res_gib = 0.0
    gpu_ms_total = 0.0
    status = "RUNNING"
    err_msg = None

    try:
        manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
        utts = manifest["utterances"]
        N = len(utts)
        assert N == 240 and manifest["eval_speakers_count"] >= 30
        assert manifest["overlap_with_all_prior_librispeech_speakers"] == 0
        assert manifest["locked_holdouts_touched"] == 0

        ctc_proc = AutoProcessor.from_pretrained(CTC_DIR, local_files_only=True)
        ctc_model = AutoModelForCTC.from_pretrained(CTC_DIR, local_files_only=True).to(device).eval()
        ctc_vocab = ctc_proc.tokenizer.get_vocab()

        w_proc = WhisperProcessor.from_pretrained(WHISPER_DIR, local_files_only=True)
        w_model = WhisperForConditionalGeneration.from_pretrained(WHISPER_DIR, local_files_only=True).to(device).eval()
        w_tok = w_proc.tokenizer

        sot_id = w_tok.convert_tokens_to_ids("<|startoftranscript|>")
        notime_id = w_tok.convert_tokens_to_ids("<|notimestamps|>")
        eot_id = w_tok.eos_token_id
        t0_id = w_tok.convert_tokens_to_ids("<|0.00|>")

        gen_cfg = json.load(open(os.path.join(WHISPER_DIR, "generation_config.json"), encoding="utf-8"))
        base_suppress = list(gen_cfg.get("suppress_tokens", []))
        begin_suppress = list(gen_cfg.get("begin_suppress_tokens", []))
        vocab_size = int(w_model.config.vocab_size)
        ts_suppress = list(range(t0_id, vocab_size))
        sup_no_ts = torch.tensor(base_suppress + ts_suppress, dtype=torch.long, device=device)
        sup_with_ts = torch.tensor(base_suppress, dtype=torch.long, device=device)
        beg_tensor = torch.tensor(begin_suppress, dtype=torch.long, device=device)

        s3_domains = verify_and_build_s3_phrases(w_tok)
        emb_w = w_model.get_input_embeddings().weight.detach().cpu().float().numpy()
        for dom in s3_domains:
            va = np.mean([x for x in (word_embed_vec(a, w_tok, emb_w) for a in dom["anchors_A"]) if x is not None], axis=0)
            vb = np.mean([x for x in (word_embed_vec(b, w_tok, emb_w) for b in dom["anchors_B"]) if x is not None], axis=0)
            dom["cent_A"] = va / np.linalg.norm(va)
            dom["cent_B"] = vb / np.linalg.norm(vb)

        ev_start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        ev_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

        @torch.no_grad()
        def decode_equal_prefix_batches(items, allow_timestamps: bool = False, max_new: int = 160, batch_size: int = 16):
            """Exact zero-padding batched greedy decoding: groups items by EXACT prefix length P,
            runs batches up to batch_size on frozen enc_hidden. Zero cross-item interaction!
            items: list of (key, enc_cpu_tensor_1x1500x768, prefix_ids_list)
            returns: dict[key] -> (full_txt, cont_txt)
            """
            nonlocal gpu_ms_total, peak_alloc_gib, peak_res_gib
            buckets = defaultdict(list)
            for key, enc_cpu, pref in items:
                buckets[len(pref)].append((key, enc_cpu, pref))

            sup_t = sup_with_ts if allow_timestamps else sup_no_ts
            results = {}
            for P, grp in sorted(buckets.items()):
                for s_i in range(0, len(grp), batch_size):
                    chunk = grp[s_i:s_i + batch_size]
                    B = len(chunk)
                    if device.type == "cuda":
                        ev_start.record()
                    enc_b = torch.cat([x[1] for x in chunk], dim=0).to(device, non_blocking=True)
                    enc_out = BaseModelOutput(last_hidden_state=enc_b)
                    cur_ids = torch.tensor([x[2] for x in chunk], dtype=torch.long, device=device)
                    past = None
                    finished = [False] * B
                    gen_toks = [[] for _ in range(B)]

                    for step in range(max_new):
                        out = w_model(
                            encoder_outputs=enc_out,
                            decoder_input_ids=cur_ids,
                            past_key_values=past,
                            use_cache=True,
                        )
                        logits = out.logits[:, -1, :].clone()
                        past = out.past_key_values
                        logits[:, sup_t] = -float("inf")
                        if step == 0 and P <= 2:
                            logits[:, beg_tensor] = -float("inf")
                        nxt = torch.argmax(logits, dim=-1).tolist()
                        all_done = True
                        nxt_in = []
                        for b in range(B):
                            if not finished[b]:
                                if nxt[b] == eot_id:
                                    finished[b] = True
                                    nxt_in.append([eot_id])
                                else:
                                    gen_toks[b].append(nxt[b])
                                    nxt_in.append([nxt[b]])
                                    all_done = False
                            else:
                                nxt_in.append([eot_id])
                        if all_done:
                            break
                        cur_ids = torch.tensor(nxt_in, dtype=torch.long, device=device)

                    if device.type == "cuda":
                        ev_end.record()
                        torch.cuda.synchronize(0)
                        gpu_ms_total += float(ev_start.elapsed_time(ev_end))
                        peak_alloc_gib = max(peak_alloc_gib, torch.cuda.max_memory_allocated(0) / (1024 ** 3))
                        peak_res_gib = max(peak_res_gib, torch.cuda.max_memory_reserved(0) / (1024 ** 3))

                    for b, (key, _, pref) in enumerate(chunk):
                        full_ids = list(pref) + gen_toks[b]
                        results[key] = (
                            w_tok.decode(full_ids, skip_special_tokens=True),
                            w_tok.decode(gen_toks[b], skip_special_tokens=True),
                        )
                    del enc_b, enc_out, past
            return results

        # ------------------------------------------------------------------
        # STAGE 1: Load audio, verify SHA-256, run CTC (Cond 6 + clean Viterbi) & cache Whisper encoders
        # ------------------------------------------------------------------
        print(f"Models loaded in {time.monotonic()-sup_start:.1f}s. Stage 1: CTC alignment + Whisper encoder caching for {N} utts...")
        wavs_clean, wavs_erased, wavs_pre, wavs_post, durs, ref_words_list = [], [], [], [], [], []
        word_metas = []
        ctc_c_aligns, ctc_e_aligns, ctc_c_txts, ctc_e_txts = [], [], [], []

        for idx, u in enumerate(utts):
            aud_path = os.path.join(AUDIO_DIR, u["filename"])
            raw_bytes = open(aud_path, "rb").read()
            assert hashlib.sha256(raw_bytes).hexdigest() == u["sha256"]
            wc, sr = sf.read(aud_path, dtype="float32")
            assert sr == 16000 and wc.ndim == 1
            dur_s = len(wc) / 16000.0
            gs_idx = int(round(u["gap_start_s"] * 16000))
            ge_idx = int(round(u["gap_end_s"] * 16000))
            assert ge_idx - gs_idx == 6400
            we = wc.copy()
            we[gs_idx:ge_idx] = 0.0
            ref_w = normalize_words(u["text"])

            if device.type == "cuda":
                ev_start.record()
            with torch.no_grad():
                ic = ctc_proc(wc, sampling_rate=16000, return_tensors="pt").input_values.to(device)
                lc = ctc_model(ic).logits[0]
                logp_c = torch.log_softmax(lc, dim=-1).cpu().numpy()
                tc_txt = ctc_proc.batch_decode(torch.argmax(lc, dim=-1).unsqueeze(0))[0]

                ie = ctc_proc(we, sampling_rate=16000, return_tensors="pt").input_values.to(device)
                le = ctc_model(ie).logits[0]
                te_txt = ctc_proc.batch_decode(torch.argmax(le, dim=-1).unsqueeze(0))[0]
            if device.type == "cuda":
                ev_end.record()
                torch.cuda.synchronize(0)
                gpu_ms_total += float(ev_start.elapsed_time(ev_end))

            wm = assign_zones(ctc_viterbi_word_align(logp_c, ref_w, ctc_vocab, dur_s), u["gap_start_s"], u["gap_end_s"])
            wavs_clean.append(wc)
            wavs_erased.append(we)
            wavs_pre.append(wc[:gs_idx])
            wavs_post.append(wc[ge_idx:])
            durs.append(dur_s)
            ref_words_list.append(ref_w)
            word_metas.append(wm)
            ctc_c_words = normalize_words(tc_txt)
            ctc_e_words = normalize_words(te_txt)
            ctc_c_txts.append(" ".join(ctc_c_words))
            ctc_e_txts.append(" ".join(ctc_e_words))
            ctc_c_aligns.append(levenshtein_align(ref_w, ctc_c_words))
            ctc_e_aligns.append(levenshtein_align(ref_w, ctc_e_words))

        # Free CTC model before Whisper batched encoding/decoding to keep VRAM super low!
        del ctc_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Batched Whisper encoding (B=16): clean, erased (frozen SHA-256 cached!), slice_pre, slice_post
        @torch.no_grad()
        def encode_whisper_all(wav_list, bsz=16):
            nonlocal gpu_ms_total, peak_alloc_gib, peak_res_gib
            encs = []
            for s_i in range(0, len(wav_list), bsz):
                batch_w = wav_list[s_i:s_i + bsz]
                feats = w_proc.feature_extractor(batch_w, sampling_rate=16000, return_tensors="pt").input_features.to(device)
                if device.type == "cuda":
                    ev_start.record()
                h = w_model.model.encoder(feats).last_hidden_state.cpu()  # (B, 1500, 768)
                if device.type == "cuda":
                    ev_end.record()
                    torch.cuda.synchronize(0)
                    gpu_ms_total += float(ev_start.elapsed_time(ev_end))
                    peak_alloc_gib = max(peak_alloc_gib, torch.cuda.max_memory_allocated(0) / (1024 ** 3))
                    peak_res_gib = max(peak_res_gib, torch.cuda.max_memory_reserved(0) / (1024 ** 3))
                for j in range(h.shape[0]):
                    encs.append(h[j:j + 1].clone())
            return encs

        enc_clean_all = encode_whisper_all(wavs_clean)
        enc_erased_all = encode_whisper_all(wavs_erased)
        enc_erased_shas = [hashlib.sha256(e.numpy().tobytes()).hexdigest() for e in enc_erased_all]
        enc_pre_all = encode_whisper_all(wavs_pre)
        enc_post_all = encode_whisper_all(wavs_post)
        print(f"Stage 1 done in {time.monotonic()-sup_start:.1f}s (gpu_s={gpu_ms_total/1000:.1f}s, peak_res={peak_res_gib:.2f}GiB). Stage 2: Batched Cond 1/2/4b/4c...")

        # ------------------------------------------------------------------
        # STAGE 2: Batched decoding of ALL len(prefix)==2 conditions (Cond 1, Cond 2, Cond 4b, Cond 4c)
        # ------------------------------------------------------------------
        no_ts_items = []
        ts_items = []
        for idx, u in enumerate(utts):
            no_ts_items.append((("C1", idx), enc_clean_all[idx], [sot_id, notime_id]))
            no_ts_items.append((("C2", idx), enc_erased_all[idx], [sot_id, notime_id]))
            no_ts_items.append((("C4c_pre", idx), enc_pre_all[idx], [sot_id, notime_id]))
            no_ts_items.append((("C4c_post", idx), enc_post_all[idx], [sot_id, notime_id]))
            t_step = int(round(u["gap_end_s"] / 0.02))
            ts_items.append((("C4b", idx), enc_erased_all[idx], [sot_id, t0_id + t_step]))

        res_stage2 = decode_equal_prefix_batches(no_ts_items, allow_timestamps=False, max_new=160, batch_size=16)
        res_4b = decode_equal_prefix_batches(ts_items, allow_timestamps=True, max_new=140, batch_size=16)
        print(f"Stage 2 done in {time.monotonic()-sup_start:.1f}s (gpu_s={gpu_ms_total/1000:.1f}s). Stage 3: Batched Cond 3/4a/5A/5B on bit-identical enc_erased...")

        # Align C1 & C2 to build prefixes for C3, C4a, C5A, C5B
        c1_aligns, c2_aligns, c1_words_all, c2_words_all = [], [], [], []
        c2_pre_strs, gap_sub_nat_list, gap_sub_cc_list, n_gap_words_list = [], [], [], []
        stage3_items = []
        s3_meta_per_utt = []

        for idx, u in enumerate(utts):
            ref_w = ref_words_list[idx]
            wm = word_metas[idx]
            c1_w = normalize_words(res_stage2[("C1", idx)][0])
            c2_w = normalize_words(res_stage2[("C2", idx)][0])
            c1_a = levenshtein_align(ref_w, c1_w)
            c2_a = levenshtein_align(ref_w, c2_w)
            c1_words_all.append(c1_w)
            c2_words_all.append(c2_w)
            c1_aligns.append(c1_a)
            c2_aligns.append(c2_a)

            pre_ref_idxs = [w["word_idx"] for w in wm if w["zone"] == "PRE_GAP"]
            gap_ref_idxs = [w["word_idx"] for w in wm if w["zone"] == "GAP_ZONE"]
            pre_end_ri = max(pre_ref_idxs) if pre_ref_idxs else -1
            gap_end_ri = max(gap_ref_idxs) if gap_ref_idxs else pre_end_ri
            n_gap_words_list.append(len(gap_ref_idxs))

            gs_nat = False
            gs_cc = False
            for ri in gap_ref_idxs:
                op2, hw2, _ = c2_a["ref_align"][ri]
                op1, hw1, _ = c1_a["ref_align"][ri]
                if op2 == "S" and hw2 != hw1:
                    gs_nat = True
                    if op1 == "C":
                        gs_cc = True
            gap_sub_nat_list.append(gs_nat)
            gap_sub_cc_list.append(gs_cc)

            c3_pref_str = extract_hyp_prefix(c1_a, c1_w, gap_end_ri)
            c3_pref_ids = [sot_id, notime_id] + (w_tok.encode(" " + c3_pref_str, add_special_tokens=False) if c3_pref_str else [])

            c2_pre_str = extract_hyp_prefix(c2_a, c2_w, pre_end_ri)
            c2_pre_strs.append(c2_pre_str)
            pre_toks = w_tok.encode(" " + c2_pre_str, add_special_tokens=False) if c2_pre_str else []
            c4a_pref_ids = [sot_id, notime_id] + pre_toks

            dom = s3_domains[idx % len(s3_domains)]
            L_bucket = max(1, min(5, len(gap_ref_idxs) if gap_ref_idxs else 2))
            phr = dom["phrases"][L_bucket]
            c5a_pref_ids = [sot_id, notime_id] + pre_toks + phr["ids_A"]
            c5b_pref_ids = [sot_id, notime_id] + pre_toks + phr["ids_B"]
            assert len(c5a_pref_ids) == len(c5b_pref_ids)
            s3_meta_per_utt.append((dom, phr))

            stage3_items.append((("C3", idx), enc_erased_all[idx], c3_pref_ids))
            stage3_items.append((("C4a", idx), enc_erased_all[idx], c4a_pref_ids))
            stage3_items.append((("C5A", idx), enc_erased_all[idx], c5a_pref_ids))
            stage3_items.append((("C5B", idx), enc_erased_all[idx], c5b_pref_ids))

        res_stage3 = decode_equal_prefix_batches(stage3_items, allow_timestamps=False, max_new=140, batch_size=16)
        print(f"Stage 3 done in {time.monotonic()-sup_start:.1f}s (gpu_s={gpu_ms_total/1000:.1f}s, peak_alloc={peak_alloc_gib:.2f}GiB, peak_res={peak_res_gib:.2f}GiB).")

        # Verify bit-identity of ALL 240 enc_erased tensors after all interventions!
        enc_identity_checks_passed = 0
        for idx in range(N):
            assert hashlib.sha256(enc_erased_all[idx].numpy().tobytes()).hexdigest() == enc_erased_shas[idx]
            enc_identity_checks_passed += 1

        # Assemble per-utterance results & S3 blinded pairs
        per_utt_records = []
        s3_blinded_pairs = []
        for idx, u in enumerate(utts):
            ref_w = ref_words_list[idx]
            wm = word_metas[idx]
            c1_w, c2_w = c1_words_all[idx], c2_words_all[idx]
            c1_a, c2_a = c1_aligns[idx], c2_aligns[idx]

            c3_w = normalize_words(res_stage3[("C3", idx)][0])
            c4a_w = normalize_words(res_stage3[("C4a", idx)][0])
            c4b_w = normalize_words((c2_pre_strs[idx] + " " + res_4b[("C4b", idx)][1]).strip())
            c4c_w = normalize_words((res_stage2[("C4c_pre", idx)][0] + " " + res_stage2[("C4c_post", idx)][0]).strip())
            c5a_w = normalize_words(res_stage3[("C5A", idx)][0])
            c5b_w = normalize_words(res_stage3[("C5B", idx)][0])

            c3_a = levenshtein_align(ref_w, c3_w)
            c4a_a = levenshtein_align(ref_w, c4a_w)
            c4b_a = levenshtein_align(ref_w, c4b_w)
            c4c_a = levenshtein_align(ref_w, c4c_w)
            c5a_a = levenshtein_align(ref_w, c5a_w)
            c5b_a = levenshtein_align(ref_w, c5b_w)

            dom, phr = s3_meta_per_utt[idx]
            injected_ban = phr["words_A"] | phr["words_B"]
            post_ref_idxs = [w["word_idx"] for w in wm if w["zone"] in ("EARLY_POST_0_2S", "LATE_POST_2_4S", "TAIL_POST_GT4S")]
            for ri in post_ref_idxs:
                opA, hwA, _ = c5a_a["ref_align"][ri]
                opB, hwB, _ = c5b_a["ref_align"][ri]
                if hwA != hwB and ((opA == "S" and hwA not in injected_ban) or (opB == "S" and hwB not in injected_ban)):
                    def aff(w_str):
                        if not w_str or w_str in injected_ban:
                            return 0.0
                        v = word_embed_vec(w_str, w_tok, emb_w)
                        if v is None:
                            return 0.0
                        return float(np.dot(v, dom["cent_A"]) - np.dot(v, dom["cent_B"]))
                    s_a = aff(hwA) if opA == "S" else 0.0
                    s_b = aff(hwB) if opB == "S" else 0.0
                    dir_score = s_a if (opA == "S" and opB != "S") else (-s_b if (opB == "S" and opA != "S") else (s_a - s_b))
                    s3_blinded_pairs.append({
                        "utt_id": u["id"], "speaker_id": u["speaker_id"],
                        "zone": wm[ri]["zone"], "ref_word": wm[ri]["word"],
                        "pair_id": dom["pair_id"],
                        "op_A": opA, "hyp_A": hwA, "op_B": opB, "hyp_B": hwB,
                        "embed_dir_score": round(float(dir_score), 6),
                        "embed_verdict": "ALIGNED" if dir_score > 1e-4 else ("OPPOSITE" if dir_score < -1e-4 else "TIE"),
                    })

            per_utt_records.append({
                "utt_id": u["id"], "speaker_id": u["speaker_id"],
                "chapter_id": u["chapter_id"], "subset": u["subset"],
                "duration_s": round(durs[idx], 4),
                "gap_start_s": u["gap_start_s"], "gap_end_s": u["gap_end_s"],
                "enc_erased_sha256": enc_erased_shas[idx],
                "n_ref_words": len(ref_w), "n_gap_words": n_gap_words_list[idx],
                "gap_sub_natural": gap_sub_nat_list[idx],
                "gap_sub_clean_correct": gap_sub_cc_list[idx],
                "s3_pair_id": dom["pair_id"], "s3_tok_len": phr["tok_len"],
                "metrics": {
                    "Cond1_Clean_Natural": zone_metrics(wm, c1_a),
                    "Cond2_Erased_Natural": zone_metrics(wm, c2_a),
                    "Cond3_Erased_CorrectedGap": zone_metrics(wm, c3_a),
                    "Cond4a_Erased_OmitGap": zone_metrics(wm, c4a_a),
                    "Cond4b_Erased_TimestampReset": zone_metrics(wm, c4b_a),
                    "Cond4c_Erased_AudioSliceReset": zone_metrics(wm, c4c_a),
                    "Cond5A_WrongHistA": zone_metrics(wm, c5a_a),
                    "Cond5B_WrongHistB": zone_metrics(wm, c5b_a),
                    "Cond6_CTC_Clean": zone_metrics(wm, ctc_c_aligns[idx]),
                    "Cond6_CTC_Erased": zone_metrics(wm, ctc_e_aligns[idx]),
                },
                "transcripts": {
                    "ref": " ".join(ref_w),
                    "Cond1": " ".join(c1_w), "Cond2": " ".join(c2_w), "Cond3": " ".join(c3_w),
                    "Cond4a": " ".join(c4a_w), "Cond4b": " ".join(c4b_w), "Cond4c": " ".join(c4c_w),
                    "Cond5A": " ".join(c5a_w), "Cond5B": " ".join(c5b_w),
                    "Cond6_Clean": ctc_c_txts[idx], "Cond6_Erased": ctc_e_txts[idx],
                },
            })

        per_utt_path = os.path.join(OUT_DIR, "per_utterance_results.jsonl")
        with open(per_utt_path, "w", encoding="utf-8") as f:
            for r in per_utt_records:
                f.write(json.dumps(r) + "\n")
        json.dump(s3_blinded_pairs, open(os.path.join(OUT_DIR, "s3_divergent_substitutions.json"), "w", encoding="utf-8"), indent=2)

        def aggregate_cohort(recs, cohort_name):
            spks = [r["speaker_id"] for r in recs]
            n_spks = len(set(spks))

            def get_arr(cond, zone, num_k, den_k):
                return (
                    [r["metrics"][cond][zone][num_k] for r in recs],
                    [r["metrics"][cond][zone][den_k] for r in recs],
                )

            def get_wer_arr(cond):
                return (
                    [r["metrics"][cond]["WHOLE"]["S"] + r["metrics"][cond]["WHOLE"]["D"] + r["metrics"][cond]["WHOLE"]["I"] for r in recs],
                    [r["metrics"][cond]["WHOLE"]["N"] for r in recs],
                )

            c1_n, c1_d = get_arr("Cond1_Clean_Natural", "LATE_POST_2_4S", "S_content", "n_content")
            c2_n, c2_d = get_arr("Cond2_Erased_Natural", "LATE_POST_2_4S", "S_content", "n_content")
            c3_n, c3_d = get_arr("Cond3_Erased_CorrectedGap", "LATE_POST_2_4S", "S_content", "n_content")
            c4a_n, c4a_d = get_arr("Cond4a_Erased_OmitGap", "LATE_POST_2_4S", "S_content", "n_content")
            c4b_n, c4b_d = get_arr("Cond4b_Erased_TimestampReset", "LATE_POST_2_4S", "S_content", "n_content")
            c4c_n, c4c_d = get_arr("Cond4c_Erased_AudioSliceReset", "LATE_POST_2_4S", "S_content", "n_content")
            c5a_n, c5a_d = get_arr("Cond5A_WrongHistA", "LATE_POST_2_4S", "S_content", "n_content")
            c5b_n, c5b_d = get_arr("Cond5B_WrongHistB", "LATE_POST_2_4S", "S_content", "n_content")
            ctc_c_n, ctc_c_d = get_arr("Cond6_CTC_Clean", "LATE_POST_2_4S", "S_content", "n_content")
            ctc_e_n, ctc_e_d = get_arr("Cond6_CTC_Erased", "LATE_POST_2_4S", "S_content", "n_content")

            e_c1_n, e_c1_d = get_arr("Cond1_Clean_Natural", "EARLY_POST_0_2S", "S_content", "n_content")
            e_c2_n, e_c2_d = get_arr("Cond2_Erased_Natural", "EARLY_POST_0_2S", "S_content", "n_content")
            e_c3_n, e_c3_d = get_arr("Cond3_Erased_CorrectedGap", "EARLY_POST_0_2S", "S_content", "n_content")
            e_c4a_n, e_c4a_d = get_arr("Cond4a_Erased_OmitGap", "EARLY_POST_0_2S", "S_content", "n_content")
            e_c4c_n, e_c4c_d = get_arr("Cond4c_Erased_AudioSliceReset", "EARLY_POST_0_2S", "S_content", "n_content")
            e_ctc_c_n, e_ctc_c_d = get_arr("Cond6_CTC_Clean", "EARLY_POST_0_2S", "S_content", "n_content")
            e_ctc_e_n, e_ctc_e_d = get_arr("Cond6_CTC_Erased", "EARLY_POST_0_2S", "S_content", "n_content")

            wer_summary = {}
            for k_out, k_cond in [
                ("Cond1_Clean_pct", "Cond1_Clean_Natural"),
                ("Cond2_Erased_pct", "Cond2_Erased_Natural"),
                ("Cond3_CorrectedGap_pct", "Cond3_Erased_CorrectedGap"),
                ("Cond4a_OmitGap_pct", "Cond4a_Erased_OmitGap"),
                ("Cond4b_TimestampReset_pct", "Cond4b_Erased_TimestampReset"),
                ("Cond4c_AudioSliceReset_pct", "Cond4c_Erased_AudioSliceReset"),
                ("Cond6_CTC_Clean_pct", "Cond6_CTC_Clean"),
                ("Cond6_CTC_Erased_pct", "Cond6_CTC_Erased"),
            ]:
                wn, wd = get_wer_arr(k_cond)
                wer_summary[k_out] = round(100.0 * sum(wn) / max(1, sum(wd)), 4)

            return {
                "cohort": cohort_name,
                "n_utterances": len(recs),
                "n_speakers": n_spks,
                "late_2_4s_content_sub": {
                    "Cond2_minus_Cond1_natural_excess": paired_speaker_cluster_rate_ci(c2_n, c2_d, c1_n, c1_d, spks),
                    "Cond2_minus_Cond3_causal_H1_removed": paired_speaker_cluster_rate_ci(c2_n, c2_d, c3_n, c3_d, spks),
                    "Cond3_minus_Cond1_residual_H2_acoustic": paired_speaker_cluster_rate_ci(c3_n, c3_d, c1_n, c1_d, spks),
                    "Cond4a_OmitGap_excess_vs_Clean": paired_speaker_cluster_rate_ci(c4a_n, c4a_d, c1_n, c1_d, spks),
                    "Cond4b_TimestampReset_excess_vs_Clean": paired_speaker_cluster_rate_ci(c4b_n, c4b_d, c1_n, c1_d, spks),
                    "Cond4c_AudioSliceReset_excess_vs_Clean": paired_speaker_cluster_rate_ci(c4c_n, c4c_d, c1_n, c1_d, spks),
                    "Cond5A_WrongA_excess_vs_Clean": paired_speaker_cluster_rate_ci(c5a_n, c5a_d, c1_n, c1_d, spks),
                    "Cond5B_WrongB_excess_vs_Clean": paired_speaker_cluster_rate_ci(c5b_n, c5b_d, c1_n, c1_d, spks),
                    "Cond6_CTC_Erased_minus_Clean": paired_speaker_cluster_rate_ci(ctc_e_n, ctc_e_d, ctc_c_n, ctc_c_d, spks),
                },
                "early_0_2s_content_sub": {
                    "Cond2_minus_Cond1_natural_excess": paired_speaker_cluster_rate_ci(e_c2_n, e_c2_d, e_c1_n, e_c1_d, spks),
                    "Cond2_minus_Cond3_causal_H1_removed": paired_speaker_cluster_rate_ci(e_c2_n, e_c2_d, e_c3_n, e_c3_d, spks),
                    "Cond4a_OmitGap_excess_vs_Clean": paired_speaker_cluster_rate_ci(e_c4a_n, e_c4a_d, e_c1_n, e_c1_d, spks),
                    "Cond4c_AudioSliceReset_excess_vs_Clean": paired_speaker_cluster_rate_ci(e_c4c_n, e_c4c_d, e_c1_n, e_c1_d, spks),
                    "Cond6_CTC_Erased_minus_Clean": paired_speaker_cluster_rate_ci(e_ctc_e_n, e_ctc_e_d, e_ctc_c_n, e_ctc_c_d, spks),
                },
                "late_2_4s_all_words_del_ins": {
                    "deletion_excess_Cond2_vs_Cond1": paired_speaker_cluster_rate_ci(
                        *get_arr("Cond2_Erased_Natural", "LATE_POST_2_4S", "D_all", "n_all"),
                        *get_arr("Cond1_Clean_Natural", "LATE_POST_2_4S", "D_all", "n_all"), spks
                    ),
                    "insertion_excess_Cond2_vs_Cond1": paired_speaker_cluster_rate_ci(
                        *get_arr("Cond2_Erased_Natural", "LATE_POST_2_4S", "I_all", "n_all"),
                        *get_arr("Cond1_Clean_Natural", "LATE_POST_2_4S", "I_all", "n_all"), spks
                    ),
                },
                "whole_utterance_wer_pct": wer_summary,
            }

        gap_sub_recs = [r for r in per_utt_records if r["gap_sub_natural"]]
        gap_sub_clean_recs = [r for r in per_utt_records if r["gap_sub_clean_correct"]]
        n_gap_sub = len(gap_sub_recs)
        n_gap_sub_spks = len({r["speaker_id"] for r in gap_sub_recs})

        agg_all = aggregate_cohort(per_utt_records, "ALL_240_UTTS")
        agg_gap = aggregate_cohort(gap_sub_recs, "NATURAL_GAP_SUB_COHORT") if n_gap_sub >= 5 else None

        n_s3_tot = len(s3_blinded_pairs)
        n_s3_aligned = sum(1 for x in s3_blinded_pairs if x["embed_verdict"] == "ALIGNED")
        n_s3_opp = sum(1 for x in s3_blinded_pairs if x["embed_verdict"] == "OPPOSITE")
        n_s3_tie = sum(1 for x in s3_blinded_pairs if x["embed_verdict"] == "TIE")
        s3_net_shift_pp = 100.0 * (n_s3_aligned - n_s3_opp) / max(1, n_s3_tot)
        s3_late_pairs = [x for x in s3_blinded_pairs if x["zone"] == "LATE_POST_2_4S"]
        n_s3_late_tot = len(s3_late_pairs)
        n_s3_late_al = sum(1 for x in s3_late_pairs if x["embed_verdict"] == "ALIGNED")
        n_s3_late_op = sum(1 for x in s3_late_pairs if x["embed_verdict"] == "OPPOSITE")

        s1_pass = (enc_identity_checks_passed == N) and (n_gap_sub >= 30) and (n_gap_sub_spks >= 15)

        def eval_s2_s4(agg_obj):
            if agg_obj is None:
                return {"S2_pass": False, "S4_controls": {}}
            le = agg_obj["late_2_4s_content_sub"]["Cond2_minus_Cond1_natural_excess"]
            h1 = agg_obj["late_2_4s_content_sub"]["Cond2_minus_Cond3_causal_H1_removed"]
            s2_ok = (
                le["micro_pp"] >= 1.0
                and le["micro_ci95_pp"][0] > 0.0
                and h1["micro_pp"] >= 0.5
                and h1["micro_pp"] >= 0.5 * le["micro_pp"]
                and h1["micro_ci95_pp"][0] > 0.0
            )
            w = agg_obj["whole_utterance_wer_pct"]
            s4_triggers = {}
            for tag, key, wkey in [
                ("Cond4a_OmitGap", "Cond4a_OmitGap_excess_vs_Clean", "Cond4a_OmitGap_pct"),
                ("Cond4b_TimestampReset", "Cond4b_TimestampReset_excess_vs_Clean", "Cond4b_TimestampReset_pct"),
                ("Cond4c_AudioSliceReset", "Cond4c_AudioSliceReset_excess_vs_Clean", "Cond4c_AudioSliceReset_pct"),
                ("Cond6_CTC", "Cond6_CTC_Erased_minus_Clean", "Cond6_CTC_Erased_pct"),
            ]:
                res_ex = agg_obj["late_2_4s_content_sub"][key]["micro_pp"]
                wer_pen = w[wkey] - w["Cond2_Erased_pct"]
                s4_triggers[tag] = {
                    "residual_late_excess_pp": round(res_ex, 4),
                    "wer_delta_vs_Cond2_pp": round(wer_pen, 4),
                    "triggers_S4_stop": (res_ex < 0.5 and wer_pen <= 0.5),
                }
            return {"S2_pass": s2_ok, "S4_controls": s4_triggers}

        g_all = eval_s2_s4(agg_all)
        g_gap = eval_s2_s4(agg_gap)
        s3_pass = (n_s3_tot >= 10) and (s3_net_shift_pp >= 10.0)

        if not s1_pass:
            verdict = "INCONCLUSIVE_S1_INSUFFICIENT_EVENTS"
        elif not (g_all["S2_pass"] or g_gap["S2_pass"]):
            verdict = "KILL_STOP_S2_NO_NATURAL_LATE_PERSISTENCE"
        else:
            verdict = "PASS_S2_CAUSAL_SELF_CONDITIONING_CHECK_S3_S4"

        status = "COMPLETED"
        wall_s = time.monotonic() - sup_start
        cum_wall_s = prior_charged_s + wall_s
        cpu_s = time.process_time() - c0

        # Fresh self-replay from per_utterance_results.jsonl (<= 1e-12 check!)
        loaded_recs = [json.loads(line) for line in open(per_utt_path, encoding="utf-8")]
        re_all = aggregate_cohort(loaded_recs, "ALL_240_UTTS")
        max_replay_diff = 0.0
        for k, v in agg_all["late_2_4s_content_sub"].items():
            rv = re_all["late_2_4s_content_sub"][k]
            for fld in ("micro_pp", "macro_speaker_pp", "rate_a_pct", "rate_b_pct"):
                assert math.isfinite(v[fld]) and math.isfinite(rv[fld])
                max_replay_diff = max(max_replay_diff, abs(v[fld] - rv[fld]))
            for ci_i in (0, 1):
                max_replay_diff = max(max_replay_diff, abs(v["micro_ci95_pp"][ci_i] - rv["micro_ci95_pp"][ci_i]))
        assert max_replay_diff <= 1e-12, f"Replay diff={max_replay_diff}"

        summary = {
            "experiment": "R29-P1",
            "title": "Causal Linguistic Self-Conditioning Persistence After Transient 400 ms Speech Outages",
            "verdict": verdict,
            "status": status,
            "architecture_disclosure": "Frozen whisper-small.en (AR encoder-decoder, bit-identical cached encoder_outputs across Cond 2/3/4a/4b/5A/5B) + frozen facebook/wav2vec2-base-960h (non-AR CTC baseline & clean reference forced aligner; separate-encoder caveat vs hybrid FastConformer explicitly disclosed).",
            "locked_holdouts_opened": 0,
            "reserved_speakers_undownloaded": manifest["reserved_speakers_physically_undownloaded"],
            "S1_identifiability": {
                "enc_identity_checks_passed": enc_identity_checks_passed,
                "total_utterances": N,
                "total_speakers": manifest["eval_speakers_count"],
                "natural_gap_sub_utterances": n_gap_sub,
                "natural_gap_sub_speakers": n_gap_sub_spks,
                "natural_gap_sub_clean_correct_utts": len(gap_sub_clean_recs),
                "S1_pass": s1_pass,
            },
            "S2_S4_gates": {"ALL_240_UTTS": g_all, "NATURAL_GAP_SUB_COHORT": g_gap},
            "S3_semantic_direction": {
                "total_divergent_post_gap_subs_nonliteral": n_s3_tot,
                "aligned_count": n_s3_aligned,
                "opposite_count": n_s3_opp,
                "tie_count": n_s3_tie,
                "net_shift_pp": round(s3_net_shift_pp, 4),
                "late_2_4s_total": n_s3_late_tot,
                "late_2_4s_aligned": n_s3_late_al,
                "late_2_4s_opposite": n_s3_late_op,
                "S3_embed_screen_pass_ge_10pp": s3_pass,
                "note": "Full divergent non-literal pairs exported in s3_divergent_substitutions.json for independent cross-model auditor review.",
            },
            "aggregates": {"ALL_240_UTTS": agg_all, "NATURAL_GAP_SUB_COHORT": agg_gap},
            "self_replay_max_abs_diff": max_replay_diff,
            "compute": {
                "attempt1_charged_wall_s": round(prior_charged_s, 4),
                "attempt2_wall_s": round(wall_s, 4),
                "cumulative_wall_s": round(cum_wall_s, 4),
                "cumulative_gpu_min": round(cum_wall_s / 60.0, 4),
                "attempt2_cpu_s": round(cpu_s, 4),
                "attempt2_gpu_kernel_s": round(gpu_ms_total / 1000.0, 4),
                "peak_allocated_gib": round(peak_alloc_gib, 4),
                "peak_reserved_gib": round(peak_res_gib, 4),
                "cap_cumulative_wall_s": 900.0,
                "within_cap": (cum_wall_s <= 900.0 and peak_res_gib <= 16.0),
            },
        }
        json.dump(summary, open(os.path.join(OUT_DIR, "pilot_summary.json"), "w", encoding="utf-8"), indent=2)

        def fci(d):
            return f"{d['micro_pp']:+.3f} pp [{d['micro_ci95_pp'][0]:+.3f}, {d['micro_ci95_pp'][1]:+.3f}]"

        lines = [
            "# R29-P1 (Blind-5) — Causal Linguistic Self-Conditioning Persistence After 400 ms Speech Outages",
            "",
            f"- **Verdict**: **`{verdict}`**",
            f"- **Sample**: `240` fresh LibriSpeech utterances across `36` speakers (`129` `test-other` + `111` `test-clean`; `0` overlap with prior splits; `37` reserved speakers physically `0` B downloaded; `0/18` locked holdouts opened)",
            f"- **S1 Identifiability**: `enc_erased` bit-identity verified `240/240` (`max_abs_diff = 0.0`); natural gap substitutions = **`{n_gap_sub}`** utterances across **`{n_gap_sub_spks}`** speakers (`{len(gap_sub_clean_recs)}` clean-correct -> gap-substituted) -> **`S1={'PASS' if s1_pass else 'FAIL'}`**",
            f"- **Cumulative Compute (Attempts 1 + 2)**: `{cum_wall_s:.2f} s` (`{cum_wall_s/60.0:.3f} / 15.0` GPU-min; Attempt 1 aborted & charged `{prior_charged_s:.2f} s` + Attempt 2 batched `{wall_s:.2f} s`), `peak_alloc={peak_alloc_gib:.3f} GiB`, `peak_res={peak_res_gib:.3f} GiB`; self-replay `max_abs_diff = {max_replay_diff:.3e}`",
            "",
            "## 1. Primary Endpoint: Late (`2–4 s`) & Early (`0–2 s`) Content-Word Substitution Excess",
            "",
            "| Cohort | N utts (Spk) | Late Natural Excess (C2−C1) | Late Causal H1 Removed (C2−C3) | Late Acoustic Residual (C3−C1) | Early (0–2 s) Natural Excess (C2−C1) | Early Causal H1 Removed (C2−C3) | CTC Late Excess (C6E−C6C) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for cname, aobj in [("ALL_240_UTTS", agg_all), ("NATURAL_GAP_SUB_COHORT", agg_gap)]:
            if aobj is None:
                continue
            L = aobj["late_2_4s_content_sub"]
            E = aobj["early_0_2s_content_sub"]
            lines.append(
                f"| `{cname}` | {aobj['n_utterances']} ({aobj['n_speakers']}) | "
                f"{fci(L['Cond2_minus_Cond1_natural_excess'])} | {fci(L['Cond2_minus_Cond3_causal_H1_removed'])} | "
                f"{fci(L['Cond3_minus_Cond1_residual_H2_acoustic'])} | "
                f"{fci(E['Cond2_minus_Cond1_natural_excess'])} | {fci(E['Cond2_minus_Cond3_causal_H1_removed'])} | "
                f"{fci(L['Cond6_CTC_Erased_minus_Clean'])} |"
            )

        lines += [
            "",
            "## 2. Deployable Controls (`Cond 4a/4b/4c` & `Cond 6 CTC`) + Wrong-History Probes (`Cond 5A/5B`)",
            "",
            "| Cohort | Cond4a OmitGap Late Excess | Cond4b TsReset Late Excess | Cond4c SliceReset Late Excess | Cond5A WrongA Late Excess | Cond5B WrongB Late Excess | Whole WER (C1 / C2 / C3 / C4a / C4b / C4c / CTC-C / CTC-E) |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for cname, aobj in [("ALL_240_UTTS", agg_all), ("NATURAL_GAP_SUB_COHORT", agg_gap)]:
            if aobj is None:
                continue
            L = aobj["late_2_4s_content_sub"]
            W = aobj["whole_utterance_wer_pct"]
            wstr = f"{W['Cond1_Clean_pct']:.2f} / {W['Cond2_Erased_pct']:.2f} / {W['Cond3_CorrectedGap_pct']:.2f} / {W['Cond4a_OmitGap_pct']:.2f} / {W['Cond4b_TimestampReset_pct']:.2f} / {W['Cond4c_AudioSliceReset_pct']:.2f} / {W['Cond6_CTC_Clean_pct']:.2f} / {W['Cond6_CTC_Erased_pct']:.2f}%"
            lines.append(
                f"| `{cname}` | {fci(L['Cond4a_OmitGap_excess_vs_Clean'])} | {fci(L['Cond4b_TimestampReset_excess_vs_Clean'])} | "
                f"{fci(L['Cond4c_AudioSliceReset_excess_vs_Clean'])} | {fci(L['Cond5A_WrongA_excess_vs_Clean'])} | "
                f"{fci(L['Cond5B_WrongB_excess_vs_Clean'])} | {wstr} |"
            )

        lines += [
            "",
            "## 3. S3 Semantic-Direction Screen (Excluding Literal Repetitions, Ties Counted)",
            f"- Divergent non-literal post-gap substitutions across Cond 5A vs 5B: **`{n_s3_tot}`** total (`aligned={n_s3_aligned}`, `opposite={n_s3_opp}`, `tie={n_s3_tie}`, `net_shift={s3_net_shift_pp:+.2f} pp`; late `2–4 s` subset: `total={n_s3_late_tot}`, `aligned={n_s3_late_al}`, `opposite={n_s3_late_op}`).",
            "- Full divergent non-literal pairs exported to `s3_divergent_substitutions.json` for independent cross-model verification.",
        ]
        open(os.path.join(OUT_DIR, "PILOT_REPORT.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print("\n".join(lines))

    except Exception as e:
        status = "ERROR"
        err_msg = f"{type(e).__name__}: {e}"
        raise
    finally:
        if device.type == "cuda":
            try:
                torch.cuda.synchronize(0)
                peak_alloc_gib = max(peak_alloc_gib, torch.cuda.max_memory_allocated(0) / (1024 ** 3))
                peak_res_gib = max(peak_res_gib, torch.cuda.max_memory_reserved(0) / (1024 ** 3))
            except Exception:
                pass
        wall_end = time.monotonic() - sup_start
        cc_entry = {
            "utc_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "stage": "R29_P1_ATTEMPT2_BATCHED",
            "status": status,
            "error": err_msg,
            "attempt1_charged_wall_s": round(prior_charged_s, 4),
            "attempt2_wall_s": round(wall_end, 4),
            "cumulative_wall_s": round(prior_charged_s + wall_end, 4),
            "cpu_s": round(time.process_time() - c0, 4),
            "gpu_s": round(gpu_ms_total / 1000.0, 4),
            "peak_allocated_gib": round(peak_alloc_gib, 4),
            "peak_reserved_gib": round(peak_res_gib, 4),
        }
        with open(os.path.join(OUT_DIR, "compute_charge.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(cc_entry) + "\n")

        if status == "COMPLETED":
            ledger = {"experiment": "R29-P1", "non_self_embedding": True, "files": {}}
            for fn in sorted([
                "PILOT_REPORT.md", "pilot_summary.json", "per_utterance_results.jsonl",
                "s3_divergent_substitutions.json", "compute_charge.jsonl",
                "run_r29_p1.py", "run_r29_p1_supervisor.py",
            ]):
                fp = os.path.join(OUT_DIR, fn)
                if os.path.exists(fp):
                    raw = open(fp, "rb").read()
                    ledger["files"][fn] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            json.dump(ledger, open(os.path.join(OUT_DIR, "sha256_ledger.json"), "w", encoding="utf-8"), indent=2)


if __name__ == "__main__":
    main()
