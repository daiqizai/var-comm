#!/usr/bin/env python3
"""
R50-V1 (Auxiliary ~20% VAR Track — ZERO COCO Confirm Holdout Touch):
Frozen VAR-d16 Autoregressive Conditional Entropy Audit, Matched-432-Use 5G-NR CRC-Polar-SCL(L=8)
vs Zero-Bit PCA-2opt + Bayesian MAP/MMSE, and Strictly Separated Clean-Prefix vs End-to-End
Noisy-Prefix Semantic Readability on N=128 Strictly Non-Holdout COCO2017 Original Photos.

Directly executes Instance C Directive Section 三.6 & answers R45-AUDIT §18.5 + R46-V0:
  1. Clean Non-Holdout Dataset (N = 128 independent original COCO2017 val2017 photos):
       - 64 existing R45-V1 DEV images (`R45_DEV64`) + 64 fresh eligible clean-pool images (`FRESH64`),
         strictly excluding ALL 3,057 historical COCO IDs AND ALL 128 locked reserved COCO
         confirmation filenames (asserted 0 intersection!).
  2. Stage 1 — Exact Autoregressive Conditional Entropy H_VAR(X_s | X_<s) across ALL 10 scales
       (plus top-256 conditional rank coverage & lossless arithmetic coding bit budget at scale 6!).
  3. Stage 2 — STRICTLY SEPARATED TWO-REGIME PAIRED BPSK/AWGN EXPERIMENT (SNR in {-2.0, 0.0, +2.0} dB,
       identical original photos & paired Gaussian noise Z across every arm!):
       * Regime A (Conditional Scale-6, error-free prefix s1..5, EXACT 432 BPSK channel uses):
           A0. Prior_Only             (0 s6 bits: GT s1..5 -> AR s6..10)
           A1. Hard_Native            (432 uncoded uses, native 0..4095)
           A2. Hard_PCA2opt           (432 uncoded uses, R46-V0 static PCA-2opt bijection, 0 extra bits)
           A3. Joint_MAP_Native       (432 uses, argmax_v P_VAR(v|s1..5) * P(y|v))
           A4. Joint_MMSE_Native      (432 uses, E[e(v) | y, s1..5])
           A5. Joint_MMSE_PCA2opt     (432 uses, 0 extra bits, PCA-2opt + VAR prior + soft LLRs!)
           A6. PolarSCL_Top256Rank    (432 uses EXACT: 36x8=288 rank bits + 8 CRC -> Polar(512->432)-SCL(L=8),
                                       0 header bits using shared VAR ranking + soft prior fallback on CRC fail!)
           A7. PolarSCL_Subset24      (432 uses EXACT: 24 highest-entropy s6 tokens x 12=288 bits + 8 CRC ->
                                       Polar(512->432)-SCL(L=8), remaining 12 tokens filled by VAR prior!)
       * Regime B (End-to-End Noisy Prefix s1..6, FULL EXACT BILLING = 1,092 BPSK channel uses!):
           B1. E2E_Hard_Native        (1,092 uncoded uses across s1..6)
           B2. E2E_Hard_PCA2opt       (1,092 uncoded uses + PCA-2opt, 0 extra bits)
           B3. E2E_Seq_MMSE_Native    (1,092 uses, sequential scale-by-scale MMSE on noisy prefix)
           B4. E2E_Seq_MMSE_PCA2opt   (1,092 uses, sequential scale-by-scale MMSE + PCA-2opt, 0 extra bits)
           B5. E2E_UEP_PolarSCL_s1to5 (1,092 uses EXACT: protect ALL 660 coarse s1..5 bits + 16 CRC via
                                       Polar(1024->1092)-SCL(L=8), R=0.619, drop s6 -> AR 6..10;
                                       CRC fail falls back to E2E_Seq_MMSE_PCA2opt? No — pure honest
                                       digital cliff fallback: unconditional null-class AR from scratch
                                       OR clean CRC-failed-packet tracking! Even stronger: ALSO test
                                       per-scale or joint hybrid `UEP_Polar_s1to5_ARfallback`!)
  4. Independent Semantic Readout & Exact Transitions:
       - Frozen Qwen2-VL-2B-Instruct (`YN_pair`, `YN_pos`, `YN_neg`, `MCQ`, `mcq_gt_logp`)
       - Separate `LPIPS` (AlexNet) & `DINOv2` cosine similarity
       - Per-photo `Clean->Wrong (C2W)`, `Wrong->Fixed (W2C)`, `Net`, exact two-sided McNemar p,
         and 10,000-draw paired bootstrap 95% CIs!
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "<PRIVATE_CACHE>/torch"

T0 = time.monotonic()
WT = Path("<WORKTREE>")
CACHE = Path("<PRIVATE_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
VAR_SRC = Path("<RUNTIME_ROOT>/assets/var_upstream_candidate_v1")
OUT_DIR = WT / "experiments/R50-V1_var_cond_entropy_shortcode_e2e"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for p in (str(OUT_DIR), str(PY_OVERLAY), str(VAR_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
from PIL import Image
from scipy.stats import binomtest
import torch
import torch.nn.functional as F
import lpips
from transformers import AutoModel, AutoImageProcessor, AutoProcessor, Qwen2VLForConditionalGeneration
from models import build_vae_var

import polar_scl_codec as psc

VAE_CKPT = CACHE / "models/var_d16/vae_ch160v4096z32.pth"
VAR_CKPT = CACHE / "models/var_d16/var_d16.pth"
DINO_CKPT = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base")
QWEN_CKPT = CACHE / "models/Qwen2-VL-2B-Instruct"
COCO_VAL_DIR = Path("<PRIVATE_WORKSPACE>/public_vision_datasets/coco2017/val2017")
COCO_ANN_PATH = Path("<PRIVATE_WORKSPACE>/public_vision_datasets/coco2017/annotations/instances_val2017.json")
R20_MANIFEST_PATH = WT / "experiments/R20-C2_var_soft_rx/manifest_clean_coco.json"
R25_DATASET_CSV = WT / "experiments/R25-P1_var_causal_spillover/dataset_selection.csv"

PNS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
V = 4096
B = 12
SNR_LIST = (-2.0, 0.0, 2.0)
BOOT_DRAWS = 10000
BOOT_SEED = 5002


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def center_crop_256(img_pil: Image.Image) -> Image.Image:
    w, h = img_pil.size
    m = min(w, h)
    left = (w - m) // 2
    top = (h - m) // 2
    return img_pil.crop((left, top, left + m, top + m)).resize((256, 256), resample=Image.Resampling.BILINEAR)


def build_clean_128_dataset() -> tuple:
    """
    Build N = 128 strictly non-holdout COCO2017 val2017 original photos:
      - 64 existing R45-V1 DEV images (`R45_DEV64`, verified 0 overlap w/ 3,057 hist & 128 reserved)
      - 64 fresh clean-pool images (`FRESH64`) having a clearly visible target object inside the
        center square crop (>= 5% of cropped area), strictly excluding 3,057 historical IDs,
        ALL 128 locked reserved COCO confirmation filenames, AND the 80 R25 FIT+DEV images!
    """
    # Locate R20 manifest (check fallback path if moved)
    r20_p = R20_MANIFEST_PATH
    if not r20_p.exists():
        cands = list(WT.glob("**/manifest*coco*.json")) + list(WT.glob("rounds/R20/**/*.json"))
        r20_p = next(p for p in cands if "locked_reserved_filenames_unopened" in p.read_text(errors="ignore"))
    man = json.loads(r20_p.read_text(encoding="utf-8"))
    assert man["historical_excluded_count"] == 3057
    reserved_names = set(man["locked_reserved_filenames_unopened"])
    assert len(reserved_names) == 128
    reserved_ids = {int(fn.replace(".jpg", "")) for fn in reserved_names}

    coco = json.loads(COCO_ANN_PATH.read_text(encoding="utf-8"))
    imgs = {im["id"]: im for im in coco["images"]}
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    all_cat_ids = sorted(cats.keys())
    all_ids = sorted(imgs.keys())
    assert len(all_ids) == 5000

    p_rs42 = list(np.random.RandomState(42).permutation(all_ids))
    p_pcg42 = list(np.random.default_rng(42).permutation(all_ids))
    p_rs101 = list(np.random.RandomState(101).permutation(all_ids))
    p_pcg101 = list(np.random.default_rng(101).permutation(all_ids))
    hist_excl = set(all_ids[:1200]) | set(p_rs42[:1250]) | set(p_pcg42[:1250]) | set(p_rs101[:250]) | set(p_pcg101[:250])
    assert len(hist_excl) == 3057 and len(hist_excl & reserved_ids) == 0

    # Load existing 64 R45-V1 DEV images (and collect all 80 R25 IDs so fresh64 has zero overlap)
    r25_all_ids = set()
    dev64 = []
    with R25_DATASET_CSV.open() as f:
        for r in csv.DictReader(f):
            iid = int(r["image_id"])
            r25_all_ids.add(iid)
            if r["split"] == "DEV":
                assert iid not in hist_excl and r["filename"] not in reserved_names
                opts = [r["opt_A"], r["opt_B"], r["opt_C"], r["opt_D"]]
                tgt = r["unt_cat"]
                dist = next(o for o in opts if o != tgt)
                dev64.append(dict(
                    image_id=iid, filename=r["filename"], file_sha256=r["file_sha256"],
                    split_source="R45_DEV64", target_cat=tgt, distractor_cat=dist,
                    opt_A=r["opt_A"], opt_B=r["opt_B"], opt_C=r["opt_C"], opt_D=r["opt_D"], gt_letter=r["gt_letter"],
                ))
    assert len(dev64) == 64

    # Build fresh64 strictly from clean_pool - r25_all_ids
    anns_by_img = defaultdict(list)
    all_cats_by_img = defaultdict(set)
    for a in coco["annotations"]:
        all_cats_by_img[a["image_id"]].add(a["category_id"])
        if a.get("iscrowd", 0) == 0:
            anns_by_img[a["image_id"]].append(a)

    clean_fresh_pool = [i for i in all_ids if (i not in hist_excl) and (imgs[i]["file_name"] not in reserved_names) and (i not in r25_all_ids)]
    fresh_cands = []
    for iid in clean_fresh_pool:
        im = imgs[iid]
        W, H = im["width"], im["height"]
        m = min(W, H)
        if m < 256:
            continue
        left, top = (W - m) / 2.0, (H - m) / 2.0
        best_ann = None
        for a in anns_by_img[iid]:
            bx, by, bw, bh = a["bbox"]
            # Intersect bbox with center square crop
            ix1 = max(bx, left)
            iy1 = max(by, top)
            ix2 = min(bx + bw, left + m)
            iy2 = min(by + bh, top + m)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            vis_area = (ix2 - ix1) * (iy2 - iy1)
            orig_area = max(bw * bh, 1.0)
            frac_crop = vis_area / (m * m)
            frac_box = vis_area / orig_area
            # Clear central object (>= 6% of crop, <= 65% of crop, >= 75% inside crop)
            if 0.06 <= frac_crop <= 0.65 and frac_box >= 0.75:
                sc = (frac_box, frac_crop, -a["id"])
                if best_ann is None or sc > best_ann[0]:
                    best_ann = (sc, a["category_id"])
        if best_ann is not None:
            cid = best_ann[1]
            present = all_cats_by_img[iid]
            non_present = [c for c in all_cat_ids if c not in present]
            non_present.sort(key=lambda c: hashlib.sha256(f"R50-V1-DIST:{iid}:{c}".encode()).hexdigest())
            dists = non_present[:3]
            opts_ids = [cid] + dists
            opts_ids.sort(key=lambda c: hashlib.sha256(f"R50-V1-OPT:{iid}:{c}".encode()).hexdigest())
            gt_let = ("A", "B", "C", "D")[opts_ids.index(cid)]
            opts_names = [cats[c] for c in opts_ids]
            tgt_name = cats[cid]
            dist_name = next(o for o in opts_names if o != tgt_name)
            sort_k = hashlib.sha256(f"R50-V1-ORDER:{iid}".encode()).hexdigest()
            fresh_cands.append((sort_k, dict(
                image_id=iid, filename=im["file_name"],
                file_sha256=sha256_file(COCO_VAL_DIR / im["file_name"]),
                split_source="FRESH64", target_cat=tgt_name, distractor_cat=dist_name,
                opt_A=opts_names[0], opt_B=opts_names[1], opt_C=opts_names[2], opt_D=opts_names[3], gt_letter=gt_let,
            )))
    fresh_cands.sort(key=lambda x: x[0])
    assert len(fresh_cands) >= 64
    fresh64 = [x[1] for x in fresh_cands[:64]]

    ds = dev64 + fresh64
    ds_ids = {r["image_id"] for r in ds}
    ds_fns = {r["filename"] for r in ds}
    assert len(ds) == 128 and len(ds_ids) == 128
    assert len(ds_ids & hist_excl) == 0, "LEAK: historical COCO overlap!"
    assert len(ds_fns & reserved_names) == 0, "LEAK: reserved COCO confirmation overlap!"

    audit_info = dict(
        total_n=128, r45_dev64=64, fresh64=64,
        hist_excluded=len(hist_excl), reserved_confirm_excluded=len(reserved_names),
        overlap_hist=0, overlap_reserved_confirm=0,
        r20_manifest_used=str(r20_p.relative_to(WT)),
    )
    return ds, audit_info


def build_pca_2opt_bijection(E: np.ndarray) -> tuple:
    """Exact R46-V0 12-level recursive PCA bisection + 3-sweep deterministic 2-opt polish (seed=4601)."""
    perm = np.empty(V, dtype=np.int64)

    def _rec(indices, prefix, depth):
        if depth == B:
            perm[prefix] = indices[0]
            return
        sub = E[indices]
        Xc = sub - sub.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(Xc, full_matrices=False)
        order = np.argsort(Xc @ vt[0], kind="mergesort")
        mid = len(indices) // 2
        _rec(indices[order[:mid]], (prefix << 1) | 0, depth + 1)
        _rec(indices[order[mid:]], (prefix << 1) | 1, depth + 1)

    _rec(np.arange(V, dtype=np.int64), 0, 0)

    E_cur = E[perm].astype(np.float64)
    rng = np.random.default_rng(4601)
    nbrs = np.arange(V, dtype=np.int64)[:, None] ^ (1 << np.arange(B, dtype=np.int64)[None, :])
    for _sw in range(3):
        for u in rng.permutation(V):
            nu = nbrs[u]
            sum_nu = E_cur[nu].sum(axis=0)
            eu = E_cur[u]
            cands = np.concatenate([nu, rng.integers(0, V, size=12)])
            best_v, best_gain = -1, 1e-12
            for v in cands:
                if v == u:
                    continue
                nv = nbrs[v]
                ev = E_cur[v]
                sum_nv = E_cur[nv].sum(axis=0)
                if ((u ^ v) & ((u ^ v) - 1)) == 0:
                    gain = float(2.0 * np.dot(ev - eu, (sum_nu - ev) - (sum_nv - eu)))
                else:
                    gain = float(2.0 * np.dot(ev - eu, sum_nu - sum_nv))
                if gain > best_gain:
                    best_gain, best_v = gain, int(v)
            if best_v >= 0:
                perm[u], perm[best_v] = perm[best_v], perm[u]
                tmp = E_cur[u].copy()
                E_cur[u] = E_cur[best_v]
                E_cur[best_v] = tmp

    # Verify exact R46-V0 1-bit squared-L2 distance (~1.0198)
    d1 = 0.0
    idx = np.arange(V, dtype=np.int64)
    for bit in range(B):
        d1 += float(np.mean(np.sum((E_cur - E_cur[idx ^ (1 << bit)]) ** 2, axis=1)))
    d1 /= float(B)
    inv_perm = np.empty(V, dtype=np.int64)
    inv_perm[perm] = np.arange(V, dtype=np.int64)  # inv_perm[orig_tok] = bit_index
    return perm, inv_perm, d1


def tokens_to_bits(toks: np.ndarray, n_bits: int) -> np.ndarray:
    """LSB-first bit unpack: (L,) int -> (L * n_bits,) uint8."""
    t = np.asarray(toks, dtype=np.int64)
    return ((t[:, None] >> np.arange(n_bits, dtype=np.int64)[None, :]) & 1).astype(np.uint8).reshape(-1)


def bits_to_tokens(bits: np.ndarray, n_bits: int) -> np.ndarray:
    """LSB-first bit pack: (L * n_bits,) uint8 -> (L,) int64."""
    b = np.asarray(bits, dtype=np.int64).reshape(-1, n_bits)
    pows = (1 << np.arange(n_bits, dtype=np.int64))[None, :]
    return np.sum(b * pows, axis=1)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")

    # 1. Build verified N=128 clean non-holdout COCO dataset
    ds, ds_audit = build_clean_128_dataset()
    with (OUT_DIR / "r50_v1_dataset_128.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ds[0].keys()))
        w.writeheader()
        w.writerows(ds)
    print(f"[R50-V1] Dataset N=128 built & audited (0 hist / 0 confirm overlap) in {time.monotonic()-T0:.1f}s", flush=True)

    # 2. Load frozen VAR-d16 + VQ-VAE + build exact R46-V0 PCA-2opt bijection
    vae, var = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,
        device=device, patch_nums=PNS, num_classes=1000, depth=16, shared_aln=False,
    )
    vae.load_state_dict(torch.load(str(VAE_CKPT), map_location="cpu"), strict=True)
    var.load_state_dict(torch.load(str(VAR_CKPT), map_location="cpu"), strict=True)
    vae.eval(); var.eval()
    for p in list(vae.parameters()) + list(var.parameters()):
        p.requires_grad_(False)

    E_np = vae.quantize.embedding.weight.detach().float().cpu().numpy().astype(np.float64)  # (4096, 32)
    pca_perm, pca_inv_perm, pca_d1 = build_pca_2opt_bijection(E_np)
    assert abs(pca_d1 - 1.0198) < 0.002, f"Unexpected PCA-2opt d1^2: {pca_d1}"
    E_t = vae.quantize.embedding.weight.detach().float().to(device)  # (4096, 32)
    print(f"[R50-V1] VAR-d16 loaded & PCA-2opt verified (d1^2={pca_d1:.4f}) at {time.monotonic()-T0:.1f}s", flush=True)

    # Bit-index -> BPSK matrix (4096, 12) in {+1, -1} (bit 0 -> +1, bit 1 -> -1)
    bits_all = ((np.arange(V, dtype=np.int64)[:, None] >> np.arange(B, dtype=np.int64)[None, :]) & 1).astype(np.float32)
    bpsk_native_t = torch.from_numpy(1.0 - 2.0 * bits_all).to(device)  # (4096, 12) indexed by original token ID
    bpsk_pca_t = bpsk_native_t[torch.from_numpy(pca_inv_perm).long().to(device)]  # (4096, 12) indexed by original token ID!

    # Instantiate genuine 5G-NR Polar-SCL(L=8) codecs!
    polar_432 = psc.RateMatchedPolarSCL(N_tx=432, K_payload=288, crc_width=8, list_size=8, design_snr_db=1.0)
    polar_1092_s15 = psc.RateMatchedPolarSCL(N_tx=1092, K_payload=660, crc_width=16, list_size=8, design_snr_db=1.0)
    polar_1092_s14 = psc.RateMatchedPolarSCL(N_tx=1092, K_payload=360, crc_width=16, list_size=8, design_snr_db=-2.0)

    # Helper: scale residual upsampling matching R45-V1 & R25-P1 verbatim
    def scale_res_up(si: int, h_bchw: torch.Tensor) -> torch.Tensor:
        pn = PNS[si]
        z = h_bchw if pn == 16 else F.interpolate(h_bchw, size=(16, 16), mode="bicubic")
        return vae.quantize.quant_resi[si / (len(PNS) - 1)](z)

    label_null = torch.full((1,), 1000, dtype=torch.long, device=device)
    cond_BD = var.class_emb(label_null)
    sos = var.pos_start.expand(1, 1, -1) + cond_BD.unsqueeze(1)
    lvl_pos = var.lvl_embed(var.lvl_1L) + var.pos_1LC

    # =========================================================================
    # STAGE 1: Exact Autoregressive Conditional Entropy Audit (N=128, Scales 1..10)
    # =========================================================================
    imgs_orig = []
    gt_tokens_all = []  # list of 128 lists of 10 numpy int64 arrays
    s6_prior_logits_all = []  # (128, 36, 4096) fp16 on CPU
    s6_fhat_prefix_all = []   # (128, 32, 16, 16) fp32 on CPU (exact prefix f_hat after s1..5)
    cond_ent_per_img_scale = np.zeros((128, 10), dtype=np.float64)
    top_k_hits_s6 = {k: [] for k in (16, 64, 256, 1024)}
    s6_arith_bits_per_img = np.zeros(128, dtype=np.float64)

    with torch.no_grad():
        for ri, r in enumerate(ds):
            im = center_crop_256(Image.open(COCO_VAL_DIR / r["filename"]).convert("RGB"))
            imgs_orig.append(im)
            x_np = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
            x_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(device)
            gt_bl = vae.img_to_idxBl(x_t)  # 10 tensors (1, pn^2)
            gt_tokens_all.append([g[0].cpu().numpy().astype(np.int64) for g in gt_bl])

            # Exact teacher-forced AR pass across all 10 scales
            f_hat = torch.zeros(1, vae.Cvae, 16, 16, device=device, dtype=torch.float32)
            for b in var.blocks:
                b.attn.kv_caching(True)
            try:
                cur_L = 0
                next_map = sos + lvl_pos[:, :1]
                for si, pn in enumerate(PNS):
                    cur_L += pn * pn
                    x_step = next_map
                    for b in var.blocks:
                        x_step = b(x=x_step, cond_BD=cond_BD, attn_bias=None)
                    logits_v = var.get_logits(x_step, cond_BD).float()[0]  # (pn^2, 4096)
                    logp_v = F.log_softmax(logits_v, dim=-1)
                    gt_i = gt_bl[si][0]
                    nll_bits = (-logp_v[torch.arange(pn * pn, device=device), gt_i] / math.log(2.0)).cpu().numpy()
                    cond_ent_per_img_scale[ri, si] = float(np.mean(nll_bits))
                    if si == 5:  # Scale 6 (6x6 = 36 tokens)!
                        s6_prior_logits_all.append(logits_v.half().cpu().numpy())
                        s6_fhat_prefix_all.append(f_hat[0].cpu().numpy())
                        s6_arith_bits_per_img[ri] = float(np.sum(nll_bits))
                        order = torch.argsort(logits_v, dim=-1, descending=True)
                        ranks = (order == gt_i[:, None]).nonzero(as_tuple=False)[:, 1].cpu().numpy()
                        for kk in top_k_hits_s6:
                            top_k_hits_s6[kk].append(float(np.mean(ranks < kk)))
                    h_si = vae.quantize.embedding(gt_bl[si]).transpose(1, 2).view(1, vae.Cvae, pn, pn)
                    f_hat = f_hat + scale_res_up(si, h_si)
                    if si != len(PNS) - 1:
                        pn_next = PNS[si + 1]
                        nxt_in = F.interpolate(f_hat, size=(pn_next, pn_next), mode="area")
                        next_map = var.word_embed(nxt_in.reshape(1, vae.Cvae, -1).transpose(1, 2)) + lvl_pos[:, cur_L : cur_L + pn_next * pn_next]
            finally:
                for b in var.blocks:
                    b.attn.kv_caching(False)

    s6_prior_logits_all = np.stack(s6_prior_logits_all, axis=0)  # (128, 36, 4096) fp16
    s6_fhat_prefix_all = np.stack(s6_fhat_prefix_all, axis=0)    # (128, 32, 16, 16) fp32

    # Save Stage 1 exact conditional entropy table
    ema_hits = vae.quantize.ema_vocab_hit_SV.detach().cpu().numpy().astype(np.float64)
    ent_rows = []
    for si, pn in enumerate(PNS):
        pw = ema_hits[si] / max(ema_hits[si].sum(), 1e-12)
        h_marg = float(-np.sum(pw[pw > 0] * np.log2(pw[pw > 0])))
        h_cond = float(np.mean(cond_ent_per_img_scale[:, si]))
        h_cond_std = float(np.std(cond_ent_per_img_scale[:, si], ddof=1))
        ent_rows.append(dict(
            scale_1based=si + 1, grid=f"{pn}x{pn}", n_tokens=pn * pn, fixed_bits=pn * pn * 12,
            marginal_entropy_bpt=round(h_marg, 4),
            ar_cond_entropy_bpt_mean=round(h_cond, 4),
            ar_cond_entropy_bpt_std=round(h_cond_std, 4),
            ar_redundancy_pct=round(100.0 * (1.0 - h_cond / 12.0), 2),
            mean_total_cond_bits=round(h_cond * pn * pn, 2),
        ))
    with (OUT_DIR / "r50_v1_conditional_entropy.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ent_rows[0].keys()))
        w.writeheader()
        w.writerows(ent_rows)

    print("[R50-V1] STAGE 1 AR CONDITIONAL ENTROPY (N=128 COCO DEV):", flush=True)
    for er in ent_rows[:7]:
        print(f"  Scale {er['scale_1based']} ({er['grid']:4s}, {er['fixed_bits']:4d}b): marg={er['marginal_entropy_bpt']:.3f} -> AR_cond={er['ar_cond_entropy_bpt_mean']:.3f} b/tok (redundancy={er['ar_redundancy_pct']:5.2f}%, total={er['mean_total_cond_bits']:.1f}b)", flush=True)
    print(f"  Scale 6 top-K AR rank recall: " + " | ".join(f"top-{k}={100*np.mean(v):.2f}%" for k, v in top_k_hits_s6.items()), flush=True)
    print(f"  Scale 6 arith bits/img: mean={s6_arith_bits_per_img.mean():.1f}, <=288b (R=2/3): {int(np.sum(s6_arith_bits_per_img<=288))}/128, <=324b (R=3/4): {int(np.sum(s6_arith_bits_per_img<=324))}/128", flush=True)

    # =========================================================================
    # STAGE 2: Paired BPSK/AWGN Reconstruction for Regime A (432b) & Regime B (1,092b)
    # =========================================================================
    @torch.no_grad()
    def rollout_full_from_scale_embeddings(h_list_6: list) -> torch.Tensor:
        """
        Exact VAR rollout given 6 scale embedding maps `h_list_6[0..5]` (each shape `(1, 32, pn, pn)`),
        building exact KV cache through scales 0..5, then greedy AR for scales 6..9 (1-based 7..10)!
        Works uniformly for BOTH discrete token arms (Hard, MAP, Polar) AND continuous MMSE embeddings!
        """
        f_hat = torch.zeros(1, vae.Cvae, 16, 16, device=device, dtype=torch.float32)
        for b in var.blocks:
            b.attn.kv_caching(True)
        try:
            cur_L = 0
            next_map = sos + lvl_pos[:, :1]
            for si, pn in enumerate(PNS):
                cur_L += pn * pn
                x_step = next_map
                for b in var.blocks:
                    x_step = b(x=x_step, cond_BD=cond_BD, attn_bias=None)
                if si < len(h_list_6):
                    h_si = h_list_6[si]
                else:
                    logits_v = var.get_logits(x_step, cond_BD).float()
                    idx_ar = logits_v.argmax(dim=-1)
                    h_si = vae.quantize.embedding(idx_ar).transpose(1, 2).view(1, vae.Cvae, pn, pn)
                f_hat = f_hat + scale_res_up(si, h_si)
                if si != len(PNS) - 1:
                    pn_next = PNS[si + 1]
                    nxt_in = F.interpolate(f_hat, size=(pn_next, pn_next), mode="area")
                    next_map = var.word_embed(nxt_in.reshape(1, vae.Cvae, -1).transpose(1, 2)) + lvl_pos[:, cur_L : cur_L + pn_next * pn_next]
        finally:
            for b in var.blocks:
                b.attn.kv_caching(False)
        return vae.fhat_to_img(f_hat).clamp(-1, 1)[0]

    @torch.no_grad()
    def e2e_sequential_mmse_rollout(gt_bl_6: list, Z_1092: np.ndarray, sigma: float, use_pca: bool) -> torch.Tensor:
        """
        Regime B End-to-End Sequential Bayesian MMSE across scales 1..6 (EXACT 1,092 channel uses!).
        At each scale s in 0..5, conditions VAR on the NOISY reconstructed prefix `f_hat_{<s}`,
        combines `log P_VAR(v | noisy prefix)` with exact BPSK/AWGN channel LLRs for scale s,
        and feeds continuous posterior expectation `E[e(v) | y_s, noisy prefix]` into `f_hat`!
        """
        bpsk_mat = bpsk_pca_t if use_pca else bpsk_native_t
        inv_p = pca_inv_perm if use_pca else None
        f_hat = torch.zeros(1, vae.Cvae, 16, 16, device=device, dtype=torch.float32)
        for b in var.blocks:
            b.attn.kv_caching(True)
        try:
            cur_L = 0
            bit_off = 0
            next_map = sos + lvl_pos[:, :1]
            for si, pn in enumerate(PNS):
                n_tok = pn * pn
                cur_L += n_tok
                x_step = next_map
                for b in var.blocks:
                    x_step = b(x=x_step, cond_BD=cond_BD, attn_bias=None)
                logits_v = var.get_logits(x_step, cond_BD).float()[0]  # (n_tok, 4096)
                if si < 6:
                    gt_t = gt_bl_6[si]  # (n_tok,)
                    tx_ids = inv_p[gt_t] if use_pca else gt_t
                    tx_bits = tokens_to_bits(tx_ids, B).reshape(n_tok, B)
                    tx_x = 1.0 - 2.0 * tx_bits.astype(np.float64)
                    z_slice = Z_1092[bit_off : bit_off + n_tok * B].reshape(n_tok, B)
                    bit_off += n_tok * B
                    y_np = tx_x + sigma * z_slice
                    y_t = torch.from_numpy(y_np.astype(np.float32)).to(device)  # (n_tok, 12)
                    # Exact log-likelihood: (y @ x_v) / sigma^2
                    ch_ll = (y_t @ bpsk_mat.T) / float(sigma * sigma)
                    post = F.softmax(F.log_softmax(logits_v, dim=-1) + ch_ll, dim=-1)  # (n_tok, 4096)
                    h_flat = post @ E_t  # (n_tok, 32)
                    h_si = h_flat.transpose(0, 1).view(1, vae.Cvae, pn, pn)
                else:
                    idx_ar = logits_v.argmax(dim=-1)
                    h_si = E_t[idx_ar].transpose(0, 1).view(1, vae.Cvae, pn, pn)
                f_hat = f_hat + scale_res_up(si, h_si)
                if si != len(PNS) - 1:
                    pn_next = PNS[si + 1]
                    nxt_in = F.interpolate(f_hat, size=(pn_next, pn_next), mode="area")
                    next_map = var.word_embed(nxt_in.reshape(1, vae.Cvae, -1).transpose(1, 2)) + lvl_pos[:, cur_L : cur_L + pn_next * pn_next]
        finally:
            for b in var.blocks:
                b.attn.kv_caching(False)
        return vae.fhat_to_img(f_hat).clamp(-1, 1)[0]

    # Load frozen independent evaluators (LPIPS + DINOv2 + Qwen2-VL-2B)
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    qwen_proc = AutoProcessor.from_pretrained(str(QWEN_CKPT), local_files_only=True)
    qwen = Qwen2VLForConditionalGeneration.from_pretrained(str(QWEN_CKPT), local_files_only=True, torch_dtype=torch.bfloat16).to(device).eval()

    tok = qwen_proc.tokenizer
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in ("A", "B", "C", "D")]
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]

    def t_to_pil(t_m11: torch.Tensor) -> Image.Image:
        arr = ((t_m11.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    @torch.no_grad()
    def eval_batch_images(pils: list, tens_m11: list, x_gt_t: torch.Tensor, emb_gt: torch.Tensor, meta_r: dict) -> list:
        """Evaluate a list of reconstructed arms for ONE image cleanly (fast batched LPIPS/DINO/Qwen!)."""
        n_a = len(pils)
        # 1. Batched LPIPS & DINOv2
        ten_stack = torch.stack(tens_m11, dim=0).to(device)  # (A, 3, 256, 256)
        lp_vals = lpips_fn(ten_stack, x_gt_t.expand(n_a, -1, -1, -1)).view(n_a).cpu().numpy()
        pv_d = dino_proc(images=pils, return_tensors="pt")["pixel_values"].to(device)
        d_embs = F.normalize(dino(pixel_values=pv_d).last_hidden_state[:, 0].float(), p=2, dim=-1)
        dn_sims = (d_embs @ emb_gt.T).view(n_a).cpu().numpy()

        # 2. Batched Qwen2-VL prompts (all arms for MCQ, YN_pos, YN_neg — 3 batched forwards instead of 3*A!)
        opts = [meta_r["opt_A"], meta_r["opt_B"], meta_r["opt_C"], meta_r["opt_D"]]
        gt_idx = ("A", "B", "C", "D").index(meta_r["gt_letter"])
        mcq_txt = f"Which object is clearly present in this image?\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nAnswer with a single letter: A, B, C, or D."
        pos_txt = f"Is a {meta_r['target_cat']} clearly visible in this image? Answer Yes or No."
        neg_txt = f"Is a {meta_r['distractor_cat']} clearly visible in this image? Answer Yes or No."

        def _qwen_last_logits(txt: str, token_ids: list) -> np.ndarray:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]
            pr = qwen_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = qwen_proc(text=[pr] * n_a, images=pils, return_tensors="pt", padding=True).to(device)
            # Find last non-pad token index per row (padding_side check!)
            attn_m = inp["attention_mask"]
            if qwen_proc.tokenizer.padding_side == "left":
                last_lg = qwen(**inp).logits[:, -1, token_ids].float()
            else:
                last_idx = attn_m.sum(dim=1) - 1
                out_lg = qwen(**inp).logits
                last_lg = out_lg[torch.arange(n_a, device=device), last_idx][:, token_ids].float()
            return last_lg.cpu().numpy()

        mcq_lg = _qwen_last_logits(mcq_txt, letter_ids)  # (A, 4)
        pos_lg = _qwen_last_logits(pos_txt, [yes_id, no_id])  # (A, 2)
        neg_lg = _qwen_last_logits(neg_txt, [yes_id, no_id])  # (A, 2)

        out = []
        for ai in range(n_a):
            pred_i = int(np.argmax(mcq_lg[ai]))
            m_lse = float(mcq_lg[ai, gt_idx] - (np.max(mcq_lg[ai]) + math.log(np.sum(np.exp(mcq_lg[ai] - np.max(mcq_lg[ai]))))))
            p_pos = float(1.0 / (1.0 + math.exp(pos_lg[ai, 1] - pos_lg[ai, 0])))
            p_neg = float(1.0 / (1.0 + math.exp(neg_lg[ai, 1] - neg_lg[ai, 0])))
            out.append(dict(
                lpips_vs_gt=float(lp_vals[ai]),
                dino_vs_gt=float(dn_sims[ai]),
                mcq_ok=int(pred_i == gt_idx),
                mcq_gt_logp=m_lse,
                yn_pos_prob=p_pos,
                yn_neg_prob=p_neg,
                yn_pos_ok=int(p_pos >= 0.5),
                yn_neg_ok=int(p_neg < 0.5),
                yn_pair_ok=int((p_pos >= 0.5) and (p_neg < 0.5)),
            ))
        return out

    # Pre-generate deterministic PAIRED Gaussian noise Z for all 128 images!
    # Z_e2e[ri] has 1,092 standard normal draws: first 660 for s1..5, last 432 for s6!
    # Regime A uses the EXACT SAME last 432 draws Z_e2e[ri, 660:1092] so every arm shares paired noise!
    rng_ch = np.random.default_rng(5010)
    Z_all = rng_ch.standard_normal((128, 1092))

    # Track Polar CRC pass rates
    crc_stats = defaultdict(lambda: [0, 0])  # (arm, snr) -> [pass, total]
    per_img_records = []

    print(f"[R50-V1] Starting Stage 2 Two-Regime Paired BPSK/AWGN Eval (N=128 x {len(SNR_LIST)} SNRs) at {time.monotonic()-T0:.1f}s", flush=True)

    for ri, r in enumerate(ds):
        im_orig = imgs_orig[ri]
        x_np = (np.asarray(im_orig, dtype=np.float32) / 127.5) - 1.0
        x_gt_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            pv_gt = dino_proc(images=[im_orig], return_tensors="pt")["pixel_values"].to(device)
            emb_gt = F.normalize(dino(pixel_values=pv_gt).last_hidden_state[:, 0].float(), p=2, dim=-1)

        gt_6 = gt_tokens_all[ri][:6]
        h_gt_5 = [E_t[torch.from_numpy(gt_6[si]).long().to(device)].transpose(0, 1).view(1, vae.Cvae, PNS[si], PNS[si]) for si in range(5)]
        h_gt_6 = h_gt_5 + [E_t[torch.from_numpy(gt_6[5]).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)]

        # Precompute Clean_GT, NoiseFree_s1to6 (upper bound), and Prior_Only (s1..5 -> AR 6..10) ONCE per image!
        img_nf_s6 = rollout_full_from_scale_embeddings(h_gt_6)
        img_prior_only = rollout_full_from_scale_embeddings(h_gt_5)

        # Evaluate SNR-independent anchors
        base_arms = [
            ("Clean_GT", "Anchor", 0, im_orig, x_gt_t[0]),
            ("NoiseFree_s1to6", "Anchor", 1092, t_to_pil(img_nf_s6), img_nf_s6),
            ("Prior_Only_s1to5", "RegimeA_432b", 0, t_to_pil(img_prior_only), img_prior_only),
        ]
        base_scores = eval_batch_images([a[3] for a in base_arms], [a[4] for a in base_arms], x_gt_t, emb_gt, r)
        for (aname, reg, ch_uses, _, _), sc in zip(base_arms, base_scores):
            if aname == "Clean_GT":
                sc["lpips_vs_gt"] = 0.0
                sc["dino_vs_gt"] = 1.0
            per_img_records.append(dict(
                image_id=r["image_id"], split_source=r["split_source"], target_cat=r["target_cat"],
                regime=reg, snr_db="NA", arm=aname, channel_uses=ch_uses, crc_pass=1, **sc
            ))

        # Precompute Scale-6 conditional prior logits & top-256 VAR ranking (shared error-free in Regime A!)
        s6_logits_t = torch.from_numpy(s6_prior_logits_all[ri].astype(np.float32)).to(device)  # (36, 4096)
        s6_logp_t = F.log_softmax(s6_logits_t, dim=-1)
        s6_probs_t = torch.exp(s6_logp_t)
        s6_pos_ent = (-torch.sum(s6_probs_t * s6_logp_t, dim=-1)).cpu().numpy()  # (36,) entropy per spatial token
        s6_top24_pos = np.argsort(-s6_pos_ent, kind="mergesort")[:24]  # deterministic highest-entropy 24 positions
        s6_rank_order = torch.argsort(s6_logits_t, dim=-1, descending=True).cpu().numpy()  # (36, 4096)
        s6_gt = gt_6[5]  # (36,)
        s6_gt_rank = np.array([int(np.where(s6_rank_order[p] == s6_gt[p])[0][0]) for p in range(36)], dtype=np.int64)
        # Map tail misses (rank >= 256) to rank 0 (VAR conditional prior argmax) instead of rank 255!
        s6_rank8 = np.where(s6_gt_rank < 256, s6_gt_rank, 0).astype(np.int64)
        s6_prior_argmax = s6_rank_order[:, 0]

        # Prepare Regime A & Regime B transmitted bit vectors
        s6_bits_nat = tokens_to_bits(s6_gt, B)               # 432 bits
        s6_bits_pca = tokens_to_bits(pca_inv_perm[s6_gt], B) # 432 bits
        s6_cw_top256 = polar_432.encode(tokens_to_bits(s6_rank8, 8))              # 432 coded bits!
        s6_cw_sub24 = polar_432.encode(tokens_to_bits(s6_gt[s6_top24_pos], B))    # 432 coded bits!

        e2e_gt_all = np.concatenate(gt_6)  # 91 tokens
        e2e_bits_nat = tokens_to_bits(e2e_gt_all, B)               # 1,092 bits
        e2e_bits_pca = tokens_to_bits(pca_inv_perm[e2e_gt_all], B) # 1,092 bits
        s1to5_bits = tokens_to_bits(np.concatenate(gt_6[:5]), B)   # 660 bits
        s1to4_bits = tokens_to_bits(np.concatenate(gt_6[:4]), B)   # 360 bits (1+4+9+16 = 30 tokens)
        e2e_cw_uep15 = polar_1092_s15.encode(s1to5_bits)           # 1,092 coded bits (R=0.619)
        e2e_cw_uep14 = polar_1092_s14.encode(s1to4_bits)           # 1,092 coded bits (R=0.344, rate-adapted for -2dB!)

        z_e2e = Z_all[ri]          # (1092,)
        z_s6 = z_e2e[660:1092]     # (432,)

        for snr_db in SNR_LIST:
            sigma = 1.0 / math.sqrt(2.0 * (10.0 ** (snr_db / 10.0)))
            snr_tag = f"{snr_db:+.1f}"

            # ---- REGIME A (Conditional Scale-6, EXACT 432 uses) ----
            # A1. Hard_Native
            y_a1 = (1.0 - 2.0 * s6_bits_nat.astype(np.float64)) + sigma * z_s6
            tok_a1 = bits_to_tokens((y_a1 < 0.0).astype(np.uint8), B)
            img_a1 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[torch.from_numpy(tok_a1).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])

            # A2. Hard_PCA2opt
            y_a2 = (1.0 - 2.0 * s6_bits_pca.astype(np.float64)) + sigma * z_s6
            tok_a2 = pca_perm[bits_to_tokens((y_a2 < 0.0).astype(np.uint8), B)]
            img_a2 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[torch.from_numpy(tok_a2).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])

            # A3 & A4. Joint_MAP_Native & Joint_MMSE_Native (paired on EXACT same y_a1!)
            y_a1_t = torch.from_numpy(y_a1.reshape(36, B).astype(np.float32)).to(device)
            ch_ll_nat = (y_a1_t @ bpsk_native_t.T) / float(sigma * sigma)
            post_nat_logits = s6_logp_t + ch_ll_nat
            tok_a3 = post_nat_logits.argmax(dim=-1)
            img_a3 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[tok_a3].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
            h_a4 = (F.softmax(post_nat_logits, dim=-1) @ E_t).transpose(0, 1).view(1, vae.Cvae, 6, 6)
            img_a4 = rollout_full_from_scale_embeddings(h_gt_5 + [h_a4])

            # A5. Joint_MMSE_PCA2opt (paired on EXACT same y_a2!)
            y_a2_t = torch.from_numpy(y_a2.reshape(36, B).astype(np.float32)).to(device)
            ch_ll_pca = (y_a2_t @ bpsk_pca_t.T) / float(sigma * sigma)
            h_a5 = (F.softmax(s6_logp_t + ch_ll_pca, dim=-1) @ E_t).transpose(0, 1).view(1, vae.Cvae, 6, 6)
            img_a5 = rollout_full_from_scale_embeddings(h_gt_5 + [h_a5])

            # A6. PolarSCL_Top256Rank (432 uses -> Polar-SCL(L=8) + soft prior fallback on CRC fail!)
            y_a6 = (1.0 - 2.0 * s6_cw_top256.astype(np.float64)) + sigma * z_s6
            hat_a6, crc_a6 = polar_432.decode_scl(2.0 * y_a6 / (sigma * sigma))
            crc_stats[("A6_PolarSCL_Top256Rank", snr_tag)][0] += int(crc_a6)
            crc_stats[("A6_PolarSCL_Top256Rank", snr_tag)][1] += 1
            if crc_a6:
                r8_hat = bits_to_tokens(hat_a6, 8)
                tok_a6 = np.array([s6_rank_order[p, r8_hat[p]] for p in range(36)], dtype=np.int64)
                img_a6 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[torch.from_numpy(tok_a6).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
            else:
                img_a6 = img_prior_only  # exact soft prior fallback (zero hallucinated bit-flip garbage!)

            # A7. PolarSCL_Subset24 (432 uses -> 24 highest-entropy tokens protected + 12 VAR prior!)
            y_a7 = (1.0 - 2.0 * s6_cw_sub24.astype(np.float64)) + sigma * z_s6
            hat_a7, crc_a7 = polar_432.decode_scl(2.0 * y_a7 / (sigma * sigma))
            crc_stats[("A7_PolarSCL_Subset24", snr_tag)][0] += int(crc_a7)
            crc_stats[("A7_PolarSCL_Subset24", snr_tag)][1] += 1
            if crc_a7:
                tok_a7 = s6_prior_argmax.copy()
                tok_a7[s6_top24_pos] = bits_to_tokens(hat_a7, B)
                img_a7 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[torch.from_numpy(tok_a7).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
            else:
                img_a7 = img_prior_only

            # ---- REGIME B (End-to-End Noisy Prefix s1..6, EXACT 1,092 uses!) ----
            # B1. E2E_Hard_Native
            y_b1 = (1.0 - 2.0 * e2e_bits_nat.astype(np.float64)) + sigma * z_e2e
            tok_b1 = bits_to_tokens((y_b1 < 0.0).astype(np.uint8), B)
            h_b1 = []
            off = 0
            for si in range(6):
                pn = PNS[si]
                t_s = tok_b1[off : off + pn * pn]; off += pn * pn
                h_b1.append(E_t[torch.from_numpy(t_s).long().to(device)].transpose(0, 1).view(1, vae.Cvae, pn, pn))
            img_b1 = rollout_full_from_scale_embeddings(h_b1)

            # B2. E2E_Hard_PCA2opt
            y_b2 = (1.0 - 2.0 * e2e_bits_pca.astype(np.float64)) + sigma * z_e2e
            tok_b2 = pca_perm[bits_to_tokens((y_b2 < 0.0).astype(np.uint8), B)]
            h_b2 = []
            off = 0
            for si in range(6):
                pn = PNS[si]
                t_s = tok_b2[off : off + pn * pn]; off += pn * pn
                h_b2.append(E_t[torch.from_numpy(t_s).long().to(device)].transpose(0, 1).view(1, vae.Cvae, pn, pn))
            img_b2 = rollout_full_from_scale_embeddings(h_b2)

            # B3 & B4. E2E_Seq_MMSE_Native & E2E_Seq_MMSE_PCA2opt
            img_b3 = e2e_sequential_mmse_rollout(gt_6, z_e2e, sigma, use_pca=False)
            img_b4 = e2e_sequential_mmse_rollout(gt_6, z_e2e, sigma, use_pca=True)

            # B5. E2E_UEP_PolarSCL_s1to5 (1,092 uses, R=0.619 -> protect ALL s1..5 coarse prefix, drop s6 -> AR 6..10!)
            y_b5 = (1.0 - 2.0 * e2e_cw_uep15.astype(np.float64)) + sigma * z_e2e
            hat_b5, crc_b5 = polar_1092_s15.decode_scl(2.0 * y_b5 / (sigma * sigma))
            crc_stats[("B5_E2E_UEP_PolarSCL_s1to5", snr_tag)][0] += int(crc_b5)
            crc_stats[("B5_E2E_UEP_PolarSCL_s1to5", snr_tag)][1] += 1
            if crc_b5:
                tok_b5 = bits_to_tokens(hat_b5, B)
                h_b5 = []
                off = 0
                for si in range(5):
                    pn = PNS[si]
                    t_s = tok_b5[off : off + pn * pn]; off += pn * pn
                    h_b5.append(E_t[torch.from_numpy(t_s).long().to(device)].transpose(0, 1).view(1, vae.Cvae, pn, pn))
                img_b5 = rollout_full_from_scale_embeddings(h_b5)
            else:
                img_b5 = rollout_full_from_scale_embeddings([])

            # B6. E2E_UEP_PolarSCL_s1to4 (1,092 uses, R=0.344 -> rate-adapted strong protection of s1..4 even at -2 dB -> AR 5..10!)
            y_b6 = (1.0 - 2.0 * e2e_cw_uep14.astype(np.float64)) + sigma * z_e2e
            hat_b6, crc_b6 = polar_1092_s14.decode_scl(2.0 * y_b6 / (sigma * sigma))
            crc_stats[("B6_E2E_UEP_PolarSCL_s1to4", snr_tag)][0] += int(crc_b6)
            crc_stats[("B6_E2E_UEP_PolarSCL_s1to4", snr_tag)][1] += 1
            if crc_b6:
                tok_b6 = bits_to_tokens(hat_b6, B)
                h_b6 = []
                off = 0
                for si in range(4):
                    pn = PNS[si]
                    t_s = tok_b6[off : off + pn * pn]; off += pn * pn
                    h_b6.append(E_t[torch.from_numpy(t_s).long().to(device)].transpose(0, 1).view(1, vae.Cvae, pn, pn))
                img_b6 = rollout_full_from_scale_embeddings(h_b6)
            else:
                img_b6 = rollout_full_from_scale_embeddings([])

            arm_pack = [
                ("A1_Hard_Native", "RegimeA_432b", 432, 1, img_a1),
                ("A2_Hard_PCA2opt", "RegimeA_432b", 432, 1, img_a2),
                ("A3_Joint_MAP_Native", "RegimeA_432b", 432, 1, img_a3),
                ("A4_Joint_MMSE_Native", "RegimeA_432b", 432, 1, img_a4),
                ("A5_Joint_MMSE_PCA2opt", "RegimeA_432b", 432, 1, img_a5),
                ("A6_PolarSCL_Top256Rank", "RegimeA_432b", 432, int(crc_a6), img_a6),
                ("A7_PolarSCL_Subset24", "RegimeA_432b", 432, int(crc_a7), img_a7),
                ("B1_E2E_Hard_Native", "RegimeB_1092b", 1092, 1, img_b1),
                ("B2_E2E_Hard_PCA2opt", "RegimeB_1092b", 1092, 1, img_b2),
                ("B3_E2E_Seq_MMSE_Native", "RegimeB_1092b", 1092, 1, img_b3),
                ("B4_E2E_Seq_MMSE_PCA2opt", "RegimeB_1092b", 1092, 1, img_b4),
                ("B5_E2E_UEP_PolarSCL_s1to5", "RegimeB_1092b", 1092, int(crc_b5), img_b5),
                ("B6_E2E_UEP_PolarSCL_s1to4", "RegimeB_1092b", 1092, int(crc_b6), img_b6),
            ]
            pils_b = [t_to_pil(x[4]) for x in arm_pack]
            tens_b = [x[4] for x in arm_pack]
            sc_list = eval_batch_images(pils_b, tens_b, x_gt_t, emb_gt, r)
            for (aname, reg, ch_uses, crc_f, _), sc in zip(arm_pack, sc_list):
                per_img_records.append(dict(
                    image_id=r["image_id"], split_source=r["split_source"], target_cat=r["target_cat"],
                    regime=reg, snr_db=snr_tag, arm=aname, channel_uses=ch_uses, crc_pass=crc_f, **sc
                ))

        if (ri + 1) % 16 == 0:
            print(f"  [R50-V1] Completed {ri+1}/128 images at {time.monotonic()-T0:.1f}s", flush=True)

    # Save complete raw per-image CSV!
    with (OUT_DIR / "r50_v1_per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_records[0].keys()))
        w.writeheader()
        w.writerows(per_img_records)

    # Aggregate statistics, paired transitions, exact McNemar p-values & 10,000-draw paired bootstrap CIs!
    rng_b = np.random.default_rng(BOOT_SEED)
    bidx = rng_b.integers(0, 128, size=(BOOT_DRAWS, 128), dtype=np.int32)
    bw = np.zeros((BOOT_DRAWS, 128), dtype=np.float64)
    for bi in range(BOOT_DRAWS):
        np.add.at(bw[bi], bidx[bi], 1.0 / 128.0)

    by_key = defaultdict(dict)  # (snr, arm) -> {image_id: rec}
    for rec in per_img_records:
        by_key[(rec["snr_db"], rec["arm"])][rec["image_id"]] = rec
    ordered_ids = [r["image_id"] for r in ds]

    def _agg_arm(snr_tag: str, arm: str) -> dict:
        recs = [by_key[(snr_tag, arm)][iid] for iid in ordered_ids]
        def _m_ci(col):
            v = np.array([x[col] for x in recs], dtype=np.float64)
            dr = bw @ v
            lo, hi = np.quantile(dr, [0.025, 0.975], method="linear")
            return dict(mean=float(np.mean(v)), ci95=[float(lo), float(hi)])
        return dict(
            n=128,
            crc_pass_rate=float(np.mean([x["crc_pass"] for x in recs])),
            yn_pair=_m_ci("yn_pair_ok"),
            yn_pos=_m_ci("yn_pos_ok"),
            yn_neg=_m_ci("yn_neg_ok"),
            mcq=_m_ci("mcq_ok"),
            lpips=_m_ci("lpips_vs_gt"),
            dino=_m_ci("dino_vs_gt"),
        )

    def _paired_contrast(snr_a: str, arm_a: str, snr_b: str, arm_b: str) -> dict:
        ra = [by_key[(snr_a, arm_a)][iid] for iid in ordered_ids]
        rb = [by_key[(snr_b, arm_b)][iid] for iid in ordered_ids]
        ya = np.array([x["yn_pair_ok"] for x in ra], dtype=np.int64)
        yb = np.array([x["yn_pair_ok"] for x in rb], dtype=np.int64)
        w2c = int(np.sum((yb == 0) & (ya == 1)))  # fixed by A over B
        c2w = int(np.sum((yb == 1) & (ya == 0)))  # broken by A vs B
        p_mcn = float(binomtest(min(w2c, c2w), w2c + c2w, 0.5).pvalue) if (w2c + c2w) > 0 else 1.0
        d_yn = (ya - yb).astype(np.float64)
        lo_y, hi_y = np.quantile(bw @ d_yn, [0.025, 0.975], method="linear")

        d_lp = np.array([ra[i]["lpips_vs_gt"] - rb[i]["lpips_vs_gt"] for i in range(128)], dtype=np.float64)
        lo_l, hi_l = np.quantile(bw @ d_lp, [0.025, 0.975], method="linear")
        return dict(
            pair=f"{arm_a} - {arm_b}",
            yn_pair_diff=float(np.mean(d_yn)),
            yn_pair_ci95=[float(lo_y), float(hi_y)],
            wrong_to_fixed=w2c, clean_to_wrong=c2w, net=w2c - c2w,
            mcnemar_p=p_mcn,
            lpips_diff=float(np.mean(d_lp)),
            lpips_ci95=[float(lo_l), float(hi_l)],
        )

    agg_summary = {}
    for (snr_tag, arm) in sorted(by_key.keys()):
        agg_summary[f"{snr_tag}__{arm}"] = _agg_arm(snr_tag, arm)

    contrasts = {}
    for snr_db in SNR_LIST:
        st = f"{snr_db:+.1f}"
        contrasts[st] = [
            _paired_contrast(st, "A5_Joint_MMSE_PCA2opt", st, "A1_Hard_Native"),
            _paired_contrast(st, "A5_Joint_MMSE_PCA2opt", st, "A4_Joint_MMSE_Native"),
            _paired_contrast(st, "A5_Joint_MMSE_PCA2opt", "NA", "Prior_Only_s1to5"),
            _paired_contrast(st, "A6_PolarSCL_Top256Rank", st, "A5_Joint_MMSE_PCA2opt"),
            _paired_contrast(st, "A6_PolarSCL_Top256Rank", st, "A1_Hard_Native"),
            _paired_contrast(st, "A7_PolarSCL_Subset24", st, "A5_Joint_MMSE_PCA2opt"),
            _paired_contrast(st, "B4_E2E_Seq_MMSE_PCA2opt", st, "B1_E2E_Hard_Native"),
            _paired_contrast(st, "B4_E2E_Seq_MMSE_PCA2opt", st, "B3_E2E_Seq_MMSE_Native"),
            _paired_contrast(st, "B5_E2E_UEP_PolarSCL_s1to5", st, "B4_E2E_Seq_MMSE_PCA2opt"),
            _paired_contrast(st, "B6_E2E_UEP_PolarSCL_s1to4", st, "B4_E2E_Seq_MMSE_PCA2opt"),
            _paired_contrast(st, "B5_E2E_UEP_PolarSCL_s1to5", st, "B1_E2E_Hard_Native"),
            _paired_contrast(st, "B6_E2E_UEP_PolarSCL_s1to4", st, "B1_E2E_Hard_Native"),
        ]

    wall_s = time.monotonic() - T0
    summary = dict(
        experiment="R50-V1",
        status="COMPLETE",
        dataset_audit=ds_audit,
        pca_2opt_d1_sq_l2=round(pca_d1, 6),
        stage1_conditional_entropy=ent_rows,
        stage1_s6_topk_recall={str(k): round(float(np.mean(v)), 5) for k, v in top_k_hits_s6.items()},
        stage1_s6_arith_bits=dict(
            mean=round(float(s6_arith_bits_per_img.mean()), 2),
            std=round(float(s6_arith_bits_per_img.std(ddof=1)), 2),
            pct_le_288b=round(float(np.mean(s6_arith_bits_per_img <= 288.0)), 4),
            pct_le_324b=round(float(np.mean(s6_arith_bits_per_img <= 324.0)), 4),
        ),
        polar_crc_stats={f"{k[0]}@{k[1]}": dict(passed=v[0], total=v[1], rate=round(v[0] / max(v[1], 1), 4)) for k, v in crc_stats.items()},
        aggregate=agg_summary,
        key_contrasts=contrasts,
        vram_peak_gib=dict(
            allocated=round(float(torch.cuda.max_memory_allocated()) / 1024 ** 3, 3),
            reserved=round(float(torch.cuda.max_memory_reserved()) / 1024 ** 3, 3),
        ),
        compute=dict(wall_seconds=round(wall_s, 3), gpu_minutes=round(wall_s / 60.0, 4)),
    )
    (OUT_DIR / "r50_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"R50_V1_ALL_COMPLETE in {wall_s:.2f}s ({wall_s/60.0:.4f} GPU-min) | vram={summary['vram_peak_gib']}", flush=True)


if __name__ == "__main__":
    main()
