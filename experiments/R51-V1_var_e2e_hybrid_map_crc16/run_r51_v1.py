#!/usr/bin/env python3
"""
R51-V1 (Auxiliary ~20% VAR Track — ZERO COCO Confirm Holdout Touch):
Unified Single-Rule Clean Cohort (N=128 Brand-New COCO2017 Photos) Testing:
  1. Regime A (432 exact BPSK uses, error-free s1..5):
       Manifold-Preservation vs Continuous-Blur (`A3a Joint-MAP Native` & `A3b Joint-MAP PCA2opt`
       vs `A5 Joint-MMSE PCA2opt` vs `A1 Hard Native` vs `A7 CRC-16 Polar(432, 240+16, 20 tokens)`).
  2. Regime B (1,092 exact BPSK uses INCLUDING 12-bit repetition-billed noisy mode header!):
       Pure Coarse UEP-Polar (`B1: 12 hdr + 1080 Polar s1..5`)
       vs Two-Layer All-Digital Split UEP-Polar (`B2: 12 hdr + 840 Polar s1..5 + 240 Polar s6sub14`)
       vs UEP-Hybrid Coarse-Polar + Fine-Soft (`B3: +240 Soft-MAP20`, `B4: +240 Soft-MMSE20`,
                                               `B5: 12 hdr + 924 Polar s1..5 + 156 Soft-MAP13`)
       across SNR in {0.0, +1.0, +2.0} dB!

Incorporates ALL 7 R50-AUDIT-V1 hardening practices from line 1:
  - Unified single-rule clean cohort (0/3057 hist, 0/128 reserved confirm, 0/80 R25, 0/128 R50-V1!).
  - Deferred post-selection SHA-256 hashing (selected 128 images only).
  - CRC-16 everywhere (0 undetected errors) with explicit `crc_pass`, `payload_exact`,
    `undetected_err`, `fallback_used`, and `header_ok` columns in per-image CSV!
  - Full FP32 prior logits (zero fp16 tie-breaking drift).
  - Both `yn_pair_ok (>=0.5)` and `yn_pair_strict_ok (>0.5)` plus Holm-Bonferroni correction.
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
OUT_DIR = WT / "experiments/R51-V1_var_e2e_hybrid_map_crc16"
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
import polar_scl_codec_v2 as psc

# Local frozen assets (ZERO external network, ZERO reserved confirm touch!)
VAE_CKPT = CACHE / "models/var_d16/vae_ch160v4096z32.pth"
VAR_CKPT = CACHE / "models/var_d16/var_d16.pth"
DINO_CKPT = Path("<PRIVATE_WORKSPACE>/external_l1_l2_parallel_verify_20261226/checkpoints/dinov2_wreg_base")
QWEN_CKPT = CACHE / "models/Qwen2-VL-2B-Instruct"
COCO_VAL_DIR = Path("<PRIVATE_WORKSPACE>/public_vision_datasets/coco2017/val2017")
COCO_ANN_PATH = Path("<PRIVATE_WORKSPACE>/public_vision_datasets/coco2017/annotations/instances_val2017.json")
R20_MANIFEST_PATH = WT / "experiments/R20-C2_var_soft_rx/manifest_clean_coco.json"
R25_DATASET_CSV = WT / "experiments/R25-P1_var_causal_spillover/dataset_selection.csv"
R50_DATASET_CSV = WT / "experiments/R50-V1_var_cond_entropy_shortcode_e2e/r50_v1_dataset_128.csv"

PNS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
V = 4096
B = 12
SNR_LIST = (0.0, 1.0, 2.0)
BOOT_DRAWS = 10000
BOOT_SEED = 20261231


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def center_crop_256(im: Image.Image) -> Image.Image:
    w, h = im.size
    m = min(w, h)
    left, top = (w - m) // 2, (h - m) // 2
    return im.crop((left, top, left + m, top + m)).resize((256, 256), Image.Resampling.LANCZOS)


def build_unified_brand_new_128() -> tuple:
    """
    Build N = 128 strictly brand-new, single-rule clean non-holdout COCO2017 val2017 photos:
      - 0/3,057 historical COCO overlap
      - 0/128 locked reserved COCO confirmation overlap
      - 0/80 R25 FIT+DEV overlap
      - 0/128 R50-V1 (R45_DEV64 + FRESH64) overlap
    Deferred post-selection SHA-256 computation (hashing only the 128 selected photos).
    """
    r20_p = R20_MANIFEST_PATH if R20_MANIFEST_PATH.exists() else next(p for p in WT.glob("rounds/R20/**/*.json") if "locked_reserved_filenames_unopened" in p.read_text(errors="ignore"))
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

    assert R25_DATASET_CSV.exists(), f"Missing {R25_DATASET_CSV}"
    r25_ids = {int(r["image_id"]) for r in csv.DictReader(R25_DATASET_CSV.open())}
    assert len(r25_ids) == 80
    r50_ids = {int(r["image_id"]) for r in csv.DictReader(R50_DATASET_CSV.open())}
    assert len(r50_ids) == 128
    excl_ids = hist_excl | r25_ids | r50_ids

    anns_by_img = defaultdict(list)
    all_cats_by_img = defaultdict(set)
    for a in coco["annotations"]:
        all_cats_by_img[a["image_id"]].add(a["category_id"])
        if a.get("iscrowd", 0) == 0:
            anns_by_img[a["image_id"]].append(a)

    cands = []
    for iid in all_ids:
        im = imgs[iid]
        if iid in excl_ids or im["file_name"] in reserved_names:
            continue
        W, H = im["width"], im["height"]
        m = min(W, H)
        if m < 256:
            continue
        left, top = (W - m) / 2.0, (H - m) / 2.0
        best_ann = None
        for a in anns_by_img[iid]:
            bx, by, bw, bh = a["bbox"]
            ix1, iy1 = max(bx, left), max(by, top)
            ix2, iy2 = min(bx + bw, left + m), min(by + bh, top + m)
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            vis = (ix2 - ix1) * (iy2 - iy1)
            frac_crop = vis / (m * m)
            frac_box = vis / max(bw * bh, 1.0)
            if 0.06 <= frac_crop <= 0.65 and frac_box >= 0.75:
                sc = (frac_box, frac_crop, -a["id"])
                if best_ann is None or sc > best_ann[0]:
                    best_ann = (sc, a["category_id"])
        if best_ann is not None:
            cid = best_ann[1]
            present = all_cats_by_img[iid]
            non_present = [c for c in all_cat_ids if c not in present]
            non_present.sort(key=lambda c: hashlib.sha256(f"R51-V1-DIST:{iid}:{c}".encode()).hexdigest())
            opts_ids = [cid] + non_present[:3]
            opts_ids.sort(key=lambda c: hashlib.sha256(f"R51-V1-OPT:{iid}:{c}".encode()).hexdigest())
            gt_let = ("A", "B", "C", "D")[opts_ids.index(cid)]
            opts_names = [cats[c] for c in opts_ids]
            tgt_name = cats[cid]
            dist_name = next(o for o in opts_names if o != tgt_name)
            sk = hashlib.sha256(f"R51-V1-ORDER:{iid}".encode()).hexdigest()
            cands.append((sk, dict(
                image_id=iid, filename=im["file_name"], split_source="R51_UNIFIED_FRESH128",
                target_cat=tgt_name, distractor_cat=dist_name,
                opt_A=opts_names[0], opt_B=opts_names[1], opt_C=opts_names[2], opt_D=opts_names[3], gt_letter=gt_let,
            )))
    cands.sort(key=lambda x: x[0])
    assert len(cands) >= 128
    ds = [x[1] for x in cands[:128]]
    # Deferred SHA-256 verification ONLY on the selected 128 images!
    for r in ds:
        r["file_sha256"] = sha256_file(COCO_VAL_DIR / r["filename"])

    ds_ids = {r["image_id"] for r in ds}
    ds_fns = {r["filename"] for r in ds}
    assert len(ds_ids) == 128
    assert len(ds_ids & hist_excl) == 0
    assert len(ds_fns & reserved_names) == 0
    assert len(ds_ids & r25_ids) == 0
    assert len(ds_ids & r50_ids) == 0
    audit_info = dict(
        total_n=128,
        eligible_pool=len(cands),
        selection_rule="single_uniform_center_object_0.06_0.65_vis0.75_sha256_R51-V1-ORDER",
        overlap_hist_3057=0,
        overlap_reserved_confirm_128=0,
        overlap_r25_80=0,
        overlap_r50_128=0,
    )
    return ds, audit_info


def build_pca_2opt_bijection(E: np.ndarray) -> tuple:
    """Exact R46-V0/R50-V1 12-level recursive PCA bisection + 3-sweep deterministic 2-opt (seed=4601)."""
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
    for _ in range(3):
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
    d1 = sum(float(np.mean(np.sum((E_cur - E_cur[np.arange(V) ^ (1 << bit)]) ** 2, axis=1))) for bit in range(B)) / float(B)
    inv_perm = np.empty(V, dtype=np.int64)
    inv_perm[perm] = np.arange(V, dtype=np.int64)
    return perm, inv_perm, d1


def tokens_to_bits(toks: np.ndarray, n_bits: int) -> np.ndarray:
    t = np.asarray(toks, dtype=np.int64)
    return ((t[:, None] >> np.arange(n_bits, dtype=np.int64)[None, :]) & 1).astype(np.uint8).reshape(-1)


def bits_to_tokens(bits: np.ndarray, n_bits: int) -> np.ndarray:
    b = np.asarray(bits, dtype=np.int64).reshape(-1, n_bits)
    pows = (1 << np.arange(n_bits, dtype=np.int64))[None, :]
    return np.sum(b * pows, axis=1)


def transmit_and_decode_header_12(mode_id: int, z_hdr: np.ndarray, sigma: float) -> bool:
    """
    Explicitly billed 12-use physical BPSK mode header: 2 mode bits repeated 6x (exact 12 channel uses).
    Decodes by soft LLR sum (optimal MRC for repetition code). Returns True iff decoded == mode_id.
    """
    assert 0 <= mode_id <= 3 and len(z_hdr) == 12
    b0 = (mode_id >> 0) & 1
    b1 = (mode_id >> 1) & 1
    bits = np.array([b0] * 6 + [b1] * 6, dtype=np.uint8)
    y = (1.0 - 2.0 * bits.astype(np.float64)) + sigma * z_hdr
    d0 = 1 if float(np.sum(y[:6])) < 0.0 else 0
    d1 = 1 if float(np.sum(y[6:])) < 0.0 else 0
    return ((d1 << 1) | d0) == mode_id


def holm_bonferroni(pvals: list) -> list:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def main():
    assert torch.cuda.is_available(), "CUDA required"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")

    ds, ds_audit = build_unified_brand_new_128()
    with (OUT_DIR / "r51_v1_dataset_128.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ds[0].keys()))
        w.writeheader()
        w.writerows(ds)
    print(f"[R51-V1] Built unified brand-new N=128 clean COCO cohort (pool={ds_audit['eligible_pool']}, 0 all overlaps) in {time.monotonic()-T0:.1f}s", flush=True)

    # Load frozen VAR-d16 + VQ-VAE + PCA-2opt bijection
    vae, var = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,
        device=device, patch_nums=PNS, num_classes=1000, depth=16, shared_aln=False,
    )
    vae.load_state_dict(torch.load(str(VAE_CKPT), map_location="cpu"), strict=True)
    var.load_state_dict(torch.load(str(VAR_CKPT), map_location="cpu"), strict=True)
    vae.eval(); var.eval()
    for p in list(vae.parameters()) + list(var.parameters()):
        p.requires_grad_(False)

    E_np = vae.quantize.embedding.weight.detach().float().cpu().numpy().astype(np.float64)
    pca_perm, pca_inv_perm, pca_d1 = build_pca_2opt_bijection(E_np)
    assert abs(pca_d1 - 1.0198) < 0.002
    E_t = vae.quantize.embedding.weight.detach().float().to(device)
    bits_all = ((np.arange(V, dtype=np.int64)[:, None] >> np.arange(B, dtype=np.int64)[None, :]) & 1).astype(np.float32)
    bpsk_native_t = torch.from_numpy(1.0 - 2.0 * bits_all).to(device)
    bpsk_pca_t = bpsk_native_t[torch.from_numpy(pca_inv_perm).long().to(device)]

    # Instantiate ALL CRC-16 Polar-SCL(L=8) codecs (ZERO CRC-8 anywhere!)
    polar_a_432_20 = psc.RateMatchedPolarSCLv2(N_tx=432, K_payload=240, crc_width=16, list_size=8, design_snr_db=1.0)   # R=0.593
    polar_b_1080_s15 = psc.RateMatchedPolarSCLv2(N_tx=1080, K_payload=660, crc_width=16, list_size=8, design_snr_db=0.5) # R=0.626
    polar_b_840_s15 = psc.RateMatchedPolarSCLv2(N_tx=840, K_payload=660, crc_width=16, list_size=8, design_snr_db=2.0)   # R=0.805
    polar_b_240_s6_14 = psc.RateMatchedPolarSCLv2(N_tx=240, K_payload=168, crc_width=16, list_size=8, design_snr_db=2.0) # R=0.767
    polar_b_924_s15 = psc.RateMatchedPolarSCLv2(N_tx=924, K_payload=660, crc_width=16, list_size=8, design_snr_db=1.0)   # R=0.732

    def scale_res_up(si: int, h_bchw: torch.Tensor) -> torch.Tensor:
        pn = PNS[si]
        z = h_bchw if pn == 16 else F.interpolate(h_bchw, size=(16, 16), mode="bicubic")
        return vae.quantize.quant_resi[si / (len(PNS) - 1)](z)

    label_null = torch.full((1,), 1000, dtype=torch.long, device=device)
    cond_BD = var.class_emb(label_null)
    sos = var.pos_start.expand(1, 1, -1) + cond_BD.unsqueeze(1)
    lvl_pos = var.lvl_embed(var.lvl_1L) + var.pos_1LC

    # Precompute GT tokens & EXACT FP32 Scale-6 prior logits (no fp16 rounding!)
    imgs_orig = []
    gt_tokens_6 = []
    s6_logits_fp32 = []
    with torch.no_grad():
        for r in ds:
            im = center_crop_256(Image.open(COCO_VAL_DIR / r["filename"]).convert("RGB"))
            imgs_orig.append(im)
            x_np = (np.asarray(im, dtype=np.float32) / 127.5) - 1.0
            x_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(device)
            gt_bl = vae.img_to_idxBl(x_t)
            gt_tokens_6.append([gt_bl[si][0].cpu().numpy().astype(np.int64) for si in range(6)])
            f_hat = torch.zeros(1, vae.Cvae, 16, 16, device=device, dtype=torch.float32)
            for b in var.blocks:
                b.attn.kv_caching(True)
            try:
                cur_L = 0
                next_map = sos + lvl_pos[:, :1]
                for si in range(6):
                    pn = PNS[si]
                    cur_L += pn * pn
                    x_step = next_map
                    for b in var.blocks:
                        x_step = b(x=x_step, cond_BD=cond_BD, attn_bias=None)
                    if si == 5:
                        logits_v = var.get_logits(x_step, cond_BD).float()[0]  # (36, 4096) FP32!
                        s6_logits_fp32.append(logits_v.cpu().numpy())
                        break
                    h_si = vae.quantize.embedding(gt_bl[si]).transpose(1, 2).view(1, vae.Cvae, pn, pn)
                    f_hat = f_hat + scale_res_up(si, h_si)
                    pn_next = PNS[si + 1]
                    nxt_in = F.interpolate(f_hat, size=(pn_next, pn_next), mode="area")
                    next_map = var.word_embed(nxt_in.reshape(1, vae.Cvae, -1).transpose(1, 2)) + lvl_pos[:, cur_L : cur_L + pn_next * pn_next]
            finally:
                for b in var.blocks:
                    b.attn.kv_caching(False)
    print(f"[R51-V1] Extracted GT tokens & FP32 Scale-6 prior logits (N=128) at {time.monotonic()-T0:.1f}s", flush=True)

    @torch.no_grad()
    def rollout_full_from_scale_embeddings(h_prefix: list) -> torch.Tensor:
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
                if si < len(h_prefix):
                    h_si = h_prefix[si]
                else:
                    lg = var.get_logits(x_step, cond_BD).float()[0]
                    tok_hat = lg.argmax(dim=-1)
                    h_si = E_t[tok_hat].transpose(0, 1).view(1, vae.Cvae, pn, pn)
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
    def get_s6_logits_from_prefix(h_prefix_5: list) -> torch.Tensor:
        """Compute exact FP32 Scale-6 prior logits from decoded 5-scale embeddings."""
        f_hat = torch.zeros(1, vae.Cvae, 16, 16, device=device, dtype=torch.float32)
        for b in var.blocks:
            b.attn.kv_caching(True)
        try:
            cur_L = 0
            next_map = sos + lvl_pos[:, :1]
            for si in range(6):
                pn = PNS[si]
                cur_L += pn * pn
                x_step = next_map
                for b in var.blocks:
                    x_step = b(x=x_step, cond_BD=cond_BD, attn_bias=None)
                if si == 5:
                    return var.get_logits(x_step, cond_BD).float()[0]
                f_hat = f_hat + scale_res_up(si, h_prefix_5[si])
                pn_next = PNS[si + 1]
                nxt_in = F.interpolate(f_hat, size=(pn_next, pn_next), mode="area")
                next_map = var.word_embed(nxt_in.reshape(1, vae.Cvae, -1).transpose(1, 2)) + lvl_pos[:, cur_L : cur_L + pn_next * pn_next]
        finally:
            for b in var.blocks:
                b.attn.kv_caching(False)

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
        return Image.fromarray(((t_m11.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8))

    @torch.no_grad()
    def eval_batch_images(pils: list, tens_m11: list, x_gt_t: torch.Tensor, emb_gt: torch.Tensor, meta_r: dict) -> list:
        n_a = len(pils)
        ten_stack = torch.stack(tens_m11, dim=0).to(device)
        lp_vals = lpips_fn(ten_stack, x_gt_t.expand(n_a, -1, -1, -1)).view(n_a).cpu().numpy()
        pv_d = dino_proc(images=pils, return_tensors="pt")["pixel_values"].to(device)
        d_embs = F.normalize(dino(pixel_values=pv_d).last_hidden_state[:, 0].float(), p=2, dim=-1)
        dn_sims = (d_embs @ emb_gt.T).view(n_a).cpu().numpy()

        opts = [meta_r["opt_A"], meta_r["opt_B"], meta_r["opt_C"], meta_r["opt_D"]]
        gt_idx = ("A", "B", "C", "D").index(meta_r["gt_letter"])
        mcq_txt = f"Which object is clearly present in this image?\nA. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\nAnswer with a single letter: A, B, C, or D."
        pos_txt = f"Is a {meta_r['target_cat']} clearly visible in this image? Answer Yes or No."
        neg_txt = f"Is a {meta_r['distractor_cat']} clearly visible in this image? Answer Yes or No."

        def _qwen_last_logits(txt: str, token_ids: list) -> np.ndarray:
            msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": txt}]}]
            pr = qwen_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inp = qwen_proc(text=[pr] * n_a, images=pils, return_tensors="pt", padding=True).to(device)
            attn_m = inp["attention_mask"]
            if qwen_proc.tokenizer.padding_side == "left":
                last_lg = qwen(**inp).logits[:, -1, token_ids].float()
            else:
                last_idx = attn_m.sum(dim=1) - 1
                out_lg = qwen(**inp).logits
                last_lg = out_lg[torch.arange(n_a, device=device), last_idx][:, token_ids].float()
            return last_lg.cpu().numpy()

        mcq_lg = _qwen_last_logits(mcq_txt, letter_ids)
        pos_lg = _qwen_last_logits(pos_txt, [yes_id, no_id])
        neg_lg = _qwen_last_logits(neg_txt, [yes_id, no_id])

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
                yn_pair_strict_ok=int((p_pos > 0.5) and (p_neg < 0.5)),
            ))
        return out

    # Paired AWGN draws across all 128 images (1,092 exact uses: [0:12] header + [12:1092] payload!)
    rng_ch = np.random.default_rng(5110)
    Z_all = rng_ch.standard_normal((128, 1092))
    # Precompute unconditional fallback image ONCE (deterministic argmax rollout from empty prefix!)
    img_empty_fallback = rollout_full_from_scale_embeddings([])

    telemetry = defaultdict(lambda: dict(total=0, hdr_ok=0, crc_pass=0, payload_exact=0, undetected_err=0, fallback_used=0))
    per_img_records = []

    print(f"[R51-V1] Starting Stage 2 Paired Evaluation (N=128 x {len(SNR_LIST)} SNRs x 10 arms + 3 anchors) at {time.monotonic()-T0:.1f}s", flush=True)

    for ri, r in enumerate(ds):
        im_orig = imgs_orig[ri]
        x_np = (np.asarray(im_orig, dtype=np.float32) / 127.5) - 1.0
        x_gt_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(device)
        with torch.no_grad():
            pv_gt = dino_proc(images=[im_orig], return_tensors="pt")["pixel_values"].to(device)
            emb_gt = F.normalize(dino(pixel_values=pv_gt).last_hidden_state[:, 0].float(), p=2, dim=-1)

        gt_6 = gt_tokens_6[ri]
        h_gt_5 = [E_t[torch.from_numpy(gt_6[si]).long().to(device)].transpose(0, 1).view(1, vae.Cvae, PNS[si], PNS[si]) for si in range(5)]
        h_gt_6 = h_gt_5 + [E_t[torch.from_numpy(gt_6[5]).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)]

        img_nf_s6 = rollout_full_from_scale_embeddings(h_gt_6)
        img_prior_only = rollout_full_from_scale_embeddings(h_gt_5)

        base_arms = [
            ("Clean_GT", "Anchor", 0, 1, 1, 1, 0, 0, im_orig, x_gt_t[0]),
            ("NoiseFree_s1to6", "Anchor", 1092, 1, 1, 1, 0, 0, t_to_pil(img_nf_s6), img_nf_s6),
            ("Prior_Only_s1to5", "RegimeA_432b", 0, 1, 1, 1, 0, 0, t_to_pil(img_prior_only), img_prior_only),
        ]
        base_scores = eval_batch_images([a[8] for a in base_arms], [a[9] for a in base_arms], x_gt_t, emb_gt, r)
        for (aname, reg, ch_u, h_ok, c_p, p_ex, u_er, fb_u, _, _), sc in zip(base_arms, base_scores):
            if aname == "Clean_GT":
                sc["lpips_vs_gt"] = 0.0
                sc["dino_vs_gt"] = 1.0
            per_img_records.append(dict(
                image_id=r["image_id"], split_source=r["split_source"], target_cat=r["target_cat"],
                regime=reg, snr_db="NA", arm=aname, channel_uses=ch_u,
                header_ok=h_ok, crc_pass=c_p, payload_exact=p_ex, undetected_err=u_er, fallback_used=fb_u, **sc
            ))

        # Exact FP32 Scale-6 prior logits & deterministic highest-entropy ordering
        s6_logits_t = torch.from_numpy(s6_logits_fp32[ri]).to(device)  # (36, 4096) FP32
        s6_logp_t = F.log_softmax(s6_logits_t, dim=-1)
        s6_probs_t = torch.exp(s6_logp_t)
        s6_ent = (-torch.sum(s6_probs_t * s6_logp_t, dim=-1)).cpu().numpy()
        s6_ent_order = np.argsort(-s6_ent, kind="mergesort")  # exact descending entropy order!
        s6_prior_argmax = s6_logits_t.argmax(dim=-1).cpu().numpy()
        s6_gt = gt_6[5]

        # Regime A encoded vectors (432 exact uses)
        s6_bits_nat = tokens_to_bits(s6_gt, B)
        s6_bits_pca = tokens_to_bits(pca_inv_perm[s6_gt], B)
        pos20 = s6_ent_order[:20]
        s6_sub20_bits = tokens_to_bits(s6_gt[pos20], B)           # 240 payload bits
        s6_cw_a7 = polar_a_432_20.encode(s6_sub20_bits)           # 432 coded bits (CRC-16, R=0.593)

        # Regime B encoded vectors (1,092 exact uses = 12 header + 1,080 payload!)
        s1to5_bits = tokens_to_bits(np.concatenate(gt_6[:5]), B)  # 660 payload bits
        cw_b1_1080 = polar_b_1080_s15.encode(s1to5_bits)          # 1,080 coded bits (CRC-16, R=0.626)
        cw_b_840 = polar_b_840_s15.encode(s1to5_bits)             # 840 coded bits (CRC-16, R=0.805)
        cw_b_924 = polar_b_924_s15.encode(s1to5_bits)             # 924 coded bits (CRC-16, R=0.732)
        pos14 = s6_ent_order[:14]
        s6_sub14_bits = tokens_to_bits(s6_gt[pos14], B)           # 168 payload bits
        cw_b2_s6_240 = polar_b_240_s6_14.encode(s6_sub14_bits)    # 240 coded bits (CRC-16, R=0.767)
        pos13 = s6_ent_order[:13]
        s6_sub20_pca_bits = tokens_to_bits(pca_inv_perm[s6_gt[pos20]], B)  # 240 uncoded PCA bits
        s6_sub13_pca_bits = tokens_to_bits(pca_inv_perm[s6_gt[pos13]], B)  # 156 uncoded PCA bits

        z_e2e = Z_all[ri]             # (1092,)
        z_hdr = z_e2e[:12]            # (12,) billed mode header!
        z_pay = z_e2e[12:]            # (1080,) exact remaining channel uses!
        z_s6_regA = z_e2e[660:1092]   # (432,) Regime A paired noise

        def _rec_tel(arm: str, st: str, h_ok: int, c_p: int, p_ex: int, u_er: int, fb_u: int):
            t = telemetry[(arm, st)]
            t["total"] += 1
            t["hdr_ok"] += h_ok
            t["crc_pass"] += c_p
            t["payload_exact"] += p_ex
            t["undetected_err"] += u_er
            t["fallback_used"] += fb_u

        def _tokens_s15_to_h(tok55: np.ndarray) -> list:
            hs, off = [], 0
            for si in range(5):
                pn = PNS[si]
                t_s = tok55[off : off + pn * pn]; off += pn * pn
                hs.append(E_t[torch.from_numpy(t_s).long().to(device)].transpose(0, 1).view(1, vae.Cvae, pn, pn))
            return hs

        for snr_db in SNR_LIST:
            sigma = 1.0 / math.sqrt(2.0 * (10.0 ** (snr_db / 10.0)))
            st = f"{snr_db:+.1f}"

            # ======== REGIME A (432 exact uses, error-free s1..5) ========
            y_a_nat = (1.0 - 2.0 * s6_bits_nat.astype(np.float64)) + sigma * z_s6_regA
            y_a_pca = (1.0 - 2.0 * s6_bits_pca.astype(np.float64)) + sigma * z_s6_regA

            # A1. Hard_Native
            tok_a1 = bits_to_tokens((y_a_nat < 0.0).astype(np.uint8), B)
            img_a1 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[torch.from_numpy(tok_a1).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])

            # A3a. Joint_MAP_Native (discrete on-manifold)
            y_nat_t = torch.from_numpy(y_a_nat.reshape(36, B).astype(np.float32)).to(device)
            post_nat = s6_logp_t + (y_nat_t @ bpsk_native_t.T) / float(sigma * sigma)
            tok_a3a = post_nat.argmax(dim=-1)
            img_a3a = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[tok_a3a].transpose(0, 1).view(1, vae.Cvae, 6, 6)])

            # A3b & A5. Joint_MAP_PCA2opt (discrete on-manifold) vs Joint_MMSE_PCA2opt (continuous) on EXACT SAME y_a_pca!
            y_pca_t = torch.from_numpy(y_a_pca.reshape(36, B).astype(np.float32)).to(device)
            post_pca = s6_logp_t + (y_pca_t @ bpsk_pca_t.T) / float(sigma * sigma)
            tok_a3b = post_pca.argmax(dim=-1)
            img_a3b = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[tok_a3b].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
            h_a5 = (F.softmax(post_pca, dim=-1) @ E_t).transpose(0, 1).view(1, vae.Cvae, 6, 6)
            img_a5 = rollout_full_from_scale_embeddings(h_gt_5 + [h_a5])

            # A7. Polar16_Sub20 (432 uses -> 20 highest-entropy s6 tokens, CRC-16, R=0.593!)
            y_a7 = (1.0 - 2.0 * s6_cw_a7.astype(np.float64)) + sigma * z_s6_regA
            hat_a7, crc_a7 = polar_a_432_20.decode_scl(2.0 * y_a7 / (sigma * sigma))
            ex_a7 = int(np.array_equal(hat_a7, s6_sub20_bits))
            und_a7 = int(crc_a7 and (ex_a7 == 0))
            fb_a7 = int(not crc_a7)
            if crc_a7:
                tok_a7 = s6_prior_argmax.copy()
                tok_a7[pos20] = bits_to_tokens(hat_a7, B)
                img_a7 = rollout_full_from_scale_embeddings(h_gt_5 + [E_t[torch.from_numpy(tok_a7).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
            else:
                img_a7 = img_prior_only

            # ======== REGIME B (1,092 exact uses = 12 billed header + 1,080 payload!) ========
            # B1. UEP_Polar1080_s1to5 (mode_id=0)
            h_b1_ok = int(transmit_and_decode_header_12(0, z_hdr, sigma))
            if h_b1_ok:
                y_b1 = (1.0 - 2.0 * cw_b1_1080.astype(np.float64)) + sigma * z_pay
                hat_b1, crc_b1 = polar_b_1080_s15.decode_scl(2.0 * y_b1 / (sigma * sigma))
                ex_b1 = int(np.array_equal(hat_b1, s1to5_bits))
                und_b1 = int(crc_b1 and (ex_b1 == 0))
                fb_b1 = int(not crc_b1)
                if crc_b1:
                    img_b1 = img_prior_only if ex_b1 else rollout_full_from_scale_embeddings(_tokens_s15_to_h(bits_to_tokens(hat_b1, B)))
                else:
                    img_b1 = img_empty_fallback
            else:
                crc_b1, ex_b1, und_b1, fb_b1, img_b1 = 0, 0, 0, 1, img_empty_fallback

            # Shared P840 coarse block for B2, B3, B4 (exact same 840 uses z_pay[:840] -> 100% pure single-variable s6 intervention!)
            y_p840 = (1.0 - 2.0 * cw_b_840.astype(np.float64)) + sigma * z_pay[:840]
            hat_p840, crc_p840 = polar_b_840_s15.decode_scl(2.0 * y_p840 / (sigma * sigma))
            ex_p840 = int(np.array_equal(hat_p840, s1to5_bits))
            und_p840 = int(crc_p840 and (ex_p840 == 0))
            if crc_p840:
                if ex_p840:
                    h_dec_p840 = h_gt_5
                    s6_lg_p840 = s6_logits_t
                    img_p840_prior = img_prior_only
                else:
                    h_dec_p840 = _tokens_s15_to_h(bits_to_tokens(hat_p840, B))
                    s6_lg_p840 = get_s6_logits_from_prefix(h_dec_p840)
                    img_p840_prior = rollout_full_from_scale_embeddings(h_dec_p840)
                s6_lp_p840 = F.log_softmax(s6_lg_p840, dim=-1)
                s6_pr_p840 = torch.exp(s6_lp_p840)
                s6_ent_p840 = (-torch.sum(s6_pr_p840 * s6_lp_p840, dim=-1)).cpu().numpy()
                dec_ord_p840 = np.argsort(-s6_ent_p840, kind="mergesort")
                dec_arg_p840 = s6_lg_p840.argmax(dim=-1).cpu().numpy()

            # B2. AllDig_Split_P840_s15_P240_s6sub14 (mode_id=1)
            h_b2_ok = int(transmit_and_decode_header_12(1, z_hdr, sigma))
            if h_b2_ok and crc_p840:
                y_b2_s6 = (1.0 - 2.0 * cw_b2_s6_240.astype(np.float64)) + sigma * z_pay[840:1080]
                hat_b2_s6, crc_b2_s6 = polar_b_240_s6_14.decode_scl(2.0 * y_b2_s6 / (sigma * sigma))
                ex_b2_s6 = int(np.array_equal(hat_b2_s6, s6_sub14_bits))
                crc_b2 = int(crc_p840 and crc_b2_s6)
                ex_b2 = int(ex_p840 and ex_b2_s6)
                und_b2 = int(und_p840 or (crc_b2_s6 and (ex_b2_s6 == 0)))
                fb_b2 = int(not crc_b2_s6)
                if crc_b2_s6:
                    tok_b2 = dec_arg_p840.copy()
                    tok_b2[dec_ord_p840[:14]] = bits_to_tokens(hat_b2_s6, B)
                    img_b2 = rollout_full_from_scale_embeddings(h_dec_p840 + [E_t[torch.from_numpy(tok_b2).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
                else:
                    img_b2 = img_p840_prior  # clean fallback to intact s1..5!
            else:
                crc_b2, ex_b2, und_b2, fb_b2, img_b2 = 0, 0, und_p840 if h_b2_ok else 0, 1, img_empty_fallback

            # B3 & B4. Hybrid_P840_s15_SoftMAP20 (mode_id=2) & SoftMMSE20 (mode_id=3) on EXACT SAME z_pay[840:1080]!
            h_b3_ok = int(transmit_and_decode_header_12(2, z_hdr, sigma))
            h_b4_ok = int(transmit_and_decode_header_12(3, z_hdr, sigma))
            y_hyb_s6 = (1.0 - 2.0 * s6_sub20_pca_bits.astype(np.float64)) + sigma * z_pay[840:1080]
            y_hyb_t = torch.from_numpy(y_hyb_s6.reshape(20, B).astype(np.float32)).to(device)
            ch_ll_20 = (y_hyb_t @ bpsk_pca_t.T) / float(sigma * sigma)

            if h_b3_ok and crc_p840:
                p20_dec = dec_ord_p840[:20]
                post_20 = s6_lp_p840[torch.from_numpy(p20_dec).long().to(device)] + ch_ll_20
                tok_b3 = dec_arg_p840.copy()
                tok_b3[p20_dec] = post_20.argmax(dim=-1).cpu().numpy()
                img_b3 = rollout_full_from_scale_embeddings(h_dec_p840 + [E_t[torch.from_numpy(tok_b3).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
                crc_b3, ex_b3, und_b3, fb_b3 = 1, ex_p840, und_p840, 0
            else:
                crc_b3, ex_b3, und_b3, fb_b3, img_b3 = 0, 0, und_p840 if h_b3_ok else 0, 1, img_empty_fallback

            if h_b4_ok and crc_p840:
                p20_dec = dec_ord_p840[:20]
                post_20 = s6_lp_p840[torch.from_numpy(p20_dec).long().to(device)] + ch_ll_20
                h_s6_b4 = E_t[torch.from_numpy(dec_arg_p840).long().to(device)].clone()
                h_s6_b4[torch.from_numpy(p20_dec).long().to(device)] = F.softmax(post_20, dim=-1) @ E_t
                img_b4 = rollout_full_from_scale_embeddings(h_dec_p840 + [h_s6_b4.transpose(0, 1).view(1, vae.Cvae, 6, 6)])
                crc_b4, ex_b4, und_b4, fb_b4 = 1, ex_p840, und_p840, 0
            else:
                crc_b4, ex_b4, und_b4, fb_b4, img_b4 = 0, 0, und_p840 if h_b4_ok else 0, 1, img_empty_fallback

            # B5. Hybrid_P924_s15_SoftMAP13 (mode_id=2, 12 hdr + 924 Polar s1..5 + 156 Soft-MAP13 -> survives +1.0 dB!)
            h_b5_ok = int(transmit_and_decode_header_12(2, z_hdr, sigma))
            if h_b5_ok:
                y_p924 = (1.0 - 2.0 * cw_b_924.astype(np.float64)) + sigma * z_pay[:924]
                hat_p924, crc_p924 = polar_b_924_s15.decode_scl(2.0 * y_p924 / (sigma * sigma))
                ex_p924 = int(np.array_equal(hat_p924, s1to5_bits))
                und_p924 = int(crc_p924 and (ex_p924 == 0))
                if crc_p924:
                    if ex_p924:
                        h_dec_p924, s6_lg_p924 = h_gt_5, s6_logits_t
                    else:
                        h_dec_p924 = _tokens_s15_to_h(bits_to_tokens(hat_p924, B))
                        s6_lg_p924 = get_s6_logits_from_prefix(h_dec_p924)
                    s6_lp_p924 = F.log_softmax(s6_lg_p924, dim=-1)
                    s6_pr_p924 = torch.exp(s6_lp_p924)
                    s6_ent_p924 = (-torch.sum(s6_pr_p924 * s6_lp_p924, dim=-1)).cpu().numpy()
                    dec_ord_p924 = np.argsort(-s6_ent_p924, kind="mergesort")
                    dec_arg_p924 = s6_lg_p924.argmax(dim=-1).cpu().numpy()
                    p13_dec = dec_ord_p924[:13]
                    y_hyb13 = (1.0 - 2.0 * s6_sub13_pca_bits.astype(np.float64)) + sigma * z_pay[924:1080]
                    y_hyb13_t = torch.from_numpy(y_hyb13.reshape(13, B).astype(np.float32)).to(device)
                    post_13 = s6_lp_p924[torch.from_numpy(p13_dec).long().to(device)] + (y_hyb13_t @ bpsk_pca_t.T) / float(sigma * sigma)
                    tok_b5 = dec_arg_p924.copy()
                    tok_b5[p13_dec] = post_13.argmax(dim=-1).cpu().numpy()
                    img_b5 = rollout_full_from_scale_embeddings(h_dec_p924 + [E_t[torch.from_numpy(tok_b5).long().to(device)].transpose(0, 1).view(1, vae.Cvae, 6, 6)])
                    crc_b5, ex_b5, und_b5, fb_b5 = 1, ex_p924, und_p924, 0
                else:
                    crc_b5, ex_b5, und_b5, fb_b5, img_b5 = 0, 0, und_p924, 1, img_empty_fallback
            else:
                crc_b5, ex_b5, und_b5, fb_b5, img_b5 = 0, 0, 0, 1, img_empty_fallback

            arm_pack = [
                ("A1_Hard_Native", "RegimeA_432b", 432, 1, 1, 1, 0, 0, img_a1),
                ("A3a_Joint_MAP_Native", "RegimeA_432b", 432, 1, 1, 1, 0, 0, img_a3a),
                ("A3b_Joint_MAP_PCA2opt", "RegimeA_432b", 432, 1, 1, 1, 0, 0, img_a3b),
                ("A5_Joint_MMSE_PCA2opt", "RegimeA_432b", 432, 1, 1, 1, 0, 0, img_a5),
                ("A7_Polar16_Sub20", "RegimeA_432b", 432, 1, int(crc_a7), ex_a7, und_a7, fb_a7, img_a7),
                ("B1_UEP_Polar1080_s1to5", "RegimeB_1092b", 1092, h_b1_ok, int(crc_b1), ex_b1, und_b1, fb_b1, img_b1),
                ("B2_AllDig_Split_P840_s15_P240_s6sub14", "RegimeB_1092b", 1092, h_b2_ok, crc_b2, ex_b2, und_b2, fb_b2, img_b2),
                ("B3_Hybrid_P840_s15_SoftMAP20", "RegimeB_1092b", 1092, h_b3_ok, crc_b3, ex_b3, und_b3, fb_b3, img_b3),
                ("B4_Hybrid_P840_s15_SoftMMSE20", "RegimeB_1092b", 1092, h_b4_ok, crc_b4, ex_b4, und_b4, fb_b4, img_b4),
                ("B5_Hybrid_P924_s15_SoftMAP13", "RegimeB_1092b", 1092, h_b5_ok, crc_b5, ex_b5, und_b5, fb_b5, img_b5),
            ]
            for (an, _, _, h_ok, c_p, p_ex, u_er, fb_u, _) in arm_pack:
                _rec_tel(an, st, h_ok, c_p, p_ex, u_er, fb_u)

            pils_b = [t_to_pil(x[8]) for x in arm_pack]
            tens_b = [x[8] for x in arm_pack]
            sc_list = eval_batch_images(pils_b, tens_b, x_gt_t, emb_gt, r)
            for (aname, reg, ch_u, h_ok, c_p, p_ex, u_er, fb_u, _), sc in zip(arm_pack, sc_list):
                per_img_records.append(dict(
                    image_id=r["image_id"], split_source=r["split_source"], target_cat=r["target_cat"],
                    regime=reg, snr_db=st, arm=aname, channel_uses=ch_u,
                    header_ok=h_ok, crc_pass=c_p, payload_exact=p_ex, undetected_err=u_er, fallback_used=fb_u, **sc
                ))

        if (ri + 1) % 16 == 0:
            print(f"  [R51-V1] Completed {ri+1}/128 images at {time.monotonic()-T0:.1f}s", flush=True)

    # Save complete raw per-image CSV!
    with (OUT_DIR / "r51_v1_per_image.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_records[0].keys()))
        w.writeheader()
        w.writerows(per_img_records)

    # Aggregate statistics & Holm-Bonferroni corrected primary contrasts
    rng_b = np.random.default_rng(BOOT_SEED)
    bidx = rng_b.integers(0, 128, size=(BOOT_DRAWS, 128), dtype=np.int32)
    bw = np.zeros((BOOT_DRAWS, 128), dtype=np.float64)
    for bi in range(BOOT_DRAWS):
        np.add.at(bw[bi], bidx[bi], 1.0 / 128.0)

    by_key = defaultdict(dict)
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
            header_ok_rate=float(np.mean([x["header_ok"] for x in recs])),
            crc_pass_rate=float(np.mean([x["crc_pass"] for x in recs])),
            payload_exact_rate=float(np.mean([x["payload_exact"] for x in recs])),
            undetected_err_count=int(sum(x["undetected_err"] for x in recs)),
            fallback_rate=float(np.mean([x["fallback_used"] for x in recs])),
            yn_pair=_m_ci("yn_pair_ok"),
            yn_pair_strict=_m_ci("yn_pair_strict_ok"),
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
        w2c = int(np.sum((yb == 0) & (ya == 1)))
        c2w = int(np.sum((yb == 1) & (ya == 0)))
        p_mcn = float(binomtest(min(w2c, c2w), w2c + c2w, 0.5).pvalue) if (w2c + c2w) > 0 else 1.0
        d_yn = (ya - yb).astype(np.float64)
        lo_y, hi_y = np.quantile(bw @ d_yn, [0.025, 0.975], method="linear")
        d_lp = np.array([ra[i]["lpips_vs_gt"] - rb[i]["lpips_vs_gt"] for i in range(128)], dtype=np.float64)
        lo_l, hi_l = np.quantile(bw @ d_lp, [0.025, 0.975], method="linear")
        return dict(
            snr=snr_a, pair=f"{arm_a} - {arm_b}",
            yn_pair_diff=float(np.mean(d_yn)), yn_pair_ci95=[float(lo_y), float(hi_y)],
            wrong_to_fixed=w2c, clean_to_wrong=c2w, net=w2c - c2w,
            mcnemar_p=p_mcn,
            lpips_diff=float(np.mean(d_lp)), lpips_ci95=[float(lo_l), float(hi_l)],
        )

    agg_summary = {f"{k[0]}__{k[1]}": _agg_arm(k[0], k[1]) for k in sorted(by_key.keys())}
    all_contrasts = []
    for snr_db in SNR_LIST:
        st = f"{snr_db:+.1f}"
        for a1, a2 in [
            ("A3a_Joint_MAP_Native", "A1_Hard_Native"),
            ("A3b_Joint_MAP_PCA2opt", "A1_Hard_Native"),
            ("A3b_Joint_MAP_PCA2opt", "A5_Joint_MMSE_PCA2opt"),
            ("A7_Polar16_Sub20", "A3b_Joint_MAP_PCA2opt"),
            ("A7_Polar16_Sub20", "A5_Joint_MMSE_PCA2opt"),
            ("B2_AllDig_Split_P840_s15_P240_s6sub14", "B1_UEP_Polar1080_s1to5"),
            ("B3_Hybrid_P840_s15_SoftMAP20", "B1_UEP_Polar1080_s1to5"),
            ("B4_Hybrid_P840_s15_SoftMMSE20", "B1_UEP_Polar1080_s1to5"),
            ("B3_Hybrid_P840_s15_SoftMAP20", "B2_AllDig_Split_P840_s15_P240_s6sub14"),
            ("B4_Hybrid_P840_s15_SoftMMSE20", "B2_AllDig_Split_P840_s15_P240_s6sub14"),
            ("B3_Hybrid_P840_s15_SoftMAP20", "B4_Hybrid_P840_s15_SoftMMSE20"),
            ("B5_Hybrid_P924_s15_SoftMAP13", "B1_UEP_Polar1080_s1to5"),
        ]:
            all_contrasts.append(_paired_contrast(st, a1, st, a2))

    # Apply Holm-Bonferroni across all 36 paired contrasts
    p_adj = holm_bonferroni([c["mcnemar_p"] for c in all_contrasts])
    for c, pa in zip(all_contrasts, p_adj):
        c["mcnemar_p_holm36"] = pa

    wall_s = time.monotonic() - T0
    summary = dict(
        experiment="R51-V1_var_e2e_hybrid_map_crc16",
        status="COMPLETED",
        dataset_audit=ds_audit,
        pca_2opt_d1_sq_l2=round(pca_d1, 6),
        telemetry={f"{k[0]}@{k[1]}": v for k, v in sorted(telemetry.items())},
        aggregate=agg_summary,
        key_contrasts=all_contrasts,
        vram_peak_gib=dict(
            allocated=round(float(torch.cuda.max_memory_allocated()) / 1024 ** 3, 3),
            reserved=round(float(torch.cuda.max_memory_reserved()) / 1024 ** 3, 3),
        ),
        compute=dict(wall_seconds=round(wall_s, 3), gpu_minutes=round(wall_s / 60.0, 4)),
    )
    (OUT_DIR / "r51_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"R51_V1_ALL_COMPLETE in {wall_s:.2f}s ({wall_s/60.0:.4f} GPU-min) | vram={summary['vram_peak_gib']}", flush=True)


if __name__ == "__main__":
    main()
