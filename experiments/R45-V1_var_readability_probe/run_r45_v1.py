#!/usr/bin/env python3
"""
R45-V1 (Auxiliary ~20% VAR Track, Section 三.6):
Clean Original vs Noise-Free VAR-d16 Generated Image Object-Category & Attribute Readability Probe.

Strictly follows Instance C Directive Section 三.6:
  - Uses ONLY already-cached local assets (VAR-d16, Qwen2-VL-2B-Instruct, non-holdout COCO2017 FIT+DEV=80 imgs
    from R25-P1/dataset_selection.csv — ZERO overlap with 128 reserved COCO confirmation images!).
  - Evaluates CLEAN original vs NOISE-FREE VAR reconstructions:
      (1) Clean-GT (original 256x256 RGB)
      (2) Noise-Free VQ-VAE Full-10-Scale Recon (all 10 scales GT tokens, 0 AR generation)
      (3) Noise-Free Scale-1..5+6 -> AR-7..10 (conditional scale-6 setting, ZERO noise, ZERO channel bits)
      (4) Noise-Free Scale-1..5 -> AR-6..10 (pure prefix generation, ZERO scale-6 bits)
  - Measures Qwen2-VL-2B-Instruct zero-shot (a) 4-way object category accuracy (untouched object from R25-P1),
    (b) binary presence check of target object vs absent distractor (controls for 4-way MCQ optimism!),
    (c) DINOv2 cosine similarity, and (d) LPIPS distortion — cleanly separating trajectory/pixel fidelity
    from semantic readability BEFORE expanding any VAR soft-decoding investment!
  - Designed to run in <= 3-4 GPU-minutes on a single idle/low-load GPU.
"""
import os
import sys
import csv
import json
import math
import time
import hashlib
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True
for _t in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_t] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TORCH_HOME"] = "<LOCAL_CACHE>/torch"

T0 = time.monotonic()
WT = Path("<WORKTREE>")
CACHE = Path("<LOCAL_CACHE>")
PY_OVERLAY = CACHE / "py_overlay_r19"
if str(PY_OVERLAY) not in sys.path:
    sys.path.insert(0, str(PY_OVERLAY))
OUT_DIR = WT / "experiments/R45-V1_var_readability_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)

VAR_SRC = Path("<FROZEN_RUNTIME>/assets/var_upstream_candidate_v1")
VAE_CKPT = CACHE / "models/var_d16/vae_ch160v4096z32.pth"
VAR_CKPT = CACHE / "models/var_d16/var_d16.pth"
DINO_CKPT = Path("<LOCAL_CKPT_ROOT>/checkpoints/dinov2_wreg_base")
QWEN_CKPT = CACHE / "models/Qwen2-VL-2B-Instruct"
COCO_VAL_DIR = Path("<PUBLIC_DATASETS>/coco2017/val2017")
DATASET_CSV = WT / "experiments/R25-P1_var_causal_spillover/dataset_selection.csv"

if str(VAR_SRC) not in sys.path:
    sys.path.insert(0, str(VAR_SRC))


def center_crop_256(img_pil):
    w, h = img_pil.size
    m = min(w, h)
    left = (w - m) // 2
    top = (h - m) // 2
    return img_pil.crop((left, top, left + m, top + m)).resize((256, 256), resample=2)


def main():
    import numpy as np
    from PIL import Image
    import torch
    import torch.nn.functional as F
    import lpips
    from transformers import AutoModel, AutoImageProcessor, AutoProcessor, Qwen2VLForConditionalGeneration
    from models import build_vae_var

    # Check CUDA memory cap cleanly
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(0.25, 0)
    device = torch.device("cuda:0")

    # Load 64 DEV images from R25-P1 dataset_selection.csv (strictly non-confirm!)
    rows = []
    with DATASET_CSV.open() as f:
        for r in csv.DictReader(f):
            if r["split"] == "DEV":
                rows.append(r)
    assert len(rows) == 64, f"Expected 64 DEV rows, got {len(rows)}"

    # Load VAR-d16 + VQ-VAE
    vae, var = build_vae_var(
        V=4096, Cvae=32, ch=160, share_quant_resi=4,
        device=device, patch_nums=(1, 2, 3, 4, 5, 6, 8, 10, 13, 16),
        num_classes=1000, depth=16, shared_aln=False,
    )
    vae.load_state_dict(torch.load(str(VAE_CKPT), map_location="cpu"), strict=True)
    var.load_state_dict(torch.load(str(VAR_CKPT), map_location="cpu"), strict=True)
    vae.eval()
    var.eval()
    for p in list(vae.parameters()) + list(var.parameters()):
        p.requires_grad_(False)

    # Load LPIPS + DINOv2 + Qwen2-VL-2B
    lpips_fn = lpips.LPIPS(net="alex").to(device).eval()
    dino = AutoModel.from_pretrained(str(DINO_CKPT), local_files_only=True).to(device).eval()
    dino_proc = AutoImageProcessor.from_pretrained(str(DINO_CKPT), local_files_only=True)
    qwen_proc = AutoProcessor.from_pretrained(str(QWEN_CKPT), local_files_only=True)
    qwen = Qwen2VLForConditionalGeneration.from_pretrained(
        str(QWEN_CKPT), local_files_only=True, torch_dtype=torch.bfloat16,
    ).to(device).eval()
    print(f"ALL_MODELS_LOADED in {time.monotonic()-T0:.1f}s | vram_resv={torch.cuda.max_memory_reserved()/1024**3:.2f} GiB", flush=True)

    # Pre-tokenize Qwen letter / Yes / No token IDs
    tok = qwen_proc.tokenizer
    letter_ids = [tok.encode(ch, add_special_tokens=False)[0] for ch in ("A", "B", "C", "D")]
    yes_id = tok.encode("Yes", add_special_tokens=False)[0]
    no_id = tok.encode("No", add_special_tokens=False)[0]

    def qwen_mcq_and_presence(pil_img, opts, gt_letter, target_cat, distractor_cat):
        """Returns (mcq_correct, mcq_margin, yes_true_prob, yes_dist_prob, presence_correct_pair)."""
        # 1. 4-way MCQ
        mcq_txt = (
            f"Which object is clearly present in this image?\n"
            f"A. {opts[0]}\nB. {opts[1]}\nC. {opts[2]}\nD. {opts[3]}\n"
            f"Answer with a single letter: A, B, C, or D."
        )
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": mcq_txt}]}]
        prompt = qwen_proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = qwen_proc(text=[prompt], images=[pil_img], return_tensors="pt").to(device)
        with torch.no_grad():
            logits = qwen(**inp).logits[0, -1, letter_ids].float()
        pred_idx = int(logits.argmax().item())
        gt_idx = ("A", "B", "C", "D").index(gt_letter)
        mcq_ok = (pred_idx == gt_idx)
        logp = F.log_softmax(logits, dim=0)
        gt_lp = float(logp[gt_idx].item())

        # 2. Binary presence on target object vs absent distractor (controls for MCQ bias!)
        def ask_yn(cat_name):
            q_txt = f"Is a {cat_name} clearly visible in this image? Answer Yes or No."
            m = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q_txt}]}]
            pr = qwen_proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            ii = qwen_proc(text=[pr], images=[pil_img], return_tensors="pt").to(device)
            with torch.no_grad():
                lg = qwen(**ii).logits[0, -1, [yes_id, no_id]].float()
            pr_yes = float(F.softmax(lg, dim=0)[0].item())
            return pr_yes

        p_pos = ask_yn(target_cat)
        p_neg = ask_yn(distractor_cat)
        return dict(
            mcq_ok=int(mcq_ok),
            mcq_gt_logp=gt_lp,
            yn_pos_prob=p_pos,
            yn_neg_prob=p_neg,
            yn_pos_ok=int(p_pos >= 0.5),
            yn_neg_ok=int(p_neg < 0.5),
            yn_pair_ok=int((p_pos >= 0.5) and (p_neg < 0.5)),
            yn_auc_ok=int(p_pos > p_neg),
        )

    def dino_embed(pil_img):
        pv = dino_proc(images=[pil_img], return_tensors="pt")["pixel_values"].to(device)
        with torch.no_grad():
            f = dino(pixel_values=pv).last_hidden_state[:, 0].float()
        return F.normalize(f, p=2, dim=-1)

    def var_recon_arms(x_m11):
        """
        Produce 3 noise-free VAR reconstructions from x_m11 (1, 3, 256, 256) in [-1, 1]:
          - vae_full10: full 10-scale GT VQ-VAE decode (0 AR)
          - ar_after_s6: GT scales 1..6 (exact), greedy AR scales 7..10 (null class 1000)
          - ar_after_s5: GT scales 1..5 (exact), greedy AR scales 6..10 (null class 1000)
        """
        pns = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
        with torch.no_grad():
            gt_idx_bl = vae.img_to_idxBl(x_m11)  # list of 10 tensors (1, pn^2)
            # Full-10 VQ-VAE reconstruction
            img_full10 = vae.idxBl_to_img(gt_idx_bl, same_shape=True, last_one=True)[0].clamp(-1, 1)

            def rollout_from(k_keep):
                # Reconstruct exact prefix f_hat from scales 0..k_keep-1 (1-based: 1..k_keep)
                # Matches R25-P1 VAREngine verbatim: area-downsample f_hat to next scale grid!
                f_hat = torch.zeros(1, vae.Cvae, 16, 16, device=device, dtype=torch.float32)
                label_B = torch.full((1,), 1000, dtype=torch.long, device=device)
                cond_BD = var.class_emb(label_B)
                sos = var.pos_start.expand(1, 1, -1) + cond_BD.unsqueeze(1)
                lvl_pos = var.lvl_embed(var.lvl_1L) + var.pos_1LC

                def scale_res_up(si, h_bchw):
                    pn_cur = pns[si]
                    z = h_bchw if pn_cur == 16 else F.interpolate(h_bchw, size=(16, 16), mode="bicubic")
                    return vae.quantize.quant_resi[si / (len(pns) - 1)](z)

                for b in var.blocks:
                    b.attn.kv_caching(True)
                try:
                    cur_L = 0
                    # Scale 0 (1x1): fed by sos
                    next_token_map = sos + lvl_pos[:, :1]
                    for si in range(len(pns)):
                        pn = pns[si]
                        cur_L += pn * pn
                        x_step = next_token_map
                        for b in var.blocks:
                            x_step = b(x=x_step, cond_BD=cond_BD, attn_bias=None)
                        if si < k_keep:
                            idx_use = gt_idx_bl[si]  # exact GT token (noise-free prefix)
                        else:
                            logits_v = var.get_logits(x_step, cond_BD).float()
                            idx_use = logits_v.argmax(dim=-1)  # T=0 greedy AR
                        h_si = vae.quantize.embedding(idx_use).transpose(1, 2).view(1, vae.Cvae, pn, pn)
                        f_hat = f_hat + scale_res_up(si, h_si)
                        if si != len(pns) - 1:
                            pn_next = pns[si + 1]
                            next_in = F.interpolate(f_hat, size=(pn_next, pn_next), mode="area")
                            next_len = pn_next * pn_next
                            next_token_map = (
                                var.word_embed(next_in.reshape(1, vae.Cvae, -1).transpose(1, 2))
                                + lvl_pos[:, cur_L : cur_L + next_len]
                            )
                finally:
                    for b in var.blocks:
                        b.attn.kv_caching(False)
                return vae.fhat_to_img(f_hat).clamp(-1, 1)[0]

            img_s6 = rollout_from(6)  # GT 1..6 + AR 7..10
            img_s5 = rollout_from(5)  # GT 1..5 + AR 6..10
        return img_full10, img_s6, img_s5

    def t_to_pil(t_m11):
        arr = ((t_m11.permute(1, 2, 0).cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    per_img_rows = []
    for ri, r in enumerate(rows):
        im_orig = center_crop_256(Image.open(COCO_VAL_DIR / r["filename"]).convert("RGB"))
        x_np = (np.asarray(im_orig, dtype=np.float32) / 127.5) - 1.0
        x_t = torch.from_numpy(x_np).permute(2, 0, 1).unsqueeze(0).to(device)
        img_full10, img_s6, img_s5 = var_recon_arms(x_t)

        opts = [r["opt_A"], r["opt_B"], r["opt_C"], r["opt_D"]]
        gt_let = r["gt_letter"]
        tgt_cat = r["unt_cat"]
        # Pick first distractor option != tgt_cat
        dist_cat = next(o for o in opts if o != tgt_cat)

        emb_gt = dino_embed(im_orig)
        arm_dict = {
            "Clean_GT": (im_orig, x_t[0]),
            "VQ_Full10_0AR": (t_to_pil(img_full10), img_full10),
            "GT_s1to6_AR_7to10": (t_to_pil(img_s6), img_s6),
            "GT_s1to5_AR_6to10": (t_to_pil(img_s5), img_s5),
        }
        for arm_name, (pil_a, ten_a) in arm_dict.items():
            q_res = qwen_mcq_and_presence(pil_a, opts, gt_let, tgt_cat, dist_cat)
            if arm_name == "Clean_GT":
                lp_val, dn_sim = 0.0, 1.0
            else:
                with torch.no_grad():
                    lp_val = float(lpips_fn(ten_a.unsqueeze(0), x_t).item())
                dn_sim = float((dino_embed(pil_a) * emb_gt).sum().item())
            per_img_rows.append(dict(
                image_id=r["image_id"], target_cat=tgt_cat, distractor_cat=dist_cat,
                arm=arm_name, lpips_vs_gt=lp_val, dino_vs_gt=dn_sim, **q_res,
            ))
        if (ri + 1) % 16 == 0:
            print(f"  PROCESSED {ri+1}/64 images at {time.monotonic()-T0:.1f}s", flush=True)

    # Write per-image CSV & aggregate summary
    with (OUT_DIR / "r45_v1_per_image.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_img_rows[0].keys()))
        w.writeheader()
        w.writerows(per_img_rows)

    arms = ["Clean_GT", "VQ_Full10_0AR", "GT_s1to6_AR_7to10", "GT_s1to5_AR_6to10"]
    agg = {}
    for arm in arms:
        sub = [x for x in per_img_rows if x["arm"] == arm]
        agg[arm] = dict(
            n=len(sub),
            lpips_vs_gt=float(np.mean([x["lpips_vs_gt"] for x in sub])),
            dino_vs_gt=float(np.mean([x["dino_vs_gt"] for x in sub])),
            mcq_acc=float(np.mean([x["mcq_ok"] for x in sub])),
            yn_pos_acc=float(np.mean([x["yn_pos_ok"] for x in sub])),
            yn_neg_acc=float(np.mean([x["yn_neg_ok"] for x in sub])),
            yn_pair_acc=float(np.mean([x["yn_pair_ok"] for x in sub])),
            yn_auc_acc=float(np.mean([x["yn_auc_ok"] for x in sub])),
            mcq_gt_logp=float(np.mean([x["mcq_gt_logp"] for x in sub])),
        )
    # Paired transitions vs Clean_GT
    by_img = {}
    for x in per_img_rows:
        by_img[(x["image_id"], x["arm"])] = x
    trans = {}
    for arm in arms[1:]:
        c2w = sum(1 for r in rows if by_img[(r["image_id"], "Clean_GT")]["yn_pair_ok"] == 1 and by_img[(r["image_id"], arm)]["yn_pair_ok"] == 0)
        w2c = sum(1 for r in rows if by_img[(r["image_id"], "Clean_GT")]["yn_pair_ok"] == 0 and by_img[(r["image_id"], arm)]["yn_pair_ok"] == 1)
        mc2w = sum(1 for r in rows if by_img[(r["image_id"], "Clean_GT")]["mcq_ok"] == 1 and by_img[(r["image_id"], arm)]["mcq_ok"] == 0)
        mw2c = sum(1 for r in rows if by_img[(r["image_id"], "Clean_GT")]["mcq_ok"] == 0 and by_img[(r["image_id"], arm)]["mcq_ok"] == 1)
        trans[arm] = dict(mcq_c2w=mc2w, mcq_w2c=mw2c, mcq_net=mw2c - mc2w, yn_pair_c2w=c2w, yn_pair_w2c=w2c, yn_pair_net=w2c - c2w)

    wall_s = time.monotonic() - T0
    summary = dict(
        experiment="R45-V1",
        status="COMPLETE",
        n_images=64,
        split="R25-P1 DEV (zero confirm overlap)",
        aggregate=agg,
        transitions_vs_clean_gt=trans,
        inproc_vram_gib=dict(
            peak_allocated=float(torch.cuda.max_memory_allocated()) / 1024 ** 3,
            peak_reserved=float(torch.cuda.max_memory_reserved()) / 1024 ** 3,
        ),
        compute=dict(wall_seconds=round(wall_s, 3), gpu_minutes=round(wall_s / 60.0, 4)),
    )
    (OUT_DIR / "r45_v1_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("R45_V1_DONE:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
