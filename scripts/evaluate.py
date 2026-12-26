#!/usr/bin/env python3
"""CLI Entry Point for Geometry-Aware 64-QAM Index Modulation & Dual-Path Demodulation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import yaml

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from dualpath_qam import (  # noqa: E402
    build_codebook_index_maps,
    build_square_64qam_gray,
    centered_posterior_norm_ratio,
    compute_1step_qam_neighbor_distortion,
    dualpath_token_routing,
    simulate_64qam_channel_loglik,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Geometry-Aware 64-QAM & Dual-Path Demodulation.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "const2d_dualpath_256.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Run asset-free QAP lattice & Dual-Path check")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmark_3datasets_3seeds.json")
    return parser.parse_args()


@torch.no_grad()
def run_synthetic_smoke(cfg: dict, device: torch.device) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(2026)
    centers = rng.standard_normal((64, 32)) * 2.0
    cb_np = (centers[:, None, :] + rng.standard_normal((64, 64, 32)) * 0.35).reshape(4096, 32)[rng.permutation(4096)].astype(np.float32)
    maps = build_codebook_index_maps(cb_np, sym1_swaps=4000, sym2_swaps=1500)
    d_nat = compute_1step_qam_neighbor_distortion(cb_np, maps["native"][1])["avg_1step_sq_err"]
    d_pca = compute_1step_qam_neighbor_distortion(cb_np, maps["pca_binary_gray"][1])["avg_1step_sq_err"]
    d_c2d = compute_1step_qam_neighbor_distortion(cb_np, maps["const2d_64x64"][1])["avg_1step_sq_err"]

    c64, _ = build_square_64qam_gray(device)
    cb_t = torch.from_numpy(cb_np).to(device)
    toks = torch.randint(0, 4096, (32, 91), device=device)
    enc_n, dec_n = torch.from_numpy(maps["native"][0]).to(device), torch.from_numpy(maps["native"][1]).to(device)
    enc_c, dec_c = torch.from_numpy(maps["const2d_64x64"][0]).to(device), torch.from_numpy(maps["const2d_64x64"][1]).to(device)

    lp1_n, lp2_n = simulate_64qam_channel_loglik(enc_n[toks], c64, snr_db=12.0, fading="rayleigh_block", seed=202)
    lp1_c, lp2_c = simulate_64qam_channel_loglik(enc_c[toks], c64, snr_db=12.0, fading="rayleigh_block", seed=202)
    eta_n = centered_posterior_norm_ratio(cb_t, dec_n, lp1_n, lp2_n)
    eta_c = centered_posterior_norm_ratio(cb_t, dec_c, lp1_c, lp2_c)

    ch_ll = lp1_c[:, :, (enc_c >> 6) & 63] + lp2_c[:, :, enc_c & 63]
    _, h_kv, h_dec = dualpath_token_routing(ch_ll, None, cb_t, kv_soft=False, dec_soft=True)
    mse_hard = float((h_kv - cb_t[toks]).square().sum(dim=-1).mean().item())
    mse_soft = float((h_dec - cb_t[toks]).square().sum(dim=-1).mean().item())
    return {
        "mode": "synthetic_smoke",
        "elapsed_sec": round(time.time() - t0, 3),
        "1step_64qam_distortion_native_vs_pca_vs_const2d": [round(d_nat, 3), round(d_pca, 3), round(d_c2d, 3)],
        "centered_norm_ratio_12dB_native_vs_const2d": [round(eta_n, 4), round(eta_c, 4)],
        "latent_embedding_mse_12dB_hard_vs_soft": [round(mse_hard, 3), round(mse_soft, 3)],
    }


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if args.smoke_synthetic:
        print(json.dumps(run_synthetic_smoke(cfg, dev), indent=2))
        return
    raise SystemExit(
        "For full 3-dataset VQVAE + VAR-d16 + 3GPP BG1 LDPC 64-QAM evaluation, configure local model assets "
        "or inspect results/benchmark_3datasets_3seeds.json."
    )


if __name__ == "__main__":
    main()
