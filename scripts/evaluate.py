#!/usr/bin/env python3
"""CLI Entry Point for 3GPP 5G NR Superposition Hybrid Digital-Analog Generative Broadcasting."""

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

from hda_genbc import (  # noqa: E402
    analog_lmmse_distortion_theory,
    build_dct_matrix,
    build_radial_frequency_order,
    compose_orthogonal_waveform,
    compose_superposition_waveform,
    compute_fusion_lambda,
    crc_gated_sic_analog_estimate,
    dct2d_pack,
    dct2d_unpack,
    generate_subband_rayleigh_channel,
    qpsk_modulate_bits,
    qpsk_mutual_information_bits,
    superposition_qpsk_llrs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate 5G NR HDA-GenBC Broadcast Framework.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "hda_genbc_256.yaml")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Run asset-free PHY & Safe-SIC verification")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "benchmark_3datasets_3seeds.json")
    return parser.parse_args()


@torch.no_grad()
def run_synthetic_smoke(cfg: dict, device: torch.device) -> dict:
    t0 = time.time()
    b_complex = int(cfg["air_interface"]["complex_symbols_B"])
    alpha = float(cfg["superposition_grid"]["default_alpha"])
    F16 = build_dct_matrix(16, device)
    order = build_radial_frequency_order(16, device)

    torch.manual_seed(2026)
    res_lat = torch.randn((16, 32, 16, 16), device=device)
    xr_4096, rms = dct2d_pack(res_lat, F16, order, 2 * b_complex)
    rng = np.random.default_rng(2026)
    coded = rng.integers(0, 2, size=(16, 2 * b_complex), dtype=np.uint8)
    xd = qpsk_modulate_bits(coded, device)
    x_sup = compose_superposition_waveform(xd, xr_4096, alpha)

    hs, ns, snr_s, _ = generate_subband_rayleigh_channel(16, b_complex, 18.0, 801, device, m_subbands=4)
    ys = hs * x_sup + ns
    xr_hat = crc_gated_sic_analog_estimate(ys, hs, xd, np.ones(16, dtype=bool), alpha, snr_s, crc_gated=True)
    res_rec = dct2d_unpack(xr_hat, rms, F16, order, 2 * b_complex)
    nmse_strong_db = 10.0 * np.log10(float((res_rec - res_lat).square().mean() / res_lat.square().mean()))

    sinr_w = alpha * (10 ** 0.2) / (1.0 + (1.0 - alpha) * (10 ** 0.2))
    return {
        "mode": "synthetic_smoke",
        "elapsed_sec": round(time.time() - t0, 3),
        "superposition_complex_energy": round(float(2.0 * x_sup.square().mean().item()), 6),
        "weak_2dB_qpsk_mutual_info_bits_per_sym": round(qpsk_mutual_information_bits(sinr_w), 4),
        "strong_18dB_post_sic_latent_nmse_db": round(nmse_strong_db, 3),
    }


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    dev = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if args.smoke_synthetic:
        print(json.dumps(run_synthetic_smoke(cfg, dev), indent=2))
        return
    raise SystemExit(
        "For full 3-dataset 5G NR LDPC + Frozen VAR-d16 broadcast evaluation, configure local VQVAE/VAR/py3gpp "
        "assets or inspect results/benchmark_3datasets_3seeds.json."
    )


if __name__ == "__main__":
    main()
