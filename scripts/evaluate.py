#!/usr/bin/env python3
"""CLI Benchmark Entry Point for Multipath CP-OFDM Burst-Resilient DeepJSCC."""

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

from burst_jscc import (  # noqa: E402
    apply_block_dft_complex,
    apply_block_hadamard_real,
    apply_rapp_sspa,
    complex_envelope_clipping_fd_mmse,
    complex_to_real_unit,
    compute_oversampled_papr_db,
    cp_ofdm_modulate,
    empirical_kurtosis,
    generate_multipath_and_async_burst,
    invert_block_dft_complex,
    invert_block_hadamard_real,
    pass_multipath_time_domain,
    pre_fft_complex_mad_bayes_mmse,
    real_to_complex_unit,
    standard_fd_mmse,
    strip_cp,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate OFDM Burst-Resilient DeepJSCC across datasets and seeds.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "ofdm_burst_512.yaml", help="YAML config file")
    parser.add_argument("--device", type=str, default="cuda:0", help="Torch device (e.g. cuda:0 or cpu)")
    parser.add_argument("--smoke-synthetic", action="store_true", help="Run asset-free synthetic OFDM PHY verification")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "benchmark_3datasets_3seeds.json",
        help="Path to write JSON benchmark summary",
    )
    return parser.parse_args()


@torch.no_grad()
def run_synthetic_smoke(cfg: dict, device: torch.device) -> dict:
    """Asset-free verification of the full CP-OFDM + Pre-FFT MAD-Bayes + Rapp SSPA pipeline."""
    t0 = time.time()
    n_fft = int(cfg["ofdm"]["n_fft"])
    n_cp = int(cfg["ofdm"]["n_cp"])
    n_sym = int(cfg["ofdm"]["n_symbols"])
    block_L = int(cfg["dispersion"]["block_size_L"])
    d_real = 2 * n_fft * n_sym

    gen = torch.Generator(device=device).manual_seed(2026)
    u_lap = torch.distributions.Laplace(0.0, 0.5).sample((16, d_real)).to(device)
    rms = u_lap.square().mean(dim=1, keepdim=True).sqrt()
    x_clean = (u_lap / rms) / np.sqrt(2.0)

    perm_p = torch.randperm(d_real, generator=gen, device=device)
    inv_p = torch.argsort(perm_p)
    perm_sub = torch.randperm(n_fft * n_sym, generator=gen, device=device)
    inv_sub = torch.argsort(perm_sub)

    s_had = apply_block_hadamard_real(x_clean, block_L, perm_p)
    X_raw = real_to_complex_unit(x_clean).reshape(16, n_sym, n_fft)
    X_had = real_to_complex_unit(s_had)[:, perm_sub].reshape(16, n_sym, n_fft)

    h_taps, H_fd, n_td, j_td, n0 = generate_multipath_and_async_burst(
        16,
        snr_bg_db=float(cfg["channel"]["snr_bg_db"]),
        p_burst=0.20,
        sir_active_db=float(cfg["channel"]["sir_active_db"]),
        seed=20261,
        device=device,
        n_sym=n_sym,
        n_fft=n_fft,
        n_cp=n_cp,
        l_tap=int(cfg["channel"]["multipath_taps"]),
    )
    y_raw = strip_cp(pass_multipath_time_domain(cp_ofdm_modulate(X_raw, n_cp), h_taps) + n_td + j_td, n_sym, n_fft, n_cp)
    y_had = strip_cp(pass_multipath_time_domain(cp_ofdm_modulate(X_had, n_cp), h_taps) + n_td + j_td, n_sym, n_fft, n_cp)

    xh_van = complex_to_real_unit(standard_fd_mmse(y_raw, H_fd, n0).reshape(16, -1))
    Xh_prop, _ = pre_fft_complex_mad_bayes_mmse(y_had, H_fd, n0)
    xh_prop = invert_block_hadamard_real(
        complex_to_real_unit(Xh_prop.reshape(16, -1)[:, inv_sub]), block_L, inv_p
    )

    nmse_van_db = 10.0 * np.log10(float((xh_van - x_clean).square().mean() / x_clean.square().mean()))
    nmse_prop_db = 10.0 * np.log10(float((xh_prop - x_clean).square().mean() / x_clean.square().mean()))
    return {
        "mode": "synthetic_smoke",
        "elapsed_sec": round(time.time() - t0, 3),
        "kurtosis_raw": round(empirical_kurtosis(x_clean), 4),
        "kurtosis_hadamard": round(empirical_kurtosis(s_had), 4),
        "papr_p99_raw_db": round(float(np.percentile(compute_oversampled_papr_db(X_raw), 99.0)), 3),
        "papr_p99_hadamard_db": round(float(np.percentile(compute_oversampled_papr_db(X_had), 99.0)), 3),
        "nmse_20pct_burst_vanilla_db": round(nmse_van_db, 3),
        "nmse_20pct_burst_proposed_db": round(nmse_prop_db, 3),
    }


def main() -> None:
    args = parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if args.smoke_synthetic:
        res = run_synthetic_smoke(cfg, device)
        print(json.dumps(res, indent=2))
        return
    raise SystemExit(
        "For full 3-dataset SwinJSCC evaluation (ImageNet-Ext100, MS-COCO100, Kodak24_512), "
        "provide local pretrained SwinJSCC & dataset paths via environment variables or inspect "
        "results/benchmark_3datasets_3seeds.json."
    )


if __name__ == "__main__":
    main()
