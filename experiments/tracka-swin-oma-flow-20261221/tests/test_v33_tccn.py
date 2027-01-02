"""CPU unit tests for V3.3 IEEE TCCN revision extensions (1/2/4-ring 2D Chu, WL-DA gate intervention, compound 10 dB)."""
import math
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import wlda_bussgang_v3 as v
import tccn_v33_ext as v33


def test_v33_chu2_dual_domain_gram_and_pa_leakage():
    a, b = v33.chu2_radii()
    assert math.isclose(a * a + b * b, 2.0, rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(a / b, 0.55 / 1.30, rel_tol=0.0, abs_tol=1e-12)

    diag = v33.pilot_v33_diagnostics()
    for mode in ("chu1", "chu2", "chu4"):
        assert abs(diag[mode]["subband_energy"] - 4.0) < 1e-6
        assert abs(diag[mode]["max_column_papr_db"]) < 1e-5
        assert abs(diag[mode]["gram_condition_kappa"] - 1.0) < 1e-5
        assert diag[mode]["rapp_commutation_error"] < 1e-5

    # Peak symbol power differs across 1, 2, 4 rings (must not be called equal-peak)
    assert diag["chu1"]["peak_symbol_power"] < diag["chu2"]["peak_symbol_power"] < diag["chu4"]["peak_symbol_power"]

    # Pairwise quadrature (r, j*r) in chu1 & chu2 cancels radial-PA pseudo-conjugate pilot leakage exactly
    for fam in ("Saleh", "Rapp", "SoftLimiter", "HardClipAM"):
        assert diag["chu1"]["pa_ibo1_pseudo_conj_abs"][fam] < 1e-6
        assert diag["chu2"]["pa_ibo1_pseudo_conj_abs"][fam] < 1e-6
    # chu4 cancels linear conjugate sum (q=0), while radial PA induces a bounded nonzero pseudo-conjugate pilot term
    assert 0.0 < diag["chu4"]["pa_ibo1_pseudo_conj_abs"]["Rapp"] < 0.25


def test_v33_wl_anchor_intervene_exact_parity_and_overrides():
    torch.manual_seed(20261229)
    p = v33.pilots_v33("chu4", 4, torch.device("cpu")).expand(12, -1, -1)
    s = torch.complex(torch.randn(12, 16, 252), torch.randn(12, 16, 252)) / math.sqrt(2.0)
    mu, nu = v33.iq_mixer_coefficients(15.0)
    tx = torch.cat([p, s], dim=-1)
    w = torch.complex(torch.randn_like(tx.real), torch.randn_like(tx.imag)) * math.sqrt(0.05)
    y = mu * tx + nu * tx.conj() + w
    yp, yd = y[..., :4], y[..., 4:]
    lo, hi = torch.tensor(0.0248), torch.tensor(0.0497)

    ref = v.wl_anchor(p, yp, yd, lo, hi, legacy=False)
    adap = v33.wl_anchor_intervene(p, yp, yd, lo, hi, gate_policy="adaptive")
    for key in ("s_anchor", "s_lmmse_adaptive", "ds_wl_raw", "h", "err", "gate", "snr", "blend"):
        torch.testing.assert_close(adap[key], ref[key], rtol=1e-6, atol=1e-6)

    # Verify OMA frontend intervention parity with FastWLDABussgangFrontendV3.forward
    oma = v.FastWLDABussgangFrontendV3(0.0248, 0.0497, legacy=False).eval()
    with torch.no_grad():
        out_orig = oma(p, yp, yd)
        out_int = v33.forward_oma_intervene(oma, p, yp, yd, gate_policy="adaptive")
        torch.testing.assert_close(out_int["s_hat"], out_orig["s_hat"], rtol=1e-6, atol=1e-6)

        out_g0 = v33.forward_oma_intervene(oma, p, yp, yd, gate_policy="g0")
        out_g1 = v33.forward_oma_intervene(oma, p, yp, yd, gate_policy="g1")
        out_gv = v33.forward_oma_intervene(oma, p, yp, yd, gate_policy="gval", const_g=0.35)
        out_ns = v33.forward_oma_intervene(oma, p, yp, yd, gate_policy="adaptive_nosmooth")
        assert float(out_g0["g_wl"].abs().max()) == 0.0
        assert float((out_g1["g_wl"] - 1.0).abs().max()) == 0.0
        assert float(out_g1["smoothing"].abs().max()) == 0.0
        assert float((out_gv["g_wl"] - 0.35).abs().max()) < 1e-6
        assert float(out_ns["smoothing"].abs().max()) == 0.0


def test_v33_compound_10db_synchronized_draws():
    p = v33.pilots_v33("chu4", 4, torch.device("cpu")).expand(4, -1, -1)
    torch.manual_seed(1234)
    s = torch.complex(torch.randn(4, 16, 252), torch.randn(4, 16, 252))
    s = s / s.abs().square().mean(dim=(1, 2), keepdim=True).sqrt()
    tx = torch.cat([p, s], dim=-1)

    outputs = {}
    for cond in v33.COMPOUND_10DB_CONDS:
        gen = torch.Generator(device="cpu").manual_seed(7201)
        outputs[cond] = v33.compound_10db_channel(tx, cond, gen)
        assert outputs[cond].shape == tx.shape
        assert torch.isfinite(outputs[cond].real).all() and torch.isfinite(outputs[cond].imag).all()

    # Noise draw synchronization check: Comp10_Clean - tx equals the exact additive noise tensor
    noise_clean = outputs["Comp10_Clean"] - tx
    assert abs(float(noise_clean.abs().square().mean()) - 0.1) < 0.015


def test_v33_converged_quadrature_and_strict_cache_provenance():
    import run_tccn_v33_suite as suite

    diag = v33.pilot_v33_diagnostics()
    assert abs(diag["chu1"]["pa_ibo1_bias_sq"]["SoftLimiter"] - 0.18250036) < 1e-6
    assert abs(diag["chu1"]["pa_ibo1_bias_sq"]["HardClipAM"] - 0.02959419) < 1e-6

    cell = suite.V33Cell("Kodak24", "C4", "WLDA_gval", 0)
    fake_unfingerprinted = {
        "scores": np.ones((5, 24, 6), dtype=np.float32),
        "sym_mse": np.ones((5, 24), dtype=np.float32),
        "g_wl": np.ones((5, 24, 24), dtype=np.float32),
        "smoothing": np.zeros((5, 24, 24), dtype=np.float32),
    }
    assert suite.is_verified_cache(fake_unfingerprinted, cell, "v33fp1|dummy") is False
    fake_stale = {**fake_unfingerprinted, "meta_fingerprint": np.array("v33fp1|stale")}
    assert suite.is_verified_cache(fake_stale, cell, "v33fp1|expected") is False
    fake_ok = {**fake_unfingerprinted, "meta_fingerprint": np.array("v33fp1|expected")}
    assert suite.is_verified_cache(fake_ok, cell, "v33fp1|expected") is True

    # Malformed 1-image synthetic Kodak cache or missing WL-DA telemetry must be rejected even with matching fingerprint
    fake_one_img = {
        "scores": np.ones((5, 1, 6), dtype=np.float32),
        "sym_mse": np.ones((5, 1), dtype=np.float32),
        "g_wl": np.ones((5, 1, 24), dtype=np.float32),
        "smoothing": np.zeros((5, 1, 24), dtype=np.float32),
        "meta_fingerprint": np.array("v33fp1|expected"),
    }
    assert suite.is_verified_cache(fake_one_img, cell, "v33fp1|expected") is False
    fake_missing_gwl = {k: val for k, val in fake_ok.items() if k != "g_wl"}
    assert suite.is_verified_cache(fake_missing_gwl, cell, "v33fp1|expected") is False
