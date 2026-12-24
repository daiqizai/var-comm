"""CPU unit tests for V3.2 Round-2 extensions (pilots, PA theory, JS-smooth anchor, C1 decomposition)."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import wlda_v32_ext as v32


def test_v32_pilot_geometries_dual_domain_and_gram():
    diag = v32.pilot_waveform_diagnostics()
    # Both 2D Chu-CO-4Ring and 1-Ring 2D Chu must have 0 dB column PAPR AND kappa(G) == 1
    for m in ("chu4", "chu1"):
        assert abs(diag[m]["max_column_papr_db"]) < 1e-5
        assert abs(diag[m]["gram_condition_kappa"] - 1.0) < 1e-5
        assert diag[m]["rapp_commutation_error"] < 1e-5
    # Random-phase 4-ring and Coherent-ramp 4-ring have kappa(G) == 1 in frequency, but > 0 dB PAPR in time
    for m in ("rand4", "ramp4"):
        assert abs(diag[m]["gram_condition_kappa"] - 1.0) < 1e-5
        assert diag[m]["max_column_papr_db"] > 3.0
    assert diag["ramp4"]["max_column_papr_db"] > diag["rand4"]["max_column_papr_db"]


def test_v32_pa_theory_sharpness_ordering():
    th = v32.pa_theory_v32((1,))
    # Sharp saturation knees (Rapp_p4, SoftLimiter) produce much larger 1-ring ZC bias^2 than smooth Saleh / Rapp_p1
    zc_saleh = th["Saleh_1"]["pilots"]["ZC_1Ring"]["bias_sq"]
    zc_rapp2 = th["Rapp_1"]["pilots"]["ZC_1Ring"]["bias_sq"]
    zc_rapp4 = th["Rapp_p4_1"]["pilots"]["ZC_1Ring"]["bias_sq"]
    zc_sel = th["SoftLimiter_1"]["pilots"]["ZC_1Ring"]["bias_sq"]
    assert zc_saleh < zc_rapp2 < zc_rapp4
    assert zc_sel > zc_saleh
    # 4-ring quadrature reduces bias^2 relative to 1-ring ZC across every PA law
    for key, entry in th.items():
        assert entry["pilots"]["Chu_CO_4Ring"]["bias_sq"] < entry["pilots"]["ZC_1Ring"]["bias_sq"]


def test_v32_js_anchor_and_flex_pack_bijection():
    torch.manual_seed(20261224)
    p = v32.pilots_v32("chu4", 4, torch.device("cpu")).expand(16, -1, -1)
    s = torch.complex(torch.randn(16, 16, 252), torch.randn(16, 16, 252)) / (2 ** 0.5)
    # Under uncorrelated 20-deg per-subband phase noise + tiny image leakage (high IRR), JS blend shuts off smoothing
    theta = torch.randn(16, 16, 1) * (20.0 * np.pi / 180.0)
    w_p = torch.complex(torch.randn_like(p.real), torch.randn_like(p.imag)) * (0.05 ** 0.5)
    w_d = torch.complex(torch.randn_like(s.real), torch.randn_like(s.imag)) * (0.05 ** 0.5)
    yp = torch.exp(1j * theta) * p + w_p
    yd = torch.exp(1j * theta) * s + w_d
    out_js = v32.wl_anchor_js(p, yp, yd, torch.tensor(0.0248), torch.tensor(0.0497))
    assert float(out_js["blend"].mean()) < 0.15
    # Verify pack_flex -> unpack_flex exact bijection at n_probes=0, q10=False
    z = torch.randn(2, 32, 32, 48)
    for whole in (False, True):
        su, amp, meta = v32.pack_flex(z, n_probes=0, whole_img=whole, q10=False)
        z_rec = v32.unpack_flex(su, amp, meta)
        torch.testing.assert_close(z_rec, z, rtol=1e-5, atol=1e-5)
