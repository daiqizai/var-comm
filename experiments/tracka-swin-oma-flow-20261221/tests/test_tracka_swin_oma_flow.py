"""Repository-native unit & smoke tests for Track A (`Swin-OMA-Flow`)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

EXP_ROOT = Path(__file__).resolve().parents[1]
for _p in (EXP_ROOT / "src", EXP_ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import torch
import formal_common as fc
import oma_v2_models as om
import build_verified_guide_tables as bg


def test_repo_self_contained_paths() -> None:
    assert fc.FORMAL_ROOT == EXP_ROOT
    assert (EXP_ROOT / "configs/nr5g_mcs_thresholds.json").exists()
    assert (EXP_ROOT / "results/results_trackA_phase3_complete.json").exists()
    for src_f in list((EXP_ROOT / "src").glob("*.py")) + list((EXP_ROOT / "scripts").glob("*.py")):
        txt = src_f.read_text()
        assert "eb3a21f4" not in txt and "fff42b23" not in txt, f"Session path leaked in {src_f.name}"
        assert "/dev/shm/liulu_trackA" not in txt, f"Ephemeral shm path leaked in {src_f.name}"


def test_cazac_and_frame_interleave_bijection() -> None:
    dev = torch.device("cpu")
    for rp in (1, 2, 4, 8):
        zc = om.make_zadoff_chu_pilots_var(dev, rp).reshape(-1)
        n_tot = zc.numel()
        max_side = max(float((zc.conj() * torch.roll(zc, lag)).sum().abs().item()) / float(n_tot) for lag in range(1, n_tot))
        assert max_side < 1e-6
    z = torch.randn((1, 32, 16, 16)) * 1.1 - 0.3
    s_d, amp_q, meta = om.pack_kch_to_frames(z, rate_k=32, n_probes_per_sb=4, training=False)
    assert s_d.shape == (1, 16, 252)
    sig = torch.full_like(s_d.real, 0.1)
    z_rec, _ = om.unpack_frames_to_kch(s_d, sig, amp_q, meta)
    assert abs(float((z_rec == 0.0).float().mean().item()) - 4.0 / 256.0) < 1e-6


def test_guide_and_results_json_integrity() -> None:
    res = json.loads((EXP_ROOT / "results/results_trackA_phase3_complete.json").read_text())
    op = res["exp_a9_operator_pca_and_impulse"]
    assert "lda_4d_points_heldout" in op
    assert op["linear_probe_5class_acc_pct"] > 90.0
    assert op["lda_3d_nearest_centroid_acc_pct"] > 88.0
    guide_txt = (EXP_ROOT / "FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md").read_text()
    auto_lines = [ln.strip() for ln in (EXP_ROOT / "results/auto_verified_tables_phase3.md").read_text().splitlines() if ln.strip().startswith("|")]
    assert all(ln in guide_txt for ln in auto_lines)
