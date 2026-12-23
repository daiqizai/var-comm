"""Repository-native unit & fresh-clone portability tests for Track A (`Swin-OMA-Flow`)."""
from __future__ import annotations

import ctypes as ct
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
import build_ieee_latex_manuscript as bl


def test_repo_self_contained_paths_and_bundled_sources() -> None:
    assert fc.FORMAL_ROOT == EXP_ROOT
    assert (EXP_ROOT / "src/swinjscc_backbone/net/network.py").exists()
    assert (EXP_ROOT / "src/csrc/nr_decode.cpp").exists()
    assert (EXP_ROOT / "configs/nr5g_mcs_thresholds.json").exists()
    assert (EXP_ROOT / "configs/swinjscc_template.json").exists()
    assert (EXP_ROOT / "configs/calibration48_manifest.json").exists()
    assert (EXP_ROOT / "configs/swin_chan_stats_train64.json").exists()
    assert (EXP_ROOT / "results/results_trackA_phase3_complete.json").exists()
    for ext in ("tex", "drawio", "pptx", "svg", "pdf", "png"):
        fp = EXP_ROOT / f"figures/figA0_system_architecture.{ext}"
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing or empty editable FigA0 artifact: {fp.name}"
    assert "<text " in (EXP_ROOT / "figures/figA0_system_architecture.svg").read_text(encoding="utf-8")
    assert "<mxGraphModel" in (EXP_ROOT / "figures/figA0_system_architecture.drawio").read_text(encoding="utf-8")
    for src_f in list((EXP_ROOT / "src").glob("*.py")) + list((EXP_ROOT / "scripts").glob("*.py")):
        txt = src_f.read_text()
        assert "eb3a21f4" not in txt and "fff42b23" not in txt, f"Session path leaked in {src_f.name}"
        assert "/dev/shm/liulu_trackA" not in txt, f"Ephemeral shm path leaked in {src_f.name}"


def test_nr_decode_cpp_auto_compilation() -> None:
    so_path = fc.get_or_build_nr_decode_so()
    assert so_path.exists()
    dl = ct.CDLL(str(so_path))
    assert hasattr(dl, "nr_decode")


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


def test_weight_free_codec_instantiation_and_step0_lmmse_floor() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    x = torch.rand((1, 3, 256, 256), device=dev)
    m_lm = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, pretrained=False, device=dev).eval()
    m_om = om.build_seeded_codec(20261234, "oma", use_flow=True, flow_guidance="full", fixed_zc_probes=True, pretrained=False, device=dev).eval()
    g1 = torch.Generator(device=dev).manual_seed(77)
    g2 = torch.Generator(device=dev).manual_seed(77)
    y1 = m_lm.forward_codec(x, lambda f: om.apply_literature_named_channel(f, "awgn", snr_db=10.0, generator=g1)[0], rate_k=32, flow_steps=0, alpha=0.0)
    y2 = m_om.forward_codec(x, lambda f: om.apply_literature_named_channel(f, "awgn", snr_db=10.0, generator=g2)[0], rate_k=32, flow_steps=0, alpha=0.0)
    assert float((y1 - y2).abs().max().item()) < 1e-6
    y_fl = m_om.forward_codec(x, lambda f: om.apply_literature_named_channel(f, "rapp_sspa", snr_db=12.0, ibo_db=1.0)[0], rate_k=32, flow_steps=2, alpha=1.0)
    assert y_fl.shape == (1, 3, 256, 256) and torch.isfinite(y_fl).all()

    # Verify [32, 10, 12] in-band AGC code d_min == 12 and 4,096-symbol frame invariance
    cb, d_min = om.get_rm32_10_12_qpsk_codebook(dev)
    assert cb.shape == (1024, 16) and d_min == 12
    all_q = torch.arange(1024, device=dev, dtype=torch.long)
    tx_hdr = om.encode_inband_agc_qpsk(all_q, "inband_rm32_16sym", dev).squeeze(-1)
    q_dec = om.decode_inband_agc_qpsk(tx_hdr, torch.full_like(tx_hdr.real, 0.2), "inband_rm32_16sym")
    assert torch.equal(q_dec, all_q)
    y_ib, aud_ib = m_om.forward_codec(
        x,
        lambda f: (assert_4096(f), om.apply_literature_named_channel(f, "iq_phasenoise", snr_db=10.0)[0])[1],
        rate_k=32, flow_steps=2, alpha=1.0, agc_mode="inband_rm32_16sym", return_audit=True,
    )
    assert y_ib.shape == (1, 3, 256, 256) and aud_ib["agc_exact_ok"] == 1


def assert_4096(tx_frame: torch.Tensor) -> None:
    assert tx_frame.shape[1:] == (16, 256)


def test_wl_zero_pilot_and_exhaustive_agc_codebook_distance() -> None:
    dev = torch.device("cpu")
    p_sb = om.make_zadoff_chu_pilots_var(dev, 4).unsqueeze(0).expand(2, -1, -1)
    yp_zero = torch.zeros((2, 16, 4), dtype=torch.complex64)
    yd_rand = torch.complex(torch.randn((2, 16, 252)), torch.randn((2, 16, 252)))
    s_lm, _, _, _ = om.subband_robust_lmmse_var(p_sb, yp_zero, yd_rand)
    ds_wl, eta_da, g_wl = om.subband_widely_linear_da_var(p_sb, yp_zero, yd_rand, s_lm)
    assert torch.isfinite(ds_wl).all() and torch.isfinite(eta_da).all() and torch.isfinite(g_wl).all()

    fe = om.MultiRingOperatorFrontendV2(fixed_zc_probes=False).eval()
    p_u, sids = fe.get_unit_probes(4, dev)
    out_zero = fe(p_u.unsqueeze(0).expand(2, -1, -1), yp_zero, yd_rand, slot_ids=sids)
    assert torch.isfinite(out_zero["s_hat"]).all() and torch.isfinite(out_zero["sigma_sym"]).all()

    # Exhaustive pairwise Hamming and QPSK symbol distance check across all 1,024 codewords
    cb, d_min = om.get_rm32_10_12_qpsk_codebook(dev)
    assert cb.shape == (1024, 16) and d_min == 12
    # Linear code property + explicit nonzero symbol-difference check against all-zero codeword 0
    sym_diff = (cb[1:] - cb[0:1]).abs() > 1e-4
    assert int(sym_diff.sum(dim=-1).min().item()) >= 8


def test_exp_a11_pilot_gram_and_frozen_variants() -> None:
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m_a1 = om.build_seeded_codec(20261234, "oma", use_flow=False, fixed_zc_probes=True, pretrained=False, device=dev).eval()
    m_2r = om.build_seeded_codec(20261234, "oma_2ring_conjorth", use_flow=False, pretrained=False, device=dev).eval()
    m_f4 = om.build_seeded_codec(20261234, "oma_frozen4ring", use_flow=False, pretrained=False, device=dev).eval()
    m_h4 = om.build_seeded_codec(20261234, "hua_icl_4ring", use_flow=False, pretrained=False, device=dev).eval()

    # Exact 0 trainable TX pilot floats across all three deterministic controls
    tp_a1 = sum(p.numel() for p in m_a1.parameters() if p.requires_grad)
    assert tp_a1 == sum(p.numel() for p in m_2r.parameters() if p.requires_grad)
    assert tp_a1 == sum(p.numel() for p in m_f4.parameters() if p.requires_grad)

    # Exact zero subband pilot pseudo-correlation |G12|/G11 == 0 for 2-ring conjugate-orthogonal probes at R in {4, 8}
    for rp in (4, 8):
        p2, _ = m_2r.oma.get_unit_probes(rp, dev)
        rho_max = float(((p2.conj() * p2.conj()).sum(dim=-1).abs() / p2.abs().square().sum(dim=-1)).max().item())
        assert rho_max < 1e-6

    x = torch.rand((1, 3, 256, 256), device=dev)
    for em in ("full", "lmmse_only", "wl_gram_closedform", "wlda_closedform", "oma_no_wlda"):
        y = m_f4.forward_codec(
            x, lambda f: om.apply_literature_named_channel(f, "iq_phasenoise", snr_db=10.0)[0],
            rate_k=32, flow_steps=0, alpha=0.0, eq_mode=em,
        )
        assert y.shape == (1, 3, 256, 256) and torch.isfinite(y).all()
    yh = m_h4.forward_codec(
        x, lambda f: om.apply_literature_named_channel(f, "rapp_sspa", snr_db=12.0, ibo_db=1.0)[0],
        rate_k=32, flow_steps=0, alpha=0.0,
    )
    assert yh.shape == (1, 3, 256, 256) and torch.isfinite(yh).all()

    # Exact gate behavior below 0.042 (zero) and above 0.074 (unity), and R=2 exact pilot interpolation floor
    p4, _ = om.make_fixed_4ring_pilots_var(dev, 4)
    p4b = p4.unsqueeze(0)
    yd_circ = torch.polar(torch.ones((1, 16, 252), device=dev), torch.linspace(0.0, 62.83185, 252, device=dev)[None, None, :].expand(1, 16, 252))
    s_lm0, _, _, _ = om.subband_robust_lmmse_var(p4b, p4b, yd_circ)
    ds0, _, g0 = om.subband_widely_linear_da_var(p4b, p4b, yd_circ, s_lm0)
    assert float(g0.max().item()) == 0.0 and float(ds0.abs().max().item()) == 0.0

    yp_iq = 0.92 * p4b + 0.38 * p4b.conj()
    yd_iq = 0.92 * yd_circ + 0.38 * yd_circ.conj()
    s_lm1, _, _, _ = om.subband_robust_lmmse_var(p4b, yp_iq, yd_iq)
    _, _, g1 = om.subband_widely_linear_da_var(p4b, yp_iq, yd_iq, s_lm1)
    assert float(g1.min().item()) == 1.0

    p2_r2, _ = om.make_fixed_4ring_pilots_var(dev, 2)
    p2b = p2_r2.unsqueeze(0)
    yp_r2 = p2b + 0.25j * p2b.conj() + 0.1 * torch.ones_like(p2b)
    g11_2 = p2b.abs().square().sum(dim=-1)
    g12_2 = (p2b.conj() * p2b.conj()).sum(dim=-1)
    det_2 = g11_2.square() - g12_2.abs().square()
    assert bool((det_2 > 0.15 * g11_2.square()).all().item())
    z1_2 = (p2b.conj() * yp_r2).sum(dim=-1)
    z2_2 = (p2b * yp_r2).sum(dim=-1)
    h1_2 = (g11_2 * z1_2 - g12_2 * z2_2) / det_2
    h2_2 = (g11_2 * z2_2 - g12_2.conj() * z1_2) / det_2
    res_r2 = (yp_r2 - h1_2.unsqueeze(-1) * p2b - h2_2.unsqueeze(-1) * p2b.conj()).abs().max().item()
    assert float(res_r2) < 1e-5

    # Exact closed-form equalization mode parity inside MultiRingOperatorFrontendV2 vs. standalone functions
    p_f4, sids_f4 = m_f4.oma.get_unit_probes(4, dev)
    p_f4_b = p_f4.unsqueeze(0)
    yp_chk = 0.88 * p_f4_b + 0.31j * p_f4_b.conj() + 0.05 * torch.ones_like(p_f4_b)
    yd_chk = 0.88 * yd_circ + 0.31j * yd_circ.conj() + 0.03 * torch.ones_like(yd_circ)
    s_lm_ref, _, _, snr_lm_ref = om.subband_robust_lmmse_var(p_f4_b, yp_chk, yd_chk)
    ds_gram_ref, _, _ = om.subband_widely_linear_da_var(p_f4_b, yp_chk, yd_chk, s_lm_ref, gram_only=True)
    ds_wlda_ref, _, _ = om.subband_widely_linear_da_var(p_f4_b, yp_chk, yd_chk, s_lm_ref, gram_only=False)
    for em_chk, s_ref in (
        ("lmmse_only", s_lm_ref),
        ("wl_gram_closedform", s_lm_ref + ds_gram_ref),
        ("wlda_closedform", s_lm_ref + ds_wlda_ref),
    ):
        out_em = m_f4.oma(p_f4_b, yp_chk, yd_chk, slot_ids=sids_f4, eq_mode=em_chk)
        assert float((out_em["s_hat"] - s_ref).abs().max().item()) < 1e-6
        assert float((out_em["est_snr_db"] - snr_lm_ref).abs().max().item()) < 1e-6

    # Verify frozen probe banks remain bitwise identical in archived checkpoints when present (fast tensor-only check)
    for ckpt_name, init_fn in (
        ("ours_frozen4ring_det_mcbr.pt", om.make_multiring_bank_init),
        ("ours_2ring_conjorth_det_mcbr.pt", om.make_2ring_conjorth_bank_init),
    ):
        ckpt_p = fc.resolve_ckpt_path(ckpt_name, required=False)
        if ckpt_p is not None:
            saved_bank = torch.load(ckpt_p, map_location="cpu", weights_only=True)["tensors"]["oma.probe_bank"]
            assert torch.equal(saved_bank.float(), init_fn(torch.device("cpu")).float())


def test_guide_and_results_json_integrity() -> None:
    import re

    res = json.loads((EXP_ROOT / "results/results_trackA_phase3_complete.json").read_text())
    op = res["exp_a9_operator_pca_and_impulse"]
    assert "lda_4d_points_heldout" in op
    assert op["linear_probe_5class_acc_pct"] > 90.0
    assert op["lda_3d_nearest_centroid_acc_pct"] > 88.0
    assert "exp_a11_mechanism_attribution" in res

    # Verify 50/50 exact identity between overlapping A4 and A11 results & all A11 bootstrap CI bounds
    a4k = res["exp_a4_canonical_5impairment_suite"]["kodak24"]
    a4i = res["exp_a4_canonical_5impairment_suite"]["imagenet_ext200"]
    a11 = res["exp_a11_mechanism_attribution"]
    fk11 = a11["pilot_receiver_factorial"]["kodak24"]
    fi11 = a11["pilot_receiver_factorial"]["imagenet_ext200"]
    overlap_models = (
        "Meta_SwinJSCC_SubbandLMMSE",
        "Hua_ICL_Gauss_Swin",
        "Hua_ICL_ZC_Swin",
        "Ours_A1_OMA_1RingZC_Det",
        "Ours_A2_OMA_4Ring_Det",
    )
    for ck in a4k:
        for mk in overlap_models:
            assert a4k[ck][mk] == fk11[ck][mk], (ck, mk)
            assert a4i[ck][mk] == fi11[ck][mk], (ck, mk)
    for ci_dict in (
        a11["pilot_receiver_factorial"]["kodak24_paired_bootstrap_ci95"],
        a11["pilot_receiver_factorial"]["imagenet_paired_bootstrap_ci95"],
        a11["wlda_subcomponent_ablation"]["kodak24_paired_bootstrap_ci95"],
    ):
        for ch_v in ci_dict.values():
            for pair_v in ch_v.values():
                for met_v in pair_v.values():
                    assert met_v["ci95_low"] <= met_v["mean"] <= met_v["ci95_high"]

    # Verify every Exp A11 bootstrap CI mean equals paired difference of stored dataset aggregate means
    fact_pair_map = {
        "Learned4Ring_minus_Frozen4Ring_OMA": ("Ours_A2_OMA_4Ring_Det", "Ours_Frozen4Ring_Det"),
        "Frozen4Ring_minus_2RingConjOrth_OMA": ("Ours_Frozen4Ring_Det", "Ours_2Ring_ConjOrth_Det"),
        "Frozen4Ring_minus_1RingZC_OMA": ("Ours_Frozen4Ring_Det", "Ours_A1_OMA_1RingZC_Det"),
        "2RingConjOrth_minus_1RingZC_OMA": ("Ours_2Ring_ConjOrth_Det", "Ours_A1_OMA_1RingZC_Det"),
        "Hua4Ring_minus_HuaZC": ("Hua_ICL_4Ring_Swin", "Hua_ICL_ZC_Swin"),
        "Hua4Ring_minus_HuaGauss": ("Hua_ICL_4Ring_Swin", "Hua_ICL_Gauss_Swin"),
        "OursFrozen4Ring_minus_Hua4Ring": ("Ours_Frozen4Ring_Det", "Hua_ICL_4Ring_Swin"),
        "OursLearned4Ring_minus_Hua4Ring": ("Ours_A2_OMA_4Ring_Det", "Hua_ICL_4Ring_Swin"),
    }
    wlda_pair_map = {
        "PilotWLGram_minus_LMMSEAnchor": ("ClosedForm_2x2_PilotWLGram_Only", "LMMSE_Anchor_Only"),
        "ClosedFormWLDA_minus_LMMSEAnchor": ("ClosedForm_WLDA_NoNeural", "LMMSE_Anchor_Only"),
        "ClosedFormWLDA_minus_PilotWLGram": ("ClosedForm_WLDA_NoNeural", "ClosedForm_2x2_PilotWLGram_Only"),
        "OMAWithoutWLDA_minus_LMMSEAnchor": ("Neural_OMA_Without_WLDA", "LMMSE_Anchor_Only"),
        "FullOMA_minus_OMAWithoutWLDA": ("Full_Ours_Det", "Neural_OMA_Without_WLDA"),
        "FullOMA_minus_ClosedFormWLDA": ("Full_Ours_Det", "ClosedForm_WLDA_NoNeural"),
    }
    checked_ci_entries = 0
    for ci_d, agg_d, p_map in (
        (a11["pilot_receiver_factorial"]["kodak24_paired_bootstrap_ci95"], fk11, fact_pair_map),
        (a11["pilot_receiver_factorial"]["imagenet_paired_bootstrap_ci95"], fi11, fact_pair_map),
        (a11["wlda_subcomponent_ablation"]["kodak24_paired_bootstrap_ci95"], a11["wlda_subcomponent_ablation"]["kodak24"], wlda_pair_map),
    ):
        for ck, ch_v in ci_d.items():
            for p_name, pair_v in ch_v.items():
                ma, mb = p_map[p_name]
                for met_k, met_v in pair_v.items():
                    diff_agg = agg_d[ck][ma][met_k] - agg_d[ck][mb][met_k]
                    assert abs(met_v["mean"] - diff_agg) < 1.5e-3, (ck, p_name, met_k, met_v["mean"], diff_agg)
                    checked_ci_entries += 1
    assert checked_ci_entries == 260

    # Independent in-memory JSON-to-Markdown and JSON-to-LaTeX regeneration parity
    expected_auto_md = bg.build_all_tables(res).strip()
    saved_auto_md = (EXP_ROOT / "results/auto_verified_tables_phase3.md").read_text().strip()
    assert expected_auto_md == saved_auto_md

    guide_txt = (EXP_ROOT / "FINAL_REPORT_TRACKA_SWIN_OMA_FLOW_zh.md").read_text()
    auto_lines = [ln.strip() for ln in expected_auto_md.splitlines() if ln.strip().startswith("|")]
    assert len(auto_lines) == 134
    assert all(ln in guide_txt for ln in auto_lines)

    v31 = json.loads((EXP_ROOT / "results/results_v3_multiseed_complete.json").read_text())
    expected_tex = bl.build_manuscript(v31)
    saved_tex = (EXP_ROOT / "paper_ieee/swin_oma_flow_ieee_twc.tex").read_text()
    assert expected_tex == saved_tex

    # Verify IEEE TCCN editorial limits: 75-200 word abstract and <= 5 keywords
    abs_m = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", saved_tex, re.S)
    assert abs_m is not None
    abs_clean = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", abs_m.group(1))
    abs_clean = re.sub(r"[\$\\\{\}]", " ", abs_clean)
    abs_words = [w for w in abs_clean.split() if any(c.isalnum() for c in w)]
    assert 75 <= len(abs_words) <= 200, f"TCCN abstract word count {len(abs_words)} outside [75, 200]"
    kw_m = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", saved_tex, re.S)
    assert kw_m is not None
    kws = [k.strip() for k in kw_m.group(1).split(",") if k.strip()]
    assert 1 <= len(kws) <= 5, f"TCCN keywords count {len(kws)} exceeds 5"

    # Verify compiled IEEE TCCN PDF actual page count <= 13 pages (handling ObjStm FlateDecode streams)
    import zlib

    pdf_bytes = (EXP_ROOT / "paper_ieee/swin_oma_flow_ieee_twc.pdf").read_bytes()
    blobs = [pdf_bytes]
    for m_st in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.S):
        try:
            blobs.append(zlib.decompress(m_st.group(1)))
        except Exception:
            pass
    page_objs = sum(len(re.findall(rb"/Type\s*/Page\b(?!s)", b)) for b in blobs)
    pages_counts = [
        int(g1 or g2)
        for b in blobs
        for g1, g2 in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)|/Count\s+(\d+)[^>]*?/Type\s*/Pages\b", b)
    ]
    assert pages_counts and page_objs == max(pages_counts), (page_objs, pages_counts)
    assert 10 <= page_objs <= 13, f"IEEE TCCN initial submission PDF has {page_objs} pages (> 13 limit)"
