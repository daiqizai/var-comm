"""Deterministic 6-point Kodak24 AWGN sweep for frozen Official SwinJSCC references.

Evaluates the official DIV2K-pretrained SwinJSCC backbone across AWGN SNR in {1, 4, 7, 10, 13, 18} dB
using the exact Kodak24 batch grouping and channel draw seeds (7201..7205) of step2_eval.py, without
modifying the SHA-pinned Stage-2 release artifacts.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import formal_common as fc
import oma_v2_models as om
import step2_channels as ch
import step2_report as rep

OUT = ROOT / "results/official_awgn_sweep.json"
SNRS = [1, 4, 7, 10, 13, 18]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ckpt = fc.get_swin_pretrained_ckpt()
    _, raw, _ = fc.load_kodak24_fullres()
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, x in enumerate(raw):
        groups.setdefault(x.shape, []).append(i)
    batches = []
    for group in groups.values():
        for j in range(0, len(group), 3):
            ix = group[j : j + 3]
            x = torch.from_numpy(np.stack([raw[i] for i in ix])).to(device).float() / 255.0
            batches.append((ix, x))

    m = om.build_seeded_codec(20261234, "subband_lmmse", use_flow=False, device=device).eval()
    draws = ch.DRAWS["Kodak24"]
    unpiloted: dict[str, list[float]] = {}
    piloted_lmmse: dict[str, list[float]] = {}

    with torch.no_grad():
        for snr in SNRS:
            cond = "C1" if snr == 10 else f"AWGN{snr}"
            sc_unp = np.zeros((len(draws), len(raw)), dtype=np.float64)
            sc_pil = np.zeros((len(draws), len(raw)), dtype=np.float64)
            for di, seed_d in enumerate(draws):
                gen_u = torch.Generator(device=device).manual_seed(seed_d)
                for ix, x in batches:
                    b, _, h, w = x.shape
                    fc.resize_swin_backbone(m.encoder, m.decoder, h, w)
                    snr_t = x.new_full((b,), float(snr))
                    z = fc.swin_encode_320(m.encoder, m.decoder, x, snr_t, 32)
                    ids = (
                        torch.tensor(fc.SWIN_NESTED_96[:32], device=device)
                        .view(1, 32, 1, 1)
                        .expand(b, -1, h // 16, w // 16)
                    )
                    sel = z.gather(1, ids)
                    amp = (2.0 * sel.square().mean((1, 2, 3), True)).sqrt()
                    noise = torch.randn(sel.shape, device=device, generator=gen_u) * math.sqrt(
                        0.5 * 10.0 ** (-float(snr) / 10.0)
                    )
                    y = torch.zeros_like(z).scatter(1, ids, sel + noise * amp)
                    rec_u = fc.swin_decode_320(m.encoder, m.decoder, y, snr_t)
                    sc_unp[di, ix] = fc.batch_psnr(rec_u.clamp(0, 1), x).cpu().numpy()

                gen_p = torch.Generator(device=device).manual_seed(seed_d)
                for ix, x in batches:
                    def link(tx):
                        return ch.channel(tx, cond, gen_p)

                    rec_p, _ = m.forward_codec(
                        x,
                        link,
                        tx_nominal_snr_db=float(snr),
                        rate_k=32,
                        n_probes_per_sb=4,
                        flow_steps=0,
                        alpha=0.0,
                        return_audit=True,
                    )
                    sc_pil[di, ix] = fc.batch_psnr(rec_p.clamp(0, 1), x).cpu().numpy()

            key = f"AWGN{snr}"
            unpiloted[key] = rep.compact(rep.summary(sc_unp.mean(0)[None]))
            piloted_lmmse[key] = rep.compact(rep.summary(sc_pil.mean(0)[None]))

    # Cross-check exact match against pinned V3.1 C1 entries
    v31 = json.loads((ROOT / "results/results_v3_multiseed_complete.json").read_text())
    c1_nested = v31["core"]["Kodak24"]["C1"]["Nested"][0][0]
    c1_off_lmmse = v31["core"]["Kodak24"]["C1"]["Official_LMMSE"][0][0]
    assert abs(unpiloted["AWGN10"][0] - c1_nested) < 1e-4, (unpiloted["AWGN10"][0], c1_nested)
    assert abs(piloted_lmmse["AWGN10"][0] - c1_off_lmmse) < 1e-4, (piloted_lmmse["AWGN10"][0], c1_off_lmmse)

    payload = {
        "status": "COMPLETE",
        "dataset": "Kodak24",
        "rate_k": 32,
        "draws": draws,
        "snrs_db": SNRS,
        "official_ckpt_sha256": sha(ckpt),
        "v31_release_sha256": sha(ROOT / "results/results_v3_multiseed_complete.json"),
        "Official_Unpiloted_0pct": unpiloted,
        "Official_Piloted_LMMSE": piloted_lmmse,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("Wrote", OUT, sha(OUT))


if __name__ == "__main__":
    main()
