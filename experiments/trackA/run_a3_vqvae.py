"""Study A3. Transfer calibrated routing and power policies to the frozen VAR VQVAE."""

import torch

from l1l2_core.metrics import Evaluator
from l1l2_core.wave import encode, log, references
from trackA_orthoroute.common import (
    BOOTSTRAP, CHANNELS, OUT, SNRS, add_power, checkpoint, load_images, record_cell,
    score_latents, setup_gpu1, summarize_macro,
)
from trackA_orthoroute.link import mimo_channel_matrices, packet_noise, transmit_and_receive
from trackA_orthoroute.transforms import calibrate, fit_vq
from trackA_orthoroute.vqvae_wrapper import VQVAEWrapper

FILE = OUT / "trackA_a3_cross_backbone_vqvae.json"
DATASETS = ("test150", "coco120", "kodak256")
RECEIVERS = ("Continuous_Wiener", "MSVQ_Wiener", "MSVQ_Unshrunk")
METHODS = {
    "RawIdentity32_Nat": ("RawIdentity32", "beta", 1.),
    "RandomOrtho32_Nat": ("RandomOrtho32", "beta", 1.),
    "ChannelKLT32_Nat": ("ChannelKLT32", "beta", 1.),
    "JointKLT128_Nat": ("JointKLT128", "beta", 1.),
    "JointKLT128_Beta0.50_Cal": ("JointKLT128", "beta", .5),
    "JointKLT128_Beta0.00_EqCal": ("JointKLT128", "beta", 0.),
    "JointKLT128_MMSE_Cal": ("JointKLT128", "mmse_cal", None),
    "JointKLT128_AntiSorted": ("JointKLT128_AntiSorted", "beta", 1.),
    "GlobalDCT16xKLT32_Nat": ("GlobalDCT16xKLT32", "beta", 1.),
    "GlobalDCT16xKLT32_EqCal": ("GlobalDCT16xKLT32", "beta", 0.),
}
TARGETS = ("JointKLT128_Nat", "JointKLT128_Beta0.00_EqCal")


def evaluate(model, ev, x, ref, routes, tables, codes, channel, noise, snr):
    data = {r: {} for r in RECEIVERS}
    for method, (name, policy, beta) in METHODS.items():
        true, estimate, eta = channel
        link = transmit_and_receive(codes[name], *tables[name], true, estimate,
                                    10 ** (-snr / 10), eta, noise, policy, beta)
        inverse = routes[name].inverse_streams
        w = inverse(link.w_matched, 16, 16)
        raw = inverse(link.obs, 16, 16)
        for receiver, latent, decode in [
            ("Continuous_Wiener", w, model.decode_continuous),
            ("MSVQ_Wiener", w, model.decode_msvq),
            ("MSVQ_Unshrunk", raw, model.decode_msvq),
        ]:
            stats = score_latents(ev, x, ref, latent, decode)
            data[receiver][method] = add_power(stats, link.p_tx)
    return data


@torch.inference_mode()
def main():
    setup_gpu1()
    model = VQVAEWrapper()
    ev = Evaluator()
    cal = encode(model, load_images("cal"))
    assert cal.shape == (240, 32, 16, 16)
    routes = fit_vq(cal)
    tables, diagnostics = calibrate(routes, cal)
    result = dict(calibration=240, seed_random_orthogonal=31415, bootstrap=BOOTSTRAP,
                  matrices={k: r.serialize() for k, r in routes.items()},
                  calibration_power=diagnostics, clean={}, cells=[])
    log("A3 first-mode energy %", {k: round(d["energy_pct"][0], 2) for k, d in diagnostics.items()})
    for j, name in enumerate(DATASETS):
        x = load_images(name).cuda()
        f = encode(model, x)
        ref = references(ev, x)
        result["clean"][name] = {}
        for label, decode in [("continuous", model.decode_continuous), ("msvq", model.decode_msvq)]:
            scores = score_latents(ev, x, ref, f, decode)
            result["clean"][name][label] = {k: v.double().mean().item() for k, v in scores.items()}
        codes = {k: r.forward_streams(f) for k, r in routes.items()}
        noise = packet_noise(f, 4, 321 + j)
        for kind in CHANNELS:
            channel = mimo_channel_matrices(kind, len(x), 4, None, 600 + j)
            for snr in SNRS:
                tag = f"a3_{name}_{kind}_{snr}"
                data = evaluate(model, ev, x, ref, routes, tables, codes, channel, noise, snr)
                for receiver, stats in data.items():
                    row = record_cell(tag + "_" + receiver, stats, TARGETS[0], dataset=name,
                                      receiver=receiver, channel=kind, snr=snr, m_ant=4,
                                      csi_nmse_db="perfect", ch_seed=600+j, noise_seed=321+j)
                    result["cells"].append(row)
                checkpoint(FILE, result)
                log(tag, len(result["cells"]), "cells")
    result["macro"] = summarize_macro(
        result["cells"], lambda r: [r["receiver"] + "/" + c for c in ("all", r["channel"])], TARGETS
    )
    checkpoint(FILE, result)
    log(FILE.name, len(result["macro"]), "macro tables")


if __name__ == "__main__":
    main()
