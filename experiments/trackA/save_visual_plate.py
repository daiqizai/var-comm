"""Replay seed 0 for image zero. NPZ axes are dataset, CSI, method, H, W, RGB."""

import time

import numpy as np
import torch

from l1l2_core.models import FrozenVAE, pack
from trackA_orthoroute.common import CACHE, RestoreSteps, load_images, setup_gpu1
from trackA_orthoroute.link import mimo_channel_matrices, packet_noise, transmit_and_receive
from trackA_orthoroute.sd_study import Condition, _latents
from trackA_orthoroute.transforms import calibrate, fit_sd

DATASETS = ("kodak512", "openimages512")
CSI = ("perfect", -10)
METHODS = (
    "Reference", "RawIdentity (DDIM-4)", "OrthoRoute MMSE (Wiener)",
    "OrthoRoute MMSE (DDIM-4)", "OrthoRoute Natural (DDIM-4)",
    "OrthoRoute EqCal beta=0 (DDIM-4)",
)
PATH = CACHE / "trackA_visual_plate.npz"


def render(vae, ddim, lp, routes, tables, inputs):
    raw, sep = routes["RawIdentity16"], routes["SepHaarPCA16"]
    policies = [(raw, "beta", 1.), (sep, "mmse_cal", None), (sep, "beta", 1.), (sep, "beta", 0.)]
    references, observations, variances, linear = [], [], [], []
    for ds, (x, z) in zip(DATASETS, inputs):
        # Preserve the original CUDA random draw shapes, including for OpenImages.
        meta = Condition(4, "Kron0.85", 6).meta(ds)
        noise = packet_noise(z, 4, meta["noise_seed"])
        for csi in CSI:
            true, est, eta = mimo_channel_matrices(
                "Kron0.85", len(z), 4, None if csi == "perfect" else csi, meta["ch_seed"]
            )
            references.append(x[0])
            for route, policy, beta in policies:
                link = transmit_and_receive(
                    route.forward_streams(z), *tables[route.name], true, est,
                    10**(-.6), eta, noise, policy, beta
                )
                observations.append(link.obs[0])
                variances.append(link.v_mode[0])
                if policy == "mmse_cal":
                    linear.append(sep.inverse_streams(link.w_matched, 64, 64)[0])

    def inverse(u):
        # Match the study's eight-image GEMM shape even with mixed routes.
        state = sep.inverse_streams(u, 64, 64)
        state[::4] = raw.inverse_streams(u[::4], 64, 64)
        return state

    # Use the same batch size eight as the 512-pixel study for both neural decoders.
    obs, var = torch.stack(observations), torch.stack(variances)[:, :, None]
    pred = torch.cat([ddim(o, v, inverse, steps=4) for o, v in zip(obs.split(8), var.split(8))])
    latent = torch.cat([pred, torch.stack(linear).repeat(2, 1, 1, 1)])
    decoded = torch.cat([vae.decode(pack(b), None, 512) for b in latent.split(8)])
    ref = torch.stack(references)
    raw_y, mmse, nat, eq = decoded[:16].reshape(4, 4, 3, 512, 512).unbind(1)
    images = torch.stack([ref, raw_y, decoded[16:20], mmse, nat, eq], 1)
    y = images.flatten(0, 1)
    target = ref.repeat_interleave(len(METHODS), 0)
    psnr = -10 * (y - target).square().mean((1, 2, 3)).clamp_min(1e-12).log10()
    with torch.autocast("cuda", dtype=torch.float16):
        lpips = torch.cat([lp(a, b, normalize=True).float().flatten()
                           for a, b in zip(target.split(8), y.split(8))])
    shape = (len(DATASETS), len(CSI), len(METHODS))
    assert torch.isfinite(psnr).all() and torch.isfinite(lpips).all()
    rgb = (y.movedim(1, -1) * 255).round().byte().reshape(*shape, 512, 512, 3)
    np.savez(PATH, rgb=rgb.cpu().numpy(), datasets=DATASETS, methods=METHODS,
             csi_nmse_db=["perfect", "-10"], seed=0, image_index=0, m_ant=4,
             channel="Kron0.85", snr_db=6, psnr=psnr.reshape(shape).cpu().numpy(),
             lpips_alex=lpips.reshape(shape).cpu().numpy(),
             metric_source="Float reconstructions before RGB rounding. Reference PSNR capped at 120.")


@torch.inference_mode()
def main():
    setup_gpu1()
    import lpips

    vae, ddim = FrozenVAE(), RestoreSteps()
    lp = lpips.LPIPS(net="alex", verbose=False).eval().requires_grad_(False).cuda()
    cal = _latents(vae, load_images("cal"))
    routes = fit_sd(cal)
    tables, _ = calibrate(routes, cal)
    inputs = []
    for ds in DATASETS:
        x = load_images(ds)
        z = _latents(vae, x[:8])
        # Only index zero is decoded. Expand it for the exact experiment link batch size.
        inputs.append((x[:1].cuda(), z[:1].expand(len(x), -1, -1, -1)))
    torch.cuda.synchronize()
    start = time.perf_counter()
    render(vae, ddim, lp, routes, tables, inputs)
    peak = torch.cuda.max_memory_reserved()
    assert peak <= 18_000_000_000
    print(PATH, "render and save seconds", time.perf_counter() - start, "peak reserved bytes", peak)


if __name__ == "__main__":
    main()
