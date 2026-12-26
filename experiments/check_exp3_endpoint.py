"""Additional COCO-only probe. Final DDIM projection towards LMMSE estimate."""

import json

import torch
from run_exp3_ada_rdp import (
    CKPT,
    FILE,
    NAMES,
    Evaluator,
    Fidelity,
    Restore,
    encode,
    images,
    load_model,
    log,
    map_channel,
    pack,
    pooled,
    record,
    setup,
)

from l1l2_core.wave import OUT, save


@torch.no_grad()
def main():
    setup()
    vae = load_model("frozen")
    ddim = Restore()
    ev = Evaluator()
    ev.lp.spatial = True
    x = images("cal")[:240].cuda()
    z = encode(vae, x)
    scale = z.abs().square().mean(1).sqrt().mean().item()
    model = Fidelity().cuda()
    model.load_state_dict(torch.load(CKPT / "rdp_fidelity.pt", weights_only=True))
    w, obs, v, f = map_channel(z, 8, scale, 450)
    metrics = {}
    for name in (NAMES[0], "DDIM-35pct-latent-residual"):
        metrics[name] = {}
        patches = []
        for i in range(0, len(x), 8):
            sl = slice(i, i + 8)
            if name == NAMES[0]:
                y = model(vae.decode(w[sl], None, 256))
            else:
                code = pack(ddim(obs[sl], v[sl]))
                y = vae.decode(0.35 * code + 0.65 * w[sl], None, 256)
            with torch.autocast("cuda", dtype=torch.float16):
                lp = pooled(ev.lp(x[sl], y, normalize=True).float())
            patches.append(torch.cat([pooled((x[sl] - y).square().mean(1, keepdim=True)), lp], 1))
        c = torch.cat(patches)
        gamma = f[:, -1] * 10 / torch.log(f.new_tensor(10.0))
        for region, mask in [("weak", gamma <= 3), ("clean", gamma >= 10)]:
            for k, metric in enumerate(["mse", "lpips"]):
                metrics[name][region + "_" + metric] = (c[:, k] * mask).sum((1, 2)) / mask.sum(
                    (1, 2)
                )
    result = json.loads((OUT / FILE).read_text())
    row = record("e3_cal_control", metrics, "DDIM-35pct-latent-residual", dataset="cal")
    result["calibration_control"] = row
    log(row["means"])
    save(OUT / FILE, result)


if __name__ == "__main__":
    main()
