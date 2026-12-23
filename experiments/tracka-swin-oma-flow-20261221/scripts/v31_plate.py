"""CPU single-draw reconstructions. Keep illustrative scores separate from the Step 2 grid."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
import step2_eval as ev

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache/step3"
CPU = torch.device("cpu")
ev.D = ev.v.DEVICE = CPU
D = json.loads((ROOT / "results/results_v3_multiseed_complete.json").read_text())
DRAW = D["channel_draws"][ev.KODAK][0]


@torch.no_grad()
def main():
    import lpips
    import hashlib
    assert not torch.cuda.is_initialized() and ev.sources() == D["sources"]
    OUT.mkdir(exist_ok=True)
    names, raw, tensors = ev.fc.load_kodak24_fullres()
    digest = hashlib.sha256(b"".join(hashlib.sha256(x).digest() for x in raw)).hexdigest()
    assert digest == D["data"][ev.KODAK]["ordered_pixel_digest"]
    local = ev.fc.SEMTRACK_ROOT / "runtime/torch"
    if (local/"hub/checkpoints/vgg16-397923af.pth").exists():
        os.environ.setdefault("TORCH_HOME", str(local))
    metric = lpips.LPIPS(net="vgg", version="0.1", pretrained=True, verbose=False).to(CPU).eval()
    packets, _ = ev.s1.prepare_digital(SimpleNamespace(kodak=True, raw=raw),
                                       ev.fc.Authentic5GNRLDPCEngine())
    receipt = dict(draw=DRAW, device=str(CPU), base_seed=D["training"]["seeds"][0],
                   head_seed=D["training"]["head_seeds"][0], images={})
    for i, c in [(7, "C2"), (22, "C3")]:
        stem = Path(names[i]).stem
        assert stem == f"kodim{i+1:02d}"
        x = tensors[i]
        scores = receipt["images"][stem] = {}
        for key, tag in [("src", None), ("bpg", "BPG_EVM_clip12"), ("icl", ev.G),
                         ("chu_icl", ev.H), ("det_a0", ev.W), ("perc_a1", ev.CTX)]:
            cell = ev.Cell(ev.KODAK, c, tag, 0)
            if tag is None:
                y = x
            elif key == "bpg":
                record = ev.read(cell)
                assert not record["outage"][0, i]
                rgb = packets[i][int(record["mcs"][0, i])][1]["rec_u8"]
                y = torch.from_numpy(rgb).unsqueeze(0).float()/255
            else:
                if tag in ev.suite.ARMS:
                    label = next(k for k,v in D["methods"].items() if v == tag)
                    assert ev.digest(ev.suite.checkpoint(tag, 0)) == D["training"]["hashes"][label][0]
                model = ev.model(cell.model, 0)
                assert all(p.device == CPU for p in model.parameters())
                y, _ = ev.forward(cell, model, x, torch.Generator(device=CPU).manual_seed(DRAW))
                y = y.clamp(0, 1)
                if tag == ev.CTX:
                    bypass, _ = ev.forward(cell._replace(alpha=0.), model, x,
                                           torch.Generator(device=CPU).manual_seed(DRAW))
                    torch.testing.assert_close(bypass.clamp(0, 1), det, rtol=0, atol=0)
                if tag == ev.W:
                    det = y
            if tag:
                pair = [ev.fc.batch_psnr(y, x).item(), metric(y*2-1, x*2-1).item()]
                print(stem, key, pair, flush=True)
                assert np.isfinite(pair).all()
                if key == "bpg":
                    np.testing.assert_allclose(pair, record["scores"][0, i, [0,3]], atol=3e-5)
                scores[key] = pair
            img = Image.fromarray((y[0].permute(1,2,0)*255).round().byte().numpy())
            img.save(OUT / f"{stem}_{key}.png")
    assert not torch.cuda.is_initialized()
    (OUT/"plate.json").write_text(json.dumps(receipt, indent=2)+"\n")


if __name__ == "__main__":
    main()
