"""Audit the original PyTorch 1.12 dynamic rate mask separately from the current runtime.

Run prepare and score in the suite environment, reference with torch 1.12.1.
The isolated reference uses exactly the same input order and per-image AWGN convention.
"""
import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np

import run_step2_multiseed_suite as suite

OUT = suite.CACHE/"reference"
DATA = ["Kodak24", "ImageNet_Ext200", "COCO2017_Val200"]


def prepare():
    import step2_channels as ch
    fc = ch.v.fc
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"draws": ch.DRAWS, "checkpoint": ch.v.sha(fc.get_swin_pretrained_ckpt()), "groups": {}}
    for ds, raw in zip(DATA, (fc.load_kodak24_fullres()[1], fc.load_imagenet_ext200()[0],
                               fc.load_coco256_val200()[0])):
        groups = {}
        for i, item in enumerate(raw):
            groups.setdefault(item.shape, []).append(i)
        size = 3 if ds == DATA[0] else 25
        batches = [g[j:j+size] for g in groups.values() for j in range(0, len(g), size)]
        manifest["groups"][ds] = batches
        for j, ix in enumerate(batches):
            np.save(OUT/f"x_{ds}_{j}.npy", np.stack([raw[i] for i in ix]))
    (OUT/"inputs.json").write_text(json.dumps(manifest))


def admit_legacy():
    # CUDA 11's PyTorch properties do not expose UUID. Check the PCI bus instead.
    bus, util, mem = subprocess.check_output(["nvidia-smi", "-i", "1",
        "--query-gpu=pci.bus_id,utilization.gpu,memory.used",
        "--format=csv,noheader,nounits"], text=True).strip().split(", ")
    print(bus, util, mem, flush=True)
    if int(util) != 0:
        raise RuntimeError("GPU 1 not idle")
    import torch
    assert torch.__version__.startswith("1.12.1") and torch.cuda.device_count() == 1
    torch.cuda.init()
    cudart = next((Path(torch.__file__).parent/"lib").glob("libcudart*.so*"))
    buf = ctypes.create_string_buffer(32)
    assert ctypes.CDLL(str(cudart)).cudaDeviceGetPCIBusId(buf, 32, 0) == 0
    assert bus.lower().endswith(buf.value.decode().lower())


def reference():
    admit_legacy()
    import torch
    import formal_common as fc
    inputs = json.loads((OUT/"inputs.json").read_text())
    net = fc.build_official_swinjscc(pretrained=False, device="cpu")
    state = torch.load(fc.get_swin_pretrained_ckpt(), map_location="cpu")
    # resize_swin_backbone reconstructs the non-persistent resolution masks.
    net.load_state_dict({k: t for k, t in state.items() if not k.endswith(".attn_mask")}, strict=True)
    net.cuda().eval()
    support = []
    net.encoder.sigmoid.register_forward_hook(lambda m, inp, out: support.append(out.sum(1)))
    with torch.no_grad():
        for ds, groups in inputs["groups"].items():
            generators = [torch.Generator(device="cuda").manual_seed(n) for n in inputs["draws"][ds]]
            masks, counts = [], []
            for j, ix in enumerate(groups):
                x = torch.from_numpy(np.load(OUT/f"x_{ds}_{j}.npy")).cuda().float()/255
                b, _, h, w = x.shape
                fc.resize_swin_backbone(net.encoder, net.decoder, h, w)
                tokens, mask = net.encoder(x, 10., 32, "SwinJSCC_w/_SAandRA")
                scores = support.pop()
                threshold = scores.sort(dim=1, descending=True).values[:, 31:32]
                counts.append((scores == threshold).sum(1).cpu().numpy())
                z = tokens.transpose(1, 2).reshape(b, 320, h//16, w//16)
                ids = torch.where(mask[:, 0].bool())[1].view(b, 32)
                masks.append(ids.cpu().numpy())
                ids = ids[:, :, None, None].expand(-1, -1, h//16, w//16)
                sel = z.gather(1, ids)
                amp = (2*sel.square().mean((1, 2, 3), True)).sqrt()
                for d, gen in enumerate(generators):
                    noise = torch.randn(sel.shape, device=x.device, generator=gen)*math.sqrt(.05)
                    y = torch.zeros_like(z).scatter(1, ids, sel+noise*amp)
                    rec = fc.swin_decode_320(net.encoder, net.decoder, y, x.new_full((b,), 10.))
                    np.save(OUT/f"rec_{ds}_{j}_{d}.npy", rec.cpu().numpy())
            np.savez(OUT/f"masks_{ds}.npz", masks=np.concatenate(masks), ties=np.concatenate(counts))
            print(ds, "cutoff ties", np.mean(counts, axis=None) if len({len(x) for x in counts}) == 1
                  else np.concatenate(counts).mean(), flush=True)
    (OUT/"torch_version").write_text(str(torch.__version__))


def score():
    suite.admission(1)
    import torch
    import step2_eval as ev
    inputs = json.loads((OUT/"inputs.json").read_text())
    assert inputs["checkpoint"] == ev.sources()["official"]
    with torch.no_grad():
        metric = ev.make_metrics()
        for ds in DATA:
            dataset = ev.Dataset(ds, metric)
            result = np.empty((len(inputs["draws"][ds]), len(dataset.raw), 6))
            for j, (ix, x) in enumerate(dataset.batches):
                assert ix == inputs["groups"][ds][j]
                torch.testing.assert_close(x, torch.from_numpy(np.load(OUT/f"x_{ds}_{j}.npy")).to(ev.D).float()/255)
                for d in range(len(result)):
                    y = torch.from_numpy(np.load(OUT/f"rec_{ds}_{j}_{d}.npy")).to(ev.D)
                    result[d, ix] = dataset.score(ix, y, x, True).cpu().numpy()
            assert np.isfinite(result).all()
            np.savez(OUT/f"metrics_{ds}.npz", scores=result, source=ev.v.sha(__file__))
            print(ds, result.mean((0, 1)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("prepare", "reference", "score"))
    stage = parser.parse_args().stage
    os.environ.update(CUDA_VISIBLE_DEVICES="" if stage == "prepare" else "1", CUDA_DEVICE_ORDER="PCI_BUS_ID")
    {"prepare": prepare, "reference": reference, "score": score}[stage]()
