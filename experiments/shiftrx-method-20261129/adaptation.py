"""Synthetic bit-level test of first-order channel adaptation with a paid support frame."""
import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from digital import ShiftReceiver, bits_from_symbols, make_frame, pam_levels, public_pilot


def gaussian(shape, gen, device):
    iq = torch.randn((*shape, 2), generator=gen, device=device)
    return torch.view_as_complex(iq) / math.sqrt(2)


def channel(n, rho, gen, device):
    innovations = gaussian((n, 32), gen, device)
    h = innovations.clone()
    for i in range(1, 32):
        h[:, i] = rho * h[:, i - 1] + math.sqrt(1 - rho * rho) * innovations[:, i]
    return h.unsqueeze(-1)


def observation(h, snr, pilot, gen):
    levels = pam_levels(h.device)
    indices = torch.randint(8, (len(h), 32, 384, 2), device=h.device, generator=gen)
    data = torch.complex(levels[indices[..., 0]], levels[indices[..., 1]])
    tx = make_frame(data, pilot)
    assert (tx.abs().square().mean((1, 2)) - 1).abs().max().item() < 4e-5
    nv = torch.full((len(h),), 10 ** (-snr / 10), device=h.device)
    y = h * tx + nv.sqrt()[:, None, None] * gaussian(tx.shape, gen, h.device)
    return y, nv, bits_from_symbols(data).float(), tx


def update(net, opt, batch, pilot):
    y, nv, bits, _ = batch
    loss = binary_cross_entropy_with_logits(net(y, pilot, nv), bits)
    assert torch.isfinite(loss)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def error_counts(net, batch, pilot):
    y, nv, bits, _ = batch
    return int((net(y, pilot, nv).gt(0) != bits.bool()).sum()), bits.numel()


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(291161)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(.23)
    pilot = public_pilot(device)
    train = torch.Generator(device=device).manual_seed(291162)
    held = torch.Generator(device=device).manual_seed(291163)
    # A task shares a 32-block channel across frames, with independent payloads and noise.
    origins = (.35, .65, .90, .98)
    common = ShiftReceiver(use_shift=True).to(device)
    opt = torch.optim.Adam(common.parameters(), lr=.0015)
    trace = []
    for j in range(240):
        h = channel(4, origins[j % len(origins)], train, device)
        b = observation(h, (4, 10)[(j // 4) % 2], pilot, train)
        loss = update(common, opt, b, pilot)
        if (j + 1) % 40 == 0:
            trace.append(dict(stage="shared", step=j + 1, bce=loss))
    meta = copy.deepcopy(common)
    pooled = copy.deepcopy(common)
    pooled_opt = torch.optim.Adam(pooled.parameters(), lr=.0003)
    for task in range(96):
        local = copy.deepcopy(meta)
        local_opt = torch.optim.Adam(local.parameters(), lr=.0008)
        task_h = channel(1, origins[task % len(origins)], train, device).expand(4, -1, -1)
        for _ in range(3):
            b = observation(task_h, (4, 10)[(task // 4) % 2], pilot, train)
            loss_meta = update(local, local_opt, b, pilot)
            loss_pool = update(pooled, pooled_opt, b, pilot)
        with torch.no_grad():
            for init, adapted in zip(meta.parameters(), local.parameters()):
                init.lerp_(adapted, .35)
        if (task + 1) % 24 == 0:
            trace.extend([dict(stage=k, step=task + 1, bce=x)
                          for k, x in (("reptile_inner", loss_meta), ("pooled", loss_pool))])
    frozen = {name: hashlib.sha256(b"".join(v.detach().cpu().contiguous().numpy().tobytes()
                                          for v in net.state_dict().values())).hexdigest()
              for name, net in (("reptile", meta), ("pooled", pooled))}
    events = []
    for rho in (.40, .85):
        for snr in (4, 10):
            for task in range(32):
                h = channel(1, rho, held, device)
                support = observation(h, snr, pilot, held)
                query = observation(h, snr, pilot, held)
                for method, net in (("pooled", pooled), ("reptile", meta)):
                    local = copy.deepcopy(net)
                    opt = torch.optim.Adam(local.parameters(), lr=.0008)
                    for step in range(4):
                        if step in (0, 3):
                            errors, total = error_counts(local, query, pilot)
                            events.append(dict(rho=rho, snr=snr, task=task, model=method,
                                               updates=step, support_frames=int(step > 0),
                                               bit_errors=errors, query_bits=total))
                        if step < 3:
                            update(local, opt, support, pilot)
    with (out / "events.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=events[0])
        w.writeheader()
        w.writerows(events)
    rng = np.random.default_rng(291164)
    bank = rng.integers(0, 32, size=(5000, 32))
    summary = []
    for rho in (.40, .85):
        for snr in (4, 10):
            def column(method, updates):
                group = sorted((r for r in events if r["rho"] == rho and r["snr"] == snr
                                and r["model"] == method and r["updates"] == updates),
                               key=lambda r: r["task"])
                assert [r["task"] for r in group] == list(range(32))
                return np.array([r["bit_errors"] / r["query_bits"] for r in group])
            base, paid, meta0, meta1 = [column(m, s) for m, s in (
                ("pooled", 0), ("pooled", 3), ("reptile", 0), ("reptile", 3))]
            for name, values in (("pooled_frozen", base), ("pooled_paid", paid),
                                 ("reptile_frozen", meta0), ("reptile_paid", meta1),
                                 ("paid_reptile_minus_paid_pooled", meta1 - paid),
                                 ("reptile_paid_minus_frozen", meta1 - meta0),
                                 ("pooled_paid_minus_frozen", paid - base)):
                ci = np.quantile(values[bank].mean(1), [.025, .975])
                summary.append(dict(rho=rho, snr=snr, contrast=name, ber_or_delta=float(values.mean()),
                                    lo=float(ci[0]), hi=float(ci[1])))
    with (out / "summary.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary[0]); w.writeheader(); w.writerows(summary)
    receipt = dict(kind="bit-level synthetic support experiment", init_state_sha256=frozen, trace=trace,
                   gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                   common_pretrain_steps=240, per_arm_extra_steps=288, held_tasks=128,
                   support_symbols=12288, query_symbols=12288, average_energy_per_symbol=1,
                   held_input="same block gains for one support and one query frame, independent data and noise",
                   labels="one full public training frame costs 12288 additional symbols for adapted arms",
                   primary_contrast="Reptile vs pooled Adam, each with one support frame and three updates",
                   inference="32 independent channels per cell; 5000 paired channel resamples; lower BER is better",
                   image_scores=0)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    main(p.parse_args().out)
