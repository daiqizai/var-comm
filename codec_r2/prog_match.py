"""Fit-only matching of intra rate by resampling the two learned QP tables in place."""
import torch
from frozen import dump, load, models, names, rgb2ycbcr
from prog_weights import DEFAULT, install
from train_dcvc_prog import CL, image


@torch.no_grad()
def run():
    state = torch.load(DEFAULT, map_location='cpu', weights_only=True)
    if 'intra_qp_offsets' in state:
        raise RuntimeError('Already matched. Start from the training checkpoint.')
    nets = models(False)
    install(DEFAULT, nets)
    i = nets[0].to(memory_format=CL)
    teacher = models(False)[0].to(memory_format=CL)
    torch.backends.cudnn.allow_tf32 = True
    src = rgb2ycbcr(torch.stack([v[0] for _, v in load('fit')])).contiguous(memory_format=CL)
    cut = torch.tensor(2, device='cuda')
    tables = [i.q_scale_enc, i.q_scale_dec]
    original = [v.clone() for v in tables]
    offsets, rates = [], []
    for k in range(64):
        q = torch.full((40, ), k, device='cuda')

        def rate(net):
            _, _, y, z = image(net, src, q, cut)
            return float((y + z).mean())

        def assign(offset):
            pos = k - offset
            a, b = (0, 4) if pos < 0 else (min(62, int(pos)), min(62, int(pos)) + 1)
            for tab, old in zip(tables, original):
                tab[k].copy_(torch.lerp(old[a], old[b], (pos - a) / (b - a)))

        target, before = rate(teacher), rate(i)
        lo, hi = 0., 3.
        if before > target:
            for _ in range(7):
                mid = (lo + hi) / 2
                assign(mid)
                if rate(i) > target:
                    lo = mid
                else:
                    hi = mid
        else:
            hi = 0.
        shift = (lo + hi) / 2
        assign(shift)
        offsets.append(shift)
        rates.append([target, before, rate(i)])
        print(k, shift, rates[-1], flush=True)
    state['intra_qp_offsets'] = offsets
    for name, tab in zip(('q_scale_enc', 'q_scale_dec'), tables):
        state['i'][name] = tab.cpu()
    tmp = DEFAULT.with_suffix('.tmp')
    torch.save(state, tmp)
    tmp.replace(DEFAULT)
    dump(
        'prog_match_r2.json',
        dict(fit=names('fit'),
             offsets=offsets,
             columns=['target', 'before', 'after'],
             estimated_bpp=rates))


if __name__ == '__main__':
    run()
