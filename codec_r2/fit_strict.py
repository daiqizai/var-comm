"""Select recurrent feature head using current and re-encoded next RGB losses on fit clips."""
from frozen import load, models, rgb2ycbcr, ycbcr2rgb, dump, names
from train_lca import CL, image_pair, video_pair, boundary
from lca_model import ProgressiveLatticeAdapter, WEIGHTS
import torch
import numpy as np


@torch.inference_mode()
def run():
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    i, p = [m.to(memory_format=CL) for m in models(False)]
    weights = WEIGHTS.with_name('refined.pt') if torch.load(
        WEIGHTS, weights_only=True, map_location='cpu').get('selected') else WEIGHTS
    net = ProgressiveLatticeAdapter.trained('cuda', weights).to(memory_format=CL)
    joint = ProgressiveLatticeAdapter.trained('cuda',
                                              WEIGHTS.with_name("joint.pt")).to(memory_format=CL)
    zero = ProgressiveLatticeAdapter().cuda().to(memory_format=CL)
    stats = []
    refined = net.feature
    for j, (name, rgb) in enumerate(load("fit")):
        q = torch.arange(0, 64, 8, device='cuda') + j % 8
        x = rgb2ycbcr(rgb[:3]).unsqueeze(1).expand(-1, 8, -1, -1, -1)
        cut = torch.ones(8, 1, 1, 1, device='cuda', dtype=torch.long)
        ref = boundary(image_pair(i, zero, x[0], q, cut)[1])
        a, fa, _, _ = video_pair(p, zero, x[1], q, ref, None, cut.bool())
        path = []
        for head in (refined, joint.feature, zero.feature):
            net.feature = head
            path.append(video_pair(p, net, x[1], q, ref, None, cut.bool())[1])
        fr, fj, f0 = path

        def score(f):
            v = p.recon_generation_net(f, p.q_recon[q])
            # Only the previous feature is used for P-to-P continuation.
            nxt = video_pair(p, zero, x[2], q, boundary(v), boundary(f), cut.bool())[2]

            def d(u, t):
                return ((ycbcr2rgb(boundary(u)) - rgb[t]).square().mean((1, 2, 3))).log10() * 10

            return torch.stack((d(v, 1), d(nxt, 2)), -1)

        base = score(fa)
        stats.append(
            torch.stack([
                base - score(v) for v in (fr, fj, f0, f0 - .5 * (fj - f0), f0 - .25 * (fj - f0),
                                          f0 - .125 * (fj - f0), f0 - .25 * (fr - f0),
                                          f0 + .25 * (fr - f0), f0 + .5 * (fr - f0))
            ]).cpu().numpy())
        if j % 10 == 9:
            print(j, np.mean(stats, (0, 2)), flush=True)
    stats = np.mean(stats, 0)
    dump(
        'head_strict_r2.json',
        dict(names=names('fit'),
             methods=[
                 'refined', 'joint', 'none', 'joint_neg_half', 'joint_neg_quarter',
                 'joint_neg_eighth', 'refined_neg_quarter', 'refined_quarter', 'refined_half'
             ],
             metrics=['gain_db', 'next_gain_db'],
             qp_groups_of_eight=stats.tolist(),
             mean=stats.mean(1).tolist()))


if __name__ == '__main__':
    run()
