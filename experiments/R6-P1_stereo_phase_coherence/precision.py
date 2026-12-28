import guard
import numpy as np
import torch
from models import Models, gpu, check
from run_stage_a import crop_bank, codec_bank, score
from stereo import center, records, rgb


def main():
    data = [center(rgb(r['path'])) for r in records('oi_r6_dev128')[:4]]
    m = Models()
    evidence = []
    with gpu('A precision and indexing audit') as run:
        m.cuda()
        for image in data:
            im = torch.as_tensor(image,device='cuda').permute(2,0,1).float()/255
            bank = crop_bank(im,0)
            rec = codec_bank(m,bank,'VAE')
            # 256 individually specified real-image crops. No deduplication.
            errs = []
            for d in range(32):
                check()
                x = torch.stack([im[:,:,10+d-k:202+d-k] for k in range(8)])
                y = codec_bank(m,x,'VAE')
                errs.append((y-rec[[7+d-k for k in range(8)]]).abs().max().item())
            ref = score(m,im,0,'VAE',rec)
            m.vae.float()
            full = torch.cat([m.decode(m.encode(x)) for x in bank.split(2)])
            compare = score(m,im,0,'VAE',full)
            m.vae.half()
            evidence.append(dict(q_max_abs=max(errs),mae=(full-rec).abs().mean().item(),
                                 fp16_mse=(rec-bank).square().mean().item(),
                                 fp32_mse=(full-bank).square().mean().item(),
                                 fp16_disparity=ref[:,2:4].mean(0).tolist(),
                                 fp32_disparity=compare[:,2:4].mean(0).tolist()))
        run['images'] = evidence
    guard.dump('precision.json',evidence)


if __name__=='__main__':
    main()
