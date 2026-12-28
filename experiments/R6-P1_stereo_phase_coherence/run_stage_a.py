import guard
import sys
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from stereo import natural, center, zncc, gray, mono, box
from models import Models, gpu, check

COLS = 'image a codec d k zncc raft lin cov mse_l lpips_l mse_r lpips_r'.split()


def codec_bank(m, x, mode):
    if mode in ('VAE','tight'):
        return torch.cat([m.decode(m.encode(t)) for t in x.split(8)])
    if mode=='identity':
        return x
    if mode=='aa':
        w = torch.exp(-torch.arange(-12,13,device=x.device).float().square()/32)
        w /= w.sum()
        w = (w[:,None]*w).expand(3,1,25,25)
        x = F.conv2d(F.pad(x,(12,)*4,mode='reflect'),w,groups=3)
    return F.interpolate(x[:,:,::8,::8],scale_factor=8,mode='bicubic',align_corners=False).clamp(0,1)


def crop_bank(im,a,tight=False):
    if tight:
        return torch.stack([im[:,32:160,42+q:170+q] for q in range(-7,40)])
    return torch.stack([im[:,:,10-a+q:202-a+q] for q in range(-7,32)])


def score(m, im, a, mode, bank):
    tight = mode=='tight'
    x0,end = (39,117) if tight else (36,124)
    halo = 0 if tight else 4
    if tight:
        l = bank[7:8]
        # Only RAFT/monocular values need the last k columns. Use another
        # independently decoded tight crop at q+8 (same grid phase).
        right = torch.cat((bank[:39],bank[8:,:,:,120:]),3)
    else:
        l = bank[7:8,:,32:160,32+a:160+a]
        right = bank[:,:,32:160,32+a-halo:167+a]
    l0 = im[None,:,32:160,42:170]
    lm,lp = mono(m,l,l0)
    grad = (gray(l0).roll(-1,2)-gray(l0).roll(1,2))*.5
    def window(t):
        return t[:,None,12:116,x0-4:end+4]
    g = window(grad)
    el = window(gray(l)-gray(l0))
    n = 32 if mode=='identity' else 256
    result = []
    for ii in torch.arange(n,device=im.device).split(64):
        d,k = (ii,ii*0) if n==32 else (ii//8,ii%8)
        def gather(t, start, width):
            return t.gather(3,(start[:,None,None,None]+torch.arange(width,device=t.device)).expand(-1,3,128,-1))
        r = gather(right[d-k+7],k,128+halo)
        r0 = gather(im[None,:,32:160].expand(len(d),-1,-1,-1),42+d,128)
        ll = l.expand(len(d),-1,-1,-1)
        z = zncc(ll,r,x=x0,end=end,halo=halo)
        rr = r[:,:,:,halo:]
        f = m.flow(ll,rr)[:,16:112,x0:end]
        rm,rp = mono(m,rr,r0)
        er = (gray(rr)-gray(r0))[:,None,12:116].gather(3,
              (torch.arange(x0-4,end+4,device=d.device)-d[:,None])[:,None,None].expand(-1,1,104,-1))
        lin = (box(g*(el-er))/(box(g*g)+1e-4/81)).square().mean((1,2,3))
        cov = (g*g*el*er)[:,:,4:-4,4:-4].mean((1,2,3))
        def loss(t):
            return (t-d[:,None,None]).square().mean((1,2))
        result.append(torch.stack([d,k,loss(z),loss(f),lin,cov,lm.expand_as(d),lp.expand_as(d),rm,rp],1))
    out = torch.cat(result)
    if n==32:
        out = out.repeat_interleave(8,0)
        out[:,1] = torch.arange(256,device=im.device)%8
    return out


def run():
    data = np.stack([center(im) for im in natural()])
    m = Models()
    rows = []
    with gpu('A') as receipt:
        m.cuda()
        for i,image in enumerate(data):
            check()
            im = torch.as_tensor(image,device='cuda').permute(2,0,1).float()/255
            for a in ([0,3] if i<32 else [0]):
                bank = crop_bank(im,a)
                for mode in (['VAE'] if a else ['VAE','identity','decimate','aa']+(['tight'] if i<32 else [])):
                    rec = codec_bank(m,crop_bank(im,0,True) if mode=='tight' else bank,mode)
                    if mode=='VAE' and a==0 and i<4:
                        pairs = [(0,7),(7,7),(0,0),(31,0),(15,5),(12,2),(22,1),(31,7)]
                        test = torch.stack([im[:,:,10+d-k:202+d-k] for d,k in pairs])
                        direct = codec_bank(m,test,'VAE')
                        err = (direct-rec[[d-k+7 for d,k in pairs]]).abs().max().item()
                        receipt.setdefault('q_max_abs',[]).append(err)
                        if not i:
                            m.vae.float()
                            full = codec_bank(m,test[:2],'VAE')
                            diff = (full-direct[:2]).abs()
                            receipt.update(fp32_mae=diff.mean().item(),fp32_max=diff.max().item(),
                                           fp32_mse=(full-test[:2]).square().mean().item(),
                                           fp16_mse=(direct[:2]-test[:2]).square().mean().item())
                            m.vae.half()
                    arr = score(m,im,a,mode,rec).cpu().numpy()
                    assert np.isfinite(arr).all()
                    rows.extend((i,a,mode,*r) for r in arr)
            if i%8==0:
                print(i,time.strftime('%T'),flush=True)
    pd.DataFrame(rows,columns=COLS).to_csv(guard.OUT/'stage_a_per_image.csv',index=False)


if __name__=='__main__':
    if '--summary' not in sys.argv:
        run()
    from analysis_a import summarize
    summarize()
