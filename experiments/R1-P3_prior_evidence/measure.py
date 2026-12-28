"""One frozen, offline, paired denoising pass on GPU 3."""
import subprocess
import sys
import time

from runtime import SD, visual_imports
import numpy as np
from scenes import facts, render

with visual_imports():
    import torch
    from diffusers import AutoencoderKL, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer


@torch.inference_mode()
def measure(confirm):
    free=subprocess.check_output(['nvidia-smi','-i','3','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
    print('free MiB',free)
    assert int(free)>17000
    start=time.monotonic()
    torch.cuda.set_per_process_memory_fraction(13*2**30/torch.cuda.get_device_properties(0).total_memory)
    seeds=np.r_[1000:1060,10000:10080] if confirm else np.r_[1000:1060,2000:2060]
    n=len(seeds)
    def model(cls,name):
        m=cls.from_pretrained(str(SD/name),local_files_only=True,torch_dtype=torch.float16).eval().requires_grad_(False).to('cuda',dtype=torch.float16)
        assert all(p.dtype==torch.float16 for p in m.parameters())
        return m
    vae=model(AutoencoderKL,'vae')
    imgs=np.stack([render(s,f) for s in seeds for f in range(2)])
    x=torch.tensor(imgs,device='cuda').permute(0,3,1,2).half()/127.5-1
    z=torch.cat([vae.encode(u).latent_dist.mean for u in x.split(12)])
    assert z.dtype==torch.float16 and z.isfinite().all()
    z=z.float().view(n,2,4,32,32)*vae.config.scaling_factor
    del vae,x
    norm=(z[:,1]-z[:,0]).square().flatten(1).sum(1).cpu().numpy()
    strength=np.array([1.5,3.,5.])
    energy=np.array([norm[:60][seeds[:60]%6==d].mean() for d in range(6)])
    gamma=2*strength/(energy[:,None]+2*strength)
    h=torch.tensor(gamma[seeds%6],device='cuda',dtype=torch.float32)[:,None,:,None,None,None]
    def noise(s):
        return torch.randn(9,4,32,32,generator=torch.Generator().manual_seed(int(s)+123456))
    e=torch.stack([noise(s) for s in seeds]).cuda()
    eta=e[:,0]
    y=h.sqrt()*z[:,:,None]+(1-h).sqrt()*eta[:,None,None]
    y=torch.cat([eta[:,None],y.flatten(1,2)],1)
    print('energy',energy)
    tok=CLIPTokenizer.from_pretrained(str(SD/'tokenizer'),local_files_only=True)
    clip=model(CLIPTextModel,'text_encoder')
    prompts=[]
    for pair in facts:
        for context in ['definitely '+pair[0]+', '+pair[0],'possibly '+pair[0],'a photo','possibly '+pair[1],'definitely '+pair[1]+', '+pair[1]]:
            for fact in pair: prompts.append('a picture of '+fact+', context: '+context)
    ids=tok(prompts,padding='max_length',max_length=77,truncation=True,return_tensors='pt').input_ids.cuda()
    emb=clip(ids).last_hidden_state
    assert emb.dtype==torch.float16 and emb.isfinite().all()
    del clip
    unet=model(UNet2DConditionModel,'unet').to(memory_format=torch.channels_last)
    steps=torch.arange(150,851,100,device='cuda')
    ab=(1-torch.linspace(.00085**.5,.012**.5,1000,device='cuda').square()).cumprod(0)[steps]
    losses=[]
    print('UNet start',time.monotonic()-start)
    # Flatten template, channel, context, hypothesis, diffusion step.
    index=torch.arange(n*7*5*2*8,device='cuda')
    domains=torch.tensor(seeds%6,device='cuda')
    for j,ix in enumerate(index.split(32)):
        i,k,m,b,l=ix//560,ix//80%7,ix//16%5,ix//8%2,ix%8
        a=ab[l,None,None,None]
        eps=e[i,1+l]
        noisy=(a.sqrt()*y[i,k]+(1-a).sqrt()*eps).half().contiguous(memory_format=torch.channels_last)
        out=unet(noisy,steps[l],emb[domains[i]*10+m*2+b],return_dict=False)[0]
        if j==0:
            assert out.dtype==torch.float16 and out.isfinite().all() and torch.equal(noisy[:8],noisy[8:16])
            sample=float(out.float().square().mean())
        losses.append((out.float()-eps).square().flatten(1).double().sum(1))
        if j%100==0:
            torch.cuda.synchronize()
            print(j,len(index)//32,time.monotonic()-start,torch.cuda.max_memory_reserved()/2**30)
    errors=torch.cat(losses).view(n,7,5,2,8).cpu().numpy()
    assert np.isfinite(errors).all()
    np.savez('confirm_raw.npz' if confirm else 'raw.npz',errors=errors,seeds=seeds,gamma=gamma,norm=norm,
             z=z.cpu().numpy(),y=y.cpu().numpy(),seconds=time.monotonic()-start,
             reserved_GiB=torch.cuda.max_memory_reserved()/2**30,allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
             sample_ms=sample,free_MiB=int(free),prompts=prompts)
    print('done',time.monotonic()-start)

if __name__=='__main__': measure('--confirm' in sys.argv)
