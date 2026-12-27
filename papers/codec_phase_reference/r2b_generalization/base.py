import math,os,hashlib,json,time
from pathlib import Path
import torch,numpy as np
from common_protocol import (load_imagenet300,load_coco_blindtest,load_kodak24,load_official_swinjscc,phase_witness_metrics)
from tier12_common.backbones import _swin_mod,load_sd15_vae
from tier12_common.paths import SWIN_CKPT,WEIGHTS_ROOT
from conv import normalized,Codec
assert os.environ['CUDA_VISIBLE_DEVICES']=='3' and torch.cuda.device_count()==1
assert torch.cuda.get_device_properties(0).pci_bus_id==211
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
DIR=Path(__file__).resolve().parent
assert Path.cwd()==DIR
NAMES={'swin':'Frozen_SwinJSCC_k32','standard':'Standard_ConvNeXt_JSCC_k32','odd':'OddSymmetric_ConvNeXt_JSCC_k32','vae':'Matched_SD15_VAE_Quadrants'}
DBS=[1,4,7,10]
def dump(obj,file):
    path=Path(file)
    tmp=DIR/(path.name+'.part')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    tmp.replace(path)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for data in iter(lambda:f.read(2**22),b''): h.update(data)
    return h.hexdigest()
def images(split):
    if split=='train': return torch.load('train.pt',weights_only=True)
    if split=='dev': return load_imagenet300('dev')
    return torch.cat([load_coco_blindtest(150),load_kodak24(256)])
def fingerprints(x):
    if x.dtype!=torch.uint8: x=(x*255).round().byte()
    return [hashlib.sha256(t.tobytes()).hexdigest() for t in x.contiguous().numpy()]

class Model:
    def __init__(self,kind):
        self.kind=kind
        self.side=32 if kind=='vae' else 16
        self.bs=dict(swin=48,vae=12,standard=96,odd=96)[kind]
        if kind=='swin':
            self.net,ids=load_official_swinjscc(256)
            self.net.half()
            self.ids=torch.tensor(ids,device='cuda')
            self.ckpt=SWIN_CKPT
        elif kind=='vae':
            wrapper=load_sd15_vae()
            self.net=wrapper.vae
            self.factor=wrapper.scale
            self.ckpt=WEIGHTS_ROOT/'sd15_fp16/vae/diffusion_pytorch_model.safetensors'
            if not Path('stats.pt').exists():
                x=images('train')
                z=torch.cat([self.raw_vae(t.cuda().float()/255) for t in x.split(self.bs)])
                std,mu=torch.std_mean(z,dim=(0,2,3),correction=0,keepdim=True)
                assert torch.isfinite(std).all() and (std>0).all()
                torch.save((std.cpu(),mu.cpu()),'stats.pt')
            self.std,self.mu=[a.cuda() for a in torch.load('stats.pt',weights_only=True)]
        else:
            self.ckpt=Path(kind+'.pt')
            assert json.loads(Path(kind+'.json').read_text())['steps']==4000
            self.net=Codec(kind=='odd')
            self.net.load_state_dict(torch.load(self.ckpt,weights_only=True,map_location='cpu'))
            self.net.eval().requires_grad_(False).cuda().to(memory_format=torch.channels_last)
        assert not self.net.training and not any(t.requires_grad for t in self.net.parameters())
    def raw_vae(self,x):
        return self.net.encode((x*2-1).half().contiguous(memory_format=torch.channels_last)).latent_dist.mean.float()*self.factor
    def configure(self,k,db):
        self.k,self.db=k,db
        self.cond=max(db,1) if self.kind=='swin' else db
    def enc(self,x):
        if self.kind=='vae':
            z=(self.raw_vae(x)-self.mu)/self.std
        elif self.kind=='swin':
            e=self.net.encoder
            z=e.patch_embed(x.half())
            for layer in e.layers: z=layer(z)
            z=_swin_mod(e,e.norm(z),z.new_full((len(x),1),self.cond),'1')
            z=_swin_mod(e,z,z.new_full((len(x),1),max(self.k,32)))
            z=z.transpose(1,2).reshape(len(x),320,16,16).index_select(1,self.ids[:self.k]).float()
        else:
            z=self.net.encoder(x,x.new_full((len(x),),self.db))
        return normalized(z)
    def dec(self,u,r):
        z=u*r
        if self.kind=='vae':
            y=((z*self.std+self.mu)/self.factor).half().contiguous(memory_format=torch.channels_last)
            return (self.net.decode(y).sample.float()*.5+.5).clamp(0,1)
        if self.kind=='swin':
            d=self.net.decoder
            z=z.half()
            z=z.new_zeros(len(z),320,16,16).index_copy_(1,self.ids[:self.k],z)
            z=_swin_mod(d,z.flatten(2).transpose(1,2).contiguous(),z.new_full((len(z),1),self.cond))
            for layer in d.layers: z=layer(z)
            return z.reshape(len(z),256,256,3).permute(0,3,1,2).float().clamp(0,1)
        return self.net.decoder(z,z.new_full((len(z),),self.db))
    def project(self,u,r):
        return self.enc(self.dec(u,r))[0]
    def rgb(self,u,r):
        x=self.dec(u,r)
        return (x+1)*.5 if self.kind=='odd' else x
    def send(self,x):
        return self.enc(x*2-1 if self.kind=='odd' else x)

def grid(side,g,layout):
    rows=2**(int(math.log2(g))//2)
    cols=g//rows
    i=torch.arange(side,device='cuda')
    if layout=='tile':
        b=(i[:,None]*rows//side)*cols+i[None,:]*cols//side
    else:
        assert layout=='stride'
        b=(i[:,None]%rows)*cols+i[None,:]%cols
    assert (torch.bincount(b.flatten())==side**2//g).all()
    return b
def rotate(x,phi,b):
    a=phi[:,b][:,None]
    c,s=a.cos(),a.sin()
    re,im=x[:,::2],x[:,1::2]
    return torch.stack([re*c-im*s,im*c+re*s],2).flatten(1,2)
def mse(y,x):
    return (y-x).square().mean((1,2,3))
def channel(model,x,split,g,layout):
    k,side,db=model.k,model.side,model.db
    seed=(420000 if split=='dev' else 840000)+100*(db+3)
    rng=lambda v:torch.Generator(device='cuda').manual_seed(seed+v)
    n=150 if split=='dev' else 174
    idx=torch.arange(n,device='cuda')
    if split=='b3': idx=torch.cat([idx[:76],idx[150:]])
    phi=(2*math.pi*torch.rand(n,16,device='cuda',generator=rng(0)))[idx,:g]
    sigma=math.sqrt(.5*10**(-db/10))
    noise=torch.randn(n,16384,device='cuda',generator=rng(1))[idx,:k*side*side].reshape(len(idx),k,side,side)*sigma
    x=x[idx]
    z,r=map(torch.cat,zip(*(model.send(t) for t in x.split(model.bs))))
    assert z.shape==noise.shape
    power=(2*z.square().mean((1,2,3))-1).abs().max().item()
    assert power<1e-5
    b=grid(side,g,layout)
    y=rotate(z,phi,b)+noise
    return x,z,r,b,y,phi,dict(seed=seed,noise_seed=seed+1,power_max_abs_error=power,noise_power=2*noise.square().mean().item(),scale=r.flatten().tolist())
