"""GPU 1 only. All caches are local. Angles are radians and phases are subtracted."""
from pathlib import Path
import os, sys, tempfile, time, math, json
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TRACK = ROOT/'tracks/track5_codecpilot_clincher'
LOCAL = HERE/'cache'
tempfile.tempdir = str(LOCAL)
assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
sys.path.insert(0,str(TRACK))
import torch as t
import numpy as np
from protocol import SWIN_DATA, inputs, load, pack, unpack, rotate, SIZES, CACHE, channel
from packets32 import permutation, shuffle
from optimize import Projection
from common_protocol import phase_witness_metrics, load_official_swinjscc, swinjscc_decode
from tier12_common.backbones import _swin_mod
assert t.cuda.device_count()==1
t.backends.cuda.matmul.allow_tf32 = t.backends.cudnn.allow_tf32 = True
pi = math.pi
DB = [4,7,10]
START = time.monotonic()
def log(*args):
    print(round(time.monotonic()-START,1), *args, flush=True)
def dumps(path, data):
    f = LOCAL/(path.name+'.tmp')
    f.write_text(json.dumps(data,allow_nan=False,separators=(',',':')))
    f.replace(path)
def save(path,/,**data):
    for key,val in data.items():
        if t.is_tensor(val):
            assert val.isfinite().all(),key
            data[key] = val.cpu()
    f = path.with_suffix('.tmp')
    t.save(data,f)
    f.replace(path)
def norm(x):
    return (2*x.square().mean((1,2,3),keepdim=True)).rsqrt()
def fit_mu(train,db):
    x = train[db][0].cuda()
    assert x.shape==(3500,32,16,16)
    mu = x.mean(0,True)
    return mu,norm(x-mu).mean()
def get(name,db,data):
    r,s,phi,_=inputs(name,db,data,False)
    old=load(CACHE/f'A-{name}-{db}.pt')
    assert t.equal(old['truth'],phi.cpu())
    return r,s,phi,data[db][0].cuda()
def adam(loss,a,mask=1):
    """Track 5 update. Store all 12 new candidates, including the final iterate."""
    a=a.clone()
    m,v=t.zeros_like(a),t.zeros_like(a)
    path,vals=[],[]
    for i in range(12):
        with t.enable_grad():
            a.requires_grad_(True)
            val=loss(a)
            g,=t.autograd.grad(val.sum()*128,[a])
        vals.append(val.detach())
        a.requires_grad_(False)
        g=g/128*mask
        m.lerp_(g,.1)
        v.lerp_(g.square(),.001)
        step=(m/(1-.9**(i+1)))/((v/(1-.999**(i+1))).sqrt()+1e-8)
        a.add_(step,alpha=-.135*(.15+.85*.5*(1+math.cos(pi*i/11))))
        path.append(a.clone())
    vals.append(loss(a))
    return t.stack(path,1),t.stack(vals,1)

@t.no_grad()
def scan(loss,a):
    best=loss(a)
    cand,score,path=[a.clone()],[best],[a.clone()]
    for b in (0,1,2,3,'flip',2,1,0):
        choices=[a]
        if b=='flip':
            for pair in [(0,),(1,),(0,1)]:
                c=a.clone()
                for j in pair:
                    c[:,j]=(c[:,j]+pi)%(2*pi)
                choices.append(c)
        else:
            for j in range(1,8):
                c=a.clone()
                c[:,b]=(a[:,b]+j*pi/4)%(2*pi)
                choices.append(c)
        costs=[best]+[loss(c) for c in choices[1:]]
        cand.extend(choices[1:])
        score.extend(costs[1:])
        best,k=t.stack(costs).min(0)
        a=t.stack(choices)[k,t.arange(len(k),device=k.device)]
        path.append(a)
    traj,vals=adam(loss,a)
    return dict(path=t.stack(path,1),pool=t.cat([t.stack(cand,1),traj],1),
                scores=t.cat([t.stack(score,1),vals[:,1:]],1),est=traj[:,-1])

def modelfun(project,r,s,db,mu=0,cbar=1):
    def forward(u):
        f=project(u/cbar+mu,s,db)
        if t.is_tensor(mu):
            f=f-mu
            f=f*norm(f)
        return f
    def loss(a):
        u=unpack(rotate(r,-a))
        return (forward(u)-u).square().mean((1,2,3))
    return loss

def joinrows(rows):
    return {k:t.cat([row[k] for row in rows]) for k in rows[0]}
def file(mode,name,db):
    return LOCAL/f'{mode}-{name}-{db}.pt'
def hidden(n,name,db):
    rng=t.Generator(device='cuda').manual_seed(990000+100*list(SIZES).index(name)+db)
    return 1-2*t.randint(2,(n,4),device='cuda',generator=rng)
def modify(mode,x,s,name,db,train):
    mu,cbar=0,1
    aux={}
    if mode=='zm':
        mu,cbar=fit_mu(train,db)
        x=(x-mu)*norm(x-mu)
    if mode=='hidden':
        sign=hidden(len(x),name,db)
        x=unpack(pack(x)*sign[...,None,None,None])
        aux.update(sign=sign)
    if mode=='perm':
        x=unpack(pack(x).flip(1))
    if mode=='mosaic':
        idx=permutation(len(x),db,'cuda')
        assert (idx.sort(1).values.diff(dim=1)>0).all()
        assert (idx.sort(0).values==t.arange(len(x),device='cuda')[:,None]).all()
        x=unpack(shuffle(pack(x),idx))
        # one RMS per composite, matching the scalar side channel
        s=s[idx].square().mean(1).sqrt()
        aux.update(sources=idx)
    return x,s,mu,cbar,aux

@t.no_grad()
def main():
    project=Projection()
    fp,ids=load_official_swinjscc(256)
    train=load(SWIN_DATA/'train.pt')
    for mode in ['base','zm','perm','mosaic','hidden']:
        for name in (['coco'] if mode in ['perm','mosaic'] else SIZES):
            data=load(SWIN_DATA/f'{name}.pt')
            assert project.ids.tolist()==data['ids']==ids[:32]
            for db in DB:
                dst=file(mode,name,db)
                if dst.exists():continue
                r,s,phi,x=get(name,db,data)
                x,s,mu,cbar,aux=modify(mode,x,s,name,db,train)
                y,p=channel(x,name,db,True)
                assert t.equal(p,phi)
                rows=[]
                for rb,sb,pb in zip(y.split(32),s.split(32),phi.split(32)):
                    loss=modelfun(project,rb,sb,db,mu,cbar)
                    rows.append(dict(**scan(loss,t.zeros_like(pb)),Jtrue=loss(pb)))
                out=joinrows(rows)
                if mode in ('base','zm'):
                    rx=unpack(rotate(y,-out['est']))/cbar+mu
                    rec=swinjscc_decode(fp,ids,rx,s,256,db,16)
                    aux.update(psnr=-10*((rec-data['rgb'].cuda().float()/255).square().mean((1,2,3))).log10())
                energy=x.square().sum((1,2,3))
                if mode=='zm':assert (energy-4096).abs().max()<.005
                save(dst,**out,**aux,phi=phi,energy=energy,rms=s,cbar=cbar)
                log(mode,name,db,'J',float(out['Jtrue'].mean()),'bad',int(((out['est']-phi).cos()<.70710678).any(1).sum()),'psnr',float(aux.get('psnr',t.zeros(1)).mean()))
if __name__=='__main__':main()
