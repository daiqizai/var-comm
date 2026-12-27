from pathlib import Path
import os, sys, math, json, tempfile, time, hashlib
C=Path(__file__).resolve().parent/'cache'
tempfile.tempdir=str(C/'tmp')
ROOT=C.parents[3]
T=ROOT/'tracks/track5_codecpilot_clincher'
sys.path.insert(1,str(T))
import numpy as np
import torch
from common_protocol import (load_coco_blindtest,load_openimages_blindtest,ImageEvaluator,
    load_official_swinjscc,swinjscc_encode,swinjscc_decode,phase_witness_metrics)
from optimize import Projection
from protocol import pack, unpack, rotate, channel, SWIN_DATA, load, save

assert os.environ['CUDA_VISIBLE_DEVICES']=='2' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
assert torch.cuda.device_count()==1
torch.cuda.set_per_process_memory_fraction(11.4*2**30/torch.cuda.get_device_properties(0).total_memory)
torch.backends.cuda.matmul.allow_tf32=True
torch.backends.cudnn.allow_tf32=True
torch.set_num_threads(4)
torch.manual_seed(20261227)
def peak():
    return dict(allocated_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30)
def digest(x):
    return hashlib.sha256(x.contiguous().cpu().numpy().tobytes()).hexdigest()
def put(data,name):
    p=C/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2))
    tmp.replace(p)
def unit(a):
    return torch.complex(a.cos(),a.sin())
def payload(y,a):
    return unpack(rotate(y,-a))
def score(project,y,rms,db,a,mask=None):
    u=payload(y,a)
    d=(project(u,rms,db)-u).square()
    if mask is not None:
        d=d*mask
    return d.mean((1,2,3))
@torch.no_grad()
def sweep(project,y,rms,db,order,mask=None,state=None,flip=False):
    if state is None:
        a=y.real.new_zeros(len(y),4)
        best=score(project,y,rms,db,a,mask)
    else:
        a,best=state
    q=math.pi/4
    for i in ([0] if flip else order):
        trials=[]
        for j in range(1,4 if flip else 8):
            b=a.clone()
            if flip:
                for t in range(2):
                    if j & (1<<t):
                        b[:,order[t]]=(b[:,order[t]]/q+4).round().remainder(8)*q
            else:
                b[:,i]=(b[:,i]/q+j).round().remainder(8)*q
            trials.append(b)
        losses=[best]+[score(project,y,rms,db,b,mask) for b in trials]
        best,k=torch.stack(losses).min(0)
        a=torch.stack([a]+trials)[k,torch.arange(len(y),device=y.device)]
    return a,best
