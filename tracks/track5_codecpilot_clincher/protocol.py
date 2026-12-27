"""Read-only access to matched Wave 1 samples and channel code."""
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'cache'
T1 = HERE.parent / 'track1_vecflow'
T3 = HERE.parent / 'track3_copulapilot'
sys.path[1:1] = [str(T3), str(T1)]
from config32 import CACHE as SWIN_DATA, O, U, D, FC
from packets32 import channel, pack, unpack, rotate, Q

SIZES = {'coco': 200, 'imagenet': 150, 'kodak': 24}
PHASE = 'CodecPilot_Cont'
GAIN = 'CodecPilot_GainPhase'
CLEAN = 'CodecPilot_ManifoldBlanking'
FLOW = 'Blind_VAE_CycleSync+VecFlow_RDP_eta0.75_NFE2'
COARSE = 'Coarse_8PSK'
AGC = 'Blind_PowerNorm_Only'
M4 = 'Blind_PowerNorm+M4_Phase'
OG = 'Oracle_GainPhase_CSI'
STANDARD = 'Standard_SwinJSCC'
CLIP = 'PHY_Huber_AmplitudeClip'
MASK = 'Oracle_ImpulseMask'
UNSYNC = 'Unsynced_VecFlow_NFE2'
WIENER = 'Blind_VAE_CycleSync+Linear_MMSE_Wiener'
OF = 'Oracle_Phase_CSI+VecFlow_RDP_eta0.75_NFE2'

def setup():
    assert os.environ['CUDA_VISIBLE_DEVICES']=='3' and os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID'
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(13*2**30/torch.cuda.get_device_properties(0).total_memory)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(torch.__version__, torch.cuda.get_device_name())

def peak():
    return round(torch.cuda.max_memory_reserved()/2**30, 3)

def load(path):
    return torch.load(path, map_location='cpu', weights_only=True)

def save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(path)

def inputs(name, db, data, joint):
    x,rms = (v.cuda() for v in data[db])
    r,phi = channel(x, name, db, True)
    truth = load(SWIN_DATA / f'metrics-{name}-{db}.pt')['B']['angles'][O]
    assert len(x)==SIZES[name] and torch.equal(phi.cpu(),truth)
    if not joint:
        return r,rms,phi,None
    n = min(len(x),100)
    rng = torch.Generator(device='cuda').manual_seed(seed(52,name,db))
    alpha = .5+1.3*torch.rand((n,4),device='cuda',generator=rng)
    r = r[:n] + rotate(pack(x[:n]),phi[:n])*(alpha-1)[...,None,None,None]
    return r,rms[:n],phi[:n],alpha

def seed(prefix,name,db):
    return prefix*10000+100*(list(SIZES).index(name)+1)+db

def agc(r,db):
    return (r.abs().square().mean((2,3,4))-10**(-db/10)).clamp_min(.01).sqrt()

def equalize(r,theta,gain):
    return rotate(r,-theta)/gain[...,None,None,None]
