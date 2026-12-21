"""Single visible GPU, bitstream-independent display scoring."""
import json,os,time
from functools import lru_cache
import numpy as np
import torch,lpips
from pytorch_msssim import ms_ssim
from arena_r1 import codec_r1 as co
from suites import matrix,JOBS,STAGE,BASE,ds,dump

def cuda(x):
    return torch.from_numpy(np.ascontiguousarray(x)).cuda().float()
def rgb(a):
    return cuda(a).permute(0,3,1,2).contiguous()
def psnr(e):
    return 10*torch.log10(65025/e.square().flatten(1).mean(1).clamp_min(1.e-10))
@lru_cache(4)
def source(split,name):
    src=np.array(ds.frames(split,name),copy=True)
    return rgb(src),cuda(np.stack(list(map(co.yuv,src)))).flatten(1)
def link_metrics(log):
    n=len(log)
    sent=sum(r['crc'] is not None for r in log)
    holds={f'holds_{cause}':sum(r['outcome']=='hold_'+cause for r in log)
           for cause in ('phy_crc','ref_reject','src_overflow')}
    assert sent+holds['holds_src_overflow']==n
    assert sum(holds.values())==sum(r['outcome'].startswith('hold') for r in log)
    assert all(r['bytes']<=r['capacity'] and r['enh_bytes']<=r.get('enh_capacity',0) for r in log)
    scales={f'scale_{int(s*100)}_pct':100*sum(r['scale']==s for r in log)/sent if sent else None for s in co.SCALES}
    return dict(**holds,**scales,holds_per_clip=sum(holds.values()),
                charged_re_mean=sum(r['charged_re'] for r in log)/n,
                final_bler=holds['holds_phy_crc']/sent if sent else None,
                packets=sent,retries=sum(r['retry'] for r in log),
                enh_sent=sum(r['enh_bytes']>0 for r in log),
                enh_ok=sum(r['outcome']=='ok_enh' for r in log),
                undetected=sum(r['undetected'] for r in log))
@torch.inference_mode()
def main():
    assert os.environ['CUDA_DEVICE_ORDER']=='PCI_BUS_ID' and os.environ['CUDA_VISIBLE_DEVICES']=='1'
    assert torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.cuda.set_per_process_memory_fraction(.42)
    net=lpips.LPIPS(net='alex',verbose=False).eval().cuda()
    jobs,_=matrix()
    JOBS.mkdir(exist_ok=True)
    STAGE.mkdir(exist_ok=True)
    pending=set(jobs)-{p.stem for p in JOBS.glob('*.json')}
    print(torch.cuda.get_device_name(0),len(pending),'pending',flush=True)
    while pending:
        ready=[p for p in STAGE.glob('*.json') if p.stem in pending]
        if not ready:
            if (BASE/'pool_done').exists(): break
            time.sleep(2)
            continue
        for p in ready:
            k=p.stem
            result=json.loads(p.read_text())
            j=result['job']
            assert jobs[k]==j
            src,y0=source(j['split'],j['name'])
            T,_,H,W=src.shape
            paths=[STAGE/(k+s+'.npy') for s in ('.rgb','.yuv')]
            dst=rgb(np.load(paths[0]))
            y,u,v=(y0-cuda(np.load(paths[1])).flatten(1)).split([H*W,H*W//4,H*W//4],dim=1)
            Y=psnr(y)
            weighted=(6*Y+psnr(u)+psnr(v))/8
            batch=12 if H==720 else 60
            sim=[];lp=[]
            for x,z in zip(src.split(batch),dst.split(batch)):
                sim.append(ms_ssim(x/255,z/255,data_range=1,size_average=False))
                lp.append(net(x/127.5-1,z/127.5-1).flatten())
            values=torch.stack([psnr(src-dst),Y,weighted,torch.cat(sim),torch.cat(lp)]).cpu().numpy()
            assert np.isfinite(values).all()
            keys=('rgb_psnr_db','y_psnr_db','yuv_psnr_db','ms_ssim','lpips_alex')
            result['quality']=dict(zip(keys,values.tolist()))
            result['metrics']={**dict(zip(keys,values.mean(axis=1,dtype=float).tolist())),**link_metrics(result['log'])}
            dump(JOBS/p.name,result)
            pending.remove(k)
            p.unlink()
            for path in paths: path.unlink()
            print(len(jobs)-len(pending),k,j['arm'][:2],j['name'],j['regime'],round(result['metrics']['rgb_psnr_db'],3),flush=True)
if __name__=='__main__':main()
