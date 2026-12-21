"""One GPU-3-only process per shard. Paired measurements with identical trace keys."""
import json,sys,time
from pathlib import Path
import numpy as np
import dataset_r2 as ds
from arena_r1 import phy_r1 as phy

GRANTS = (512,768,1024,1536,2048,4096)
FADING = ('TDLC_120kmh_8dB','StochBlockage_8dB','StochBlockage_10dB','TDLA_30kmh_8dB')
STATIC = 'AWGN_9dB'
CELLS = [(r,1024) for r in (*FADING,*phy.AWGN)] + [(STATIC,n) for n in GRANTS if n!=1024]


def jobs(split):
    for r,n in CELLS:
        if split=="xiph30" and (n!=1024 or r not in (*FADING,STATIC)):
            continue
        for name in (ds.V1 if split=='xiph30' else ds.names(split)):
            for legacy in ([False,True] if split=='cal' and r in FADING else [False]):
                for arm in ('PLH','A3'):
                    yield (arm,name,r,n,0,None,1,0.),legacy


def extra_static():
    for seed in (1,2):
        for name in ds.V1:
            for arm in ('PLH','A3'):
                yield (arm,name,STATIC,1024,seed,None,1,0.),False


def path(split,job,legacy):
    arm,name,r,n,seed,*_ = job
    suffix = f"_s{seed}" if seed else ""
    return ds.HERE/'runtime'/(split if legacy else split+'_final')/f'{arm}_{name}_{r}_{n}_{int(legacy)}{suffix}.json'


def main(split,rank,count):
    from neural_r1.frozen import models,torch
    from link_r2 import run
    from graphs import FastCodec
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    nets = models()
    start = time.monotonic()
    queue = extra_static() if split=='extra' else jobs(split)
    if split=='extra':
        split = 'xiph30'
    for i,(job,legacy) in enumerate(list(queue)[rank::count]):
        dest = path(split,job,legacy)
        if dest.exists():
            continue
        dest.parent.mkdir(exist_ok=True)
        rows = run(job,nets,FastCodec,split,legacy)
        tmp = dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(rows,allow_nan=False,default=lambda x:x.item()))
        tmp.replace(dest)
        print(i,round(time.monotonic()-start,1),dest.name,round(np.mean([x['psnr'] for x in rows]),3),flush=True)


if __name__=='__main__':
    main(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
