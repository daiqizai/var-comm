import sys,time,json,traceback,os
import numpy as np
from matrix import jobs,file,R
from neural_r1.frozen import models,torch
from link_runner import run
from graphs import FastCodec


def worker(rank,count):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    nets = models()
    start = time.monotonic()
    done = 0
    for job in jobs(json.loads((R/'match.json').read_text()) if (R/'match.json').exists() else None)[rank::count]:
        out = file(job)
        if out.exists(): continue
        if (R/'pause').exists(): break
        try:
            rows = run(job,nets,FastCodec)
            assert len(rows)==120
            tmp = out.with_suffix(f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(dict(job=job,rows=rows),allow_nan=False,
                           default=lambda x:x.item(),separators=(',',':')))
            tmp.replace(out)
            done += 1
            print(done,round(time.monotonic()-start,1),out.name,round(np.mean([r['psnr'] for r in rows]),3),flush=True)
        except Exception:
            print('ERROR',job,flush=True)
            traceback.print_exc()
            if not done: raise


if __name__=='__main__':
    worker(int(sys.argv[1]),int(sys.argv[2]))
