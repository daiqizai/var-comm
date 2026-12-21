from arena_r1 import dataset_r1 as ds, codec_r1 as co, phy_r1 as phy
import time, json, os
from pathlib import Path
def benchmark():
    frames=ds.frames('xiph120','foreman')
    enc=co.Encoder('vvenc')
    b=phy.Budget()
    capacity=phy.cap(7,b.sizes('full')[0])
    t=time.perf_counter()
    rows=[]
    for i,image in enumerate(frames):
        c=enc.fit(image,capacity,force_idr=i%30==0)
        enc.feedback(c,c is not None)
        rows.append([i,c.scale if c else None,c.qp if c else None,time.perf_counter()-t])
        print(rows[-1],flush=True)
    ds.dump(Path(os.environ['CONV'])/'benchmark.json',dict(codec='vvenc',clip='foreman',capacity=capacity,elapsed_s=rows[-1][-1],rows=rows))
if __name__=='__main__': benchmark()
