import numpy as np, os
from pathlib import Path
from collections import OrderedDict
from std_arms_r1 import co, ds, fast_fit, Replay
def verify():
    rng=np.random.default_rng(39045)
    records=[]
    for i in range(50):
        name=rng.choice(ds.XIPH)
        start=int(rng.integers(117))
        frames=ds.frames('xiph120',name)[start:start+3]
        codec=['x264','x265','vvenc'][i%3]
        ref=co.Encoder(codec)
        test=Replay(codec,frames,30,OrderedDict())
        cap=int(rng.integers(180,1400))
        hint=int(rng.integers(34,51))
        forced=i%5==0
        if not forced:
            ref.feedback(ref.trial(frames[0],hint),True)
            test.feedback(test.materialize(test.trial(frames[0],hint)),True)
        test.t=1
        a=ref.fit(frames[1],cap,forced)
        b=fast_fit(test,frames[1],cap,hint,forced)
        c=fast_fit(ref,frames[1],cap,hint,forced)
        def details(x):
            return None if x is None else (x.scale,x.qp,ds.sha(x.packet))
        assert details(a)==details(b)==details(c),(i,details(a),details(b),details(c))
        if a:
            assert a.packet==b.packet==c.packet and np.array_equal(a.rec,b.rec)
        records.append(dict(name=str(name),frame=start+1,codec=codec,cap=cap,hint=hint,force=forced,match=details(a)))
        print(i,records[-1],flush=True)
    ds.dump(Path(os.environ['CONV'])/'verification.json',records)
if __name__=='__main__':verify()
