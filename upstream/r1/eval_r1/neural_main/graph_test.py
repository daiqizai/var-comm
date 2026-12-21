from link_runner import *
from neural_r1.frozen import models
from graphs import FastCodec
import time
from matrix import read,B,R
nets=models()
for arm in (S2,A3,A2,A1,OR,S2):
    job=arm,'foreman',B,1024,0,None,1,0.
    t=time.time()
    actual=run(job,nets,FastCodec)
    print(arm,time.time()-t,flush=True)
    import json
    actual=json.loads(json.dumps(actual,default=lambda v:v.item()))
    for row,ref in zip(actual,read(job)):
        assert row==ref,(row,ref)
print('PASS')
