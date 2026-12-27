"""Additional training-only engineering checks for split isolation, erasures and CPU timing."""
import itertools
import time

import run_exp4_gtsrb_glrt as exp
import numpy as np


def main():
    args = exp.options()
    _,labels,x = exp.load(exp.records(args.dev_manifest),args.raw_dir,'dev_train')
    model = exp.Model(x,labels)
    sig = exp.REGIMES['conflict']
    (y,state,var),_,lost = exp.transmit(x[0],sig,0)
    assert lost<=2
    packets = exp.encode(y.astype('u1'),state,sig)
    for dropped in itertools.combinations(range(16),3):
        yy,ss,vv = exp.decode([p for j,p in enumerate(packets) if j not in dropped])
        for j in range(36):
            intact = all(k not in dropped for k in range(192*j//496,(192*j+191)//496+1))
            assert ss[j]==intact*state[j] and vv[j]==intact*var[j]
            assert np.array_equal(yy[j],y[j]*intact)
    print('560 triple erasures verified')
    for seed,im in enumerate(x):
        (y,state,var),_,lost = exp.transmit(im,sig,seed)
        a,b = exp.partition(state,seed,.5)
        assert not (a&b).any() and np.array_equal(a|b,state>0)
        if lost<=2:
            assert a.sum()==b.sum()==17
            assert all(abs(int((a&(state==s)).sum())-int((b&(state==s)).sum()))==1 for s in (1,2))
        qa,_,gen = model.score(model.stats(y),a,var,y)
        alt = y.copy()
        alt[~a] = 255-alt[~a]
        shuffled = var.copy()
        shuffled[b] = var[b][::-1]
        qb,_,other = model.score(model.stats(alt),a,shuffled,alt)
        assert np.array_equal(qa,qb) and np.array_equal(gen,other)
    print(len(x),'train tracks, split invariance verified')
    stats = model.stats(y)
    times = []
    for i in range(1050):
        start = time.perf_counter_ns()
        model.score(stats,b,var)
        mid = time.perf_counter_ns()
        model.score(model.stats(y),b,var)
        end = time.perf_counter_ns()
        if i>=50:
            times.append([mid-start,end-mid])
    print('milliseconds per 43 classes, columns cached / including stats, rows median / p95')
    print(np.percentile(times,[50,95],axis=0)/1e6)


if __name__=='__main__':
    main()
