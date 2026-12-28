import guard
import sys
import time
from data import load,fold,SEEDS,RATES,TASKS
from threadpoolctl import threadpool_limits

def work(kind,f):
    if kind=='N':
        import neural as codec
        codec.torch.set_num_threads(1)
        codec.torch.use_deterministic_algorithms(True)
    else:
        import classical as codec
    start = time.monotonic()
    with threadpool_limits(limits=1):
        ids,tasks = fold(load(),f)
        for task in TASKS:
            train,test = tasks[task]
            shared = codec.features(train,test,4 if task=='four' else 1)
            for seed in SEEDS:
                for r in RATES:
                    if (guard.CACHE/f'{kind}_{f}_{seed}_{task}_{r}.npz').exists():
                        continue
                    codec.run(ids,shared,test,r,seed,f,task)
                    print(kind,f,task,seed,r,round(time.monotonic()-start,2),flush=True)
    assert not guard.violations

if __name__=='__main__':
    work(sys.argv[1],int(sys.argv[2]))
