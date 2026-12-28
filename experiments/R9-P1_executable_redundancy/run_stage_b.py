import guard
import hashlib
import json
import sys
import time
import numpy as np
from common import ARMS, BITS, KEYS, REGIMES, OUT, dump, save
from ring import batches, soundness, pool, fit_bins, at_width, canonical, tabulate, source


def digest(filename):
    return hashlib.sha256(open(filename,'rb').read()).hexdigest()


def calibrate():
    freeze = dict(keys=[key.hex() for key in KEYS], soundness=soundness(), regimes={},
                  encoder_sha256=digest('ring.py'), bootstrap_seed=912999, draws=19999)
    rows = []
    for regime in REGIMES:
        cal = list(batches(regime,'cal'))
        bins = fit_bins(cal)
        totals = {}
        for x in cal:
            for name,v in pool(x,bins).items():
                totals.setdefault(name,np.zeros(4))
                for j,b in enumerate(BITS):
                    totals[name][j] += x.score(at_width(v,b),b)[:,0].sum()
        winners = [max(totals,key=lambda name:totals[name][j]) for j in range(4)]
        freeze['regimes'][regime] = dict(winners=winners,bins=[v.hex() for v in bins])
        for name,t in totals.items():
            rows.append(dict(regime=regime,candidate=name,**{f'b{b}':val/1024 for b,val in zip(BITS,t)},
                             wins=' '.join(str(b) for b,w in zip(BITS,winners) if w==name)))
        del cal
    save('stage_b_calibration_pool',rows)
    print((OUT/'stage_b_calibration_pool.csv').read_text(),flush=True)
    freeze['pool_sha256'] = digest(OUT/'stage_b_calibration_pool.csv')
    dump('stage_b_freeze',freeze)


def develop():
    frozen = json.loads((OUT/'stage_b_freeze.json').read_text())
    assert frozen['keys'] == [key.hex() for key in KEYS]
    assert frozen['encoder_sha256'] == digest('ring.py')
    assert frozen['pool_sha256'] == digest(OUT/'stage_b_calibration_pool.csv')
    index = []
    for regime in REGIMES:
        reg = frozen['regimes'][regime]
        bins = [bytes.fromhex(v) for v in reg['bins']]
        sessions = []
        for x in batches(regime,'dev'):
            t = pool(x,bins)
            random_tags = {'E':tabulate('outcome',x.keys),
                           'S':tabulate('canon',canonical(x.p)),
                           'S_raw':tabulate('raw',x.p)}
            scores = []
            for j,b in enumerate(BITS):
                tags = dict(random_tags,P=x.syndrome,C=at_width(t[reg['winners'][j]],b))
                a = np.stack([x.score(tags[name],b) for name in ARMS],axis=1)
                if b >= 8:
                    assert (a[:,2,0]==1).all()
                scores.append(a)
            sessions.append(np.stack(scores,axis=1))
        acc = np.concatenate(sessions)
        initial,program,holes,_ = source(regime,'dev',4096)
        for j,b in enumerate(BITS):
            name = f'stage_b_{regime}_{b}'
            rows = []
            for n,r in enumerate(acc[:,j]):
                row = dict(id=n,forward=32+b,metadata=0,feedback=0,tables=16,
                           P_unique=int(b>=8))
                for k,arm in enumerate(ARMS):
                    row[arm],row[arm+'_wrong'] = r[k]
                rows.append(row)
            save(name,rows)
            index.append(dict(regime=regime,b=b,file=name+'.csv',sessions=len(rows),
                              sha256=digest(OUT/(name+'.csv'))))
        save('stage_b_source_'+regime,[
            dict(id=n,initial=bytes(initial[n].astype('u1')).hex(),program=''.join('%x'%i for i in program[n]),
                 e1=holes[n,0],e2=holes[n,1]) for n in range(4096)])
        print('DEV complete',regime,flush=True)
    save('stage_b_per_session',index)


if __name__ == '__main__':
    for phase in (sys.argv[1:] or ['cal','dev','stats']):
        start = time.monotonic()
        if phase == 'cal':
            calibrate()
        elif phase == 'dev':
            develop()
        elif phase == 'stats':
            from inference import report
            report()
        else:
            raise ValueError(phase)
        dump('time_'+phase,dict(seconds=time.monotonic()-start))
