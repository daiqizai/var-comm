import guard
import sys
import csv
import argparse
import subprocess
import itertools
from concurrent.futures import ThreadPoolExecutor
from data import load,SEEDS,RATES,TASKS
from analysis_rd import NAMES,endpoints,losses,statistics,gates
import numpy as np

def launch(job):
    kind,f = job
    subprocess.run([sys.executable,'-B','worker.py',kind,str(f)],check=True)

def collect():
    ids,folds,*_ = load()
    people,counts = np.unique(ids,return_counts=True)
    data = {}
    audit = []
    for task,r in itertools.product(TASKS,RATES):
        cells = {k:np.full((3,21,2,2,2),np.nan) for k in NAMES}
        data[task,r] = cells
        for j,seed in enumerate(SEEDS):
            for f in range(7):
                mask = folds==f
                who = np.unique(ids[mask])
                ix = np.searchsorted(people,who)
                item = dict(task=task,short=r,seed=seed,fold=f,windows=int(mask.sum()))
                for kind,n in [('C',8),('N',12)]:
                    with np.load(guard.CACHE/f'{kind}_{f}_{seed}_{task}_{r}.npz') as a:
                        assert np.array_equal(a['ids'],who)
                        assert a['checks'].shape==(n,) and np.all(a['checks']==mask.sum())
                        item[kind+'_decodes'] = int(a['checks'].sum())
                        # checks are in short,long order for every pair,
                        # including the two single-endpoint neural fits.
                        item[kind+'_ledger'] = [[b//8,int(c)] for b,c in
                            zip([r,2*r]*(n//2),a['checks'])]
                        if kind=='N':
                            item['parameters'] = int(a['params_NA'])
                            assert a['params_NF']==a['params_NA']==a['params_NP']
                        else:
                            z = a['alloc']
                            assert z.shape==(4,4,2,192) and 0<=z.min()<=z.max()<=6
                            assert (z.sum(-1)+2==[r,2*r]).all()
                            assert (z[:,:3,0]<=z[:,:3,1]).all()
                            # Archive unique allocation vectors as decimal digits and their
                            # indices [component, plan, endpoint] for independent checks.
                            vec,inv = np.unique(z.reshape(-1,192),axis=0,return_inverse=True)
                            item['vectors'] = [''.join(map(str,v)) for v in vec]
                            item['allocation_index'] = inv.reshape(4,4,2).tolist()
                            item['nested_minima'] = int(a['tight'].sum())
                            item['changed_banks'] = int((z[:,1]!=z[:,2]).any((1,2)).sum())
                        for k in set(a.files)&NAMES.keys():
                            cells[k][j,ix] = a[k]
                audit.append(item)
        assert all(np.isfinite(y).all() and y.min()>0 for y in cells.values())
    assert len(audit)==126 and not guard.violations and not (guard.OUT/'guard_failures.jsonl').exists()
    return data,people,counts,audit

def tables(data,people,counts):
    def output(name,cols,rows):
        with (guard.OUT/f'stage_b_{name}.csv').open('w') as fp:
            w = csv.writer(fp,lineterminator='\n')
            w.writerow(cols.split())
            w.writerows(rows)
    raw,by_seed,by_person = [],[],[]
    def fmt(values):
        return [format(x,'.11g') for x in values]
    for (task,r),models in data.items():
        for k,y in models.items():
            ep = endpoints(y,k)
            l = losses(ep,task)
            for j,s in enumerate(SEEDS):
                by_seed.append([task,r,k,s,*fmt([l[j].mean(),*ep[j].mean(0).ravel()])])
                for i,u in enumerate(people):
                    raw.append([task,r,k,s,u,*fmt(y[j,i].ravel())])
            for i,u in enumerate(people):
                by_person.append([task,r,k,u,counts[i],*fmt([l[:,i].mean(),*l[:,i]])])
    output('endpoints','task Rs codec seed id SsA SsB SlA SlB LsA LsB LlA LlB',raw)
    output('by_seed','task Rs codec seed loss short_A short_B long_A long_B',by_seed)
    output('per_participant','task Rs codec id windows loss seed11 seed29 seed47',by_person)

def provenance():
    import hashlib
    import json
    path = guard.CACHE/'source.json'
    names = ['guard','data','worker','classical','progressive','neural']
    digests = {k:hashlib.sha256((guard.ROOT/(k+'.py')).read_bytes()).hexdigest()
               for k in names}
    load()
    evidence = dict(sources=digests,inputs=guard.reads)
    if path.exists() and json.loads(path.read_text())!=evidence:
        raise SystemExit('Source or DEV inputs differ from the cached run')
    path.write_text(json.dumps(evidence,indent=2))
    return digests

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--resume',action='store_true',help='Reuse only same-source local fold outputs')
    ap.add_argument('--jobs',type=int,default=6)
    args = ap.parse_args()
    jobs = list(itertools.product('NC',range(7)))
    if not args.resume and any(guard.CACHE.glob('[CN]_*.npz')):
        raise SystemExit('Use --resume for the same run or move the prior .cache aside')
    sources = provenance()
    def complete(job):
        kind,f = job
        return all((guard.CACHE/f'{kind}_{f}_{s}_{t}_{r}.npz').exists()
                   for s,t,r in itertools.product(SEEDS,TASKS,RATES))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(launch,[j for j in jobs if not complete(j)]))
    data,people,counts,audit = collect()
    tables(data,people,counts)
    summary = statistics(data)
    summary['integrity'] = dict(passed=True,source_sha256=sources,device='cpu',incremental_feedback=0,
        classical_header=2,neural_header=0,received_bits=[204.8,409.6],
        decoded_packets=sum(i['C_decodes']+i['N_decodes'] for i in audit),
        runs=audit)
    guard.save('stage_b_summary.json',summary)
    verdict = gates(summary)
    guard.save('gate_verdict.json',verdict)
    guard.certify('B')
    print(verdict)

if __name__=='__main__':
    main()
