import guard
import csv
import numpy as np
from corpus import extract, records
from ordering import PCA, METHODS, RATES, encode
from posterior import LOSSES, evaluate, check_direct


def table(name,rows):
    with (guard.OUT/name).open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    assert (guard.OUT/name).stat().st_size<2_000_000


def ledger(key,pop,codes):
    rows = []
    for method in METHODS:
        byte = codes[method]
        bits = np.unpackbits(byte[:,None],axis=1)
        prev = None
        entry = [dict(dataset=key,codec=method,image=k,n=int(n))
                 for k,n in zip(pop.ids,pop.count)]
        for r in RATES:
            stream = np.packbits(bits[:,:r])
            restored = np.unpackbits(stream,count=r*len(byte)).reshape(-1,r)
            prefix = restored@(1<<np.arange(r-1,-1,-1))
            assert np.array_equal(prefix,byte>>(8-r))
            if prev is not None:
                assert np.array_equal(prev,prefix>>2)
            prev = prefix
            bins = 2**r
            hist = np.bincount(pop.g*bins+prefix,minlength=len(pop.ids)*bins).reshape(-1,bins)
            if r>2:
                children = (hist.sum(0)>0).reshape(-1,4).sum(1)
                assert not (children==1).any()  # all occupied parents split
            for row,h in zip(entry,hist):
                row[f'b{r}'] = row['n']*r
                row[f'h{r}'] = ' '.join(map(str,h))
        rows.extend(entry)
    return rows


def run(fit,thresholds,mat,offset,orders,info):
    check_direct()
    fit_codes = encode(fit,mat,offset,orders)
    led = ledger('fit',fit,fit_codes)
    for method,checks in info['training'].items():
        for item in checks:
            c = fit_codes[method]
            m,_,_ = evaluate(fit,c,fit,c,item['rate'])
            for x in ('mse','axis'):
                assert abs(m[x]-item[x])<1e-11,(x,m[x],item[x])
    print('Independent FIT moment checks passed',flush=True)
    assert not ({x['sha256'] for x in records('fit')}&{x['sha256'] for x in records('dev')})
    half = fit.half()
    curves, per_image, stats = [], [], {}
    for key in ('dev','usc'):
        src,_ = extract(key,thresholds)
        codes = encode(src,mat,offset,orders)
        led.extend(ledger(key,src,codes))
        stats[key] = dict(grid=src.total,retained=len(src.t),clusters=len(src.ids),
                          fit_grid=fit.total,fit_retained=len(fit.t),cells={})
        for method in METHODS:
            code = codes[method]
            print(key,method,flush=True)
            banks = [('empirical',src,code),('fit128',fit,fit_codes[method])]
            if method==PCA:
                banks.append(('fit64',half,fit_codes[method][:len(half.t)]))
            for mode,bank,ref in banks:
                prev = float('inf')
                for r in RATES:
                    avg,agg,occ = evaluate(src,code,bank,ref,r)
                    if mode=='empirical':
                        assert avg['cnd']<=prev+1e-12
                        prev = avg['cnd']
                    labels = dict(dataset=key,codec=method,decoder=mode,rate=r)
                    curves.append(dict(**labels,**avg))
                    stats[key]['cells'][f'{method}/{mode}/{r}'] = occ
                    for j,row in enumerate(agg):
                        per_image.append(dict(**labels,image=src.ids[j],n=src.count[j],
                                              **dict(zip(LOSSES,row))))
    table('stage_bc_rate_curve.csv',curves)
    table('stage_bc_per_image.csv',per_image)
    table('bit_ledger.csv',led)
    guard.save('occupancy.json',stats)
    guard.save('integrity.json',dict(nested=True,strict=True,pack_roundtrip=True,
        empirical_monotone=True,fit_moments_checked=True,
        disjoint=True,ledger_sha256=guard.sha((guard.OUT/'bit_ledger.csv').read_bytes()),
        populations={k:sum(t['n'] for t in led if t['dataset']==k and t['codec']==PCA)
                     for k in ('fit','dev','usc')}))
    import inference
    inference.run()
