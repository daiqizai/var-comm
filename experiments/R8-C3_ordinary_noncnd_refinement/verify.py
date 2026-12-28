"""Independent reconstruction from CSVs. Does not import the codecs or estimators."""
import guard
import csv
import math
import numpy as np
from collections import defaultdict

PCA = 'Ordinary-Energy-PCA'
WAVE = 'Ordinary-Wavelet-BitPlane'
CLASS = 'Classical-StructOpt-Ordering'
PROP = 'Proposed-CND-Aware-Ordering'
FOLD = 'Deliberately-Folded'
RATES = (2,4,6,8)


def get(name):
    return guard.json.loads((guard.OUT/name).read_text(),parse_constant=lambda x:1/0)


def read(name):
    path = guard.OUT/name
    assert path.stat().st_size < 2_000_000
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for t in rows:
        for k,v in t.items():
            if k in ('dataset','codec','decoder','metric','image') or k.startswith('h') and k!='hi':
                assert v
            else:
                assert math.isfinite(float(v))
    return rows


def close(a,b):
    np.testing.assert_allclose(a,b,atol=1e-12,rtol=0)


def verify_ledger():
    rows = read('bit_ledger.csv')
    cfg = get('frozen.json')
    assert cfg['orders'][PCA]==list(range(8)) and cfg['orders'][WAVE]==list(range(8,16))
    for k in ('pca_variances','haar_gains'):
        assert np.all(np.diff(cfg[k])<=0)
    assert cfg['orders'][PROP]==cfg['orders'][CLASS]
    for m in (PROP,CLASS):
        for x,y in zip(cfg['training'][m],cfg['training'][PCA]):
            assert abs(x['mse']/y['mse']-1)<=.02
    hist = {}
    ids = {}
    for key,n in [('fit',128),('dev',128),('usc',32)]:
        raw = guard.FILES[key].read_bytes()
        assert guard.sha(raw)==cfg['manifests'][key]
        data = guard.json.loads(raw)
        ids[key] = ([r['base_texture_group'] for r in data['canonical_32_physical_textures']]
                    if key=='usc' else [r['filename'] for r in data['records']])
        assert len(set(ids[key]))==len(ids[key])==n
        for m in (PCA,WAVE,CLASS,PROP,FOLD):
            block = [t for t in rows if t['dataset']==key and t['codec']==m]
            assert [t['image'] for t in block]==ids[key]
            counts = np.array([int(t['n']) for t in block])
            assert counts.min()>0
            for r in RATES:
                h = np.array([[int(x) for x in t[f'h{r}'].split()] for t in block])
                assert h.shape==(n,2**r) and h.min()>=0
                assert np.array_equal(h.sum(1),counts)
                assert np.array_equal([int(t[f'b{r}']) for t in block],counts*r)
                if r>2:
                    assert np.array_equal(h.reshape(n,-1,4).sum(2),hist[key,m,r-2])
                    assert np.all((h.sum(0)>0).reshape(-1,4).sum(1)!=1)
                hist[key,m,r] = h
        for r in RATES:
            assert np.array_equal(hist[key,CLASS,r],hist[key,PROP,r])
    assert not set(ids['fit'])&set(ids['dev'])
    assert len(rows)==5*(128+128+32)
    assert guard.sha((guard.OUT/'bit_ledger.csv').read_bytes())==get('integrity.json')['ledger_sha256']
    return hist,ids


def reconstruct(hist,ids):
    data = defaultdict(list)
    for row in read('stage_bc_per_image.csv'):
        data[row['dataset'],row['codec'],row['decoder'],int(row['rate'])].append(row)
    occ = get('occupancy.json')
    risk = {}
    cols = ['mse','axis','cnd','bayes','support','unsupported','effective','bias']
    for t in read('stage_bc_rate_curve.csv'):
        ds,m,d,r = t['dataset'],t['codec'],t['decoder'],int(t['rate'])
        k = (ds,m,d,r)
        rows = data[k]
        assert k not in risk and [x['image'] for x in rows]==ids[ds]
        h = hist[ds,m,r]
        n = h.sum(1)
        assert np.array_equal([int(x['n']) for x in rows],n)
        src = h/n[:,None]
        bank = h if d=='empirical' else hist['fit',m,r][:int(d[3:])]
        counts = bank.sum(0)
        distinct = (bank>0).sum(0)
        rec = occ[ds]['cells'][f'{m}/{d}/{r}']
        assert np.array_equal(rec['distinct'],distinct)
        assert np.array_equal(rec['ref_count'],counts)
        close(rec['source_mass'],src.mean(0))
        missing = np.where((counts==0)&(h.sum(0)>0))[0]
        assert set(map(int,rec['backoff']))==set(missing)
        eff = np.zeros(2**r)
        for c in np.where(h.sum(0)>0)[0]:
            for shift in range(r+1):
                matches = np.arange(2**r)>>shift==c>>shift
                w = bank[:,matches].sum(1)/bank.sum(1)
                if w.sum()>0:
                    break
            if shift:
                b = rec['backoff'][str(c)]
                assert (b['depth'],b['parent'],b['patches'])==(r-shift,c>>shift,h[:,c].sum())
                close(b['mass'],src[:,c].mean())
            eff[c] = w.sum()**2/(w@w)
        a = np.array([[float(x[col]) for col in cols] for x in rows])
        close(src@(distinct>=20),a[:,4])
        close(src@(counts==0),a[:,5])
        np.testing.assert_allclose(src@eff,a[:,6],rtol=1e-12,atol=1e-12)
        close(a.mean(axis=0),[float(t[col]) for col in cols])
        close(.5*np.abs(np.array(rec['source_orientation'])-rec['predicted_orientation']).sum(),
              float(t['tv']))
        if d=='empirical':
            close(float(t['mse']),2*float(t['variance']))
            assert float(t['tv'])<1e-12 and float(t['bayes'])<=float(t['axis'])+1e-12
        risk[k] = a
    assert len(data)==len(risk)==88
    for (ds,m,d,r),a in risk.items():
        if d=='empirical' and r>2:
            assert a[:,2].mean()<=risk[ds,m,d,r-2][:,2].mean()+1e-12
        if m==CLASS:
            assert np.array_equal(a,risk[ds,PROP,d,r])
    return risk


def check_bootstrap(risk):
    # Index means directly, independently of the production count-matrix code.
    gen = np.random.default_rng(830621)
    indices = {k:gen.integers(n,size=(10000,n)) for k,n in [('dev',128),('usc',32)]}
    mean = {}
    for key,a in risk.items():
        idx = indices[key[0]]
        mean[key] = np.vstack([a.mean(0),
                               np.array([v[idx].mean(1) for v in a.T]).T])
    maxdev = np.zeros(10000)
    tests = {}
    for row in read('stage_bc_intervals.csv'):
        k = row['dataset'],row['codec'],row['decoder']
        s,l,m = int(row['short']),int(row['long']),row['metric']
        x,y = mean[k+(s,)],mean[k+(l,)]
        def other(method):
            return mean[k[0],method,k[2],l]
        if m in ('GM','GA','GC'):
            j = ['GM','GA','GC'].index(m)
            val = (y[:,j]/x[:,j]-1)*(-1 if j==0 else 1)
        elif m=='support':
            val = y[:,4]
        elif m in ('trim','positive'):
            a,b = [risk[k+(r,)][:,1] for r in (s,l)]
            idx = np.vstack([np.arange(len(a)),indices[k[0]]])
            if m=='positive':
                val = (b[idx]>a[idx]).mean(1)
            else:
                order = np.argsort(abs(b[idx]-a[idx]),axis=1,kind='stable')
                sub = np.take_along_axis(idx,order[:,:int(.95*len(a))],axis=1)
                val = b[sub].mean(1)/a[sub].mean(1)-1
        elif m=='margin80':
            val = .2*y[:,1]+.8*x[:,1]-other(PROP)[:,1]
        elif m in ('mse_vs_pca','mse_vs_class'):
            val = y[:,0]/other(PCA if m.endswith('pca') else CLASS)[:,0]-1
        else:
            assert m in ('axis_win_pca','axis_win_class')
            val = 1-y[:,1]/other(PCA if m.endswith('pca') else CLASS)[:,1]
        se = np.std(val[1:],ddof=1)
        if se>1e-14:
            maxdev = np.maximum(maxdev,abs(val[1:]-val[0])/se)
        tests[k+(s,l,m)] = (val[0],se,np.array([float(row[x]) for x in ('point','lo','hi')]))
    assert len(tests)==464
    crit = np.sort(maxdev)[math.ceil(.95*9999)]
    for a,se,ci in tests.values():
        close(ci,[a,a-crit*se,a+crit*se])
    for name,ds in [('stage_bc_summary.json','dev'),('stage_bc_uscsipi_summary.json','usc')]:
        obj = get(name)
        assert obj['bootstrap']['draws']==10000 and obj['clusters']==indices[ds].shape[1]
        assert obj['freeze_sha256']==guard.sha((guard.OUT/'frozen.json').read_bytes())
        assert abs(obj['bootstrap']['critical']-crit)<1e-8
        for x in obj['rates']:
            close(risk[ds,x['codec'],x['decoder'],x['rate']].mean(0)[:3],
                  [x[k] for k in ('mse','axis','cnd')])
    return {k:v[2] for k,v in tests.items()}


def main():
    log = get('holdout_guard_log.json')
    assert log['violations']==0 and len(log['patterns'])==15
    for name in ('run_stage_a.py','run_stage_bc.py'):
        t = log['runs'][name]
        assert t['events']>0 and not t['denied'] and t['CUDA_VISIBLE_DEVICES']=='' and t['OMP_NUM_THREADS']=='8'
    stage = get('stage_a_summary.json')
    for v in stage['folded']:
        close(v['closed'],v['quadrature'])
    close(stage['direct4'],stage['direct4_quad'])
    assert stage['witness_axis_cnd_sqrt'][0]>0
    hist,ids = verify_ledger()
    risk = reconstruct(hist,ids)
    ci = check_bootstrap(risk)
    def primary(m,d='empirical'):
        return ci['dev',PCA,d,2,6,m]
    assert primary('GM')[2]<.2 and primary('GA')[2]<0
    assert primary('GC','fit128')[2]<=.01
    assert primary('positive')[0]==0 and primary('trim')[0]<0
    assert min(ci['dev',PCA,'fit128',r,r,'support'][0] for r in RATES)>=.95
    assert primary('GA','fit128')[2]<0 and ci['dev',FOLD,'empirical',2,6,'GA'][1]>.1
    assert ci['dev',PROP,'empirical',6,6,'axis_win_class'][0]==0
    gate = get('gate_verdict.json')
    assert gate['eta'] is None and gate['decision']=='KILL' and gate['first_failure']=='C3-G1'
    assert [gate['gates'][f'C3-G{i}'] for i in range(1,9)]==['FAIL','PASS','FAIL','PASS','FAIL','FAIL','FAIL','PASS']
    assert not guard.violations
    print('PASS | 288 clusters | 88 rate rows | 464 simultaneous intervals | strict nested ledger | 0 violations')


if __name__=='__main__':
    main()
