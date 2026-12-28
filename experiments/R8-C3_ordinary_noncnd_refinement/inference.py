"""Simultaneous fixed-posterior cluster inference, with a single two-sided family."""
import guard
import csv
from collections import defaultdict
import numpy as np
from ordering import PCA, WAVE, CLASS, PROP, FOLD, METHODS, RATES
from posterior import LOSSES
from evaluation import table

PAIRS = [(2,6),(2,4),(4,6),(6,8)]
SEED = 830621
B = 10000


def read(name):
    with (guard.OUT/name).open() as f:
        return list(csv.DictReader(f))


def load_rows():
    blocks = defaultdict(list)
    for row in read('stage_bc_per_image.csv'):
        blocks[row['dataset'],row['codec'],row['decoder'],int(row['rate'])].append(row)
    return {key:np.array([[float(row[col]) for col in LOSSES] for row in rows])
            for key,rows in blocks.items()}


def simultaneous(blocks):
    rng = np.random.default_rng(SEED)
    values,details = {},{}
    for ds,n in [('dev',128),('usc',32)]:
        samples = rng.integers(n,size=(B,n))
        weights = np.vstack([np.ones(n),np.array([np.bincount(i,minlength=n) for i in samples])])/n
        avg = {k[1:]:weights@v for k,v in blocks.items() if k[0]==ds}
        for (codec,mode,r),v in avg.items():
            key = (ds,codec,mode,r,r)
            values[key+('support',)] = v[:,4]
            if codec==PROP:
                pca,cls = avg[PCA,mode,r],avg[CLASS,mode,r]
                values[key+('mse_vs_pca',)] = v[:,0]/pca[:,0]-1
                values[key+('mse_vs_class',)] = v[:,0]/cls[:,0]-1
                values[key+('axis_win_class',)] = 1-v[:,1]/cls[:,1]
                values[key+('axis_win_pca',)] = 1-v[:,1]/pca[:,1]
            for s,l in PAIRS:
                if l!=r:
                    continue
                x = avg[codec,mode,s]
                key = (ds,codec,mode,s,l)
                for j,name in enumerate(('GM','GA','GC')):
                    values[key+(name,)] = (v[:,j]/x[:,j]-1)*(-1 if j==0 else 1)
                if codec==PCA and mode in ('empirical','fit128'):
                    short = blocks[ds,codec,mode,s][:,1]
                    long = blocks[ds,codec,mode,l][:,1]
                    diff = long-short
                    drop = int(np.ceil(.05*n))
                    order = np.argsort(abs(diff),kind='stable')[:-drop]
                    idx = np.take_along_axis(samples,np.argsort(abs(diff[samples]),axis=1,
                                                               kind='stable')[:,:-drop],axis=1)
                    trim = np.vstack([order,idx])
                    values[key+('trim',)] = long[trim].mean(1)/short[trim].mean(1)-1
                    values[key+('positive',)] = weights@(diff>0)
                    # G6 linear margin is defined even without a positive denominator.
                    values[key+('margin80',)] = (v[:,1]-avg[PROP,mode,l][:,1]
                                                 -.8*(v[:,1]-x[:,1]))
    a = np.array(list(values.values()))
    se = a[:,1:].std(axis=1,ddof=1)
    vary = se>1e-14
    assert np.isfinite(a).all()
    t = abs(a[vary,1:]-a[vary,:1])/se[vary,None]
    critical = np.quantile(t.max(0),.95,method='higher')
    width = critical*np.where(vary,se,0.)
    for k,m,w in zip(values,a[:,0],width):
        details[k] = dict(point=float(m),lo=float(m-w),hi=float(m+w))
    return details,dict(draws=B,seed=SEED,critical=critical,contrasts=len(a),varying=int(vary.sum()))


def verdict(ci):
    def p(name,mode='empirical'):
        return ci['dev',PCA,mode,2,6,name]
    def comp(name):
        return ci['dev',PROP,'empirical',6,6,name]
    def equiv(v):
        return v['lo']>=-.02 and v['hi']<=.02
    g1 = p('GM')['lo']>=.2 and p('GA')['lo']>=.1
    checks = guard.json.loads((guard.OUT/'integrity.json').read_text())
    g2 = checks['empirical_monotone'] and p('GC','fit128')['hi']<=.01
    g3 = p('positive')['point']*128>=80 and p('trim')['point']>0
    g4 = min(ci['dev',PCA,'fit128',r,r,'support']['point'] for r in [2,6])>=.95
    g5 = p('GA','fit128')['point']>=.05 and p('GA','fit128')['lo']>0 and p('GM','fit128')['point']>0
    eta = None
    if g1:
        # Invert the simultaneous lower bound test of eta >= .8.
        a = {int(t['rate']):float(t['axis']) for t in read('stage_bc_rate_curve.csv')
             if t['dataset']=='dev' and t['codec']==PCA and t['decoder']=='empirical'}
        eta = comp('axis_win_pca')['point']*a[6]/(a[6]-a[2])
    g6 = g1 and p('margin80')['lo']>=0 and equiv(comp('mse_vs_pca'))
    g7 = comp('axis_win_class')['lo']>=.05 and equiv(comp('mse_vs_class'))
    assert not guard.violations and not guard.json.loads((guard.OUT/'holdout_guard_log.json').read_text())['violations']
    orders = guard.json.loads((guard.OUT/'frozen.json').read_text())['orders']
    g8 = (all(checks[k] for k in ['nested','strict','pack_roundtrip','disjoint','fit_moments_checked'])
          and orders[PCA]==list(range(8)) and orders[WAVE]==list(range(8,16))
          and checks['ledger_sha256']==guard.sha((guard.OUT/'bit_ledger.csv').read_bytes()))
    gates = {f'C3-G{i}':'PASS' if passed else 'FAIL'
             for i,passed in enumerate([g1,g2,g3,g4,g5,g6,g7,g8],1)}
    return dict(gates=gates,first_failure=next((k for k,v in gates.items() if v=='FAIL'),None),
                decision='KILL' if 'FAIL' in gates.values() else 'REVIEW',eta=eta,
                positive_images=round(p('positive')['point']*128),trimmed=p('trim'),
                removal_margin=p('margin80'),mse_match=comp('mse_vs_pca'),
                axis_win=comp('axis_win_class'))


def run():
    ci,meta = simultaneous(load_rows())
    cols = ['dataset','codec','decoder','short','long','metric']
    rows = [{**dict(zip(cols,k)),**v} for k,v in ci.items()]
    table('stage_bc_intervals.csv',rows)
    decision = verdict(ci)
    guard.save('gate_verdict.json',decision)
    occ = guard.json.loads((guard.OUT/'occupancy.json').read_text())
    curves = read('stage_bc_rate_curve.csv')
    for ds,suffix in [('dev',''),('usc','_uscsipi')]:
        stats = occ[ds]
        stats.pop('cells')
        stats.update(bootstrap=meta,freeze_sha256=guard.sha((guard.OUT/'frozen.json').read_bytes()),
                     rates=[{k:(v if k in ('dataset','codec','decoder') else float(v))
                             for k,v in t.items()} for t in curves if t['dataset']==ds],
                     intervals=[t for t in rows if t['dataset']==ds])
        guard.save(f'stage_bc{suffix}_summary.json',stats)
    print(meta,decision,flush=True)


if __name__=='__main__':
    run()
