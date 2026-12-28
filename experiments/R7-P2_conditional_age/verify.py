import guard
import csv
import json
import math
import numpy as np
from guard import OUT

P = [.01,.1,.3,.5,.7,.9,.995]
F,O,U,B,A,G = ('Remote-Fresh-Only','Remote-Old-Only','Privileged-Uncompressed-Fresh',
               'Best-Fixed-Allocation','Adaptive-Lag-Coder','Classical-CondGauss-RemoteRD')
SCOPES = ['locomotion','all6','raw_locomotion','raw_all6']


def read(name):
    path = OUT/name
    if name.endswith('.csv'):
        with path.open() as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            for s in row.values():
                assert s
                try:
                    x = float(s)
                except ValueError:
                    continue
                assert math.isfinite(x)
        return rows
    return json.loads(path.read_text(),parse_constant=int)


def close(x,y):
    np.testing.assert_allclose(x,y,rtol=1e-9,atol=1e-10,equal_nan=False)


def early():
    a = read('stage_a_summary.json')
    close(a['sign_F'],1.2/math.pi)
    close(a['sign_O'],2*.6**5/math.pi)
    close(a['literal_exact_fresh_increment'],.180106036534)
    close(a['epsilon'],.001305475781)
    assert a['low_upper']<.4823 and a['high_lower']>.5689
    rows = read('stage_a_sweep.csv')
    assert len(rows)==133
    for idx,r in enumerate(rows):
        assert int(r['psi_degrees'])==idx//7*5 and float(r['p'])==P[idx%7]
        assert [int(r[k]) for k in ('remote','local','headers','total')]==[32,192,32,256]
        f,o = float(r['sign_F']),float(r['sign_O'])
        close(float(r['half_mix']),(f+o)/2)
        close(float(r['best_mix']),max(f,o))
        if idx<7:
            close(o,a['sign_O'])
        assert float(r['gaussian_extra'])>=max(f,o)-1e-8
    b = read('stage_b_fsdd_smoke.json')
    assert b['files']==2000 and b['p']==P and len(b['rows'])==4
    speakers = {'george','jackson','lucas','nicolas'}
    assert {r['speaker'] for r in b['rows']}==speakers
    for r in b['rows']:
        assert speakers-{r['speaker']}==set(r['train'])
        assert len(r['contrast'])==7 and r['flip']==(r['contrast'][0]<0<r['contrast'][-1])


def reconstruct(block,weights,record):
    # Independently sum paired losses before taking ratios.
    def total(method,sensor='AF',col='D'):
        return weights @ block[method,sensor,col]
    var = total(F,col='L0')[:,0]
    fresh = total(F)
    old = total(O)
    diff = fresh-old
    hi = diff[:,-1]
    rotated = (total(F,'AO')-total(O,'AO'))[:,-1]
    share = total(G,col='older_share') / weights.sum(1,keepdims=True)
    adapt = total(A).sum(1)
    components = dict(
        gain_ratio=(var-total(F,col='missed')[:,0])/(var-total(O,col='missed')[:,0]),
        C_low=diff[:,0]/var,C_high=hi/var,privileged=(total(U)[:,-1]-old[:,-1])/var,
        rotation=(hi-rotated)/var,rotated_C=rotated/var,older_shift=share[:,-1]-share[:,0],
        vs_fixed=1-adapt/total(B).sum(1),vs_classical=1-adapt/total(G).sum(1))
    maxima = np.zeros(10000)
    for values in components.values():
        se = max(1e-14,np.std(values[1:],ddof=1))
        maxima = np.maximum(maxima,abs(values[1:]-values[0])/se)
    q = np.percentile(maxima,95)
    close(q,record['critical'])
    low,high = {},{}
    for key,v in components.items():
        interval = record['intervals'][key]
        close(interval['value'],v[0])
        close(interval['unadjusted'],np.percentile(v[1:],[2.5,97.5]))
        low[key],high[key] = v[0]+np.array([-q,q])*v[1:].std(ddof=1)
        close(interval['simultaneous'],[low[key],high[key]])
    passed = [low['gain_ratio']>=2,high['C_low']<=-.05,low['C_high']>=.015,
              low['privileged']>=.01,low['rotation']>=.03 and low['C_high']>0 and high['rotated_C']<0,
              low['older_shift']>0,low['vs_fixed']>=.05 and low['vs_classical']>=-.02]
    expected = {f'P2-G{i}':'PASS' if b else 'FAIL' for i,b in enumerate(passed,1)}
    assert record['gates']==expected
    assert record['decision']==('PASS' if all(passed) else 'KILL')


def main():
    early()
    m = json.loads(guard.HAR.read_text())
    base = guard.CACHE/'datasets_r7/uci_har/UCI HAR Dataset/train'
    ids = np.loadtxt(base/'subject_train.txt',int)
    labels = np.loadtxt(base/'y_train.txt',int)
    participants = sorted(set(ids))
    assert len(participants)==21 and len(ids)==7352
    rows = read('stage_c_per_participant.csv')
    fits = read('stage_c_fits.json')
    summary = read('stage_c_summary.json')
    verdict = read('gate_verdict.json')
    sweep = read('stage_c_p_sweep.csv')
    assert len(rows)==4*21*7*9 and len(fits)==28 and len(sweep)==4*2*7*9
    assert summary['seed']==72026 and summary['draws']==10000
    draws = np.random.default_rng(72026).integers(0,21,(10000,21))
    counts = np.vstack([np.ones(21),np.eye(21)[draws].sum(1)])
    keys = {(r['scope'],r['weighting'],r['method'],r['sensor'],float(r['p'])):r for r in sweep}
    for scope in SCOPES:
        info = summary['scopes'][scope]
        n = np.bincount(ids[labels<=(6 if scope.endswith('all6') else 3)])[participants]
        assert info['windows']==sum(n) and participants==info['participants']
        design = {f['fold']:f for f in fits if f['scope']==scope}
        for k in range(7):
            fit = design[k]
            test = {int(i) for i,v in m['fold_assignment_7fold_lopo'].items() if v==k}
            assert set(fit['test'])==test and len(test)==3
            assert set(fit['train'])==set(participants)-test and len(fit['train'])==18
            assert fit['kF']==1 and 10<=fit['kO']<=15
            assert sorted(fit['order'])==list(range(32))
            for j,c in enumerate(fit['classical']):
                assert sum(c['bits'])==32 and max(c['bits'])<=6 and min(c['bits'])>=0
                assert c['p']==P[j] and len(c['lag_mass'])==25 and min(c['lag_mass'])>=0
                close(sum(c['lag_mass']),1)
        block = {}
        for r in rows:
            if r['scope']!=scope:
                continue
            method,sensor = r['method'],r['sensor']
            i,j = participants.index(int(r['participant'])),P.index(float(r['p']))
            f = design[int(r['fold'])]
            assert participants[i] in f['test'] and n[i]==int(r['n']) and int(r['kO'])==f['kO']
            assert [int(r[k]) for k in ('local','remote_header','local_header')]==[192,16,16]
            if method==U:
                assert (r['remote'],r['total'])==('exact','privileged')
            else:
                assert int(r['remote'])==32 and int(r['total'])==32+192+16+16
            share = {F:0,O:1,U:0,A:f['adaptive_bits_O'][j]/32,B:f['fixed_bits_O']/32,
                     G:sum(f['classical'][j]['lag_mass'][1:])}[method]
            close(float(r['older_share']),share)
            assert min(float(r[k]) for k in ['missed','arrived','D','L0'])>=0
            close(float(r['D']),float(r['missed'])*(1-P[j])+P[j]*float(r['arrived']))
            for col in ('missed','arrived','D','L0','older_share'):
                block.setdefault((method,sensor,col),np.full((21,7),np.nan))[i,j] = float(r[col])
        assert len(block)==9*5 and np.isfinite(list(block.values())).all()
        for method in (F,O,U):
            close(block[method,'AF','missed'],block[method,'AO','missed'])
        for label,factor in [('participant',np.ones(21)),('window',n)]:
            weights = counts*factor
            for (method,sensor,col),matrix in block.items():
                if method not in (G,A) and col!='D':
                    close(matrix,np.repeat(matrix[:,0:1],7,axis=1))
                for j,p in enumerate(P):
                    item = keys[scope,label,method,sensor,p]
                    close(float(item[col]),np.average(matrix[:,j],weights=factor))
                    close(float(item['normalized']),float(item['D'])/float(item['L0']))
            reconstruct(block,weights,info[label])
        assert verdict['scopes'][scope]==dict(decision=info['participant']['decision'],**info['participant']['gates'])
    assert verdict['decision']==verdict['scopes']['locomotion']['decision']
    log = read('holdout_guard_log.json')
    assert guard.violations==log['violations']==sum(r['violations'] for r in log['runs'])==0
    for stage in 'abc':
        assert any(r['program']==f'run_stage_{stage}.py' and r['completed'] for r in log['runs'])
    print('Verified 133 synthetic rows, 4 speakers, 28 folds, 5292 participant rows, 504 aggregates,')
    print('8 paired 10000-draw CI families, payloads, verdicts and zero guard violations.')
    guard.done = True


if __name__ == '__main__':
    main()
