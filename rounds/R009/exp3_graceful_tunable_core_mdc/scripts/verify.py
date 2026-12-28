"""Recompute from exported observations without loading any WAV or fitting a model."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
SUMMARY = json.loads((OUT/'dev_summary.json').read_text())
RUN = json.loads((OUT/'execution.json').read_text())
AI = 'Learned_GracefulMDC'
CL = 'Classical_Adaptive_CoreSwitch'
CE = CL+'_CausalEnvelope'
SH = 'Shuffled_CSI_Control'
LP = 'Fixed_ConvexHull_LP'
FIX = [v for k,v in RUN['modes'].items() if int(k)<20]
KEYS = ['loss_B','wave_nmse','envelope_nmse','peak_rel_error','onset_ms','nll_X_B','nll_U_B']


def rows(name):
    with (OUT/(name+'.csv')).open() as f:
        return list(csv.DictReader(f))


def values(r):
    return np.array([float(r[k]) for k in KEYS])


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=1e-11,atol=1e-11)


def files():
    hashes = {**RUN['input_sha256'],**RUN['output_sha256'],**SUMMARY['execution_sha256']}
    for p in ROOT.rglob('*'):
        assert not p.is_symlink() and p.name!='__pycache__'
        if p.is_file():
            b = p.read_bytes()
            assert len(b)<1_500_000 and p.suffix in ('.md','.csv','.json','.py')
            assert all(s not in b for s in [str(ROOT.parents[3]).encode(),
                       b'/' + b'mnt/', b'/' + b'home/', b'/' + b'root/',b'/' + b'tmp/'])
            if p.name in hashes:
                assert hashlib.sha256(b).hexdigest()==hashes.pop(p.name)
    assert not hashes


def main():
    files()
    clips = rows('clip_lossless')
    all_clips = clips+rows('train_cal_lossless')
    assert len(clips)==96 and len(all_clips)==384 and len({c['clip'] for c in all_clips})==384
    for c in all_clips:
        x,u = [min(float(c[k+'_'+codec]) for codec in ['raw','arithmetic','zlib','zstd'])
               for k in ['X','U']]
        check(46.4-(456-x)-.5*(192-u),float(c['gamma_B']))
    events = rows('packet_events')
    assert len(events)==4896 and len(FIX)==11
    table = {(r['clip'],int(r['mode']),r['event']):values(r) for r in events}
    source = {(r['src_file'],r['method']):values(r) for r in rows('per_source_metrics')}
    assert len(source)==81*16
    for group,report in SUMMARY['cohorts'].items():
        ids = sorted({c['src_file'] for c in clips if c['cohort']==group},key=int)
        g = len(ids)
        sums = {}
        for mode in map(int,RUN['modes']):
            sums[mode] = np.array([[np.mean([table[c['clip'],mode,ev] for c in clips
                                            if c['src_file']==s],axis=0)
                                     for ev in ['only1','only2','both']] for s in ids])
        def combine(lo,hi,a,b):
            return np.einsum('j,ijk->ik',[(1-a)/4,(1-a)/4,b/2],sums[lo])+np.einsum(
                'j,ijk->ik',[a/4,a/4,(1-b)/2],sums[hi])
        fixed = {m:combine(int(k),int(k),0,0) for k,m in RUN['modes'].items() if m in FIX}
        curve = [r for r in rows('misprediction_curve') if r['cohort']==group]
        assert len(curve)==128
        for row in curve:
            el,eh = float(row['e_L']),float(row['e_H'])
            method = row['method']
            if method==LP:
                check(values(row),np.min([a.mean(0) for a in fixed.values()],axis=0))
                continue
            if method in fixed:
                a = fixed[method]
            else:
                lo = {AI:22,CL:20,SH:22,CE:24}[method]
                if method==SH:
                    el,eh = .5*(1+el-eh),.5*(1-el+eh)
                a = combine(lo,lo+1,el,eh)
            check(values(row),a.mean(0))
        for name,a in {**fixed,AI:combine(22,23,.1,.1),CL:combine(20,21,.1,.1),
                       SH:combine(22,23,.5,.5),CE:combine(24,25,.1,.1)}.items():
            check([source[s,name] for s in ids],a)
        for j,k in enumerate(KEYS):
            mix = report['LP_weights_by_objective'][k]
            check([source[s,LP][j] for s in ids],sum(w*fixed[n][:,j] for n,w in mix.items()))
        # Direct index resampling is independent of the production count-matrix route.
        ix = np.random.default_rng(20260903).integers(0,g,(20000,g))
        def replicates(method):
            a = np.stack([source[s,method][:5] for s in ids])
            return np.vstack([a.mean(0),a[ix].mean(1),(a.sum(0)-a)/(g-1)])
        candidate = replicates(AI)
        ref = np.minimum.reduce([replicates(m) for m in FIX])
        for name in (LP,CL,CE,SH):
            d = (ref if name==LP else replicates(name))-candidate
            r = report['paired_gain_reference_minus_learned'][name]
            for j,k in enumerate(KEYS[:5]):
                t = np.sort(d[1:20001,j])
                check([d[0,j],t[124],t[999],d[20001:,j].min()],
                      [r[k][v] for v in ('estimate','LCB99_375','LCB95','loo_min')])
        print(group,g,'sources, curves and paired bounds OK')
    tests = SUMMARY['cohorts']['impulsive_positive']['paired_gain_reference_minus_learned']
    def passes(method):
        return all(tests[method][k]['LCB99_375'] > 0 and
                   tests[method][k]['estimate'] >= (0 if j==0 else .05*tests[method][k]['baseline'])
                   for j,k in enumerate(KEYS[:3]))
    direction = all(tests[SH][k]['estimate']>0 for k in KEYS[:3])
    assert SUMMARY['unlock_holdout']==(passes(LP) and passes(CL) and direction)
    assert SUMMARY['causal_template_sensitivity_unlock']==(passes(LP) and passes(CE) and direction)
    assert not SUMMARY['holdout_accessed']
    print('Integrity, size and path checks OK')


if __name__=='__main__':
    main()
