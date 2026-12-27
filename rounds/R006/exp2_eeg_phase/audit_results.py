"""Recompute paired inference from the published subject CSV alone."""
import csv
import json
from pathlib import Path
import numpy as np

def audit():
    d=Path(__file__).resolve().parent/'results'
    s=json.loads((d/'dev_summary.json').read_text())
    with (d/'per_subject_metrics.csv').open() as f:
        raw=list(csv.DictReader(f))
    assert len(raw)==s['rows']==21*4*(19*4+6)
    seen={}
    for r in raw:
        n=int(r['budget_packets'])
        assert int(r['wire_bytes'])==522*n and r['segments']=='6' and r['traces_per_segment']=='64'
        assert float(r['erase_p']) in [0,.05,.1,.2]
        method=r['method']
        k=int(r['rs_k'])
        if r['scheme']=='fixed':assert n in (16,32,64) and k==13
        elif r['scheme']=='tuned':assert n==32 and k==s['checks']['train_tuning']['selected'][method]
        else:assert r['scheme']=='short' and k==n==1
        assert 0<float(r['mean_used_payload_bytes'])<=512*(1 if n==1 else k*n//16)
        group=f"{r['scheme']}_{n}_{float(r['erase_p']):g}"
        sub=seen.setdefault(group,{}).setdefault(method,{})
        assert r['subject_id'] not in sub
        sub[r['subject_id']]=float(r['op_err_Ep'])
        for metric in ('op_err_Ep','rand_filter_err','bipolar_highfreq_err','agg_coherence_err',
                       'pre_quant_resid_energy'):
            assert 0<=float(r[metric])<np.inf
    assert len(seen)==20 and set(seen)==set(s['grid'])
    indices=np.random.default_rng(60603).integers(0,21,(50000,21))
    counts=np.zeros((50000,21))
    np.add.at(counts,(np.arange(50000)[:,None],indices),1)
    tests=0
    for group,methods in seen.items():
        assert set(methods)==set(s['grid'][group])
        for sub in methods.values():assert sorted(sub)==s['subjects']
        ep=np.array([[sub[i] for i in sorted(sub)] for sub in methods.values()])
        ref=s['grid'][group]
        np.testing.assert_allclose(ep.mean(1),[ref[m]['op_err_Ep'] for m in methods],rtol=1e-12)
        if group.startswith('short'):continue
        j=list(methods).index('Phase_Pancharatnam')
        total=counts@ep.T
        gains=1-total[:,j,None]/total
        q=np.percentile(gains,[.625,2.5,97.5],axis=0)
        for i,m in enumerate(methods):
            if i==j:continue
            x=ref[m]['proposal_vs_method']
            np.testing.assert_allclose(q[:,i],[x['LCB99_375'],*x['CI95']],atol=1e-12,rtol=0)
            assert abs(x['G']-(1-ep[j].sum()/ep[i].sum()))<1e-12
            tests+=1
    assert s['primary_methods']==s['grid']['fixed_32_0.1']
    with (d/'bargmann_holonomy_strata.csv').open() as f:
        sums={}
        for r in csv.DictReader(f):
            w=r['abc_bin_width']
            sums[w]=sums.get(w,0)+int(r['n'])
            for label,u,v in [('residual_gain','single_D','joint_D'),('byte_gain','single_zstd_bytes','joint_zstd_bytes')]:
                assert abs(float(r[u])-float(r[v])-float(r[label]))<1e-11
        assert sums=={'0.1':33264,'0.05':33264}
    print('Verified',len(raw),'rows,',tests,'paired intervals and',sums,'triangles per stratification')
if __name__=='__main__':audit()
