"""Reconcile receiver decisions, energy, conditional policy selection and observed tail."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
RESULT=ROOT/'result'


def records(name):
    with (RESULT/name).open(encoding='utf-8',newline='') as file:
        return list(csv.DictReader(file))


def key(r):
    return (int(r['snr_db']),r['source_id'],int(r['repeat']))


def main():
    conf=json.loads((HERE/'cpu_conformance.json').read_text())
    assert hashlib.sha256((ROOT/'physical.py').read_bytes()).hexdigest()==conf['implementation_sha256']
    impl={f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ('run_causal.py','physical.py','protocol.json','launch.py')}
    assert impl==json.loads((RESULT/'worker_registration.json').read_text())['hashes']
    assert json.loads((RESULT/'worker_wait.json').read_text())['actual_wait']==0
    val=records('validation.csv')
    frozen=json.loads((RESULT/'freeze.json').read_text())
    for snr,selected in frozen.items():
        for arm,(family,rule,blend) in selected.items():
            pool=[r for r in val if r['snr_db']==snr and r['arm']==family and (arm!='fixed_spread' or r['rule']=='spread')]
            best=max(pool,key=lambda r:float(r['q10_psnr']))
            assert (best['rule'],float(best['blend']))==(rule,blend)

    scores=records('events.csv')
    arms=('first_only','fixed_spread','fixed','adaptive')
    by={}
    count=0
    for row in scores:
        k=key(row)+(row['arm'],)
        assert k not in by
        probe=row['arm']=='first_only'
        clock=int(row['occupied_symbol_periods']);energy=float(row['total_energy'])
        assert clock==(12288 if probe else 14208) and abs(energy-(12288 if probe else 14080))<.021
        by[k]=(float(row['psnr']),float(row['dists']),energy)
        assert np.isfinite(by[k]).all()
        count+=1
    src=json.loads((RESULT/'common500.json').read_text())
    assert len(src['ids'])==len(set(src['pixels']))==500
    sources=sorted(src['ids'])
    expected={(snr,s,rep,arm) for snr in (4,10) for s in sources for rep in range(4) for arm in arms}
    assert set(by)==expected

    trace=records('decisions.csv')
    entries={}
    for r in trace:
        k=key(r)+(int(r['round']),)
        assert k not in entries
        req,tx,echo=[int(r[x]) for x in ('requested','tx_decoded','rx_echo')]
        accept=int(r['accepted']);wrong=int(r['wrong_merge'])
        assert {req,tx,echo} <= set(range(8)) and 1<=int(r['requested_gain_rank'])<=8
        assert accept==int(echo==req) and wrong==int(accept and tx!=req)
        # Field includes the two physical address words, each of length/energy 32.
        assert abs(float(r['repair_energy'])-448)<.003
        rank=int(r['requested_gain_rank'])
        entries[k]=(tx!=req,echo!=tx,not accept,wrong,rank==1,rank<=2)
    expected_events={(snr,s,rep,rd) for snr in (4,10) for s in sources for rep in range(4) for rd in range(4)}
    assert set(entries)==expected_events

    outcome={}
    for snr in (4,10):
        t=np.array([vals for k,vals in entries.items() if k[0]==snr]);assert t.shape==(8000,6)
        means={arm:np.array([np.mean([by[(snr,s,rep,arm)][:2] for rep in range(4)],axis=0) for s in sources]) for arm in arms}
        delta=np.quantile(means['adaptive'][:,0],.1)-np.quantile(means['fixed'][:,0],.1)
        same=np.argsort(means['fixed'][:,0],kind='stable')[:50]
        difference=means['adaptive']-means['fixed']
        link={field:int(num) for field,num in zip(('reverse_errors','echo_link_errors','discarded','undetected_wrong_uses','requested_actual_weakest','requested_among_actual_two_weakest'),t.sum(0))}
        published=next(r for r in records('link_summary.csv') if int(r['snr_db'])==snr)
        assert list(map(int,[published[x] for x in ('request_errors','echo_errors','rejected','merged_wrong')]))==t.sum(0)[:4].tolist()
        assert abs(float(published['fraction_true_weakest'])-t.mean(0)[4])<1e-12
        assert abs(float(published['fraction_true_bottom2'])-t.mean(0)[5])<1e-12
        outcome[str(snr)]={**link,'total_decisions':8000,'q10_psnr_difference':float(delta),
                           'source_mean_psnr_difference':float(difference[:,0].mean()),
                           'source_mean_dists_difference':float(difference[:,1].mean()),
                           'same_fixed_bottom50_mean_psnr_difference':float(difference[same,0].mean()),
                           'min_energy_fixed_or_adaptive':float(min(v[2] for k,v in by.items() if k[0]==snr and k[3] in ('fixed','adaptive'))),
                           'max_energy_fixed_or_adaptive':float(max(v[2] for k,v in by.items() if k[0]==snr and k[3] in ('fixed','adaptive')))}
    out=dict(implementation=impl,verification='actual formal events and actual noisy requests; CPU reanalysis',
             tested_sources=500,test_draws_per_source_snr=4,quality_events=count,request_records=len(entries),
             freeze_is_top_registered_validation_q10=True,same_budget_validation_pass=True,by_snr=outcome)
    (HERE/'result_audit.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    main()
