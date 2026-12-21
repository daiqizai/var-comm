"""Aggregate complete paired clips. Refuse partial or mismatched runs."""
import json
import hashlib
from collections import Counter
from itertools import chain
import numpy as np
from run_audit import ds, jobs, extra_static, path, FADING, STATIC, GRANTS, CELLS

HERE = ds.HERE
ROOT = ds.R1.parents[1]
TMP = HERE/'runtime'
ARMS = dict(PLH='S2_PLH',A3='A3_Neural_IR_HARQ')


def read_r1(job):
    arm,name,r,n,seed,*_ = job
    file = ROOT/'runtime_r1/eval_neural_main/jobs'/f'{ARMS[arm]}__{name}__{r}__{n}__{seed}__None__1__0.0.json'
    data = json.loads(file.read_text())
    assert data['job']==[ARMS[arm],*job[1:]]
    return data['rows']


def summary(groups):
    rows = list(chain.from_iterable(groups))
    def mean(key,items=rows):
        return float(np.mean([x[key] for x in items])) if items else None
    def holds(items):
        return sum(x['outcome']=='H' for x in items)
    by_type = {}
    for idr in (True,False):
        part = [x for x in rows if x['idr']==idr]
        by_type['I' if idr else 'P'] = dict(frames=len(part),holds=holds(part),psnr=mean('psnr',part))
    # The R1 logs store the prior rather than the updated residual.
    return dict(clips_x_seeds=len(groups),frames=len(rows),psnr=mean('psnr'),
                holds=holds(rows),holds_per_clip=holds(rows)/len(groups),
                by_type=by_type,mean_re=mean('charged'),modes=Counter(x['mode'] for x in rows),
                retries=sum(x['retry'] for x in rows),rescues=sum(x['rescue'] for x in rows),
                fallback=sum(x.get('fallback',False) for x in rows),
                max_abs_prior_correction=max(abs(x['mu']-x['predicted']) for x in rows),
                max_abs_feedback_bias=max(abs(x['bias']) for x in rows) if 'bias' in rows[0] else None,
                mono_idr_k=Counter(x['k'] for x in rows if x['idr'] and not x['cut'] and 'k' in x))


def aggregate(split):
    queue = [job for job,legacy in jobs(split) if not legacy]
    if split=='xiph30':
        queue.extend(job for job,_ in extra_static())
    records = []
    for r,n in CELLS:
        for arm in ARMS:
            groups,legacy,details = [],[],[]
            for job in queue:
                if job[0]!=arm or job[2:4]!=(r,n):
                    continue
                rows = json.loads(path(split,job,False).read_text())
                assert len(rows)==ds.SPECS[split][0]
                assert all(x['t']==i and not x['undetected'] and not x['drift'] and x['charged']<=n
                           and all(a<=b for a,b in zip(x['lens'],x['caps'])) for i,x in enumerate(rows))
                groups.append(rows)
                clip = dict(name=job[1],seed=job[4],psnr=np.mean([x['psnr'] for x in rows]),
                            holds=sum(x['outcome']=='H' for x in rows))
                if split=='xiph30' or r in FADING:
                    old = read_r1(job) if split=='xiph30' else json.loads(path(split,job,True).read_text())
                    assert [x['key'] for x in old]==[x['key'] for x in rows]
                    legacy.append(old)
                    clip.update(r1_psnr=np.mean([x['psnr'] for x in old]),
                                r1_holds=sum(x['outcome']=='H' for x in old))
                details.append(clip)
            if groups:
                item = dict(regime=r,grant=n,arm=arm,r2=summary(groups),clips=details)
                if legacy:
                    item['r1'] = summary(legacy)
                    for key in ('psnr','holds_per_clip'):
                        item['delta_'+key] = item['r2'][key]-item['r1'][key]
                records.append(item)
    return records


def drift_audit():
    from arena_r1 import phy_r1 as phy
    from plh_policy_v2 import FBLProgressiveControllerV2,pilot_variance
    from controller_r2 import FBLControllerR2
    results = []
    for r in phy.AWGN:
        ch = phy.generate_channel_trace('bias_check',r,T=1)[0]
        for arm in ARMS:
            archived = [x['mu']-x['predicted'] for name in ds.V1 for s in range(3)
                        for x in read_r1((arm,name,r,1024,s,None,1,0.))]
            record = dict(regime=r,arm=arm,archived_min=min(archived),archived_max=max(archived))
            for version,cls in [('r1',FBLProgressiveControllerV2),('r2',FBLControllerR2)]:
                ctrl = cls(mono=arm=='A3')
                for t in range(120):
                    ctrl.observe(ch.predicted_db,pilot_variance(ch))
                    action = ctrl.select(1000.,29-t%30,idr=t%30==0)
                    ctrl.feedback(action,True)
                record[version+'_forced_ack_final_bias'] = ctrl.bias
            results.append(record)
    return results


def main():
    cal = aggregate('cal')
    test = aggregate('xiph30')
    assert len(cal)==30 and len(test)==10
    audits = {}
    for arm in ARMS:
        psnr = [next(x['r2']['psnr'] for x in cal if x['regime']==STATIC and
                     x['grant']==n and x['arm']==arm) for n in GRANTS]
        static = next(x for x in test if x['regime']==STATIC and x['arm']==arm)
        assert static['r2']['frames']==3600
        comparisons = {x['regime']:x['delta_psnr'] for x in test if x['arm']==arm and x['regime'] in FADING}
        audits[arm] = dict(cal_grants=GRANTS,cal_psnr=psnr,
                           strictly_increasing=bool((np.diff(psnr)>0).all()),
                           xiph9_r1_holds=static['r1']['holds_per_clip'],
                           xiph9_r2_holds=static['r2']['holds_per_clip'],
                           under_one=static['r2']['holds_per_clip']<1,
                           xiph_fading_delta_psnr=comparisons,
                           fast_and_blockage_noninferior_mean=all(comparisons[r]>=0 for r in FADING[:3]))
    assert audits['PLH']['xiph9_r1_holds']==18.4
    inputs = [HERE/f for f in ('controller_r2.py','link_r2.py','olla_r2.py')]
    inputs.extend(ROOT/f for f in ('arena_r1/phy_r1.py','arena_r1/mcs_cal_r1.json',
        'neural_r1/fbl_theory_r1.json','neural_r1/source_cal_r1.json','neural_r1/s2_plh_codec.py',
        'eval_r1/neural_main/plh_policy_v2.py','eval_r1/neural_main/fbl_phase_v2.py'))
    report = dict(protocol=dict(codec='R1 fixed DCVC-RT BaseMAP, 16-bit guard, FastCodec, GPU 3',
             phy='R1 LDPC / rank 2 / 4 RX / pilot LMMSE / clean ACK / K1_delay=1 / lambda=0',
             calibration='20 DAVIS cal windows, 14 frames, seed 0. R1 recalculated for fading.',
             test='Frozen R2, ten original Xiph clips x 120. R1 logs paired by air key. AWGN9 seeds 0..2, fading seed 0.',
             metric='Mean per-frame RGB8 PSNR. Holds per clip-seed. I/P use actual refresh status.',
             synthetic='Separate PPV feedback simulation, no codec. Constant illustrative hold costs. Not counted in PHY outcomes.'),
             hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in inputs},
             static_drift=drift_audit(),verification=audits,cal=cal,xiph_v1=test,
             link_checks=json.loads((TMP/'link_checks.json').read_text()),
             **json.loads((TMP/'synthetic.json').read_text()))
    (HERE/'controller_audit_r2.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps(audits,indent=2))


if __name__=='__main__':
    main()
