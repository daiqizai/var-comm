from data import *
from stats import *
def verify():
    groups=load_rows()
    metrics,slack,stress,contrasts,critical=summarize(groups)
    sanity=read('sanity_check')
    raw=rows('live_timing_episodes.csv')
    gpu=read('gpu_end')
    calibration=read('calibration')
    timing_stats=read('timing_summary')
    for task,t in timing_stats.items():
        live=[r for r in raw if r['task']==task]
        pred=np.array([float(r['predict']) for r in live])
        t['forecast']=forecast_metrics([int(r['arrival'])<2 for r in live],pred>.5,pred)
        t['extra_dispatch_ns']=[s['cpu_ns'] for s in calibration[task]['service']]
        assert len(live)==1000 and all(int(r['miss'])==(int(r['duration_ns'])>float(r['deadline_ns'])) for r in live)
    curves={}
    for task,metric in [('shuff','full'),('shuff','query'),('arith','full')]:
        z=[int(r[metric]) for r in rows('verified_prefixes.csv') if r['id'].startswith('bbh_'+task)]
        curves[task+'_'+metric]=np.array(z).reshape(150,-1).mean(0)
    sanity.update(prefix_accuracy=curves,verified_profiles=3000)
    save('sanity_check',sanity)
    def success(names):
        return all(r['pp']>=r['threshold'] and r['lower']>0 for r in contrasts if r['metric'] in names)
    gates=[
        sanity['counterfactual_decisions']>0 and sanity['independent_error']<1e-9,
        all(int(r['forecast_ns'])>0 for r in raw),
        all(t['n']>=1000 and min(t['transitions'].values())>0 and t['repairs']>0 for t in timing_stats.values()),
        all(r['upper']<.5 for r in contrasts if r['metric']=='g1'),
        success(['sla']),success(['full','root']),
        all(r['gain_pp']>=3 for r in slack if abs(r['slack'])<=1),
        all(r['gain_pp']>0 for r in stress if r['q']==.75 and r['early'] in [.3,.7]) and
        all(r['gain_pp']>=-.5 for r in stress if r['q']==.65 and r['early'] in [.2,.8]),
        gpu['seconds']<=720 and gpu['seconds']<=600 and gpu.get('fresh_fidelity_rehearsed',False)]
    assert len(slack)==72 and len(stress)==120 and len(contrasts)==26
    gates={'C3-G'+str(i):'PASS' if ok else 'FAIL' for i,ok in enumerate(gates)}
    save('summary',dict(mode='dev',gates=gates,authorization='BLOCKED',gpu=gpu,
        analysis_runtime=read('analysis_runtime'),timing=timing_stats,curves=curves,
        calibration_tau=[x['tau'] for x in calibration['sd']['folds'] if x['tau'] is not None],
        critical=critical,contrasts=contrasts,utilities=metrics))
    print(gates,critical,curves)
if __name__=='__main__':verify()
