"""Rebuild all participant metrics, confidence limits and decisions from trial logs."""
from collections import Counter,defaultdict
import csv
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent/'results'
B = 50000
ALPHA = .00625
SEED = 606035
EULER = 'Pred_Fixed_Euler_BirthDeath'
PROP = 'Pred_Adaptive_2bit_4LevelMix'
SHUFFLED = 'Pred_ShuffledMode_Control'
ATTACK = 'Attack_SparsePCA_1packet'

def read(name):
    with (OUT/name).open() as f:
        return list(csv.DictReader(f))

def write(name,rows):
    with (OUT/name).open('w',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def group(rows,fields):
    d = defaultdict(list)
    for row in rows:
        d[tuple(row[k] for k in fields)].append(row)
    return d

def average(rows,field):
    return float(np.mean([float(r[field]) for r in rows]))

def extreme(rows,field,func=max):
    return func(float(r[field]) for r in rows)

def weights(n):
    ids = np.random.default_rng(SEED+n).integers(n,size=(B,n))
    return np.array([(ids==j).sum(1) for j in range(n)]).T/n

def participants(rows):
    out = []
    fields = ['participant_id','role','budget_packets','wire_bytes','erase_p','method']
    metrics = [k for k in rows[0] if k not in fields+['trial','payload_sha256']]
    for key,block in sorted(group(rows,fields).items()):
        assert len(block)==len({r['trial'] for r in block})==4
        out.append(dict(zip(fields,key))|{f:average(block,f) for f in metrics})
    assert len(out)==33*19*3+11
    write('per_participant_metrics.csv',out)
    return out,metrics

def compare(rows,metrics,n):
    table = {}
    samples = {}
    w = weights(n)
    ids = sorted(set(r['participant_id'] for r in rows))
    assert len(ids)==n
    for (m,),block in group(rows,['method']).items():
        assert [r['participant_id'] for r in block]==ids
        table[m] = {f:average(block,f) for f in metrics}
        samples[m] = w@np.array([[r['Eq_total'],r['F_ghost_total']] for r in block])
    baselines = [m for m in table if m.startswith('B')]
    assert len(baselines)==13
    tests = {}
    for m in baselines+[EULER,SHUFFLED]:
        eq = 1-samples[PROP][:,0]/samples[m][:,0]
        ghost = (samples[PROP][:,1]-samples[m][:,1])*100
        threshold = .05 if m==EULER else 0. if m==SHUFFLED else .1
        lower,upper = float(np.quantile(eq,ALPHA)),float(np.quantile(ghost,1-ALPHA))
        tests[m] = dict(gain=1-table[PROP]['Eq_total']/table[m]['Eq_total'],
                        LCB99_375=lower,threshold=threshold,Eq_pass=lower>threshold,
                        ghost_delta_pp=100*(table[PROP]['F_ghost_total']-table[m]['F_ghost_total']),
                        ghost_UCB99_375_pp=upper,ghost_pass=upper<=.5)
    return dict(participants=n,means=table,paired=tests,
                best_traditional=min(baselines,key=lambda m:table[m]['Eq_total']),
                all_pass=all(z['Eq_pass'] and z['ghost_pass'] for z in tests.values()))

def phase_stats(phases,segs):
    result = []
    for cohort in ['dev_cal','dev']:
        for n in ['8','16','32']:
            def include(r):
                return (cohort=='dev' or r['role']==cohort) and r['budget_packets']==n
            support = list(filter(include,segs))
            for (phase,),block in group(filter(include,phases),['phase']).items():
                by_id = group(block,['participant_id'])
                agg = []
                for key,obs in sorted(by_id.items()):
                    def total(k):
                        return sum(float(r[k]) for r in obs)
                    agg.append([total(m+'_'+f)/total('frames' if f=='wins' else 'mass')
                                for m in ['Euler','OT'] for f in ['wins','abs','ghost','midghost']])
                a = np.array(agg)
                keys = [m+'_'+f for m in ['Euler','OT'] for f in ['win_rate','L1_relative','F_ghost','F_ghost_midfoot']]
                mid = (a[:,7]-a[:,3])*100
                boot = weights(len(a))@mid
                result.append(dict(cohort=cohort,budget_packets=n,phase=phase,participants=len(a),
                    trials=len(block),frames=sum(int(r['frames']) for r in block),
                    **dict(zip(keys,a.mean(0))),delta_midfoot_pp=mid.mean(),
                    delta_midfoot_LCB99_375_pp=np.quantile(boot,ALPHA),
                    delta_midfoot_UCB99_375_pp=np.quantile(boot,1-ALPHA),
                    all_phase_segments=len(support),mean_C_pi=average(support,'cost'),
                    marginal_absmax=extreme(support,'marginal_max'),
                    identity_absmax=extreme(support,'identity_absmax'),
                    grid_bias_mean=average(support,'grid_bias'),grid_absmax=extreme(support,'grid_absmax')))
    write('stance_phase_variance_and_counterexample.csv',result)
    return result

def summarize():
    rows = read('trial_metrics.csv')
    segs = read('segments.csv')
    support = read('support.csv')
    phase = phase_stats(read('phase_trials.csv'),segs)
    assert len(rows)==7568 and len(support)==132
    for r in rows:
        n = int(r['budget_packets'])
        assert int(r['wire_bytes'])==522*n
        assert int(r['body_bytes'])+int(r['padding_bytes'])+2==512*{1:1,8:6,16:13,32:26}[n]
    pp,metrics = participants(rows)
    cohorts = {}
    for cohort,n in [('dev_cal',11),('dev',33)]:
        cohorts[cohort] = {}
        for b in ['8','16','32']:
            use = [r for r in pp if r['budget_packets']==b and (cohort=='dev' or r['role']==cohort)]
            cohorts[cohort][b] = compare(use,metrics,n)
    main = cohorts['dev_cal']['16']
    attack = [r for r in pp if r['method']==ATTACK]
    eq = average(attack,'Eq_total')
    received = average(attack,'Eq_received')
    target = main['means'][PROP]['Eq_total']
    lower = extreme(support,'active',min)
    attack_test = dict(wire_bytes=522,Eq_total=eq,Eq_no_loss=received,Eq_main_target=target,
                    Eq_main_no_loss=main['means'][PROP]['Eq_received'],participants=len(attack),
                    observed_misses_target=eq>target,even_no_loss_misses_target=received>target,
                    min_active=int(lower),max_active=int(extreme(support,'active')),
                    min_conditional_Fano_bits=extreme(support,'Fano_conditional_bits',min),
                    Fano_assumption='uniform independent eight-level symbols, symbol error <= 0.05',
                    support_pass=lower>4096)
    d = dict(go_decision=bool(main['all_pass'] and eq>target and lower>4096),
             primary=dict(cohort='dev_cal',budget_packets=16,proposed=PROP,
                          gate='all 13 traditional, Euler and shuffled comparisons, ghost UCB <= 0.5 pp for each'),
             bootstrap=dict(replicates=B,seed_plus_participant_count=SEED,tail=ALPHA,
                            statistic='one minus ratio of participant means; paired percentile'),
             gpu_hours=0.0,queries=192,traces=64,fit=json.loads((OUT/'fit.json').read_text()),
             admission=attack_test,cohorts=cohorts,
             verification=dict(trials=len(support),wire_streams=len(rows),segments=len(segs),
                 identity_absmax=extreme(segs,'identity_absmax'),marginal_absmax=extreme(segs,'marginal_max'),
                 grid_absmax=extreme(segs,'grid_absmax'),
                 main_two_bit_counts=dict(Counter(r['two_bit'] for r in segs
                    if r['role']=='dev_cal' and r['budget_packets']=='16'))),
             primary_phase=[r for r in phase if r['cohort']=='dev_cal' and r['budget_packets']=='16'])
    (OUT/'dev_summary.json').write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
    print('go_decision',d['go_decision'],'primary',target,'best traditional',main['best_traditional'])

if __name__=='__main__':
    summarize()
