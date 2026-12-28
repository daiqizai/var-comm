"""Paired family-level inference. All classification differences are fractions."""
import numpy as np

from theory import SEED, EVEN, ODD, EPS, sweep
from evaluate import METRICS, FAMILIES, FIXED, expected, hull


def describe(v):
    return dict(zip(METRICS,v.mean(0).tolist()))


def summary(v):
    return {'Z+':describe(v[:,0]),'Z-':describe(v[:,1]),'equal':describe(v.mean(1))}


def adaptive(r,pair,e=0.):
    a,b=(r[k] for k in pair)
    return np.stack([(1-e)*a[:,0]+e*b[:,0],(1-e)*b[:,1]+e*a[:,1]],axis=1)


def bootstrap(deltas):
    x=np.column_stack([v for v,mes in deltas.values()])
    g=len(x)
    assert g==300
    rng=np.random.default_rng(SEED)
    # Common resampling indices across every contrast, clustered by CAD family.
    counts=np.stack([np.bincount(row,minlength=g) for row in rng.integers(g,size=(20000,g))])
    b=np.sort(counts@x/g,axis=0)
    stats={}
    for i,(name,(v,mes)) in enumerate(deltas.items()):
        loo=(v.sum()-v)/(g-1)
        stats[name]={'mean':float(v.mean()),'LCB_98.75':float(b[249,i]),
                     'UCB_98.75':float(b[19750,i]),'LCB_95':float(b[999,i]),
                     'UCB_95':float(b[19000,i]),'LOO_ext':float(loo.min()),
                     'LOO_max':float(loo.max()),'MES':float(mes),
                     'G_req':float(7.85*np.var(v,ddof=1)/mes**2)}
    return stats


def mechanism(r,pair):
    a,b=[r[n] for n in pair]
    diff=(b-a).mean(0)
    return dict(P_minus_M_plus=diff[0].tolist(),P_minus_M_minus=diff[1].tolist(),
                interaction=(diff[0]-diff[1]).tolist())


def analyze(loss,lock):
    r=expected(loss)
    pair=lock['primary']
    fixed=r[lock['Best_Fixed_DevCal']]
    wide=r[lock['Best_Fixed_320B']]
    chosen=adaptive(r,pair)
    billed=adaptive(r,['Billed_0','Billed_1'])
    assert np.array_equal(billed,chosen)
    cd0=float(fixed[:,:,3].mean())
    deltas={}
    def record(k,d,mes=.005):
        deltas[k]=(d,mes)
    def compare(prefix,baseline,policy):
        d=(baseline-policy).mean(1)
        record(prefix,d[:,0])
        record(prefix+'_Chamfer',d[:,3],.02*baseline[:,:,3].mean())
    def directions(prefix,p):
        a,b=[r[n] for n in p]
        x,y=b[:,0,0]-a[:,0,0],a[:,1,0]-b[:,1,0]
        record(prefix+'_P_minus_M_plus',x)
        record(prefix+'_M_minus_P_minus',y)
        record(prefix+'_interaction',x+y,.01)
    directions('primary',pair)
    compare('gain',fixed,chosen)
    compare('billed_gain',wide,billed)
    record('Chamfer_NI_margin', (1.01*fixed[:,:,3]-chosen[:,:,3]).mean(1),.01*cd0)
    families={}
    for k,p in FAMILIES.items():
        directions(k,p)
        families[k]=dict(pair=p,adaptive=summary(adaptive(r,p)),**mechanism(r,p))
        compare(k+'_gain',fixed,adaptive(r,p))
    other={}
    for key in ['statewise','Adaptive_KLT_3rdMoment']:
        alt=adaptive(r,lock[key])
        other[key]=summary(alt)
        compare(key+'_gain',fixed,alt)
    lp=sum(w*r[k] for k,w in lock['Fixed_ConvexHull_LP']['masses'].items())
    compare('LP_gain',lp,chosen)
    a,b=[r[k] for k in pair]
    random_hint=(a+b)/2
    def controls(v):
        return dict(risks=summary(v),vs_best_fixed=float((fixed-v)[:,:,0].mean()),
                    vs_uninformed_pair=float((random_hint-v)[:,:,0].mean()))
    noisy={}
    for eps in EPS:
        e=float(eps)
        policy=adaptive(r,pair,e)
        assert np.allclose((random_hint-policy).mean(1),
                           (1-2*e)*(random_hint-chosen).mean(1),atol=1e-14)
        noisy[str(e)]=controls(policy)
        compare('noise_'+str(e),fixed,policy)
    g=len(chosen)
    hints=np.random.default_rng(SEED).permutation(np.tile([0,1],g)).reshape(g,2)
    shuffled=np.where(hints[:,:,None]==0,a,b)
    compare('shuffled',fixed,shuffled)
    record('shuffle_vs_uninformed',(random_hint-shuffled)[:,:,0].mean(1))
    sweep_results=[]
    for q,p,n in sweep():
        t=expected(loss,np.array([p,n],float))
        sweep_results.append(dict(mirror_weight=str(q),primary=mechanism(t,pair),
                                  adaptive=summary(adaptive(t,pair)),
                                  fixed=summary(t[lock['Best_Fixed_DevCal']]),
                                  all_state_means={k:v.mean(0).tolist() for k,v in t.items()}))
    matched=sweep_results[-1]['primary']
    assert all(np.allclose(item['primary']['interaction'],
                           (1-i/8)*np.array(sweep_results[0]['primary']['interaction']))
               for i,item in enumerate(sweep_results))
    assert all(x==0 for x in matched['interaction'])
    parity=expected(loss,np.array([EVEN,ODD],float))
    low_pair=['LowLoad_M','LowLoad_P']
    directions('low',low_pair)
    low=mechanism(r,low_pair)
    compare('low_vs_PET',r['LowLoad_PET'],adaptive(r,low_pair))
    low.update(lossless_any_two=True,one_packet_core_points=16,
               absolute_interaction_smaller=abs(low['interaction'][0])<
               abs(families['Spatial_Dual32']['interaction'][0]),
               PET_minus_adaptive=(r['LowLoad_PET']-adaptive(r,low_pair)).mean(0).tolist())
    stats=bootstrap(deltas)
    def value(k):
        return stats[k]['mean']
    gain=value('gain')
    cd_gain=value('gain_Chamfer')/cd0
    retention=value('noise_0.1')/gain if gain>0 else None
    reversal=value('primary_P_minus_M_plus')>=.005 and value('primary_M_minus_P_minus')>=.005
    pet_dominators=[k for k in FIXED if 'PET' in k and
                    np.all(r[k][:,:,0].mean(0)<=chosen[:,:,0].mean(0)) and
                    np.any(r[k][:,:,0].mean(0)<chosen[:,:,0].mean(0))]
    gates=dict(opposite_sign_M_P_at_least_0p5pp=reversal,
               adaptive_gain_at_least_0p5pp=gain>=.005,
               adaptive_LCB_98p75_positive=stats['gain']['LCB_98.75']>0,
               chamfer_noninferior_1pct=cd_gain>=-.01,
               noise_10pct_retains_60pct=retention is not None and retention>=.6,
               billed_gain_positive=value('billed_gain')>0,
               power_sufficient=g>=max(100,*[stats[k]['G_req'] for k in
                  ('gain','primary_P_minus_M_plus','primary_M_minus_P_minus','Chamfer_NI_margin')]),
               no_PET_dominance=not pet_dominators,
               matched_interaction_zero=matched['interaction'][0]==0,
               uninformative_hint_zero_information_gain=noisy['0.5']['vs_uninformed_pair']==0,
               shuffled_no_positive_significant_gain=stats['shuffled']['LCB_98.75']<=0)
    return dict(metric_order=METRICS,locked=lock,
                wire_bytes=dict(primary=[104,104,104],billed=[104,104,104,8],fixed_320=[107,107,106]),
                primary_P_minus_M=mechanism(r,pair),
                total_rank_control='M attains min(k,2) C for every mask, see theory_certificate.json',
                risks={k:summary(v) for k,v in r.items()},
                Best_Fixed_DevCal=summary(fixed),Best_Fixed_320B=summary(wide),
                Fixed_CompressedKLT_PET=summary(r[lock['Fixed_CompressedKLT_PET']]),
                Fixed_CompressedKLT_PET_320B=summary(r[lock['Fixed_CompressedKLT_PET_320B']]),
                Fixed_ConvexHull_LP=dict(cal_locked_on_eval=summary(lp),eval_oracle_diagnostic=hull(r,FIXED)),
                Adaptive_3rdMoment_312B=summary(chosen),families=families,**other,
                Matched_3rdMoment_Control=matched,mirror_sweep=sweep_results,
                parity_E_O={'E_O_in_plus_minus_slots':{k:summary(v) for k,v in parity.items()},
                            'primary':mechanism(parity,pair)},
                Shuffled_Z_Hint=dict(**controls(shuffled),flip_fraction=float((hints!=[0,1]).mean()),
                                     exact_permutation_expectation=controls(random_hint)),
                Noisy_Z_Sweep=noisy,LowLoad_1p5C_Control=low,
                Billed_CSI_320B_Audit=dict(Adaptive_BilledCSI_320B=summary(billed),
                                          Best_Fixed_320B=summary(wide)),
                bootstrap=dict(seed=SEED,replicates=20000,G=g,contrasts=stats),
                chamfer_relative_improvement=cd_gain,chamfer_improvement_at_least_2pct=cd_gain>=.02,
                retention_at_10pct=retention,PET_dominators=pet_dominators,
                gates=gates,unlock_holdout_recommended=all(gates.values())),r,deltas
