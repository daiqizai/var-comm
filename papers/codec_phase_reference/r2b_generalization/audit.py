"""Recompute from angles, reconstruct pilot decisions and audit the locked forecasts."""
from lock import *
from common_protocol import wrap_angle_np
from functools import lru_cache
from scipy.special import ndtr
from scipy.stats import spearmanr
from stability import probe_variability
import sys
OUTPUT=DIR.parents[2]/'results/phase_ref_r2b_generalization.json'
REPS=5000
SEED=543730
@lru_cache(None)
def weights(n):
    assert n in (174,100)
    rng=np.random.default_rng(SEED)
    return np.concatenate([rng.multinomial(s,[1/s]*s,size=REPS) for s in (n-24,24)],axis=1)/n

def ci(v):
    return np.quantile(v,[.025,.975]).tolist()

def paired(x):
    return dict(mean=float(x.mean()),ci95=ci(weights(len(x))@x))

def arrays(v,name='blind'):
    data=v['methods'][name]
    e=wrap_angle_np(np.array(data['estimate_rad'])-v['phase_rad'])
    return e,np.array(data['psnr_db'])
def per_image(e,p):
    a=np.abs(e)
    d=np.minimum(a,np.pi-a)
    return dict(frame_all_lt45=(a<np.pi/4).all(-1),frame_all_lt10=(a<np.pi/18).all(-1),
                half_turn_binary_acc_lt90=(a<np.pi/2).mean(-1),block_ge135_halfturn=(a>=3*np.pi/4).mean(-1),
                block_mod_pi_lt10=(d<np.pi/18).mean(-1),frame_mod_pi_lt10=(d<np.pi/18).all(-1),
                frame_mod_pi_lt45=(d<np.pi/4).all(-1),mean_psnr_db=p)
def basic(e,p,db,intervals=True):
    v=phase_witness_metrics(e,db)
    data=per_image(e,p)
    for k,x in data.items():
        if k in v: assert abs(x.mean()-v[k])<1e-10
        v[k]=float(x.mean())
    v.update(frame_successes=int(data['frame_all_lt45'].sum()),psnr_p05_db=float(np.quantile(p,.05)),
             block_lt45_by_position=(np.abs(e)<np.pi/4).mean(0).tolist())
    if intervals:
        w=weights(len(p))
        res={k:ci(w@x) for k,x in data.items()}
        res['tv_lower_bound']=ci(2*(w@data['half_turn_binary_acc_lt90'])-1)
        k2=4*(w@np.cos(2*e).mean(1))**2/(w@(np.sin(2*e)**2).mean(1))/(2*10**(db/10))
        res['K_2_unit_pilots']=ci(k2)
        v.update(ci95=res)
    return v
def audit_one(v,c,manifest):
    kind,k,db,g,p,mode=c
    assert v['cell']==label(c) and v['dev_id']==dev_id(c)
    assert v['prediction_manifest_sha256']==sha('predictions.json')
    assert v['prediction']==manifest['dev'][dev_id(c)]['prediction']
    assert v['trace']['adam_steps']==12
    assert v['trace']['coarse_scores']==(53 if mode=='flip2' else 1+7*(2*g-1))
    assert np.all(np.diff(v['trace']['coarse_path_J'],axis=1)<=0)
    n=174 if mode=='flip2' else 100
    assert n==v['images'] and v['symbols_per_block']*g==v['symbols']==(2048 if kind=='vae' else 128*k)
    assert v['channel']['power_max_abs_error']<1e-5
    phi=np.array(v['phase_rad'])
    assert phi.shape==(n,g)
    assert np.all((phi>=0)&(phi<2*np.pi))
    blind,ps=arrays(v)
    # Exploratory after paired G=2 and G=4 results. No use by the receiver.
    bad=(np.abs(blind)>=np.pi/4).any(1)
    rel=np.abs(wrap_angle_np(blind-np.angle(np.exp(1j*blind).mean(1))[:,None]))
    coarse=np.abs(wrap_angle_np(np.array(v["trace"]["coarse_rad"])-phi))
    bad0=(coarse>=np.pi/4).any(1)
    v["posthoc_failure_pattern"]=dict(failed=int(bad.sum()),all_ge135=int((np.abs(blind)>=3*np.pi/4).all(1).sum()),
        failed_but_within45_of_circular_mean=int((bad & (rel<np.pi/4).all(1)).sum()),
        coarse_failed=int(bad0.sum()),coarse_rescued=int((bad0 & ~bad).sum()),coarse_harmed=int((~bad0 & bad).sum()))
    known=np.array(v['known_phase_psnr_db'])
    clean=np.array(v['clean_psnr_db'])
    v.update(known_phase=paired(known),clean=paired(clean),
             coarse_metrics=phase_witness_metrics(np.asarray(v['trace']['coarse_rad'])-phi,db))
    for name,data in v['methods'].items():
        e,psnr=arrays(v,name)
        assert e.shape==(n,g) and psnr.shape==(n,)
        assert np.isfinite(e).all() and np.isfinite(psnr).all()
        data.update(metrics=basic(e,psnr,db),by_source={s:basic(e[sl],psnr[sl],db,False)
                    for s,sl in [('coco',slice(None,-24)),('kodak',slice(-24,None))]},
                    gap_known_minus_decoded_db=paired(known-psnr))
        if name!='blind':
            obs=np.array(v['pilot_mean8_ri' if name=='pilot8' else 'pilot_mean2_ri'])
            pilot=np.angle(obs[...,0]+1j*obs[...,1])
            expected=pilot-phi
            if name=='sign2':
                expected=blind+np.pi*(np.cos(pilot-phi-blind)<0)
                assert np.max(np.abs(np.abs(np.cos(e))-np.abs(np.cos(blind))))<1.e-6
            assert np.max(np.abs(wrap_angle_np(e-expected)))<1.e-6
            success=(np.abs(e)<np.pi/4).all(1)
            prev=(np.abs(blind)<np.pi/4).all(1)
            data['vs_blind']=dict(rescued=int((success&~prev).sum()),harmed=int((prev&~success).sum()),
                    paired_frame_delta=paired(success.astype(float)-prev),paired_psnr_delta_db=paired(psnr-ps))
    d=np.abs(np.cos(blind))
    p2=ndtr(np.sqrt(4*10**(db/10))*d)
    v['sign2_conditional_frame45']=paired((p2*(d>math.sqrt(.5))).prod(axis=1))
    v['sign2_perfect_modulo_ceiling']=float(ndtr(np.sqrt(4*10**(db/10)))**g)
    metrics=v['methods']['blind']['metrics']
    v['target_checks']=dict(frame97=metrics['frame_all_lt45']>=RULE['frame_target'],
                      mod90=metrics['block_mod_pi_lt10']>=RULE['mod_block_target'])
    if mode=='flip2':
        v['target_checks']['selected98']=v['methods'][v['prediction']['policy']]['metrics']['frame_all_lt45']>=RULE['pilot_frame_target']

def aggregate(rows):
    # Resample each source together with all its SNRs. Never pool Fisher units over dB.
    def stack(name):
        pairs=[arrays(v,v['prediction']['policy'] if name=='selected' else name) for v in rows]
        e,p=map(lambda a:np.stack(a,axis=1),zip(*pairs))
        data=per_image(e,p)
        data={k:x.mean(1) for k,x in data.items()}
        data['tv_lower_bound']=2*data['half_turn_binary_acc_lt90']-1
        return data
    base=stack('blind')
    out={}
    for name in ('blind','sign2','pilot2','pilot8','selected'):
        data=stack(name)
        vals={k:paired(q) for k,q in data.items()}
        vals['delta_frame45_vs_blind']=paired(data['frame_all_lt45']-base['frame_all_lt45'])
        vals['delta_psnr_vs_blind']=paired(data['mean_psnr_db']-base['mean_psnr_db'])
        out[name]=vals
    out['selected_mean_extra_symbols']=float(np.mean([{'blind':0,'sign2':8,'pilot8':32}[r['prediction']['policy']] for r in rows]))
    out['known_psnr_db']=paired(np.mean([r['known_phase_psnr_db'] for r in rows],axis=0))
    out['clean_psnr_db']=paired(np.mean([r['clean_psnr_db'] for r in rows],axis=0))
    out['conditional_sign2_mean']=float(np.mean([r['sign2_conditional_frame45']['mean'] for r in rows]))
    return out

def validation(rows,dev):
    out={}
    for name in ('frame97','mod90'):
        pred=np.array([r['prediction']['predict_'+('blind_' if name=='frame97' else '')+name] for r in rows])
        actual=np.array([r['target_checks'][name] for r in rows])
        out[name]=dict(correct=int((pred==actual).sum()),total=len(rows),
                     TP=int((pred&actual).sum()),TN=int((~pred&~actual).sum()),
                     FP=int((pred&~actual).sum()),FN=int((~pred&actual).sum()),
                     misses=[r['cell'] for r,b in zip(rows,pred!=actual) if b])
    for idx,key in [('Pi_Flip_SNR','half_turn_binary_acc_lt90'),('Local_Curvature_Kappa','block_mod_pi_lt10'),
                    ('Local_Curvature_Kappa','K_2_unit_pilots')]:
        out[idx+'_vs_'+key+'_spearman']=float(spearmanr([dev[r['dev_id']][idx] for r in rows],
                           [r['methods']['blind']['metrics'][key] for r in rows]).statistic)
    return out

def main():
    manifest=json.loads(Path('predictions.json').read_text())
    assert manifest==snapshot()
    probes=manifest['dev']
    for key,row in probes.items():
        for name,var in [('Pi_Flip_SNR','delta_J_pi'),('Local_Curvature_Kappa','curvature')]:
            x=np.asarray(row[var]['values'])
            assert x.shape[0]==150 and np.isfinite(x).all()
            assert abs(x.mean()-row[var]['mean'])<1e-10
            assert abs(x.std()-row[var]['sd'])<1e-10
            assert abs(row[name]-(x.mean()/x.std() if x.std() else 0))<1e-10
        if key.startswith('odd'):
            assert row['delta_J_pi']['zeros']==1
            assert all(x==0 for k,x in row['audit'].items() if k.startswith('max_') and k!='max_centered_decode')
    allrows={}
    phase={}
    for c in cells():
        f=Path('blind',label(c)+'.json')
        if '--partial' in sys.argv and not f.exists(): continue
        v=json.loads(f.read_text())
        audit_one(v,c,manifest)
        db=c[2]
        phi=np.array(v['phase_rad'])
        if db in phase:
            idx=np.r_[0:76,150:174] if len(phi)==100 else np.arange(174)
            width=min(4,c[3])
            assert (phase[db][idx,:width]==phi[:,:width]).all()
        elif len(phi)==174: phase[db]=phi
        allrows[label(c)]=v
        print(v['cell'],*[round(v['methods']['blind']['metrics'][key],4) for key in
            ('half_turn_binary_acc_lt90','frame_all_lt45','block_mod_pi_lt10','K_2_unit_pilots')])
    if '--partial' in sys.argv: return
    rows=list(allrows.values())
    assert len(rows)==35
    b1=rows[:16]
    b2=[r for r in rows if r['cell'].startswith('swin') and r['mode']=='flip2']
    b3=rows[21:]
    assert len(b2)==9 and len(b3)==14
    indices={'B1':[r['cell'] for r in b1],'B2':[r['cell'] for r in b2],
             'B3_fixed_total':[r['cell'] for r in b3 if r['k_ch']==32],
             'B3_fixed_block':[r['cell'] for r in b3 if r['symbols_per_block']==512]}
    assert [len(v) for v in indices.values()]==[16,9,10,6]
    paired_pack={}
    for tile,stride in zip(b3[::2],b3[1::2]):
        assert tile['G']==stride['G'] and tile['phase_rad']==stride['phase_rad']
        assert tile['known_phase_psnr_db'] and tile['channel']==stride['channel']
        t,s=[per_image(*arrays(row)) for row in (tile,stride)]
        if tile['G']==1:
            assert tile['methods']==stride['methods']
        paired_pack[tile['cell']]={key:paired(s[key].astype(float)-t[key]) for key in s}
    agg={name:aggregate(b1[i*4:i*4+4]) for i,name in enumerate(NAMES)}
    gap=paired(np.mean([np.array(r['known_phase_psnr_db']) for r in b1[8:12]],axis=0)-
               np.mean([np.array(r['known_phase_psnr_db']) for r in b1[4:8]],axis=0))
    std,mu=torch.load('stats.pt',weights_only=True)
    split=json.loads(Path('images.json').read_text())
    assert [len(split[k]) for k in ('train','dev','test')]==[4000,150,174]
    assert all(set(split[i]).isdisjoint(split[j]) for i,j in [('train','dev'),('train','test'),('dev','test')])
    logs={q:json.loads(Path(q+'.json').read_text()) for q in ('standard','odd')}
    assert logs['odd']['params']==logs['standard']['params'] and all(r['steps']==4000 for r in logs.values())
    audit=dict(manifest_sha256=sha('predictions.json'),all_checks_passed=True,
          source_sha256={p.name:sha(p) for p in sorted(DIR.glob('*.py'))},
          checks='Probe moments and flip identity, exact odd symmetry, source split disjointness, matching angles, power, budget, monotone coarse scores, pilot decisions, angle metrics, duplicate G1',
          torch_version=torch.__version__,hardware=torch.cuda.get_device_name(),
          synthetic_gradient_checks=[s for s in Path('checks.log').read_text().splitlines() if 'grad max' in s or 'repeats' in s],
          n_cells=len(rows),n_frame_evaluations=sum(v['images'] for v in rows),
          common_sha256=sha(DIR.parent/'common_protocol.py'),
          max_power_error=max(v['channel']['power_max_abs_error'] for v in rows),
          max_flip_identity_residual=max(v['audit']['max_flip_identity_residual'] for v in probes.values()),
          split_sizes={k:len(v) for k,v in split.items()},split_unique={k:len(set(v)) for k,v in split.items()})
    result=dict(schema='phase_ref_r2b_v1',audit=audit,experiments=indices,
        exploratory_calibration_bootstrap=probe_variability(probes,SEED,REPS),
        protocol=dict(training='COCO train2017 seed 42, first 4000. New networks and VAE channel statistics only',
            calibration='ImageNet dev150',test='COCO val2017 seed 42 offset 1000 first 150 then Kodak24. B3 uses first 76 then Kodak24.',
            packing='Adjacent real channels I/Q, row-major rectangles or (row mod rows, column mod columns), all channels per spatial position',
            model_names=NAMES,noise='Circular complex AWGN, per-component variance 0.5*10^(-dB/10), independent pilots, independent uniform block phases',
            receiver='0 start, 8-PSK coordinate sweep, flip2 checks all three first-pair flips before reverse; reverse excludes turning point, 12 Adam steps',
            side_info='SNR and per-image sqrt(2)*real RMS scale',bootstrap=dict(draws=REPS,seed=SEED,unit='source within dataset, paired over methods and SNR',interval='percentile 95%'),
            vae_train_mean=mu.flatten().tolist(),vae_train_sd=std.flatten().tolist(),training_logs=logs),
        split_sha256_per_uint8_rgb=split,predictions=manifest,results=allrows,B1_aggregate=agg,
        B1_odd_minus_standard_known_db=gap,B3_stride_minus_tile=paired_pack,
        validation={name:validation(group,probes) for name,group in [('B1',b1),('B2',b2),('B3',b3)]})
    assert OUTPUT.parent==Path(os.environ['PYTHONPATH'].split(':')[0]).parent/'results'
    dump(result,OUTPUT)
    assert json.loads(OUTPUT.read_text())==result
    print(OUTPUT,sha(OUTPUT))
if __name__=='__main__': main()
