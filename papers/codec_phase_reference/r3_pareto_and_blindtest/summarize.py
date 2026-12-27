from latency import *
from functools import lru_cache
from common_protocol import wrap_angle_np

OUTPUT=ROOT/'results/phase_ref_r3_pareto_and_blindtest.json'
NBOOT=5000
SEED=415029
COST={S:29,B:29,F:32,R:50,RF:53,A:29,H:50,ZR:53,ZA:29}

@lru_cache(None)
def weights(nc,no):
    rng=np.random.default_rng(SEED)
    w=[]
    for n in (nc,no):
        if not n:
            continue
        w.append(rng.multinomial(n,np.full(n,1/n),size=NBOOT))
    return np.concatenate(w,1).astype(float)/(nc+no)

def ci(x):
    return np.quantile(x,[.025,.975]).tolist()

def breakdown(x):
    # [SNR,seed,source]. Pool variances across SNRs, never pool SNR changes into fades.
    within=x.var(axis=1,ddof=1).mean()
    between=x.mean(1).var(axis=1,ddof=1).mean()
    return dict(within_sd=float(np.sqrt(within)),mean_within_sd=float(x.std(1,ddof=1).mean()),
                between_means_sd=float(np.sqrt(between)),
                between_corrected_sd=float(np.sqrt(max(0.,between-within/x.shape[1]))))

def stats(x,m,dbs,src,baseline,paired):
    nseed=x['fail'].shape[1]
    w=weights(sum(i<120 for i in src),sum(i>=120 for i in src))
    fail=x['fail']
    ps=x['psnr']
    n=fail.size
    base=baseline['fail']
    summary=dict(n_sources=len(src),n_seeds=nseed,snr_db=dbs,n_frames=n,
        frame_fail_count=int(fail.sum()),frame_fail_ge45=float(fail.mean()),
        frame_all_lt10=float(x['fine'].mean()),frame_all_lt10_count=int(x['fine'].sum()),
        block_ge135_halfturn=float(x['half'].mean()),block_ge135_count=int(x['half'].sum()),
        PSNR=float(ps.mean()),P5_PSNR=float(np.quantile(ps,.05)),
        LPIPS_Alex=float(x['lp'].mean()),DINOv2_cosine=float(x['dino'].mean()),
        RMS_MAE=float(x['rmse'].mean()),variation={k:breakdown(x[k].astype(float))
                           for k in ('psnr','fail','fine','lp','dino')},
        rescued=int((base&~fail).sum()),harmed=int((fail&~base).sum()),
        avg_coarse_scores=COST.get(m,0),adam_steps=0 if m in (U,O,PO,ML) else 12)
    if m in (A,ZA):
        summary.update(alarm_rate=float(x['alarm'].mean()),alarms=int(x['alarm'].sum()),
                       avg_coarse_scores=29+24*float(x['alarm'].mean()))
    for out,key in [('failure','fail'),('PSNR','psnr'),('fine','fine')]:
        v=x[key].mean((0,1))
        summary[out+'_ci95']=ci(w@v)
        for label,ref in paired.items():
            delta=v-ref[key].mean((0,1))
            summary.setdefault('paired',{}).setdefault(label,{})[out]=dict(diff=float(delta.mean()),ci95=ci(w@delta))
    summary['witness_by_dB']={db:phase_witness_metrics(x['error'][i],db) if m not in (O,PO) else None
                              for i,db in enumerate(dbs)}
    return summary

def section(cache,ex,dbs,times):
    pairs={}
    for k in (KS if ex==2 else [0]):
        for mode in BITS:
            if mode!=E and (ex==1 or k not in (0,2)):
                continue
            for m in methods(ex,k,mode):
                events=[]
                for db in dbs:
                    d=cache[key(ex,db,k,mode)]
                    nn=d['audit']['n_images']
                    ss=d['audit']['n_seeds']
                    src=d['source'][:nn]
                    assert d['source']==src*ss
                    err=wrap_angle_np(d['est'][m].double().numpy()-d['truth'].double().numpy())
                    deg=np.abs(np.rad2deg(err))
                    ps,lp,dino=d['metrics'][m].double().numpy().T
                    v=dict(fail=(deg>=45).any(1),fine=(deg<10).all(1),half=deg>=135,
                           psnr=ps,lp=lp,dino=dino,error=err,
                           rmse=(d['rms'][m]-d['rms_ref']).abs().numpy().flatten())
                    if m in (A,ZA):
                        v['alarm']=d['alarm_loss'].numpy()>LOCK[str(db)]['q95']
                    events.append({i:u.reshape(ss,nn,*u.shape[1:]) for i,u in v.items()})
                pairs[k,mode,m]={i:np.stack([v[i] for v in events]) for i in events[0]}
    base=(0,E,S if ex==1 else ZR)
    rows={}
    for (k,mode,m),x in pairs.items():
        name=rowname(k,mode,m)
        row=dict(method=m,K=k,mode=mode,header_bits=BITS[mode],extra_scale_scores=10 if mode==CAL else 0,
                 timing_key=name)
        refs={'baseline':pairs[base]}
        if ex==2:
            refs['matched_puncture_oracle']=pairs[k,E,PO]
            refs['unpunctured_oracle']=pairs[0,E,PO]
            if k:
                refs['pilot_ml']=pairs[k,E,ML]
            if mode!=E:
                refs['exact_rms']=pairs[k,E,m]
        else:
            refs['oracle']=pairs[0,E,O]
            if m==A:
                refs['bottom_first']=pairs[0,E,B]
        def result(ii,jj):
            def subset(x):
                return {n:a[ii][:,:,jj] for n,a in x.items()}
            return stats(subset(x),m,dbs[ii],src[jj],subset(pairs[base]),
                         {n:subset(y) for n,y in refs.items()})
        all_=slice(None)
        row['all']=result(all_,all_)
        row['per_snr']={db:result(slice(j,j+1),all_) for j,db in enumerate(dbs)}
        cut=sum(i<120 for i in src)
        row['per_dataset']={'COCO':result(all_,slice(0,cut)),'OpenImages':result(all_,slice(cut,None))}
        if times:
            assert name in times
            row['latency_p50_ms']=times[name]['batch1']['p50_ms']
            row['latency_p95_ms']=times[name]['batch1']['p95_ms']
            row['throughput_fps']=times[name]['batch16']['fps']
        rows[name]=row
    return dict(baseline=rowname(*base),rows=rows)

def serialize(obj):
    if isinstance(obj,torch.Tensor):
        return obj.tolist()
    raise TypeError(type(obj))

def main():
    cache={key(*cfg):load(C/(key(*cfg)+'.pt')) for cfg in configurations()}
    times=json.loads((C/'timings.json').read_text())
    assert len(times)==41
    for ex,db,k,mode in configurations():
        d=cache[key(ex,db,k,mode)]
        assert set(d['metrics'])==set(d['est'])==set(methods(ex,k,mode))
        assert torch.equal(d['truth'],cache[key(ex,db,0,E)]['truth'])
        assert d['audit']==cache[key(ex,db,k,E)]['audit']
        assert d['audit']['draws']==cache[key(ex,db,0,E)]['audit']['draws']
        assert torch.equal(d['truth'],cache[key(ex,db,k,E)]['est'][PO if ex==2 else O])
    energy=max(d['audit'].get('max_abs_energy_error',0) for d in cache.values())
    assert energy<1e-5
    hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
            list(C.parent.glob('*.py'))+list(C.parent.glob('*.sh'))+
            [C.parent/'preregistration.md',C.parent.parent/'common_protocol.py',T/'optimize.py',
             C/'lock.json',C/'encoded.pt',C/'sources.json']}
    result=dict(protocol=(C.parent/'preregistration.md').read_text(),
        source_audit=json.loads((C/'sources.json').read_text()),code_and_input_sha256=hashes,
        diagnostic=LOCK,boot=dict(resamples=NBOOT,seed=SEED,unit='source, stratified by dataset',
            interval='percentile 95%, matched indices',paired_sign='row minus reference'),
        conventions=dict(raw_order='seed-major, then source in listed order. All angles in radians.',
            raw_metrics=['PSNR_dB','LPIPS_Alex','DINOv2_cosine'],rms_ref='transmitter pre-normalization',
            starts='coarse grid estimates before Adam',header_bits=BITS,
            witnesses='per SNR, null for oracle',variation='see report.md'),
        gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__),
        max_abs_energy_error=energy,peak_reserved_GiB=max(
            [d['peak']['reserved_GiB'] for d in cache.values()]+
            [b['peak']['reserved_GiB'] for t in times.values() for b in t.values()]),
        timing_snr_db=7,timings=times,C1=section(cache,1,list(DB),times),
        stress=section(cache,1,[1],times),C2=section(cache,2,list(DB),times),raw=cache)
    assert result['peak_reserved_GiB']<12
    tmp=C/'audited.json'
    tmp.write_text(json.dumps(result,allow_nan=False,default=serialize,separators=(',',':')))
    tmp.replace(OUTPUT)
    print('saved',OUTPUT,OUTPUT.stat().st_size,'bytes')
if __name__=='__main__':
    main()
