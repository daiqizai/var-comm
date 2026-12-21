from detail import notes,headline
import os,math,itertools,hashlib
from collections import defaultdict,Counter
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import spearmanr
from plan import *
from inference import stats
def dump(path,obj):
    path=Path(path)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,allow_nan=False,separators=(',',':'),default=lambda v:v.item())+'\n')
    tmp.replace(path)
def mean(v):return float(np.mean(list(v),dtype=float))
def avg(rows):
    return {k:mean(r[k] for r in rows) for k in rows[0]}
def bd(a,b):
    def frontier(x):
        rows=[]
        for re,q in sorted([(np.log(t['mean_re']),t['psnr']) for t in x],key=lambda z:(z[0],-z[1])):
            if not rows or rows[-1][1]<q:rows.append((re,q))
        return np.array(rows)
    curves=frontier(a),frontier(b)
    out=dict(points=list(map(len,curves)))
    for i,field in enumerate(('bd_psnr_db','bd_cbr_pct')):
        lo=max(t[0,i] for t in curves)
        hi=min(t[-1,i] for t in curves)
        out[field]=None
        if hi<=lo:continue
        out['quality_support_db' if i else 'charged_support_re']=[lo,hi] if i else np.exp([lo,hi]).tolist()
        areas=[PchipInterpolator(t[:,i],t[:,1-i],extrapolate=False).integrate(lo,hi) for t in curves]
        d=(areas[0]-areas[1])/(hi-lo)
        out[field]=100*np.expm1(d) if i else d
    return out
def source():
    rows=[row for p in sorted((D/'rd').glob('*.json')) for row in json.loads(p.read_bytes())]
    assert len(rows)==1260
    curves={}
    for s,scope,clips in [(X,'all',ds.names(X)),(X,'heldout_20',ds.EXTRA),(H,'all',ds.names(H))]:
        tab=curves[s+'/'+scope]={}
        for m in sorted(set(r['method'] for r in rows)):
            points=tab[m]=[]
            for q in [8,20,32,44,54,63]:
                items=[r for r in rows if r['suite']==s and r['name'] in clips and r['qp']==q and r['method']==m]
                assert sorted(r['name'] for r in items)==sorted(clips)
                for r in items:
                    assert len(r['frame_bits'])==ds.SPECS[s][0] and r['gop']==ds.SPECS[s][1]
                    assert abs(r['bpp']-mean(r['frame_bits'])/(1280*720 if s==H else 65536))<1e-12
                points.append(dict(qp=q,**{k:mean(r[k] for r in items) for k in ['bpp','psnr_y','psnr_yuv611','psnr_rgb','ms_ssim','lpips']}))
        assert len(tab)==5
    dump('source_rd_neural_r2.json',dict(curves=curves,clips=rows,protocol='Native RGB8, OpenCV I420, weighted component PSNR (6Y+U+V)/8, RGB MS-SSIM and AlexNet LPIPS. Closed loop at cut 1. R1 source convention counts entropy only for mono and both 4-byte headers for progressive full, one for base.'))
    return curves
def metrics(rows):
    ps=[r['psnr'] for r in rows]
    hold=[r['outcome']=='H' for r in rows]
    return dict(psnr=mean(ps),p10_psnr=float(np.percentile(ps,10)),hold_pct=mean(hold)*100,
                max_freeze=max((len(list(g)) for h,g in itertools.groupby(hold) if h),default=0),
                mean_re=mean(r['charged'] for r in rows),ms_ssim=mean(r['ms_ssim'] for r in rows),
                lpips=mean(r['lpips'] for r in rows),base_pct=mean(r['outcome']=='B' for r in rows)*100,
                split_pct=mean(bool(r['cut']) for r in rows)*100)
def counts(rows):
    return dict(guard_rejects=sum(r['status']=='guard' for r in rows),invalid_rans_terminations=sum(r['status']=='termination' for r in rows),
                silent_drift_frames=sum(r['drift'] for r in rows),holds=sum(r['outcome']=='H' for r in rows),
                undetected=sum(r['undetected'] for r in rows),fallback=sum(r['fallback'] for r in rows),
                rescues=sum(r['rescue'] for r in rows),retries=sum(r['retry'] for r in rows),detail_sent=sum(r['detail_sent'] for r in rows))
from functools import lru_cache
@lru_cache(None)
def nr_capacity(q,rate,length):
    return phy.nr.nrTBS({2:'QPSK',4:'16QAM',6:'64QAM'}[q],2,length,1,rate/1024)//8
def audit(j,rows):
    for t,r in enumerate(rows):
        assert t==r['t'] and r['key']==phy.seed(f'{j.name}|{j.seed}|air|{t+3}')
        a,b=r['n1'],r['n2']
        pilot=phy.n_pilot(j.peak)
        assert a+b+pilot==j.peak and a%8==b%8==0 and a>0 and b>=0
        assert not (r['retry'] and r['detail_sent'])
        assert r['charged']==pilot+a+b*int(r['retry'] or r['detail_sent'])<=j.peak
        assert len(r['caps'])==len(r['lens'])==1+int(bool(r['cut']))
        for v,cap,m,length in zip(r['lens'],r['caps'],[r['mcs'],r['md']],[a,b]):
            q,rate=phy.M[m]
            assert 0<v<=cap==nr_capacity(q,rate,length)
        assert r['retry']==(b>0 and not r['tx_first'] and r['mode']!='PLH_NoRescue')
        assert r['detail_sent']==(r['tx_first'] and r['mode'] in ('PLH','PLH_NoRescue'))
        if j.arm in (A1,A2,G):assert r['mode']=='G0'
        if j.arm in (A3,M):assert r['mode'] in ('G0','IR')
        if r['mode']=='PLH':assert r['charged']==j.peak
def collect(peaks):
    values,records={},{}
    path=Path('trajectories_r2.tmp')
    total=0
    with path.open('w') as f:
        f.write('{"runs":{')
        for j in jobs(peaks):
            rows=j.read()['rows']
            audit(j,rows)
            if total:f.write(',\n')
            total+=len(rows)
            f.write(json.dumps(j.key())+':'+json.dumps(rows,separators=(',',':'),allow_nan=False))
            scopes={'all':rows}
            if j.suite==V:scopes.update(p_only=rows[1:],tail=rows[4:])
            v=values[j]={k:metrics(sub) for k,sub in scopes.items()}
            records[j.key()]=dict(job=j._asdict(),metrics=v,counts=counts(rows))
        f.write('}}\n')
    path.replace('trajectories_r2.json')
    groups_out={}
    for label,js in groups(peaks):
        tab=groups_out[label]={}
        for a in dict.fromkeys(j.arm for j in js):
            batch=[j for j in js if j.arm==a]
            scopes={k:batch for k in values[batch[0]]}
            if js[0].suite==X:scopes['heldout_20']=[j for j in batch if j.name in ds.EXTRA]
            tab[a]=dict(peak=batch[0].peak,frames=len(batch)*ds.SPECS[js[0].suite][0],runs=[j.key() for j in batch],
                **{k:avg([values[j]['all' if k=='heldout_20' else k] for j in subset]) for k,subset in scopes.items()})
            tally=Counter()
            for j in batch:tally.update(records[j.key()]['counts'])
            tab[a]['counts']=dict(tally)
        if M in tab:assert tab[M]['all']['mean_re']+1e-10>=tab[S]['all']['mean_re']
    return values,records,groups_out,total
def bd_tables(tabs):
    d={}
    for r in [T,'AWGN_9dB']:
        for scope in ['all','heldout_20']:
            curves={a:[tabs[f'grant/{r}/{p}'][a][scope] for p in grants] for a in [A2,A3,S]}
            d[r+'/'+scope]={a+'_vs_'+b:bd(curves[a],curves[b]) for a,b in [(S,A3),(S,A2),(A3,A2)]}
    return d
def theorem(peaks,tabs):
    cells={}
    def rate(rows,outcome='H'):return mean(r['outcome']==outcome for r in rows)
    def summarize(z,mask):
        if not mask:return None
        rows={a:[v[i] for i in mask] for a,v in z.items()}
        gap=mean(u['full_db']-v['full_db'] for u,v in zip(rows[S],rows[M]))
        recovered=mean((v['full_db']-v['psnr'])-(u['full_db']-u['psnr']) for u,v in zip(rows[S],rows[M]))
        return dict(n=len(mask),tx_full_psnr_gap=gap,realized_delivery_advantage_db=recovered,h=rate(rows[S]),b=rate(rows[S],'B'),h_IR=rate(rows[A3]),h_IR_matched=rate(rows[M]),
                    h0=rate(rows[G]),delta_hold_pp=100*(rate(rows[S])-rate(rows[M])),
                    delta_psnr=mean(u['psnr']-v['psnr'] for u,v in zip(rows[S],rows[M])))
    for label,batch in groups(peaks):
        if label.split('/')[0] not in ds.TEST:continue
        z={a:[r for j in batch if j.arm==a for r in j.read()['rows']] for a in [A3,M,G,S]}
        assert len({len(v) for v in z.values()})==1
        ids=[i for i,r in enumerate(z[S]) if r['cut']]
        allframes=summarize(z,range(len(z[S])))
        split=summarize(z,ids)
        assert abs(allframes['delta_psnr']-(tabs[label][S]['all']['psnr']-tabs[label][M]['all']['psnr']))<1e-8
        L=A=ratio=None
        if ids:
            L=mean(z[S][i]['full_db']-z[S][i]['base_db'] for i in ids)*np.log(10)/10
            A=mean(z[S][i]['full_db']-z[S][i]['hold_db'] for i in ids)*np.log(10)/10
            if A>0:ratio=L/A
        for scope in (allframes,split):
            if scope is None:continue
            margin=scope['h_IR_matched']-scope['h']-scope['b']*ratio if ratio is not None else None
            scope['delta_thm']=margin
            if margin is not None:
                scope['sign_psnr']=bool(np.sign(margin)==np.sign(scope['delta_psnr']))
                scope['sign_hold']=bool(np.sign(margin)==-np.sign(scope['delta_hold_pp']))
        cells[label]=dict(split_frames=len(ids),mean_L=L,mean_A=A,L_over_A=ratio,all=allframes,split=split)
    assert len(cells)==18
    def check(scope,field,selected):
        v=[cells[l][scope] for l in selected if cells[l][scope] and cells[l][scope]['delta_thm'] is not None]
        x=[q['delta_thm'] for q in v]
        y=[q['delta_psnr' if field=='psnr' else 'delta_hold_pp'] for q in v]
        valid=len(set(x))>1 and len(set(y))>1
        return dict(n=len(v),excluded=len(selected)-len(v),accuracy=mean(q['sign_'+field] for q in v) if v else None,
           pearson=np.corrcoef(x,y)[0,1] if valid else None,spearman=spearmanr(x,y).statistic if valid else None)
    checks={scope:{f:check(scope,f,cells) for f in ['psnr','hold']} for scope in ['all','split']}
    return dict(cells=cells,checks=checks,protocol='Primary frequencies use all slots. Split sensitivity uses identical slots selected by the S2 split indicator in all four arms. h0 uses A2_FBL, h_IR uses A3. L/A is the ratio of mean natural log MSE differences base vs full and TX hold vs full on S2 split slots. No splits or nonpositive A give null margins. Exact sign ties require equal signs. Positive margins predict higher PSNR and lower hold. Correlations use signed S2 minus matched differences. This is a descriptive test across adaptive policies.')
def report(result,st,thm,rd):
    tabs=result['groups']
    lines=['# Wireless neural evaluation R2','',f"Evaluated {len(result['runs']):,} clip-seed runs across 72 sequences and {result['frames']:,} arm-specific wireless frames. Capacity and charge checks passed on all exported frames.",
       '', '## Matched comparisons','', 'Differences are S2_PLH minus A3_Matched. Negative hold differences indicate fewer held frames. Intervals are paired hierarchical bootstrap 95% intervals. Holm correction is applied separately by family and endpoint.','']
    lines[4:4]=headline(st)
    for key,group in st['families'].items():
        s,scope=key.split('/')
        lines+=['### '+key,'','| Regime | Peak | RE S2 / matched | Δ hold pp [CI], Holm p | Δ P10 dB [CI], Holm p | Δ mean dB [CI], Holm p |',
                '|---|---:|---:|---:|---:|---:|']
        for r in group['endpoints']['psnr']:
            d=tabs[s+'/'+r]
            def cell(m):
                z=group['endpoints'][m][r]
                a,b=z['bootstrap95']
                return f"{z['delta']:+.3f} [{a:.3f}, {b:.3f}], {z['holm_p']:.4g}"
            lines.append(f"| {r} | {d[M]['peak']} | {d[S][scope]['mean_re']:.2f} / {d[M][scope]['mean_re']:.2f} | "+' | '.join(map(cell,['hold_pct','p10_psnr','psnr']))+' |')
        lines.append('')
    lines+=['## Mechanism and held-out sensitivity','',
        'Mean RGB PSNR in dB. The no-rescue arm uses progressive weights. The frozen rescue arm also changes the weights, so the adjacent comparison combines two changes.','',
        '| Xiph regime | A3 | No rescue | Frozen rescue | S2 | Held-out S2 − matched |','|---|---:|---:|---:|---:|---:|']
    for r in FADE:
        d=tabs[X+'/'+r]
        lines.append('| '+r+' | '+' | '.join(f"{d[a]['all']['psnr']:.3f}" for a in [A3,N,F,S])+f" | {d[S]['heldout_20']['psnr']-d[M]['heldout_20']['psnr']:+.3f} |")
    lines+=['','## Grant sweep','','Analytic PCHIP integration uses common log charged RE and quality support on the increasing frontier. CBR is proportional to mean charged RE at fixed geometry.','']
    for key,d in result['bd'].items():
        z=d[S+'_vs_'+A3]
        lines.append(f"- {key} S2 versus A3 gives {z['bd_psnr_db']:+.3f} dB and {z['bd_cbr_pct']:+.3f}% BD-CBR.")
    lines+=['','## Empirical Theorem 1 check','',thm['protocol'],'']
    for scope,v in thm['checks'].items():
        for endpoint,z in v.items():
            fmt=lambda x:'undefined' if x is None else f'{x:.3f}'
            lines.append(f"- {scope}, {endpoint} across {z['n']} estimable cells gives sign accuracy {fmt(z['accuracy'])}, Pearson r {fmt(z['pearson'])} and Spearman ρ {fmt(z['spearman'])}.")
    counts={k:sum(int(row['all']['sign_'+k]) for row in thm['cells'].values()) for k in ('hold','psnr')}
    lines+=['',f"The all-frame margin agreed with the direction of the hold change in {counts['hold']} of 18 cells and with mean PSNR in {counts['psnr']} of 18. The two policies choose different source rates and use different full reconstructions. The price margin omits this full reconstruction gap. The table decomposes the measured mean PSNR difference into the TX full reconstruction gap and the difference in realized delivery penalties. The latter includes reference history and can be negative.","",
            '| Cell | Split frames | L/A | Margin | Full gap dB | Delivery advantage dB | Δ RGB dB |','|---|---:|---:|---:|---:|---:|---:|']
    for key,z in thm['cells'].items():
        u=z['all']
        assert abs(u['tx_full_psnr_gap']+u['realized_delivery_advantage_db']-u['delta_psnr'])<1e-8
        lines.append(f"| {key} | {z['split_frames']} | {z['L_over_A']:.4f} | {u['delta_thm']:+.5f} | {u['tx_full_psnr_gap']:+.3f} | {u['realized_delivery_advantage_db']:+.3f} | {u['delta_psnr']:+.3f} |")
    lines+=['']+notes(tabs)
    lines+=['','## Source coding','','Equal clip means at native resolution. The source JSON contains Y, weighted I420, RGB, MS-SSIM and LPIPS curves and per-frame bit counts.','',
        '| Suite | Method | QP | bpp | Y dB | YUV dB | RGB dB | MS-SSIM | LPIPS |','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for s,curves in rd.items():
        for m,points in curves.items():
            for row in points:
                lines.append(f"| {s} | {m} | {row['qp']} | "+' | '.join(f"{row[k]:.4f}" for k in ['bpp','psnr_y','psnr_yuv611','psnr_rgb','ms_ssim','lpips'])+' |')
    lines+=['','## Reproduction','',*result['protocol'],'',
        'Run `bash launch.sh resume` from this directory to resume or reproduce the cache and regenerate all reports. Run `sha256sum -c SHA256SUMS` to verify the exports.']
    Path('summary_neural_r2.md').write_text('\n'.join(lines)+'\n')
def main():
    rd=source()
    info=json.loads((D/'matches.json').read_text())
    peaks=info['peaks']
    assert len(peaks)==31
    met,records,tabs,total=collect(peaks)
    st=stats(met,peaks)
    dump('stats_r2.json',st)
    thm=theorem(peaks,tabs)
    dump('theorem1_empirical_r2.json',thm)
    sanity=json.loads(Path('sanity_r2.json').read_text())
    protocol=['Both endpoints use Q4.12 states on the same A800, deterministic cuDNN and TF32 disabled. The local import adapter accepts physical devices 1 and 3. Each process sees one device. S2 and the oracle use the progressive checkpoint. Frozen arms use BaseMAP. All FBL arms use the width model and the corresponding R2 source table.',
              'Plan matching uses the full clip-seed cohort in each regime. Nested subgroups use those same peaks. The history includes nominal trials. Matched HD peaks may exceed the nominal PHY grid. The local budget adapter keeps 8-RE rounding and the same NR TBS function, with the frozen PPV offset clamped at its grid boundary.',
              'Mean RGB8 PSNR, frame P10, hold percentage, longest hold run, charged RE, MS-SSIM and LPIPS are computed by clip and seed then averaged. DAVIS windows start at indices 0, 1 and 4, including any emergency refresh. Feedback audit rates are NACK-to-ACK / ACK-to-NACK. Truncated one-packet intra is scored as a delivered monolithic frame.',
              'Eager and CUDA graph execution agreed on the sanity clip. Canonical and homogeneous wireless event equality on that clip was '+str(sanity['wireless_equal'])+'. All 14 frames were delivered in both modes. Packet lengths and some controller decisions differed. Mean PSNR was 24.641 dB on GPU and 24.629 dB with the canonical prior. See sanity_r2.json for both traces.']
    result=dict(protocol=protocol,groups=tabs,runs=records,bd=bd_tables(tabs),frames=total,matching=info,
           capacity_violations=0,charge_violations=0,heldout_20=ds.EXTRA)
    dump('results_neural_r2.json',result)
    report(result,st,thm,rd)
if __name__=='__main__':main()
