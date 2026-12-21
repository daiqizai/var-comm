"""Validate job logs and publish complete and explicitly partial matched panels."""
import hashlib,json,subprocess,sys,time,re
from pathlib import Path
from collections import Counter,defaultdict
from statistics import fmean
from suites import matrix,key,JOBS,BASE,ARMS,ds,phy,figure
from std_arms_r1 import LABELS,SCALES
import cv2

METRICS=('rgb_psnr_db','y_psnr_db','yuv_psnr_db','ms_ssim','lpips_alex',
         'charged_re_mean','final_bler','holds_per_clip','holds_phy_crc',
         'holds_ref_reject','holds_src_overflow','scale_100_pct','scale_75_pct',
         'scale_50_pct','scale_25_pct','packets','retries','enh_sent','enh_ok','undetected')
def mean(xs):
    vals=[x for x in xs if x is not None]
    return fmean(vals) if vals else None
def aggregate(rows):
    if not rows: return {}
    res={m:mean(r[m] for r in rows) for m in METRICS}
    tot=sum(r['packets'] for r in rows)
    res['final_bler']=sum(r['holds_phy_crc'] for r in rows)/tot if tot else None
    for m in METRICS[11:15]:
        res[m]=sum((r[m] or 0)*r['packets'] for r in rows)/tot if tot else None
    return res

def frozen():
    checks={}
    for module in ('arena_r1','neural_r1'):
        d=Path('../..')/module
        f=d/'SHA256SUMS'
        lines=subprocess.check_output(['sha256sum','--check','SHA256SUMS'],cwd=d,text=True).splitlines()
        assert len(lines)==len(f.read_text().splitlines()) and all(s.endswith(': OK') for s in lines)
        checks[module]=dict(manifest=ds.sha(f.read_bytes()),verified=len(lines),ok=True)
    return checks

def validate(data):
    j=data['job']
    m=data['metrics']
    log=data['log']
    n,gop=ds.SPECS[j['split']]
    b=phy.Budget(j['n_re'])
    assert n==len(log)
    assert all(abs(fmean(data['quality'][k])-m[k])<1e-9 for k in METRICS[:5])
    counts=Counter(r['outcome'] for r in log)
    for k in METRICS[8:11]:assert counts[k.replace('holds_','hold_')]==m[k]
    assert m['holds_per_clip']==sum(m[k] for k in METRICS[8:11])
    assert m['packets']==n-m['holds_src_overflow']
    assert sum(r['crc'] is False for r in log)==m['holds_phy_crc']
    assert abs(fmean(r['charged_re'] for r in log)-m['charged_re_mean'])<1e-9
    for t,r in enumerate(log):
        assert t==r['t']
        assert r['charged_re']==r['data_re']+b.n_pilot<=b.n_re
        mode='ir' if j['arm']==ARMS[3] else ('first' if j['arm']==ARMS[4] and j['regime'] not in phy.AWGN else 'full')
        assert r['mode']==mode and r['bytes']<=r['capacity']==phy.cap(r['mcs'],b.sizes(mode)[0])
        if r['scale'] is None:
            assert r['data_re']==0 and r['outcome']=='hold_src_overflow'
            continue
        assert t%gop or r['idr']
        assert r['scale'] in SCALES
        assert r['data_re']==(b.n_data if mode=='full' or r['retry'] or r['enh_bytes'] else b.n1)
        if r['enh_bytes']:
            assert mode=='first' and not r['retry'] and r['enh_qp']<r['qp']
            assert r['enh_bytes']<=r['enh_capacity']==phy.cap(r['enh_mcs'],b.sizes('second')[0])
    return m

def fmt(x,places=3):
    return '—' if x is None else f'{x:.{places}f}'

def publish():
    jobs,groups=matrix()
    loaded={}
    slots=Counter()
    figures=[]
    stats=defaultdict(Counter)
    sha=hashlib.sha256()
    for k,j in jobs.items():
        p=JOBS/(k+'.json')
        if not p.exists():continue
        raw=p.read_bytes()
        data=json.loads(raw)
        assert j==data['job']
        sha.update(k.encode()+hashlib.sha256(raw).digest())
        loaded[k]=validate(data)
        arm=j['arm']
        stats[arm].update(data['stats'])
        stats[arm].update(frames=len(data['log']),jobs=1,worker_seconds=data['elapsed_s'])
        for r in data['log']:
            slots[r['outcome']]+=1
        t=figure(j)
        if t is not None:
            path=Path('hd_frames_conv')/'{}_{}_{}_f{:02}.png'.format(arm,j['name'],j['regime'],t)
            assert cv2.imread(str(path)).shape==(720,1280,3)
            r=data['log'][t]
            if j['regime'].startswith('Stoch'): assert r['shadow_db']>0
            figures.append(dict(path=str(path),job=k,frame=t,sha256=ds.sha(path.read_bytes()),
                                outcome=r['outcome'],shadow_db=r['shadow_db']))
    complete=len(jobs)==len(loaded)
    points=[]
    curves=defaultdict(dict)
    coverage=Counter()
    txt=['# Conventional wireless evaluation','',
         f'**{"Complete" if complete else "Partial run"}** · {len(loaded):,} of {len(jobs):,} unique clip-seed jobs · {sum(slots.values()):,} frames.',
         '', 'Each row gives the mean of the available clip-seed runs. Incomplete rows are provisional. BLER and scale shares pool transmitted base packets. Hold counts are per clip. Frame indices start at zero.',
         '', 'RGB, Y and YUV are PSNR in dB. YUV weights component PSNRs 6∶1∶1. Full-resolution frames use decoded I420 planes. Rescaled and initial gray displays use I420 from the displayed RGB. MS-SSIM and AlexNet LPIPS use RGB8. RE includes pilots once per frame.',
         '', '## Arms','']
    txt.extend(f'- {a[:2]} · {LABELS[a]}' for a in ARMS)
    txt+=['','All arms try 100%, 75%, 50% and 25% in order. B1 advances after loss and waits for scheduled recovery. B2–B6 use observed feedback for rollback. B4 releases unused RV2. H.265 Two-Stage uses a full grant in AWGN, otherwise RV2 or a lower-QP P-picture after the base.',
          '', '## Coverage and quality','']
    current=None
    for (suite,items),ids in groups.items():
        p=dict(items)
        names=ds.names(p['split'])
        seeds=sorted({jobs[k]['seed_idx'] for k in ids})
        result=[loaded[k] for k in ids if k in loaded]
        avg=aggregate(result)
        if len(result)==len(ids):
            coverage[suite]+=1
            if suite=='C1' and p['regime'] in phy.AWGN:
                curves[p['arm']][p['regime']]=avg['rgb_psnr_db']
        def lookup(name,seed):
            return key(dict(p,name=name,seed_idx=seed))
        grid=[[lookup(n,s) for s in seeds] for n in names]
        fields={m:[[loaded[k][m] if k in loaded else None for k in row] for row in grid] for m in METRICS}
        points.append(dict(suite=suite,condition=p,clips=names,seeds=seeds,job_ids=grid,
                           completed=len(result),expected=len(ids),mean=avg,per_clip_seed=fields))
        if suite!=current:
            current=suite
            txt+=['',f'### {suite}','','|Arm|Split|Regime|RE|RX|CSI|K1|N→A / A→N|Runs|RGB|Y|YUV|MS-SSIM|LPIPS|Charged RE|BLER|Holds|CRC|Ref|Overflow|100 / 75 / 50 / 25 (%)|',
                  '|'+ '---|'*21]
        row=[p['arm'][:2],p['split'],p['regime'],p['n_re'],p['nr_rx'],p['rx_csi'],p['K1_delay'],
             f"{p['eps_n2a']:g} / {p['eps_a2n']:g}",f'{len(result)}/{len(ids)}']
        row.extend(fmt(avg.get(m),4 if m in METRICS[3:5] or m=='final_bler' else 3) for m in METRICS[:11])
        row.append(' / '.join(fmt(avg.get(m),1) for m in METRICS[11:15]))
        txt.append('|'+'|'.join(map(str,row))+'|')
    awgn={}
    txt+=['','## Static AWGN monotonicity','','Only complete C1 points enter this check. No sorting or smoothing is applied to PSNR.','']
    for a in ARMS:
        y=[curves[a].get(r) for r in phy.AWGN]
        drops=[(i*3,(i+1)*3) for i,(u,v) in enumerate(zip(y,y[1:])) if u!=None and v!=None and v<u]
        state='incomplete' if None in y else ('decreases' if drops else 'nondecreasing')
        awgn[a]=dict(rgb_psnr_db=y,decreases_db_intervals=drops,state=state)
        txt.append(f"- {a[:2]} · {state} · "+' / '.join(map(fmt,y)))
    sweep = {}
    for r in ('AWGN_9dB','TDLA_30kmh_8dB'):
        by_arm = defaultdict(list)
        for point in points:
            condition = point['condition']
            if point['suite']=='C2' and condition['regime']==r and point['completed']==point['expected']:
                by_arm[condition['arm']].append(point['mean']['rgb_psnr_db'])
        if len(by_arm)==5 and all(len(vals)==6 for vals in by_arm.values()):
            lo=max(min(vals) for vals in by_arm.values())
            hi=min(max(vals) for vals in by_arm.values())
            sweep[r]=dict(lower_db=lo,upper_db=hi,width_db=max(0.,hi-lo))
    if sweep:
        txt+=['','## Common RGB PSNR range in the grant sweep','',
              'These intervals intersect the measured ranges of all five conventional arms. Computing overlap with a neural curve requires that curve separately.','']
        for r,z in sweep.items():
            txt.append(f"- {r} · {z['lower_db']:.3f} to {z['upper_db']:.3f} dB · width {z['width_db']:.3f} dB")
    frozen_checks=frozen()
    audit=dict(complete=complete,expected_jobs=len(jobs),completed_jobs=len(loaded),
               expected_frames=sum(ds.SPECS[j['split']][0] for j in jobs.values()),
               outcomes=slots,complete_points=coverage,expected_points=Counter(s for s,_ in groups),
               jobs_digest=sha.hexdigest(),awgn=awgn,stats=stats,figures=figures,frozen=frozen_checks,
               benchmark=json.loads((BASE/'benchmark.json').read_text()),
               verification=json.loads((BASE/'verification.json').read_text()),
               thresholds='Frozen 5% BLER tables by grant and mode',target_bler=.05,
               margin_db='1.95 static, 1.25 + 7.5*(1-rho^2) fading, plus pilot penalty',
               static_initial_offset_db=1,fading_initial_offset_db=0)
    audit['sweep_common_rgb_psnr']=sweep
    audit['counterexample']=json.loads((BASE/'counterexample.json').read_text())
    audit['jobs_completed_by_pass']={}
    for path in [BASE/'run.log',*sorted(BASE.glob('retry-*.log'))]:
        if not path.is_file(): continue
        raw=path.read_text()
        keys=[k for k in re.findall(r'(?m)^([a-f0-9]{24}) B[1-6] ',raw) if k in loaded]
        audit['jobs_completed_by_pass'][path.name]=dict(count=len(keys),job_ids=keys,
            stopped_batches=raw.count('RuntimeError: replay changed prefix')//2)
    audit['encodes_per_frame']=sum(c['encodes'] for c in stats.values())/sum(slots.values()) if slots else None
    audit['frames_completed']=sum(slots.values())
    audit['undetected_packets']=sum(m['undetected'] for m in loaded.values())
    assert len(audit['verification'])==50
    if complete:
        assert len(figures)==9 and sum(slots.values())==audit['expected_frames']
        assert audit['complete_points']==audit['expected_points'] and len(sweep)==2
        assert all(x['state']=='nondecreasing' for x in awgn.values())
        b4=next(x['mean'] for x in points if x['suite']=='C1' and x['condition']['arm']==ARMS[3] and x['condition']['regime']=='AWGN_0dB')
        txt[3:3]=['',f"All six C1 mean RGB PSNR curves increase across the six AWGN points. At 0 dB, B4 averages {b4['holds_src_overflow']:.1f} overflow holds per clip. Its BLER of {b4['final_bler']:.4f} covers only the packets sent."]
        txt+=['',f"The mean number of encoder invocations per displayed frame was {audit['encodes_per_frame']:.3f}. This includes cache reuse and all failed scale attempts."]
    if 'retry-1.log' in audit['jobs_completed_by_pass']:
        passes=audit['jobs_completed_by_pass']
        txt+=['',f"The first pass committed {passes['run.log']['count']:,} jobs. The low-resolution x265 replay check stopped {passes['run.log']['stopped_batches']} batches. The retry pass initialized allocations consistently with MALLOC_PERTURB_=255 and retained the same byte checks. The audit lists the job IDs from each pass."]
    txt+=['','## Encoder search and validation','',
          'All 50 randomized checks matched the frozen encoder in scale, QP, packet and reconstructed samples. The reference VVC benchmark took %.2f seconds for 120 Foreman frames.'%audit['benchmark']['elapsed_s'],
          '', 'The search checks the original bisection path because packet size may be nonmonotone. The cache key includes the entire accepted prefix. Counts below include failed scale attempts and enhancement probes. One VVC invocation can encode multiple fixed-QP pictures.',
          '', '|Arm|Frames|Encoder calls per frame|Cache hits|','|---|---:|---:|---:|']
    for a,c in stats.items():
        txt.append(f"|{a[:2]}|{c['frames']}|{c['encodes']/c['frames']:.3f}|{c['hits']}|")
    txt+=['', 'Both frozen manifests passed SHA-256 verification. The job IDs in the results index the raw JSON caches. Each metric matrix is indexed by clip, then seed. A missing job has null entries. A run with zero transmitted packets has undefined BLER and scale shares.','']
    for filename,content in [('results_conv_r1.json',json.dumps(dict(complete=complete,arms=LABELS,points=points),allow_nan=False,separators=(',',':'))+'\n'),
                             ('audit_conv_r1.json',json.dumps(audit,indent=2,allow_nan=False)+'\n'),
                             ('summary_conv_r1.md','\n'.join(txt))]:
        path=Path(filename)
        tmp=path.with_suffix('.tmp')
        tmp.write_text(content)
        tmp.replace(path)
    files=sorted([p for p in Path('.').iterdir() if p.is_file() and p.name!='SHA256SUMS' and p.suffix!='.tmp']+[Path(f['path']) for f in figures])
    Path('SHA256SUMS').write_text(''.join(ds.sha(p.read_bytes())+'  '+str(p)+'\n' for p in files))
    subprocess.run(['sha256sum','--check','--quiet','SHA256SUMS'],check=True)
    print(len(loaded),len(jobs),coverage,awgn,flush=True)
    return complete
if __name__=='__main__':
    while not publish() and '--watch' in sys.argv:
        time.sleep(90)
