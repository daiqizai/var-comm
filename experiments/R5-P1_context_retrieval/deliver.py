"""Summarize sealed dev artifacts. No dataset access or model fitting."""
import run
import json
from pathlib import Path
import csv
import platform
import sys
import itertools
from experiment import write_csv, BLIND, SOURCES, SPEC
import numpy as np
import PIL
import pyarrow


def load(name):
    return json.loads(Path(name).read_text())


def typed(v):
    if v in ('True','False'):
        return v=='True'
    try:
        return float(v) if '.' in v or 'e-' in v else int(v)
    except ValueError:
        return v


def read(name):
    with open(name+'.csv') as f:
        return [{k:typed(v) for k,v in row.items()} for row in csv.DictReader(f)]


def lo(row,metric=''):
    return min(row[k+'_'+metric+'lo'] for k in ('crop','block','city') if row[k+'_'+metric+'lo']!='')


def endpoints(v):
    return v['r'] in (.9,.1) and v['method']==preferred(v['r'])


def preferred(r):
    return 'Adaptive-1bit-'+('Row' if r>.5 else 'Col')+'-raw'


def cost_table(g):
    out=[]
    for base in g:
        if base['method']!=BLIND:
            continue
        info={k:base[k] for k in ('dataset','n','spatial','r')}
        n=base['n']
        lookup={(v['method'],v['flip']):v for v in g if v['vs']==BLIND and
                all(v[k]==val for k,val in info.items())}
        for price in (1,2):
            for deadline in (1.5,3.):
                blind_ms=1+(2*n+1)/1000
                adaptive_ms=2+(2*n+2-price)/1000
                late=lookup['Missing',0]['success']
                blind=base['success'] if blind_ms<=deadline else late
                method=preferred(base['r']).replace('raw','reverse2' if price==2 else 'raw')
                for noise in (0.,.03):
                    result=lookup[method,noise]
                    adaptive=result['success'] if adaptive_ms<=deadline else late
                    ack=lookup['Shared-ACK',0]['success']
                    assert np.isclose(ack,1)
                    extra=lookup["Shared-ACK-plus-bit",noise]["success"]
                    assert np.isclose(extra,ack)
                    out.append(dict(**info,flip=noise,deadline_ms=deadline,feedback_energy=price,
                                    camera_tx=4*n,camera_rx=2*n,headers=0,blind_forward=2*n+1,
                                    blind_reverse=0,adaptive_forward=2*n+1-price,adaptive_reverse=1,
                                    energy_each_including_camera=6*n+1,blind_ms=blind_ms,adaptive_ms=adaptive_ms,
                                    blind=blind,adaptive=adaptive,decoupled_gain_pp=100*(adaptive-blind),
                                    shared_forward=2*n,shared_ms=1+2*n/1000,shared_no_bit_energy=6*n,
                                    shared_extra_energy=6*n+price,shared_no_bit=ack,shared_with_bit=extra,
                                    incremental_shared_pp=100*(extra-ack)))
    return out


def interval(v,prefix):
    if v[prefix+'_lo']=='':
        return '—'
    return f"[{v[prefix+'_lo']:.2f}, {v[prefix+'_hi']:.2f}]"


def fmt(v):
    if isinstance(v,float):
        return f'{v:.3f}' if abs(v)>.0005 else '0.000'
    return str(v)


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header.split())+' |','|'+'---|'*len(header.split())]+
                     ['| '+' | '.join(fmt(v) for v in row)+' |' for row in rows])


def limits(rows,field):
    a=[v[field] for v in rows]
    return [min(a),max(a)]


def summarize():
    sanity=load('sanity_check.json')
    assert sanity['source']=={s:run.digest(s) for s in SOURCES}
    assert sanity['protocol']==run.digest('protocol.json') and load('verification.json')['status']=='PASS'
    g=read('geometry_sweep')
    comp=read('complexity_strat')
    desc=read('descriptors')
    analytical=read('analytical_table')
    assert len(analytical)==5 and len(read('finite_curves'))==45
    costs=cost_table(g)
    write_csv('practicality.csv',costs)
    contrasts=[v for v in g if endpoints(v) and v['spatial']=='preserved' and v['flip']==.03]
    empirical=[v for v in contrasts if v['vs'].startswith('Blind-')]
    primary=[v for v in empirical if v['vs']==BLIND]
    fitted=[v for v in contrasts if v['vs']=='Fitted-converse']
    interaction=[v for v in comp if v['spatial']=='preserved' and v['flip']==.03]
    hist=[v for v in interaction if v['stratum']=='historical']
    length=[v for v in interaction if v['stratum']=='length']
    masks=[v for v in interaction if v['stratum']=='mask']
    reverse=[v for v in g if endpoints(v) and v['vs'].startswith('Adaptive-')]
    assert len(empirical)==72 and len(primary)==len(fitted)==len(hist)==len(masks)==len(length)==12
    assert len(reverse)==48
    charged=[v for v in costs if v['spatial']=='preserved' and v['flip']==.03 and v['r'] in (.9,.1)]
    assert len(charged)==48
    def pass2(rows):
        return all(v['gap_pp']>=10 and lo(v)>=5 for v in rows)
    a=sanity['analytical']
    unrestricted=min(100*(v['success']-v['empirical_blind_upper']) for v in primary)
    tests=[a['blind_upper']<=.450121 and a['gap_pp']>=42.2879,
           pass2(empirical) and pass2(fitted) and unrestricted>=10,
           all(v['interaction_pp']>=8 and lo(v,'interaction_')>0 for v in hist+length),
           all(v['gap_pp']>=8 for v in reverse),
           all(v['decoupled_gain_pp']>0 and v['incremental_shared_pp']>0 for v in charged)]
    gates={f'P1-G{i+1}':'PASS' if b else 'FAIL' for i,b in enumerate(tests)}
    outcome=dict(mode='dev',decision='STOP' if not all(tests) else 'ADVANCE',gates=gates,
                 analytical=a,metadata=load('run_metadata.json'),sanity=sanity['status'],
                 verification=load('verification.json'),protocol=SPEC,descriptors=desc,
                 G2=dict(executable_threshold_pass=pass2(empirical),fitted_threshold_pass=pass2(fitted),
                         worst_executable_pp=min(v['gap_pp'] for v in empirical),
                         worst_executable_lower_pp=min(map(lo,empirical)),
                         worst_fitted_pp=min(v['gap_pp'] for v in fitted),worst_fitted_lower_pp=min(map(lo,fitted)),
                         empirical_ceiling=1.0,unrestricted_population_certified=False,
                         primary=primary),
                 G3={k:limits(rows,'interaction_pp') for k,rows in zip(('historical','length','mask'),(hist,length,masks))},
                 G4={s:limits([v for v in reverse if v['spatial']==s],'gap_pp') for s in ('preserved','shuffled')},
                 G5=dict(incremental_shared_pp=limits(costs,'incremental_shared_pp'),
                         decoupled_gain_pp={f'{d}ms_price{p}':limits(
                            [v for v in charged if v['deadline_ms']==d and v['feedback_energy']==p],'decoupled_gain_pp')
                            for d,p in itertools.product((1.5,3.),(1,2))}))
    run.save('summary.json',outcome)
    print(gates,outcome['G3'],outcome['G4'],outcome['G5'])
    return outcome,analytical,primary,hist,desc,reverse,g


def render(out,analytical,primary,hist,desc,reverse,g):
    gates=out['gates']
    a=out['analytical']
    b=out['G2']
    c=out['G3']
    d=out['G4']
    e=out['G5']['decoupled_gain_pp']
    geo=out['metadata']['geometry']
    le=geo['levir']
    oscd=geo['oscd']
    def span(v):
        return f'{v[0]:.2f} to {v[1]:.2f}'
    def lookup(v,name,noise=0.):
        return next(u for u in g if u['method']==name and u['vs']==BLIND and u['flip']==noise and
                    all(v[k]==u[k] for k in ('dataset','n','r','spatial')))
    numerical=table('p h S₃ Review-cap Stronger-cap Universal-LB Overlap-LB Row-LB',
        [[v['p'],f"{v['h']:.6f}",f"{v['S3']:.12f}",f"{v['review_upper']:.9f}",f"{v['blind_upper']:.9f}",
          f"{v['universal_lower']:.7g}",f"{v['noisy_overlap_lower']:.7g}",'.873'] for v in analytical])
    perf=table('Dev n r Adaptive% Joint% Δ-pp Crop-95% Parent/city-95% Fitted-cap%',
        [[v['dataset'],v['n'],v['r'],100*v['success'],100*lookup(v,BLIND)['success'],v['gap_pp'],
          interval(v,'crop'),interval(v,'city' if v['dataset']=='oscd' else 'block'),
          100*v['fitted_blind_upper']] for v in primary])
    strata=table('Dev n r Low-length High-length Low-Δ High-Δ Interaction Parent/city-95%',
        [[v['dataset'],v['n'],v['r'],v['low_length'],v['high_length'],v['low_gap_pp'],v['high_gap_pp'],
          v['interaction_pp'],interval(v,'city_interaction' if v['dataset']=='oscd' else 'block_interaction')] for v in hist])
    features=table('Dev n XOR-rate Bits/bit Mask-fraction Corr(XOR,mask) Corr(length,mask) Corr(roughness,length)',
        [[v[k] for k in ('dataset','n','difference','length','mask','corr_change_mask','corr_length_mask',
                          'corr_historical_length')] for v in desc if v['spatial']=='preserved'])
    comparison=table('Dev n Raw-clean Raw-noisy Compressed-noisy Overlap-noisy Blind Blind-F1/IoU Raw-noisy-F1/IoU ACK-F1/IoU',
        [[v['dataset'],v['n'],lookup(v,v['method'])['success'],v['success'],
          lookup(v,'Adaptive-1bit-Row-compressed',.03)['success'],lookup(v,'Adaptive-1bit-3Region-Overlap',.03)['success'],
          lookup(v,BLIND)['success']]+[f"{u['F1']:.4f}/{u['IoU']:.4f}" for u in (lookup(v,BLIND),v,lookup(v,'Shared-ACK'))]
          for v in primary if v['r']==.9])
    orient=table('Dev n r Preserved-pp Shuffled-pp Difference-pp',
        [[v['dataset'],v['n'],v['r'],v['gap_pp'],u['gap_pp'],v['gap_pp']-u['gap_pp']]
        for v in reverse for u in reverse if v['spatial']=='preserved' and u['spatial']=='shuffled'
        and v['flip']==u['flip']==.03 and all(v[k]==u[k] for k in ('dataset','n','r'))])
    return f"""# R5-P1 · Channel-conditioned visual context retrieval

**DEV ONLY · STOP.** A noisy bit bought about 42 percentage points of exact pair recovery against the tested blind codes. The advantage barely moved with historical complexity. Exchanging rows and columns produced almost the same reversal after spatial shuffling. An archive that already knows the delivered pair needs no new feedback. These results do not support learned retrieval or confirmation.

## Decisions

| Gate | Result | Evidence and criterion |
|---|---|---|
| P1-G1 · analytical | {gates['P1-G1']} | {100*a['blind_upper']:.7f}% ≤ 45.0121%, achievable ≥ 87.3000%, gap ≥ {a['gap_pp']:.6f} pp. All three strict regimes proved below. |
| P1-G2 · real-data advantage | {gates['P1-G2']} | **Executable threshold PASS** across both datasets, both endpoints and all sizes. Worst gap {b['worst_executable_pp']:.2f} pp ≥ 10 and worst lower limit {b['worst_executable_lower_pp']:.2f} pp ≥ 5 across six blind comparisons. Full strongest-encoder claim unverified. The unsmoothed distribution permits 100% and a fitted law cannot certify deployment. |
| P1-G3 · entropy interaction | {gates['P1-G3']} | Need ≥ 8 pp and lower 95% limit > 0. Historical interaction {span(c['historical'])} pp. Realized length interaction {span(c['length'])} pp. |
| P1-G4 · reversal | {gates['P1-G4']} | Both directions ≥ 8 pp, including clean and noisy feedback. Preserved {span(d['preserved'])} pp, shuffled {span(d['shuffled'])} pp. |
| P1-G5 · practicality | {gates['P1-G5']} | At 3 ms with double reverse energy the decoupled gain is {span(e['3.0ms_price2'])} pp. At 1.5 ms feedback misses the deadline. ACK visibility removes all incremental value, 0.000 pp. |

The G2 numerical test is reported separately from the stronger universal interpretation in the frozen protocol. FAIL here means the full claim is uncertified. No measured joint code came close to closing the gap. G3 and the shared-network kill condition independently stop advancement.

## Exact finite-block calculation

At n = 64, p = .30 and r = .90, S(192,129,.30) = {a['S']:.15f}. The review bound is .45 + .70 S = {a['blind_upper']:.15f}. The one-bit row code gives .90 × .97 = .873. The certified difference is {a['gap_pp']:.9f} pp. Bounds below are probabilities. The review column truncates at one. The stronger column also uses four-region intersections. LB denotes an achievable lower bound under 3% crossover.

{numerical}

See `analytical_table.csv` for unclipped numbers and `finite_curves.csv` for 45 points from n = 8 to 2048. The limits need not describe n = 64 accurately. For instance at p = .15 the overlap lower bound is below raw specialization.

{Path('theory.md').read_text()}

## Dev measurements

### Source checks

All 1,024 LEVIR crops belong to 64 separate 16-row blocks. Embedded names verify one parent and each suffix 0–15 exactly once per block across both dates and label. Sorting suffixes numerically matters. Mean absolute historical border mismatch was {le['column_major_border']:.2f} in column-major order, {le['row_major_border']:.2f} in row-major order and {le['next_parent_border']:.2f} against the next parent. Consecutive crop mean-luminance gaps were {le['within_intensity_gap']:.2f} within blocks vs {le['across_intensity_gap']:.2f} across boundaries. OSCD contributed {oscd['tiles']} complete tiles from all 14 cities covering {100*oscd['covered_fraction']:.2f}% of their pixels. Right and bottom remainders were excluded. Full-city densities are in `run_metadata.json`.

{features}

Values are pooled over held-out units. Correlations are Pearson coefficients. LEVIR shows modest positive semantic association. On OSCD the correlations with change labels are weak and negative. Even exact recovery of this luminance descriptor has limited semantic value.

### Exact recovery at 3% feedback crossover

Preserved images, raw Row at r = .9 and raw Col at r = .1. Joint denotes the inner-selected blind code. All intervals are paired 95% percentile intervals on the difference in percentage points. The fitted cap is model-dependent.

{perf}

The smallest gap against the fitted upper bound was {b['worst_fitted_pp']:.2f} pp with a minimum lower limit of {b['worst_fitted_lower_pp']:.2f} pp. These intervals resample observed units conditional on fitted models. They do not quantify model misspecification. The exact train-law optimizer and the projected-MAP challenger are broken out separately in `geometry_sweep.csv`.

### Which gains depend on complexity?

The low and high columns show measured predictive lengths and recovery gains for the **historical** split. Interaction = high gain minus low gain, in pp.

{strata}

With mask-density strata the interaction ranged from {span(c['mask'])} pp. Mask and realized length are diagnostics available after observation. At LEVIR n = 64 the noisy gain is essentially the constant .873 − .45, so some paired intervals collapse to a point.

### Geometry, paired with the same shuffled scenes

Each entry is preferred minus opposite raw orientation, noisy feedback, in pp. Reversal persists after permutation. This is largely the consequence of the demand weights. It gives little evidence for a useful interaction with directional correlation.

{orient}

### Actual codes and pixel utility

Preserved, r = .9. Recovery entries are probabilities. F1 and IoU are micro scores on surviving pixels. Missing archive predicts no changes and gives zero for both metrics. ACK uses the actual pair.

{comparison}

The overlap theorem does not guarantee high finite-length performance for the implemented byte codes. Compression can lose many exact matches. False positives from luminance differences dominate the pixel metric. OSCD measures annotated scene change, with no separate building-only class supplied.

### Resources and architecture

At one energy unit per bit, 3% feedback crossover and a 3 ms deadline, decoupled gains ranged from {span(e['3.0ms_price1'])} pp. At 1.5 ms they were {span(e['1.5ms_price1'])} pp. With reverse energy doubled, the corresponding ranges were {span(e['3.0ms_price2'])} and {span(e['1.5ms_price2'])} pp. These are scenario calculations, not hardware measurements. Shared metadata identifies the surviving pair, so a 2n-bit raw reply succeeds with probability one whether the extra bit is present or absent. The additional feedback can be ignored even if corrupted.

{Path('methods.md').read_text()}"""


def seal():
    results=['sanity_check.json','summary.json','REPORT.md','dev.log','verification.json',
             'run_metadata.json','sanity_access.json','dev_access.json','verify_access.json']
    results+=[k+'.csv' for k in ('analytical_table','finite_curves','levir_per_unit','oscd_per_unit',
                  'codes','folds','geometry_sweep','complexity_strat','practicality','descriptors')]
    receipt=load('sanity_check.json')
    history=[str(p) for version in ("v1","v2") for p in Path("history",version).iterdir()]
    code=SOURCES+['verify.py','deliver.py','protocol.json','theory.md','methods.md']
    lock=dict(mode='dev',cuda_visible_devices=run.os.environ['CUDA_VISIBLE_DEVICES'],
              executable=sys.executable,python=platform.python_version(),numpy=np.__version__,
              pyarrow=pyarrow.__version__,pillow=PIL.__version__,
              inputs={v[0]:receipt[k]['sha256'] for k,v in run.DEV.items()},
              code={s:run.digest(s) for s in code},results={s:run.digest(s) for s in results},
              history={s:run.digest(s) for s in sorted(history)})
    sources=sorted(path for path in history+results if path.endswith("access.json") and path!="history/v2/audit_access.json")
    logs={s:load(s) for s in sources}
    logs["history/v2/deliver"]=load("history/v2/audit_access.json")["events"]["deliver"]
    for key in ("inputs","code","results","history"):
        assert all(run.digest(s)==h for s,h in lock[key].items())
    with open('audit_access.json','wb') as audit,open('dev_lock.json','w') as frozen:
        logs['deliver']=run.events
        accesses=[ev[1] for events in logs.values() for ev in events if len(ev)>1 and ev[1].endswith('.parquet')]
        assert set(accesses)==run.allowed
        assert not any('_confirm_locked' in str(ev).lower() for events in logs.values() for ev in events)
        raw=(json.dumps(dict(mode='dev',parquet_paths=sorted(set(accesses)),events=logs),indent=2)+'\n').encode()
        audit.write(raw)
        lock['results']['audit_access.json']=run.hashlib.sha256(raw).hexdigest()
        json.dump(lock,frozen,indent=2,sort_keys=True)
        frozen.write('\n')


if __name__=='__main__':
    Path('REPORT.md').write_text(render(*summarize()))
    seal()
