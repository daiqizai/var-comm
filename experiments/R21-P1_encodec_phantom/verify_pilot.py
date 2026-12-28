"""Offline audit of local R21-P1 pilot artifacts, no model or audio access."""
import csv, hashlib, json, math, statistics as st
from collections import defaultdict
from itertools import product
from pathlib import Path

def read(name):
    with open(name+'.csv',newline='') as f:
        return list(csv.DictReader(f))

def near(x,y):
    assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-11),(x,y)

def grouped(rows,key):
    z=defaultdict(list)
    for x in rows:
        z[x['source']].append(float(x[key]))
    assert all(len(v)==2 for v in z.values())
    return [st.mean(v) for v in z.values()]

summary=json.loads(Path('pilot_summary.json').read_text())
for script,record in [('run_r21_p1_pilot.py',summary),('attempt1_error.py',json.loads(Path('attempt1_error.json').read_text()))]:
    assert hashlib.sha256(Path(script).read_bytes()).hexdigest()==record['script_sha256']
charges=[json.loads(x) for x in Path('gpu_charge.jsonl').read_text().splitlines()]
assert charges==summary['charge']
assert charges[-1]['cumulative_s']<900 and all(x['wall_s']<=x['cap_s'] for x in charges)
assert [x['status'] for x in charges]==['PASS','ERROR','PASS','PASS','FAIL','COMPLETED']
assert [x['phase'] for x in charges]==['S1','S2','S1','S2','S3','DIAGNOSTIC_ONLY']
assert charges[-2]['cumulative_s']<240
for n,cap in [('S1',90),('S2',90),('S3',120),('DIAGNOSTIC_ONLY',30)]:
    assert sum(x['wall_s'] for x in charges if x['phase']==n)<=cap
s=summary['stages']
assert summary['verdict']=='KILL_STOP' and summary['stop_stage']=='S3'
assert all(s[k]=='NOT_RUN' for k in ('S4','S5','S6'))
for test in s['S1']['checks'].values():
    assert test['max_source_nrmse']<=.0001
    for v in test['prefix'].values():
        assert v['wave_prefix_max_abs']==0 and all(q for k,q in v.items() if k!='wave_prefix_max_abs')
datasets={'synth':read('pilot_per_source_synth'),'speech':read('pilot_per_speaker_speech')}
gaps=['5','9']
arms='A B C D Clean ZeroFill LinearFade Replay2Pre Replay4Pre Replay2Post Replay4Post'.split()
for ds,table in datasets.items():
    src={x['source'] for x in table}
    assert len(src)==dict(synth=64,speech=32)[ds]
    keys={(x['source'],x['gap'],x['arm']) for x in table}
    assert len(keys)==len(table) and keys==set(product(src,gaps,arms))
    refs={(x['source'],x['gap']):x['labels'] for x in table if x['arm']=='Clean'}
    for x in table:
        assert x['clean_labels']==refs[x['source'],x['gap']]
        assert (x['phase']=='DIAGNOSTIC_ONLY')==(ds=='speech' or x['arm'] not in ('Clean','A'))
        assert int(x['recovery_frame'])=={'5':48,'9':50}[x['gap']]
        if ds=='synth' and x['direction'] in ('LH','HL'):
            a,b=sorted([float(x['old_hz']),float(x['new_hz'])])
            assert 110<=a<=145 and 220<=b<=290 and math.log2(b/a)>=.85
        assert math.isfinite(float(x['L'])) and float(x['L'])>=0
controls=read('pilot_controls')
assert len(controls)==256
for x in controls+datasets['synth']+datasets['speech']:
    assert len(x['labels'])==len(x['clean_labels'])==19
    assert set(x['labels'])<=set('ONX')
    assert x['labels'].count('O')*10==int(x['raw_ms'])
    assert x['clean_labels'].count('O')*10==int(x['clean_ms'])
    assert int(x['T_ms'])==int(x['raw_ms'])-int(x['clean_ms'])
    near(x['labels'].count('N')/19,float(x['correct']))
    near(x['labels'].count('X')/19,float(x['invalid']))
for arm in ['Sham','ZeroGap']:
    vals=grouped([x for x in controls if x['arm']==arm],'T_ms')
    assert len(vals)==64 and st.median(vals)==s['S2']['median_excess_ms'][arm]<=5
for d,n in [('LH',24),('HL',24),('VU',8),('UV',8)]:
    vals=grouped([x for x in datasets['synth'] if x['arm']=='Clean' and x['direction']==d],'correct')
    assert len(vals)==n and st.mean(vals)>=.9
    near(st.mean(vals),s['S2']['clean_correct'][d])
a=[x for x in datasets['synth'] if x['arm']=='A' and x['direction'] in ('LH','HL')]
vals=grouped(a,'T_ms')
assert st.median(vals)==s['S3']['median_ms']==0 and sum(v>=20 for v in vals)==s['S3']['n_ge20']==4
for d in ('LH','HL'):
    assert st.median(grouped([x for x in a if x['direction']==d],'T_ms'))==s['S3']['by_direction'][d]
for name,ds,dirs in [('all64','synth',None),('speech32','speech',None),('pitch48','synth',['LH','HL']),('voicing16','synth',['VU','UV'])]:
    for arm in arms:
        table=[x for x in datasets[ds] if x['arm']==arm and (not dirs or x['direction'] in dirs)]
        result=summary['DIAGNOSTIC_ONLY'][name]['arms'][arm]
        for key,agg,metric in [('L',st.mean,'mean_L'),('T_ms',st.mean,'mean_T_ms'),('T_ms',st.median,'median_T_ms'),('raw_ms',st.median,'median_raw_ms'),('invalid',st.mean,'invalid')]:
            near(agg(grouped(table,key)),result[metric])
curves=read('decay_curve')
assert len(curves)==660
idx={(x['dataset'],x['gap'],x['arm'],int(x['k'])):x for x in curves}
split=[]
for ds,g in product(datasets,gaps):
    for arm in arms:
        slices=[idx[ds,g,arm,k] for k in range(15)]
        data=[x for x in datasets[ds] if x['gap']==g and x['arm']==arm]
        assert sum(int(x['windows_per_source']) for x in slices)==19
        for src,dest in [('L','L_contribution'),('raw_ms','raw_ms'),('T_ms','T_ms')]:
            near(st.mean(float(x[src]) for x in data),sum(float(x[dest]) for x in slices))
    for k in range(15):
        out=dict(dataset=ds,gap=g,k=k,interval='first_7' if k<7 else 'last_8')
        for key in ['L_k','L_contribution','T_ms']:
            a,d=[float(idx[ds,g,n,k][key]) for n in 'AD']
            out.update({key+'_A':a,key+'_A_minus_D':a-d,key+'_D_residual':d})
        split.append(out)
with open('diagnostic_frame_split.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(split[0]))
    w.writeheader()
    w.writerows(split)
print('Verified the charge log, script identities, gates, all 2,112 paired-arm rows, 256 controls and 660 decay rows.')
