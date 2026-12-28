"""Offline consistency checks for the added results. Only standard-library Python is needed."""
import csv,sys,subprocess,math,tempfile
from pathlib import Path
base=Path(__file__).resolve().parent
def read(path):
    with path.open() as f:return list(csv.DictReader(f))
def eq(x,y):assert abs(float(x)-float(y))<1.e-7,(x,y)
def packet():
    root=base/'tables'
    keys=['source','target','mode','deadline']
    get=lambda name:read(root/(name+'.csv'))
    key=lambda entry:tuple(entry[z] for z in keys)
    data={key(r):r for r in get('summary')}
    assert len(data)==90
    units=get('people');trials=get('trials')
    fields=['eligible','records','miss','switch_miss','pair_miss','match','veto','truth','vs_pair','failed_declaration']
    for k,r in data.items():
        ps=[x for x in units if key(x)==k];ls=[x for x in trials if key(x)==k]
        assert len(ps)==int(r['people']) and len(ls)==10
        n=sum(int(x['n']) for x in ps);assert n==int(r['ticks'])
        for z in fields:
            eq(r[z],sum(float(x[z]) for x in ps)/n)
            eq(r[z],sum(float(x[z]) for x in ls)/10)
        eq(float(r['switch_miss'])-float(r['miss']),r['match'])
        if k[1]=='original':
            s=data[(k[0],'no_veto',*k[2:])]
            eq(r['veto'],s['failed_declaration'])
            eq(float(r['records'])+float(r['veto']),s['records'])
    labels=['literal','switch','trees','logit','rank_logit','rank_trees']
    people=get('selector')
    for r in get('oracle'):
        n,t,k=[r[x] for x in ['source','target','deadline']]
        ps=[x for x in people if (x['source'],x['target'],x['deadline'])==(n,t,k)]
        for x in ps:
            eq(x['best'],min(float(x[k]) for k in labels))
            eq(x['best'],x[x['choice']])
            eq(x['best'],int(x['oracle'])-int(x['joint']))
        for j in ('same','switch','joint','oracle','best','declared'):
            eq(r[j],float(r['rate'])*sum(int(x[j]) for x in ps)/sum(int(x['n']) for x in ps))
        s=data[n,t,'fixed',k]
        eq(s['miss'],r['joint']);eq(s['match'],r['switch'])
        eq(s['failed_declaration'],r['declared'])
        if t=='no_veto' and k=='1':
            assert float(s['vs_pair_lo'])<=0<=float(s['vs_pair_hi'])
            assert float(s['pair_miss'])<float(s['miss'])
            assert float(r['best_lo'])>0 and int(r['best_wins'])==len(ps)
    audit=get('audits')
    assert len(audit)==72
    assert sum(int(x['windows']) for x in audit)==2914560
    for row in audit:
        assert sum(int(row[z]) for z in ('records','literal','alt'))==int(row['windows'])==int(row['wrong_echo_rejected'])
        assert all(int(row[z])==0 for z in ('incorrect_bytes','incorrect_record','incorrect_action','reversed_anchor_errors'))
    d=base/'decoder/results'
    dec=read(d/'decoder.csv')
    assert len(dec)==72 and sum(int(x['packets']) for x in dec)==2914560
    assert sum(int(x['edge_packets']) for x in dec)==1689
    assert max(int(x['model_bytes'])+int(x['scratch']) for x in dec)==10400
    assert sum(int(x['packets']) for x in read(d/'synthetic.csv'))==600
    assert all(int(x['errors'])==0 for x in dec+read(d/'synthetic.csv'))
    print('Recomputed summaries for 90 source, target, scheduling and deadline combinations. Matched 72 packet audits.')
def theory():
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        for name,args in [('curve',[str(base.parent)]),('prices',[])]:
            subprocess.run([sys.executable,'-B',str(base/'math'/(name+'.py')),*args,temp],check=True)
        arr=list(d.glob('*.csv'));assert len(arr)==9
        for f in arr:
            g=base/'math/tables'/f.name
            if f.read_bytes()==g.read_bytes():continue
            a,b=read(f),read(g);assert len(a)==len(b)
            for i,j in zip(a,b):
                assert i.keys()==j.keys()
                for k in i:
                    if i[k]!=j[k]:
                        assert math.isclose(float(i[k]),float(j[k]),rel_tol=1e-11,abs_tol=1e-12),(f.name,k)
        print('Nine tables for Theorem 8 reproduced.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O.')
    packet();theory()
