"""Offline numerical and file-integrity checks. Run without -O, using only Python's standard library."""
from pathlib import Path
from math import isclose
import csv,hashlib,json,re,subprocess,sys
if not __debug__:raise RuntimeError('Assertions are needed')
root=Path(__file__).resolve().parent
def eq(a,b):
    assert isclose(float(a),float(b),abs_tol=2e-7,rel_tol=1e-11),(a,b)
def rows(d,t='summary',**kw):
    with (root/d/'tables'/(t+'.csv')).open(encoding='utf8') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
def one(*a,**kw):
    r,=rows(*a,**kw)
    return r
def total(rs,key):return sum(float(r[key]) for r in rs)
def weighted(rs,key):return sum(float(r['n'])*float(r[key]) for r in rs)/total(rs,'n')
def check():
    lines=(root/'SHA256SUMS').read_text().splitlines()
    assert len(lines)>70 and len(set(lines))==len(lines)
    for line in lines:
        h,f=line.split('  ',1)
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    from fractions import Fraction as F
    folders='chest84 pam85 work86 rows87 assign88 exact89 cut90 quota91 shift92 blend93 free94 proxy95 hier96'.split()
    assert [len(list((root/d/'tables').glob('*.csv'))) for d in folders]==[4,4,10,9,13,2,8,10,8,6,3,4,2]
    for d in folders:
        for p in (root/d/'tables').glob('*.csv'):
            values=rows(d,p.stem)
            assert values and all(float(r.get('errors','0'))==0 for r in values),p
    for d,t,m,n,partitions,dif,field in [('exact89','enumeration',500,7647,157828,2108,'strict'),
                                         ('free94','checks',300,2547,548522,249,'different')]:
        a=rows(d,t)
        assert len(a)==m and total(a,'budgets')==n and total(a,'partitions')==partitions and total(a,field)==dif
    assert total(rows('exact89','enumeration'),'infeasible')==2641
    assert len(rows('hier96','boundary'))==300
    for r in rows('hier96','boundary'):
        k=int(r['K']);assert int(r['q'])<=2*k+2 or int(r['words'])-int(r['m'])<=k
    families=rows('hier96','families')
    assert len(families)==30 and total(families,'tested')==210
    for a in families:
        k,q,m=map(int,[a['K'],a['q'],a['m']]);assert q>=2*k+3 and m==k+1
        assert F(a['restricted'])==F(1,m*(q-1)) and F(a['joint'])==F(1,2*m)
        assert F(a['meet'])==F(q,2*m*(q-1))
        assert F(a['gap'])==F(q-3,2*m*(q-1)*(q-2))
        if k==1:assert F(a['gap'])==F(one('free94','separations',q=q,m=m)['gap'])
    assert F(one('free94','separations',m=2,q=5)['switch'])==F(23,24)
    assert len(rows('free94','separations'))==48
    for v in rows('exact89','robustness'):
        q=int(v['q']);r=F(2*(q-1),q-2);g=F(1,2*(q-1));tv=F(v['tv'])
        loss=(F(1,4)-(1+r)*g/2)/r
        assert F(v['same_amount'])==loss
        eq(max(0,loss-(1+2/r)*tv),v['matched_floor'])
    with (root/'pam85/evidence/participants.csv').open() as f:pam=list(csv.DictReader(f))
    assert [int(total(pam,k)) for k in ['rows','dropped','segments','short','ticks','missing_target']]==[2872533,785,90,8,143456,3624]
    assert total(rows('cut90','links'),'eval_windows')==2615 and len(rows('cut90','weights'))==60
    assert len(rows('rows87','small'))==12 and len(rows('assign88','dp_checks'))==100
    for s,d,n,m,c,a,b in [('MHEALTH','chest84',121560,10,121260,81197,81197),('PAMAP2','pam85',143456,9,141212,101004,98247)]:
        fold=rows(d,'audit')
        for key,v in dict(n=n,people=m,candidates=c,archives=a,with_target=b).items():eq(total(fold,key),v)
        def table(k,t='summary',**kw):return rows(k,s+'_'+t,**kw)
        def exactly(k,t='summary',**kw):
            r,=table(k,t,**kw);return r
        def measure(t,key):return float(exactly('cut90',stage=t)[key])
        for stage in ['first','second','third','final','both','late_only','early_only','refit4']:
            ps=table('cut90','people',stage=stage);ln=table('cut90','trials',stage=stage)
            assert len(ps)==m and len(ln)==10 and int(total(ps,'n'))==n
            for key in list(ps[0])[4:]:
                value=measure(stage,key)
                eq(total(ps,key)/n,value);eq(total(ln,key)/10,value)
            eq(measure(stage,'match'),measure(stage,'switch_miss')-measure(stage,'miss'))
            for h in ['ridge','trees']:
                L=measure(stage,h+'_base');G=measure(stage,h+'_extra')
                eq(measure(stage,h+'_rel'),1-G/L);eq(measure(stage,h+'_net'),L-G)
                assert measure(stage,h+'_lo')<=measure(stage,h+'_rel')<=measure(stage,h+'_hi')
        for k in ['z','scored','opportunity','match','miss','truth','ridge_base','ridge_extra']:
            for t,u in [('first','early_only'),('final','late_only')]:eq(measure(t,k),measure(u,k)+measure('both',k))
        assert measure('first','pair_gap_lo')<0<measure('first','pair_gap_hi')
        assert measure('first','match_lo')>0 and measure('first','z')>measure('second','z')>measure('third','z')>measure('final','z')
        eq(measure('refit4','z'),one(d,task=4,reader='ridge')['z'])
        for h in ['ridge','trees']:
            eq(measure('final',h+'_rel'),one(d,task=4,reader=h)['rel'])
        orig=exactly('assign88',task=1,control='matched',variant='both')
        for p,k in [('gap','match'),('joint_miss','miss'),('records','z'),('control_miss','switch_miss')]:
            eq(orig[p],measure('first',k))
        budget=table('assign88','budget')
        for f,l,v in set((a['fold'],a['service'],a['variant']) for a in budget):
            out=[a for a in budget if (a['fold'],a['service'],a['variant'])==(f,l,v)]
            assert sum(int(a['addresses']) for a in out)==2**46
        points={u['policy']:u for u in table('quota91','options')};joint=points.pop('joint_both')
        assert len(points)==42
        for p in list(points.values())+[joint]:
            ps=table('quota91','people',policy=p['policy'])
            assert len(ps)==m and total(ps,'n')==n
            for key in ['miss','first','final','utility','correct','scored']:eq(total(ps,key)/n,p[key])
        # Exhaust all feasible pure choices and every two-point interpolation at the required volume.
        z=float(joint['first']);eq(z,measure('first','z'))
        opts=[(float(u['first']),float(u['miss'])) for u in points.values()]
        costs=[y for x,y in opts if x>=z-1.e-9]
        for x,y in opts:
            for u,v in opts:
                if x<z<u:costs.append(y+(z-x)*(v-y)/(u-x))
        eq(min(costs)-float(joint['miss']),measure('first','match'))
        for req in [1,2,3]:
            sol=exactly('quota91',mode='global',constraints=req)
            mix=table('quota91','mix',constraints=req,mode='global')
            eq(total(mix,'share'),1)
            for k in ['first','final','utility','miss']:
                y=sum(float(r['share'])*float(points[r['policy']][k]) for r in mix)
                eq(y,sol['z' if k=='first' else k])
                if k!='miss':assert y+1.e-9>=float(joint[k])
                else:eq(min(costs),y)
        time=table('work86','timing',task=4,reader='normal')
        assert len(time)==7 and len({p['rows'] for p in time})==1
        assert max(time,key=lambda a:float(a['rel']))['offset']=='-1000'
        eq(float(time[3]['gain'])-.5*(float(time[0]['gain'])+float(time[-1]['gain'])),exactly('work86','contrast',task=4)['delta'])
        for t in ['shift92','blend93','proxy95']:
            for r in table(t):
                key={a:r[a] for a in ('mode','reader') if a in r}
                p=table(t,'people',**key)
                assert len(p)==m
                j,k=('control','real') if t=='blend93' else ('loss0','loss1')
                eq(1-total(p,k)/total(p,j),r['rel'])
                assert int(r['up'])==sum(float(u[j])>float(u[k]) for u in p)
                assert float(r['lo'])<=float(r['rel'])<=float(r['hi'])
                if t=='shift92':
                    eq(float(r['bias_gain'])+float(r['var_gain']),r['gain'])
                    eq(float(r['mse0'])-float(r['mse1']),r['gain'])
                    eq(total(table(t,'slices',**key),'contribution'),r['gain'])
                    eq(r['original_ratio'],exactly('work86','transfer',method=r['reader'],task=4)['rel'])
                if t=='blend93':
                    eq(r['real'],exactly('shift92',mode='blend',reader='trees')['mse1'])
                    if r['mode']=='predicted':assert float(r['lo'])<0<float(r['hi'])
                if t=='proxy95':
                    assert int(r['n'])==b
                    eq(1-float(r['extra'])/float(r['control']),r['rel'])
                    if r['mode']=='local':assert int(r['up'])==m
        print('Checked',s,'first gap %.6f, final records %.6f, proxy-controlled local ridge %.3f%%'%(measure('first','match'),measure('final','z'),100*float(exactly('proxy95',mode='local',reader='ridge')['rel'])))
    page=(root/'report.html').read_text()
    data=json.loads(page.split('<script>const raw=',1)[1].split(';',1)[0])
    for s in ['MHEALTH','PAMAP2']:
        assert data[s]['cut']==rows('cut90',s+'_summary')[:4]
        assert data[s]['menu']==[r for r in rows('quota91',s+'_options') if r['policy']!='joint_both']
    assert data['families']==families
    assert (root/'brief.pdf').read_bytes()[:4]==b'%PDF'
    assert '23/24' in (root/'paper.md').read_text()
    print('PASS. Verified %d hashes, 83 CSV tables, 13 rounds, model and coverage comparisons.'%len(lines))
if __name__=='__main__':check()
