"""Offline Chromium review of the report. Optional arguments are the HTML and bundle paths."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import csv,sys,itertools
root=Path(__file__).resolve().parent
path=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root.parent/'report.html'
tables=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else root.parent
def read(d,t):
    with (tables/d/'tables'/(t+'.csv')).open() as f:return list(csv.DictReader(f))
from fractions import Fraction as F
def val(x,n=3):return format(float(x),'.%df'%n).replace('-','−')
def perc(x,n=2):return val(float(x)*100,n)+'%'
(root/'tmp').mkdir(exist_ok=True)
toy=[[x,z,format(0 if not x else 1 if z==0 else 2 if z<=2 else 3,'02b'),str(int(x!=0 and z in [1,2])),'Z = 0' if x and z==0 else '缺档'] for x,z in itertools.product([0,1],range(5))]
family=[]
for v in read('hier96','families'):
    k,q=int(v['K']),int(v['q'])
    for i in ['low','peak','end',200,527,889]:
        if isinstance(i,str):u=F(v[dict(low='restricted',peak='joint',end='meet')[i]])
        else:u=F(v['meet'])*i/1000
        full=1-max(0,u-F(v['joint']));limited=1-max(0,u-F(v['restricted']))/(q-2)
        family.append([k,q-(2*k+3),i,float(u),float(full),float(limited)])
cut=[];budget=[];reader=[]
for d in ['MHEALTH','PAMAP2']:
    cuts=read('cut90',d+'_summary')
    for i,a in enumerate(cuts[:4]):cut.append([d,i]+[val(a[k],4) for k in ['z','match','scored']])
    for i in range(9):
        b,=[r for r in read('quota91',d+'_options') if r['policy']==('v%d_ridge'%i if i else 'v0_old')]
        budget.append([d,i,val(b['first']),val(b['miss']),val(cuts[0]['miss'])])
    for r,t,p in itertools.product(['ridge','trees'],['local','transfer'],['raw','pro']):
        if p=='pro':
            a,=[a for a in read('proxy95',d+'_summary') if a['mode']==t and a['reader']==r]
            baseline,extra,ratio=map(float,[a['control'],a['extra'],a['rel']])
        elif t=='transfer':
            a,=[a for a in read('shift92',d+'_summary') if a['mode']=='frozen' and a['reader']==r]
            baseline,extra,ratio=map(float,[a['mse0'],a['mse1'],a['rel']])
        else:
            a=cuts[3];baseline,extra=[float(a[r+'_'+v])/float(a['scored']) for v in ['base','extra']]
            ratio=float(a[r+'_rel'])
        reader.append([d,r,t,p,val(baseline,5),val(extra,5),perc(ratio)])
with sync_playwright() as pw:
    browser=pw.chromium.launch(args=['--disable-dev-shm-usage'])
    for w,h in [(1260,970),(390,844),(320,720)]:
        p=browser.new_page(viewport={'width':w,'height':h})
        err=[]
        p.on('pageerror',lambda exc:err.append(str(exc)))
        p.on('console',lambda msg:err.append(msg.text[:150]) if msg.type=='error' else None)
        p.on('request',lambda r:err.append(r.url) if r.url.startswith(('https://','http://')) else None)
        p.goto(path.as_uri());p.evaluate('document.fonts.ready')
        p.add_style_tag(content='html{scroll-behavior:auto!important}')
        assert p.evaluate("document.fonts.check('17px ReportSC') && document.fonts.check('700 17px ReportSC')")
        assert p.evaluate('[...document.querySelectorAll("nav a")].every(a=>document.querySelector(a.hash))')
        assert p.locator('table').count()==4 and p.locator('h2').count()==6
        assert p.evaluate('document.documentElement.scrollWidth')<=w
        p.screenshot(path=str(root/'tmp'/f'head96-{w}.png'))
        for i in range(5):p.locator('.panel').nth(i).screenshot(path=str(root/'tmp'/f'p{i}v96-{w}.png'))
        errors=p.evaluate('''([toy,family,cut,budget,reader])=>{
          let out=[];
          const click=(id,k)=>document.querySelector('#'+id+' [data-key="'+k+'"]').click();
          function check(id,v){let u=el(id).textContent;if(u!==v)out.push([id,v,u]);if(el(id).scrollWidth>el(id).clientWidth+1)out.push([id,v,'overflow'])}
          for(let [x,z,c,a,s] of toy){click('old',x);click('record',z);check('word',c);check('action',a);check('stored',s)}
          for(let [k,z,t,u,a,b] of family){
            click('cap',k);click('over',z);
            if(typeof t==='string')el(t).click();else{el('slider').value=t;el('slider').dispatchEvent(new Event('input'))}
            for(let [id,v] of [['demand',u],['full',a],['limited',b]]){
              if(Math.abs(parseFloat(el(id).textContent)/100-v)>5.01e-6)out.push([k,z,id,el(id).textContent,v]);
              if(el(id).scrollWidth>el(id).clientWidth+1)out.push([id,v,'overflow']);
            }
          }
          for(let [s,t,z,g,a] of cut){click('source',s);click('stage',t);check('records',z);check('gain',g);check('obs',a)}
          for(let [s,i,n,m,r] of budget){click('budgetdata',s);click('share',i);check('count',n);check('miss',m);check('ref',r);
             let line=envelope(raw[s].menu),x=+raw[s].cut[0].z,m0=+raw[s].quota.miss;
             let j=line.findIndex(pt=>pt[0]>=x-1e-8);
             if(j<1)out.push([s,'hull']);else{
             let [l,a]=line[j-1],[r,b]=line[j];if(Math.abs(a+(b-a)*(x-l)/(r-l)-m0)>1e-6)out.push([s,'match',m0])}}
          for(let [s,r,t,p,a,b,g] of reader){click('test',s);click('domain',t);click('model',r);click('proxy',p);check('base',a);check('extra',b);check('rel',g)}
          if(document.documentElement.scrollWidth>innerWidth)out.push('page overflow');
          if(document.body.innerText.match(/undefined|NaN|Infinity|TIME_DATA|TOYBOX/))out.push('invalid text');
          return out
        }''',[toy,family,cut,budget,reader])
        assert not errors,errors[:6]
        assert not err,err
        p.close()
        print('OK',w,*[len(a) for a in [toy,family,cut,budget,reader]],flush=True)
    browser.close()
