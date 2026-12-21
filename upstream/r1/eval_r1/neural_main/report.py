"""Recompute frame accounting, paired cluster inference and tables from job records."""
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib,itertools,json,subprocess
import numpy as np
from matrix import (Path, R, groups, jobs, read, file, p, ds, FIELDS, ARMS,A1,A2,A3,AM,S2,OR,B,F)
from plh_policy_v2 import split

HERE = Path(__file__).resolve().parent
N_BOOT = 10000
SEED = 20261216
METRICS = ['rgb8_psnr_db','hold_rate','charged_re','base_rate','mean_log_mse']
SIGNS = np.array(list(itertools.product((-1.,1.),repeat=10)))
SHORT = dict(zip(ARMS,['A1','A2','A3','Matched','S2','Oracle']))


def dump(name,obj):
    dst = HERE/name
    tmp = dst.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
    tmp.replace(dst)


def verify_frozen():
    d = {}
    for name in ('arena_r1','neural_r1'):
        root=HERE.parents[1]/name
        out=subprocess.run(['sha256sum','-c','SHA256SUMS'],cwd=root,check=True,
                           capture_output=True,text=True).stdout.splitlines()
        manifest=(root/'SHA256SUMS').read_bytes()
        assert all(line.endswith(': OK') for line in out) and len(out)==len(manifest.splitlines())
        d[name]=dict(files=len(out),ok=len(out),percent_ok=100,
                     manifest_sha256=hashlib.sha256(manifest).hexdigest())
    return d


def audit_job(j,rows):
    arm,name,reg,n,seed,speed,k,price = j
    pilot = p.n_pilot(n)
    counts = Counter(frames=120)
    assert len(rows)==120
    for t,r in enumerate(rows):
        assert r['t']==t and r['key']==p.seed(f'{name}|{seed}|air|{3+t}')
        mode = r['mode']
        assert mode in ('G0','IR','PLH','PLH_Eco')
        assert r['tx_first']==r['first']
        assert r['retry']==(mode!='G0' and not r['first'])
        assert r['detail_sent']==(mode=='PLH' and r['first'])
        assert not r['rescue'] or r['retry']
        assert r['outcome']==dict(base='B',full='F').get(r['status'],'H')
        assert r['outcome']!='B' or mode.startswith('PLH')
        assert r['idr'] or t%30!=0
        if arm in (A1,A2): assert mode=='G0'
        if arm in (A3,AM): assert mode in ('G0','IR')
        if mode=='PLH_Eco': assert price>0
        if arm==OR: assert r['mu']==r['actual'] and r['sigma']==.15
        a,b = r['n1'],r['n2']
        assert a+b==n-pilot and a>=8 and a%8==b%8==0
        assert b==0 if mode=='G0' else b>=8
        if mode=='IR': assert a==split(n-pilot,.75)
        if mode.startswith('PLH'):
            assert a in (split(n-pilot,v) for v in (.50,.57,.67,.75))
        caps = [int(p.cap(r['mcs'],2*a))]
        if mode.startswith('PLH'): caps.append(int(p.cap(r['md'],2*b)))
        assert caps==r['caps'] and len(caps)==len(r['lens'])
        assert all(0<l<=c for l,c in zip(r['lens'],caps))
        assert r['charged']==pilot+a+b*(r['retry'] or r['detail_sent'])<=n
        counts.update(first_tb=1,detail_tb=int(r['detail_sent']),rv2=int(r['retry']),
                      rescues=int(r['rescue']),fallback=int(r.get('fallback',False)),
                      undetected=int(r['undetected']),drift=int(r['drift']),
                      guarded_drift=int(r['drift'] and arm!=A1))
    return counts


@lru_cache(None)
def samples(n):
    rng=np.random.default_rng(SEED+n)
    # A new within-clip seed resample for each draw of a clip cluster.
    return (rng.integers(10,size=(N_BOOT,10,1))*n+rng.integers(n,size=(N_BOOT,10,n))).reshape(N_BOOT,-1)


def infer(x,paired=False):
    v=x.reshape(10,-1,len(METRICS))
    b=x[samples(v.shape[1])].mean(axis=1)
    interval=np.quantile(b,[.025,.975],axis=0)
    res={m:dict(mean=float(x[:,i].mean()),ci95=interval[:,i].tolist()) for i,m in enumerate(METRICS)}
    if paired:
        for i,m in enumerate(METRICS[:3]):
            d=v[:,:,i].mean(1)
            res[m]['p']=float(np.mean(abs(SIGNS@d)>=abs(d.sum())-1e-10))
    return res


def holm(items):
    order=sorted(items,key=lambda a:a['p'])
    prev=0.
    for i,r in enumerate(order):
        prev=min(1.,max(prev,(len(order)-i)*r['p']))
        r.update(p_holm=prev,family_size=len(order))


def metrics(rr):
    psnr=np.mean([r['psnr'] for r in rr])
    return np.array([psnr,np.mean([r['outcome']=='H' for r in rr]),
                     np.mean([r['charged'] for r in rr]),np.mean([r['outcome']=='B' for r in rr]),
                     np.log(65025)-np.log(10)*psnr/10])


def describe(js):
    js=sorted(js,key=lambda j:(ds.XIPH.index(j[1]),j[4]))
    traces=[read(j) for j in js]
    rows=list(itertools.chain.from_iterable(traces))
    x=np.stack([metrics(rr) for rr in traces])
    assert len(js)%10==0
    def hist(field):
        return dict(Counter(str(r[field]) for r in rows))
    def gap(rs):
        d=[r['full_db']-r['base_db'] for r in rs if r['base_db'] is not None]
        return dict(pairs=len(d),full_minus_base_db=float(np.mean(d)) if d else None)
    modes=hist('mode')
    counts={o:sum(r['outcome']==o for r in rows) for o in 'FBH'}
    rescue=[r for r in rows if r['rescue']]
    d=dict(peak=js[0][3],jobs=len(js),frames=len(rows),metrics=infer(x),outcomes=counts,
           modes=modes,splits_n1_n2=dict(Counter(f"{r['mode']}/{r['n1']}/{r['n2']}" for r in rows)),
           status=hist('status'),scale_idx=hist('idx'),qp=hist('qp'),mcs=hist('mcs'),cut=hist('cut'),
           first_nack=sum(not r['first'] for r in rows),retries=sum(r['retry'] for r in rows),
           rv2_rescues=len(rescue),plh_rescues=sum(r['mode'].startswith('PLH') for r in rescue),
           detail_sent=sum(r['detail_sent'] for r in rows),fallback=sum(r.get('fallback',False) for r in rows),
           drift=sum(r['drift'] for r in rows),undetected=sum(r['undetected'] for r in rows),
           paired_quality=gap(rows),paired_on_B=gap(r for r in rows if r['outcome']=='B'),
           psnr_by_outcome={o:np.mean([r['psnr'] for r in rows if r['outcome']==o]) if c else None
                            for o,c in counts.items()},
           charged_total=sum(r['charged'] for r in rows),released_total=sum(js[0][3]-r['charged'] for r in rows),
           per_trace=[dict(clip=j[1],seed=j[4],**dict(zip(METRICS,v))) for j,v in zip(js,x)])
    assert sum(counts.values())==len(rows)
    return d,x


def results(matched):
    cells={}
    families=defaultdict(list)
    pricing={}
    for label,js in groups(matched):
        arms,arrays={},{}
        for a in ARMS:
            sel=[j for j in js if j[0]==a]
            if sel: arms[a],arrays[a]=describe(sel)
        if AM in arms:
            assert arms[AM]['charged_total']>=arms[S2]['charged_total']
        contrasts={}
        if label.startswith('M2/price'):
            _,_,reg,price=label.split('/')
            if price=='0.00': pricing[reg]=arrays[S2]
            else: contrasts['unpriced_S2']=infer(arrays[S2]-pricing[reg],True)
        else:
            for a in arrays:
                if a!=S2:
                    contrasts[a]=infer(arrays[S2]-arrays[a],True)
        for r in contrasts.values():
            for m in METRICS[:3]:
                families[label.split('/')[0],m].append(r[m])
        cells[label]=dict(arms=arms,S2_minus=contrasts)
    for family in families.values():
        holm(family)
    return cells


def price_frontiers(cells):
    grouped=defaultdict(list)
    for name,cell in cells.items():
        if not name.startswith('M2/price/'): continue
        _,_,reg,price=name.split('/')
        d=cell['arms'][S2]['metrics']
        grouped[reg].append(dict(price=float(price),re=d['charged_re']['mean'],
                                 psnr=d['rgb8_psnr_db']['mean']))
    for points in grouped.values():
        for v in points:
            v['dominated_by']=[u['price'] for u in points if u['re']<=v['re'] and
                    u['psnr']>=v['psnr'] and (u['re']<v['re'] or u['psnr']>v['psnr'])]
    return grouped


def trajectory(matched):
    series=[]
    for label,js in groups(matched):
        if label not in ('M1/'+B,'M1/'+F): continue
        for j in js:
            if j[1]=='foreman' and j[4]==0:
                rows=read(j)
                for r in rows:
                    r['mu_minus_sigma']=None if r['sigma'] is None else r['mu']-r['sigma']
                    r['mu_plus_sigma']=None if r['sigma'] is None else r['mu']+r['sigma']
                series.append(dict(**dict(zip(FIELDS,j)),rows=rows))
    return dict(selection='First Xiph clip foreman and seed 0, all arms',series=series,
                units='actual and predicted effective SINR, pre-action mu, sigma and PSNR in dB. OLLA has no sigma.')


def audit(matched):
    counts=Counter()
    sha=hashlib.sha256()
    same_trace={}
    pooled=defaultdict(lambda:dict(frames=0,charged=0,outcomes=Counter(),modes=Counter(),
                                  splits=Counter(),statuses=Counter(),rv2=0,rescues=0,plh_rescues=0,
                                  fallbacks=0,split_pairs=0,full_minus_base_db_sum=0.))
    required=jobs(matched)
    assert len(required)==4800 and len(set(required))==len(required)
    for j in required:
        rows=read(j)
        counts.update(audit_job(j,rows))
        trace_key=j[1:7]
        trace_digest=hashlib.sha256(json.dumps([(r['key'],r['actual'],r['predicted'],r['pilot_var_db2'])
                                               for r in rows]).encode()).hexdigest()
        assert same_trace.setdefault(trace_key,trace_digest)==trace_digest
        d=pooled[j[0]]
        for r in rows:
            d['frames']+=1
            d['charged']+=r['charged']
            d['outcomes'][r['outcome']]+=1
            d['modes'][r['mode']]+=1
            d['splits'][f"{r['mode']}/{r['n1']}/{r['n2']}"]+=1
            d['statuses'][r['status']]+=1
            d['rv2']+=int(r['retry'])
            d['rescues']+=int(r['rescue'])
            d['plh_rescues']+=int(r['rescue'] and r['mode'].startswith('PLH'))
            d['fallbacks']+=int(r.get('fallback',False))
            if r['base_db'] is not None:
                d['split_pairs']+=1
                d['full_minus_base_db_sum']+=r['full_db']-r['base_db']
        sha.update(hashlib.sha256(file(j).read_bytes()).digest())
    assert counts['frames']==576000
    for d in pooled.values():
        d['mean_charged_re']=d['charged']/d['frames']
        d['mean_full_minus_base_db']=d['full_minus_base_db_sum']/d['split_pairs'] if d['split_pairs'] else None
        for key in 'FBH': d['outcomes'].setdefault(key,0)
    return dict(unique_job_totals_by_arm=pooled,channel_trace_keys=len(same_trace),
                same_grant_key_sinr_pilot_variance_mismatches=0,complete=True,jobs=len(required),**counts,capacity_violations=0,re_budget_violations=0,
                checksums=verify_frozen(),cache_sha256_of_binary_digests=sha.hexdigest(),
                matched_grants=matched,matching_history=[json.loads(line) for line in
                    (R/'match_history.jsonl').read_text().splitlines()],
                by_arm=dict(Counter(j[0] for j in required)),device=3,workers=4,
                tags={a:0 if a==A1 else 16 for a in ARMS},fixed_point='Q4.12',
                extra_learned_parameters=0,clean_feedback=True,nr_rx=4,rx_csi='pilot_lmmse',gop=30)


def main():
    matched=json.loads((R/'match.json').read_text())
    checks=audit(matched)
    cells=results(matched)
    dump('audit_neural_main_r1.json',checks)
    dump('results_neural_main_r1.json',dict(bootstrap_replicates=N_BOOT,bootstrap_seed=SEED,
        adjustment='Holm within suite and endpoint over all reported contrasts, two-sided clip sign flips',
        suites=cells,observed_price_frontiers=price_frontiers(cells)))
    dump('trajectories_r1.json',trajectory(matched))
    from summary import write
    write(cells,checks)


if __name__=='__main__':
    main()
