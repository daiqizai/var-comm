"""Independent output, feasibility and gate checks. Never touches a confirmation file."""
from evaluate import *
from posterior import jobs_soft
import collections,scipy
def records(p):
    with open(p,newline='') as f: return list(csv.DictReader(f))
def verify_discrete():
    # Replay the decoder pairs (including unseen source states). Verify possible
    # outcomes, packing, training best response, and training objective.
    count=0; diff=0; opt={}
    for j in json.loads(read('.cache/jobs.json'))+json.loads(read('.cache/years.json')):
        task,f,loss,s,l,e=j
        with np.load(stem(j)+'.npz') as d:
            C,ts,values,books=[d[k] for k in ('C','ts','values','books')]
        A,B=scores(task,loss,*C.shape)
        rec=json.loads(read(stem(j)+'.json'))
        ref={r['ratio']:r for r in rec}
        for t,v,book in zip(ts,values,books):
            count+=1
            L=2**(l-s)
            assert ((book.sum(1)+L-1)//L).sum()<=2**(s+e)
            assert ref[t]['gap']<=1e-4
            if task=='clinc':
                p=2**(s+e)
                # For d modes active the max matched count uses one group
                # per mode before second groups. Additional leaves can only
                # recover B without A, or rescue a missing A jointly at most once.
                def upper(d):
                    both=8*d+7*min(d,p-d)
                    free=min(p*L-both,150-d*15)
                    return 15*d+t*(both+free)+max(0,t-1)*(p*L-both-free)
                best=max(map(upper,range(1,min(10,p)+1)))/150
                assert abs((C*(v[0]+t*v[1])).sum()/C.sum()-best)<1e-7
            else:
                ii,jj=np.nonzero(book)
                x=A[:,None,ii]; y=B[None,:,jj]
                assert ((abs(x-v[0,:,:,None])<1e-10)&(abs(y-v[1,:,:,None])<1e-10)).any(2).all()
                delta=np.max(x+t*y,axis=2)-v[0]-t*v[1]
                assert np.abs(delta[C>0]).max()<1e-8
                diff+=int(np.sum(delta>1e-8))
            assert abs((C*(v[0]+t*v[1])).sum()/C.sum()/(1+t)-ref[t]['train_utility'])<1e-8
        if not e:
            for w in WEIGHTS:
                opt[task,f,loss,s,l,w]=(ref['short']['train_utility']+w*ref['long']['train_utility'])/(1+w)-ref[w]['train_utility']
    rows=[]
    for task,f,loss,s,l,w in opt:
        if f: continue
        train=[opt[task,i,loss,s,l,w] for i in range(5)]
        rows.append(dict(task=task,loss=loss,b1=s,b2=l,wB=w,mean_train_refine=np.mean(train),min_train_refine=min(train),max_train_refine=max(train)))
    write_csv('training_optima.csv',rows)
    return dict(policies=count,unseen_nonmax=diff)

def test_tables(rows):
    lookup={(r['task'],r['loss'],r['b1'],r['b2'],r['wB'],r['rho']):r for r in rows}
    assert len(lookup)==len(rows)==840
    counts={}
    for file in RATES:
        tmp=collections.defaultdict(list)
        with open(file+'_per_unit.csv') as inp:
            for row in csv.DictReader(inp):
                key=row['task'],row['loss'],int(row['b1']),int(row['b2']),float(row['wB'])
                tmp[key].append((row['unit'],[float(row[v]) for v in ['blind','blind_plus1','G_refine']+['adaptive_'+str(r) for r in RHO]]))
        counts[file]=sum(map(len,tmp.values()))
        for key,data in tmp.items():
            u,x=zip(*data)
            assert len(set(u))==len(data)
            means=np.mean(x,0)
            for j,r in enumerate(RHO):
                z=lookup[key+(r,)]
                assert len(data)==z['n'] and np.allclose([*means[:3],means[3+j]],[z[k] for k in ['blind','blind_plus1','G_refine','adaptive']],atol=1e-10,rtol=0)
                assert abs(z['G_switch']-means[3+j]+means[1])<1e-10
    for r in records('channel_checks.csv'):
        z=lookup[r['task'],r['loss'],2,4,float(r['wB']),float(r['rho'])]
        assert abs(z['adaptive_3pct']-float(r['shared_flip']))<1e-9
        assert abs(float(r['permuted_refit_gain']))<1e-9
    return counts
def summarize_gates(rows):
    def primary(r):
        return r['task'] in ['celeba','chartqa'] and (r['b1'],r['b2'])==(2,4)
    curves=[r for r in rows if primary(r) and r['loss']=='exact']
    main=[r for r in curves if r['rho']==.95]
    nested=[r for r in rows if r['task'].endswith('_nested') or r['task']=='clinc']
    check4=True
    for z in main:
        pair=[r for r in curves if r['task']==z['task'] and r['wB']==z['wB']]
        v=[r['G_switch'] for r in pair]
        check4 &= np.allclose(v,v[::-1]) and v[3]<=.01 and bool((np.diff(v[3:])>0).all())
        assert abs(pair[3]['G_same'])<1e-9 and pair[3]['shuffled_gain']==0
        ack=[r for r in records('channel_checks.csv') if r['task']==z['task'] and float(r['wB'])==z['wB'] and r['loss']=='exact']
        check4 &= float(ack[0]['prev1_A'])>float(ack[-1]['prev1_A']) and float(ack[0]['prev1_B'])<float(ack[-1]['prev1_B'])
    cert=records('solver_gaps.csv')
    highs=[r for r in cert if r['method']=='HiGHS']
    assert all(r['status']=='0' and float(r['gap'])<=.0001 for r in highs)
    gaps={}
    for k in ('exact','hamming','kendall','accuracy_frontier','log_shared','brier_shared','brier','log'):
        valid=[r for r in cert if r['loss']==k]
        gs=[float(r['gap']) for r in valid]
        gaps[k]=dict(records=len(gs),worst=max(gs),above_limit=sum(g>1e-4 for g in gs))
    hard=[r for r in rows if r['loss'] in ('exact','hamming','kendall')]
    graded=[r for r in rows if primary(r) and r['loss'] in ('hamming','kendall','brier','log') and r['rho']==.95]
    def retains(r):
        h=next(q for q in main if q['task']==r['task'] and q['wB']==r['wB'])
        return h['G_switch']>0 and r['G_switch']>=.5*h['G_switch'] and r['certificate']=='certified'
    toy=json.loads(read('toy.json'))
    check4 &= abs(toy['threshold']-2051/3072)<1e-12 and toy['upper']==1.000732421875
    conditions=[gaps['exact']['worst']<=1e-4 and min(r['G_refine'] for r in main)>=.05,
                all(r['G_switch']>=.03 and r['G_switch_lo']>=.015 for r in main),
                max(r['G_switch'] for r in nested)<=.01,check4,all(map(retains,graded)),
                all(r['purchased_given_ack']>0 and r['vs_free_ack_plus1']>0 for r in main)]
    gates={f'P2-G{i}':'PASS' if b else 'FAIL' for i,b in enumerate(conditions,1)}
    return dict(gates=gates,decision='NO-GO' if not all(conditions) else 'GO',max_nested_charged=max(r['G_switch'] for r in nested),
                max_nested_same_rate=max(r['G_same'] for r in nested),
                primary=main,graded=graded,solvers=gaps,highs_status_0=len(highs),
                highs_worst=max(float(r['gap']) for r in highs),
                worst_relative_gap=max(float(r['gap']) for r in cert),
                posterior_progressive=collections.Counter(r['status'] for r in cert if r['method'].endswith('row DP')),
                toy=toy)
def validate():
    rows=json.loads(read('.cache/eval.json'))
    lock=json.loads(read('dev_lock.json'))
    assert all(seal.digest(read(p))==v for p,v in lock['source'].items())
    summary=summarize_gates(rows)
    summary.update(mode='dev',cpu=True,python=sys.executable,scipy=scipy.__version__,numpy=np.__version__,
                   sweeps=len(rows),bootstrap_draws=10000,checks=verify_discrete(),units_csv_rows=test_tables(rows),
                   lock_sha256=seal.digest(read('dev_lock.json')),sources=json.loads(read('source_stats.json'))['meta'],
                   image_probe='NOT_RUN, G2 and G5 failed',confirmation='NOT_RUN',official_CLINC_map='absent, balanced symmetry only',
                   lock_scope='core design and inputs before fitting. Post-run files in receipt.json')
    runs=json.loads(read('audit_access.json'))
    paths=[event[0] for r in runs for event in r['opens'] if isinstance(event[0],str) and '/external_datasets/' in event[0]]
    assert all(event[-1] for r in runs for event in r['opens'])
    assert len(set(paths))==1060 and all(p in FILES or p.startswith(TABLES) for p in paths)
    summary['unique_development_files']=len(set(paths))
    summary['recorded_forbidden_opens']=0
    save('summary.json',summary)
    print(summary['gates'],summary['checks'],summary['posterior_progressive'],summary['units_csv_rows'])
if __name__=='__main__':
    cli();validate()
