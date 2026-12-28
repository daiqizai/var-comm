from seal import *
from codec import *
from sequential import schedule,receive,update
import csv
def check(data,policy):
    log=json.load(open('audit_access.json'))
    reads=[path for path,mode in log if mode!='DENIED' and 'external_datasets/' in path]
    permitted={str(WAV/r['file']) for r in json.load(open(SPEECH))}
    assert len(permitted)==2000
    denied=[a for a,b in log if b=='DENIED']
    assert set(denied)<={str(WAV),str(WAV.parent),str(WAV.parent.parent)}
    assert set(reads)==permitted|{str(x) for x in [TRAIN,META,SPEECH,DEV]}
    assert next(i for i,(a,m) in enumerate(log) if a==str(DEV))>next(i for i,(a,m) in enumerate(log) if a==str(ROOT/'predev.json') and m=='w')
    p=json.load(open('predev.json'))
    for path,k in [('calibration.pkl','calibration'),('text_models.pkl','models'),('protocol.json','protocol'),('split.csv','split')]:
        assert sha(path)==p[k]
    groups={};count=0
    for r in csv.DictReader(open('split.csv')):
        assert groups.setdefault(r['group_sha'],r['partition'])==r['partition']
        count+=1
    assert len(groups)==15017 and count==15044
    for s in SPK:
        import pickle
        a,b,h,models=pickle.load(open('speech_'+s+'.pkl','rb'))
        assert len(set(np.r_[a,b,h]))==2000 and (len(a),len(b),len(h))==(1200,300,500)
        assert all(len(z)==2 for z in models)
    assert np.array_equal(data['order/random'][:,0],np.random.default_rng(SEED).permutation(3000))
    assert np.array_equal(data['order/cluster'][:,0],np.arange(3000))
    ledger=list(csv.DictReader(open('ledger.csv')))
    for r in ledger:
        scenario=r['scenario']
        n,L,payload,pilots,meta,total=[int(r[k]) for k in ['n','L','payload','pilots','oracle_metadata_if_signaled','total_physical_uses']]
        assert total==payload+pilots
        cost=sum(float(r[k]) for k in ['encoder_ms','decoder_ms'])+float(r['call'])*float(r['verifier_ms_per_call'])
        assert abs(float(r['expected_compute_ms'])-cost)<1e-12
        parts=scenario.split('/')
        if parts[0] in ('cluster','random'):
            reg,M=parts[3],int(parts[4])
            z=schedule(n,L,M,reg)
            assert payload==sum(z[0]) and pilots==z[1] and meta==3*(parts[-1]=='aware')
            assert total==n*L+(M if reg in ['pilot','realloc'] else 0)
            call=data['block/'+scenario][:,0].mean()
        elif parts[0]=='speech':call=data[scenario][:,0].mean()
        elif parts[0]=='oos':call=data[f'oos/{n}/{parts[1]}'][:,1].mean()
        else:call=data[f'exact/{parts[1]}/{parts[2]}/{n}'][:,METHODS.index(parts[3]),:,0].mean()
        assert abs(float(r['call'])-call)<1e-12
    # Independent test of selective likelihood and absence of unseen V in update API.
    rng=np.random.default_rng(SEED)
    prior=rng.dirichlet(np.ones(7),19)
    m=rng.random((19,7,6));m[:,:,3]=m[:,:,4]+m[:,:,5]
    call=rng.random(19)<.4;observed=rng.integers(2,size=call.sum())
    post=update(prior,m,call,observed,'full',None)
    hidden=np.full(19,-1);hidden[call]=observed
    target=np.stack([prior[i]*m[i,:,4+v] for i,v in enumerate(hidden)])
    target/=target.sum(1,keepdims=True)
    diff=np.max(abs(post-target))
    assert diff<1e-12
    rows=list(csv.DictReader(open('optimization.csv')))
    assert len(rows)==120
    errors=[]
    for n in [3,5]:
        for code in NAMES:
            model=policy[128,code,n]
            errors.append(exhaustive(model['a'],n,model['f'],model['c']))
            if code!='rep':
                v=[float(x['final_cost']) for x in rows if x['code']==code and int(x['n'])==n]
                assert len(v)==30 and abs(model['cal'][2,:,2].mean()-min(v))<1e-12
    t=json.load(open('theory.json'))
    residual=max([abs(float(r['actual'])-float(r['reference'])) for r in csv.DictReader(open('parity.csv'))]+errors+[diff,t['max_abs_error']])
    write('checks.json',dict(raw_series=len(data),ledger_rows=len(ledger),wav_count=len(permitted),split_groups=len(groups),
                             selective_update_error=diff,max_parity_error=residual,soft_residuals=errors,
                             blocked_parent_stats=len(denied),forbidden_file_attempts=0,optimizer_restarts=len(rows)))
    return True,bool(residual<1e-12 and t['theory']['passed'])
