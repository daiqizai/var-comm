"""Second CSV reader and end-to-end replay from serialized sufficient records."""
from seal import *
install('verify_access.json')
import csv,gzip,pickle
import numpy as np
from analysis import analyze,csvfile
from uncertainty import supplementary
from diagnostics import soft_crosscheck,all_traffic,gaussian
from report import report
from codec import P,project,channel
from extra_tables import supplement
from sequential import simulate,SEED
from codec import exact
from datafit import textscore
from checks import check
import parity,oos
def load_csv():
    cat=json.load(open('catalog.json'));data={}
    with gzip.open('raw.csv.gz','rt') as f:
        r=csv.reader(f);next(r)
        for key,s in cat.items():
            rows=[]
            for j in range(s['shape'][0]):
                i,t,*vals=next(r)
                assert int(i)==s['index'] and int(t)==j
                rows.append(list(map(float,vals)))
            z=np.array(rows).reshape(s['shape'])
            assert hashlib.sha256(z.astype('<f8').tobytes()).hexdigest()==s['bytes_sha']
            data[key]=z
        assert next(r,None) is None
    return data
def replay(data,policy,sp):
    errors={}
    def compare(key,x):
        err=abs(data[key]-x).max()
        assert err<1e-12,(key,err)
        errors[key]=float(err)
    for key in data:
        group,*p=key.split('/')
        if group=='exact':
            k,name,n=p
            if k in sp:
                d=data['speechscores/'+k];model=sp[k][int(n)]
            else:
                d=data['scores/'+k];model=policy[int(k) if k!='full' else k,name,int(n)]
            compare(key,exact(d,model)[0])
        elif group=='block':
            tr,n,L,reg,M,q,code,kind=p
            n,L,M,q=map(int,[n,L,M,q]);d=data['scores/128']
            model=policy['awgn',n,code=='analog'] if code in ('bpsk','analog') else policy[128,code,n]
            order=data['order/'+tr].ravel().astype(int)
            compare(key,simulate(d,model,order,L,kind,M,reg,policy[128,'rep',n]['target'] if q else None)[0])
        elif group=='speech':
            speaker,n,kind=p;d=data['speechscores/'+speaker]
            compare(key,simulate(d,sp[speaker][int(n)],np.random.default_rng(SEED).permutation(len(d)),50,kind)[0])
    print('simulator replay',len(errors),max(errors.values()))
    return len(errors),max(errors.values())
def verify():
    data=load_csv()
    print('csv verified',len(data))
    policy,oc,T=pickle.load(open('calibration.pkl','rb'))
    sp=pickle.load(open('speech_policy.pkl','rb'))
    models,labels=pickle.load(open('text_models.pkl','rb'))
    (s,y,l),_,_=textscore(json.load(open(DEV)),models,labels,T)
    for k in [128,512,2048,'full']:
        assert np.array_equal(data[f'scores/{k}'],np.stack([y,s[k],s['remote'],s['v']],1)[y>=0])
    for n in [3,5]:
        for j,pi in enumerate(oos.PRIORS):
            assert np.array_equal(data[f'oos/{n}/{j}'],oos.evaluate(s,y,oc,n,pi))
    count,err=replay(data,policy,sp)
    g0,g1=check(data,policy)
    work=ROOT/'.cache/replay';work.mkdir(exist_ok=True)
    os.chdir(work)
    analyzed=analyze(data,policy,sp,g0,g1)
    analyzed.update(mode='dev',raw_mean_residual=0.)
    write('summary.json',analyzed)
    write('theory.json',parity.audit())
    supplement(ROOT)
    supplementary(data,analyzed)
    report(ROOT)
    csvfile('soft_mc',[soft_crosscheck(policy[128,k,n]) for n in (3,5) for k in ['rep','scalar','jscc']])
    csvfile('awgn_grid',[dict(p=p,snr=gaussian.isf(p)**2/2,sigma=1/gaussian.isf(p),check=gaussian.sf(gaussian.isf(p))) for p in P])
    # Exact objective for every restart from its serialized mapping.
    opt_error=0.
    for row in csv.DictReader(open(ROOT/'optimization.csv')):
        n=int(row['n']);m=policy[128,row['code'],n]
        f=np.array([int(row['bin_'+str(j)]) for j in range(len(m['f']))])
        costs=m['a'][:,:,:3].copy()
        costs[:,:,2]+=m['c']*m['a'][:,:,3]
        val=project(costs,channel(n)[:,0,f]).min(-1).sum()/7
        opt_error=max(opt_error,abs(val-float(row['final_cost'])))
    assert opt_error<1e-12
    all_traffic(policy,T)
    files=['summary.json','theory.json','REPORT.md']+[name+'.csv' for name in
        'core by_state capacity boundary blocks paired_csi pilot_grid speech oos power selection traffic resources oos_resources tost grid_intervals soft_mc awgn_grid traffic_raw archive_counts attack parity mc'.split()]
    for k in files:assert sha(k)==sha(ROOT/k),k
    os.chdir(ROOT)
    verify=dict(csv_series=len(data),simulator_and_exact_replays=count,maximum_error=max(err,opt_error),restart_cost_error=opt_error,byte_identical=files,
                text_predictions_identical=True,oos_raw_replayed=True,integrity=g0,theory=g1,status='PASS')
    write('verification.json',verify)
    print('verified',verify)
if __name__=='__main__':verify()
