import numpy as np
from seal import *
import csv,gzip
from codec import exact,METHODS
class Writer:
    def __init__(self):
        self.catalog={};self.impossible=set()
        self.file=gzip.open('raw.csv.gz','wt',compresslevel=2)
        self.file.write('series,unit_or_block,flattened_values_in_C_order\n')
        self.stream=open('ledger.csv','w')
        self.log=csv.writer(self.stream)
        self.log.writerow('scenario,n,L,payload,pilots,oracle_metadata_if_signaled,call,encoder_ms,decoder_ms,verifier_ms_per_call,peak_power,total_physical_uses,expected_compute_ms'.split(','))
    def put(self,key,x):
        assert key not in self.catalog and np.isfinite(x).all()
        index=len(self.catalog)
        self.catalog[key]=dict(index=index,shape=x.shape,mean=x.mean(axis=0),bytes_sha=hashlib.sha256(np.asarray(x,dtype='<f8').tobytes()).hexdigest())
        # One row per independent sampling unit with a fixed-width vector per series.
        np.savetxt(self.file,np.column_stack([np.arange(len(x)),x.reshape(len(x),-1)]),
                   delimiter=',',fmt=[f'{index},%d']+['%.17g']*(x.size//len(x)))
    def ledger(self,s,n,L,payload,pilot,metadata,rate,enc,dec,v,peak):
        self.log.writerow([s,n,L,payload,pilot,metadata,rate,enc,dec,v,peak,payload+pilot,enc+dec+v*rate])
    def analytic(self,k,d,m,local,remote,verify):
        out,enc,ts=exact(d,m)
        name,n=m['name'],m['n']
        self.put(f'exact/{k}/{name}/{n}',out)
        for i,method in enumerate(METHODS):
            self.ledger(f'exact/{k}/{name}/{method}',n,1,n if i>=2 else 0,0,3 if i==2 else 0,
                        out[:,i,:,0].mean(),enc+remote if i>=2 else 0.,local+ts[i],verify,float(i>=2))
    def close(self):
        self.file.close();self.stream.close()
        write('catalog.json',self.catalog)
        write('infeasible.json',sorted(self.impossible))
def read():
    cat=json.load(open('catalog.json')); data={};err=0.
    with gzip.open('raw.csv.gz','rt') as f:
        next(f)
        for key,r in cat.items():
            a=np.loadtxt(f,delimiter=',',max_rows=r['shape'][0],ndmin=2)
            assert (a[:,0]==r['index']).all() and (a[:,1]==np.arange(len(a))).all()
            x=a[:,2:].reshape(r['shape'])
            assert hashlib.sha256(x.astype('<f8').tobytes()).hexdigest()==r['bytes_sha'],key
            err=max(err,np.abs(x.mean(axis=0)-r['mean']).max())
            data[key]=x
        assert not f.read()
    assert err<1e-12
    return data,err
