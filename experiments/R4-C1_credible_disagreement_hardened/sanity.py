from seal import *
install('sanity_access.json')
from datafit import *
from sequential import *
import parity
def sanity():
    train,cal,labels,keys=inputs()
    data=arrays(cal,labels)
    keep=data[1]>=0
    y=data[1][keep][:120]
    rng=np.random.default_rng(SEED)
    x=np.stack([y,rng.normal(size=len(y)),rng.normal(size=len(y)),rng.integers(2,size=len(y))],1)
    s=parity.audit()
    for n in (3,5):
        for name in NAMES:
            m,_=make(x,n,.2,name,quick=True)
            for kind in ['aware','word','full']+(['unanimous'] if name=='rep' else []):
                a,t=simulate(x,m,np.arange(len(y)),10,kind)
                assert np.isfinite(a).all()
            for regime in ['pilot','deduct','realloc']:
                a,t=simulate(x,m,np.arange(len(y)),10,'full',16,regime,.2)
                assert abs(a[:,0].mean()-.2)<1e-12
            for analog in [True,False]:
                if name=='rep':simulate(x,make_awgn(x,m,analog),np.arange(len(y)),10)
    f=soundbank(3)
    write('sanity_check.json',dict(status='PASS',units=len(y),speech_shapes=[a.shape for a in f[0]],archive=s['archive'],max_abs_error=s['max_abs_error']))
if __name__=='__main__':sanity()
