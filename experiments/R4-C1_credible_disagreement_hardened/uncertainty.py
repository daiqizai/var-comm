"""Supplementary inference with no role in gate selection."""
from seal import *
from analysis import boot,csvfile
from records import read
from codec import NAMES
from scipy.stats import t
import numpy as np
def supplementary(data,summary):
    rows=[]
    for r in summary['core']:
        a=data[f"exact/128/{r['code']}/{r['n']}"]
        if r['star'] is None:continue
        j=[.48,.44,.38,.30,.20,.10,.02].index(r['star'])
        for i,local in enumerate(['binary','continuous']):
            z=a[:,i,j,3]-a[:,2,j,3]
            m=z.mean();se=z.std(ddof=1)/np.sqrt(len(z))
            p1=t.sf((m+.005)/max(1e-20,se),len(z)-1)
            p2=t.cdf((m-.005)/max(1e-20,se),len(z)-1)
            h=t.isf(.05,len(z)-1)*se
            rows.append(dict(n=r['n'],code=r['code'],local=local,star=r['star'],gain=m,se=se,ci90_low=m-h,ci90_high=m+h,
                p_lower=p1,p_upper=p2,tost=bool(max(p1,p2)<.05),bonferroni_p=min(1.,12*max(p1,p2))))
    csvfile('tost',rows)
    rows=[]
    for L in [1,10,50,200]:
        vectors=[];tests=[]
        for n in [3,5]:
            for match in [0,1]:
                def risk(code,kind='full',regime='base',M=0):
                    return data[f'block/random/{n}/{L}/{regime}/{M}/{match}/{code}/{kind}'][:,2]
                for code in NAMES:
                    for M in [0,8,16,32]:
                        aware=risk(code,'aware') if not M else risk(code,'full','pilot',M)
                        blind=risk(code) if not M else risk(code,'full','realloc',M)
                        tests.append(dict(n=n,L=L,code=code,M=M,matched=match,contrast='equal_payload' if not M else 'reallocated'))
                        vectors.append(blind-aware)
                        if M and M<=n*L and not match:
                            tests.append(dict(n=n,L=L,code=code,M=M,matched=match,contrast='deduct'))
                            vectors.append(risk(code)-risk(code,'full','deduct',M))
                if not match:
                    for code in ['bpsk','analog']:
                        tests.append(dict(n=n,L=L,code=code,M=0,matched=match,contrast='AWGN'))
                        vectors.append(risk(code)-risk(code,'aware'))
        X=np.stack(vectors,1);mu=X.mean(0)
        sd=X.std(0,ddof=1)/np.sqrt(len(X))
        D=boot(X)
        # One max statistic over all scheduled contrasts of this length,
        # with alpha/4 across lengths to avoid treating nested blocks as independent.
        critical=np.quantile(np.max((D-mu)/np.maximum(sd,1e-14),1),1-.05/4)
        for j,r in enumerate(tests):
            r.update(blocks=len(X),gain=mu[j],se=sd[j],critical=critical,lower=mu[j]-sd[j]*critical)
            rows.append(r)
    csvfile('grid_intervals',rows)
if __name__=='__main__':
    install('uncertainty_access.json')
    supplementary(read()[0],json.load(open('summary.json')))
