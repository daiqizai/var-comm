"""Before encoding, compute analytic transport ceilings (no language guesses)."""
import itertools,math
import numpy as np
from wire import CHANNELS,K,P,SIZE,count
from language import CATS

GROUPS = ['all','R','OOV','low',*CATS,*(c+'_'+s for c in CATS for s in ('R','OOV','low'))]
def groups(st,cats):
    if not cats:
        return []
    suffix = [st,'low'] if st in ('R','OOV') else []
    return ['all',*suffix,*cats]+[c+'_'+s for c in cats for s in suffix]

def touches(tokens):
    slots = {}
    for d,_,a,b,w,st,cats,_ in tokens:
        if cats:
            for i in range(a//P,(b-1)//P+1):
                slots.setdefault(i,[]).append((a,b,st))
    return slots

def capacity(data,tokens,blocks):
    slots = touches(tokens)
    n = math.ceil(len(data)/P)
    stats = {}
    for g in GROUPS:
        spans = [(a,b) for _,_,a,b,_,st,cats,_ in tokens if g in groups(st,cats)]
        packets = set(i for a,b in spans for i in range(a//P,(b-1)//P+1))
        stats[g] = dict(tokens=len(spans),bytes=sum(b-a for a,b in spans),
                        packets=len(packets),packet_fraction=len(packets)/n)
    # Relax competition across rows and count incident targets for each
    # repaired packet. Maximize each 3-source Cauchy row exactly.
    bounds = {}
    triples = np.array(list(itertools.combinations(range(K),3)),dtype=np.int32).T
    for ch,(p,L) in CHANNELS.items():
        rho = 0 if L==1 else 1-1/(L*(1-p))
        z = rho**np.arange(K+6)
        gg,gb,bg,bb = 1-p+p*z,p*(1-z),(1-p)*(1-z),p+(1-p)*z
        for budget in (1,2):
            for g in ('all','R','OOV','low'):
                spans = [(a,b) for _,_,a,b,_,st,cats,_ in tokens if g in groups(st,cats)]
                denom = sum(1-(1-p)*gg[1]**((b-1)//P-a//P) for a,b in spans)
                rs = compact = 0.
                for bid,feats in enumerate(blocks):
                    base = bid*K
                    k = min(K,n-base)
                    r = count(k,budget)
                    if not r:
                        continue
                    wt = np.array([sum(g=='all' or st==g or (g=='low' and st in ('R','OOV'))
                                       for _,_,st in slots.get(base+i,())) for i in range(k)])
                    if not wt.sum():
                        continue
                    if L==1:
                        rs += sum(sorted(wt)[-3*r:])*p*(1-p)**3
                    else:
                        # For i<j<h<check, sum BGGG, GBGG, GGBG events.
                        i,j,h = triples[:,triples[2]<k] if k<K else triples
                        x,y = j-i,h-j
                        v = wt[i]*p*bg[x]*gg[y]+wt[j]*(1-p)*gb[x]*bg[y]
                        u = wt[h]*(1-p)*gg[x]*gb[y]
                        for row in range(r):
                            rs += float((v*gg[k+row-h]+u*bg[k+row-h]).max())
                    # DP maximizes incident-target credits over complete
                    # serialized sender records. A split token can earn
                    # multiple credits, giving an upper bound on full repair.
                    dp = np.zeros(P+1)
                    for i,t,x,_,_ in feats:
                        a = (base+i)*P+t
                        m = sum(a<end and a+len(x)>start and
                                (g=='all' or st==g or (g=='low' and st in ('R','OOV')))
                                for start,end,st in slots.get(base+i,()))
                        if m:
                            cost = 3+len(x)
                            prob = p*(1-bb[k-i]*(bb[1] if r==2 else 1))
                            dp[cost:] = np.maximum(dp[cost:],dp[:-cost]+m*prob)
                    compact += float(dp[-1])
                bounds[f'{ch}/{budget}/{g}'] = dict(expected_touched=denom,
                    packet_credit=rs,compact_credit=compact,
                    packet_Q_upper=min(1.,rs/denom) if denom else None,
                    compact_Q_upper=min(1.,compact/denom) if denom else None)
    return dict(source_packets=n,source_bytes=64*n,utf8_bytes=len(data),padding=n*P-len(data),
                targets=stats,transport_bounds=bounds)
