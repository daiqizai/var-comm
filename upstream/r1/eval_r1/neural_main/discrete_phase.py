"""Integer TBS supplement to the fixed-source continuous Theorem 1 diagram."""
import json
from pathlib import Path
import numpy as np
from fbl_phase_v2 import failure, outcomes, offsets, ppv, reference, LN2
from plh_policy_v2 import caps, split, nodes, phy


def smallest(n,bits):
    return next((i for i,c in enumerate(caps(n)) if c*8>=bits),None)


def discrete(src,grid):
    N = 1024
    n = N-phy.n_pilot(N)
    B,th,A,L = (grid[k] for k in ('B','theta','A','L'))
    lf = np.log(src['D0'])-LN2*src['beta']*B
    m = smallest(n,B+32)
    irs = []
    for peak in range(N,1361,8):
        total = peak-phy.n_pilot(peak)
        n1 = split(total,.75)
        irs.append([peak,n1,total,smallest(n1,B+32)])
    peak,ni,nd,mi = np.asarray(irs).T[:,:,None]
    plhs = []
    for n1 in range(n//2,n,8):
        mb = smallest(n1,th*B+32)
        md = smallest(n-n1,(1-th)*B+32)
        if None not in (mb,md):
            plhs.append([n1,mb,md])
    n1,mb,md = np.asarray(plhs).T[:,:,None]
    kb = 8*np.array([caps(i)[j] for i,j,_ in plhs])[:,None]
    kd = 8*np.array([caps(n-i)[j] for i,_,j in plhs])[:,None]
    ki = 8*np.array([caps(i)[j] for _,i,_,j in irs])[:,None]
    off = offsets()
    z,w = reference()
    rows,errors,mono_errors = [],[],[]
    for r in grid['points']:
        mu,sigma = r['mu'],r['sigma']
        g = mu+sigma*z
        def values(g,w):
            sg = ppv(g,8*caps(n)[m],n,off[m,0]) @ w
            ei,hi = failure(g,ki,ni,nd,off[mi,0],off[mi,1])
            eb,hb = failure(g,kb,n1,n,off[mb,0],off[mb,1])
            h,b,f = outcomes(eb,hb,ppv(g,kd,n-n1,off[md,0]),w)
            return sg,ei@w,hi@w,eb@w,h,b,f
        s,e,a,p,h,b,f = ref = values(g,w)
        gg,ww,_ = nodes(mu,sigma)
        errors.append(max(float(np.max(abs(y-x))) for x,y in zip(ref,values(gg,ww))))
        mono_errors.append(abs(ppv(gg,B+32,grid['N'],off[grid['m'],0])@ww-r['single']['hold']))
        # Every triple retains its own exact first TB. Time-share adjacent peaks
        # only when the discrete charge crosses the equality between them.
        charge = peak.ravel()-(nd-ni).ravel()*(1-e)
        opts = []
        for i,(u,v) in enumerate(zip(charge,charge[1:])):
            if min(u,v)<=N<=max(u,v):
                alpha = 0 if v==u else (N-u)/(v-u)
                opts.append(((1-alpha)*a[i]+alpha*a[i+1],i,alpha))
        ir,i,alpha = min(opts)
        j = int(np.argmin(h*A+b*L))
        cost = h[j]*A+b[j]*L
        rows.append(dict(mu=mu,sigma=sigma,single=dict(hold=s,logD=lf+A*s,mcs=m,charge=N),
             ir=dict(hold=ir,logD=lf+A*ir,actions=irs[i:i+2],upper_weight=alpha,
                     charge=(1-alpha)*charge[i]+alpha*charge[i+1]),
             plh=dict(hold=h[j],base=b[j],full=f[j],first_bler=p[j],logD=lf+cost,
                      n1=plhs[j][0],mcs_base=plhs[j][1],mcs_detail=plhs[j][2],
                      bits_base=kb[j,0],bits_detail=kd[j,0],charge=N),
             dominates=(cost+1e-10<A*min(s,ir) and h[j]+1e-10<min(s,ir)),
             strict=(cost<A*min(s,ir) and h[j]<min(s,ir))))
    return dict(N=N,n_data=n,points=rows,ir_fields=['peak','n1','n_data','mcs'],
                hybrid_max_abs_error=max(errors),hybrid_continuous_single_max_error=max(mono_errors),
                max_charge_error=max(abs(r['ir']['charge']-N) for r in rows))


def supplement():
    p = Path('fbl_theory_v2.json')
    d = json.loads(p.read_text())
    g = d['integer_grid'] = discrete(d['source'],d['grid'])
    assert g['max_charge_error']<1e-8 and g['hybrid_continuous_single_max_error']<.003
    p.write_text(json.dumps(d,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
    m = Path('theory_summary_v2.md')
    header = '## Integer TBS check'
    lines = [m.read_text().split(header)[0].rstrip(),'',header,'',
        'This second grid uses the same source and a 1,024 RE ceiling including 72 pilots. '
        'Each packet adds a 32-bit header and takes the smallest MCS that fits. '
        'All PPV inputs use 8 × the arena byte capacity, including padding. '
        'PLH tests all 8-RE splits with η ≥ 0.5, with the same padded Base TB over 952 RE after a NACK. '
        'IR uses the nearest 8-RE first slot to 75% of each candidate data grant. '
        'The comparison takes the lowest hold among adjacent peak pairs from 1,024 through 1,360 in steps of 8 '
        'whose mixture gives exactly 1,024 expected RE with pilots. '
        'This theoretical mixture is separate from the fixed per-regime matched grants in the video experiment.',
        '',f"Maximum IR charge residual {g['max_charge_error']:.3g} RE. "
        'The online rule uses GH15 through σ = 0.25 dB and a 0.1 dB grid out to ±7σ thereafter. '
        f"Maximum error on the original single-shot grid is {g['hybrid_continuous_single_max_error']:.6g}. "
        f"Across all integer-grid candidates and outcome probabilities it is {g['hybrid_max_abs_error']:.6g}.",
        '',f"Robust wins total {sum(r['dominates'] for r in g['points'])}/494. "
        f"Strict wins total {sum(r['strict'] for r in g['points'])}/494.",'',
        '| μ | Robust winning σ values |','|---:|---|']
    for mu in range(19):
        vals=[str(r['sigma']) for r in g['points'] if r['mu']==mu and r['dominates']]
        lines.append(f"| {mu} | "+(', '.join(vals) or '—')+' |')
    m.write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    supplement()
