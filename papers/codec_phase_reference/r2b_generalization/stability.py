"""Post hoc calibration resampling. No influence on the original manifest."""
import numpy as np
def probe_variability(dev,seed,reps):
    rng=np.random.default_rng(seed)
    w=rng.multinomial(150,[1/150]*150,size=reps)/150
    out={}
    for key,v in dev.items():
        def ratios(name):
            x=np.array(v[name]['values'])
            a=w@x.mean(1)
            s=np.sqrt(np.maximum(w@(x*x).mean(1)-a*a,0))
            return np.divide(a,s,out=np.zeros_like(a),where=s>0)
        p=ratios('delta_J_pi')
        k=ratios('curvature')
        b=np.where(k<1,'pilot8',np.where(p<1,'sign2','blind'))
        out[key]=dict(pi_ci95=np.quantile(p,[.025,.975]).tolist(),kappa_ci95=np.quantile(k,[.025,.975]).tolist(),
                     policy_agreement=float((b==v['prediction']['policy']).mean()))
    return out
