"""Moment witnesses of angle information from existing data, NumPy + audit_phase.py.
Run python phase_information.py [track5_codecpilot_clincher.json].
The population inequalities do not automatically hold for finite-sample plug-in
estimates. The intervals describe resampling source images, not repeat fading.
"""
import sys, math, json
import numpy as np
from audit_phase import DB, METHOD, COARSE, REF, tensor, errors, load


def pilot_frame(k, rho, deg):
    # Conditional on one shared SNR; all four independent pilot means within tolerance.
    # Gauss-Legendre integration over standard normal in-phase noise, tails < 2e-26.
    z, w = np.polynomial.legendre.leggauss(144)
    mu = math.sqrt(2*k*rho)
    lo, hi = max(-11.,-mu), 11.
    t = (hi-lo)*z/2+(hi+lo)/2
    factor = math.tan(math.radians(deg))/math.sqrt(2)
    v = np.array([math.erf(factor*(mu+i)) for i in t])
    prob = (hi-lo)/2 * np.sum(w*np.exp(-t*t/2)*v)/math.sqrt(2*math.pi)
    if deg==45:
        check = (math.erfc(-math.sqrt(k*rho/2))/2)**2
        assert abs(prob-check) < 1.e-10
    return prob**4


def estimate(e, rho, counts):
    # Random observed block index, all remaining phases marginalized.
    cols = [(np.abs(e)<np.pi/2).mean(1)]
    harmonics = (1,2,4,8)
    for m in harmonics:
        cols.extend([(m*np.cos(m*e)).mean(1), (np.sin(m*e)**2).mean(1)])
    by_image = np.column_stack(cols)
    moments = np.vstack([by_image.mean(0), counts @ by_image / len(e)])
    def triple(a):
        return [float(a[0]),*np.percentile(a[1:],[2.5,97.5]).tolist()]
    res = {'half_turn_test_accuracy':triple(moments[:,0]),
           'tv_witness':triple(2*moments[:,0]-1)}
    for j,m in enumerate(harmonics):
        num = moments[:,2*j+1]
        den = moments[:,2*j+2]
        if np.any(den<1.e-14):
            raise ValueError("Degenerate harmonic moment")
        res['m'+str(m)] = dict(cosine=triple(num/m), sine_sq=triple(den),
                               fisher_witness_in_unit_pilots=triple(num**2/den/(2*rho)))
    return res


def main():
    a = load(sys.argv[1] if len(sys.argv)>1 else None)['A']
    n = [v['overall']['n_images'] for v in a['datasets'].values()]
    rng = np.random.default_rng(20261227)
    counts = np.concatenate([rng.multinomial(k,np.ones(k)/k,size=5000) for k in n],axis=1)
    out = dict(ref=REF, note="Triples are plug-in, bootstrap p2.5 and p97.5. Not confidence guarantees.")
    for key in (COARSE,METHOD):
        e = tensor(a,lambda x:errors(x,key))
        assert e.shape==(374,3,4)
        out[key] = {str(db):estimate(e[:,j],10**(db/10),counts) for j,db in enumerate(DB)}
    # This implication requires a deterministic conditional template plus a
    # jointly block-rotation-invariant payload. It is not a measured power.
    out["template_only_null_required_percent_of_power_m2"] = {
        str(db):[k*100/1024 for k in
                  out[METHOD][str(db)]["m2"]["fisher_witness_in_unit_pilots"]]
        for db in DB}
    out['pilot_only_ideal_frame'] = {k:{deg:float(np.mean([
        pilot_frame(k,10**(db/10),deg) for db in DB])) for deg in (45,10)}
        for k in (1,2,4,8,16)}
    print(json.dumps(out,indent=2,allow_nan=False))


if __name__ == '__main__':
    main()
