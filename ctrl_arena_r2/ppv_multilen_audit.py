"""Independent rank-2 AWGN link trials with frozen RV0 and combined offsets."""
import json
from pathlib import Path
from multiprocessing import Pool
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri
from arena_r1 import phy_r1 as phy
from neural_r1.fbl_theory import ppv, offsets, MCS

HERE = Path(__file__).resolve().parent
CACHE = HERE / 'runtime/ppv'
PAIRS = [(256,128),(384,128),(512,256),(1024,512),(2048,680)]
assert MCS == phy.M


def experiment(job):
    n1,n2,m = job
    path = CACHE / f'{n1}_{n2}_{m}.json'
    if path.exists():
        return json.loads(path.read_text())
    payload_rng, pilot, test = [np.random.default_rng(s) for s in
                                np.random.SeedSequence([20261216,*job]).spawn(3)]
    s = 2*n1
    data = payload_rng.bytes(phy.cap(m,s))
    bits = 8*len(data)
    q = MCS[m][0]
    const,label = phy.book(q)
    # Same fixed TB per curve as R1. Rate matching includes segmented TBs.
    def prepare(extra):
        cw = phy.encodebits(data,m,s,2,True,extra)
        mask = phy.scramble(len(cw))
        a = (cw^mask).reshape(-1,q//2,2).transpose(0,2,1)
        iq = const[a @ (1 << np.arange(q//2-1,-1,-1))]
        return iq,1.-2.*mask
    a,b = prepare(0),prepare(n2)
    def llr(rng,block,noise):
        iq,sign = block
        y = iq + rng.normal(size=iq.shape)*np.sqrt(noise/2)
        # Max-log PAM marginal distance. Constellation subsets are small.
        dist = [(y-c)**2 for c in const]
        def minimum(col,bit):
            subset = [d for d,i in zip(dist,col) if i==bit]
            v = subset[0]
            for d in subset[1:]:
                v = np.minimum(v,d)
            return v
        ll = np.stack([minimum(col,1)-minimum(col,0) for col in label.T],axis=1)
        return ll.ravel()*sign/noise
    rows = []
    for ir in (False,True):
        n = n1+n2*ir
        off = offsets()[m,int(ir)]
        def point(db,rng,count):
            noise = 10**(-db/10)
            errors = 0
            for _ in range(count):
                v = llr(rng,a,noise)
                w = llr(rng,b,noise) if ir else None
                got,ok,_ = phy.decodebits(v,m,s,2,n2 if ir else 0,w)
                errors += int(not ok or got!=data)
            return errors
        def pred(db):
            return float(ppv(db,bits,n,off))
        center = brentq(lambda db: pred(db)-.05,-25,40)
        # Independent scouting for the 5% region. No adjustment of predictions.
        lo,hi = center-3,center+3
        for _ in range(7):
            mid = (lo+hi)/2
            if point(mid,pilot,48)>=3:
                lo = mid
            else:
                hi = mid
        # Local probit slope from scouting samples, with a conservative width floor.
        mid = (lo+hi)/2
        width = np.clip(7/np.sqrt(n1),.16,.55)
        scout = np.array([mid-width,mid,mid+width*.5])
        freq = np.array([point(x,pilot,96) for x in scout])
        z = ndtri((freq+.5)/97)
        sd = np.clip(-1/min(-.01,np.polyfit(scout-mid,z,1)[0]),width*.5,width*1.8)
        anchor = np.median(scout+sd*z)
        grid = anchor-sd*ndtri([.20,.10,.06,.03,.015,.005])
        for db in grid:
            errors = point(db,test,400)
            rows.append(dict(n1=n1,n2=n2,m=m,ir=ir,tbs_bits=bits,db=db,trials=400,
                             errors=errors,bler=errors/400,ppv=pred(db)))
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(rows))
    tmp.replace(path)
    print(job,flush=True)
    return rows


def score(rows):
    y,p = np.array([(r['bler'],r['ppv']) for r in rows]).T
    band = (.01<=y)&(y<=.10)
    return dict(points=len(y),mae=np.abs(y-p).mean(),
                r2=1-((y-p)**2).sum()/((y-y.mean())**2).sum(),
                band_points=int(band.sum()),
                log10_rmse=float(np.mean(np.log10(p[band]/y[band])**2)**.5) if band.any() else None)


def main():
    CACHE.mkdir(exist_ok=True,parents=True)
    jobs = [(a,b,m) for a,b in reversed(PAIRS) for m in reversed(range(13))]
    with Pool(10) as pool:
        rows = sum(pool.map(experiment,jobs,chunksize=1),[])
    assert len(rows)==780 and all(r['trials']==400 for r in rows)
    def report(rs):
        return dict(all=score(rs),rv0=score([r for r in rs if not r['ir']]),
                    combined=score([r for r in rs if r['ir']]))
    assert all(any(.01<=r['bler']<=.10 for r in rows if
                   (r['n1'],r['n2'],r['m'],r['ir'])==(a,b,m,ir))
               for a,b,m in jobs for ir in (False,True))
    result = dict(trials_scored=400*len(rows),curves=130,curves_in_band=130,
                  measured_waterfall=report([r for r in rows if .005<=r['bler']<=.20]),
                  calibration=[756,252],offsets_db=offsets().tolist(),
                  protocol='400 fresh noise trials per point, fixed random TB per MCS/pair. Independent scouting, no refit. Unconditional combined RV0+RV2. Band defined by measured BLER, inclusive 0.01..0.10.',
                  overall=report(rows),pairs={f'{a}+{b}':report([r for r in rows if r['n1']==a]) for a,b in PAIRS},
                  by_mcs={m:report([r for r in rows if r['m']==m]) for m in range(13)},rows=rows)
    (HERE/'ppv_audit_r2.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
