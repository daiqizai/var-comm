from data import events, spans
import numpy as np
from pathlib import Path
import ctypes as ct
import os
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def engine():
    tmp = ROOT/'scripts'/('paths-%s.so'%os.getpid())
    try:
        subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC','scripts/paths.cpp',
                        '-o',str(tmp.relative_to(ROOT))],cwd=ROOT,check=True,
                       env=dict(os.environ,TMPDIR=str(ROOT)))
        f = ct.CDLL(str(tmp)).paths
        f.argtypes = [ct.c_int,ct.c_int]+[ct.c_void_p]*6
        f.restype = None
        return f
    finally:
        tmp.unlink(missing_ok=True)


def level(r):
    return np.clip(np.rint(4*r),np.where(r>=1,4,0),np.where(r>=1,255,3)).astype(int)


class HSMM:
    def __init__(self,train):
        self.solve = engine()
        rain = np.stack([x[:,3]>=1 for x in train])
        tag = np.where(rain,2,np.c_[rain[:,1:],np.zeros(len(train),bool)].astype(int))
        vals = np.stack(train)
        durations = [d for x in train for _,d,_ in events(x)]
        freq = np.bincount(durations,minlength=25)[1:]
        # Regularize the empirical duration law, avoiding zero hazards.
        mass = freq + .1
        hazard = mass / np.cumsum(mass[::-1])[::-1]
        p = (len(durations)+.5)/((~rain[:,:-1]).sum()+len(train)+1)
        self.prob = np.ascontiguousarray(np.c_[np.r_[1-p,hazard],np.r_[p,1-hazard]])
        self.prob[-1] = [1,0]
        self.mu,self.prec,self.logdet,self.pmf = [],[],[],[]
        for j in range(3):
            u = vals[tag==j]
            cov = np.cov(u[:,:3].T)+.25*np.eye(3)
            self.mu.append(u[:,:3].mean(0))
            self.prec.append(np.linalg.inv(cov))
            self.logdet.append(np.linalg.slogdet(cov)[1])
            counts = np.bincount(level(u[:,3]),minlength=256)+.01
            if j==2: counts[:4]=0
            else: counts[4:]=0
            self.pmf.append(counts/counts.sum())
        self.pmf = np.array(self.pmf)
        self.means = np.c_[self.mu,self.pmf@np.arange(256)/4]
        self.modes = np.c_[self.mu,self.pmf.argmax(1)/4]
        self.info = dict(dry_start_probability=p,duration_counts=freq.tolist(),
                         emission_means=self.means.tolist(),emission_modes=self.modes.tolist(),
                         train_events=len(durations))
        self.peak_cache = {}

    def infer(self,y,k=1):
        obs = np.isfinite(y[:,3])
        v = y[obs]
        e = np.ones((336,3))
        r = level(v[:,3])
        for j in range(3):
            diff = v[:,:3]-self.mu[j]
            e[obs,j] = self.pmf[j,r]*np.exp(-.5*(self.logdet[j]+((diff@self.prec[j])*diff).sum(1)))
        marg,first = np.zeros_like(e),np.zeros(336)
        seq,scores = np.zeros((k,336),np.uint8),np.full(k,-np.inf)
        self.solve(len(self.prob),k,*(a.ctypes.data for a in
                   [self.prob,e,marg,first,seq,scores]))
        assert np.isfinite(scores[0]) and np.max(abs(marg.sum(1)-1))<1e-8
        assert np.all(scores[1:]<=scores[:-1]+1e-9)
        seq = seq[np.isfinite(scores)]
        wet = seq[0]>0
        j = np.where(wet,2,np.r_[wet[1:],False].astype(int))
        mmse = marg@self.means
        mode = self.modes[j]
        mode[obs] = mmse[obs] = v
        return mode,mmse,marg[:,2],first,seq

    def candidates(self,y,seq):
        # Conditional mode of the peak given each state path and received marks.
        out = []
        for states in seq:
            ev = []
            for a,b in spans(states>0):
                v = y[a:b,3]
                v = v[np.isfinite(v)]
                known = int(round(4*max(v,default=0)))
                m = int(b-a-len(v))
                key = (known,m)
                if key not in self.peak_cache:
                    cdf = self.pmf[2].cumsum()**m
                    cdf[:known] = 0
                    self.peak_cache[key] = int(np.diff(cdf,prepend=0).argmax())
                ev.append((int(a),int(b-a),self.peak_cache[key]))
            out.append(tuple(ev))
        return out
