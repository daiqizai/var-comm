"""Estimate conditional template power in a normalized clean codeword cache.

Inputs: original track3_copulapilot/cache/k32/<dataset>.pt (PyTorch), or NPZ
with key 'x' of shape [N,...] real or complex. Each row must be an independent
source and have approximately 4096 total squared energy. For actual discrete
receiver metadata, pass --strata ids.npy with one integer label per source.
An unconditional estimate cannot rule out a template conditioned on exact RMS.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def measure(x, labels=None, seed=42):
    n = len(x)
    x = np.asarray(x).reshape(n,-1)
    if np.iscomplexobj(x):
        x = np.concatenate((x.real,x.imag),axis=1)
    x = x.astype(np.float64)
    if not np.isfinite(x).all() or n<2:
        raise ValueError("Need finite vectors for at least two independent images.")
    power = np.sum(x*x,axis=1)
    if not np.allclose(power,4096,rtol=0.02):
        raise ValueError("Expected normalized Track 5A codewords with energy 4096.")
    if labels is None:
        labels = np.zeros(n,dtype=int)
    if labels.shape!=(n,) or not np.issubdtype(labels.dtype,np.integer):
        raise ValueError("Need one integer stratum per source.")
    rng = np.random.default_rng(seed)
    groups = []
    for s in np.unique(labels):
        ix = rng.permutation(np.flatnonzero(labels==s))
        k = len(ix)
        if k<2:
            raise ValueError("A stratum has fewer than two independent images.")
        y = x[ix]
        a,b = np.array_split(y,2)
        split = a.mean(0) @ b.mean(0)
        total = y.sum(0)
        # Average over all ordered pairs of different samples (U-statistic).
        energy = (total@total - power[ix].sum())/(k*(k-1))
        groups.append(dict(label=int(s),n=k,cross_split=float(split),all_pairs=float(energy)))
    def ratio(key):
        return 100*sum(t["n"]*t[key] for t in groups)/(n*4096)
    return dict(n=n,mean_energy=float(power.mean()),split_percent=ratio("cross_split"),
                all_pairs_percent=ratio("all_pairs"),groups=groups,
                note="Estimates can be negative. Compare only under matching receiver metadata.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--data",type=Path)
    g.add_argument("--self-test",action="store_true")
    p.add_argument("--strata",type=Path)
    p.add_argument("--db",type=int,choices=(4,7,10),default=4)
    args = p.parse_args()
    if args.self_test:
        # Constant template and mutually orthogonal residuals, exact energy.
        z = np.column_stack([np.ones(10)*np.sqrt(.02),np.eye(10)*np.sqrt(.98)])*64
        for lab in (None,np.repeat([0,1],5)):
            r = measure(z*1j,lab)
            assert np.isclose(r["split_percent"],2) and np.isclose(r["all_pairs_percent"],2)
        print("PASS: 2 percent template, real inner product and strata (synthetic CPU test).")
        return
    if args.data.suffix == ".pt":
        import torch
        data = torch.load(args.data,map_location="cpu",weights_only=True)
        x = data[args.db][0].cpu().numpy()
    else:
        with np.load(args.data,allow_pickle=False) as d:
            x = d["x"]
    strata = np.load(args.strata,allow_pickle=False) if args.strata else None
    r = measure(x,strata)
    r["stratified"] = strata is not None
    print(json.dumps(r,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
