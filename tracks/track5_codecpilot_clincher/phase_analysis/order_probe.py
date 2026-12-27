"""Order diagnostics for a four-block, eight-phase Codec-as-Pilot score table.

Run --self-test with NumPy on CPU. --npz reads an existing table. --repo calls
the real Track 5 projector and needs its original CUDA environment and caches.
Only --repo accesses model assets. No fits, no weight updates, no RGB labels.
Reports are coarse-grid diagnostics, not continuous 12-step decoder results.
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import numpy as np

M = 8
GRID = np.arange(M) * (2*np.pi/M)
ALL = np.indices((M,)*4).reshape(4,-1).T
ORDERS = list(itertools.permutations(range(4)))


def choose(table, order=(0,1,2,3), style="fixed", seed=42):
    """Truth-free. All search decisions depend on table values only."""
    q = np.zeros(4,dtype=int)
    rng = np.random.default_rng(seed)
    if style=="random_start":
        q = rng.integers(M,size=4)
    for position, b in enumerate(order):
        others = list(order[position+1:])
        trial = np.tile(q,(M,1))
        trial[:,b] = np.arange(M)
        if style in ("paired","independent") and others:
            # Resample the not-yet-set coordinates before each decision.
            trial[:,others] = rng.integers(M,size=len(others))
            second = trial.copy()
            if style=="paired":
                second[:,others] = (trial[:,others]+M//2)%M
            else:
                second[:,others] = rng.integers(M,size=len(others))
            cost = (table[tuple(trial.T)] + table[tuple(second.T)])/2
        else:
            cost = table[tuple(trial.T)]
        q[b] = np.argmin(cost)
    return q


def first_block(table, b, ok):
    """All 8^3 contexts for scoring coordinate b first. Others are not estimated."""
    a = np.moveaxis(table,b,0)
    h = a - a.mean(axis=0,keepdims=True)
    h2 = np.roll(h, (4,4,4), axis=(1,2,3))
    mu = h.mean(axis=(1,2,3),keepdims=True)
    def norm2(x):
        return np.mean(np.sum(x*x,axis=0))
    v = norm2(h-mu)
    vp = norm2((h+h2)/2-mu)
    assert np.isclose(vp, v-norm2(h-h2)/4,atol=1e-12,rtol=1e-10)
    mean = mu.ravel()
    margin = mean[~ok].min()-mean[ok].min()
    return dict(margin=float(margin), V=float(v), V_pair=float(vp),
                ratio=float(vp/v) if v>1e-20 else None,
                single_error=float((~ok[h.argmin(axis=0)]).mean()),
                pair_error=float((~ok[(h+h2).argmin(axis=0)]).mean()),
                pair_bound=min(1.,float(2*vp/margin**2)) if margin>0 else None)


def report(grid,truth,seed=42):
    a = np.asarray(grid,dtype="float64")
    y = np.asarray(truth,dtype="float64")
    if a.shape != (M,)*4 or y.shape != (4,) or not (np.isfinite(a).all() and np.isfinite(y).all()):
        raise ValueError("Expected finite scores[8,8,8,8] and phase_rad[4].")
    diff = np.abs(np.angle(np.exp(1j*(GRID[None,:]-y[:,None]))))
    ok = diff < np.pi/4
    good = ok[np.arange(4),ALL].all(axis=-1)
    scores = a.ravel()
    best = a.min()
    margin = scores[~good].min()-scores[good].min()
    def evaluate(q):
        q = np.asarray(q,dtype=int)
        err = diff[np.arange(4),q]
        return dict(q=q.tolist(), bad=(err>=np.pi/4).astype(int).tolist(),
                    cost=float(a[tuple(q)]), regret=float(a[tuple(q)]-best))
    sweeps = {"".join(map(str,p)):evaluate(choose(a,p)) for p in ORDERS}
    failed = np.array([sweeps["".join(map(str,p))]["bad"] for p in ORDERS])
    by_step = np.take_along_axis(failed,np.asarray(ORDERS),axis=1)
    results = dict(grid_margin=float(margin),minimum=evaluate(np.unravel_index(a.argmin(),a.shape)),
                   by_physical_block=failed.sum(0).tolist(),by_search_step=by_step.sum(0).tolist(),
                   n_bad_orders=int(failed.any(axis=1).sum()),orders=sweeps,
                   first_coordinate=[first_block(a,b,ok[b]) for b in range(4)])
    for style in ("paired","independent","random_start"):
        trials = [evaluate(choose(a,style=style,seed=seed+j)) for j in range(64)]
        results[style] = dict(bad_frames_of_64=sum(any(x["bad"]) for x in trials),
                              mean_regret=float(np.mean([x["regret"] for x in trials])))
    # Reverse revisit: do not rescore the last decision before touching another block.
    q = choose(a)
    for b in (2,1,0):
        options = np.tile(q,(M,1))
        options[:,b] = np.arange(M)
        q[b] = int(a[tuple(options.T)].argmin())
    results["reverse_revisit"] = evaluate(q)
    # Use only cycle scores to choose a sign pattern. Inspect coverage separately.
    q = choose(a)
    results["sign_recheck"] = {}
    for width in (1, 2, 3, 4):
        offsets = np.zeros((2**width,4),dtype=int)
        offsets[:,:width] = np.array(list(itertools.product((0,M//2),repeat=width)))
        candidates = (q[None,:]+offsets)%M
        costs = a[tuple(candidates.T)]
        chosen = evaluate(candidates[costs.argmin()])
        chosen["covered_offline"] = bool(ok[np.arange(4),candidates].all(1).any())
        results["sign_recheck"][width] = chosen
    return results


def collect(root,name,db,index,batch):
    """Track 5A only. Reconstruct the whole batch to preserve the upstream RNG."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device and the original Track 5 assets are required.")
    root = root.resolve()
    sys.path[:0] = [str(root/"tracks"/"track5_codecpilot_clincher"),str(root/"src")]
    from protocol import inputs, SWIN_DATA, load
    from optimize import Projection
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    data = load(SWIN_DATA/(name+".pt"))
    with torch.no_grad():
        model = Projection()
        assert model.ids.tolist() == list(data["ids"])
        r,rms,truth,_ = inputs(name,db,data,False)
        if not 0<=index<len(r):
            raise ValueError("Index outside the specified split")
        values = []
        for start in range(0,len(ALL),batch):
            points = torch.as_tensor(GRID[ALL[start:start+batch]],device=r.device,dtype=r.real.dtype)
            n = len(points)
            loss = model.loss(r[index:index+1].expand(n,*r.shape[1:]).contiguous(),
                              rms[index:index+1].expand(n,*rms.shape[1:]).contiguous(),
                              db,points,torch.zeros_like(points))
            values.append(loss.cpu().numpy())
    return np.concatenate(values).reshape((M,)*4), truth[index].cpu().numpy()


def self_test():
    # Synthetic analytic losses. Their accuracy is not a measurement on SwinJSCC.
    goal = np.array([4,4,4,4])
    angles = GRID[ALL]-GRID[goal]
    unary = (1-np.cos(angles)).sum(1)
    edge = sum(1-np.cos(angles[:,i]-angles[:,j]) for i,j in ((0,1),(1,2),(2,3)))
    shape = (M,)*4
    assert report(unary.reshape(shape),GRID[goal])["n_bad_orders"]==0
    assert abs(report(edge.reshape(shape),GRID[goal])["grid_margin"])<1.e-10
    g = (unary + 2*edge).reshape(shape)
    x = report(g,GRID[goal])
    assert x["grid_margin"]>0 and any(x["orders"]["0123"]["bad"])
    assert x["paired"]["bad_frames_of_64"]==0
    assert max(p["ratio"] for p in x["first_coordinate"])<1e-10
    even = (unary+np.cos(2*(angles[:,0]-angles[:,1]))).reshape(shape)
    assert abs(first_block(even,0,np.arange(M)==4)["ratio"]-1)<1e-10
    rng=np.random.default_rng(15)
    arbitrary = rng.random(shape)
    y = report(arbitrary,rng.uniform(-3,3,4))
    for row in y["first_coordinate"]:
        if row["pair_bound"] is not None:
            assert row["pair_error"] <= row["pair_bound"] + 1e-10
    print("PASS: separable, ambiguous, coupled, even-harmonic and random score tables (CPU only).")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    z=p.add_mutually_exclusive_group(required=True)
    z.add_argument("--self-test",action="store_true")
    z.add_argument("--npz",type=Path)
    z.add_argument("--repo",type=Path)
    p.add_argument("--dataset",choices=("coco","imagenet","kodak"),default="coco")
    p.add_argument("--db",type=int,choices=(4,7,10),default=4)
    p.add_argument("--index",type=int,default=0)
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--save",type=Path,help="New .npz file for one GPU replay")
    args=p.parse_args()
    if args.self_test:
        self_test()
        return
    if args.npz:
        with np.load(args.npz,allow_pickle=False) as f:
            scores,truth = f["scores"], f["phase_rad"]
    else:
        if args.batch<1: p.error("--batch must be positive")
        if args.save and (args.save.exists() or args.save.suffix!=".npz"):
            p.error("--save should point to a new .npz file")
        scores,truth = collect(args.repo,args.dataset,args.db,args.index,args.batch)
        if args.save:
            with args.save.open("xb") as out:
                np.savez_compressed(out,scores=scores,phase_rad=truth,dataset=args.dataset,
                                    db=args.db,index=args.index)
    print(json.dumps(report(scores,truth),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
