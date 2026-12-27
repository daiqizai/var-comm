"""Cheap coarse sign recheck for the pinned Track 5A run.
python sign_probe.py --self-test                 # synthetic CPU check
python sign_probe.py --repo /path/to/branch --width 2 > sign2.json
The GPU replay uses each saved coarse estimate. It recomputes the incumbent for
a precision check. Deployment reuses that incumbent, so only 2**width-1 new
scores are required. There is no Adam or image reconstruction in the statistics.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from audit_phase import DB, COARSE, REF, load as read_audit


def hypotheses(q, width):
    """q is a vector of four coarse angles per frame, in radians."""
    offset = np.zeros((2**width,4), dtype=int)
    offset[:,:width] = (np.arange(2**width)[:,None] >> np.arange(width)) & 1
    idx = np.rint(q/(np.pi/4)).astype(int)
    cand = ((idx[:,None,:]+4*offset[None,:,:])%8) * (np.pi/4)
    assert np.allclose(cand[:,0,:],q,rtol=1.e-6,atol=1.e-6)
    return cand


def select(scores):
    # Incumbent is candidate 0, so exact ties keep the original solution.
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite cycle cost")
    return np.argmin(scores,axis=1)


def evaluate(cand, scores, truth):
    idx = select(scores)
    e = np.abs(np.angle(np.exp(1j*(cand-truth[:,None,:]))))
    bad = np.any(e>=np.pi/4,axis=2)
    original = bad[:,0]
    final = bad[np.arange(len(idx)),idx]
    return dict(frames=len(idx), before=int(original.sum()), after=int(final.sum()),
                rescued=int(np.sum(original & ~final)), harmed=int(np.sum(~original & final)),
                changed=int((idx!=0).sum()), rescuable=int((original & (~bad).any(1)).sum()))


def replay(args):
    root = args.repo.resolve()
    source = read_audit(root/"results"/"track5_codecpilot_clincher.json")["A"]["datasets"]
    sys.path[:0] = [str(root/"tracks"/"track5_codecpilot_clincher"),str(root/"src")]
    import torch
    from protocol import SWIN_DATA, inputs, load
    from optimize import Projection
    if not torch.cuda.is_available():
        raise RuntimeError("The original Track 5 GPU environment and weights are required")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    import contextlib
    with torch.no_grad(), contextlib.redirect_stdout(sys.stderr):
        model = Projection()
        groups = []
        for name in ([args.dataset] if args.dataset else source):
            data = load(SWIN_DATA/(name+".pt"))
            assert model.ids.tolist()==list(data["ids"])
            for db in ([args.db] if args.db else DB):
                print(name,db,file=sys.stderr)
                old = source[name]["by_snr_db"][str(db)]["per_image"]["channel"]
                y,rms,truth,_ = inputs(name,db,data,False)
                phi = truth.cpu().numpy().astype(float)
                np.testing.assert_allclose(phi,old["phase_rad"],atol=1e-6,rtol=0)
                q = np.asarray(old["est_phase_rad"][COARSE])
                cand = hypotheses(q,args.width)
                cost = np.empty(cand.shape[:2])
                for k in range(cand.shape[1]):
                    for i in range(0,len(y),args.batch):
                        part = slice(i,i+args.batch)
                        a = torch.as_tensor(cand[part,k],device=y.device,dtype=y.real.dtype)
                        val = model.loss(y[part],rms[part],db,a,torch.zeros_like(a))
                        cost[part,k] = val.cpu().numpy()
                saved = np.array(old["loss_history"])[:,4]
                counts = evaluate(cand,cost,phi)
                if counts["before"]+counts["harmed"]-counts["rescued"]!=counts["after"]:
                    raise RuntimeError("Transition count mismatch")
                groups.append(dict(dataset=name,db=db,counts=counts,
                    max_abs_base_cost_difference=float(np.max(np.abs(cost[:,0]-saved))),
                    chosen_mask=select(cost).tolist(), costs=cost.tolist()))
    total = {k:sum(g["counts"][k] for g in groups) for k in groups[0]["counts"]}
    return dict(target_commit=REF,width=args.width,coarse_only=True,
                description="Mask bit i flips physical block i. Check base score differences.",
                total=total,groups=groups)


def self_test():
    q = np.zeros((3,4))
    y = q.copy()
    y[0,0] = np.pi
    y[1,2] = np.pi
    cand = hypotheses(q,2)
    costs = np.array([[1.,0.,1.,1.],[0.,0.,0.,0.],[1.,1.,0.,1.]])
    assert evaluate(cand,costs,y)==dict(frames=3,before=2,after=2,rescued=1,
                                        harmed=1,changed=2,rescuable=1)
    print("PASS: coverage, rescue, harm and tie handling (synthetic CPU test).")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--repo",type=Path)
    g.add_argument("--self-test",action="store_true")
    p.add_argument("--dataset",choices=("coco","imagenet","kodak"))
    p.add_argument("--db",type=int,choices=DB)
    p.add_argument("--width",type=int,default=2,choices=(1,2,3,4))
    p.add_argument("--batch",type=int,default=8)
    args=p.parse_args()
    if args.batch<=0: p.error("--batch must be positive")
    if args.self_test: self_test()
    else: print(json.dumps(replay(args),indent=2,allow_nan=False))
