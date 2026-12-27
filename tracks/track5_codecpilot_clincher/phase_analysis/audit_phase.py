"""Recheck Track 5A/5B of var-comm at b3963c79. Python 3.9+ and NumPy.
Usage: python audit_phase.py [track5_codecpilot_clincher.json] > audit.json
No images, trained weights or GPU. No payload or image-quality simulation.
"""
import json, math, sys
from pathlib import Path
from urllib.request import urlopen
import numpy as np

REF = "b3963c79bce0e4a4a69365a70bd3b9556e80d9b5"
URL = ("https://raw.githubusercontent.com/daiqizai/var-comm/" + REF +
       "/results/track5_codecpilot_clincher.json")
DB = (4, 7, 10)
METHOD = "CodecPilot_Cont"
COARSE = "Coarse_8PSK"


def load(path=None):
    if path:
        raw = Path(path).read_bytes()
    else:
        with urlopen(URL, timeout=90) as f:
            raw = f.read()
    return json.loads(raw)["experiments"]


def tensor(a, fn):
    """Keep all three repeated SNRs together along axis 1 of each source image."""
    return np.concatenate([
        np.stack([np.asarray(fn(data["by_snr_db"][str(db)]["per_image"])) for db in DB], axis=1)
        for data in a["datasets"].values()], axis=0)


def errors(per_image, method):
    c = per_image["channel"]
    return np.angle(np.exp(1j * (np.asarray(c["est_phase_rad"][method]) - c["phase_rad"])))


def flags(e, degrees=45):
    return np.abs(e) >= np.deg2rad(degrees)


def by_stage(e):
    b = flags(e)
    return dict(bad_by_position=b.sum((0,1)), bad_by_snr=b.sum((0,2)),
                failed_by_snr=b.any(2).sum(0), n_bad=int(b.sum()),
                half_turn=flags(e, 135).sum((0,1)),
                all4_lt45=1-b.any(2).mean(), all4_lt10=1-flags(e, 10).any(2).mean(),
                block_lt45=1-b.mean(), block_lt10=1-flags(e, 10).mean())


def Phi(a):
    return np.vectorize(math.erfc, otypes=[float])(-a/np.sqrt(2))/2


def flip_coverage(e):
    """Oracle coverage only, no access to the actual candidate scores."""
    base = flags(e).any(2)
    rows = {}
    for width in (1, 2, 3, 4):
        z = e.copy()
        z[:,:,:width] = np.angle(np.exp(2j*e[:,:,:width]))/2
        ok = ~flags(z).any(2)
        rows[width] = dict(additional_scores=2**width-1,
                           rescuable=int((ok & base).sum()),
                           possible_all4_lt45=float(ok.mean()),
                           possible_all4_lt10=float((~flags(z,10).any(2)).mean()))
    return rows


def pilot_sensitivity(e):
    # Fixed cached blind estimates. K NEW unit-power pilots per block, independent
    # complex AWGN. The receiver tests q and q+pi, or all four quarter turns.
    # No true phase is used to decide. Truth is used to integrate selection probability.
    rho = 10.0**(np.asarray(DB)[None, :, None]/10)
    result = {}
    for m in (2, 4):
        # Signed error of the closest possible candidate (offline scoring only).
        a = np.angle(np.exp(1j*m*e))/m
        c,s = np.cos(a),np.sin(a)
        record = {}
        for k in (1, 2, 4, 8, 16):
            t = np.sqrt(k*rho)
            p = Phi(np.sqrt(2)*t*c) if m == 2 else Phi(t*(c+s))*Phi(t*(c-s))
            record[k] = {deg: float(np.prod(p*(~flags(a,deg)),axis=2).mean())
                         for deg in (45,10)}
        record["best_possible_counts"] = {deg:int((~flags(a,deg).any(2)).sum())
                                           for deg in (45,10)}
        result[m] = record
    return result


def audit(ex):
    a = ex["A"]
    cal_n = a["datasets"]["coco"]["overall"]["n_images"]
    assert list(a["datasets"])[0] == "coco" and cal_n == 200
    e = tensor(a, lambda x: errors(x, METHOD))
    start = tensor(a, lambda x: errors(x, COARSE))
    assert e.shape == (374, 3, 4)
    b, base = flags(e), flags(start)
    bad, early = b.any(2), base.any(2)
    gap = tensor(a, lambda x: np.subtract(x["metrics"]["Oracle_CSI"]["psnr"],
                                         x["metrics"][METHOD]["psnr"]))
    loss = tensor(a, lambda x: np.asarray(x["channel"]["loss_history"])[:,-1])
    # Exploratory only. COCO order statistic at each SNR, no truth in threshold.
    thresh = np.sort(loss[:cal_n],axis=0)[-11]
    pred, actual = loss[cal_n:]>thresh, bad[cal_n:]
    pos = b.sum(1)
    # Dataset-stratified paired bootstrap by image, keeping all three SNRs paired.
    rng = np.random.default_rng(20261227)
    sizes = [v["overall"]["n_images"] for v in a["datasets"].values()]
    clusters = np.concatenate([rng.integers(n,size=(5000,n))+i
                     for i,n in zip(np.cumsum([0]+sizes[:-1]),sizes)],axis=1)
    first2 = pos[:,:2].sum(1)
    count = pos.sum(1)
    delta = (first2-(count-first2))/6
    ci = lambda arr: np.percentile(arr,[2.5,97.5])
    frac = first2[clusters].sum(1)/count[clusters].sum(1)
    gap_ratio = (gap*bad).sum(1)[clusters].sum(1)/gap.sum(1)[clusters].sum(1)
    order = dict(first2_share=first2.sum()/count.sum(), share_ci=ci(frac),
                 risk_difference=delta.mean(), risk_difference_ci=ci(delta[clusters].mean(1)),
                 stages_by_dataset={name:flags(tensor({"datasets":{name:v}},
                     lambda x:errors(x,METHOD))).sum((0,1))
                     for name,v in a["datasets"].items()})
    b5 = np.concatenate([errors(v["per_image"], "CodecPilot_GainPhase")
                         for d in ex["B"]["datasets"].values()
                         for v in d["by_snr_db"].values()])
    result = dict(ref=REF, image_count=e.shape[0], transmissions=int(bad.size),
        coarse=by_stage(start), refined=by_stage(e), position=order,
        oracle_flip_coverage=dict(coarse=flip_coverage(start), refined=flip_coverage(e)),
        frame_transitions_00_01_10_11=np.bincount((2*early+bad).ravel(),minlength=4),
        frames_with_k_failed_blocks=np.bincount(b.sum(2).ravel(),minlength=5),
        images_with_k_failed_transmissions=np.bincount(bad.sum(1),minlength=4),
        oracle_diff_dB=dict(success=gap[~bad].mean(),failure=gap[bad].mean(),
                            mean=gap.mean(),failed_share=gap[bad].sum()/gap.sum(),
                            failed_share_ci=ci(gap_ratio)),
        residual_alarm=dict(n=actual.size,thresholds=thresh,failed=actual.sum(),
                            flagged=pred.sum(),true_positives=(pred & actual).sum()),
        B_joint_gain_phase=dict(n=len(b5),bad_by_position=flags(b5).sum(0)),
        extra_pilot_conditional_expectation=pilot_sensitivity(e))
    np.testing.assert_allclose(1-bad.mean(), a["pooled"]["methods"][METHOD]["tuple_accuracy"])
    np.testing.assert_allclose(1-b.mean(), a["pooled"]["methods"][METHOD]["block_accuracy"])
    return result


if __name__ == "__main__":
    r = audit(load(sys.argv[1] if len(sys.argv)>1 else None))
    print(json.dumps(r, indent=2, default=lambda x:x.tolist(),allow_nan=False))
