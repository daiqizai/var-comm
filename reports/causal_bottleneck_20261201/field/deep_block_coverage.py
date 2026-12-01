"""Count deep-fade coverage opportunities in the published link model and observed requests."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from analyze_existing import HERE, read, save


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("test",type=Path)
    cli.add_argument("--out",type=Path,default=HERE)
    args=cli.parse_args()
    rng=np.random.default_rng(26120201)
    nsims=200000
    batch=1000
    lengths=np.tile([384]*8+[480],4)
    rho=.85**((lengths[:-1]+lengths[1:])/(2*384))
    conditions=(4,10)
    # Per simulated frame: total bad blocks, eligible rounds, rounds with two
    # or more bad blocks, rounds where the repair SNR itself exceeds 0 dB.
    counts={s:np.empty((nsims,4),dtype=np.int32) for s in conditions}
    for pos in range(0,nsims,batch):
        h=(rng.standard_normal((batch,36))+1j*rng.standard_normal((batch,36)))/np.sqrt(2)
        for t,r in enumerate(rho,1):
            h[:,t]=r*h[:,t-1]+np.sqrt(1-r*r)*h[:,t]
        power=np.abs(h.reshape(batch,4,9))**2
        for s in conditions:
            threshold=10**(-s/10)
            number=(power[:,:,:8]<threshold).sum(2)
            eligible=number>0
            counts[s][pos:pos+batch]=np.stack([number.sum(1),eligible.sum(1),(number>=2).sum(1),
                                               (eligible & (power[:,:,8]>=threshold)).sum(1)],axis=1)
    logs=read(args.test/"result/decisions.csv")
    model, measured=[],[]
    for s in conditions:
        threshold=10**(-s/10)
        obs=[r for r in logs if int(r["snr_db"])==s]
        assert len(obs)==8000
        n,g,mult,rescuable=counts[s].T
        exact=32*(-np.expm1(-threshold))
        assert abs(n.mean()-exact)<.04
        model.append(dict(snr_db=s,simulated_frames=nsims,deep_threshold_db=0,
                          analytic_mean_deep_blocks_per_image=exact,
                          simulated_mean_deep_blocks_per_image=n.mean(),simulated_mean_deep_blocks_se=n.std(ddof=1)/np.sqrt(nsims),
                          avg_groups_with_a_deep_block=g.mean(),frac_groups_with_multiple_deep_blocks=mult.mean()/4,
                          optimistic_fraction_deep_blocks_addressable=g.sum()/n.sum(),
                          fraction_deep_blocks_addressable_and_repair_at_least_0db=rescuable.sum()/n.sum()))
        deep=np.array([float(r["requested_true_gain2"])<threshold for r in obs])
        new_good=np.array([float(r["repair_true_gain2"])>=threshold for r in obs])
        valid=np.array([int(r["accepted"]) and not int(r["wrong_merge"]) for r in obs],dtype=bool)
        measured.append(dict(snr_db=s,total_actual_rounds=len(obs),requests_on_deep_blocks=deep.sum(),
                             requests_on_deep_blocks_per_image=deep.sum()/2000,
                             requested_deep_but_repair_still_deep=(deep&~new_good).sum(),
                             requested_deep_repair_at_least_0db_accepted_correct=(deep&new_good&valid).sum(),
                             fraction_deep_requests_repair_at_least_0db_accepted_correct=(deep&new_good&valid).sum()/deep.sum()))
    save(args.out/"model_deep_block_coverage.csv",model)
    save(args.out/"measured_deep_block_repairs.csv",measured)
    (args.out/"coverage_identity.json").write_text(json.dumps(dict(seed=26120201,frames=nsims,channel="simulate same registered block law only",
        threshold="0 dB instantaneous SNR",notes="Alert-count diagnostic. Crossing the threshold is neither necessary nor sufficient for image recovery. Model estimates do not reuse on-air channel draws from the 500-source test."),indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
