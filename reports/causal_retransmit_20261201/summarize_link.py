"""Audit physical control outcomes and the fading diversity available for a repair."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean


def summarize(path):
    with (path/"decisions.csv").open(encoding="utf-8") as file:
        rows=list(csv.DictReader(file))
    seen={(r["source_id"],r["snr_db"],r["repeat"],r["round"]) for r in rows}
    assert len(rows)==len(seen)==16000
    summary=[]
    for snr in (4,10):
        part=[r for r in rows if int(r["snr_db"])==snr]
        assert len(part)==8000
        request=[int(r["requested"]) for r in part]
        decoded=[int(r["tx_decoded"]) for r in part]
        echo=[int(r["rx_echo"]) for r in part]
        accepted=[int(r["accepted"]) for r in part]
        undetected=[int(r["wrong_merge"]) for r in part]
        assert accepted==[int(e==k) for e,k in zip(echo,request)]
        assert undetected==[int(a and k!=d) for a,k,d in zip(accepted,request,decoded)]
        db=lambda g:10*math.log10(float(g))+snr
        before=[db(r["requested_true_gain2"]) for r in part]
        after=[db(r["repair_true_gain2"]) for r in part]
        delta=[y-x for x,y in zip(before,after)]
        ranks=[int(r["requested_gain_rank"]) for r in part]
        summary.append(dict(snr_db=snr,rounds=len(part),fraction_true_weakest=mean(k==1 for k in ranks),
            fraction_true_bottom2=mean(k<=2 for k in ranks),mean_rank_out_of8=mean(ranks),
            mean_selected_true_snr_db=mean(before),mean_repair_true_snr_db=mean(after),
            fraction_repair_gain_improved=mean(d>0 for d in delta),mean_repair_improvement_db=mean(delta),
            fraction_repair_still_below0_db=mean(x<0 for x in after),
            request_errors=sum(k!=d for k,d in zip(request,decoded)),echo_errors=sum(d!=e for d,e in zip(decoded,echo)),
            rejected=len(part)-sum(accepted),merged_correct=sum(accepted)-sum(undetected),merged_wrong=sum(undetected),
            min_round_energy=min(float(r["repair_energy"]) for r in part),
            max_round_energy=max(float(r["repair_energy"]) for r in part)))
    with (path/"link_summary.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    # These are descriptive event subsets: the paired physical fading also
    # influences errors, so their differences do not identify a feedback penalty.
    categories=defaultdict(list)
    for row in rows:
        key=row["snr_db"],row["source_id"],row["repeat"]
        outcome="wrong_merge" if int(row["wrong_merge"]) else ("rejected" if not int(row["accepted"]) else "correct")
        categories[key].append(outcome)
    quality=defaultdict(dict)
    with (path/"events.csv").open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key=row["snr_db"],row["source_id"],row["repeat"]
            quality[key][row["arm"]]=(float(row["psnr"]),float(row["dists"]))
    assert set(categories)==set(quality)
    tail=defaultdict(list)
    for key, outcomes in categories.items():
        assert len(outcomes)==4
        category="any_wrong_merge" if "wrong_merge" in outcomes else (
            "any_rejection_without_wrong_merge" if "rejected" in outcomes else "all_four_correct")
        est=quality[key]["adaptive"]
        base=quality[key]["fixed"]
        tail[key[0],category].append((est[0]-base[0],est[1]-base[1]))
    by_frame=[dict(snr_db=k,feedback_outcomes=g,events=len(values),delta_psnr=mean(v[0] for v in values),
              delta_dists=mean(v[1] for v in values)) for (k,g),values in sorted(tail.items())]
    with (path/"by_feedback_outcome.csv").open("w",encoding="utf-8",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=by_frame[0])
        writer.writeheader()
        writer.writerows(by_frame)
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result",type=Path)
    print(summarize(parser.parse_args().result))
