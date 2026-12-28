import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import numpy as np
from data import read,DIGEST,events,fronts
from model import ROOT,HSMM
from mechanism import audit
from duel import duel
from metrics import statistics

OUT = ROOT/'results'


def write(name,rows):
    b = io.StringIO()
    w = csv.DictWriter(b,fieldnames=list(rows[0]))
    w.writeheader()
    for r in rows:
        w.writerow({k:format(v,'.10g') if isinstance(v,float) else v for k,v in r.items()})
    content = b.getvalue().encode()
    assert len(content)<1500000
    (OUT/name).write_bytes(content)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir',required=True)
    args = parser.parse_args()
    cfg = json.loads((ROOT/'configs/protocol.json').read_text())
    seed = cfg['seed']
    stations = read(args.local_dir)
    data = {name:[(i,s,x) for i,wins,info in group for s,x in wins] for name,group in stations.items()}
    info = {name:dict(stations=len(stations[name]),valid=len(wins),skipped=416-len(wins),
                      rainy_windows=sum(bool(events(x)) for i,s,x in wins),
                      events=sum(len(events(x)) for i,s,x in wins),
                      max_events=max(len(events(x)) for i,s,x in wins),
                      jumps=sum(int(fronts(x).sum()) for i,s,x in wins),
                      audit=[a for i,w,a in stations[name]]) for name,wins in data.items()}
    assert all(w for group in stations.values() for i,w,a in group)
    model = HSMM([x for i,s,x in data['dev_train']])
    print('parsed and trained',model.info,flush=True)
    mseed,wseed = np.random.SeedSequence(seed).spawn(2)
    mechanism,bins = audit(model,data['dev_eval'],np.random.default_rng(mseed))
    write('posterior_concentration_bins.csv',bins)
    print('mechanism',mechanism['channels'],flush=True)
    rows,sweep,ledger = duel(model,data['dev_eval'],np.random.default_rng(wseed))
    write('per_station_metrics.csv',rows)
    write('budget_sweep.csv',sweep)
    tests = statistics(rows,seed)
    fail = all(t['summary_ties_or_wins'] for t in tests.values())
    outcome = 'eliminate_witness' if fail else 'review_promotion_gates'
    violations = sum(c['outside']+c['miss'] for c in mechanism['channels'].values())
    summary = dict(experiment='R009-EXP4',scope='dev_only',manifest_sha256=DIGEST,
                   config=cfg,data=info,hsmm=model.info,mechanism=mechanism,
                   wire=ledger,primary_512=[r for r in sweep if r['budget']==512],
                   paired_station_bootstrap=tests,decision=outcome,
                   viterbi_disagreements=violations,
                   unlock=False,sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                   for folder in ['scripts','configs'] for p in sorted((ROOT/folder).glob('*'))
                   if p.suffix in ('.cpp','.py','.json')})
    (OUT/'dev_summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print(outcome,flush=True)


if __name__=='__main__':
    main()
