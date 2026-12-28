"""CPU-only dev run. No evaluation on data outside the manifest."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from acoustics import train_and_predict, read_dev
from evaluate import evaluate, calibration
from report import report, write_outputs


def access_check(local):
    items,labels,who,digest = read_dev(local.resolve())
    denied = {'dev_train':0,'dev_cal':0,'dev_eval':0}
    for (path,_,_),s in zip(items,who):
        try:
            with path.open('rb') as f:
                f.read(1)
        except PermissionError:
            role = 'dev_train' if s<120 else 'dev_cal' if s<160 else 'dev_eval'
            denied[role] += 1
    return dict(manifest_sha256=digest,recordings=len(labels),EACCES=denied)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local-dir',required=True,type=Path)
    parser.add_argument('--jobs',type=int,default=20)
    args = parser.parse_args()
    check = access_check(args.local_dir)
    if any(check['EACCES'].values()):
        status = dict(experiment='R009-EXP1',status='BLOCKED_WAV_READ_PERMISSION',
                      **check,metrics=None,gate_A=None,gate_B=None,unlock_holdout=False,
                      evaluated_pairs=0,reason='Development audio inaccessible. Gates unevaluated.')
        print(json.dumps(status))
        write_outputs({'dev_summary.json':json.dumps(status,indent=2)+'\n'})
        raise SystemExit(2)
    pools = train_and_predict(args.local_dir,args.jobs)
    assert pools['info']['manifest_sha256']==check['manifest_sha256']
    priors = calibration(pools)
    worker = partial(evaluate,pools=pools,priors=priors)
    with ProcessPoolExecutor(args.jobs) as executor:
        results = []
        for i,row in enumerate(executor.map(worker,range(40))):
            results.append(row)
            print('Pairs completed',i+1,flush=True)
    files = report(results,pools['info'])
    write_outputs(files)
    summary = json.loads(files['dev_summary.json'])
    print({k:summary[k] for k in ('gate_A','gate_B','unlock_holdout')})


if __name__=='__main__':
    main()
