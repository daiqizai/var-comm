import sys
sys.addaudithook(__import__("guard").audit)
import csv
import multiprocessing as mp
from time import monotonic
import numpy as np
import guard
from stereo import load_dev, fold_data
from codec import fit_fold

SCENES = {}


def worker(name):
    start = monotonic()
    from stress import extra_leakage
    data = fold_data(SCENES,name)
    outputs = fit_fold(data)
    extra_leakage(outputs,*data[1:])
    assert not guard.violations
    print(name, outputs[-1],round(monotonic()-start,1),'s',flush=True)
    return outputs


def write_table(name,rows):
    path = guard.OUT/f'stage_b_{name}.csv'
    with path.open('w') as stream:
        writer = csv.DictWriter(stream,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    assert path.stat().st_size < 2_000_000


def main():
    start = monotonic()
    SCENES.update(load_dev())
    tables = [[],[],[]]
    summary = {}
    with mp.get_context('fork').Pool(7) as pool:
        for name,outputs in zip(SCENES,pool.imap(worker,SCENES)):
            for table,records in zip(tables,outputs[:3]):
                table.extend(dict(scene=name,**row) for row in records)
            summary[name] = outputs[3]
    for key,table in zip(('per_scene','allocations','leakage'),tables):
        write_table(key,table)
    guard.log('stage_b')
    guard.dump('folds.json',summary)
    print('LOSO seconds',round(monotonic()-start,1))
    from analysis_b import analyze
    analyze()


if __name__=='__main__':
    main()
