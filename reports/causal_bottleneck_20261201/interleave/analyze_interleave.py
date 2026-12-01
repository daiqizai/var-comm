"""Match test sources and channel draws before comparing time interleaving and feedback."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
CONTRASTS = (
    ('interleaved_adaptive', 'interleaved_fixed'), ('interleaved_fixed', 'original_adaptive'),
    ('interleaved_fixed', 'original_fixed'), ('interleaved_adaptive', 'original_adaptive'),
    ('original_adaptive', 'original_fixed'), ('interleaved_first_only', 'original_first_only'))


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def statistics(x, metric):
    if metric=='dists':
        return {'mean':x.mean(axis=-1), 'p90':np.quantile(x,.9,axis=-1)}
    return {'mean':x.mean(axis=-1), 'p10':np.quantile(x,.1,axis=-1),
            'bottom_decile':np.partition(x,49,axis=-1)[...,:50].mean(axis=-1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('original', type=Path, help='Parent result directory')
    args = parser.parse_args()
    original, inter = args.original, HERE/'result'
    test_ids = json.loads((inter/'common500.json').read_text())
    assert test_ids==json.loads((original/'common500.json').read_text())
    ids=sorted(test_ids['ids'])
    assert len(set(ids))==500 and len(set(test_ids['pixels']))==500
    values={}
    for layout, root in [('original',original),('interleaved',inter)]:
        for row in csv_rows(root/'events.csv'):
            arm=row['arm']
            if arm not in {'adaptive','fixed','first_only'}:
                continue
            key=int(row['snr_db']),layout+'_'+arm,row['source_id'],int(row['repeat'])
            assert key not in values
            assert abs(float(row['total_energy'])-(12288 if arm=='first_only' else 14080))<.02
            values[key]=float(row['psnr']),float(row['dists'])
    assert len(values)==2*6*500*4 and np.isfinite(list(values.values())).all()
    bank=np.random.default_rng(20261202).integers(0,500,(10000,500),dtype=np.int32)
    means,contrasts=[],[]
    for snr in (4,10):
        for i,metric in enumerate(('psnr','dists')):
            points,boot={},{}
            for arm in sorted({k[1] for k in values}):
                x=np.array([[values[snr,arm,s,r][i] for r in range(4)] for s in ids]).mean(1)
                points[arm]=statistics(x,metric)
                boot[arm]=statistics(x[bank],metric)
                for name,value in points[arm].items():
                    means.append(dict(snr_db=snr,arm=arm,metric=metric,stat=name,estimate=value))
            for arm,ref in CONTRASTS:
                for name in points[arm]:
                    dist=boot[arm][name]-boot[ref][name]
                    lo,hi=np.quantile(dist,[.025,.975])
                    contrasts.append(dict(snr_db=snr,arm=arm,reference=ref,metric=metric,stat=name,
                        delta=points[arm][name]-points[ref][name],lower95=lo,upper95=hi))
    save_csv(HERE/'summary.csv',means)
    save_csv(HERE/'contrasts.csv',contrasts)
    receipt=dict(sources=500,draws=4,counts_by_layout={'original':12000,'interleaved':12000},
                 event_sha256=[hashlib.sha256((r/'events.csv').read_bytes()).hexdigest() for r in [original,inter]],
                 source_bank_sha256=hashlib.sha256(bank.astype('<i4').tobytes()).hexdigest())
    (HERE/'analysis_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')


if __name__=='__main__':
    main()
