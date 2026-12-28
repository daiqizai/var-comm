"""Independent CPU checks from exported records. No access to the parquet or model."""
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_json(name):
    return json.loads(Path(name).read_text())


def check(value, expected):
    np.testing.assert_allclose(value, expected, rtol=0, atol=1e-12)


def verify():
    sanity = read_json('sanity_check.json')
    summary = read_json('summary.json')
    assert not sanity['test_parquet_accessed']
    assert len(set(sanity['fit_ids']) | set(sanity['dev_ids'])) == 149
    assert not set(sanity['fit_ids']) & set(sanity['dev_ids'])
    for rate, info in sanity['bit_audit'].items():
        assert info['rows']*info['bits_per_row'] == int(rate) == sum(info['split_bits'])
        assert info['pq_indices']*info['pq_bits_per_index'] == int(rate)

    candidates, ids = {}, {}
    with gzip.open('candidate_metrics.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            q, j = int(r['target_id']), int(r['rank'])
            ids[q] = int(r['doc_id'])
            if j:
                assert int(r['source_doc']) in sanity['fit_ids']
            else:
                assert int(r['source_doc']) == ids[q]
            candidates[q,j] = (float(r['D_feat']),float(r['ner_match']),
                               float(r['ocr_bigram_sim']),int(r['shuffled_rank']))
            assert abs(candidates[q,0][0]-candidates[q,j][0]-float(r['Delta']))<1e-12
            assert int(r['harmful']) == (float(r['Delta']) < 0)
    assert len(candidates)==240*257 and set(ids.values())==set(sanity['dev_ids'])
    minimum = {}
    for q in ids:
        for k in (1,4,16,64,256):
            for side in (0,1):
                minimum[q,k,side] = min(candidates[q,j][0] for j in range(257)
                                         if (candidates[q,j][3] if side else j)<=k)
    groups = defaultdict(list)
    with gzip.open('selected_ranks.csv.gz','rt') as f:
        for r in csv.DictReader(f):
            q, b, k = (int(r[x]) for x in ('target_id','B','K'))
            vals = []
            for side,col in enumerate(['ranked','shuffled']):
                j = int(r[col])
                d, ner, ocr, shuffled = candidates[q,j]
                assert (shuffled if side else j) <= k
                regret = d-minimum[q,k,side]
                if r['method']=='Oracle':
                    assert regret==0
                vals.extend([d,d>candidates[q,0][0],regret,ner,ocr,j!=0])
            groups[ids[q],b,k,r['method']].append(vals)
    assert len(groups)==7200 and all(len(v)==4 for v in groups.values())
    units = defaultdict(list)
    with open('per_unit_results.csv') as f:
        for r in csv.DictReader(f):
            doc, b, k = (int(r[x]) for x in ('doc_id','B','K'))
            m = r['method']
            values = np.array(list(r.values())[5:],dtype=float)
            check(np.mean(groups.pop((doc,b,k,m)),axis=0), values)
            for order, arr in zip(['ranked','shuffled'],np.split(values,2)):
                units[order,b,k,m].append(arr)
    assert not groups
    cells = {(c['order'],c['B'],c['K'],c['method']):c for c in summary['cells']}
    assert len(units)==len(cells)==240
    draws = np.random.default_rng(4200).integers(60,size=(2000,60))
    for key,v in units.items():
        m = cells[key]['metrics']
        check(np.mean(v,axis=0), [x['mean'] for x in m.values()])
        samples = np.asarray(v)[draws].mean(1)
        check(np.percentile(samples,[2.5,97.5],axis=0).T,[x['ci95'] for x in m.values()])

    def ranked(b,k,m):
        return np.array(units['ranked',b,k,m])

    rates = (32,64,128,256)
    sizes = (1,4,16,64,256)
    naive = 'Sketch-Naive'
    best = []
    wins = []
    for b in rates:
        curve = [ranked(b,k,naive)[:,0].mean() for k in sizes]
        best.append(sizes[np.argmin(curve)])
        method = summary['settings'][str(b)]['corrected']
        v = ranked(b,256,method)
        win = True
        for name,field in [('Direct-PCA-VQ','minus_direct'),('Zero-Bit-RxConf','minus_zero')]:
            ref = ranked(b,256,name)
            diff = (v-ref)[draws].mean(1)
            bounds = np.percentile(diff,[2.5,97.5],axis=0)
            paired = cells['ranked',b,256,method][field]
            check(bounds.T,[x['ci95'] for x in list(paired.values())[:6]])
            win &= (bounds[0,3:5]>0).all()
            ratio = v[:,0].mean()/ref[:,0].mean()
            win &= (ratio<=.97 if field=='minus_direct' else ratio<1)
        wins.append(win)
    lo,hi = [ranked(32,k,naive).mean(0) for k in [1,256]]
    oracle = [ranked(32,k,'Oracle')[:,0].mean() for k in sizes]
    g2 = np.all(np.diff(oracle)<=0) and oracle[0]>oracle[-1] and hi[0]>=1.05*lo[0] and hi[1]-lo[1]>=.1
    g3 = g2 and best==sorted(best) and best[0]<best[-1] and any(
        ranked(32,256,m)[:,0].mean()-ranked(32,1,m)[:,0].mean()<=(hi[0]-lo[0])/2
        for m in ['Sketch-MultAware','Sketch-SplitVal'])
    assert list(summary['gates'].values())==[sanity['synthetic']['passed'],g2,g3,
                                             any(a and b for a,b in zip(wins,wins[1:]))]
    print('Verified 61,440 candidates, 240 fallbacks, 7,200 document rows, 240 aggregate cells, paired full-pool intervals and gates.')


if __name__=='__main__':
    verify()
