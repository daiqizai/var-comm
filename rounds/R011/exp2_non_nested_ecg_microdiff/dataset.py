"""Manifest-only development input. Never enumerate source directories."""
import hashlib
import json
from pathlib import Path

import numpy as np

SPLITS = ('dev_train','dev_cal','dev_eval')


def manifest(root):
    raw = (root/'splits/R011/dev_only/exp2_dev_manifest.json').read_bytes()
    m = json.loads(raw)
    assert m['dataset_id']=='DS-042' and m['experiment']=='R011-EXP2'
    assert m['data_rel_dir']=='datasets/DS-042_PTBDB'
    assert [len(m[s]) for s in SPLITS]==[60,30,100]
    assert len({r['patient_id'] for s in SPLITS for r in m[s]})==190
    return m,hashlib.sha256(raw).hexdigest()


def read_split(root,m,split):
    assert split in SPLITS
    traces = []
    for r in m[split]:
        assert (r['fs_hz'],r['gain_adc_per_mv'])==(1000,2000.)
        n = r['n_samples_window']
        assert n==r['n_packets_40samp']*40==32000
        rel = Path(r['dat_rel'])
        assert rel.suffix=='.dat' and rel.parent==Path(r['patient_id'])
        assert not rel.is_absolute() and '..' not in rel.parts
        raw = (root/m['data_rel_dir']/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==r['dat_sha256']
        adc = np.frombuffer(raw,'<i2').reshape(r['n_samples_total'],12)
        traces.append(adc[:n,:3].T.astype(np.int32))
    i,j,k = np.stack(traces,axis=1)
    delta = j-i
    rmse = np.sqrt(np.mean(((delta-k)/2000.)**2,axis=1))
    return i/2000.,j/2000.,delta,rmse


def lock(tr):
    x,y,d,_ = tr
    return dict(span_mv=float(np.quantile(np.abs([x,y]),.995)),
                offsets_mv={'raw':0.,'centered':float((x.mean()+y.mean())/2)},
                thresholds_adc=np.quantile(abs(d),[.5,.25,.75]))


def prepare(split,params,offset):
    x,y,d,_ = split
    h = abs(d[:,None,:]) >= params['thresholds_adc'][None,:,None]
    return x-offset,y-offset,d/2000.,h
