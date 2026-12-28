"""Independent replay of the dev CSV from portable JSON and enumerated received words."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with open(path,'rb') as f:
        h = hashlib.sha256()
        for b in iter(lambda:f.read(1<<20),b''):
            h.update(b)
    return h.hexdigest()


def check():
    lock = read('dev_lock.json')
    s = read('summary.json')
    a = read('sanity_check.json')
    assert a['zero_holdout_dev'] and not a['access']['denied']
    assert sha('dev_lock.json')==s['lock_sha256']
    for path,digest in lock['sha256'].items():
        assert sha(path)==digest
    assert sha('per_unit_results.csv')==s['csv_sha256']
    splits = read('frozen/splits.json')
    tr,cal = [set(splits['text'][k]) for k in ('model_train','cal_fit')]
    assert not tr&cal and len(tr|cal)==15095
    for key,item in splits.items():
        if key=='text':
            continue
        def speakers(files):
            return {f.split('_')[1] for f in files}
        assert key[7:] not in speakers(item['model_train'])
        for inner in item['inner']:
            assert not speakers(inner['model_train']) & speakers(inner['cal_fit'])
            assert set(inner['model_train']+inner['cal_fit'])==set(item['model_train'])
    actions = read('frozen/actions.json')
    likelihoods = read('frozen/likelihoods.json')
    methods = lock['method_order']
    states = s['states']
    c = lock['selection']['c']
    err_max = 0.
    def compare(actual,expected):
        nonlocal err_max
        err = abs(np.asarray(actual)-np.asarray(expected)).max()
        assert err<1e-12,err
        err_max = max(err,err_max)
    curves = []
    policies = {}
    for tag,record in actions.items():
        name,n,v = tag.split('|')
        n = int(n)
        rules = np.asarray(record['rules'])
        j = np.asarray(likelihoods[name]['joint'])
        y,l,x,z = np.indices((2,)*4).reshape(4,-1)
        weight = np.where((name=='oos')&(y==0),.1,1.)
        verr = (v=='real')&(y!=z)
        count = np.array([bin(r).count('1') for r in range(2**n)])
        dist = np.where(x[:,None]==1,n-count,count)
        words = np.array([p**dist*(1-p)**(n-dist) for p in states])
        compare(words.sum(-1),1.)
        # Conditional on L and word, independently calculate losses of all actions.
        losses = np.zeros((7,2,2**n,4))
        for b in range(16):
            losses[:,l[b]] += (j[b]*words[:,b,:,None]*
                np.array([weight[b]*y[b],weight[b]*(1-y[b]),weight[b]*verr[b]+c,1.]))
        expected = np.zeros((len(methods),7,16,3))
        for method in ('State-Blind','Blind-Matched','Temp-Calibrated-Confidence','Local-Only'):
            rule = rules[methods.index(method)]
            compare(rule,rule[:,0:1])
        for method,mass in [('Channel-Aware',losses),('State-Blind',losses.mean(0,keepdims=True))]:
            pred,q = rules[methods.index(method)]
            loss = (1-q)*np.where(pred,mass[...,1],mass[...,0])+q*mass[...,2]
            compare(loss,mass[...,:3].min(-1))
        for b in range(16):
            pred,q = rules[:,:,:,l[b],:].transpose(1,0,2,3)
            fail = np.where(pred==y[b],0.,1.)*(1-q)+verr[b]*q
            for k,metric in enumerate([q,fail,fail*weight[b]+c*q]):
                expected[:,:,b,k] = (words[:,b]*metric).sum(-1)
        policies[tag] = expected
        budget = record['budget']
        for method in ('Channel-Aware','Blind-Matched'):
            compare(expected[methods.index(method),:,:,0].mean(0)@j,budget)
        # All vertices of the calibration-optimal blind budget curve.
        m = losses.mean(0)
        value = (m[...,:2].min(-1)-m[...,2])/m[...,3]+c
        compare(value,record['blind_value'])
        for threshold in [np.inf]+list(np.unique(value.round(13))[::-1]):
            mask = value.round(13)>=threshold
            curves.append([name,n,v,str(threshold),float(m[...,3][mask].sum()),
                           float(np.where(mask,m[...,2],m[...,:2].min(-1)).sum())])
    rows = 0
    with pd.read_csv('per_unit_results.csv',iterator=True,dtype={'unit_id':str},
                     keep_default_na=False,float_precision='round_trip') as reader:
        for task,grid in s['results'].items():
            size = a['evaluation'][task]['n']
            identity = None
            for n,group in grid.items():
                for v,res in group.items():
                    df = reader.get_chunk(size*7*len(methods))
                    rows += len(df)
                    assert set(df.task)=={task} and set(df.code_len)=={int(n)} and set(df.verifier_type)=={v}
                    assert set(df.c)=={c}
                    assert np.all(df.method.to_numpy().reshape(-1,7*size)==np.array(methods)[:,None])
                    compare(df.p.to_numpy().reshape(-1,7,size),np.array(states)[:,None])
                    first = df.iloc[:size]
                    assert first.unit_id.is_unique
                    for field in ('unit_id','speaker','y','l','x','v'):
                        assert np.all(df[field].to_numpy().reshape(-1,size)==first[field].to_numpy())
                    ident = first[['unit_id','speaker','y','l','x','v']].to_numpy()
                    if identity is None:
                        identity = ident
                    assert np.array_equal(ident,identity)
                    values = df[['verify','error','risk']].to_numpy().reshape(-1,7,size,3)
                    cells = first[['y','l','x','v']].to_numpy() @ [8,4,2,1]
                    for sp in first.speaker.unique():
                        idx = (first.speaker==sp).to_numpy()
                        name = 'balanced' if task=='masked_fixed' else ('speech_'+sp if sp else task)
                        compare(values[:,:,idx],policies[f'{name}|{n}|{v}'][:,:,cells[idx]])
                    compare(values.mean(2),[res['by_state'][method] for method in methods])
                    compare(values.mean((1,2)),[res['mixture'][method] for method in methods])
                    i = lock['selection']['star']
                    d = values[7,i,:,1]-values[1,i,:,1]
                    compare(d.mean()+np.array([-1.,1.])*t.ppf(.95,size-1)*d.std(ddof=1)/size**.5,
                            res['tost']['ci90'])
            if task=='balanced':
                original = identity
            if task in ('masked','masked_fixed'):
                assert np.array_equal(identity[:,[0,2,4,5]],original[:,[0,2,4,5]])
        try:
            assert reader.get_chunk(1).empty
        except StopIteration:
            pass
    assert rows==3158400
    with open('blind_budget_curve.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['calibration','code_len','verifier_type','min_value','verify','risk'])
        writer.writerows(curves)
    print(json.dumps(dict(rows=rows,max_discrepancy=float(err_max),passed=True),indent=2))


if __name__=='__main__':
    check()
