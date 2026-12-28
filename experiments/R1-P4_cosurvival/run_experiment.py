"""Run from this directory. Default dev execution never opens confirmation inputs."""
import sys
sys.dont_write_bytecode = True
import argparse
import inspect
import itertools
import json
import os
import time
import subprocess
from pathlib import Path
from visual import ROOT, SEED, DATA, ranked, save, digest
import numpy as np
import pandas as pd
from coding import project, encode, erasure_roundtrip, match, MASKS, EDGES
from protocol import (METRICS, METHODS, CHANNELS, MDS, DUP, ADAPT, ORACLE,
                      adaptive, channel, evaluate, fixed_on_fit)

VIS = 'FUNSD-visual'
LAY = 'FUNSD-layout'
LEX = 'CORD'
RATES = {VIS:[4,8,12,16,24,32,48,64],LAY:[4,8,12,16,24,32,48,64],
         LEX:[4,6,8,12,16,24,32]}
COLUMNS = ['benchmark','doc','fold','episodes','rate','orientation','channel','method',
           *METRICS,'D','D_binding','total_tx_bits','total_rx_bits']


def read(path):
    return json.loads(Path(path).read_text())


def receipts(split):
    folder = DATA/'cord_v2'
    train = folder/'train200_structured.json'
    val = folder/'validation_structured.json'
    text, roles, docs, info = [],[],{},{}
    def load(path,prefix):
        rows = read(path)
        active = []
        for row in rows:
            k = prefix+str(row['row_idx'])
            menus = row['ground_truth']['gt_parse'].get('menu',[])
            if isinstance(menus,dict):
                menus = [menus]
            pairs = []
            for m in menus:
                nm,price = m.get('nm'),m.get('price')
                if isinstance(nm,list):
                    nm = ' '.join(nm)
                if nm and price:
                    item = (nm.strip(),price.strip())
                    if all(item) and item not in pairs:
                        pairs.append(item)
            if len(pairs)<2:
                continue
            start = len(text)
            for nm,p in pairs:
                text.extend([nm,p])
                roles.extend([2,3])
            assert k not in docs
            docs[k] = dict(index=list(range(start,len(text))), episodes=[
                [2*i,2*i+1,2*j+1,2*j] for i,j in itertools.combinations(range(len(pairs)),2)])
            active.append(k)
        info[prefix] = dict(total=len(rows),eligible=len(active),sha256=digest(path))
        return ranked(active)
    if split == 'dev':
        valid = load(val,'valid-')
        if train.exists():
            folds = [(load(train,'train-'),valid)]
        else:
            folds = [([d for d in valid if d not in valid[i::5]],valid[i::5]) for i in range(5)]
    else:
        training = load(train,'train-') if train.exists() else load(val,'valid-')
        folds = [(training,load(folder/'test_structured.json','confirm-'))]
    held_out = [d for _,test in folds for d in test]
    assert len(held_out)==len(set(held_out))
    save('cord_split.json',dict(sources=info,folds=[dict(fit=f,evaluation=t) for f,t in folds]))
    return docs,np.asarray(text),np.asarray(roles),folds


def mask_null(docs,ids,boxes):
    """Random H/V labels on identical episodes, balanced across similar geometries."""
    episodes = np.vstack([np.asarray(docs[d]['index'])[docs[d]['episodes']] for d in ids])
    if boxes is not None:
        center = (boxes[:,:2]+boxes[:,2:])/2
        dist = np.column_stack([np.linalg.norm(center[episodes[:,i]]-center[episodes[:,j]],axis=1)
                                for i,j in EDGES])
        strata = np.floor(dist[:,:2].mean(1)*10)*20+np.floor(dist[:,2:].mean(1)*10)
    else:
        # No coordinate inputs for receipts. Match by within-receipt item separation.
        strata = (episodes[:,3]-episodes[:,0])//2
    rng = np.random.default_rng(SEED)
    labels = np.zeros(len(strata),bool)
    for s in np.unique(strata):
        ix = rng.permutation(np.where(strata==s)[0])
        labels[ix[::2] if rng.integers(2) else ix[1::2]] = True
    return labels


def batch(docs, ids, training=False):
    rng = np.random.default_rng(SEED)
    chunks = []
    for doc in ids:
        e = np.asarray(docs[doc]['episodes'],int).reshape(-1,4)
        if training and len(e)>64:
            e = e[rng.choice(len(e),64,replace=False)]
        chunks.append(np.asarray(docs[doc]['index'],int)[e])
    return np.vstack(chunks),[len(c) for c in chunks]


def preflight(folds):
    audit = dict(overlap={},budgets={},adaptive_arguments=list(inspect.signature(adaptive).parameters))
    assert audit['adaptive_arguments'] == ['q']
    assert adaptive(.9) != adaptive(.1)
    assert set(inspect.getclosurevars(adaptive).globals)=={'IDENTITY','TRANSPOSE'}
    for name,groups in folds.items():
        for i,(fit,valid) in enumerate(groups):
            assert not set(fit)&set(valid)
            audit['overlap'][f'{name}_{i}'] = len(set(fit)&set(valid))
    for r in sorted(set(sum(RATES.values(),[]))):
        for method in METHODS:
            payload = 4*(r//2) if method == MDS else (2*r if method == DUP else 4*r)
            packets = [r]*4
            tx = sum(packets)
            assert tx == 4*r and all(packets[i]+packets[j]==2*r for i,j in MASKS)
            audit['budgets'][f'{method}_{r}'] = dict(payload_bits=payload,total_tx_bits=tx,total_rx_bits=2*r)
    audit['channel_probabilities'] = {k:channel(q).tolist() for k,q in CHANNELS.items()}
    assert np.allclose(np.sort(channel(.1)),np.sort(channel(.9)))
    audit.update(adaptive_receives_realized_mask=False,zero_doc_overlap=True,
                 bit_budget_equal=True,physical_masks_one_based=[[i+1,j+1] for i,j in MASKS])
    return audit


def trial(bench, docs, raw, roles, folds, boxes, audit, archive, manifest):
    rows = []
    for fold,(fit,valid) in enumerate(folds):
        active = [i for i in valid if docs[i]['episodes']]
        ex = np.array([i for d in fit for i in docs[d]['index']],int)
        train,s = batch(docs,fit,True)
        test,sizes = batch(docs,active)
        assert not np.intersect1d(ex,test).size
        assert np.all(roles[test]==[2,3,3,2])
        weights = np.concatenate([np.full(n,1/n) for n in s if n])
        weights /= weights.mean()
        null = mask_null(docs,active,boxes)
        key = f'{bench}_{fold}'
        meta = manifest[key] = dict(docs=active,sizes=sizes,fit_docs=len(fit),
                                    fit_active=sum(n>0 for n in s),fit_episodes_sampled=len(train),
                                    fit_episodes=sum(len(docs[d]['episodes']) for d in fit),
                                    evaluation_docs=len(valid),fixed={},allocation={})
        archive[key+'_vertical_null'] = null
        archive[key+'_entity_indices'] = test
        z = project(raw,ex,roles,SEED,text=bench==LEX)
        pred = {}
        counts = {}
        for width in sorted(set(RATES[bench]+[r//2 for r in RATES[bench]])):
            bits,alloc = encode(z,width,boxes if bench==LAY else None)
            meta['allocation'][width] = alloc
            if 2*width in RATES[bench]:
                counts[2*width] = erasure_roundtrip(bits,test,2*width)
            pred[width] = match(bits,alloc,ex,train,test,weights)
        audit['MDS_exact_payload_recoveries'][key] = counts
        for r in RATES[bench]:
            fixed = fixed_on_fit(pred[r][0],weights)
            meta['fixed'][r] = fixed
            rows.extend(evaluate(bench,r,fold,active,sizes,null,pred[r][1],pred[r//2][1],
                                 fixed,archive))
        print(key,len(active),len(test),len(rows),flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split',choices=['dev','confirmation'],default='dev')
    parser.add_argument('--reuse-features',action='store_true')
    parser.add_argument('--audit-only',action='store_true')
    args = parser.parse_args()
    start = time.monotonic()
    os.chdir(ROOT)
    if args.split != 'dev':
        if os.getenv('R1_PHASE5_AUTHORIZED') != 'YES':
            parser.error('The confirmation split is locked during Phase 4')
        Path('confirmation').mkdir(exist_ok=True)
        os.chdir('confirmation')
    if args.audit_only:
        from statistics_p4 import verify
        verify()
        return
    if not args.reuse_features:
        # Release the CUDA context as soon as feature extraction finishes.
        subprocess.run([sys.executable,'-B','-c',
                        'import sys; sys.path.insert(0,sys.argv[1]); '
                        'from visual import extract; extract(sys.argv[2])',
                        str(ROOT),args.split],check=True)
    gpu = read('extraction.json')
    assert gpu['train_sha256']==digest(DATA/'funsd/train.parquet')
    assert gpu['split']==args.split and gpu['feature_sha256']==digest('frozen.npy')
    split = read(f'funsd_{args.split}_split.json')
    forms = read('forms.json')
    ffolds = [(split['fit'],split['evaluation'])]
    raw = np.load('frozen.npy')
    roles = np.array([role for x in forms.values() for role in x['roles']])
    boxes = np.array([b for x in forms.values() for b in x['boxes']])
    docs,text,lexroles,cfolds = receipts(args.split)
    if args.split == 'dev':
        assert len(split['fit'])==100 and len(split['evaluation'])==49
        assert set(split['fit']+split['evaluation'])==set(forms)
    audit = preflight(dict(FUNSD=ffolds,CORD=cfolds))
    audit['MDS_exact_payload_recoveries'] = {}
    save('preflight.json',audit)
    archive,manifest = {},{}
    rows = []
    for bench in (VIS,LAY):
        rows.extend(trial(bench,forms,raw,roles,ffolds,boxes,audit,archive,manifest))
    rows.extend(trial(LEX,docs,text,lexroles,cfolds,None,audit,archive,manifest))
    df = pd.DataFrame(rows,columns=COLUMNS)
    assert (df.total_tx_bits == 4*df.rate).all() and (df.total_rx_bits == 2*df.rate).all()
    assert not df.duplicated(['benchmark','doc','rate','orientation','channel','method']).any()
    df.to_csv('per_doc_results.csv',index=False,float_format='%.17g')
    np.savez_compressed('mask_cache.npz',**archive)
    save('manifest.json',manifest)
    save('checks.json',audit)
    save('runtime.json',dict(split=args.split,extraction=gpu,seed=SEED,
                             run_through_csv_seconds=time.monotonic()-start,
                             cache_reused=args.reuse_features))
    from statistics_p4 import finish
    finish()


if __name__ == '__main__':
    main()
