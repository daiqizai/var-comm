"""Independent replay of CSV counts, masks, splits and gate inputs (no image IO)."""
import run
import csv
import json
import numpy as np
import itertools
from collections import defaultdict
from pathlib import Path


def rows(path):
    with open(path,newline='') as f:
        yield from csv.DictReader(f)


def decode(row,name):
    hit=int(row[name+'_exact'])
    tp_fp=np.fromstring(row[name+'_tp_fp'],dtype=int,sep=' ').reshape(4,2)
    out=np.column_stack([[(hit>>k)&1 for k in range(4)],tp_fp])
    return out


def check():
    verify={}
    primary='Blind-Universal-Syndrome-Joint'
    for key in ('levir','oscd'):
        blocks=defaultdict(list)
        for row in rows(key+'_per_unit.csv'):
            n=int(row['n'])
            assert int(row['fold'])==int(row['group'])%(5 if key=='levir' else 7)
            if key=='levir':
                assert int(row['group'])==int(row['source'])//16
            else:
                assert int(row['group'])==int(row['source'])
                assert int(row['top'])%128==int(row['left'])%128==0
            assert int(row['X'],16)^int(row['Y'],16)==int(row['D'],16)
            assert int(row['D'],16).bit_count()==round(4*n*float(row['difference']))
            assert int(row['Adaptive-1bit-Row-raw_clean_exact'])&3==3
            assert int(row['Adaptive-1bit-Col-raw_clean_exact'])&12==12
            assert int(row['Shared-ACK_exact'])==15
            assert sorted(row['permutation'])==list('0123')
            assert np.isclose(sum(int(row[f'pixels_Q{i+1}']) for i in range(4)),
                              float(row['mask'])*(65536 if key=='levir' else 16384))
            blocks[n,row['spatial']].append(row)
        assert len(blocks)==6
        total=0
        for (n,sp),units in blocks.items():
            expected=1024 if key=='levir' else 349
            assert len(units)==expected==len(set((u['source'],u['top'],u['left']) for u in units))
            assert len(set(u['group'] for u in units))==(64 if key=='levir' else 14)
            assert len(set(u['fold'] for u in units))==(5 if key=='levir' else 7)
            assert all(int(u['unit'])==j for j,u in enumerate(units))
            if sp=='shuffled':
                for u,v in zip(units,blocks[n,'preserved']):
                    for field in ['X','Y','D']:
                        assert u[field]==''.join(v[field][int(q)*n//4:(int(q)+1)*n//4] for q in u['permutation'])
            means={}
            for name in units[0]:
                if name.endswith('_exact'):
                    token=name[:-6]
                    means[token]=np.mean([decode(u,token) for u in units],axis=0)
            for row in rows('geometry_sweep.csv'):
                if (row['dataset'],int(row['n']),row['spatial'])!=(key,n,sp):
                    continue
                r=row['r']
                weights=np.array([float(r)]*2+[1-float(r)]*2)/2
                def reconstruct(name):
                    if name.startswith('Adaptive-') or name=='Shared-ACK-plus-bit':
                        f=float(row['flip'])
                        matrix=(1-f)*means[name+'_clean']+f*means[name+'_flip']
                    elif name.startswith('Blind-'):
                        matrix=means[name+'_'+r]
                    else:
                        matrix=means[name]
                    return weights@matrix
                success,tp,fp=reconstruct(row['method'])
                fn=float(np.mean([float(u['mask']) for u in units]))*(32768 if key=='levir' else 8192)-tp
                other=float(row['fitted_blind_upper']) if row['vs']=='Fitted-converse' else reconstruct(row['vs'])[0]
                assert np.allclose([success,tp,fp,fn,2*tp/(2*tp+fp+fn),tp/(tp+fp+fn),100*(success-other)],
                                   [float(row[k]) for k in ['success','tp','fp','fn','F1','IoU','gap_pp']],atol=1e-8,rtol=1e-10)
                total+=1
        verify[key]=dict(raw_rows=sum(map(len,blocks.values())),geometry_replayed=total)
    codes=list(rows('codes.csv'))
    assert all(float(v['train_opt'])>=1-1e-12 and v['injective']=='True' for v in codes if v['method']=='Blind-Train-Opt')
    assert all(v['crop_valid']==v['block_valid']=='10000' if v['dataset']=='levir'
               else v['city_valid']=='10000' for v in rows('complexity_strat.csv'))
    assert all(abs(float(v["success"])-1)<1e-12 for v in rows("geometry_sweep.csv") if v["method"]=="Shared-ACK-plus-bit")
    assert list(rows('history/v1/complexity_strat.csv'))==list(rows('complexity_strat.csv'))
    baseline=list(rows('history/v1/geometry_sweep.csv'))
    current=list(rows('geometry_sweep.csv'))
    field=('dataset','n','spatial','r','method','flip','vs')
    lookup={tuple(row[k] for k in field):row for row in current}
    assert len(lookup)==len(current)
    for row in baseline:
        assert lookup[tuple(row[k] for k in field)]==row
    verify.update(original_geometry_rows_unchanged=len(baseline),injectivity_checked=True,
                  grouped_splits=True,all_strata_10000_resamples=True,status='PASS')
    return verify


if __name__=='__main__':
    try:
        result=check()
        print(result)
        run.save('verification.json',result)
    finally:
        run.save('verify_access.json',run.events)
