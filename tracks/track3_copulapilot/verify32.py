"""Independent integrity checks covering the physical model and reported results."""
import ast
import json
import math

import torch
from config32 import ROOT,OUTPUT,TEST,DB,O,M,F,FC,MC
from packets32 import pack,unpack,rotate,Q,grid
from models32 import features,LEFT,RIGHT
from summarize32 import METHODS,NUM,phase,BCI

def main():
    torch.set_num_threads(4)
    for f in ROOT.glob('*32.py'):
        ast.parse(f.read_text())
    torch.manual_seed(14)
    for size in (256,512):
        x=torch.randn(9,32,size//16,size//16)
        z=pack(x)
        assert z[0,0].numel()==(size//8)**2
        assert torch.equal(x,unpack(z))
        assert torch.equal(z[:,0,1].imag,x[:,3,:size//32,:size//32])
        angles=torch.rand(9,4)*4*Q
        rot=rotate(z,angles)
        torch.testing.assert_close(rotate(rot,-angles),z)
        torch.testing.assert_close(features(rotate(z,angles[:,:1])),features(z))
        pred=features(z)*torch.exp(1j*(angles[:,LEFT]-angles[:,RIGHT]))[...,None]
        torch.testing.assert_close(features(rot),pred)
        torch.testing.assert_close(rotate(z,torch.ones_like(angles)*Q).pow(4),z.pow(4),atol=.0002,rtol=.0002)
    states=grid('cpu')*Q
    values=phase(torch.zeros_like(states),states)
    assert values['relative_accuracy'].mean()==1/64
    assert values['tuple_accuracy'].mean()==1/256
    assert values['block_accuracy'].mean()==1/4
    data=json.loads(OUTPUT.read_text())
    json.dumps(data,allow_nan=False)
    assert len(data['protocol']['nested_channel_ids'])==32
    for db in DB:
        row=data['moments'][str(db)]
        assert len(row['real_skewness'])==32 and len(row['abs_Ez4'])==16
        assert abs(sum(row['complex_power'])/16-1)<1e-5
    n=0
    for mode,methods in METHODS.items():
        reg=data['regimes'][mode]
        ndb=3 if mode=='B' else 5
        assert reg['pooled']['n_transmissions']==398*ndb
        for name in TEST:
            rows=reg['datasets'][name]['by_snr_db']
            assert len(rows)==ndb
            for db,cell in rows.items():
                assert cell['n_transmissions']==NUM[name]
                assert set(cell['methods'])==set(methods)
                assert cell['methods'][O]['phase_rmse_deg']==0
                if mode=='C':
                    assert cell['methods'][M]['block_accuracy']==data['regimes']['A']['datasets'][name]['by_snr_db'][db]['methods'][M]['block_accuracy']
                for method,row in cell['methods'].items():
                    for metric in BCI+['phase_rmse_deg']:
                        assert math.isfinite(row[metric])
                    assert 0 <=row['tuple_accuracy']<=row['block_accuracy']<=1
                    assert row['tuple_accuracy']<=row['relative_accuracy']<=1
                    assert 0<=row['phase_rmse_deg']<=180
                    n+=1
                    if method not in [F,FC]:
                        for metric,(diff,lo,hi) in cell['full_minus_baseline_delta_ci95'][method].items():
                            assert lo<=hi
                            assert abs(diff-(cell['methods'][FC if mode=='B' else F][metric]-row[metric]))<1e-8
        for method in methods:
            for metric in BCI:
                weighted=sum(reg['datasets'][s]['overall']['methods'][method][metric]*NUM[s] for s in TEST)/398
                assert abs(weighted-reg['pooled']['methods'][method][metric])<1e-7
    for m in [MC,FC]:
        chk=data['phase_checks'][m]
        assert chk['mean_score_gain']>=0
        assert abs(chk['refined']['phase_rmse_deg']-data['regimes']['B']['pooled']['methods'][m]['phase_rmse_deg'])<1e-8
    assert n==332
    report=(ROOT/'report.md').read_text()
    assert '## A ' in report and '## B ' in report and '## C ' in report
    print(f'OK: {n} method-condition rows, 52 conditions, 5 image metrics and paired estimates.')
if __name__=='__main__':
    main()
