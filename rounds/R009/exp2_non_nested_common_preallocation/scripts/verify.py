"""Independent checks of the retained development tables, without source data."""
import hashlib
import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
assert __debug__ and sys.flags.dont_write_bytecode and os.environ['PYTHONDONTWRITEBYTECODE']=='1'
summary = json.loads((OUT/'dev_summary.json').read_text())
for f,digest in summary['sha256'].items():
    assert hashlib.sha256((ROOT/('configs' if f.endswith('.json') else 'scripts')/f).read_bytes()).hexdigest()==digest

p = pd.read_csv(OUT/'per_pair_metrics.csv')
s = pd.read_csv(OUT/'misprediction_sweep.csv')
b = pd.read_csv(OUT/'block_scales.csv')
idx = ['track','condition','method']
assert len(p)==7200 and len(s)==216 and len(b)==800
assert not p.duplicated(idx+['pair']).any() and not s.duplicated(idx).any()
assert p.groupby(idx).size().eq(50).all()
for c in ['D_sum','favored_mse','kw_nmse','kw_nmse_given_past']:
    check = p.groupby(idx)[c].mean()
    assert np.allclose(check,s.set_index(idx).loc[check.index,c],rtol=0,atol=1e-12)
assert s.loc[s.method=='Free_Stage2_Sharing','D_sum'].eq(0).all()
assert s.loc[s.method.isin(['Classical_Adaptive_HardSwitch','Learned_ProductVQ_Adaptive']),'favored_mse'].eq(0).all()
for track in ('offset','sync'):
    sub = b[b.track==track]
    assert sub.hot.sum()==40 and sub.loc[sub.hot==1,'energy'].min()>=sub.loc[sub.hot==0,'energy'].max()
    assert (sub.idx_a==sub.idx_b).eq(track=='sync').all()
    assert sub.groupby('pair')[['idx_a','idx_b']].nunique().eq(8).all().all()
    tab = p[(p.track==track)&(p.condition=='0.1')].pivot(index='pair',columns='method',values='D_sum')
    rng = np.random.default_rng(20260902)
    klass = [m for m in tab if m.startswith('Classical_')]
    dif = tab[klass].sub(tab['Learned_ProductVQ_Adaptive'],axis=0).values
    sims = np.sort(dif[rng.integers(50,size=(20000,50))].mean(1).min(1))
    loo = ((dif.sum(0)-dif)/49).min()
    report = summary[track]['statistics']['comparisons']['classical_min']
    assert np.allclose([report[k] for k in ('delta','LCB_99375','LCB_95','LOO_min')],
                       [dif.mean(0).min(),sims[124],sims[999],loo],rtol=0,atol=1e-12)
    assert abs(summary[track]['eval_lp']['objective']-min(np.mean(x) for x in
               summary[track]['eval_lp']['conditional'].values()))<1e-9
assert not summary['holdout_accessed']
for path in ROOT.rglob('*'):
    assert path.name!='__pycache__'
    if path.is_file():
        assert path.stat().st_size<1500000
        data = path.read_bytes()
        for token in [b'/mnt'+b'/pfs',b'/roo'+b't/',b'.liulu'+b'-isolated',b'.autonomous'+b'_semcom_labnew_local']:
            assert token not in data
print('Verified tables, inference, windows, zero sharing, hashes and hygiene.')
