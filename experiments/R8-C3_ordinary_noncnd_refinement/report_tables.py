"""Refresh the numerical appendices of REPORT.md from the verified output."""
import guard
import csv
import numpy as np
from ordering import METHODS, PCA, CLASS, PROP, RATES

names = dict(zip(METHODS,['PCA','Haar','Folded','Classical','Proposed']))
mode = {'empirical':'Emp','fit128':'FIT','fit64':'FIT64'}
lines = []
add = lines.append


def load(name):
    return guard.json.loads((guard.OUT/name).read_text())


def read(name):
    with (guard.OUT/name).open() as f:
        return list(csv.DictReader(f))


def row(*values):
    add('| '+' | '.join(map(str,values))+' |')


def header(*values):
    add('')
    row(*values)
    row(*(['---']*len(values)))


def interval(t):
    return '{:.3f} [{:.3f}, {:.3f}]'.format(*(100*float(t[k]) for k in ('point','lo','hi')))


def spread(x):
    return f'{min(x)} / {np.median(x):g} / {max(x)}'


def analytical():
    a = load('stage_a_summary.json')
    add('## Stage A · synthetic verification')
    add("""
For uniform θ on [0,π), the source is (cos 2θ, sin 2θ, √2 cos 4θ, √2 sin 4θ). With w = π/(2m) the folded squared vector error is 6−4 sinc²(2w), using sinc(x) = sin(x)/x. Axis risk is 2−2(1−cos w+w−sin w)/w². The unresolved perpendicular branch cancels the doubled-angle mean. Independent quadrature integrates the triangular density of absolute angular differences over both branches. Synthetic MSE is the summed squared vector error.""")
    header('Bins','Bits','MSE','Axis','CND','Max absolute quadrature gap')
    for x in a['folded']:
        delta = np.max(abs(np.array(x['closed'])-x['quadrature']))
        row(x['m'],x['bits'],*[f'{v:.9f}' for v in x['closed']],f'{delta:.3g}')
    add(f"""
From 1 to 64 bins the changes are {a['change'][0]:.4%} MSE and {a['change'][1]:+.4%} axis. The four-bin direct code has MSE {a['direct4'][0]:.9f}, axis {a['direct4'][1]:.9f} and CND {a['direct4'][2]:.9f}. Folded/direct axis ratio is {a['ratio']:.7f}× at equal MSE.

At angles (0, π/4, π/2, 3π/4) use alternating signs z = (1, −1, 1, −1).""")
    header('Distance matrix','zᵀDz')
    for label,v in zip(['Axis','Matched CND','Square root of axis'],a['witness_axis_cnd_sqrt']):
        row(label,f'{v:+.9f}')
    add("""
The positive value on a zero-sum vector proves failure of conditional negative definiteness. One negative value for the square root proves nothing global about that distance.

## FIT search diagnostics

Training risks use the empirical FIT law. Q+ sums positive weighted quadratic terms over parents at the indicated two-bit extension. Coordinates are zero based.""")
    cfg = load('frozen.json')
    add(f"""
PCA variances in order are {', '.join(f'{x:.7f}' for x in cfg['pca_variances'])}. Haar detail indices are {cfg['haar_indices']}, with respective scalar MSE gains {', '.join(f'{x:.7f}' for x in cfg['haar_gains'])}.""")
    header('Codec','Bits','Prefix','FIT MSE','Gap vs PCA','FIT axis','Q+')
    for m,stats in cfg['training'].items():
        for t,p in zip(stats,cfg['training'][PCA]):
            row(names[m],t['rate'],','.join(map(str,cfg['orders'][m][:t['rate']])),
                f"{t['mse']:.8f}",f"{t['mse']/p['mse']-1:+.4%}",f"{t['axis']:.8f}",f"{t['positive_q']:.8f}")


def tables(ds,title):
    occ = load('occupancy.json')[ds]['cells']
    curves = [x for x in read('stage_bc_rate_curve.csv') if x['dataset']==ds]
    ci = {(x['codec'],x['decoder'],int(x['short']),int(x['long']),x['metric']):interval(x)
          for x in read('stage_bc_intervals.csv') if x['dataset']==ds}
    add(f"""
## {title}

### Rates and exact losses

Emp denotes the empirical posterior. FIT uses 128 independent reference images and FIT64 the smaller PCA bank. V refers to the reference variance weighted by target cell mass. Bayes is deterministic axis risk. TV compares the source and induced reference orientation marginals in 18 equal bins over [0,π). Bias² measures the cell-mean mismatch per pixel. Values are rounded for display.""")
    header('Codec','Law','Bits','V','MSE','Axis','CND','Bayes','TV','Bias²')
    for t in curves:
        row(names[t['codec']],mode[t['decoder']],t['rate'],
            *[f'{float(t[k]):.8f}' for k in ('variance','mse','axis','cnd','bayes','tv','bias')])
    add("""
### Paired refinements with simultaneous 95% intervals

All entries are percentages. GM = 1 − long/short for MSE. GA and GC = long/short − 1 for axis and CND. Positive GA indicates reversal.""")
    header('Codec','Law','Bits','GM %','GA %','GC %')
    for t in curves:
        if t['rate']!='2':
            continue
        m,d = t['codec'],t['decoder']
        for s,l in [(2,6),(2,4),(4,6),(6,8)]:
            row(names[m],mode[d],f'{s}→{l}',*[ci[m,d,s,l,k] for k in ('GM','GA','GC')])
    add("""
### Reference coverage and calibration

Cell summaries include empty codes and show minimum / median / maximum. Effective images is the target-weighted inverse sum of squared conditional reference image shares. Support uses distinct images before backoff. Empty mass and patch counts refer to target codes without a same-depth FIT entry.""")
    header('Codec','Law','Bits','FIT patches/cell','Images/cell','Effective images','Support % [95%]','Empty mass %','Backed-off patches')
    for t in curves:
        m,d,r = t['codec'],t['decoder'],int(t['rate'])
        if d=='empirical':
            continue
        o = occ[f'{m}/{d}/{r}']
        row(names[m],mode[d],r,spread(o['ref_count']),spread(o['distinct']),
            f"{float(t['effective']):.3f}",ci[m,d,r,r,'support'],f"{100*float(t['unsupported']):.6f}",
            sum(v['patches'] for v in o['backoff'].values()))
    add("""
### Matched comparisons

Positive axis gain means lower proposed risk. The proposed and classical choices coincide. Both comparisons are retained for audit.""")
    header('Law','Bits','MSE gap vs PCA %','Axis gain vs PCA %','MSE gap vs classical %','Axis gain vs classical %')
    for d in ('empirical','fit128'):
        for r in RATES:
            row(mode[d],r,*[ci[PROP,d,r,r,k] for k in ('mse_vs_pca','axis_win_pca','mse_vs_class','axis_win_class')])


def main():
    analytical()
    tables('dev','OI-R6-DEV128 · 128 image clusters')
    tables('usc','USC-SIPI-TEX32-CLEAN · 32 physical texture clusters')
    add("""
## Audit and reproduction

Run locally from this directory using the requested Python environment. All three entry points install the holdout audit hook before numerical and image imports. The guard checks raw and resolved path names. Manifest pinning and image digests additionally constrain image inputs. This is process-local evidence for the experiment.

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/.cache" TMPDIR="$PWD/.cache"
mkdir -p .cache
PY=$SEMCOM_DATA_ROOT/var_comm_runtime_20261010/envs/frozen_visual_py310/bin/python
"$PY" run_stage_a.py
"$PY" run_stage_bc.py
"$PY" verify.py
"$PY" report_tables.py
```

The full rerun matched SHA-256 for the frozen transform file, ledger, per-image rows, rate curve, intervals, occupancy and gate decision. The independent CSV checker reproduced the paired bootstrap using direct resampled image indices and checked every parent histogram, support, backoff and payload count.

- [Frozen FIT parameters](results/frozen.json), [actual bit ledger](results/bit_ledger.csv), [integrity record](results/integrity.json) and [audit log](results/holdout_guard_log.json)
- [Synthetic](results/stage_a_summary.json), [DEV](results/stage_bc_summary.json), [external](results/stage_bc_uscsipi_summary.json) and [gates](results/gate_verdict.json)
- [Per-image losses](results/stage_bc_per_image.csv), [rate curves](results/stage_bc_rate_curve.csv), [simultaneous intervals](results/stage_bc_intervals.csv) and [cell distributions and exact backoff destinations](results/occupancy.json)
""")
    path = guard.Path('REPORT.md')
    head = path.read_text().split('## Stage A ·')[0].rstrip()
    path.write_text(head+'\n\n'+'\n'.join(lines))


if __name__=='__main__':
    main()
