"""Aggregate paired observations. SNR sweeps keep the image as the sampling unit."""
from run_track4_aliasbit import *
import argparse

DEST=Path('../../results/track4_aliasbit.json')
LOW={'lpips_alex','Embedding_MSE'}
MAIN=['psnr','ssim','ms_ssim','lpips_alex','dinov2_cos','Embedding_MSE','Token_Top1_Acc']
GRID=[(4,'awgn'),(6,'awgn'),(4,'rayleigh')]
def slices():
    start=0
    for ds,n in SETS.items():
        yield ds,slice(start,start+n)
        start+=n
def paired(a,b):
    d=a.astype('float64')-b
    return dict(mean=d.mean().item(),ci95=list(paired_bootstrap_ci(d)))
def pairs(B):
    for name in plan(B):
        if name!=JOINT and not name.startswith(ALT):yield JOINT,name
    for name in ['Hybrid_IndexMSB','Hybrid_SemanticKMeans','Hybrid_RandomHash']:
        yield FROZEN,name
    yield ALT+'Mismatched',ALT+'RandomHash'
    yield ALT+'AliasBit_MaxCut',ALT+'RandomHash'
    yield ALT+'AliasBit_MaxCut',ALT+'Mismatched'
    if B==6:yield FROZEN+'_2bit',FROZEN
    for temp in ['_T05','_MAP']:yield JOINT+temp,POST+temp

def cell(x,B,ci):
    result={'means':{name:{k:float(a.mean(dtype=np.float64)) for k,a in metrics.items()}
                        for name,metrics in x.items()}}
    if ci:
        result['paired']={a+' - '+b:{m:paired(x[a][m],x[b][m]) for m in MAIN if m in x[a] and m in x[b]}
                          for a,b in pairs(B) if a in x and b in x}
    return result

def aggregate(partial=False):
    graphs=json.loads(Path('graphs.json').read_text())
    power=json.loads(Path('power.json').read_text())
    summary=dict(track='AliasBit',graph_diagnostics=json.loads(Path('diagnostics.json').read_text()),datasets=SETS,training='COCO train2017 n=4000, seed=42',
      dev='ImageNet Clean300 first 150. Global mean dev embedding MSE over the six SNRs.',
      snrs_db=SNRS,channel='unit mean TX energy per real symbol per image, noise variance 10^(-SNR/10); four Rayleigh subbands with perfect receiver CSI',
      cbr={'4':1/384,'6':1/256},graphs=graphs,power_selection=power,
      graph_map={'p3':'B4 source','p5':'B6 source','p4':'B6 two bits','r3':'B4 alternate','r5':'B6 alternate'},
      notes={'identity':'sum over embedding dimensions, conditional on posterior and absolute BPSK output',
        'Embedding_MSE':'mean over positions and dimensions vs E[k], including continuous',
        'Token_Top1_Acc':'MAP for logits, nearest index for continuous, demapped index for PAM',
        'paired':'raw first minus second, 95% percentile CI over paired images, 3000 resamples, seed 42. Sweep averages SNR within images before resampling.',
        'lower_better':sorted(LOW),'cut':'CutRatio_Top1pct is on the top 83,866 unordered train graph edges prior to fine-tuning',
        'power':'per-image mean squared TX symbol'},cases=[],sweeps=[])
    summary["protocol"] = {
        "input":"f, 16x16x32, FP16 encoder autocast, cached float32",
        "vq":"4096x32, nearest squared L2, frozen FP16 RGB decoder",
        "number_of_training_tokens":1024000, "graph_sampling_seed":916,
        "base_seeds":dict(zip(["p3","p4","p5","p6","c4","c6","r3","r5"],range(73,81))),
        "base_steps":1600, "joint_steps":700, "batch_size":{"posterior":12,"continuous":24},
        "evaluation_seed":"16000 + 100*B + snr_db", "one_draw_per_image":True,
        "identity":{"posterior_rows":2048,"draws_per_row":128,"snr_db":0,"seed":883},
        "method_spec":{"keys":["model","ordered_labels","temperature_zero_is_MAP"],
                       "B4":plan(4),"B6":plan(6)},
        "power_measurement":"maximum absolute deviation over all transmitted packets",
        "source_diagnostic":"Direct frozen decoding without a channel. Excluded from rankings."
    }
    count=0
    err=0
    for B,ch in GRID:
        grid={}
        for snr in SNRS:
            for name in plan(B):
                p=rawpath(B,ch,snr,name)
                if p.exists():count+=1
                elif partial:p=Path('latent')/p.name
                if not p.exists():raise FileNotFoundError(p)
                with np.load(p) as f:v=dict(f)
                assert all(a.shape==(374,) and np.isfinite(a).all() for a in v.values())
                if not partial:assert all(m in v for m in MAIN)
                grid[snr,name]=v
                err=max(err,float(np.max(abs(v['power']-1))))
            for ds,sl in slices():
                obs={name:{m:a[sl] for m,a in grid[snr,name].items()} for name in plan(B)}
                summary['cases'].append(dict(B=B,channel=ch,snr_db=snr,dataset=ds,**cell(obs,B,not partial)))
        for ds,sl in [*slices(),('pooled',slice(None))]:
            obs={name:{m:np.stack([grid[s,name][m][sl] for s in SNRS]).mean(0,dtype=np.float64)
                       for m in MAIN if all(m in grid[s,name] for s in SNRS)} for name in plan(B)}
            summary['sweeps'].append(dict(B=B,channel=ch,dataset=ds,**cell(obs,B,not partial or ds=='pooled')))
    summary.update(expected_jobs=len(list(jobs())),image_jobs=count,max_abs_power_error=err,
                   status='partial' if partial else 'complete')
    assert err<1e-5
    if not partial:assert count==len(list(jobs()))
    if Path('source_check.json').exists():summary['no_channel_source_diagnostic']=json.loads(Path('source_check.json').read_text())
    atomic_json_dump(summary,'interim.json' if partial else DEST)
    return summary
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true')
    obj=aggregate(parser.parse_args().partial)
    print(obj['status'],obj['image_jobs'],obj['expected_jobs'],obj['max_abs_power_error'])
