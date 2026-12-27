"""Print pooled summaries, matched contrasts and operating-point diagnostics."""
import sys
import numpy as np
from summarize_track5 import IMAGE, aggregate, CONFIG

def display(label):
    run = aggregate(label)
    block = run['pooled']
    keys = IMAGE+['block_accuracy','tuple_accuracy','half_turn_rate','within_10_deg',
                  'phase_mae_deg','phase_rmse_deg','gain_mae','gain_bias']
    for m,s in block['methods'].items():
        print('|',m,'|',' | '.join(f'{s[k]:.4f}' for k in keys if k in s),'|')
    for base,ci in block['proposed_minus_baseline_ci95'].items():
        print('vs',base,*(k+' '+','.join(f'{v:+.4f}' for v in ci[k]) for k in ['psnr','lpips_alex','dinov2_cos','half_turn_rate'] if k in ci))
    for key,s in [*run['pooled_by_snr_db'].items(),*((k,v['overall']) for k,v in run['datasets'].items())]:
        print(key,*[round(m['psnr'],3) for m in s['methods'].values()])
    if label=='C':
        rows = [v['per_image']['channel'] for d in run['datasets'].values() for v in d['by_snr_db'].values()]
        for key in ('impulse_rate','true_positive_rate','false_positive_rate','impulse_power'):
            print(key,np.concatenate([s[key] for s in rows]).mean())
    if label.startswith('D'):
        sample = [v['by_snr_db'][6]['per_image']['channel'] for v in run['datasets'].values()]
        d = np.concatenate([np.array(s['phase_rad'])-np.array(s['est_phase_rad'][run['proposed']]) for s in sample])
        print('band accuracies',(np.cos(d)>np.cos(np.pi/4)).mean(0))

if __name__=='__main__':
    for label in sys.argv[1:] or CONFIG:
        display(label)
