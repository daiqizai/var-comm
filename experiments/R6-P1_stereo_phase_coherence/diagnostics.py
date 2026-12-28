import guard
import numpy as np
import pandas as pd
from analysis_a import fit
from analysis_bc import NAMES,RATES


def matched_control():
    df = pd.read_csv(guard.OUT/'stage_a_per_image.csv')
    ref = df[(df.image<32)&(df.codec=='VAE')&(df.a==0)].groupby(['d','k']).mean(numeric_only=True)
    return {d:fit(ref,ref,d) for d in ['zncc','raft']}


def matched_quality(bc):
    result = {}
    for task in ['B','C']:
        out = result[task] = {}
        for r in RATES:
            checks = [v for v in bc[task]['checks'] if v['rate']==r]
            matched = {v['baseline'] for v in checks if v['matched'] and v['baseline'] not in (NAMES[1],NAMES[3])}
            good = [v for v in bc[task]['metrics'] if v['rate']==r and v['codec'] in matched]
            losses = [(v['nocc_'+m+'_mse'],v['codec'],v['decoder'],m) for v in good for m in ('raw','cal')]
            out[r] = dict(matched=sorted(matched))
            if losses:
                loss,*key = min(losses)
                candidate = bc[task]['gains'][str(r)]['mean_candidate']
                out[r].update(key=key,loss=loss,gain=1-candidate/loss if loss else None)
    return result


def bootstrap_alternates(bc,quality):
    scene = pd.read_csv(guard.OUT/'stage_c_per_scene.csv')
    rows = []
    for rate in RATES:
        row = bc['C']['gains'][str(rate)]
        def losses(key):
            codec,dec,tag = key
            df = scene[(scene.rate==rate)&(scene.codec==codec)&(scene.decoder==dec)]
            return df.sort_values('scene_id')['nocc_'+tag+'_mse'].values
        ca = losses(row['candidate'])
        idx = np.random.default_rng(61).integers(0,8,(10000,8))
        for subset,key in [('Image or latent',row['best_image_or_latent']),
                           ('Direct',row['best_direct']),('Matched',quality['C'][rate]['key'])]:
            b = losses(key)
            boot = 1-ca[idx].sum(1)/b[idx].sum(1)
            rows.append(dict(rate=rate,subset=subset,key=key,gain=1-ca.mean()/b.mean(),
                             ci=np.percentile(boot,[2.5,97.5]).tolist(),positive=int((ca<b).sum())))
    return rows
