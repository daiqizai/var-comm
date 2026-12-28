"""Exploratory sensitivity check on FUNSD. No refit or changes to primary outcomes."""
import json
from pathlib import Path
import numpy as np
from coding import EDGES
from visual import SEED, save


def run():
    forms = json.loads(Path('forms.json').read_text())
    manifest = json.loads(Path('manifest.json').read_text())
    archive = np.load('mask_cache.npz')
    boxes = np.array([b for doc in forms.values() for b in doc['boxes']])
    centers = (boxes[:,:2]+boxes[:,2:])/2
    idx = archive['FUNSD-visual_0_entity_indices']
    assert np.array_equal(idx,archive['FUNSD-layout_0_entity_indices'])
    distances = np.column_stack([
        np.linalg.norm(centers[idx[:,a]]-centers[idx[:,b]],axis=1) for a,b in EDGES])
    # Each individual question must have comparably distant candidate answers.
    matched = np.max(abs(distances[:,:2]-distances[:,2:]),axis=1) <= .025
    sizes = manifest['FUNSD-visual_0']['sizes']
    starts = np.r_[0,np.cumsum(sizes)[:-1]]
    counts = np.add.reduceat(matched,starts)
    eligible = counts>0
    n = int(eligible.sum())
    if not n:
        save('distance_control.json',dict(n_docs=0))
        return
    weights = np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=2000)/n
    out = dict(max_distance_gap=.025,n_docs=n,n_episodes=int(matched.sum()),
               mean_true_distance=float(distances[matched,:2].mean()),
               mean_swapped_distance=float(distances[matched,2:].mean()),
               all_true_distance=float(distances[:,:2].mean()),
               all_swapped_distance=float(distances[:,2:].mean()))
    for bench in ['FUNSD-visual_0','FUNSD-layout_0']:
        null = archive[bench+'_vertical_null']
        data = {}
        for r in manifest[bench]['fixed']:
            # Extract four edge predictions for the four off-diagonal source masks.
            p = archive[bench+'_'+r][:,[0,5,1,4],np.arange(4)]
            a = p[:,:2].mean(1)-.5
            b = .5-p[:,2:].mean(1)
            x = np.column_stack((a,b,np.where(null,b,a),a+b))
            bydoc = np.add.reduceat(matched[:,None]*x,starts,axis=0)[eligible]/counts[eligible,None]
            info = dict(zip(['D_H','D_V','D_random','true_minus_swapped_probability'],
                            bydoc.mean(0).tolist()))
            info['gap_ci95'] = np.percentile(weights@bydoc[:,3],[2.5,97.5]).tolist()
            info['reversals'] = int(((bydoc[:,0]*bydoc[:,1]<0)&
                                     (abs(bydoc[:,:2]).min(1)>1e-12)).sum())
            data[r] = info
        out[bench] = data
    save('distance_control.json',out)
