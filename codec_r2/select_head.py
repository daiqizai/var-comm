"""Fold a fit-selected scalar into the joint recurrent projection."""
from pathlib import Path
import json, torch
from lca_model import WEIGHTS

if __name__ == '__main__':
    scores = json.loads(Path('head_strict_r2.json').read_text())
    # Maximize the weaker of current and next gain. This also handles
    # different optimization step counts on a fresh timed training run.
    gains = dict(zip(scores['methods'], scores['mean']))
    choice = max(gains, key=lambda k: min(gains[k]))
    factor = {
        'refined': 1.,
        'joint': 1.,
        'none': 0.,
        'joint_neg_half': -.5,
        'joint_neg_quarter': -.25,
        'joint_neg_eighth': -.125,
        'refined_neg_quarter': -.25,
        'refined_quarter': .25,
        'refined_half': .5
    }[choice]

    def read(path):
        return torch.load(path, map_location='cpu', weights_only=True)

    state = read(WEIGHTS)
    if not state.get('selected'):
        WEIGHTS.with_name('refined.pt').write_bytes(WEIGHTS.read_bytes())
    source = 'joint.pt' if choice.startswith('joint') else 'refined.pt'
    joint = read(WEIGHTS.with_name(source))
    for k, v in joint['adapter'].items():
        if k.startswith('feature.'):
            state['adapter'][k] = v * factor if k.startswith('feature.out.') else v
    state['selected'] = choice
    torch.save(state, WEIGHTS)
