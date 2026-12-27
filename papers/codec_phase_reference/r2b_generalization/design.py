"""Locked before blind evaluation. All cutoff comparisons include equality."""
import math
RULE=dict(sign_cut=1.,local_cut=1.,angle_deg=10.,frame_target=.97,mod_block_target=.90,
          pilot_frame_target=.98,pilot_sign_K=2,pilot_only_K=8,
          tie='Zero mean and zero variance map to zero. Use population SD over dev image-block pairs.')
def classify(pi,kappa):
    high=pi>=RULE['sign_cut']
    stiff=kappa>=RULE['local_cut']
    return dict(sign_high=high,local_high=stiff,policy=('blind' if high else 'sign2') if stiff else 'pilot8',
                predict_blind_frame97=high and stiff,predict_mod90=stiff)
def cells():
    for kind in ['swin','standard','odd','vae']:
        for db in (1,4,7,10):
            yield (kind,4 if kind=='vae' else 32,db,4,'tile','flip2')
    for k,db in [(32,-2),(16,4),(16,7),(64,4),(64,7)]:
        yield ('swin',k,db,4,'tile','flip2')
    for g in (1,2,4,8,16):
        for p in ('tile','stride'):
            yield ('swin',32,7,g,p,'sweep')
    for g,k in [(2,8),(4,16)]:
        for p in ('tile','stride'):
            yield ('swin',k,7,g,p,'sweep')
def label(c):
    return '_'.join(map(str,c))
def dev_id(c):
    kind,k,db,g,p,_=c
    return label((kind,k,db,g,p if g>1 else 'tile'))
