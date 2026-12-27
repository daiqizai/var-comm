"""Natural forward links. Routing is computed before any generation."""
import numpy as np
from scipy.special import expit

from protocol import channel, S, SIG, DIRECT, G2, measure

D = 'Deploy_Direct_256'
O = 'Deploy_OrigGen_gamma2_256'
B = 'Deploy_ZeroRetrainBest_256'
LOCAL = 'Deploy_LocalCSI_4of16_Gate'
RANDOM = 'Fixed_Random_4of16_Hull'
NO = 'NoCSI_Conflict_4of16_Gate'
ONLY = 'CSI_Only_4of16_Gate'
SHUF = 'Shuffled_CSI_4of16_Gate'
DIG = 'Killer_Digital_32bit_SideChannel_256'
FULL = 'Digital_64bit_All16_256'
ROUTES = [LOCAL, RANDOM, NO, ONLY, SHUF]


def unit(z, energy):
    return z * (np.sqrt(energy)/np.linalg.norm(z, axis=1, keepdims=True))


def fit_pca(z):
    center = z.mean(0)
    axes = np.linalg.eigh(np.cov(z.T))[1][:, ::-1][:,:8]
    u = unit((z-center)@axes, 8)
    joint = np.cov(np.column_stack([z,u]).T)
    return dict(center=center, axes=axes, mean=u.mean(0), cross=joint[:16,16:],
                cov=joint[16:,16:])


def codebook():
    a,b,c,d = ((np.arange(16)[:,None] >> np.arange(4)) & 1).T
    bits = np.stack([a^b^d, a^c^d, a, b^c^d, b, c, d], 1)
    return 1.-2*np.column_stack([bits, bits.sum(1)%2])


def natural(src, c, seed):
    rng = np.random.default_rng(seed)
    n = len(src['digit'])//16*16
    idx = rng.permutation(len(src['digit']))[:n]
    label = src['digit'][idx]
    other = (label+rng.integers(1,10,n))%10
    s = rng.choice(S,n)
    rare = rng.random(n) < expit(-s)
    h, burst = channel(rng,n,c)
    sigma = rng.choice(SIG,n)
    noise = rng.normal(size=h.shape)*sigma[:,None]
    z = unit(src['z'][idx],16)
    return dict(truth=idx, minus=np.where(rare,other,label), plus=np.where(rare,label,other),
                X=np.where(rare,1,-1), S=s, sigma=sigma, H=h, burst=burst,
                noise=noise, tx=z, Y=h*z+noise,
                shuffle=np.stack([rng.permutation(16) for _ in range(n//16)]),
                coin=rng.random(n))


def digital(nets, src, d, par):
    # The only fact source is the frozen clean Reader.
    idx = d['truth']
    sender = src['clean'][idx].argmax(1)
    u = unit((src['z'][idx]-par['center'])@par['axes'],8)
    code = codebook()[:10]
    tx = np.column_stack([code[sender],u])
    h = d['H']
    y = h*tx+d['noise']
    scores = (y[:,:8]*h[:,:8])@code.T/d['sigma'][:,None]**2
    gain = h[:,8:]
    reg = gain[:,:,None]*par['cov']*gain[:,None,:]+np.eye(8)*d['sigma'][:,None,None]**2
    wrec = (par['cross']*gain[:,None,:]) @ np.linalg.inv(reg)
    resid = y[:,8:]-gain*par['mean']
    zhat = par['center']+(wrec @ resid[:,:,None])[:,:,0]
    render = measure(nets,src,d,DIRECT,{},latent=zhat)
    row = np.arange(len(idx))
    out = np.column_stack([scores[row,d['plus']]-scores[row,d['minus']], render[:,1], scores])
    d.update(sender=sender, digital_tx=tx, digital_y=y, digital_latent=zhat,
             digital_render=render, decoded=scores.argmax(1))
    return out


def rank4(values):
    order = np.argsort(-values.reshape(-1,16),axis=1,kind='stable')
    return (np.argsort(order,axis=1)<4).ravel()


def policies(d, direct, weight):
    # Uncertainty in the direct binary readout and disagreement with the prior.
    observation = 1/(1+abs(direct[:,0])) + (direct[:,0]>=0)*d['S']/3.6
    quality = np.mean(1/(1+(d['H']/d['sigma'][:,None])**2), axis=1)
    shuffled = np.take_along_axis(quality.reshape(-1,16),d['shuffle'],axis=1).ravel()
    return {LOCAL:rank4(observation+weight*quality), NO:rank4(observation),
            ONLY:rank4(np.sign(weight)*quality), RANDOM:rank4(d['coin']),
            SHUF:rank4(observation+weight*shuffled)}


def run(nets,src,c,seed,par,fit):
    d = natural(src,c,seed)
    d[D] = measure(nets,src,d,DIRECT,par)
    d[O] = measure(nets,src,d,G2,par)
    d[B] = measure(nets,src,d,par['best'],par)
    all_digital = digital(nets,src,d,par['pca'])
    even = np.arange(len(all_digital))%2 == 0
    d[DIG] = np.where(even[:,None],all_digital,d[D])
    d[FULL] = all_digital
    if fit:
        def utility(out):
            acc = (out[:,2:].argmax(1)==src['digit'][d['truth']]).mean()
            return acc-out[:,1].mean()
        par['digital_cal'] = {k:utility(d[k]) for k in (DIG,FULL)}
        par['digital_choice'] = max(par['digital_cal'], key=par['digital_cal'].get)
        gains = {}
        for w in [-4.,-2.,-1.,1.,2.,4.]:
            mask = policies(d,d[D],w)[LOCAL]
            gains[str(w)] = utility(np.where(mask[:,None],d[B],d[D]))
        par['routing_cal'] = gains
        par['weight'] = float(max(gains,key=gains.get))
    for key,mask in policies(d,d[D],par['weight']).items():
        assert (mask.reshape(-1,16).sum(1)==4).all()
        d[key+'_mask'] = mask
        d[key] = d[D].copy()
        subset = {k:d[k][mask] for k in ('Y','H','S','sigma','minus','plus','truth')}
        d[key][mask] = measure(nets,src,subset,par['best'],par)
    for tx in [d['tx'], d['digital_tx'], np.where(even[:,None], d['digital_tx'],d['tx'])]:
        assert abs((tx.reshape(-1,256)**2).sum(1)-256).max() < 1.e-12
    return d
