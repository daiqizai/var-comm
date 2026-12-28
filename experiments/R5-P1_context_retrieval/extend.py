"""Post-sanity stress test. Resolve unseen syndromes using the projected
MAP of product-of-byte training histograms, including cross-region bytes."""
import numpy as np


def histogram_backoff(train_d,order,rates,residual,family,pairs,code,pack,unpack):
    symbols=pack(train_d.reshape(len(train_d),-1)[:,order])
    regions=order.reshape(-1,8)//train_d.shape[-1]
    output=np.zeros((len(residual),4,2,train_d.shape[-1]),dtype='uint8')
    # Pool the component histogram across blocks with Laplace prior mass 1.
    # Keep location-specific counts, back off to 32 pooled observations.
    counts=np.bincount(symbols.ravel(),minlength=256)+1/256
    prior=32*counts/counts.sum()
    probs=np.stack([np.bincount(col,minlength=256)+prior for col in symbols.T])
    for i,pair in enumerate(pairs):
        masks=np.isin(regions,pair)@(1<<np.arange(8))
        recovered=np.zeros_like(residual)
        for j,(mask,b) in enumerate(zip(masks,rates)):
            if mask==0:
                continue
            sy,_=code(b,family)
            proj=np.arange(256)&mask
            # Only the observed 256 pairs of (syndrome,projection) matter.
            idx,inv=np.unique(256*sy.astype(int)+proj,return_inverse=True)
            p=np.bincount(inv,weights=probs[j])
            best=np.zeros(2**b)
            np.maximum.at(best,idx//256,p)
            keep=best[idx//256]==p
            dec=np.zeros(2**b,dtype='uint8')
            dec[idx[keep]//256]=idx[keep]%256
            recovered[:,j]=dec[residual[:,j]]
        output[:,i]=unpack(recovered)[:,np.argsort(order)].reshape(len(residual),4,-1)[:,pair]
    return output
