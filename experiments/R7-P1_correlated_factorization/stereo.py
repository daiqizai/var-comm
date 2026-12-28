import sys
sys.addaudithook(__import__("guard").audit)
import hashlib
import io
import numpy as np
from PIL import Image
from guard import manifest, reads


def load_dev():
    scenes = {}
    for rec in manifest():
        def png(key):
            data = open(rec[key], 'rb').read()
            if key+'_sha256' in rec:
                assert hashlib.sha256(data).hexdigest() == rec[key+'_sha256']
            return np.asarray(Image.open(io.BytesIO(data)))

        if rec['disp_format'] == 'pfm':
            with open(rec['dispL_path'],'rb') as file:
                assert file.readline().strip()==b'Pf'
                w,h = map(int,file.readline().split())
                dtype = '<f4' if float(file.readline())<0 else '>f4'
                disp = np.frombuffer(file.read(),dtype).reshape(h,w)[::-1]
            visible = (png('mask_nocc_path')==255) & np.isfinite(disp) & (disp>0)
        else:
            disp = png('dispL_path')/rec['disp_divisor']
            y,x = np.indices(disp.shape)
            xr = np.rint(x-disp).astype(int)
            visible = (disp>0) & (xr>=0)
            depth = np.zeros_like(disp)
            np.maximum.at(depth,(y[visible],xr[visible]),disp[visible])
            visible &= disp >= depth[y,xr.clip(min=0)]-1/3
        left,right = [png(k)[...,:3]/255. for k in ('imL','imR')]
        assert left.shape == right.shape == (rec['height'],rec['width'],3)
        assert disp.shape == left.shape[:2]
        scenes[rec['physical_scene_id']] = left,right,disp,visible
    assert len(reads)==50
    return scenes


def describe(image, y, x):
    # Independent 8x8 patches. Pool 2x2 blocks into 4x4 local cells.
    pixels = image[y[:,None,None]+np.arange(-4,4)[:,None],
                   x[:,None,None]+np.arange(-4,4)]
    gray = pixels @ [.299,.587,.114]
    u = np.stack([gray,pixels[...,0]-pixels[...,2]],-1)
    unary = u.reshape(-1,4,2,4,2,2).mean((2,4)).reshape(len(y),32)
    grad = np.stack(np.gradient(gray,axis=(1,2)),axis=-1)
    xfeat = grad.reshape(-1,4,2,4,2,2).mean((2,4)).reshape(len(y),32)
    norm = np.linalg.norm(xfeat,axis=1,keepdims=True)
    extra = np.column_stack((pixels.mean((1,2)),pixels.std((1,2)),norm,gray.reshape(len(y),64)))
    return unary,xfeat/(norm+.015),extra


def patches(scene, grid):
    left,right,d,v = scene
    h,w = d.shape
    yy,xx = np.mgrid[5:h-4:8,5+grid[-1]:w-4:grid[-1]+8]
    y,x = yy.ravel(),xx.ravel()
    # Descriptors are formed on a public lattice before any visibility filtering.
    u,l,a = describe(left,y,x)
    candidates = [describe(right,y,x-delta) for delta in grid]
    r = np.stack([t[1] for t in candidates],1)
    b = np.column_stack([t[2] for t in candidates])
    valid = v[y,x]
    return [arr[valid] for arr in (u,candidates[0][0],l,r.reshape(len(y),-1),
                                   a,b,d[y,x],np.einsum('nd,nkd->nk',l,r))]


def fold_data(scenes,held):
    train = [s for s in scenes if s!=held]
    step = max(8,int(np.ceil(np.median([np.quantile(scenes[s][2][scenes[s][3]],.99)
                                 for s in train])/7)))
    grid = np.arange(8)*step
    rng = np.random.default_rng(710)
    fit,cal = [],[]
    for s in train:
        data = patches(scenes[s],grid)
        idx = rng.permutation(len(data[0]))[:240]
        assert len(idx)>30
        cal.append([a[idx[::4]] for a in data])
        fit.append([a[np.delete(idx,np.arange(0,len(idx),4))] for a in data])
    test = patches(scenes[held],grid)
    arrays = [np.concatenate(col) for col in zip(*fit,*cal,test)]
    n = sum(len(x[0]) for x in fit)
    m = len(arrays[0])-len(test[0])
    return grid,arrays,n,m
